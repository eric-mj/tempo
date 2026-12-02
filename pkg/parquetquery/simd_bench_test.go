package parquetquery

import (
	"context"
	"fmt"
	"math/rand"
	"slices"
	"testing"

	"github.com/parquet-go/parquet-go"
	"github.com/stretchr/testify/require"
)

// SIMD experiment benchmarks. Run them with scripts/bench-simd.sh, which sets GOEXPERIMENT=simd
// and prints a scalar | batch | simd comparison. Every benchmark has an impl= sub-benchmark name
// so benchstat can use it as the column:
//
//	scalar  the existing code, unchanged
//	batch   the skip kernel in plain Go: isolates the gain from batching alone
//	simd    the skip kernel on NEON via simd/archsimd
//
// Layer 1 (BenchmarkDictSkipKernel, BenchmarkFirstInt64Between, BenchmarkEqualRowNumberSIMD)
// times the kernels on slices. Layer 2 (BenchmarkDictSkipIterator) times a SyncIterator over a
// real parquet file, where decoding, result building and the rest dilute the kernel's gain.

var (
	benchSinkInt  int
	benchSinkHits []scanHit
)

// benchSelectivities are the shares of present values that match the filter.
var benchSelectivities = []struct {
	name string
	rate float64
}{
	{"0", 0},
	{"0.0001", 0.0001},
	{"0.001", 0.001},
	{"0.01", 0.01},
	{"0.1", 0.1},
	{"0.5", 0.5},
	{"1", 1},
}

// --- layer 1: dictionary skip kernel -----------------------------------------------------

var dictBenchShapes = []struct {
	name string
	p    dictPageParams
}{
	// A required column with one value per trace, such as the root service name: no levels at all.
	{"flat", dictPageParams{maxDef: 0}},
	// An optional top-level column: definition levels only, some nulls.
	{"optional", dictPageParams{maxDef: 1, nullRate: 0.1}},
	// A span column: deep repetition, the level is the deepest nearly always.
	{"span", dictPageParams{maxRep: 3, maxDef: 4, resetEvery: 100, nullRate: 0.05}},
	// An attribute key column: repetition resets every few values.
	{"attr", dictPageParams{maxRep: 4, maxDef: 5, resetEvery: 6}},
	// A dedicated attribute column at span level: a span column in which most spans have no
	// value, so most slots are nulls.
	{"sparse90", dictPageParams{maxRep: 3, maxDef: 4, resetEvery: 100, nullRate: 0.9}},
	{"sparse99", dictPageParams{maxRep: 3, maxDef: 4, resetEvery: 100, nullRate: 0.99}},
}

func BenchmarkDictSkipKernel(b *testing.B) {
	const slots = 100_000

	for _, shape := range dictBenchShapes {
		for _, sel := range benchSelectivities {
			p := shape.p
			p.slots, p.dictSize, p.nHits, p.hitRate, p.maxDefLevel = slots, 100, 1, sel.rate, MaxDefinitionLevel
			if sel.rate == 0 {
				p.nHits = 0
			}
			benchDictSkipKernel(b, fmt.Sprintf("shape=%s/sel=%s", shape.name, sel.name), p)
		}
	}

	// Several matching entries cost the SIMD kernel more compares per block.
	for _, nHits := range []int{2, 4} {
		p := dictBenchShapes[2].p
		p.slots, p.dictSize, p.nHits, p.hitRate, p.maxDefLevel = slots, 100, nHits, 0.001, MaxDefinitionLevel
		benchDictSkipKernel(b, fmt.Sprintf("shape=span/hits=%d/sel=0.001", nHits), p)
	}
}

func benchDictSkipKernel(b *testing.B, name string, p dictPageParams) {
	k, matches := genDictPage(rand.New(rand.NewSource(7)), p)
	start := EmptyRowNumber()

	// All implementations must agree before any of them is timed.
	want, _ := scanDictPage(k, matches, DictSkipOff, start, nil, 0)
	for _, mode := range dictSkipModes()[1:] {
		got, _ := scanDictPage(k, matches, mode, start, nil, 0)
		require.Equal(b, want, got, "%s: %s disagrees with scalar", name, mode)
	}

	for _, mode := range dictSkipModes() {
		b.Run(fmt.Sprintf("%s/impl=%s", name, mode), func(b *testing.B) {
			b.SetBytes(int64(k.slots)) // so MB/s reads as millions of slots per second
			b.ReportAllocs()
			for b.Loop() {
				res, _ := scanDictPage(k, matches, mode, start, nil, 0)
				benchSinkHits = res.hits
			}
		})
	}
}

// --- layer 1: int64 range scan -----------------------------------------------------------

func BenchmarkFirstInt64Between(b *testing.B) {
	if !simdAvailable {
		b.Skip("needs GOEXPERIMENT=simd on arm64")
	}
	const n = 100_000
	rng := rand.New(rand.NewSource(8))
	vals := make([]int64, n)
	for i := range vals {
		vals[i] = rng.Int63n(1_000_000)
	}

	impls := []struct {
		name string
		fn   func([]int64, int64, int64) int
	}{
		{"scalar", firstInt64Between},
		{"simd", firstInt64BetweenSIMD},
	}

	for _, sel := range benchSelectivities {
		lo, hi := int64(0), int64(sel.rate*1_000_000)-1
		if sel.rate == 1 {
			hi = 1_000_000
		}
		if sel.rate == 0 {
			lo, hi = 1, 0 // empty range
		}

		scan := func(fn func([]int64, int64, int64) int) int {
			count := 0
			for i := 0; i < n; {
				j := fn(vals[i:], lo, hi)
				if i+j >= n {
					break
				}
				count++
				i += j + 1
			}
			return count
		}
		require.Equal(b, scan(firstInt64Between), scan(firstInt64BetweenSIMD))

		for _, impl := range impls {
			b.Run(fmt.Sprintf("sel=%s/impl=%s", sel.name, impl.name), func(b *testing.B) {
				b.SetBytes(n * 8)
				for b.Loop() {
					benchSinkInt = scan(impl.fn)
				}
			})
		}
	}
}

// --- layer 1: row number equality --------------------------------------------------------

func BenchmarkEqualRowNumberSIMD(b *testing.B) {
	if !simdAvailable {
		b.Skip("needs GOEXPERIMENT=simd on arm64")
	}
	const pairs = 1024
	rng := rand.New(rand.NewSource(9))

	type pair struct{ a, b RowNumber }
	// A pattern the branch predictor learns: the row numbers differ at one fixed level.
	// A pattern it can't: the level where they differ is random.
	patterns := []struct {
		name string
		make func(d int) []pair
	}{
		{"predictable", func(d int) []pair {
			ps := make([]pair, pairs)
			for i := range ps {
				ps[i].a = RowNumber{1, 2, 3, 4, 5, 6, 7, 8}
				ps[i].b = ps[i].a
				ps[i].b[min(d+1, 7)] = 99
			}
			return ps
		}},
		{"random", func(d int) []pair {
			ps := make([]pair, pairs)
			for i := range ps {
				ps[i].a = RowNumber{1, 2, 3, 4, 5, 6, 7, 8}
				ps[i].b = ps[i].a
				if rng.Intn(2) == 0 {
					ps[i].b[rng.Intn(8)] = 99
				}
			}
			return ps
		}},
	}

	impls := []struct {
		name string
		fn   func(int, RowNumber, RowNumber) bool
	}{
		{"scalar", EqualRowNumber},
		{"simd", equalRowNumberSIMD},
	}

	for _, pat := range patterns {
		for _, d := range []int{0, 2, 4, 7} {
			ps := pat.make(d)
			for _, impl := range impls {
				b.Run(fmt.Sprintf("pattern=%s/d=%d/impl=%s", pat.name, d, impl.name), func(b *testing.B) {
					for b.Loop() {
						n := 0
						for i := range ps {
							if impl.fn(d, ps[i].a, ps[i].b) {
								n++
							}
						}
						benchSinkInt = n
					}
				})
			}
		}
	}
}

// --- layer 2: SyncIterator over real files -----------------------------------------------

type skipBenchFile struct {
	file   *parquet.File
	column int
	maxDef int
	values int
}

var skipBenchFiles = map[string]skipBenchFile{}

// skipBenchFile builds, once per column shape and selectivity, a parquet file in memory.
func getSkipBenchFile(b *testing.B, shape string, sel float64) skipBenchFile {
	key := fmt.Sprintf("%s/%v", shape, sel)
	if f, ok := skipBenchFiles[key]; ok {
		return f
	}
	rng := rand.New(rand.NewSource(10))

	var f skipBenchFile
	switch shape {
	case "nested", "sparse":
		// 1-3 resources x 1-3 scopes x 1-150 spans per trace: the span name column. The sparse
		// variant has a value for one span in twenty, like a dedicated attribute column.
		nullRate := 0.05
		if shape == "sparse" {
			nullRate = 0.95
		}
		traces := genSkipTraces(rng, 2000, sel, nullRate)
		f = skipBenchFile{file: writeSkipFile(b, traces), column: 0, maxDef: 4}
		for _, tr := range traces {
			for _, r := range tr.Resources {
				for _, s := range r.Scopes {
					f.values += len(s.Spans)
				}
			}
		}
	case "optional", "required":
		rows := make([]skipFlatRow, 500_000)
		for i := range rows {
			rows[i].Req = skipName(rng, sel)
			if rng.Float64() >= 0.1 {
				s := skipName(rng, sel)
				rows[i].Opt = &s
			}
		}
		f = skipBenchFile{file: writeSkipFile(b, rows), column: 0, maxDef: 1, values: len(rows)}
		if shape == "required" {
			f.column, f.maxDef = 1, 0
		}
	default:
		b.Fatalf("unknown shape %s", shape)
	}
	skipBenchFiles[key] = f
	return f
}

func BenchmarkDictSkipIterator(b *testing.B) {
	selectivities := []struct {
		name string
		rate float64
	}{{"0.0001", 0.0001}, {"0.001", 0.001}, {"0.01", 0.01}, {"0.1", 0.1}, {"0.5", 0.5}}

	for _, shape := range []string{"nested", "sparse", "optional", "required"} {
		for _, sel := range selectivities {
			f := getSkipBenchFile(b, shape, sel.rate)
			pred := NewStringEqualPredicate("hit")

			// Next returns every match. The seek strides mirror BenchmarkSyncIteratorSeekTo:
			// each match is followed by a seek to some rows further on.
			for _, stride := range []int32{0, 10, 500} {
				name := fmt.Sprintf("shape=%s/sel=%s/seek=%d", shape, sel.name, stride)

				want := runSkipIterator(b, f.file, f.column, f.maxDef, pred, DictSkipOff, stride)
				for _, mode := range dictSkipModes()[1:] {
					got := runSkipIterator(b, f.file, f.column, f.maxDef, pred, mode, stride)
					require.Equal(b, want, got, "%s: %s disagrees with scalar", name, mode)
				}

				for _, mode := range dictSkipModes() {
					b.Run(fmt.Sprintf("%s/impl=%s", name, mode), func(b *testing.B) {
						b.SetBytes(int64(f.values))
						b.ReportAllocs()
						for b.Loop() {
							benchSinkInt = drainSkipIterator(b, f, pred, mode, stride)
						}
					})
				}
			}
		}
	}
}

func drainSkipIterator(b *testing.B, f skipBenchFile, pred Predicate, mode DictSkipMode, stride int32) int {
	it := NewSyncIterator(context.TODO(), f.file.RowGroups(), f.column, SyncIteratorOptSelectAs("v"),
		SyncIteratorOptMaxDefinitionLevel(f.maxDef), SyncIteratorOptPredicate(pred), SyncIteratorOptDictSkip(mode))
	defer it.Close()

	count := 0
	var last int32
	for {
		var res *IteratorResult
		var err error
		if stride > 0 && count > 0 {
			to := EmptyRowNumber()
			to[0] = last + stride
			res, err = it.SeekTo(to, 0)
		} else {
			res, err = it.Next()
		}
		if err != nil {
			b.Fatal(err)
		}
		if res == nil {
			return count
		}
		last = res.RowNumber[0]
		count++
	}
}

// --- layer 2: typed int64 reader ---------------------------------------------------------

type intBenchFile struct {
	file   *parquet.File
	column int
	maxDef int
	values int
}

var intBenchFiles = map[string]intBenchFile{}

func getIntBenchFile(b *testing.B, shape string) intBenchFile {
	if f, ok := intBenchFiles[shape]; ok {
		return f
	}
	rng := rand.New(rand.NewSource(15))

	var f intBenchFile
	switch shape {
	case "flat-delta", "flat-plain", "flat-optional":
		rows := make([]intFlatRow, 500_000)
		for i := range rows {
			rows[i] = intFlatRow{Req: skewedDuration(rng), Plain: skewedDuration(rng)}
			if rng.Float64() >= 0.1 {
				v := skewedDuration(rng)
				rows[i].Opt = &v
			}
		}
		f = intBenchFile{file: writeSkipFile(b, rows), values: len(rows)}
		switch shape {
		case "flat-delta":
			f.column, f.maxDef = 0, 0
		case "flat-plain":
			f.column, f.maxDef = 1, 0
		case "flat-optional":
			f.column, f.maxDef = 2, 1
		}
	case "nested-delta":
		// A span duration column: three levels of repetition above a required value.
		traces := genIntTraces(rng, 2000, 0.1)
		f = intBenchFile{file: writeSkipFile(b, traces), column: 0, maxDef: 3}
		for _, tr := range traces {
			for _, r := range tr.Resources {
				for _, s := range r.Scopes {
					f.values += len(s.Spans)
				}
			}
		}
	default:
		b.Fatalf("unknown shape %s", shape)
	}
	intBenchFiles[shape] = f
	return f
}

// BenchmarkIntRead filters a heavy-tailed int64 column with duration >= threshold, as TraceQL
// does for `duration > x`. The thresholds are quantiles of the column's distribution, so sel is
// the share of values kept.
func BenchmarkIntRead(b *testing.B) {
	sample := make([]int64, 1_000_000)
	rng := rand.New(rand.NewSource(16))
	for i := range sample {
		sample[i] = skewedDuration(rng)
	}
	slices.Sort(sample)

	selectivities := []struct {
		name string
		rate float64
	}{{"0.0001", 0.0001}, {"0.001", 0.001}, {"0.01", 0.01}, {"0.1", 0.1}, {"0.5", 0.5}}

	modes := []IntReadMode{IntReadOff, IntReadTyped, IntReadBatch}
	if simdAvailable {
		modes = append(modes, IntReadSIMD)
	}

	for _, shape := range []string{"flat-delta", "flat-plain", "flat-optional", "nested-delta"} {
		f := getIntBenchFile(b, shape)
		for _, sel := range selectivities {
			pred := NewIntGreaterEqualPredicate(sample[int(float64(len(sample))*(1-sel.rate))])

			for _, stride := range []int32{0, 10, 500} {
				name := fmt.Sprintf("shape=%s/sel=%s/seek=%d", shape, sel.name, stride)

				want := runIntIterator(b, f.file, f.column, f.maxDef, pred, IntReadOff, stride)
				for _, mode := range modes[1:] {
					got := runIntIterator(b, f.file, f.column, f.maxDef, pred, mode, stride)
					require.Equal(b, want, got, "%s: %s disagrees with the generic path", name, mode)
				}

				for _, mode := range modes {
					b.Run(fmt.Sprintf("%s/impl=%s", name, mode), func(b *testing.B) {
						b.SetBytes(int64(f.values))
						b.ReportAllocs()
						count := 0
						for b.Loop() {
							count = drainIntIterator(b, f, pred, mode, stride)
						}
						b.ReportMetric(float64(count), "matches/op")
					})
				}
			}
		}
	}
}

func drainIntIterator(b *testing.B, f intBenchFile, pred Predicate, mode IntReadMode, stride int32) int {
	it := NewSyncIterator(context.TODO(), f.file.RowGroups(), f.column, SyncIteratorOptSelectAs("v"),
		SyncIteratorOptMaxDefinitionLevel(f.maxDef), SyncIteratorOptPredicate(pred), SyncIteratorOptIntRead(mode))
	defer it.Close()

	count := 0
	var last int32
	for {
		var res *IteratorResult
		var err error
		if stride > 0 && count > 0 {
			to := EmptyRowNumber()
			to[0] = last + stride
			res, err = it.SeekTo(to, 0)
		} else {
			res, err = it.Next()
		}
		if err != nil {
			b.Fatal(err)
		}
		if res == nil {
			return count
		}
		last = res.RowNumber[0]
		count++
	}
}
