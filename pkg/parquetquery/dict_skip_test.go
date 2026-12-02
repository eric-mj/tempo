package parquetquery

import (
	"bytes"
	"context"
	"fmt"
	"math/rand"
	"testing"

	"github.com/parquet-go/parquet-go"
	"github.com/stretchr/testify/require"
)

// dictSkipModes are the implementations a test or benchmark compares. DictSkipOff is the
// existing per-slot loop and is the reference for the others.
func dictSkipModes() []DictSkipMode {
	modes := []DictSkipMode{DictSkipOff, DictSkipBatch}
	if simdAvailable {
		modes = append(modes, DictSkipSIMD)
	}
	return modes
}

// --- kernel level -----------------------------------------------------------------------

// dictPageParams describes a synthetic dictionary page. It mirrors the shapes of Tempo columns:
// a flat column has no levels, a span column has a repetition level that is almost always the
// deepest, an attribute column resets often.
type dictPageParams struct {
	slots       int
	maxRep      int // 0: no repetition levels
	maxDef      int // 0: no definition levels
	resetEvery  int // on average one slot in this many has a repetition level below maxRep
	nullRate    float64
	dictSize    int
	nHits       int
	hitRate     float64 // chance that a present value is one of the hits
	matchNull   bool
	maxDefLevel int
}

// genDictPage builds a kernel and its match table. Definition levels are never below the
// repetition level, as in real data.
func genDictPage(rng *rand.Rand, p dictPageParams) (*dictSkipKernel, []bool) {
	k := &dictSkipKernel{slots: p.slots, maxDef: byte(p.maxDef), maxDefLevel: p.maxDefLevel, matchNull: p.matchNull}
	if p.maxRep > 0 {
		k.rep = make([]byte, p.slots)
	}
	if p.maxDef > 0 {
		k.def = make([]byte, p.slots)
	}

	matches := make([]bool, p.dictSize)
	for i := 0; i < p.nHits && i < p.dictSize; i++ {
		matches[i] = true
	}
	hitCount := min(p.nHits, p.dictSize)

	for s := 0; s < p.slots; s++ {
		rep := p.maxRep
		if p.maxRep > 0 && (s == 0 || (p.resetEvery > 0 && rng.Intn(p.resetEvery) == 0)) {
			rep = rng.Intn(p.maxRep) // 0..maxRep-1
			if s == 0 {
				rep = 0
			}
		}
		if k.rep != nil {
			k.rep[s] = byte(rep)
		}

		def := p.maxDef
		if p.maxDef > 0 && rng.Float64() < p.nullRate && rep < p.maxDef {
			def = rep + rng.Intn(p.maxDef-rep) // rep..maxDef-1
		}
		if k.def != nil {
			k.def[s] = byte(def)
		}

		if def != p.maxDef {
			continue
		}
		var idx int32
		switch {
		case hitCount > 0 && rng.Float64() < p.hitRate:
			idx = int32(rng.Intn(hitCount))
		case p.dictSize > hitCount:
			idx = int32(hitCount + rng.Intn(p.dictSize-hitCount))
		default:
			idx = 0
		}
		k.indexes = append(k.indexes, idx)
	}
	if p.maxDef == 0 {
		// A required column has a level-less slot per index.
		k.slots = len(k.indexes)
	}
	return k, matches
}

type scanHit struct {
	slot int
	rn   RowNumber
}

type scanResult struct {
	hits      []scanHit
	slot      int
	index     int
	rn        RowNumber
	inspected int64
}

// scanDictPage is nextMatchedValue run to the end of a page with no iterator around it: the
// same per-slot loop, the same skip hook, the same retry rule. mode is the skip implementation.
func scanDictPage(k *dictSkipKernel, matches []bool, mode DictSkipMode, start RowNumber, seek *RowNumber, seekDef int) (res scanResult, skipped int) {
	st := dictSkipState{rn: start}
	var hits []scanHit
	skipOK := mode != DictSkipOff && k.setHits(matches)
	var retry dictSkipRetry
	retry.reset()

	for st.slot < k.slots {
		if skipOK && st.slot >= retry.at {
			before := st.slot
			k.skip(mode, &st, seek, seekDef)
			skipped += st.slot - before
			retry.update(before, st.slot)
			if st.slot >= k.slots {
				break
			}
		}

		rep, def := 0, int(k.maxDef)
		if k.rep != nil {
			rep = int(k.rep[st.slot])
		}
		if k.def != nil {
			def = int(k.def[st.slot])
		}
		slot := st.slot
		st.slot++
		st.rn.Next(rep, def, k.maxDefLevel)

		index := int32(-1)
		if byte(def) == k.maxDef && st.index < len(k.indexes) {
			index = k.indexes[st.index]
			st.index++
		}

		if seek != nil && rowNumberBefore(seekDef, &st.rn, seek) {
			continue
		}
		st.inspected++
		if index < 0 {
			if !k.matchNull {
				continue
			}
		} else if !matches[index] {
			continue
		}
		hits = append(hits, scanHit{slot: slot, rn: st.rn})
	}
	return scanResult{hits: hits, slot: st.slot, index: st.index, rn: st.rn, inspected: st.inspected}, skipped
}

func TestAdvanceRowNumber(t *testing.T) {
	for maxDefLevel := 0; maxDefLevel <= MaxDefinitionLevel; maxDefLevel++ {
		for rep := 0; rep <= maxDefLevel; rep++ {
			for lastDef := rep; lastDef <= maxDefLevel; lastDef++ {
				for _, n := range []int{1, 16, 64} {
					start := RowNumber{5, 6, 7, 8, 9, 10, 11, 12}
					want := start
					for range n - 1 {
						want.Next(rep, lastDef, maxDefLevel) // earlier slots: same levels, deepest def
					}
					want.Next(rep, lastDef, maxDefLevel)

					got := start
					advanceRowNumber(&got, rep, lastDef, n, maxDefLevel)
					require.Equal(t, want, got, "rep=%d lastDef=%d n=%d maxDefLevel=%d", rep, lastDef, n, maxDefLevel)
				}
			}
		}
	}
}

// TestDictSkipKernelMatchesScalar: on random pages of every shape, each implementation finds
// the same hits and leaves the cursor, the row number and the inspected count where the
// per-slot loop does, with and without a seek target.
func TestDictSkipKernelMatchesScalar(t *testing.T) {
	rng := rand.New(rand.NewSource(1))

	for iter := 0; iter < 3000; iter++ {
		maxRep := rng.Intn(4)
		maxDef := 0
		if rng.Intn(4) != 0 {
			maxDef = max(maxRep, 1) + rng.Intn(3)
		} else if maxRep > 0 {
			maxRep = 0 // a level-less definition column can't repeat
		}
		p := dictPageParams{
			slots:       rng.Intn(400),
			maxRep:      maxRep,
			maxDef:      maxDef,
			resetEvery:  []int{0, 1, 3, 50, 1000}[rng.Intn(5)],
			nullRate:    []float64{0, 0.02, 0.3, 1}[rng.Intn(4)],
			dictSize:    []int{1, 2, 5, 40}[rng.Intn(4)],
			nHits:       rng.Intn(dictSkipMaxHits + 2), // one past the most the kernel serves
			hitRate:     []float64{0, 0.001, 0.05, 0.5, 1}[rng.Intn(5)],
			matchNull:   rng.Intn(5) == 0,
			maxDefLevel: []int{maxDef, MaxDefinitionLevel}[rng.Intn(2)],
		}
		if p.dictSize < 1 {
			p.dictSize = 1
		}
		seed := rng.Int63()

		start := EmptyRowNumber()
		start[0] = int32(rng.Intn(1000))

		// Pick a seek target: the position of some slot, cut to some level.
		var seek *RowNumber
		seekDef := rng.Intn(min(p.maxDefLevel, 3) + 1)
		if rng.Intn(2) == 0 && p.slots > 0 {
			ref, _ := genDictPage(rand.New(rand.NewSource(seed)), p)
			rn := start
			upTo := rng.Intn(max(ref.slots, 1))
			for s := 0; s < upTo; s++ {
				rep, def := 0, int(ref.maxDef)
				if ref.rep != nil {
					rep = int(ref.rep[s])
				}
				if ref.def != nil {
					def = int(ref.def[s])
				}
				rn.Next(rep, def, ref.maxDefLevel)
			}
			target := TruncateRowNumber(seekDef, rn)
			seek = &target
		}

		run := func(mode DictSkipMode) scanResult {
			k, matches := genDictPage(rand.New(rand.NewSource(seed)), p)
			res, _ := scanDictPage(k, matches, mode, start, seek, seekDef)
			return res
		}

		want := run(DictSkipOff)
		for _, mode := range dictSkipModes()[1:] {
			got := run(mode)
			require.Equal(t, want, got, "iter=%d mode=%s params=%+v seek=%v seekDef=%d", iter, mode, p, seek, seekDef)
		}
	}
}

// TestDictSkipKernelSkips guards against a kernel that is correct only because it never
// skips: a sparse page must let the kernel pass most of its slots.
func TestDictSkipKernelSkips(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	shapes := map[string]dictPageParams{
		"flat":     {slots: 10000, dictSize: 50, nHits: 1, hitRate: 0.001, maxDefLevel: MaxDefinitionLevel},
		"optional": {slots: 10000, maxDef: 1, nullRate: 0.1, dictSize: 50, nHits: 1, hitRate: 0.001, maxDefLevel: MaxDefinitionLevel},
		"span":     {slots: 10000, maxRep: 3, maxDef: 3, resetEvery: 200, dictSize: 50, nHits: 1, hitRate: 0.001, maxDefLevel: MaxDefinitionLevel},
	}
	for name, p := range shapes {
		for _, mode := range dictSkipModes()[1:] {
			t.Run(fmt.Sprintf("%s/%s", name, mode), func(t *testing.T) {
				k, matches := genDictPage(rng, p)
				_, skipped := scanDictPage(k, matches, mode, EmptyRowNumber(), nil, 0)
				require.Greater(t, skipped, k.slots/2, "kernel skipped under half the page")
			})
		}
	}
}

// --- iterator level ---------------------------------------------------------------------

type skipSpan struct {
	Name   *string `parquet:",dict,optional"`
	Status int32   `parquet:",dict"`
}

type skipScope struct {
	Spans []skipSpan
}

type skipResource struct {
	Scopes []skipScope
}

type skipTrace struct {
	Resources []skipResource
}

// skipFlatRow is a flat optional column and a flat required one.
type skipFlatRow struct {
	Opt *string `parquet:",dict,optional"`
	Req string  `parquet:",dict"`
}

// skipNames is the vocabulary of a generated column. Name 0 is "hit"; its share is the filter's
// selectivity.
func skipName(rng *rand.Rand, hitRate float64) string {
	if rng.Float64() < hitRate {
		return "hit"
	}
	return fmt.Sprintf("name-%d", rng.Intn(60))
}

func genSkipTraces(rng *rand.Rand, traces int, hitRate, nullRate float64) []skipTrace {
	out := make([]skipTrace, traces)
	for i := range out {
		for range 1 + rng.Intn(3) {
			var res skipResource
			for range 1 + rng.Intn(3) {
				var sc skipScope
				for range 1 + rng.Intn(150) {
					sp := skipSpan{Status: int32(rng.Intn(3))}
					if rng.Float64() >= nullRate {
						s := skipName(rng, hitRate)
						sp.Name = &s
					}
					sc.Spans = append(sc.Spans, sp)
				}
				res.Scopes = append(res.Scopes, sc)
			}
			out[i].Resources = append(out[i].Resources, res)
		}
	}
	return out
}

func writeSkipFile[T any](t testing.TB, rows []T, opts ...parquet.WriterOption) *parquet.File {
	t.Helper()
	buf := new(bytes.Buffer)
	opts = append([]parquet.WriterOption{parquet.MaxRowsPerRowGroup(int64(len(rows)/3 + 1))}, opts...)
	w := parquet.NewGenericWriter[T](buf, opts...)
	_, err := w.Write(rows)
	require.NoError(t, err)
	require.NoError(t, w.Close())
	f, err := parquet.OpenFile(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
	require.NoError(t, err)
	return f
}

type skipRun struct {
	hits  []dictHit
	stats PredicateStats
}

func runSkipIterator(t testing.TB, f *parquet.File, column, maxDef int, pred Predicate, mode DictSkipMode, seekStep int32) skipRun {
	t.Helper()
	it := NewSyncIterator(context.TODO(), f.RowGroups(), column, SyncIteratorOptSelectAs("v"),
		SyncIteratorOptMaxDefinitionLevel(maxDef), SyncIteratorOptPredicate(pred), SyncIteratorOptDictSkip(mode))
	defer it.Close()
	hits := collectHits(t, it, seekStep)
	return skipRun{hits: hits, stats: it.Stats()}
}

// TestDictSkipIteratorMatchesScalar: through a real SyncIterator over real parquet files, every
// implementation returns the rows, values and stats of the per-slot loop, for Next and for
// SeekTo at several strides.
func TestDictSkipIteratorMatchesScalar(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	regex, err := NewRegexInPredicate([]string{"name-1.*"})
	require.NoError(t, err)

	preds := []Predicate{
		NewStringEqualPredicate("hit"),
		NewStringInPredicate([]string{"hit", "name-3"}),
		NewStringInPredicate([]string{"hit", "name-3", "name-4", "name-5", "name-6"}), // too many for the kernel
		NewStringNotEqualPredicate("hit"),
		NewStringEqualPredicate("missing"),
		regex,
		NewNilValuePredicate(),
		NewIncludeNilStringEqualPredicate([]byte("hit")), // keeps nulls
	}

	nested := writeSkipFile(t, genSkipTraces(rng, 300, 0.002, 0.1), parquet.PageBufferSize(4096))
	sparse := writeSkipFile(t, genSkipTraces(rng, 300, 0.05, 0.95), parquet.PageBufferSize(4096))

	flatRows := make([]skipFlatRow, 20000)
	for i := range flatRows {
		flatRows[i].Req = skipName(rng, 0.003)
		if rng.Float64() >= 0.15 {
			s := skipName(rng, 0.003)
			flatRows[i].Opt = &s
		}
	}
	flat := writeSkipFile(t, flatRows, parquet.PageBufferSize(4096))

	columns := []struct {
		name          string
		file          *parquet.File
		index, maxDef int
	}{
		{"nested/name", nested, 0, 4},
		{"sparse/name", sparse, 0, 4},
		{"flat/optional", flat, 0, 1},
		{"flat/required", flat, 1, 0},
	}

	for _, col := range columns {
		for _, pred := range preds {
			for _, step := range []int32{0, 3, 40, 500} {
				name := fmt.Sprintf("%s/%s/seek=%d", col.name, pred, step)
				t.Run(name, func(t *testing.T) {
					want := runSkipIterator(t, col.file, col.index, col.maxDef, pred, DictSkipOff, step)
					for _, mode := range dictSkipModes()[1:] {
						got := runSkipIterator(t, col.file, col.index, col.maxDef, pred, mode, step)
						require.Equal(t, want.hits, got.hits, mode.String())
						require.Equal(t, want.stats, got.stats, mode.String())
					}
				})
			}
		}
	}
}

// TestDictSkipIteratorEngages: the iterator-level benchmarks only mean something if the
// kernel is in the path.
func TestDictSkipIteratorEngages(t *testing.T) {
	rng := rand.New(rand.NewSource(4))
	f := writeSkipFile(t, genSkipTraces(rng, 300, 0.002, 0.1), parquet.PageBufferSize(4096))

	for _, mode := range dictSkipModes()[1:] {
		it := NewSyncIterator(context.TODO(), f.RowGroups(), 0, SyncIteratorOptSelectAs("v"),
			SyncIteratorOptMaxDefinitionLevel(4), SyncIteratorOptPredicate(NewStringEqualPredicate("hit")), SyncIteratorOptDictSkip(mode))
		res, err := it.Next()
		require.NoError(t, err)
		require.NotNil(t, res)
		require.True(t, it.dictPageReader.active)
		require.True(t, it.dictPageReader.skipOK)
		require.Greater(t, it.dictPageReader.retry.at, 0, "skip was never attempted")
		it.Close()
	}
}
