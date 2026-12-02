package parquetquery

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/parquet-go/parquet-go"
	"github.com/stretchr/testify/require"
)

// intReadModes are the typed reader's implementations. IntReadOff is the generic path and the
// reference for the rest.
func intReadModes() []IntReadMode {
	modes := []IntReadMode{IntReadOff, IntReadTyped, IntReadBatch}
	if simdAvailable {
		modes = append(modes, IntReadSIMD)
	}
	return modes
}

// --- kernel level -----------------------------------------------------------------------

const (
	testIntLo = 100
	testIntHi = 200
)

// genIntPage makes an intSkipKernel over the levels genDictPage generates. A "hit" slot of that
// page, one whose index is below nHits, gets a value in [testIntLo, testIntHi]; any other gets
// one outside it.
func genIntPage(rng *rand.Rand, p dictPageParams) *intSkipKernel {
	d, _ := genDictPage(rng, p)
	k := &intSkipKernel{dictSkipKernel: *d, lo: testIntLo, span: testIntHi - testIntLo}
	k.indexes = nil
	k.values = make([]int64, len(d.indexes))
	for i, idx := range d.indexes {
		switch {
		case int(idx) < p.nHits:
			k.values[i] = testIntLo + rng.Int63n(testIntHi-testIntLo+1)
		case rng.Intn(2) == 0:
			k.values[i] = rng.Int63n(testIntLo)
		default:
			k.values[i] = testIntHi + 1 + rng.Int63n(1000)
		}
	}
	return k
}

// scanIntPage is nextMatchedInt run to the end of a page with no iterator around it.
func scanIntPage(k *intSkipKernel, mode IntReadMode, start RowNumber, seek *RowNumber, seekDef int) (res scanResult, skipped int) {
	st := dictSkipState{rn: start}
	var hits []scanHit
	var retry dictSkipRetry
	retry.reset()

	for st.slot < k.slots {
		if mode >= IntReadBatch && st.slot >= retry.at {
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

		present := byte(def) == k.maxDef && st.index < len(k.values)
		var x int64
		if present {
			x = k.values[st.index]
			st.index++
		}

		if seek != nil && rowNumberBefore(seekDef, &st.rn, seek) {
			continue
		}
		st.inspected++
		if !present || uint64(x-k.lo) > k.span {
			continue
		}
		hits = append(hits, scanHit{slot: slot, rn: st.rn})
	}
	return scanResult{hits: hits, slot: st.slot, index: st.index, rn: st.rn, inspected: st.inspected}, skipped
}

func TestIntSkipKernelMatchesScalar(t *testing.T) {
	rng := rand.New(rand.NewSource(11))

	for iter := 0; iter < 3000; iter++ {
		maxRep := rng.Intn(4)
		maxDef := 0
		if rng.Intn(4) != 0 {
			maxDef = max(maxRep, 1) + rng.Intn(3)
		} else if maxRep > 0 {
			maxRep = 0
		}
		p := dictPageParams{
			slots:       rng.Intn(400),
			maxRep:      maxRep,
			maxDef:      maxDef,
			resetEvery:  []int{0, 1, 3, 50, 1000}[rng.Intn(5)],
			nullRate:    []float64{0, 0.02, 0.3, 1}[rng.Intn(4)],
			dictSize:    2,
			nHits:       rng.Intn(2),
			hitRate:     []float64{0, 0.001, 0.05, 0.5, 1}[rng.Intn(5)],
			maxDefLevel: []int{maxDef, MaxDefinitionLevel}[rng.Intn(2)],
		}
		seed := rng.Int63()

		start := EmptyRowNumber()
		start[0] = int32(rng.Intn(1000))

		var seek *RowNumber
		seekDef := rng.Intn(min(p.maxDefLevel, 3) + 1)
		if rng.Intn(2) == 0 && p.slots > 0 {
			ref := genIntPage(rand.New(rand.NewSource(seed)), p)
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

		run := func(mode IntReadMode) scanResult {
			res, _ := scanIntPage(genIntPage(rand.New(rand.NewSource(seed)), p), mode, start, seek, seekDef)
			return res
		}

		want := run(IntReadTyped)
		for _, mode := range intReadModes()[2:] {
			require.Equal(t, want, run(mode), "iter=%d mode=%s params=%+v seek=%v seekDef=%d", iter, mode, p, seek, seekDef)
		}
	}
}

func TestIntSkipKernelSkips(t *testing.T) {
	rng := rand.New(rand.NewSource(12))
	shapes := map[string]dictPageParams{
		"flat":     {slots: 10000, dictSize: 2, nHits: 1, hitRate: 0.001, maxDefLevel: MaxDefinitionLevel},
		"optional": {slots: 10000, maxDef: 1, nullRate: 0.1, dictSize: 2, nHits: 1, hitRate: 0.001, maxDefLevel: MaxDefinitionLevel},
		"span":     {slots: 10000, maxRep: 3, maxDef: 3, resetEvery: 200, dictSize: 2, nHits: 1, hitRate: 0.001, maxDefLevel: MaxDefinitionLevel},
	}
	for name, p := range shapes {
		for _, mode := range intReadModes()[2:] {
			t.Run(fmt.Sprintf("%s/%s", name, mode), func(t *testing.T) {
				k := genIntPage(rng, p)
				_, skipped := scanIntPage(k, mode, EmptyRowNumber(), nil, 0)
				require.Greater(t, skipped, k.slots/2, "kernel skipped under half the page")
			})
		}
	}
}

// --- iterator level ---------------------------------------------------------------------

type intFlatRow struct {
	Req   int64  `parquet:",delta"`
	Plain int64  ``
	Opt   *int64 `parquet:",optional"`
	U     uint64 `parquet:",delta"`
}

type intSpan struct {
	Dur int64  `parquet:",delta"`
	Opt *int64 `parquet:",optional"`
}

type intScope struct{ Spans []intSpan }
type intResource struct{ Scopes []intScope }
type intTrace struct{ Resources []intResource }

// skewedDuration is heavy-tailed like a span duration, so quantiles make useful thresholds.
func skewedDuration(rng *rand.Rand) int64 {
	return int64(math.Exp(rng.NormFloat64()*1.5 + 10))
}

func genIntTraces(rng *rand.Rand, traces int, nullRate float64) []intTrace {
	out := make([]intTrace, traces)
	for i := range out {
		for range 1 + rng.Intn(3) {
			var res intResource
			for range 1 + rng.Intn(3) {
				var sc intScope
				for range 1 + rng.Intn(150) {
					sp := intSpan{Dur: skewedDuration(rng)}
					if rng.Float64() >= nullRate {
						v := skewedDuration(rng)
						sp.Opt = &v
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

type intHit struct {
	rn   RowNumber
	v    parquet.Value
	null bool
}

type intRun struct {
	hits  []intHit
	stats PredicateStats
}

func runIntIterator(t testing.TB, f *parquet.File, column, maxDef int, pred Predicate, mode IntReadMode, seekStep int32) intRun {
	t.Helper()
	it := NewSyncIterator(context.TODO(), f.RowGroups(), column, SyncIteratorOptSelectAs("v"),
		SyncIteratorOptMaxDefinitionLevel(maxDef), SyncIteratorOptPredicate(pred), SyncIteratorOptIntRead(mode))
	defer it.Close()

	var hits []intHit
	for {
		var res *IteratorResult
		var err error
		if seekStep > 0 && len(hits) > 0 {
			to := EmptyRowNumber()
			to[0] = hits[len(hits)-1].rn[0] + seekStep
			res, err = it.SeekTo(to, 0)
		} else {
			res, err = it.Next()
		}
		require.NoError(t, err)
		if res == nil {
			return intRun{hits: hits, stats: it.Stats()}
		}
		v := res.Entries[0].Value
		hits = append(hits, intHit{rn: res.RowNumber, v: v, null: v.IsNull()})
	}
}

// TestIntReadMatchesGeneric: through a real SyncIterator over real parquet files, every mode
// returns the rows, values (including their levels and column) and stats of the generic path.
func TestIntReadMatchesGeneric(t *testing.T) {
	rng := rand.New(rand.NewSource(13))

	flatRows := make([]intFlatRow, 30000)
	for i := range flatRows {
		flatRows[i] = intFlatRow{Req: skewedDuration(rng), Plain: skewedDuration(rng), U: uint64(skewedDuration(rng))}
		if rng.Float64() >= 0.2 {
			v := skewedDuration(rng)
			flatRows[i].Opt = &v
		}
	}
	flat := writeSkipFile(t, flatRows, parquet.PageBufferSize(4096))
	nested := writeSkipFile(t, genIntTraces(rng, 200, 0.1), parquet.PageBufferSize(4096))
	sparse := writeSkipFile(t, genIntTraces(rng, 200, 0.95), parquet.PageBufferSize(4096))

	columns := []struct {
		name          string
		file          *parquet.File
		index, maxDef int
		engages       bool
	}{
		{"flat/required-delta", flat, 0, 0, true},
		{"flat/required-plain", flat, 1, 0, true},
		{"flat/optional", flat, 2, 1, true},
		{"flat/uint64", flat, 3, 0, true},
		{"nested/required", nested, 0, 3, true},
		{"nested/optional", nested, 1, 4, true},
		{"sparse/optional", sparse, 1, 4, true},
	}

	preds := []Predicate{
		NewIntGreaterEqualPredicate(30000), // a few percent
		NewIntGreaterEqualPredicate(300000),
		NewIntGreaterPredicate(30000),
		NewIntLessEqualPredicate(8000),
		NewIntLessPredicate(8000),
		NewIntBetweenPredicate(20000, 25000),
		NewIntBetweenPredicate(0, math.MaxInt64), // everything
		NewIntBetweenPredicate(5, 4),             // nothing
		NewIntEqualPredicate(22026),
		NewIntGreaterPredicate(math.MaxInt64),
		NewIntLessPredicate(math.MinInt64),
		NewIntNotEqualPredicate(22026),          // not a range: generic path
		NewIntInPredicate([]int64{22026, 8103}), // not a range: generic path
		NewIntLessEqualPredicate(math.MaxInt64), // everything, including negatives
		NewIntGreaterEqualPredicate(math.MinInt64),
	}

	for _, col := range columns {
		for _, pred := range preds {
			for _, step := range []int32{0, 3, 40, 500} {
				t.Run(fmt.Sprintf("%s/%s/seek=%d", col.name, pred, step), func(t *testing.T) {
					want := runIntIterator(t, col.file, col.index, col.maxDef, pred, IntReadOff, step)
					for _, mode := range intReadModes()[1:] {
						got := runIntIterator(t, col.file, col.index, col.maxDef, pred, mode, step)
						require.Equal(t, want.hits, got.hits, mode.String())
						require.Equal(t, want.stats, got.stats, mode.String())
					}
				})
			}
		}
	}
}

// TestIntReadEngages: the benchmarks only mean something if the typed reader is in the path,
// and it must stay out of the way of predicates it can't serve.
func TestIntReadEngages(t *testing.T) {
	rng := rand.New(rand.NewSource(14))
	f := writeSkipFile(t, genIntTraces(rng, 200, 0.1), parquet.PageBufferSize(4096))

	engaged := func(pred Predicate, mode IntReadMode) bool {
		it := NewSyncIterator(context.TODO(), f.RowGroups(), 0, SyncIteratorOptSelectAs("v"),
			SyncIteratorOptMaxDefinitionLevel(3), SyncIteratorOptPredicate(pred), SyncIteratorOptIntRead(mode))
		defer it.Close()
		res, err := it.Next()
		require.NoError(t, err)
		require.NotNil(t, res)
		return it.intPageReader.active
	}

	for _, mode := range intReadModes()[1:] {
		require.True(t, engaged(NewIntGreaterEqualPredicate(30000), mode), mode.String())
		require.False(t, engaged(NewIntNotEqualPredicate(5), mode), "not a range")
	}
	require.False(t, engaged(NewIntGreaterEqualPredicate(30000), IntReadOff))
}
