package parquetquery

import (
	"math"

	pq "github.com/parquet-go/parquet-go"
)

// Typed int64 reader: an experiment next to dictionary pushdown (see dict_pushdown.go).
//
// For a required or optional int64 column filtered by a range predicate, the generic path reads
// every page into a []pq.Value (24 bytes a value), then asks the Predicate interface about each.
// This reader serves a non-dictionary page straight from its decoded []int64 and its levels, and
// compares with one subtraction and one unsigned compare per value:
//
//	lo <= v && v <= hi   ==   uint64(v-lo) <= uint64(hi-lo)
//
// It has four levels of ambition, so a benchmark can say where any gain comes from:
//
//	IntReadOff    none: the generic path
//	IntReadTyped  the typed slice and the cheap compare, still one slot at a time
//	IntReadBatch  plus skipping whole blocks that hold no match, in plain Go (as dict_skip.go)
//	IntReadSIMD   the same block test on NEON
//
// Only predicates that are exactly a range of int64 qualify, and only if they reject nulls.

// IntReadMode selects how SyncIterator reads non-dictionary int64 pages.
type IntReadMode uint8

const (
	IntReadOff IntReadMode = iota
	IntReadTyped
	IntReadBatch
	IntReadSIMD
)

func (m IntReadMode) String() string {
	switch m {
	case IntReadOff:
		return "scalar"
	case IntReadTyped:
		return "typed"
	case IntReadBatch:
		return "batch"
	case IntReadSIMD:
		return "simd"
	default:
		return "unknown"
	}
}

// IntReadAvailable reports whether the mode can run in this build.
func IntReadAvailable(m IntReadMode) bool {
	return m != IntReadSIMD || simdAvailable
}

// int64Range returns the inclusive range that p keeps, if p is exactly such a range.
func int64Range(p Predicate) (lo, hi int64, ok bool) {
	switch p := p.(type) {
	case *IntBetweenPredicate:
		return p.min, p.max, p.min <= p.max
	case IntEqualPredicate:
		return p.value, p.value, true
	case IntGreaterEqualPredicate:
		return p.value, math.MaxInt64, true
	case IntGreaterPredicate:
		return p.value + 1, math.MaxInt64, p.value != math.MaxInt64
	case IntLessEqualPredicate:
		return math.MinInt64, p.value, true
	case IntLessPredicate:
		return math.MinInt64, p.value - 1, p.value != math.MinInt64
	}
	return 0, 0, false
}

// intSkipKernel is dictSkipKernel with a range test on values instead of an index lookup.
// It borrows the embedded kernel's levels, state and commit; indexes and hits stay unused.
type intSkipKernel struct {
	dictSkipKernel
	values []int64
	lo     int64
	span   uint64 // hi - lo, so that uint64(v-lo) <= span is lo <= v <= hi
}

func (k *intSkipKernel) skip(mode IntReadMode, st *dictSkipState, seek *RowNumber, seekDef int) {
	switch mode {
	case IntReadBatch:
		k.skipBatch(st, seek, seekDef)
	case IntReadSIMD:
		k.skipSIMD(st, seek, seekDef)
	}
}

func (k *intSkipKernel) skipBatch(st *dictSkipState, seek *RowNumber, seekDef int) {
	for st.slot+dictSkipBlock <= k.slots {
		n := dictSkipBlock
		var present, rep int
		var ok bool
		if st.slot+dictSkipWide <= k.slots {
			present, rep, ok = k.blockScalar(st.slot, st.index, dictSkipWide)
			if ok {
				n = dictSkipWide
			}
		}
		if !ok {
			present, rep, ok = k.blockScalar(st.slot, st.index, dictSkipBlock)
			if !ok {
				return
			}
		}
		if !k.commit(st, n, present, rep, seek, seekDef) {
			return
		}
	}
}

// blockScalar is dictSkipKernel.blockScalar with the match test on the values themselves.
func (k *intSkipKernel) blockScalar(slot, idx, n int) (present, rep int, ok bool) {
	present, rep, ok = k.levelsScalar(slot, n)
	if !ok || idx+present > len(k.values) {
		return 0, 0, false
	}
	for _, v := range k.values[idx : idx+present] {
		if uint64(v-k.lo) <= k.span {
			return 0, 0, false
		}
	}
	return present, rep, true
}

// intPageReader serves a non-dictionary int64 page from its values and levels.
type intPageReader struct {
	mode IntReadMode

	// For the iterator, set once by configure.
	enabled bool
	lo      int64
	span    uint64

	// For the current chunk, set by setChunk.
	chunkOK bool
	maxDef  byte

	// For the current page, set by setPage.
	active    bool
	column    int
	values    []int64
	defLevels []byte
	repLevels []byte
	slot      int
	index     int
	value     pq.Value

	retry  dictSkipRetry
	kernel intSkipKernel
}

// configure decides, once, whether the iterator can use the reader at all.
func (r *intPageReader) configure(filter Predicate, kind pq.Kind) {
	r.enabled = false
	if r.mode == IntReadOff || filter == nil || kind != pq.Int64 {
		return
	}
	lo, hi, ok := int64Range(filter)
	if !ok || filter.KeepValue(predicateNullValue()) {
		return // not a plain range, or it keeps nulls, which the reader does not return
	}
	r.enabled, r.lo, r.span = true, lo, uint64(hi-lo)
}

// setChunk is called for every column chunk the iterator considers.
func (r *intPageReader) setChunk(cc pq.ColumnChunk) {
	r.chunkOK = false
	if !r.enabled {
		return
	}
	if maxDef, ok := fileMaxDefinitionLevel(cc); ok {
		r.chunkOK, r.maxDef = true, maxDef
		r.kernel.maxDef = maxDef
	}
}

// setPage points the reader at pg, or deactivates it when pg isn't served here. dictActive
// is whether the dictionary reader already took the page.
func (r *intPageReader) setPage(pg pq.Page, dictActive bool) {
	r.active, r.values, r.defLevels, r.repLevels, r.slot, r.index = false, nil, nil, nil, 0, 0
	if pg == nil || !r.chunkOK || dictActive || pg.Dictionary() != nil {
		return
	}
	data := pg.Data()
	r.values = data.Int64()
	r.defLevels = pg.DefinitionLevels()
	r.repLevels = pg.RepetitionLevels()
	r.column = pg.Column()
	r.active = true

	if r.mode >= IntReadBatch {
		slots := len(r.values)
		if r.defLevels != nil {
			slots = len(r.defLevels)
		}
		k := &r.kernel
		k.def, k.rep, k.values, k.slots, k.lo, k.span = r.defLevels, r.repLevels, r.values, slots, r.lo, r.span
		r.retry.reset()
	}
}

// skipIntMisses is skipMisses for the typed reader.
func (c *SyncIterator) skipIntMisses(seeking bool) {
	r := &c.intPageReader
	st := dictSkipState{slot: r.slot, index: r.index, rn: c.curr}
	var seek *RowNumber
	if seeking {
		seek = &c.seekTo
	}
	r.kernel.maxDefLevel = c.maxDefinitionLevel
	r.kernel.skip(r.mode, &st, seek, c.seekDefinitionLevel)

	r.retry.update(r.slot, st.slot)
	if st.slot == r.slot {
		return
	}
	c.curr = st.rn
	c.currPageN += st.slot - r.slot
	c.stats.InspectedValues += st.inspected
	r.slot, r.index = st.slot, st.index
}

// nextMatchedInt is next's loop for a page served by the typed reader: it advances c.curr over
// every slot and returns the next value in the range, or ok=false once the page is exhausted.
// The value is valid until the next call.
func (c *SyncIterator) nextMatchedInt(seeking bool) (v *pq.Value, ok bool) {
	r := &c.intPageReader
	slots := len(r.values)
	if r.defLevels != nil {
		slots = len(r.defLevels)
	}

	for r.slot < slots {
		if r.mode >= IntReadBatch && r.slot >= r.retry.at {
			c.skipIntMisses(seeking)
			if r.slot >= slots {
				break
			}
		}

		rep, def := 0, int(r.maxDef)
		if r.repLevels != nil {
			rep = int(r.repLevels[r.slot])
		}
		if r.defLevels != nil {
			def = int(r.defLevels[r.slot])
		}
		r.slot++
		c.curr.Next(rep, def, c.maxDefinitionLevel)
		c.currPageN++

		present := byte(def) == r.maxDef && r.index < len(r.values)
		var x int64
		if present {
			x = r.values[r.index]
			r.index++
		}

		if seeking && c.beforeSeekTarget() {
			continue
		}

		c.stats.InspectedValues++
		if !present || uint64(x-r.lo) > r.span {
			continue
		}
		c.stats.KeptValues++

		if c.sampler != nil && !c.sampler.Sample() {
			continue
		}

		r.value = pq.Int64Value(x).Level(rep, def, r.column)
		return &r.value, true
	}
	return nil, false
}
