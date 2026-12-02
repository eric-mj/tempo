package parquetquery

import "os"

// Dictionary skip: an experiment layered on dictionary pushdown (see dict_pushdown.go).
//
// With pushdown a page is served from its definition levels, repetition levels and dictionary
// indexes, but nextMatchedValue still visits every slot: it advances the row number, looks the
// index up in the match table, and moves on. For a selective filter nearly every slot is a miss.
//
// The kernel here skips a whole block of slots at once when it can prove the block has no match:
//
//   - at most dictSkipMaxHits dictionary entries match the filter (the usual equality filter has
//     one), so "does this block hold a match" is "does any index equal one of these few values";
//   - every slot in the block has the same repetition level R, so the row number after the block
//     is closed-form: level R advances by the block length, and the deeper levels are set by the
//     last slot's definition level, exactly as RowNumber.Next would have left them.
//
// Anything else (a hit, mixed repetition levels, a null the filter keeps, a seek target inside
// the block, a short tail) is left to the per-slot loop, which is unchanged. Skipping is therefore
// always exact, and the implementations differ only in speed.

// DictSkipMode selects how nextMatchedValue skips blocks of non-matching slots.
type DictSkipMode uint8

const (
	// DictSkipOff is the existing per-slot loop. It is the default.
	DictSkipOff DictSkipMode = iota
	// DictSkipBatch skips blocks using plain Go loops. It isolates the gain from batching.
	DictSkipBatch
	// DictSkipSIMD skips blocks using simd/archsimd. It needs GOEXPERIMENT=simd on arm64.
	DictSkipSIMD
)

func (m DictSkipMode) String() string {
	switch m {
	case DictSkipOff:
		return "scalar"
	case DictSkipBatch:
		return "batch"
	case DictSkipSIMD:
		return "simd"
	default:
		return "unknown"
	}
}

// DictSkipAvailable reports whether the mode can run in this build.
func DictSkipAvailable(m DictSkipMode) bool {
	return m != DictSkipSIMD || simdAvailable
}

// defaultDictSkipMode is what new iterators use. It exists so a whole query benchmark can be
// switched with an environment variable: TEMPO_PQ_DICT_SKIP=batch|simd.
var defaultDictSkipMode = dictSkipModeFromEnv()

func dictSkipModeFromEnv() DictSkipMode {
	switch os.Getenv("TEMPO_PQ_DICT_SKIP") {
	case "batch":
		return DictSkipBatch
	case "simd":
		if simdAvailable {
			return DictSkipSIMD
		}
	}
	return DictSkipOff
}

const (
	dictSkipBlock   = 16 // narrow block, also the retry distance after a failed attempt
	dictSkipWide    = 64 // wide block, tried first
	dictSkipMaxHits = 4  // most matching dictionary entries the kernel can look for
	dictSkipMaxGap  = 1024
)

// dictSkipRetry decides when a skip is next worth trying. A failed attempt costs about a block
// of work, which is pure overhead when matches are dense or the repetition levels never hold
// still, so the distance to the next attempt doubles after each failure and resets once a skip
// gets somewhere.
type dictSkipRetry struct {
	at, gap int
}

func (r *dictSkipRetry) reset() { r.at, r.gap = 0, dictSkipBlock }

// update is called after an attempt that moved the cursor from slot from to slot to.
func (r *dictSkipRetry) update(from, to int) {
	if to-from >= dictSkipBlock {
		r.gap = dictSkipBlock
	} else {
		r.gap = min(r.gap*2, dictSkipMaxGap)
	}
	r.at = to + r.gap
}

// dictSkipKernel holds the data one skip run reads. It is plain slices and scalars so the kernel
// can be driven and benchmarked without a parquet file.
type dictSkipKernel struct {
	// Page: one entry per slot (present or null). def and rep are nil when the column has none.
	def, rep []byte
	indexes  []int32 // dictionary index per present value
	slots    int

	// Chunk.
	hits        [dictSkipMaxHits]int32
	nHits       int
	maxDef      byte
	maxDefLevel int // the iterator's MaxDefinitionLevel, bounds the row number reset
	matchNull   bool
}

// dictSkipState is the cursor the kernel advances.
type dictSkipState struct {
	slot, index int
	rn          RowNumber
	inspected   int64 // slots passed over that nextMatchedValue would have counted as inspected
}

// setHits records the dictionary entries that match. It reports false, leaving the kernel
// unusable for the chunk, when there are more than dictSkipMaxHits.
func (k *dictSkipKernel) setHits(matches []bool) bool {
	k.nHits = 0
	for i, m := range matches {
		if !m {
			continue
		}
		if k.nHits == dictSkipMaxHits {
			k.nHits = 0
			return false
		}
		k.hits[k.nHits] = int32(i)
		k.nHits++
	}
	return true
}

// skip advances st over as many blocks without a match as it can. seek, when non-nil, is the
// SeekTo target at definition level seekDef. Slots before the target are not counted as
// inspected and slots after it are, so a block is skipped only if it lies wholly on one side.
func (k *dictSkipKernel) skip(mode DictSkipMode, st *dictSkipState, seek *RowNumber, seekDef int) {
	switch mode {
	case DictSkipBatch:
		k.skipBatch(st, seek, seekDef)
	case DictSkipSIMD:
		k.skipSIMD(st, seek, seekDef)
	}
}

func (k *dictSkipKernel) skipBatch(st *dictSkipState, seek *RowNumber, seekDef int) {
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

// blockScalar reports whether the n slots from slot can be skipped, and if so how many of them
// hold a value and what their common repetition level is.
func (k *dictSkipKernel) blockScalar(slot, idx, n int) (present, rep int, ok bool) {
	present, rep, ok = k.levelsScalar(slot, n)
	if !ok {
		return 0, 0, false
	}

	if idx+present > len(k.indexes) {
		return 0, 0, false
	}
	for _, v := range k.indexes[idx : idx+present] {
		for _, h := range k.hits[:k.nHits] {
			if v == h {
				return 0, 0, false
			}
		}
	}
	return present, rep, true
}

// levelsScalar is the part of blockScalar that depends only on the levels: whether the n slots
// from slot share a repetition level and are a shape RowNumber.Next treats as a plain repeat,
// and whether skipping the nulls among them is allowed. It is shared with the typed int reader.
func (k *dictSkipKernel) levelsScalar(slot, n int) (present, rep int, ok bool) {
	if k.rep != nil {
		rs := k.rep[slot : slot+n]
		rep = int(rs[0])
		for _, r := range rs[1:] {
			if int(r) != rep {
				return 0, 0, false
			}
		}
	}

	present = n
	if k.def != nil {
		present = 0
		for _, d := range k.def[slot : slot+n] {
			if d == k.maxDef {
				present++
			}
			if int(d) < rep {
				return 0, 0, false // not a shape RowNumber.Next treats as a plain repeat
			}
		}
	}
	if present < n && k.matchNull {
		return 0, 0, false
	}
	return present, rep, true
}

// commit moves st past a block that blockScalar or its SIMD twin accepted. It reports false
// when a seek target stops the skip, leaving st untouched.
func (k *dictSkipKernel) commit(st *dictSkipState, n, present, rep int, seek *RowNumber, seekDef int) bool {
	lastDef := int(k.maxDef)
	if k.def != nil {
		lastDef = int(k.def[st.slot+n-1])
	}
	rn := st.rn
	advanceRowNumber(&rn, rep, lastDef, n, k.maxDefLevel)

	inspected := int64(n)
	if seek != nil {
		switch {
		case rowNumberBefore(seekDef, &rn, seek):
			inspected = 0 // the whole block is before the target: nextMatchedValue would not count it
		case rowNumberBefore(seekDef, &st.rn, seek):
			return false // the target is inside the block: only the slots after it count
		}
	}

	st.inspected += inspected
	st.rn = rn
	st.slot += n
	st.index += present
	return true
}

// advanceRowNumber is n calls of rn.Next(rep, def, maxDefLevel) for slots that all have
// repetition level rep and whose last has definition level lastDef, given that every slot has
// a definition level of at least rep. Levels above rep are rewritten by every slot and so
// end up as the last slot left them. Levels below rep are not touched by any slot.
func advanceRowNumber(rn *RowNumber, rep, lastDef, n, maxDefLevel int) {
	rn[rep] += int32(n)
	for i := rep + 1; i <= lastDef; i++ {
		rn[i] = 0
	}
	for i := lastDef + 1; i < len(rn) && i <= maxDefLevel; i++ {
		rn[i] = -1
	}
}

// rowNumberBefore reports whether a sorts before b, looking at levels 0 through level.
func rowNumberBefore(level int, a, b *RowNumber) bool {
	for i := 0; i <= level; i++ {
		if a[i] < b[i] {
			return true
		}
		if a[i] > b[i] {
			return false
		}
	}
	return false
}
