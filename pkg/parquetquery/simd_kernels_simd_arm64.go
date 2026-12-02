//go:build goexperiment.simd && arm64

package parquetquery

import "simd/archsimd"

// firstInt64BetweenSIMD is firstInt64Between, testing 8 values per step on NEON (2 lanes of
// int64 per register). A step that reports a candidate is rescanned in scalar, so the SIMD part
// only has to be conservative.
func firstInt64BetweenSIMD(vals []int64, lo, hi int64) int {
	vlo := archsimd.BroadcastInt64x2(lo)
	vhi := archsimd.BroadcastInt64x2(hi)

	i := 0
	for ; i+8 <= len(vals); i += 8 {
		v := vals[i : i+8]
		a := archsimd.LoadInt64x2(v)
		b := archsimd.LoadInt64x2(v[2:])
		c := archsimd.LoadInt64x2(v[4:])
		d := archsimd.LoadInt64x2(v[6:])
		m := a.GreaterEqual(vlo).And(a.LessEqual(vhi)).
			Or(b.GreaterEqual(vlo).And(b.LessEqual(vhi))).
			Or(c.GreaterEqual(vlo).And(c.LessEqual(vhi))).
			Or(d.GreaterEqual(vlo).And(d.LessEqual(vhi)))
		x := m.ToInt64x2()
		if x.GetElem(0)|x.GetElem(1) == 0 {
			continue
		}
		if j := firstInt64Between(v, lo, hi); j < len(v) {
			return i + j
		}
	}
	return i + firstInt64Between(vals[i:], lo, hi)
}

// rnLaneMask[d] has lanes 0..d of the 8-lane row number set, split into low and high halves.
var rnLaneMaskLo, rnLaneMaskHi = func() (lo, hi [8][4]int32) {
	for d := range 8 {
		for lane := 0; lane <= d; lane++ {
			if lane < 4 {
				lo[d][lane] = -1
			} else {
				hi[d][lane-4] = -1
			}
		}
	}
	return lo, hi
}()

// equalRowNumberSIMD is EqualRowNumber with the row numbers compared as two NEON registers.
func equalRowNumberSIMD(upToDefinitionLevel int, a, b RowNumber) bool {
	al := archsimd.LoadInt32x4Array((*[4]int32)(a[0:4]))
	bl := archsimd.LoadInt32x4Array((*[4]int32)(b[0:4]))
	diff := al.NotEqual(bl).ToInt32x4().And(archsimd.LoadInt32x4Array(&rnLaneMaskLo[upToDefinitionLevel]))
	if upToDefinitionLevel >= 4 {
		ah := archsimd.LoadInt32x4Array((*[4]int32)(a[4:8]))
		bh := archsimd.LoadInt32x4Array((*[4]int32)(b[4:8]))
		diff = diff.Or(ah.NotEqual(bh).ToInt32x4().And(archsimd.LoadInt32x4Array(&rnLaneMaskHi[upToDefinitionLevel])))
	}
	return diff.ReduceMin() == 0
}
