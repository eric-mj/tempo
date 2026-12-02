//go:build goexperiment.simd && arm64

package parquetquery

import "simd/archsimd"

// skipSIMD is intSkipKernel.skipBatch with the block tests done on NEON.
func (k *intSkipKernel) skipSIMD(st *dictSkipState, seek *RowNumber, seekDef int) {
	maxDef := archsimd.BroadcastUint8x16(k.maxDef)
	vlo := archsimd.BroadcastInt64x2(k.lo)
	vspan := archsimd.BroadcastUint64x2(k.span)

	for st.slot+dictSkipBlock <= k.slots {
		n := dictSkipBlock
		var present, rep int
		var ok bool
		if st.slot+dictSkipWide <= k.slots {
			present, rep, ok = k.block64(st.slot, st.index, maxDef, vlo, vspan)
			if ok {
				n = dictSkipWide
			}
		}
		if !ok {
			present, rep, ok = k.block16(st.slot, st.index, maxDef, vlo, vspan)
			if !ok {
				return
			}
		}
		if !k.commit(st, n, present, rep, seek, seekDef) {
			return
		}
	}
}

// inRange8 reports, per lane, whether any of 8 values is in the range: one subtraction and one
// unsigned compare per register.
func inRange8(v []int64, vlo archsimd.Int64x2, vspan archsimd.Uint64x2) archsimd.Mask64x2 {
	a := archsimd.LoadInt64x2(v).Sub(vlo).ToBits().LessEqual(vspan)
	b := archsimd.LoadInt64x2(v[2:]).Sub(vlo).ToBits().LessEqual(vspan)
	c := archsimd.LoadInt64x2(v[4:]).Sub(vlo).ToBits().LessEqual(vspan)
	d := archsimd.LoadInt64x2(v[6:]).Sub(vlo).ToBits().LessEqual(vspan)
	return a.Or(b).Or(c).Or(d)
}

func anyLane(m archsimd.Mask64x2) bool {
	x := m.ToInt64x2()
	return x.GetElem(0)|x.GetElem(1) != 0
}

// block16 reads all 16 values after idx, even when some of those slots are null, so a match
// just past a block with nulls only makes it conservative.
func (k *intSkipKernel) block16(slot, idx int, maxDef archsimd.Uint8x16, vlo archsimd.Int64x2, vspan archsimd.Uint64x2) (present, rep int, ok bool) {
	if idx+16 > len(k.values) {
		return 0, 0, false
	}
	present, rep, ok = k.levels16(slot, maxDef)
	if !ok {
		return 0, 0, false
	}
	vs := k.values[idx : idx+16]
	if anyLane(inRange8(vs, vlo, vspan).Or(inRange8(vs[8:], vlo, vspan))) {
		return 0, 0, false
	}
	return present, rep, true
}

func (k *intSkipKernel) block64(slot, idx int, maxDef archsimd.Uint8x16, vlo archsimd.Int64x2, vspan archsimd.Uint64x2) (present, rep int, ok bool) {
	if idx+64 > len(k.values) {
		return 0, 0, false
	}
	present, rep, ok = k.levels64(slot, maxDef)
	if !ok {
		return 0, 0, false
	}
	vs := k.values[idx : idx+64]
	m := inRange8(vs, vlo, vspan).
		Or(inRange8(vs[8:], vlo, vspan)).
		Or(inRange8(vs[16:], vlo, vspan)).
		Or(inRange8(vs[24:], vlo, vspan)).
		Or(inRange8(vs[32:], vlo, vspan)).
		Or(inRange8(vs[40:], vlo, vspan)).
		Or(inRange8(vs[48:], vlo, vspan)).
		Or(inRange8(vs[56:], vlo, vspan))
	if anyLane(m) {
		return 0, 0, false
	}
	return present, rep, true
}

// levels16 is dictSkipKernel.levelsScalar for 16 slots on NEON.
func (k *dictSkipKernel) levels16(slot int, maxDef archsimd.Uint8x16) (present, rep int, ok bool) {
	if k.rep != nil {
		r := archsimd.LoadUint8x16(k.rep[slot:])
		rep = int(k.rep[slot])
		if r.Xor(archsimd.BroadcastUint8x16(k.rep[slot])).ReduceMax() != 0 {
			return 0, 0, false
		}
	}

	present = 16
	if k.def != nil {
		d := archsimd.LoadUint8x16(k.def[slot:])
		present = -int(d.Equal(maxDef).ToInt8x16().ReduceSum())
		if rep > 0 && int(d.ReduceMin()) < rep {
			return 0, 0, false
		}
	}
	if present < 16 && k.matchNull {
		return 0, 0, false
	}
	return present, rep, true
}

// levels64 is levels16 over four vectors, with one reduction per test instead of four.
func (k *dictSkipKernel) levels64(slot int, maxDef archsimd.Uint8x16) (present, rep int, ok bool) {
	if k.rep != nil {
		rs := k.rep[slot : slot+64]
		rep = int(rs[0])
		r0 := archsimd.BroadcastUint8x16(rs[0])
		x := archsimd.LoadUint8x16(rs).Xor(r0).
			Or(archsimd.LoadUint8x16(rs[16:]).Xor(r0)).
			Or(archsimd.LoadUint8x16(rs[32:]).Xor(r0)).
			Or(archsimd.LoadUint8x16(rs[48:]).Xor(r0))
		if x.ReduceMax() != 0 {
			return 0, 0, false
		}
	}

	present = 64
	if k.def != nil {
		ds := k.def[slot : slot+64]
		d0 := archsimd.LoadUint8x16(ds)
		d1 := archsimd.LoadUint8x16(ds[16:])
		d2 := archsimd.LoadUint8x16(ds[32:])
		d3 := archsimd.LoadUint8x16(ds[48:])
		cnt := d0.Equal(maxDef).ToInt8x16().
			Add(d1.Equal(maxDef).ToInt8x16()).
			Add(d2.Equal(maxDef).ToInt8x16()).
			Add(d3.Equal(maxDef).ToInt8x16())
		present = -int(cnt.ReduceSum())
		if rep > 0 && int(d0.Min(d1).Min(d2).Min(d3).ReduceMin()) < rep {
			return 0, 0, false
		}
	}
	if present < 64 && k.matchNull {
		return 0, 0, false
	}
	return present, rep, true
}
