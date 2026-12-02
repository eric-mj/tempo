//go:build goexperiment.simd && arm64

package parquetquery

import "simd/archsimd"

const simdAvailable = true

// skipSIMD is skipBatch with the block tests done 16 bytes (or 4 indexes) at a time on NEON.
// Unused hit lanes are -1, which never equals a dictionary index.
func (k *dictSkipKernel) skipSIMD(st *dictSkipState, seek *RowNumber, seekDef int) {
	maxDef := archsimd.BroadcastUint8x16(k.maxDef)
	h0 := archsimd.BroadcastInt32x4(-1)
	h1, h2, h3 := h0, h0, h0
	if k.nHits > 0 {
		h0 = archsimd.BroadcastInt32x4(k.hits[0])
	}
	if k.nHits > 1 {
		h1 = archsimd.BroadcastInt32x4(k.hits[1])
	}
	if k.nHits > 2 {
		h2 = archsimd.BroadcastInt32x4(k.hits[2])
	}
	if k.nHits > 3 {
		h3 = archsimd.BroadcastInt32x4(k.hits[3])
	}

	for st.slot+dictSkipBlock <= k.slots {
		n := dictSkipBlock
		var present, rep int
		var ok bool
		if st.slot+dictSkipWide <= k.slots {
			present, rep, ok = k.block64(st.slot, st.index, maxDef, h0, h1, h2, h3)
			if ok {
				n = dictSkipWide
			}
		}
		if !ok {
			present, rep, ok = k.block16(st.slot, st.index, maxDef, h0, h1, h2, h3)
			if !ok {
				return
			}
		}
		if !k.commit(st, n, present, rep, seek, seekDef) {
			return
		}
	}
}

// hit16 reports, per lane, whether any of 16 indexes equals one of the hit values.
func (k *dictSkipKernel) hit16(is []int32, h0, h1, h2, h3 archsimd.Int32x4) archsimd.Mask32x4 {
	a := archsimd.LoadInt32x4(is)
	b := archsimd.LoadInt32x4(is[4:])
	c := archsimd.LoadInt32x4(is[8:])
	d := archsimd.LoadInt32x4(is[12:])
	m := a.Equal(h0).Or(b.Equal(h0)).Or(c.Equal(h0)).Or(d.Equal(h0))
	if k.nHits > 1 {
		m = m.Or(a.Equal(h1)).Or(b.Equal(h1)).Or(c.Equal(h1)).Or(d.Equal(h1))
	}
	if k.nHits > 2 {
		m = m.Or(a.Equal(h2)).Or(b.Equal(h2)).Or(c.Equal(h2)).Or(d.Equal(h2))
	}
	if k.nHits > 3 {
		m = m.Or(a.Equal(h3)).Or(b.Equal(h3)).Or(c.Equal(h3)).Or(d.Equal(h3))
	}
	return m
}

// block16 is blockScalar for 16 slots. It reads all 16 indexes after idx, even when some of
// those slots are null, so a hit just past a block with nulls only makes it conservative.
func (k *dictSkipKernel) block16(slot, idx int, maxDef archsimd.Uint8x16, h0, h1, h2, h3 archsimd.Int32x4) (present, rep int, ok bool) {
	if idx+16 > len(k.indexes) {
		return 0, 0, false
	}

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

	if k.hit16(k.indexes[idx:], h0, h1, h2, h3).ToInt32x4().ReduceMin() < 0 {
		return 0, 0, false
	}
	return present, rep, true
}

// block64 is block16 over four vectors of levels and sixteen of indexes, with one reduction
// per test instead of four.
func (k *dictSkipKernel) block64(slot, idx int, maxDef archsimd.Uint8x16, h0, h1, h2, h3 archsimd.Int32x4) (present, rep int, ok bool) {
	if idx+64 > len(k.indexes) {
		return 0, 0, false
	}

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

	is := k.indexes[idx : idx+64]
	m := k.hit16(is, h0, h1, h2, h3).
		Or(k.hit16(is[16:], h0, h1, h2, h3)).
		Or(k.hit16(is[32:], h0, h1, h2, h3)).
		Or(k.hit16(is[48:], h0, h1, h2, h3))
	if m.ToInt32x4().ReduceMin() < 0 {
		return 0, 0, false
	}
	return present, rep, true
}
