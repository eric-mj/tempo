package parquetquery

// Scalar references for two more SIMD experiments. Unlike the dictionary skip kernel they are
// not wired into any iterator: they exist to measure whether the idea is worth the wiring.

// firstInt64Between returns the index of the first value v with lo <= v <= hi, or len(vals)
// if there is none. It is the inner loop a typed page reader would run for IntBetweenPredicate
// on a plain or delta encoded int64 column such as span duration.
func firstInt64Between(vals []int64, lo, hi int64) int {
	for i, v := range vals {
		if v >= lo && v <= hi {
			return i
		}
	}
	return len(vals)
}
