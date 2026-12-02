//go:build !(goexperiment.simd && arm64)

package parquetquery

// Without GOEXPERIMENT=simd on arm64 the SIMD kernels are not built. These stand-ins keep the
// package compiling; DictSkipAvailable and simdAvailable tell tests and benchmarks to skip them.

const simdAvailable = false

func (k *dictSkipKernel) skipSIMD(st *dictSkipState, seek *RowNumber, seekDef int) {
	k.skipBatch(st, seek, seekDef)
}

func firstInt64BetweenSIMD(vals []int64, lo, hi int64) int {
	return firstInt64Between(vals, lo, hi)
}

func equalRowNumberSIMD(upToDefinitionLevel int, a, b RowNumber) bool {
	return EqualRowNumber(upToDefinitionLevel, a, b)
}

func (k *intSkipKernel) skipSIMD(st *dictSkipState, seek *RowNumber, seekDef int) {
	k.skipBatch(st, seek, seekDef)
}
