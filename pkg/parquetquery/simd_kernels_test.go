package parquetquery

import (
	"math/rand"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestFirstInt64BetweenMatchesScalar(t *testing.T) {
	if !simdAvailable {
		t.Skip("needs GOEXPERIMENT=simd on arm64")
	}
	rng := rand.New(rand.NewSource(5))

	for iter := 0; iter < 5000; iter++ {
		vals := make([]int64, rng.Intn(100))
		spread := []int64{3, 1000, 1 << 40}[rng.Intn(3)]
		for i := range vals {
			vals[i] = rng.Int63n(spread) - spread/2
		}
		lo := rng.Int63n(spread) - spread/2
		hi := lo + rng.Int63n(spread/4+1)

		require.Equal(t, firstInt64Between(vals, lo, hi), firstInt64BetweenSIMD(vals, lo, hi), "vals=%v lo=%d hi=%d", vals, lo, hi)
	}

	// Edges the random data rarely reaches.
	require.Equal(t, 0, firstInt64BetweenSIMD(nil, 0, 1))
	require.Equal(t, 3, firstInt64BetweenSIMD([]int64{9, 9, 9}, 0, 1))
	require.Equal(t, 8, firstInt64BetweenSIMD([]int64{9, 9, 9, 9, 9, 9, 9, 9, 5, 9}, 5, 5))
	require.Equal(t, 7, firstInt64BetweenSIMD([]int64{9, 9, 9, 9, 9, 9, 9, 5, 9, 9}, 5, 5))
	require.Equal(t, 1, firstInt64BetweenSIMD([]int64{-1 << 63, 1<<63 - 1}, 1<<63-1, 1<<63-1))
}

func TestEqualRowNumberSIMDMatchesScalar(t *testing.T) {
	if !simdAvailable {
		t.Skip("needs GOEXPERIMENT=simd on arm64")
	}
	rng := rand.New(rand.NewSource(6))

	for iter := 0; iter < 20000; iter++ {
		a := RowNumber{}
		for i := range a {
			a[i] = int32(rng.Intn(5)) - 1
		}
		b := a
		for range rng.Intn(3) {
			b[rng.Intn(len(b))] = int32(rng.Intn(5)) - 1
		}
		for d := 0; d <= MaxDefinitionLevel; d++ {
			require.Equal(t, EqualRowNumber(d, a, b), equalRowNumberSIMD(d, a, b), "a=%v b=%v d=%d", a, b, d)
		}
	}
}
