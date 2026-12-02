#!/usr/bin/env bash
# Local-only A/B/C benchmark for the parquetquery SIMD experiments (arm64, GOEXPERIMENT=simd).
#
#   scripts/bench-simd.sh                     # everything
#   scripts/bench-simd.sh kernel              # layer 1: the dictionary skip kernel
#   scripts/bench-simd.sh int64 | rownumber   # layer 1: the two kernel-only experiments
#   scripts/bench-simd.sh iterator            # layer 2: dictionary skip through SyncIterator over real files
#   scripts/bench-simd.sh intread             # layer 2: typed int64 reader through SyncIterator
#   COUNT=10 BENCHTIME=300ms scripts/bench-simd.sh iterator
#   PROFILE=1 scripts/bench-simd.sh iterator  # also write a CPU profile
#
# Output lands in .cache/bench-simd/<timestamp>/ (git-ignored): raw.txt, benchstat.txt.
# Every benchmark has an impl= sub-benchmark; benchstat puts the impls side by side.
set -euo pipefail

cd "$(dirname "$0")/.."

what="${1:-all}"
count="${COUNT:-6}"
benchtime="${BENCHTIME:-}"

case "$what" in
  kernel)    pattern='BenchmarkDictSkipKernel' ;;
  int64)     pattern='BenchmarkFirstInt64Between' ;;
  rownumber) pattern='BenchmarkEqualRowNumberSIMD' ;;
  iterator)  pattern='BenchmarkDictSkipIterator' ;;
  intread)   pattern='BenchmarkIntRead' ;;
  all)       pattern='BenchmarkDictSkipKernel|BenchmarkFirstInt64Between|BenchmarkEqualRowNumberSIMD|BenchmarkDictSkipIterator|BenchmarkIntRead' ;;
  *) echo "unknown target: $what" >&2; exit 2 ;;
esac

# BENCH overrides the pattern, e.g. BENCH='BenchmarkDictSkipKernel/shape=sparse' to run a slice.
pattern="${BENCH:-$pattern}"

benchstat="$(command -v benchstat || true)"
if [ -z "$benchstat" ] && [ -x "$HOME/go/bin/benchstat" ]; then
  benchstat="$HOME/go/bin/benchstat"
fi
if [ -z "$benchstat" ]; then
  echo "benchstat not found: go install golang.org/x/perf/cmd/benchstat@latest" >&2
  exit 1
fi

out=".cache/bench-simd/$(date +%Y%m%d-%H%M%S)-$what"
mkdir -p "$out"

args=(-run '^$' -bench "$pattern" -benchmem -count "$count" -cpu 1)
if [ -n "$benchtime" ]; then
  args+=(-benchtime "$benchtime")
fi
if [ -n "${PROFILE:-}" ]; then
  args+=(-cpuprofile "$out/cpu.pprof")
fi

{
  echo "# date:   $(date)"
  echo "# cpu:    $(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m)"
  echo "# go:     $(GOEXPERIMENT=simd go version)"
  echo "# simd:   GOEXPERIMENT=simd, simd/archsimd on arm64 NEON (128-bit vectors)"
  echo "# args:   ${args[*]}"
} | tee "$out/header.txt"

GOEXPERIMENT=simd go test ./pkg/parquetquery/ "${args[@]}" -o "$out/parquetquery.test" | tee "$out/raw.txt"

{
  cat "$out/header.txt"
  echo
  "$benchstat" -col /impl "$out/raw.txt"
} | tee "$out/benchstat.txt"

echo
echo "results in $out"
