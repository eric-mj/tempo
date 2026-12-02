# Parquet query matching code

**Session ID:** ses_dd1965403ffebeRENwcGq3v4rq
**Created:** 11/30/2026, 1:43:26 PM
**Updated:** 12/2/2026, 10:43:16 AM

---

## User

Where is the code for iterating data in parquet files to determine if a query matches?

---

## Assistant

I'll search the codebase for it.

---

## Assistant

The code is in two layers: a generic parquet iterator library, and the TraceQL code that builds iterators for each block format.

## 1. Generic iterator library: `pkg/parquetquery/`
- **`iters.go`** has the core machinery:
  - `SyncIterator` (line 460) reads a single column and applies a predicate to each value.
  - `JoinIterator` (line 1085) is an AND across columns at a given definition level.
  - `LeftJoinIterator` (line 1328) has required and optional iterators. Its `GroupPredicate` is what decides whether a group is kept.
  - `UnionIterator` (line 1725) is an OR.
  - The `Iterator` interface is at line 275, and `IteratorResult` at line 183.
- **`predicates.go`** and **`predicates.gen.go`** hold the value predicates, such as string and int equality and regex.
- **`predicate_pruning.go`, `dict_pushdown.go` and `pageindex.go`** skip row groups, pages or dictionary entries without reading the values.
- **`nil_iter.go`** handles null and existence checks.

## 2. TraceQL → iterator tree: `tempodb/encoding/vparquet{4,5}/`
The main file is `block_traceql.go`. `vparquet5` also has `block_traceql_fetch.go`.
- `backendBlock.Fetch` (vparquet5 line 1130) is the entry point. It calls `fetch` (line 1675), which calls `createAllIterator` (line 1748).
- `createAllIterator` builds the tree from the bottom up. Each level turns TraceQL `Condition`s into column iterators:
  - `createSpanIterator` (line 2027), plus `createEventIterator` and `createLinkIterator`
  - `createInstrumentationIterator` (line 2367)
  - `createResourceIterator` (line 2456)
  - `createTraceIterator` (line 2618)
- Collectors implement `KeepGroup`. This is where the code decides whether a span, batch or trace matches:
  - `spanCollector.KeepGroup` (line 3366)
  - `batchCollector.KeepGroup` (line 3605)
  - `traceCollector.KeepGroup` (line 3717)
- `bridgeIterator` and `rebatchIterator` (lines ~1277–1518) reshape the results between layers.
- `spansetIterator.Next` (line 1537) returns the resulting `traceql.Spanset`s to the TraceQL engine.
- `block_traceql_fetch.go` has the span-only variant, `FetchSpans`, `fetchSpans` and `spanOnlyIterator`.

The TraceQL engine then runs its own evaluation, such as spanset filters, on those spansets in `pkg/traceql/engine*.go`.

I can go deeper on any layer, for example how `LeftJoinIterator` advances.

---

## User

Let's look at @pkg/parquetquery/iters.go . Golang has introduced an experimental simd implementation. If we were to use this feature, where might we be able to get some performance improvement by vectorizing our compute?

---

## Assistant

Before answering, I'll check what the predicates and the dictionary pushdown do, since that's where the per-value compute happens.

---

## Assistant

The plan below is based on `iters.go`, `dict_pushdown.go` and `predicates.go`. I haven't run any benchmarks or profiles.

## What's available in your toolchain
Your toolchain is Go 1.27.4, and `GOEXPERIMENT=simd` provides two packages:
- `simd/archsimd` is the low-level package. It has amd64 (128/256/512-bit) and arm64 (NEON, 128-bit) files.
- `simd` is a portable, vector-width-agnostic layer. It falls back to pure Go when no hardware path exists.

Both are experimental and only exist with `GOEXPERIMENT=simd`. Using them would need a build tag such as `//go:build goexperiment.simd` plus a scalar fallback file. The production build and CI would also have to set the experiment. Tempo's code is not SIMD-friendly yet, so I'd start with the places below.

## Where SIMD could help, best candidates first

### 1. The dictionary-pushdown loop, `nextMatchedValue` (`dict_pushdown.go`)
This is the best fit. For each slot it:
- reads `defLevels[slot]` and `repLevels[slot]`
- reads `indexes[i]`
- looks up `matches[index]`
- calls `c.curr.Next(...)`

Selective filters throw away almost every slot. The slots have no data dependency between them except the row-number bookkeeping. A vectorized version would work in blocks of 32 or 64 slots:
- Compare `defLevels` against `maxDef` to get a "present" mask.
- Gather `matches[indexes[...]]` to get a "match" mask. Indexes only exist for present slots, so this needs a compaction or expand step. Alternatively, pre-expand the indexes.
- Run movemask and trailing-zero count to jump straight to the next match.
- Advance `c.curr` in bulk across all-miss blocks.

The row-number update is the hard part. For non-repeated columns (every rep level is 0), advancing is trivially `curr[0] += n`. For repeated columns, the state after a block depends on the last occurrence of each repetition level. It's doable for 1–2 levels, but I'd fall back to scalar for deeper nesting.

### 2. A batched typed-predicate path for fixed-width columns (`next()` plus `predicates.go`)
Today the non-dictionary path does the following:
- `ReadValues` fills a `[]pq.Value` buffer. Each value is a 24-byte struct, so this is array-of-structs.
- `c.curr.Next` runs per value.
- `filter.KeepValue` is an interface call per value.

SIMD can't touch that layout. For int, double and bool columns (duration, start time, status, kind, int and float attributes), the page already exposes typed data through `pg.Data().Int64()` and similar calls. A new optional interface could look like `KeepInt64s(vals []int64, out *Bitmask)`. `IntBetweenPredicate` would implement it as two vector compares. `GenericPredicate[T]` wraps closures, so it can't be vectorized without typed variants.

This probably has the best payoff-to-complexity ratio for duration filters like `duration > 100ms`. It needs the same bitmask-driven row-number advance as item 1, so the two should share that machinery.

### 3. `RowNumber` operations (top of `iters.go`)
`RowNumber` is `[8]int32`, which is exactly one 256-bit register. `EqualRowNumber`, `CompareRowNumbers`, `TruncateRowNumber` and `Preceding` could each become a load, compare, movemask and tzcnt sequence. That would replace the `switch` in `TruncateRowNumber`.

I'm sceptical about the gain:
- The current loops are short, exit early and predict well.
- NEON is only 128-bit, so it needs two registers.
- Loads and stores through memory can erase the benefit.
- On amd64, mixing 256-bit AVX with scalar code has its own costs.

This might give a small win in `JoinIterator` and `LeftJoinIterator` seeks and collects, since they are called per result. I'd benchmark it in isolation before committing to it.

### 4. Lower priority
- **`matchDictionary`:** this runs once per chunk over a small dictionary. `bytes.Equal` and `bytes.Index` are already SIMD in the stdlib. Int dictionaries could be vectorized, but the volume is tiny.
- **`regexPredicate`, `SubstringPredicate`, `ByteInPredicate`:** string work is dominated by stdlib routines or the regexp engine, so there's nothing to gain.
- **`KeyValueGroupPredicate`:** this is a legacy nested `bytes.Equal` loop, not on the TraceQL hot path.

### What won't benefit
`JoinIterator`, `LeftJoinIterator` and `UnionIterator` are control-flow and pointer-chasing code: peeks, seeks and interface calls. SIMD doesn't apply to them. The structural fix would be vectorized execution, where a leaf iterator returns a batch of matches (a selection bitmap plus row numbers) instead of one `*IteratorResult` per match. That's a much larger redesign. It's also the prerequisite for most real SIMD gains, because SIMD needs batches.

## Caveats
- Profile first. Decompression, page decoding in parquet-go and I/O may dominate, and SIMD in `iters.go` can't help with those. Page and chunk pruning already skips much of the work. A pprof of the existing TraceQL block benchmarks would show how much time is in `next()` and `nextMatchedValue`. That caps the gain.
- Results must stay identical, so the existing `iters_test.go` and `dict_pushdown_test.go` tests need to run against both the scalar and SIMD paths.
- Runtime feature checks (for example AVX2) are required on amd64.

## Suggested order
1. Profile the benchmarks and quantify the time in `next()` and `nextMatchedValue`.
2. Prototype item 1 behind a build tag, including a bitmask-based bulk advance of `curr` for non-repeated columns.
3. If the profile justifies it, add item 2's typed batch predicate.
4. Treat item 3 as an isolated microbenchmark experiment.

I can sketch the data flow for item 1 in more detail, for example the bitmask-to-row-number logic. I can also check which benchmarks exist for profiling. Implementing anything would need a switch out of Plan mode.

---

## User

I need a way to benchmark whether these changes make a meaningful improvement. Let's create a local benchmarking tool that can isolate just these parts of the code and allow us to compare the existing code to code accelerated with simd.

---

## Assistant

Plan mode stops me from creating files, so I'll design the benchmark harness here. First I'll look at the existing benchmarks and test helpers so the design fits what's there.

---

## Assistant

I'd build the harness as a layered set of Go benchmarks plus a small A/B runner script, not a separate program. I can't create files in Plan mode, so this is the design, and you'd need to switch agents for me to implement it.

## Constraints
- **Your machine is an Apple M5 Pro (arm64).** Go 1.27's `simd` package supports NEON here, but only at 128 bits. NEON has no gather and no movemask, which my earlier item 1 design leaned on.
  - Results from this laptop will understate what AVX2 or AVX-512 can do. They also won't match production, which is probably amd64 Linux.
  - The harness must therefore be easy to run on an amd64 box too. Reports should include the CPU and which vector width was used.
- **The repo already has the pieces I'd reuse.** In `pkg/parquetquery`:
  - `createFileWith[T]` builds parquet files.
  - `dict_pushdown_test.go` has `oracleHits`, a per-row reference implementation.
  - `BenchmarkEqualRowNumber` and `BenchmarkColumnIterator*` already exist.
- `benchstat` isn't installed. The runner needs `go install golang.org/x/perf/cmd/benchstat@latest`.

## Design: three layers, each answering a different question

### Layer 1: kernel microbenchmarks (does SIMD help in isolation?)
Pull each candidate loop out into a pure function over slices, with a scalar and a SIMD implementation behind the same signature:

| Kernel | Inputs → output |
|---|---|
| `dictScan` (from `nextMatchedValue`) | `defLevels`, `repLevels`, `indexes`, `matches` → next matching slot and row-number state |
| `int64Between` and similar | `[]int64` → match bitmask |
| `RowNumber` ops | `Equal`, `Compare`, `Truncate`, `Preceding` |

The scalar version is a copy of today's loop, written to be behaviour-identical. Layer 2 verifies it.

Benchmarks run both implementations side by side as sub-benchmarks (`.../impl=scalar` and `.../impl=simd`). That lets `benchstat -col /impl` compare them directly. Parameters to sweep:
- **Selectivity:** 0%, 0.1%, 1%, 10%, 50% and 100% of slots match. Dense matches are the likely regression case, so 100% matters as much as 0.1%.
- **Null ratio:** 0%, 10% and 50% of slots null.
- **Dictionary size:** 16, 4k and 64k entries. This affects gather and cache behaviour.
- **Repetition shape:** none (flat), and repeated with an average list length of 1, 4 or 20.
- **Page size:** 1k, 10k and 100k slots, which exercises tail handling.
- **RowNumber ops:** predictable versus random definition level and diff position. Random inputs defeat the branch predictor, which is where a branchless SIMD version could actually win.

Benchmarking details:
- Use fixed-seed data, built outside the timer.
- Call `b.SetBytes(slotBytes)` so results show GB/s and are comparable across sizes.
- Run `-benchmem`.
- Assert that scalar and SIMD outputs are equal in setup, before timing.
- Write results to a package-level sink to defeat dead-code elimination.

### Layer 2: `SyncIterator`-level (how much of the win survives?)
Use real parquet files from `createFileWith`, with synthetic structs that mimic Tempo's column shapes:
- an int64 duration column, plain and delta encoded
- a dictionary-encoded int32 status/kind column
- an optional dictionary string column (span name)
- a repeated, nested key/value attribute column with a definition level around 3–4 and a repetition level of 1

Each is iterated end to end, with `Next()` and with `SeekTo()` at strides of 10 and 500. The seek benchmarks mirror `BenchmarkSyncIteratorSeekTo`.

A package-private switch selects the implementation per iterator, set by the benchmark, with sub-benchmarks `impl=scalar|simd`. This layer shows how much the kernel win shrinks once `makeResult`, the join logic and pooling are in the loop. It's usually much less than the microbenchmark suggests.

To check the switch costs nothing, also run `main` against the branch with the switch off. That comparison should be within noise.

### Layer 3: end-to-end sanity (does it show up in a query?)
Re-run the existing `BenchmarkBackendBlockTraceQL` (queries such as `duration>50ms`) in `vparquet5`, once with SIMD off and once with it on. It needs a real block via `blockForBenchmarks`, so it can't run in CI. It's the final check that the work matters for real queries.

## Correctness gate (runs before any numbers are trusted)
- **Differential tests:** random inputs compare scalar against SIMD. They cover lengths that aren't multiples of the vector width, empty input, all-null, all-match and none-match, and repetition levels deeper than the SIMD path supports.
- **Existing tests under both implementations:** run `TestDictPushdown*` with the switch on and off, using the existing `oracleHits` reference.
- **Fuzz target:** a Go fuzz test on the `dictScan` kernel.

## Layout
Everything goes in `pkg/parquetquery`, so unexported symbols stay reachable:
- `kernels_scalar.go`: the scalar kernels, with no build tag.
- `kernels_simd.go`: the SIMD kernels, tagged `//go:build goexperiment.simd`.
- `kernels_nosimd.go`: tagged `!goexperiment.simd`, with stubs that point at the scalar versions so the package builds with a plain toolchain.
- `kernels_bench_test.go`: layer 1.
- `iters_simd_bench_test.go`: layer 2.
- `kernels_test.go`: the differential and fuzz tests.
- `scripts/bench-simd.sh`: the runner.

The script would:
1. Run `GOEXPERIMENT=simd go test -run '^$' -bench 'Kernel|SIMD' -benchmem -count=10 -cpu=1`.
2. Save the raw output under a timestamped `bench-out/`, with the CPU model and Go version in the header.
3. Pipe the output through `benchstat -col /impl`.
4. Optionally take `-cpuprofile`, to confirm time actually moved out of `nextMatchedValue`.

## Proposed pass/fail criteria
Agreeing on these before running keeps us honest:
- Kernel at least 2× faster on selective, null-heavy shapes.
- Iterator-level improvement of at least 15% on selective filters.
- No regression above about 3% on dense (100% match) shapes.
- benchstat p < 0.05 over 10 runs.

## Caveats
- macOS can't pin cores, and laptops throttle, so noisy results need rerunning. Better to run the final numbers on a quiet amd64 Linux host.
- The scalar copy is only a fair baseline if it inlines the same way as the original, which Layer 2 checks.

## Open questions
1. Is the target amd64 only, or do you also care about arm64 (Graviton/Apple)? That decides whether I use `archsimd` for AVX2 or the portable `simd` package.
2. Do you want the runner as `scripts/bench-simd.sh` or as a `make` target?
3. Should the SIMD kernels start as stubs that delegate to scalar, so the harness lands first, or do you want the first real kernel (`dictScan`) included in the same pass?

When you're ready, switch agents and I'll implement it.

---

## User

keep everything as arm64 to work locally on this machine only. don't push any code. implement the simd and the benchmarking tool, make sure the outputs of simd and scalar match, and then run the benchmark

---

## Assistant

I'll start by checking which operations the `simd` package offers on arm64.

---

## Assistant

Now the SIMD kernels for arm64 NEON, plus the build-tag stubs.

---

## Assistant

Both build tags compile. Now I'll wire the kernel into `dictPageReader` and `nextMatchedValue`, leaving the per-slot loop untouched.

---

## Assistant

Now the correctness tests. They compare all three implementations on random pages, then run them through real parquet files via `SyncIterator`.

---

## Assistant

All pass, including the SIMD path. A passing test only means something if it can fail, so I'll inject two bugs and confirm both are caught.

---

## Assistant

Both injected bugs were caught and the code is restored. Next, tests for the two smaller kernels.

---

## Assistant

Now the benchmarks, covering kernel level (layer 1) and iterator level over real parquet files (layer 2).

---

## Assistant

The benchmarks run and the correctness cross-checks hold. Now the runner script. I need `benchstat` for it, so I'll check whether I can install it.

---

## Assistant

The runner works. I'll tidy the header line, then start the full benchmark run in the background.

---

## Assistant

The implementation and the correctness checks are done, and the full benchmark is now running in the background. I'm not running anything else so it doesn't skew the timings, and I'll report the results when it finishes.

**What exists so far**
- `dict_skip.go`: the skip kernel and a plain-Go batched version, which acts as a control for separating the batching gain from the SIMD gain.
- `dict_skip_simd_arm64.go`: the NEON version.
- `simd_kernels*.go`: the int64 range scan and the `RowNumber` equality check, both kernel-only.
- Changes to `dict_pushdown.go` and `iters.go`, behind `SyncIteratorOptDictSkip`. The default is off, so existing behaviour is unchanged.
- Tests, `simd_bench_test.go`, and `scripts/bench-simd.sh`.

**Correctness:** the tests compare scalar, batch and SIMD on random pages and on real parquet files through `SyncIterator`. They check hits, values, stats and seeks. I confirmed they fail when I deliberately inject two bugs.

---

## Assistant

Correctness still holds with backoff. I'll fix formatting and re-run the kernel and iterator benchmarks, keeping the first run for a before/after comparison.

---

## Assistant

The first run showed a clear win at low selectivity and a regression at high selectivity. I added backoff to fix that, and the re-run is going in the background. I'm leaving the machine idle until it finishes so the timings aren't skewed. I'll then compare the runs before and after the backoff and give you the summary.

---

## Assistant

The SIMD dictionary-skip kernel works and its output matches the existing code exactly. It gives large speedups on selective filters, and with backoff it no longer slows down dense ones.

All tests pass in both build modes (`GOEXPERIMENT=simd` and the plain build), and the SIMD tests also pass under `-race`. Nothing is committed or pushed. The new files are untracked, and the results are in the git-ignored `.cache/bench-simd/`.

## Results
M5 Pro, single core, 6 runs, all differences significant at p<0.05 unless noted. `scalar` is the existing code, `batch` is the kernel's plain-Go version, and `simd` is the NEON version. The figures below are speedups in time. The kernel row for the `attr` shape is the exception, so it is unchanged.

| Shape | Match rate | scalar → batch | scalar → simd |
|---|---|---|---|
| **Iterator, required column** (no levels) | ≤ 0.1% | ~2× | **4.5–6.6×** |
| | 1% | ~1.05× | 1.5–1.7× |
| **Iterator, optional column** | ≤ 0.1% | ~2× | **3.3–4×** |
| | 1% | 1.15–1.2× | 1.6–1.8× |
| **Iterator, nested span column** (closest to Tempo) | ≤ 0.1% | 1.06–1.18× | **1.3–1.6×** |
| | 1% | 0.91× (slower) | 1.14–1.17× |
| **Iterator, any shape** | ≥ 10% | ~0.95–1× | ~0.97–1× (up to 3% slower) |
| **Kernel, flat/optional** | ≤ 0.1% | 3–9× | **12–25×** |
| **Kernel, span** | ≤ 0.1% | 1.4–1.5× | ~3× |
| **Kernel, `attr`** | any | unchanged | unchanged |

- **Batching alone** captures about half the win on flat and optional columns. The SIMD version adds the rest.
- **Iterator speedups are much smaller than kernel speedups.** Decoding, result building and joins are fixed costs. The realistic nested case gains 1.3–1.6× at best.
- **A regression showed up on the first run.** Retrying a skip every 16 slots made dense filters 15–67% slower. I added exponential backoff, which cut that to roughly ±3%.
- **The `RowNumber` equality check is a clear loss.** It is up to 2.5× slower on unpredictable inputs and ±8% on predictable ones. I'd drop it.
- **The int64 range scan is mixed.** It is about 2× faster at ≤1% match rate and 15–60% slower at ≥10%. It is kernel-only and not wired into any iterator, so it needs a different design to be worth finishing.

## Limits of the SIMD approach
- **At most 4 matching dictionary entries.** `= "x"` and small `in` lists qualify. Regex, `!=` and wide `in` lists fall back to the existing loop, because NEON has no gather instruction.
- **Repetition levels must be constant across a block of 16 or 64 slots.** Attribute-key-style columns, where the level resets every ~6 values, get no benefit. They are unchanged rather than slower, because of the backoff.
- **The data is synthetic.** I didn't run a real block (layer 3). `TEMPO_PQ_DICT_SKIP=batch|simd` switches the default for existing query benchmarks like `BenchmarkBackendBlockTraceQL`, but I haven't tried it.
- **Narrow test setup.** Single core, in-memory files, NEON only (no AVX2/AVX-512 numbers).

## How to run it
```
scripts/bench-simd.sh                  # everything
scripts/bench-simd.sh kernel           # or: int64 | rownumber | iterator
COUNT=10 BENCHTIME=500ms PROFILE=1 scripts/bench-simd.sh iterator
```
Output goes to `.cache/bench-simd/<timestamp>-<target>/` as `raw.txt` and a `benchstat.txt` comparison. I installed `benchstat` into `~/go/bin` for this.

## What changed
- **New code:**
  - `dict_skip.go` holds the kernel, the batched version and the backoff.
  - `dict_skip_simd_arm64.go` holds the NEON version.
  - `simd_kernels*.go` holds the int64 and `RowNumber` experiments.
  - `simd_nosimd.go` has stand-ins so the package builds without the experiment.
  - `scripts/bench-simd.sh` is the runner.
- **Existing files touched:**
  - `dict_pushdown.go` and `iters.go` are wired in behind `SyncIteratorOptDictSkip`. The default is off, so nothing else changes.
  - `dict_pushdown_test.go` has one line changed, so `collectHits` takes `testing.TB`.
- **Tests:**
  - `dict_skip_test.go` and `simd_kernels_test.go` compare all implementations on random pages and on real parquet files.
  - They check hits, values, stats and seeks.
  - Deliberately injected bugs in the row-number advance and in the SIMD hit check were caught.

The next step I'd suggest is running the nested-column case against a real block with the environment switch, because that is the number that decides whether this is worth productionizing.

---

## User

Expand on what you mean by "NEON has no gather instruction"

---

## Assistant

A gather instruction loads several values from memory in a single operation, where each lane gets its own address. In pseudocode, for four lanes:

```
result[0] = table[idx[0]]
result[1] = table[idx[1]]
result[2] = table[idx[2]]
result[3] = table[idx[3]]
```

x86 AVX2 and AVX-512 have this (`vpgatherdd` and friends). ARM NEON, the 128-bit SIMD that Go's `simd/archsimd` exposes on arm64, has no equivalent. Its loads read contiguous memory only. ARM's SVE extension does have gathers, but `archsimd` on arm64 only exposes NEON, and the Go source I looked at lists SVE as "still TBD".

## Why it matters here
The scalar loop looks up each dictionary index in the `matches []bool` table:

```go
index = r.indexes[r.index]
if !r.matches[index] { continue }
```

With a gather, a block of 16 or 64 indexes becomes a handful of gather and compare instructions. That would work for any filter, however many dictionary entries match: regex, `!=`, and `in` lists of any size.

NEON can't do that lookup, so I used a different trick. It compares each block of indexes against the matching dictionary entries directly:

```
any(indexes == hit0) || any(indexes == hit1) || ...
```

This costs one compare pass per matching entry. That's cheap for 1–2 entries and a poor trade beyond about 4. The `dictSkipMaxHits = 4` cap comes from this. Above it the kernel declines and the existing per-slot loop runs, which is why regex and `!=` filters see no benefit.

## Alternatives on NEON
- **Register table lookup (TBL).** `archsimd` exposes this as `LookupOrZero`. It indexes into a table held in a register, 16 bytes at a time, or up to 64 with the multi-register form. For a dictionary of 16 entries or fewer, `matches` could sit in a register and be looked up directly with no hit cap. I haven't built this. It needs the 32-bit indexes narrowed to bytes first, and it only works for small dictionaries.
- **Scalar loads inside a SIMD loop.** Do the four loads one at a time and assemble the vector. That keeps the loop structure but gives up most of the speedup.

## Caveats
- **Gather isn't a guaranteed win on x86 either.** Its speed varies a lot by CPU. On some older cores it is barely faster than scalar loads.
- **This is a limit of this machine and the Go API.** On amd64 the cap likely wouldn't exist, but I haven't measured it.

---

## User

Is this only a problem because we're trying to load data from non-contiguous memory locations?

---

## Assistant

Mostly yes, but the precise cause is that the addresses depend on the data, not simply that the memory is non-contiguous.

**What NEON handles fine**
- **Contiguous loads.** The kernel already uses them for the repetition levels, definition levels and index arrays.
- **Fixed non-contiguous patterns.** NEON can de-interleave every 2nd, 3rd or 4th element on load. The stride is known up front, so the hardware doesn't need per-lane addresses.

**What it can't do**
`matches[indexes[i]]` is different, because each lane's address comes from a value you've only just loaded. That is a gather, however the table is laid out. Here the table is small (about 100 entries, so it sits in L1), so cache misses aren't the problem. The problem is the missing instruction.

**Other limits that aren't about memory**
- **The "repetition level must be constant across the block" limit.** This comes from the row-number state machine, where each slot's rep and def levels determine how the position advances. I had to find a closed form for a whole block, and one only exists when the repetition level is uniform. A gather instruction wouldn't remove this limit.
- **Selectivity.** Once matches are dense, the block checks fail more often than they succeed. That is why backoff mattered.

**Gather isn't a complete fix on x86**
A gather instruction does one cache access per lane internally, so it is often much slower than a contiguous load. The cost depends on the CPU. It would remove the 4-entry cap and make the code simpler, but I wouldn't assume it is fast.

**Avoiding the problem on NEON**
- **Compare instead of look up.** The current approach compares indexes against a few known values, which trades a memory lookup for arithmetic. It scales with the number of matching entries.
- **Register table lookup.** This is the TBL idea from my last message, which works for dictionaries of at most 16 entries.
- **Larger dictionaries.** If a dictionary has more than ~64 entries and many match, there isn't a good NEON option, and the scalar loop is the fallback.

---

## User

explain what you mean by batch and kernel in this context

---

## Assistant

Both words are loosely used, so here is exactly what I meant.

## Kernel
A kernel is a small, self-contained inner loop that does the hot computation, separated from everything around it. I used the word in three places:

- **The dictionary skip kernel** is `dictSkipKernel` in `dict_skip.go`. Given a page's level and index arrays, it answers "can I skip the next block of slots, and if so, where does the row number end up?" It is a plain data struct and a few methods, with no iterator, parquet file or pooling around it.
- **The two smaller experiments** (the int64 range scan and the `RowNumber` equality check) are also kernels in this sense. Each is one tight function.
- **"Kernel" benchmarks** (layer 1, `BenchmarkDictSkipKernel`) run just that function on generated slices. That isolates the computation and shows the best case. **"Iterator" benchmarks** (layer 2) run the whole `SyncIterator` over a real parquet file. The kernel's gain is diluted there by decoding, result building and joins. That is why the kernel table showed 12–25× and the iterator table only 1.3–6×.

## Batch
This is how the work is organised. The three implementations differ as follows:

| Name in the tables | What it does |
|---|---|
| `scalar` | The existing `nextMatchedValue` loop, unchanged. It visits one slot at a time. For each slot it updates the row number, looks up the index and checks the match. |
| `batch` | The new algorithm in plain Go with no SIMD. It examines a block of 16 or 64 slots together. If the block has no match, it skips the block and advances the row number once with a formula, instead of once per slot. |
| `simd` | The same block algorithm, with the checks done on NEON vector registers. For example, 16 definition-level bytes are compared in one instruction. |

`batch` is a control I added so we could separate two effects:
1. the gain from changing the algorithm to work in blocks, and
2. the extra gain from vector instructions.

For example, on a flat column at 0.01% match rate, `scalar` runs at ~0.3 GiB/s, `batch` at ~1.2 GiB/s and `simd` at ~7 GiB/s. So batching alone gives ~4× and SIMD another ~6×. On the realistic nested span column, `batch` gave only ~1.1× while `simd` gave ~1.5×. For that shape, most of the gain depends on SIMD.

---

## User

Why does batching give an improvement over the existing code?

---

## Assistant

Batching removes most of the per-slot bookkeeping. Skipping a miss is cheaper than visiting it. I haven't profiled this, so the breakdown below comes from reading the code and from the pattern in the results.

## What the existing loop does for every slot
In `nextMatchedValue`, every slot, hit or miss, does all of this:
- Read `repLevels[slot]` and `defLevels[slot]`, with a nil check on each.
- Call `c.curr.Next(rep, def, maxDef)`, which does `t[rep]++` and then two small loops that rewrite the deeper levels of an 8-element array.
- Update `c.currPageN`, `r.slot` and `c.stats.InspectedValues`.
- Check `seeking && c.beforeSeekTarget()`.
- Load `r.indexes[r.index]`, bounds-check it, and look it up in `r.matches`.
- Branch on the result.

Most of those are read-modify-writes on struct fields behind a pointer (`c`, `r`), so they go through memory. For a miss, which is almost every slot at low selectivity, all of that work is thrown away.

## What the batch version does instead
For a block of 16 or 64 slots, the batch version:
- Runs simple, predictable loops over the byte slices: "are all the repetition levels equal?", "how many definition levels equal `maxDef`?", "does any index equal a hit?". Their loop variables stay in registers.
- Updates the row number once for the whole block, using the closed form in `advanceRowNumber`, instead of once per slot.
- Updates the slot, index and stats counters once per block.

So per slot you go from roughly a dozen memory operations and several branches to a couple of compares in a tight loop. The two versions do the same amount of logical work, but batch drops the per-slot bookkeeping.

## What the results show
The benefit tracks how much per-slot work the block check can avoid:

| Shape | Batch speedup at low match rate | Why |
|---|---|---|
| Flat (required) column | up to ~9× | No levels to check, only the index compare. |
| Optional column | 3–6× | One extra loop over the definition levels. |
| Nested span column | ~1.1–1.8× | Both the repetition and definition levels must be checked, so each block does more work. |
| Attribute-key shape | none | Blocks never qualify, so the check is pure overhead. |

That ordering is what you'd expect if the gain comes from removing bookkeeping. If it came from some other source, the shapes with the most levels wouldn't be the ones that gain least.

## Caveats
- **Row-number update vs. loop bookkeeping.** I don't know how the gain splits between skipping the row-number update and the lighter loop. A CPU profile (`PROFILE=1 scripts/bench-simd.sh kernel`) or the compiler's assembly output would show it.
- **Dense matches.** When matches are frequent, batching gains little and can lose. That is what the backoff retry rule is for.

---

## User

What columns are dictionary encoded?

---

## Assistant

I'll check the schema definitions rather than guess.

---

## Assistant

I'll answer from the `vparquet5` schema (`tempodb/encoding/vparquet5/schema.go`). The answer includes a correction to something I said earlier.

## Dictionary-encoded columns
| Column | Where | Level shape |
|---|---|---|
| `Span.Name` | span name | repeated at the trace, resource, scope and span levels |
| `Attribute.Key` | span, resource, scope, event and link attributes | repeated, with more nesting inside each attribute |
| `Attribute.Value` | string attribute values | repeated |
| `DedicatedAttributes.String01…String20` | dedicated string columns, at span and resource level | optional, repeated, mostly null |
| `Resource.ServiceName` | resource service name | repeated per resource |
| `InstrumentationScope.Name`, `.Version` | scope name and version | repeated per scope |
| `Event.Name` | event name | repeated |
| `ServiceStats.ServiceName` | per-trace service stats | repeated |
| `Trace.RootServiceName`, `RootSpanName` | trace-level | one value per trace, no repetition |

Dedicated columns that are marked as blobs lose their dictionary encoding. The schema rewrites them to `zstd,optional` and drops `dict`.

## Not dictionary-encoded
These never take the dictionary path:
- `Kind`, `StatusCode`, `DurationNano`, `StartTimeUnixNano` and the other timestamps (all `delta`)
- IDs and the nested-set and parent fields
- integer, double and bool attribute values, and the dedicated `Int01…` columns
- `StatusMessage` and `TraceState` (plain with snappy)

## Correction
Earlier I used "a status code" as the example of a flat required dictionary column. That was wrong for this schema. `StatusCode` and `Kind` are delta-encoded integers, so they never reach `nextMatchedValue`'s dictionary path. The `flat`/`required` benchmark shape fits the trace-level `RootServiceName` and `RootSpanName` columns, which have one value per trace.

## What this means for the results
- **Span name** is the `nested` shape, with the 1.3–1.6× gain at selective filters. It is probably the most relevant column for this work.
- **Attribute key and value** are the `attr` shape. Those columns get no benefit, and they carry most of the cost for `span.foo = "bar"` queries.
- **Trace-level root service and span name** get the largest per-slot gain (~5×), but there is only one slot per trace, so the absolute saving is small.
- **Dedicated string columns** are mostly null. I tested nulls only at 5–10%, so that regime is untested.
- **Chunk-by-chunk behaviour.** The `dict` tag says a column is written with a dictionary. The iterator still checks each column chunk at read time (`cc.Dictionary()`), so a chunk that isn't dictionary-encoded falls back to the per-value path.

I'll fix the incorrect "status code" comment in the benchmark file.

---

## Assistant

I also want to run the dedicated-columns case, since it's the regime I haven't measured. Do you want me to add a mostly-null benchmark shape (about 90–99% null) and re-run it?

---

## User

yes

---

## Assistant

I'll add two mostly-null shapes at kernel level (90% and 99% null) and a mostly-null nested file at iterator level. I'll extend the correctness test to cover them and add a pattern override to the runner.

---

## Assistant

Tests pass. I'll run the new shapes in the background, one run per level because of how `-bench` splits patterns on `/`.

---

## Assistant

The mostly-null benchmark shapes are added: `sparse90` and `sparse99` at kernel level, and a `sparse` nested file at iterator level. The tests pass with the new cases, and the runner now accepts a `BENCH=` pattern override. The sparse benchmark is running in the background, and I'll report the numbers when it finishes.

---

## Assistant

Mostly-null columns behave like the nested span column: a clear gain on selective filters, no regression on dense ones, and no extra benefit from the nulls themselves.

`sel` is the share of *present* values that match. At 95–99% nulls, a given `sel` is a much lower hit density per slot than in the earlier shapes.

| Shape | Match rate | scalar → batch | scalar → simd |
|---|---|---|---|
| **Kernel, 90% null** | ≤ 0.1% | ~2× | **~3.1×** |
| | 1% | 1.8× | 1.7× |
| | 10% | 1.16× | ~1× |
| | ≥ 50% | 0.92× / ~1× | ~1× |
| **Kernel, 99% null** | ≤ 0.1% | ~1.8× | **~2.6×** |
| | 1% | 1.8× | 1.7× |
| | 10% | 1.7× | 1.05× |
| | ≥ 50% | 1.1–1.3× | ~1× |
| **Iterator, 95% null** | ≤ 0.1% | 1.2–1.3× | **1.4–1.6×** |
| | 1% | 1.18–1.31× | 1.21–1.34× |
| | 10% | 1.08–1.12× | ~1× |
| | 50% | 0.88–0.92× | ~1× |

- **Low selectivity:** the SIMD gain is 1.4–1.6× at the iterator level, the same as the nested span column (1.3–1.6×). Nulls don't help or hurt, as long as the filter doesn't keep them. A null slot has a definition level below the maximum, so it takes no index and can't match.
- **Moderate selectivity (about 1%):** SIMD and batch are about equal here, and at 10% batch is clearly better. At 1% in the iterator, SIMD is 1.21–1.34× and batch 1.18–1.31×. SIMD adds almost nothing over plain-Go batching in this range.
- **Dense matches:** SIMD stays within about 1% of the existing code, so backoff works for these shapes too. Plain-Go batch loses up to 12% at 50% density, which is the case SIMD plus backoff protects against.

## What the results show
- **The ceiling is set by repetition-level resets, not nulls.** The flat and optional shapes reach 6–8 GiB/s in the kernel. Both sparse shapes top out at about 1 GiB/s, the same as the span shape. All three have a repetition-level reset every ~100 slots, so a 64-slot block has a roughly 47% chance of containing one, and that block then can't be skipped. This is a hypothesis from comparing shapes. I haven't isolated it with a sweep over reset frequency, which would be a cheap way to confirm it.
- **Nulls the filter keeps still disable skipping.** A filter that keeps nulls (`!= "x"`, or an explicit nil check) makes every block with a null unskippable, so nearly every block of a mostly-null column fails. Correctness is tested for those predicates, but I haven't benchmarked their speed. I'd expect "no gain, no loss" because of the backoff, but that is unconfirmed.

## Still not measured
- Real data. These are generated pages with uniformly random null placement, and real dedicated columns will cluster their nulls by service or span type.
- The attribute key/value columns, which still show no gain.

If you want, I can run the reset-frequency sweep next. It would show how much of the current ceiling a smarter block strategy could recover, for example handling a repetition-level reset inside a block instead of rejecting the whole block.

---

## User

The original analysis talked about "A batched typed-predicate path for fixed-width columns (next() plus predicates.go)". Was this implemented/tested?

---

## Assistant

I'll check which predicate TraceQL actually uses for duration, since that decides how much the experiment applies.

---

## Assistant

It was only partly done, and the part that was done is the smallest piece. What I built and tested is a kernel in isolation, not the batched typed-predicate path itself.

## What exists
- **`firstInt64Between(vals, lo, hi)`** is a scalar loop returning the index of the first value in `[lo, hi]`.
- **`firstInt64BetweenSIMD`** does the same, testing 8 values per step on NEON (2 × int64 per register). It rescans a candidate step in scalar, so it only has to be conservative.
- **A differential test** (`TestFirstInt64BetweenMatchesScalar`) checks the two agree on random inputs and edge cases such as empty input, tail lengths and extreme values.
- **A kernel benchmark** (`BenchmarkFirstInt64Between`) runs both on 100k int64 values across match rates.

## Results
Kernel only, scalar versus SIMD, with the match rate being the share of values in range:
- **Selective filters (≤ 1% match):** about 1.8–2.2× faster.
- **Dense matches (≥ 10%):** 15–60% slower.
- **100% match:** about 2.5× slower, because the scalar loop returns at the first element while the SIMD version still tests a full step.

## What was not built
- **No typed predicate interface.** There is no `KeepInt64s(vals []int64, out ...)` method. `IntBetweenPredicate` and the generated `IntEqual`/`IntGreaterEqual`/`IntLessEqual` predicates are untouched.
- **No integration into `SyncIterator.next()`.** The non-dictionary path still reads values into `[]pq.Value` and calls `KeepValue` per value. The SIMD kernel never sees a real page.
- **No typed page reader.** I didn't implement the page path that would feed the kernel from `pg.Data().Int64()`.
- **No iterator-level benchmark.** So there is no measurement of how much of the 2× survives against decoding a delta-encoded page, building results and everything else. For the dictionary kernel that dilution took 12–25× at kernel level down to 1.3–6× at iterator level, so I'd expect a similar shrink here.

## What it applies to
The duration path is real. TraceQL builds `IntGreaterEqual`/`IntLessEqual`/`IntEqual` predicates for duration, and `IntBetween` for time ranges (`block_traceql.go`, `block_traceql_fetch.go`). Both are range checks that the kernel can express. Those columns are `delta`-encoded uint64 and int, so they don't use the dictionary path.

## Why I stopped there
The kernel result is only mildly encouraging. It's a ~2× win on a 2-lane vector at selective filters, and a loss when dense. A typed reader would also need the same row-number advancement logic as the dictionary skip, plus handling for nulls, repetition levels and delta decoding. That is a lot of integration for a gain that the dictionary experience suggests would shrink.

## Next step
The cheapest way to find out whether it's worth continuing is to build a typed reader for one case, such as a flat required column, and benchmark `SyncIterator` over a real delta-encoded int64 file against the current code. Do you want me to do that?

---

## User

Is decoding a delta encoded page something that could speed up with vectorization?

---

## Assistant

I'll check how parquet-go currently decodes these pages, because that decides how much room is left.

---

## Assistant

Yes, in principle. The prefix sum is the interesting part. For your setup the gain is smaller than it sounds, and some of it is already done upstream.

## What decoding a delta page involves
Parquet's delta encoding (DELTA_BINARY_PACKED) stores each block as a header plus miniblocks of 32 bit-packed deltas. Decoding has two stages:
1. **Unpack the deltas.** Bit-unpacking is a classic vectorization target.
2. **Reconstruct the values.** Add `minDelta` to each delta, then take a running sum, so `v[i] = v[i-1] + d[i]`. The vendored scalar fallback is:

```go
for i := range block {
    block[i] += minDelta
    block[i] += lastValue
    lastValue = block[i]
}
```

That loop carries a dependency from one element to the next, which is why it looks hard to vectorize.

## Can the prefix sum be vectorized?
Yes, with the standard log-step scan. Add the vector to itself shifted by one lane, then by two, and so on, then add the previous block's carry to every lane. The work per element goes up, but the serial dependency drops from one add per element to one per vector.

The payoff depends on lane count:

| Hardware | Lanes | Realistic gain |
|---|---|---|
| NEON (this machine), int64 | 2 | small, perhaps 1.2–1.5× |
| NEON, int32 | 4 | moderate |
| AVX2 / AVX-512, int64 | 4 / 8 | larger |

These are estimates from how the algorithm scales, not measurements.

## What upstream already does
From the vendored parquet-go (`vendor/github.com/parquet-go/parquet-go/encoding/delta`):
- **amd64 already has assembly** for the delta decode (`binary_packed_amd64.s`), plus a `binary_packed_simd_amd64.go` file. The fallback file's build tag also mentions `goexperiment.simd`, so upstream looks to be using the simd experiment on amd64 too. I haven't opened those files.
- **arm64 has no delta assembly.** It uses the plain Go loop above.
- **The unpack stage on arm64** has NEON assembly in `bitpack`, but only for bit widths 1, 2, 4 and 8.

So if production is amd64, the work is probably done already. On arm64, which is where I'd be benchmarking, there is room, but the benefit goes to arm64 only.

## Reasons to be sceptical
- **Pruning may beat faster decoding.** The iterator skips a page entirely when its min/max bounds rule it out (`keepPage`), before the page is decoded. For a selective duration filter, many pages are never decoded at all.
- **Decoding may not be where the time goes.** I haven't profiled a real query. Decompression (snappy or zstd), I/O and the join iterators could each dominate.
- **It lives in a vendored dependency.** Changing it means forking parquet-go or contributing upstream, not a local change inside Tempo.

## Next step
Profile a duration-filtered query on a real block and check what share of the time is `decodeBlockInt64` and unpacking. If it's under about 10%, even a perfect speedup won't matter. I can build the vectorized prefix-sum kernel and benchmark it in isolation first, the same way as the dictionary kernel. Do you want me to?

---

## User

Build a typed reader for 1 case so that we can test if it's worth building more

---

## Assistant

I'll build the typed reader for one case: a required `int64` column with a range predicate, which is the shape of duration and time filters. I need a few facts first: how to get typed data out of a page, how the int predicates handle nulls, and exactly where the iterator would need to hook in.

---

## Assistant

The int predicates are generated code, so I'll leave them alone and extract the range with a type switch in a new file. Now the typed page-data API.

---

## Assistant

Now the typed reader itself:

---

## Assistant

Now the SIMD side of the typed reader, plus the build stubs.

---

## Assistant

Only the iterator wiring is missing. The SIMD API calls compiled on the first try. Now the hooks in `iters.go` and `predicate_pruning.go`.

---

## Assistant

parquet-go doesn't allow `delta` on an optional field, which is also why Tempo's optional int columns aren't delta-encoded. I'll use plain encoding for the optional test columns.

---

## Assistant

The tests pass. Before trusting that, I'll inject bugs in both the typed loop and the SIMD range test to confirm the tests catch them.

---

## Assistant

The typed int64 reader is built and verified, and the full benchmark is running in the background. I'll report when it finishes, including the CPU profile that shows how much of the remaining time is delta decoding.

**What exists:**
- `int_pushdown.go`: the typed reader for range-filtered `int64` columns. It serves non-dictionary pages from `pg.Data().Int64()` and the page's levels. It supports required, optional and nested columns, and it handles `SeekTo`. Predicates that aren't an exact range, or that keep nulls, fall back to the generic path.
- `int_pushdown_simd_arm64.go`: the NEON block test, using one subtract and one unsigned compare per register.
- Small hooks in `iters.go` and `predicate_pruning.go`, behind `SyncIteratorOptIntRead`. The default is off.
- The benchmark runs four modes so the gain can be attributed: the existing generic path (`scalar`), the typed reader alone (`typed`), plus block skipping in plain Go (`batch`), and plus NEON (`simd`).

**Verification:**
- Kernel-level and iterator-level tests compare every mode against the generic path over real parquet files. The files cover required, plain, optional, nested and uint64 columns, with `Next` and seeks, and the tests check values, levels and stats.
- I injected three bugs, and the tests caught all three.
- The full package passes with and without `GOEXPERIMENT=simd`.

---

## Assistant

The benchmark results are in. The first CPU profile includes setup (writing the parquet file and the correctness checks), so I'll refocus it on the timed iteration loop to get a clean breakdown.

---

## Assistant

The typed int64 reader is worth building. Most of the gain comes from the typed reader and plain-Go block skipping, and SIMD adds a smaller increment on top.

Everything is still local and uncommitted. The tests pass in both build modes, and the dependent packages build.

## Results
Throughput of `SyncIterator` over a range-filtered int64 column, with the existing generic path as the baseline. The data is heavy-tailed durations, with the filter `duration >= x`. These are speedups from 6 runs, all significant at p<0.05.

| Mode | What it adds | Geomean speedup |
|---|---|---|
| `typed` | Reads the decoded `[]int64` straight from the page. No `[]pq.Value` batching, no `KeepValue` call per value. Still one slot at a time. | **1.50×** |
| `batch` | Typed, plus skipping whole blocks with no match, in plain Go | 1.84× |
| `simd` | The same block test on NEON | **1.98×** |

By shape and match rate:

| Shape | Match rate | typed | simd |
|---|---|---|---|
| Flat required, delta-encoded | ≤ 0.1% | ~1.7× | **3.0–3.2×** |
| | 1% | ~1.5× | ~2.2× |
| | ≥ 10% | 1.2–1.5× | 1.2–1.45× |
| Flat required, plain | ≤ 0.1% | ~1.7× | **3.4–3.8×** |
| Flat optional | ≤ 0.1% | ~1.7× | **3.1–3.8×** |
| Nested, span-duration shape | ≤ 0.1% (`Next`) | ~1.7× | **2.1–2.2×** |
| | ≤ 0.1% (seek stride 500) | 1.2× | 1.3–1.4× |
| | 50% | 1.25× | 1.23× |

- **No regressions.** The worst case was still +14%.
- **Typed access alone gives the most consistent win.** It applies at every match rate, including dense ones where skipping can't help.
- **Block skipping adds the most on selective filters.**
- **SIMD adds only a modest gain on top of plain-Go batching.** It's 8–18% over `batch` at low match rates, for example 237 → 281 MiB/s on the nested shape. NEON holds only 2 int64 per register, so there is little room. AVX2 would hold 4.
- **Allocations drop 4–9%**, because the `[]pq.Value` buffer is gone.

## What the profile shows
This is a CPU profile of the timed loop only, for the nested span-duration shape at 0.1% match rate, with SIMD on:

| Share of time | What |
|---|---|
| **29%** | Our code (`nextMatchedInt`, including the skip kernel) |
| **29%** | Decoding the delta-encoded values (NEON bit-unpack ~16%, scalar prefix sum ~7%) |
| **18%** | Decoding repetition and definition levels (about 13% is `Broadcast`, expanding repeated runs) |
| **15%** | Computing each page's min/max (`boundsInt64`) for page pruning |
| rest | Other iterator work |

So the reader's loop is now less than a third of the time, and decode plus page bounds is about 60%. That caps any further reader-side speedup at roughly 3×.

These percentages come from one configuration on synthetic data, so treat them as a guide, not a measurement of real queries.

## What this suggests
Taking those four items in order:
1. **Ship the typed reader first.** It wins everywhere, and SIMD can be a later add-on.
2. **Page min/max (15%).** This is a plain reduction over the values and fits SIMD well. It might also be avoidable by using the stored page bounds.
3. **Level decoding (18%).** The levels are mostly long runs. An API that exposed the runs without expanding them would remove most of this, but that is a parquet-go change.
4. **Delta prefix sum (7%).** Scalar on arm64, and a small target.

## Caveats
- **Synthetic data.** The values are random, so min/max page pruning rarely kicks in. Real durations cluster by service and time, so real queries may prune more pages and spend less time in the reader.
- **Not wired into the query path.** `vparquet` doesn't pass `SyncIteratorOptIntRead` yet, so no real TraceQL query uses it. The next step is to wire the option in and run the duration queries in `BenchmarkBackendBlockTraceQL` against a real block.
- **Only `int64` range predicates.** `!=`, `in`-lists, floats and `int32` columns are not covered, and predicates that keep nulls fall back to the generic path.
- **NEON only.** I haven't measured AVX2 or AVX-512.

Do you want me to wire the option into the `vparquet5` iterators and run the real-block benchmark next?

---

## User

Collect all of the previously reported results and put them together in an easy to read format 

---

## Assistant

# Consolidated results: SIMD and typed-read experiments in `pkg/parquetquery`

**Setup:** Apple M5 Pro (arm64, NEON 128-bit), Go 1.27.4 with `GOEXPERIMENT=simd`, one core, 6 runs per benchmark at 300ms each. All differences below are significant at p<0.05 unless noted.

All numbers are speedups over the existing code, so 2× means twice as fast and 0.9× means 10% slower.

## 1. Headline

| Experiment | Verdict | Best case | Worst case |
|---|---|---|---|
| **Dictionary skip** (string columns such as span name) | Worth keeping for selective filters | 4–7× (flat/required columns), 1.3–1.6× (nested span name) | About 3% slower on dense matches |
| **Typed int64 reader** (duration, time ranges) | **Worth building first** | 3–3.8× on selective filters | 1.14× (still faster) |
| Int64 range scan as a standalone SIMD kernel | Not on its own | 2.2× | 2.5× slower |
| `RowNumber` equality with SIMD | **Drop** | about 1.08× | 2.5× slower |

Where the gain comes from:
- **Typed int64 reader:** most of the gain comes from reading typed data instead of `[]pq.Value`. SIMD adds only 8–18% on top.
- **Dictionary skip:** SIMD matters more here, but only for selective filters.

## 2. Dictionary skip

This skips whole blocks of slots that can't contain a match. There are three implementations: `scalar` (the existing loop), `batch` (the new algorithm in plain Go) and `simd`. The numbers are after adding retry backoff. The kernel table is time on bare slices, and the iterator table is a real `SyncIterator` over parquet files.

**Kernel level** (bare slices, 100k slots). "Match rate" is the share of present values that match:

| Shape | Match rate | batch | simd |
|---|---|---|---|
| Flat (no levels) | ≤ 0.1% | 3.5–8.8× | **13–25×** |
| | 1% | 1.75× | 2.9× |
| | ≥ 10% | ~1× | ~1× |
| Optional (10% null) | ≤ 0.1% | 3.3–5.5× | **13–25×** |
| | 1% | 1.6× | 2.9× |
| Span (rep resets every ~100) | ≤ 0.1% | 1.4–1.8× | **~3×** |
| | 1% | ~1× | 1.7× |
| Attribute key (resets every ~6) | any | ~1× | ~1× |
| 90% null, span-style | ≤ 0.1% | ~2× | **3.1–3.3×** |
| 99% null, span-style | ≤ 0.1% | 1.8× | **2.6×** |

With 2 or 4 matching dictionary entries instead of 1, the span case stays at about 2.8× for `simd`. `batch` drops to 1.3× and 1.1×.

**Iterator level** (real parquet files). `simd` column:

| Column shape | ≤ 0.1% match | 1% | ≥ 10% |
|---|---|---|---|
| Required (one value per trace) | **4.1–6.6×** | 1.5–1.7× | ~1× |
| Optional | **3.2–4.0×** | 1.6–1.8× | ~1× |
| Nested span name | **1.3–1.6×** | 1.14–1.17× | 0.97–1.0× |
| Nested, 95% null (dedicated column) | **1.4–1.6×** | 1.2–1.3× | ~1× |

- **Batch only:** `batch` gets about 2× on required and optional columns at ≤ 0.1%, but only 1.06–1.18× on nested span name. It is 5–9% slower at 1%.
- **Geomeans across the iterator benchmarks:** `batch` +22%, `simd` +68%.
- **The `attr` shape gets nothing.** Blocks never qualify there because the repetition level changes too often.

**Regression found and fixed.** The first run retried a skip every 16 slots. That made dense filters up to 33% slower with `simd` and up to 68% slower with `batch`. Exponential backoff removed it, leaving ±3%.

## 3. Typed int64 reader

This serves non-dictionary `int64` pages directly from the decoded values and levels. Modes:
- `scalar`: the existing path.
- `typed`: typed reads only.
- `batch`: typed reads plus plain-Go block skipping.
- `simd`: typed reads plus NEON block skipping.

**Speedup at `Next` (no seeks)**, shown as typed / batch / simd:

| Shape | 0.01% match | 0.1% | 1% | 10% | 50% |
|---|---|---|---|---|---|
| Flat required, delta | 1.75 / 2.9 / **3.2×** | 1.65 / 2.8 / **3.1×** | 1.6 / 2.2 / 2.2× | 1.5 / 1.4 / 1.4× | 1.2 / 1.2 / 1.2× |
| Flat required, plain | 1.8 / 3.3 / **3.7×** | 1.8 / 3.4 / **3.8×** | 1.7 / 2.4 / 2.5× | 1.5 / 1.5 / 1.5× | 1.2 / 1.2 / 1.2× |
| Flat optional | 1.7 / 2.6 / **3.1×** | 1.8 / 3.0 / **3.8×** | 1.75 / 2.2 / 2.7× | 1.6 / 1.55 / 1.6× | 1.3 / 1.3 / 1.3× |
| Nested span duration | 1.7 / 1.8 / **2.2×** | 1.7 / 1.8 / **2.2×** | 1.7 / 1.6 / 1.85× | 1.5 / 1.5 / 1.5× | 1.25 / 1.2 / 1.2× |

- **With seeks (stride 500):** the nested shape gains less, 1.14–1.37× for `simd`, because seeks already skip pages.
- **Geomean across all configurations:** typed 1.50×, batch 1.84×, simd 1.98×. The worst case was 1.14×, so there are no regressions.
- **Allocations:** down 3–10%, because the `[]pq.Value` buffer is gone.

**Where the remaining time goes** (profile of the timed loop, nested duration, 0.1% match, `simd`):

| Share | What |
|---|---|
| 29% | Our code (typed loop plus skip kernel) |
| 29% | Decoding delta-encoded values (NEON bit-unpack ~16%, scalar prefix sum ~7%) |
| 18% | Decoding repetition and definition levels (~13% is run expansion in `Broadcast`) |
| 15% | Computing each page's min/max for pruning (`boundsInt64`) |

## 4. Kernel-only experiments (not wired into any iterator)

**Int64 range scan** (first match in `[lo, hi]`, scalar vs NEON):

| Match rate | simd |
|---|---|
| ≤ 1% | 1.8–2.2× |
| 10% | 0.82× |
| 50% | 0.86× |
| 100% | 0.39× |

**`EqualRowNumber`, scalar vs NEON:**

| Input pattern | Result for simd |
|---|---|
| Predictable | 1.08× faster to 1.09× slower, depending on level |
| Random | 0.87× at level 0, 0.60× at level 2, 0.42× at level 4, 0.40× at level 7 |

Recommendation: drop it.

## 5. Which Tempo columns this applies to

From `vparquet5/schema.go`:

| Column | Dictionary-encoded? | Fits |
|---|---|---|
| `Span.Name` | yes | nested shape: 1.3–1.6× |
| `Attribute.Key` and `Value` | yes | attribute shape: no gain |
| `DedicatedAttributes.String01–20` | yes, mostly null | sparse shape: 1.4–1.6× |
| `Resource.ServiceName`, scope name/version | yes | low volume |
| `Trace.RootServiceName`, `RootSpanName` | yes, one per trace | required shape: 4–7×, small absolute saving |
| `DurationNano`, `StartTimeUnixNano`, `Kind`, `StatusCode` | **no** (`delta`) | typed int64 reader: 2–3.8× |

I originally called `StatusCode` a dictionary column. That was wrong, and the status-code benchmark label has been corrected.

## 6. Correctness

- **Tests** compare every implementation against the existing code on random pages and on real parquet files, through `SyncIterator`. They cover `Next` and `SeekTo`, nulls, nested columns, and plain, delta and uint64 encodings, and they check hits, values, levels and stats.
- **Bug injection:** I deliberately broke the row-number advance, the SIMD hit test, the typed range compare and the skip's row-number update, and the tests failed each time.
- **Builds:** the full package passes with and without `GOEXPERIMENT=simd`, and the packages that depend on it build.

## 7. Limits and unknowns

- **Matching entries:** the dictionary skip handles at most 4 matching dictionary entries. Regex, `!=` and wide `in` lists fall back to the existing loop. NEON has no gather instruction, which is why the cap exists.
- **Repetition levels:** blocks must have a constant repetition level, so attribute-key-style columns get nothing.
- **Nulls the filter keeps:** a filter that keeps nulls disables skipping on any block with a null. The correctness is tested, but the speed is not benchmarked.
- **Dense-match behaviour:** at 10% and above, matches are too frequent for skipping to help. Backoff keeps that case near-neutral, not faster.
- **Data is synthetic and random.** Real durations cluster, so real queries may prune more pages and spend less time in the reader.
- **Not wired into the query path.** `vparquet` doesn't use the new options yet, so no real TraceQL query runs this.
- **NEON only.** No AVX2 or AVX-512 numbers.
- **Level decoding and page bounds are unaddressed.** Those are 33% of the profile above. Level decoding is also mostly parquet-go internals.

## 8. Suggested next steps

1. Wire `SyncIteratorOptIntRead` into the `vparquet5` iterators, and run the duration queries in `BenchmarkBackendBlockTraceQL` against a real block.
2. Decide on the dictionary skip based on the real-block span-name queries. It is the weaker of the two wins, but cheap to keep.
3. Look at page min/max next (15% of the profile). It may be avoidable from stored page bounds.
4. Skip the `RowNumber` SIMD work and the standalone int64 scan.

## 9. Where things are

**Code**
- The new code is `dict_skip*.go`, `int_pushdown*.go`, `simd_kernels*.go`, `simd_nosimd.go` and their tests, plus `scripts/bench-simd.sh`.
- Existing files touched are `iters.go`, `dict_pushdown.go`, `predicate_pruning.go` and one line in `dict_pushdown_test.go`.
- Nothing is committed or pushed.

**Raw results** are in `.cache/bench-simd/` (git-ignored):

| Run | Directory |
|---|---|
| First full run, before backoff, including int64 scan and `RowNumber` | `20261201-151529-all` |
| Kernel, after backoff | `20261201-152747-kernel` |
| Iterator, after backoff | `20261201-153104-iterator` |
| Sparse (mostly-null) shapes | `20261201-163522-kernel`, `20261201-163655-iterator` |
| Typed int64 reader | `20261201-170418-intread` |
| Profile | `20261201-171253-intread` |

Re-run with `scripts/bench-simd.sh [kernel|int64|rownumber|iterator|intread]`.

If you'd like this as a document, I can write it to a plan file under `/Users/eric/.opencode/plan`. Plan mode doesn't let me write anywhere else.
