# DSv4.1 serving sweep

Each lane starts one server and runs its benchmark clients sequentially. Lengths
use K = 1024 tokens. Prefill concurrency is global. Decode counts below are
per rank across 16 ranks. Each decode request generates 512 output tokens.

| Lane | CI cases in execution order |
| --- | --- |
| DP8 prefill, four chips | 96K cached + 16K new at C8, 300K + 6K at C8, then 0 + 128 at C128 |
| DP16 decode, eight chips | 48 × 96K, 16 × 96K, 30 × 96K, then 47 × 96K + 1 × 600K |

## Run

From the repository root, use the existing benchmark environment and checkpoint.
The [server guide](../README.md#prepare-inputs) describes the tokenizer and
frozen input preparation. The Buildkite wrappers default to `ci`. Set
`DSV41_BENCH_SUITE=anchor` for the frozen case alone or `full` for the sweep.

```bash
# Prefill on one host
DSV41_BENCH_SUITE=full bash .buildkite/scripts/run_dsv41_benchmark.sh \
  encoder_extend "$MODEL_GCS_URI" "$RESULTS_DIR"

# Decode on both pods of the DP16 job with the same suite and arguments
DSV41_BENCH_SUITE=full bash .buildkite/scripts/run_dsv41_dp16_pod.sh \
  "$MODEL_GCS_URI" "$RESULTS_DIR"
```

For decode, the pod manifest supplies `HEAD_HOST`, `JOB_COMPLETION_INDEX`
(0 for head, 1 for worker) and `ARTIFACTS_DIR`. For direct launches,
[run.py](../run.py) accepts `--suite anchor|ci|full` and defaults to `anchor`.

## Full case list

[cases.py](cases.py) defines the workload sizes, rank-local source slots and
execution order. Both full suites begin and end with the frozen anchor. CI
runs it once. The prefill sweep admits up to 16 requests per rank. Its anchor
defaults to five formal rounds and additional cases run at most three.
For cached extend, CI takes the median of the per-round median host middle-chunk
intervals. Estimated new tokens/s/chip equals effective new tokens per full
chunk across all ranks divided by that interval in seconds and the chip count.
For uncached C128, CI reports the median worker batch time from the earliest
prefill dispatch to the last observed prefill output across all eight ranks,
including every packed step. Raw artifacts also retain client end-to-end timing.

| Family | Full coverage between anchors |
| --- | --- |
| Cached and short prefill | 96K, 300K and 800K cached + 6K new at C8, then 128 uncached tokens at C128 |
| Uniform decode | 96K at 16, 17, 28, 30, 32 and 33 requests per rank; 300K at 16 and 32; 800K at 16 |
| Context limit | One prompt per rank of 1,048,576 − 512 tokens |
| Mixed decode | 29 × 96K + 3 × 800K with the long requests at the tail, front or spread out; 28 or 24 × 96K + 4 × 800K |
| C768 mixed decode | 47 × 96K + one 600K or 950K input; 41 × 96K + 7 × 400K |

The full decode suite revisits the 29+3 layouts using the same source slots.
[bench_cached_extend.py](../bench_cached_extend.py) builds and measures the
prefill waves. [bench_decode.py](../bench_decode.py) primes rank-local prefixes
and measures all ranks over a common full-width steady window. For every decode
case, the comparable throughput in tok/s/chip is global concurrency × 3.47
tokens/request/step ÷ median step seconds ÷ physical chips. Across rounds the
report takes the median of these estimates. The observed accepted-token rate
is also available in the round artifacts.
[audit_multihost.py](../audit_multihost.py) checks each formal decode round
against both host logs.

The first anchor writes to `benchmark/fixed/`, subsequent clients use numbered
case directories, and the full suite ends in `benchmark/ci-end/`. Use the
[December 1 Falcon results](results-2026-12-01.md) for measured per-case values
and the differences between that run and the current suite.
