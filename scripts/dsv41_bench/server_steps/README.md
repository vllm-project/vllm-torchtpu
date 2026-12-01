# DSV4.1 cached-extend, decode and startup benchmarks

## Serving suites

Buildkite starts one server per topology and runs these clients in order.
Each K is 1024 tokens. Decode input counts are per rank across 16 ranks.

| Lane | Frozen anchor | Additional CI cases |
| --- | --- | --- |
| DP8 prefill | 96K cached + 16K new, C8 | 300K cached + 6K new, C8; 128 uncached tokens, C128 |
| DP16 decode | 48 × 96K | 16 × 96K; 30 × 96K; 47 × 96K + 1 × 600K |

The prefill suite admits up to 16 requests per rank. Decode admits 48 and
compiles target buckets 96, 192, 288 and 2048 on both hosts. The two smaller
uniform batches use subsets of the original per-rank prefix pool. The mixed
client keeps the pool and primes all its inputs, extending one frozen 96K
source per rank to 600K by repeating its token IDs. It admits one slot on every
rank before submitting the next slot. Each measured wave checks its expected
cache hits, complete responses, zero preemptions and worker observations.
Each decode case needs a common full-width steady window across all ranks.

The default Buildkite suite is `ci`. Use `DSV41_BENCH_SUITE=full` with the
same benchmark commands below (on both hosts for DP16) to run the extended
matrix. It includes 96K/300K/800K inputs, the 1M boundary, bucket transitions,
interleaved mixed layouts and a final frozen anchor. CI runs the anchor once.
Use `DSV41_BENCH_SUITE=anchor` for the original single-case recipe.
For direct Python launches pass `--suite ci` or `--suite full` to `run.py`;
its default is `anchor`. All suites use the same checkpoint, tokenizer and
LongBench input preparation described below.

The original anchor remains under `benchmark/fixed/`. Each additional case
has a numbered directory with its input manifest, client wall time, responses,
metrics, worker records and formal summaries. Short-prompt prefill records
actual packing. Prefill E2E counts new input from synchronized resume to the
last one-token response. Decode reports p50/p95 step latency and actual output
throughput. The DP16 audit replays every formal round against both host logs.

The greedy target head defaults to `TPU_GREEDY_HEAD_BACKEND=auto` for both
benchmark and profile runs. On TPU v7, DSV4.1 TP1/PP1 DSpark decode with
BF16 `[288,5120]` hidden states and `[129280,5120]` weights uses the fused
GEMM/argmax head without copying weights. Other shapes/configurations,
non-greedy requests, structured output and logprobs use the logits path.
Set `TPU_GREEDY_HEAD_BACKEND=logits` to disable the fused head; `pallas`
requires a supported model configuration and fails at startup otherwise.
The startup log records head selection. Historical benchmark results from
before this default change used logits unless explicitly overridden.

This harness qualifies `encoder_extend` on one v7x host: four physical chips,
eight logical devices, TP1/DP8/EP8/PP1. It observes normal serving completion;
it adds no device synchronization and never calls `get_output()` early.

The workload uses eight distinct 98304-token cached prefixes, 16384 new input
tokens per request, and one greedy output token. Each DP engine admits one
request with a 2048-token budget. The model uses CED, FP8 KV, CPU Engram offload
and DSpark K5. KV is automatically sized with memory utilization 0.85, rather
than capped at 4 GiB. Target compile buckets are `[128,2048]`; target chunks
larger than 128 select 2048. DSpark query forwards use a separate 40-row
bucket (the runner's minimum eight-request bucket times K5). This pads
query rows only; the SWA128 history window is unchanged.
The 2048-token scheduler budget is unchanged. `run.py` pins `MAX_MODEL_LEN` to
the production 1048576-token limit for every scenario; it does not cap
`max_model_len` to this benchmark's 114688-token input. The 96K prefix and 16K
extension are client workload sizes.
Automatic FP8 KV budgets round down to binary steps smaller than 1/32 of the
measured budget (1 GiB at 32–64 GiB), before the RoPE companion reserve.
This stabilizes shapes within a bin; crossing a bin boundary still recompiles.

This is a prefill benchmark; one-token output comparison does not qualify
long-generation accuracy or steady decode performance.

DFlash/DSpark use the shared context-only KV update path during intermediate prefill.
Candidate generation is skipped only when no EP-DP peer has a request at
the prompt boundary or in decode. Mixed steps retain proposal forwards on
every participating rank to keep collectives paired. The final prefill
step still generates the candidates needed to bootstrap async decode,
including when the benchmark's one-token request will then finish. Draft seeds
and proposals keep one bucketed tensor per chunk; real request indices skip
padding rows from earlier chunks. Speculative warmup covers the bucket grid
and mixed prefill/verify steps.

The shared serving launcher sets `--xla_tpu_dvfs_p_state=7` in
`LIBTPU_INIT_ARGS`. The DP8 prefill and DP16 decode benchmarks run on every build of the
`epic/dsv41` lane, including PR builds admitted by the `ready` label check.

The harness has three scripts:

- `run.py`: launch configuration, cache disabling and cleanup.
- `bench_cached_extend.py`: input preparation, client, throughput and startup audit.
- `server_step_worker.py`: opt-in worker observations and shared workload definition.

Normal serving does not load this worker extension unless explicitly configured.

## Prepare inputs

Install the repository-pinned TPU runtime, `requests`, `prometheus-client` and
`transformers`. Supply a local DeepSeek-V4.1-Flash checkpoint and the pinned
LongBench-v2 dataset:

```bash
python scripts/dsv41_bench/server_steps/bench_cached_extend.py prepare \
  --dataset /path/to/longbench-v2.json \
  --tokenizer /models/DeepSeek-V4.1-Flash \
  --out /path/to/dsv41-code-96k-c128.json
```

The launcher and client verify the frozen input SHA256 after normalizing only
the tokenizer mount path to `/models/DeepSeek-V4.1-Flash`:
`9ca4086c68c610b9205e1e46e1a51d3d18bb10495ed88d341c63b725ccca4064`.
The first eight deterministic code windows are used for this scenario. They
have distinct prefixes, but come from adjacent windows of the same document;
they are not eight unrelated documents. Prime requests branch immediately
after the prefix. Prime, warmup and generated tokens are excluded from the
new-input token count.

The corpus methodology follows SGL-JAX DSA's `bench_dsa_cache_hit.py`:
freeze natural-code inputs and verify actual cache behavior. This implementation
uses vLLM worker-extension RPCs and DeepSeek tokenizer IDs.

## Run cold startup and serving

Run on an isolated benchmark server; the harness uses development endpoints
for pause/resume, prefix reset and worker RPC. No other traffic may run on the
server. Reserve port 8000 and use fresh output directories.

```bash
export MODEL_PATH=/models/DeepSeek-V4.1-Flash
python scripts/dsv41_bench/server_steps/run.py \
  --input /path/to/dsv41-code-96k-c128.json \
  --out /path/to/results/candidate-cold \
  --rounds 5 --profile
```

For native GCS weight streaming, also set `MODEL_URI=gs://bucket/model-prefix`.
The target and DSpark models use that URI; `MODEL_PATH` remains the local
checkpoint metadata and tokenizer path. CI sets both paths and omits `--profile`.

CPU-offloaded Engram tables use prepared raw DMA transfers automatically.
The selected backend is passed to the server and recorded in the result manifest.

`run.py` starts the server, waits for HTTP health readiness,
runs a separate warmup and five formal rounds, optionally collects a separate
profile wave, and stops its server process group. The startup timeout defaults
to 3000 seconds. Compiler events in formal serving windows fail the run.
The profile-only prefill client skips a second warmup but still resets and primes
the prefix before measuring the extension. Five formal rounds plus a profile
therefore need seven priming waves instead of eight. Formal warmup, workload
lengths and round counts are unchanged. `startup.json` reports
formal and profile status separately; a profile failure still fails the run.
The harness creates fresh host-local vLLM and TorchInductor cache directories
for each launch and removes them after shutdown. This lets local workers
compile independent stage/bucket pairs concurrently and reuse matching
executables during cold startup. JAX and native Tier-2 caches are disabled,
and inherited native Tier-3 cache paths are cleared. Peer scheduling defaults
to DSv4.1 with TP1, PP1 and multiple local DP/EP ranks. The manifest records
any explicit precompile override. The prefill and two-host decode CI lanes
check each host's startup counters for deferred compilation and peer replay.

Profiles are enabled only by `--profile` and written directly under `--out/profile`.
No `ARTIFACT_LOCAL_DIR` or shared scratch directory is required. Do not enable compiler
dumps during timed startup, and never pool profiled and unprofiled rounds.

For an already running server with `server_step_worker.ServerStepWorker` loaded,
use `bench_cached_extend.py client --input INPUT --out OUTPUT --rounds 5`.
The server must use the same DP8 configuration as `run.py`.
After a completed warmup/formal run, use `--profile-only` for one diagnostic
prefill wave; the server must have been started with a profiler configuration.

### CI coverage

The four-chip prefill and eight-chip DP16 decode CI recipes use trace-first
peer replay with fresh scratch on each host.
The cases in `.buildkite/pipeline_dsv41.yml` each start one serving session with
persistent compilation caches disabled and no profile: prefill runs one warmup
plus five formal rounds; decode runs one warmup plus one formal round.
They already avoid a second server start,
so skipping the diagnostic prefill warmup does not speed up these CI cases.
The quality lane evaluates the complete GSM8K test split with 384 client requests
in flight and 48 requests per DP rank. `deepseek-v41-flash-dp8-ep` uses the decode
benchmark's CED, DSpark K5, FP8 KV, Engram offload, topology MoE preprocessing,
98,816-token context limit and `[288,2048]` compile buckets. It retains the
inherited GSM8K quality floor. GSM8K keeps its natural prompts and generation
lengths; the concurrency setting does not imply a continuously full decode batch.
`run_eval_flow.sh --lm-eval-limit none` selects the full split; numeric limits
remain available for smoke runs. TP8 serving recipes have been removed.

The same lane runs these CPU regressions on PRs as well as branch builds:

```bash
python -m pytest --confcutdir=tests/scripts \
  tests/scripts/test_dsv41_server_session.py \
  tests/scripts/test_dsv41_decode_worker_capture.py \
  tests/scripts/test_dsv41_multihost_ci.py \
  tests/scripts/test_dsv41_decode_accounting.py -q
```

## Timing and audit contract

- `startup.json` measures launch through HTTP health readiness. This includes
  model loading, engine initialization, compilation, cache work and warmup.
- `bench_cached_extend.py startup` extracts per-rank engine-init and reported-compilation
  times from the server log. Parallel rank times are never summed. These logged
  durations are not pure XLA compilation time; serialization and cache I/O can
  be included. Repeated stage-warmup records retain their separate scopes.
- `encoder_middle` requires consecutive full-DP actual2044/padded2048 chunks,
  matching contexts, no SWA replay and no decoder stage. Its numerator is
  16352 new input tokens per global step. It covers encoder layers 0–19 plus
  downstream global KV projection/write. First and tail steps remain separate.
- Natural throughput divides useful work by consecutive maximum-rank output
  observation intervals. A fully discarded asynchronous output can return
  without waiting for device completion. Therefore host cadence alone is not
  device capacity: summaries retain `capacity_qualified=false` and
  `device_seconds=null`. Use a separate device profile for completed-graph
  time, and report the exact captured graph count and coverage.
- Also report aggregate encoder throughput including first and tail steps;
  an asynchronous boundary can shift work from middle to tail. Do not label
  middle cadence as client request throughput or isolated decode capacity.
- Each formal round must complete all eight requests, hit 786432 cached
  tokens, have zero preemptions, and contain no compilation. Invalid shapes,
  missing ranks, interrupted windows and inconsistent counters fail closed.

Report node totals, values divided by eight logical devices, and values divided
by four physical chips explicitly. DSpark K5 is not a token-count multiplier.
CPU stage-call timestamps describe dispatch, not device execution duration.

## Reprocess and validate

```bash
python scripts/dsv41_bench/server_steps/bench_cached_extend.py summarize \
  /path/to/results/candidate-cold/fixed/round-1-steps.json \
  --out /path/to/recomputed-summary.json
python scripts/dsv41_bench/server_steps/bench_cached_extend.py startup \
  /path/to/results/candidate-cold/server.log \
  --out /path/to/startup-phases.json
```

Preserve input provenance, source revisions and diffs, runtime package versions,
responses, metrics, raw worker records and startup logs. `run.py` also writes
`startup-phases.json` automatically. Memory monitoring used during the original
investigation is not part of this benchmark entry point.

## Validated 96K scenario: 2026-10-13

The reference workload is 96K cached prefix + 16K new input, with the model's
1048576-token serving limit, automatic KV allocation, and three compile buckets.
The historical 64K workload used an 82944-token serving limit and is not a
matched performance baseline.

At the default 1M limit, the original full-query indexer materialized an
8-GiB FP32 score buffer before masking/top-k copies. Startup failed with a
31.40-GiB decoder temporary region. The bounded implementation completes
score/top-k selection in query tiles. The optimized implementation additionally
uses 65536 compressed key columns and 128 query rows when active lengths fit;
longer contexts retain the full-width, 32-query fallback. Candidate publication
and filtering keep their existing contracts. This changes internal working
shapes, not the serving context limit or KV budget.

### Reproduction

Use the preparation and cold-run commands above. For separate serving/client
processes (without the cold-cache startup audit):

```bash
# Terminal 1: serve with benchmark observations enabled.
export MODEL_PATH=/models/DeepSeek-V4.1-Flash
export PYTHONPATH="$PWD/scripts/dsv41_bench/server_steps${PYTHONPATH:+:$PYTHONPATH}"
TP=1 DP=8 CHUNK=2048 MAX_SEQS=1 KV_BYTES=auto \
  bash scripts/dsv41_bench/serve_cached_prefill.sh \
  --worker-extension-cls server_step_worker.ServerStepWorker

# Terminal 2: after /health returns success.
python scripts/dsv41_bench/server_steps/bench_cached_extend.py client \
  --input /path/to/dsv41-code-96k-c128.json \
  --out /path/to/results/client --rounds 5
```

Measured source: bounded baseline `c88845921`, optimized `ebbc20148`, both
based on `c4f20a56e`. Both use one four-chip v7x host (eight logical devices),
TP1/DP8/EP8, BF16 execution with FP8 KV, CED, CPU Engram offload and DSpark K5.
Runtime: torch 2.13.0+cpu, torch-tpu 0.1.1.dev20260924085621,
JAX/JAXLIB 0.10.2, libtpu 0.0.47, and vLLM revision
`e37e51dd246cf421c554e7d6f53e178e3fd29085`.

### Results

| Metric | Bounded baseline | Context bucket + query tile 128 |
| --- | ---: | ---: |
| Middle host-observed tokens/s | 64264.96 | 84609.21 (+31.7%) |
| Middle host interval median (ms) | 287.81 | 218.90 |
| Complete encoder device median (ms) | 283.76 | 213.74 (-24.7%) |
| Device-equivalent new-input tokens/s | 57626.02 | 76503.70 |
| All observed encoder steps, tokens/s | 50320.88 | 64348.47 |
| Cold HTTP readiness (s) | 1253.06 | 1463.08 |
| Maximum engine initialization (s) | 896.11 | 905.50 |
| Maximum logged compilation (s) | 784.22 | 794.28 |
| Encoder / 2048 temporary HBM (GiB) | 5.33 | 5.34 |
| Decoder / 2048 temporary HBM (GiB) | 5.47 | 5.47 |

Each run has five unprofiled rounds and 35 middle chunks. Each round completes
all eight requests, records 786432 prefix hits and zero preemptions, and passes
the no-compilation audit. Host cadence is not client request throughput.
The separate rank-0 profiles contain four baseline and five optimized complete
encoder chunks, with 20 MoE calls each; capture-boundary partial chunks are
excluded. Each full chunk accounts for 16352 new input tokens across the node.
Startup and compilation scopes overlap and must not be summed. Startup is one
observation per version; the larger total startup increase is outside the logged
compilation scope. Compiled temporary HBM is not total process HBM.

### Validation limits

The related attention kernel module passes 55 CPU tests, including query-tile,
bank, bucket-boundary and long-context fallback cases. Full serving completed
with the production context limit and automatic KV allocation.

Numerical equivalence is not established: a TPU microtest at compressed length
54269 found 138 differing selected-index positions out of 1048576 (0.0132%).
This difference was not investigated in this performance-focused run. The
benchmark's single output token does not establish model accuracy. Long-context
TPU fallback accuracy, TP>1, steady decode and mixed workloads remain unqualified;
no performance or accuracy claim is made for those modes.

## Default decode CI: DP16, C768, eight physical chips

The default decode job runs on the Kueue fleet as a two-pod JobSet,
`.buildkite/kubernetes/manifests/workloads/dsv41-dp16-decode.yaml`: two v7x
hosts of one slice, each with four physical chips/eight logical devices
(2x2x2 chip topology). TP1/DP16/EP16/PP1
keeps 48 requests per DP rank and raises global concurrency from 384 to 768.
Each request uses a 98304-token cached prefix and 512 output tokens, with
DSpark K5. Local target/draft shapes remain 288/240 rows and the target
compile buckets are `[288,2048]` for the anchor-only recipe and
`[96,192,288,2048]` for the sweep suites. KV sizing is automatic at memory
utilization 0.85, with FP8 KV/indexer, block size 256 (SWA pages stay 64
tokens) and the production max model length 1048576 (`run.py` pins it for
every scenario).

Both hosts use `TPU_DEEPSEEK_V41_ENGRAM_HBM=first`, Engram `cpu_offload=true`
and `dp_shared_memory=false`, `MOE_FUSED_EP_KERNEL_IMPL=push`,
`MOE_FUSED_EP_PUSH_SC_PREPUSH=2`, `MOE_FUSED_EP_PUSH_TC_EXCHANGE=1`, and
`TPU_MOE_EPLB_DYNAMIC=1`. This uses push dispatch from #2519 and dynamic
EPLB from #2523. The recipe retains
`MOE_FUSED_EP_PREPROCESS_BACKEND=topology` so the serve script enables
`--xla_mosaic_unsafe_allow_multicore_remote_dma=true`; push does not consume
the topology preprocessing object or require #2646's split all-gather support.
Dynamic EPLB requires `tpu-sync-torch==0.0.1.dev20261031081414` for packed
FP4 expert transfers and `libibverbs1` in the shared CI image (#2758).
The worker audit requires an EP16 mesh, the push parameters above and dynamic
EPLB enabled. Both host manifests record these settings and the tpu-sync
version, and the multihost audit rejects a host with EPLB disabled.
Each pod gets a 256 GiB in-memory `/dev/shm`, which also holds `TMPDIR`. This
decode job clears the CI image's tcmalloc preload and enables
`TPU_RECLAIM_COMPILE_MEMORY=1` with glibc. GSM8K and cached-extend retain
their DP8 recipes and allocator settings.

Each pod runs `.buildkite/scripts/run_dsv41_dp16_pod.sh`, which starts
`run_dsv41_benchmark.sh decode_dp16` for its host under
`coordinate_multihost.py`. The head pod (index 0) serves a small HTTP control
endpoint on port 18000; the worker polls it. Neither host starts serving until
both have finished image/model/input preparation, so preparation does not
consume the MP rendezvous timeout. After one warmup and one formal round, the
head asks the worker to stop; the worker stops its launcher before the DP
master and posts its `worker/` logs to the head as a tar, and only then does the
head shut down. The head then audits both hosts, publishes the GitHub check and
uploads the artifacts. An early worker exit, a silent or replaced peer, missing
logs or compiler events during either host's formal window fail the job and
stop both hosts. The existing single-host decode kernel checks run in a
separate prerequisite step on one 8-device host.

The audit requires all 16 ranks and verifies both hosts' source/runtime/model
identities. Cadence is calculated within each host's monotonic clock, taking
the maximum host interval at matching forward IDs. Never subtract timestamps
from different hosts. Actual accepted-token throughput uses the sum of host
token counts divided by the maximum host window; this is a host-observed
estimate. The primary fixed-3.47 estimate remains separate from those counters.
Per-chip throughput divides by eight. No fixed performance threshold is added.

The CI check publishes only after `audit_multihost.py` writes a successful
`benchmark/multihost-audit.json`. Artifacts include the head's `benchmark/`,
the peer's `worker/benchmark/`, raw rank records and per-host startup logs.
The multihost CI launcher does not collect profiles.

## Single-host steady decode (C384)

`bench_decode.py` measures steady decode on the same single-host TP1/DP8/EP8
configuration, with DSpark K5, 40 layers and SWA128. Prepare a dedicated input file with
`bench_cached_extend.py prepare --scenario decode`; its SHA256 is recorded.

The workload uses 384 distinct 98,304-token prompts and 512 output tokens each.

Prepare inputs for this workload, then use the shared launcher:

```bash
python scripts/dsv41_bench/server_steps/bench_cached_extend.py prepare \
  --scenario decode --dataset /path/to/longbench-v2.json \
  --tokenizer /models/DeepSeek-V4.1-Flash --out /data/dsv41-inputs.json
```

```bash
export MODEL_PATH=/models/DeepSeek-V4.1-Flash
python scripts/dsv41_bench/server_steps/run.py --scenario decode \
  --input /data/dsv41-inputs.json --out /results/decode
```

This compiles `[288,2048]`. Steady target verification is exactly
48 requests x (K + 1) = 288 rows. The 2048-token bucket covers prefix preparation
and mixed batches. The scheduler input budget is 2048. DSpark query forwards
use a separate request-based ladder: `[40,80,160,240]` rows for up to 48
requests at K5. The C8 prefill scenario has one request per DP rank; the
runner's minimum eight-request bucket gives 40 draft rows even though the
target compiles `[128,2048]`. Draft context-KV updates still consume the
target bucket.

Request count, prompt length, output length and DSpark K remain unchanged.
Startup readiness, phase timings and source/runtime identities are saved.
Persistent caches are disabled through environment variables; the compiler
retains its default serialization path.

The full-DP checks remain mandatory. They require a common C384 steady window
through the real scheduler; synthetic startup warmup does not establish this.
Historical measurements below retain their original configurations.

For manual operation, start a dedicated server (terminal 1). This lower-level
launcher retains its cache defaults; use `run.py` above for the cold-start
performance harness:

```bash
export MODEL_PATH=/models/DeepSeek-V4.1-Flash
export PYTHONPATH="$PWD/scripts/dsv41_bench/server_steps${PYTHONPATH:+:$PYTHONPATH}"
TP=1 DP=8 CHUNK=2048 MAX_SEQS=48 MAX_MODEL_LEN=1048576 KV_BYTES=auto \
  bash scripts/dsv41_bench/serve_cached_prefill.sh \
  --worker-extension-cls server_step_worker.ServerStepWorker \
  --enable-log-requests --max-log-len 0 \
  --compilation-config '{"compile_sizes":[288,2048]}' \
  2>&1 | tee /results/decode-server.log
```

After readiness, run the client in terminal 2 with a fresh output directory:

```bash
python scripts/dsv41_bench/server_steps/bench_decode.py client \
  --input /data/dsv41-inputs.json --out /results/decode \
  --server-log /results/decode-server.log
```

The default is one warmup followed by **one** formal window. `--rounds 0` runs
warmup only; `--single-window` measures an already warmed server without another
warmup. `--reuse-prefix` additionally skips priming and requires the same inputs
to be cached. Formal windows reuse prefixes primed for warmup. The client rejects
incomplete responses, missing ranks, unexpected prefix hits, preemption and
logged compilation in formal windows. Compilation
log checks cannot detect silent runtime compilation; device attribution requires
a separate profile. Run on an otherwise idle server.

For each decode wave, the client pauses scheduling and waits for the pinned
vLLM API server's `Added request` log entry for every unique request ID before
resuming. These entries are written after dispatch to the selected engine;
the initial five-second settling delay alone does not prove admission of all
long token-ID requests. Missing entries fail after 120 seconds, and old or
duplicate entries cannot satisfy the barrier. `run.py` enables request logging
with prompt logging capped at zero; manual servers need the flags shown above.
The full-DP shape and consecutive-window checks still apply after admission.

The recorder observes native output consumption without additional device waits.
The summary retains only consecutive full-C decode observations: 48 requests,
288 target rows and 240 draft rows per rank, with five scheduled drafts/request.
Mixed phases, membership changes, gaps and drain observations split/exclude
windows. At least eight intervals in a segment of ten observations are required.
Node cadence uses the latest rank observation, never the sum of rank times.
The primary `decode_throughput` metric estimates throughput from the median
host-observation step interval:

```text
fixed_accepted_tokens_per_request_step = 3.47
decode_tokens_s = global_concurrency * 3.47 / median_step_seconds
```

The fixed 3.47 tokens/request/step is a reporting constant, not the measured
acceptance of the run. It holds token yield constant when comparing step
cadence. The summary and each printed round report this estimate at node,
logical-device and physical-chip scope. Median step time uses the same
qualifying consecutive full-C observations as before. It reduces the effect
of occasional long intervals but does not measure sustained output over the
whole window. Do not compare this estimate directly with historical primary
metrics that used actual acceptance; recompute those from median step time
with the same 3.47 constant.

`categories.decode.global_tokens_s` and its per-device/per-chip values retain
the observed window rate: accepted output tokens divided by the common
host-clock window duration. They carry `throughput_basis=observed_window`;
`decode_throughput` carries
`basis=fixed_accepted_tokens_median_step_estimate` and
`accepted_tokens_per_request_step=3.47`. Actual mean accepted tokens per
request/step, including bonus tokens, remain in
`categories.decode.mean_tokens_per_request_step`. The GitHub Check labels the
fixed estimate and reports median step time. For multiple formal rounds, it
takes the median of each round's throughput. Report both metrics with their
labels. Host cadence is distinct from isolated target/draft device
duration. Contexts derived from accepted outputs are reported separately from
asynchronous scheduler metadata.

Reprocess saved observations without running the model:

```bash
python scripts/dsv41_bench/server_steps/bench_decode.py summarize \
  /results/decode/round-1-steps.json --scenario decode \
  --out /results/decode/reprocessed.json
```

CPU regression tests cover rank alignment, window boundaries, output accounting
and native output capture in `tests/scripts/test_dsv41_decode_*.py`.

Use `run.py --scenario decode --profile` to run one warmup and one formal
benchmark window, then a separate synchronized six-step profile on the same
server. Traces are written directly to `--out/profile` and per-rank capture
records to `--out/fixed-profile/synchronized-profile`. Timing summaries exclude
profiling. All eight ranks capture at the
same DP boundaries; validate XPlane coverage instead of the optional Chrome JSON.

### Validated 96k/C384 result (indexer tiles + 288 bucket)

Same host and recipe, epic/dsv41 `c7f2aea` plus the request-row indexer tiles,
the decode-shaped query-tile bypass and the `[288,384,2048]` buckets; one formal
window after warmup:

| Metric | `c7f2aea` | This change |
| --- | ---: | ---: |
| Steady host-observation step median | 309.19 ms | 139.93 ms |
| Steady step P90 (linear interpolation) | 309.92 ms | 141.49 ms |
| Accepted + bonus output throughput | 4,954.18 tok/s | 10,885.18 tok/s |
| Valid full-DP step intervals | 79 | 83 |
| Accepted outputs / request / step | 4.034 | 4.030 |

### Earlier validated 96k/C384 result (#1890, buckets `[384,2048]`)

On four physical v7x chips (eight logical devices), TP1/DP8/EP8, DSpark K5,
40 layers and SWA128, one formal window after warmup produced:

| Metric | Result |
| --- | ---: |
| Steady host-observation step median | 210.4713 ms |
| Steady step P90 (linear interpolation) | 212.2321 ms |
| Accepted + bonus output throughput | 7,291.18 tok/s |
| Valid full-DP step intervals | 80 |
| Common throughput window | 16.86161153 s |
| Accepted + bonus tokens in that window | 122,941 |

Each rank had 48 requests, 288 target rows and 240 draft rows. The formal
window had zero preemptions and no logged compilation. Throughput already
includes accepted drafts and bonus tokens; do not multiply it by K.

A separate synchronized capture recorded six main-model and six draft-module
executions on each of eight device planes. The maximum device span was
1.299657 seconds; all ranks captured ticks 32 through 37. Raw XPlane validation
found no warnings or errors. Chrome conversion's event cap does not establish
raw XPlane truncation. Full layer-by-layer coverage and model quality remain
unqualified; the profile lacks embedded HLO protos for static-memory analysis.
