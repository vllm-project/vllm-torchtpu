# GLM Loop serving checks

## Full model, 8 or 16 physical chips

These are two independent serving tests. Each TPU7x host has four physical
chips and eight logical devices. Use the same commit and matching vLLM
environment on every host. For PP4, use a torch-tpu build with stage-local
Pallas meshes (the single-host test used 0.3.0). Each PP column stays
on one host. EP spans hosts. Leave the vLLM node count at its default
of one per replica. Use a private test network. The API listens on all
interfaces of host 0 on port 8000 and DP uses port 29500.

### Start one server process per host

From the repo root, set `LEADER_ADDR` to a reachable address of host 0,
`HOST_RANK` to the zero-based host index and `MODEL_DIR` to the local
78-layer FP8 checkpoint directory. Supply the same model on all hosts.
Use the cluster's own TPU worker and topology environment. Check the
generated environment overrides and exact vLLM argv with `--dry-run`.

```bash
export LEADER_ADDR="${LEADER_ADDR:?set the address of host 0}"
export HOST_RANK="${HOST_RANK:?set the zero-based host index}"
export MODEL_DIR="${MODEL_DIR:?set the checkpoint directory}"
# Choose one mode across all hosts.
MODE=prefill  # 8 chips, ranks 0 and 1
# MODE=decode  # 16 chips, ranks 0 through 3
args=(--mode "$MODE" --model "$MODEL_DIR" --load-format auto)
python scripts/glm54_bench/multihost.py "${args[@]}" --dry-run
python scripts/glm54_bench/multihost.py "${args[@]}"
```

For a checkpoint-free bring-up, run the following on each host with
the same mode, address and rank settings. Use an empty output directory.

```bash
python scripts/glm54_bench/prepare.py --full --output /tmp/glm-loop-full
python scripts/glm54_bench/multihost.py --mode "$MODE" \
    --model /tmp/glm-loop-full --load-format dummy
```

| Mode | Hosts | PP / TP / DCP | DP global / local | EP | Headless DP start ranks | Compile sizes |
| --- | --- | --- | --- | --- | --- | --- |
| prefill | 2 | 4 / 1 / 1 | 4 / 2 | 4 | 2 | 16, 1024 |
| decode | 4 | 1 / 2 / 2 | 16 / 4 | 32 | 4, 8, 12 | 16, 32, 48, 1024 |

Both modes use token IDs, BF16 activations, FP8 KV, EP weight filtering,
prefix caching, 8 sequences per DP rank, 1024 batched tokens and a model
limit of 1048576. Record the KV groups and available blocks per engine
after startup. The limit alone says nothing about resident concurrency.
The memory utilization target defaults to 0.90. Adjust it consistently on
all hosts if needed and repeat the capacity check. Leave block counts on auto.

- Both multihost modes default `VLLM_ENGINE_READY_TIMEOUT_S=7200` (overridable
  in the environment before launch) so multi-bucket XLA compilation, weight
  prefetch, and peer replay do not trip upstream vLLM's 600-second engine-ready
  timeout. Cycle-0 → Cycle-1 Bank A SparseCore-gathered KV HBM reuse
  (`TPU_GLM_LOOP_SHARE_GATHER_KV=1`) is enabled by default across `PP=4`
  prefill (per-microbatch ping-pong buffers on middle stages `PP1` and `PP2`
  only, leaving `PP0` and `PP3` HBM untouched) and `PP=1` decode (`num_tokens
  <= 64`, zero `T=1024` or KV-block capacity overhead); set
  `TPU_GLM_LOOP_SHARE_GATHER_KV=0` before launch for baseline A/B comparisons.
- Prefill uses synchronous chunked execution and hand-off depth 2.
  Physical layers 26/14/14/24 occupy 26/28/28/24 slots. Stage 1 sends
  the last first-visit Top-K table (anchor 38 in the synthetic model).
  Stage 2 reuses it in slots 40, 41, 68 and 69. The second visit shares
  weights and has its own window KV. There is no draft model. On single-request
  1,024-token prefill chunks with DCP=1 and SWA-128, the guarded compact
  window path (`kernels/mla/sparse/window_compact.py`) activates automatically
  and falls back to the general gather path for mixed or decode steps.
- Decode uses interleave 4, asynchronous scheduling and five MTP drafts.
  The checkpoint needs an MTP layer. A full step has up to 48 verification
  rows per engine. Check the sampled scheduler log and per-engine counters
  for occupancy, draft acceptance, preemption and actual output. Non-dummy
  multihost runs automatically pass `--safetensors-load-strategy=prefetch`.
  Multihost decode defaults to `USE_MOE_FUSED_EP_KERNEL=1`,
  `MOE_FUSED_EP_KERNEL_MIN_TOKENS=0`, and `TPU_GLM52_SGL_MOE_DECODE=1`
  (engaging the EP32 SGL MoE decode kernel on 16- and 48-row steps and
  fused EP MoE v2 on other buckets, while PP4 prefill keeps the
  grouped-matmul MoE path), as well as `TPU_PRECOMPILE_BIGGEST_FIRST=1` and
  `TPU_PRECOMPILE_PEER_WAIT_S=3300`. With parallel precompile and peer
  replay enabled, this starts the largest bucket first and gives peers
  time to reuse it. Set any of these variables before launch to override it.
  Optional decode flags verified with MTP5 are `TPU_DP_VOCAB_PARALLEL=1`,
  `TPU_DP_VOCAB_PARALLEL_LM_HEAD_ONLY=1`, `TPU_GREEDY_TOP_TOKENS=1`, and
  `VLLM_TPU_FUSED_DRAFT_LOOP=1` (all default off).

### Run clients on host 0

Wait for all engines to initialize. Pass `--wait-ready` (default 5400 seconds,
or `--wait-ready 7200`) to let `smoke.py` poll `/health` through cold XLA and
MTP warmup instead of using a short external timeout. Run the short probe
first, then use only the block matching the running server.

```bash
python scripts/glm54_bench/smoke.py --wait-ready --boundaries --output /tmp/boundaries.json
```

On 8 chips, exercise four and eight sequences per rank on the same server.

```bash
for c in 16 32; do
    python scripts/glm54_bench/smoke.py --chips 8 --long-context prefill \
        --concurrency "$c" --trials 3 --output "/tmp/prefill-c$c.json"
done
```

On 16 chips, run the 90K baseline and the 100K capacity test separately.

```bash
for n in 90000 100000; do
    python scripts/glm54_bench/smoke.py --chips 16 --long-context decode \
        --concurrency 128 --decode-length "$n" --trials 3 \
        --output "/tmp/decode-${n}-c128.json"
done
```

| Hot prompt | Prime input → output | Expected cached tokens | Hot output |
| ---: | ---: | ---: | ---: |
| 61440 | 49153 → 1 | 49152 | 1 |
| 90000 | 89986 → 64 | 88064 | 1024 |
| 100000 | 99986 → 64 | 98304 | 1024 |

Each trial uses a fresh salt per request and pins the two waves to matching
DP ranks. The client fails on a wrong cache hit or completion length.
Results include timings for each pair, median client wall time and final
token IDs. The hot rate counts uncached prompt tokens for prefill and
completion tokens for decode. It includes client serialization and I/O.
C128 describes offered concurrency. Check engine metrics for eight running
requests on each of the 16 ranks before claiming sustained full occupancy.
Real-weight correctness, actual capacity and multi-host throughput require
separate device validation.

### Reuse one warmed service for benchmark, XProf and 1M checks

Use an isolated network and synchronized host clocks. On **every host**, run
the multihost launch above with `--result-dir "$RESULT_DIR"`. Choose an
absolute fast local scratch directory (local disk or tmpfs, not a remote FUSE
mount) with enough space for the captures: on decode, `RecordingScheduler`
appends per-step JSONL to `$RESULT_DIR/host-$HOST_RANK/steps-$DP.jsonl` on the
scheduling thread, and writing directly to a high-latency FUSE mount can
introduce multi-second tail stalls. Also keep `TMPDIR` off small tmpfs volumes
during profiler gzip export, and place `VLLM_CACHE_ROOT` on fast local storage
(for example `/dev/shm` or local SSD) when using parallel precompile on decode.
The command creates a new `host-$HOST_RANK` under it, enables development RPCs
and binds HTTP to host 0's loopback interface. DP continues to use
`LEADER_ADDR`. The optional prefill-only `--retain-full-kv` retains all Loop 1
KV while preserving the causal SWA-128 mask. Record that choice separately.

On host 0, after health and short probes succeed, set `MODE` to the same
mode as the server. Use the [GLM-5.2 reference token matrices](../glm52_bench/README.md).
The client checks their SHA-256 and assigns each request to the same DP for
priming and measurement.

```bash
case "$MODE" in
  prefill) DATA=/data/longbench-code-c64-p49152-e12288.npy ;;
  decode)  DATA=/data/longbench-code-c128-p89984-e16.npy ;;
esac
cd scripts/glm54_bench
python bench.py "$MODE" "$DATA" "$RESULT_DIR/benchmark.json" --phase benchmark
python bench.py "$MODE" "$DATA" "$RESULT_DIR/profile.json" --phase profile
python million.py "$MODE" "$MODEL_DIR" "$RESULT_DIR/million.json"
python bench.py "$MODE" "$DATA" "$RESULT_DIR/replay.json" --phase replay
```

- Benchmark uses three trials per case. Both C16 and C32 default to 1
  generated token to avoid mixing decode steps into prefill. This also
  applies to profile, replay and `smoke.py --long-context prefill`. Use
  `--output-len` to override. Rates count 12,288 new prompt tokens per
  request over client wall time, divided by eight chips. C128 generates 1,024
  tokens per request and verifies 88,064 cached tokens. All requests check
  usage and returned IDs. The JSON medians are client rates. Replay uses one
  fresh trial per case.
- Profile primes fresh prefixes and checks that every engine has zero running
  and waiting requests for five seconds before each RPC. It uses the same
  capture worker and [rank audit](../glm52_bench/audit_profile.py) as GLM-5.2.
  Prefill skips eight full chunks and records four. Decode requests 512 output
  tokens and records six full steps. Keep profile timings separate from
  benchmark results. Use a fresh service directory for a new capture campaign.
- The optional no-argument `glm_memory_snapshot` collective RPC on a drained
  server gathers all DP groups by profile rank. It reports per-device current
  HBM usage, limit, peak if exposed, and the worker KV block count and size.
  A null peak means the underlying allocator query has no peak counter.
- The 1M probe loads `tokenizer.json` locally. Cold and extended prompts both
  contain 1,048,544 tokens including a retrieval code at offset 786,432.
  They diverge after 1,036,288 shared tokens. MTP lookahead may invalidate
  the last 2,048-token page on decode. Check the actual hit in the result.
  Cold and extend default to 32 output tokens for retrieval. Synthetic
  prefill defaults to one. Use `--output-len 1` for a capacity and cache
  check with no extra decode steps. Values from 1 through 7 skip the
  eight-digit retrieval check. The maximum is 32 to fit the context limit.
  Decode also tests 1,047,552 input plus 1,024 generated tokens regardless
  of this option.
  For a dummy smoke test only, replace the dataset and tokenizer arguments
  with `synthetic`. This skips semantic retrieval.

Gather all host directories and leader JSON files into one `RESULT_DIR`.
From the repository root in the serving environment run

```bash
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python scripts/glm52_bench/audit_profile.py "$MODE" "$RESULT_DIR" > "$RESULT_DIR/audit.json"
if [ "$MODE" = decode ]; then
  python scripts/glm54_bench/steady.py "$RESULT_DIR" > "$RESULT_DIR/steady.json"
fi
```

The decode reducer uses scheduler completion timestamps outside profile.
It finds the longest continuous window with eight independent requests,
six scheduled tokens and five drafts per request on **all 16 DPs**. Missing
and final steps break the window. It counts outputs after the left endpoint
of each interval. The emitted rate sums the 16 per-DP output rates and divides
by 16 physical chips. The fixed rate uses 128 × 3.3 / 16 divided by the mean
of per-DP step durations in seconds. Clock skew, preemption counters and each
rank's interval count should be checked before comparing results.

For these non-final verification rows each request emits one ordinary
sample plus its accepted drafts. `verified_requests` counts request-step
pairs. The reducer reports emitted tokens, accepted drafts and proposed
drafts separately. The 3.3 figure is a fixed comparison rate. Decode
profile metadata also records `runner_steps` after input preparation. Check
the trial and eight routed request indices per DP, eight query lengths of
six, eight host draft lengths of five and 48 unique asynchronous token
substitutions on each worker. A padded 48-token trace can also contain
eight four-draft requests. The host observations do not copy TPU tensors.
`sampling-*-rank*.json` records worker sampling settings at device init
and the resolved model owners when arming each profile capture.

### Evaluate accuracy on the decode server

Run from the repository root on host 0 with real weights, the matching local
tokenizer and an idle server. Install `duckdb` for packaging, `aiohttp` and
`transformers` for the client, and `math-verify[antlr4_13_2]==0.9.0` for scoring.
Use the split filenames in [eval_inputs.py](eval_inputs.py). Supply a JSON
mapping from filename to SHA-256 digest and use a fresh results directory.

```bash
bundle=$(python -m scripts.glm54_bench.eval_inputs "$SPLITS" eval.json.gz --hashes hashes.json)
deadline=$(python -c 'import time; print(time.monotonic() + 7200)')
python -m scripts.glm54_bench.multi_eval "$MODEL_DIR" eval.json.gz "$RESULTS" \
    --sha256 "${bundle%% *}" --deadline "$deadline"
```

Optionally run `max_eval` with the same positional arguments and digest.
Pass `--end` and `--hard-end` as Unix timestamps. The earlier deadline applies.
Keep the initial and max results together. Obtain HumanEval verdicts from an
isolated runner. Each JSONL record needs `id`, `candidate_sha256` (UTF-8 bytes
of the prediction or empty string), `correct` and `result` (`pass` on success).

```bash
python -m scripts.glm54_bench.rescore_eval eval.json.gz "$RESULTS" verdicts.jsonl scores.json
```

### Reference readback

Multi-host measurements with an FP8 78-layer GLM-5.4 checkpoint on TPU v7x
(PP4 prefill with `torch-tpu==0.3.0`, `--retain-full-kv`, MTP off; decode with
`torch-tpu==0.2.0`, `TPU_DP_VOCAB_PARALLEL=1`,
`TPU_DP_VOCAB_PARALLEL_LM_HEAD_ONLY=1`, `TPU_GREEDY_TOP_TOKENS=1`,
`VLLM_TPU_FUSED_DRAFT_LOOP=1`) provide a unit and sanity check. These are
historical measurements without an all-optimizations-off comparison.
Prefill reports three-trial medians with **16 output tokens**. Rerun with
the current one-token default for isolated prefill. Decode reports one
trial with scheduler logs on local tmpfs. A replay reached 272.05 emitted
tok/s/chip, with matching output hashes for 113 of 128 requests.

| Case | Topology | Metric | Observed | Notes |
| --- | --- | --- | ---: | --- |
| Prefill C16 | 8 chips, PP4×DP4 | New prompt tok/s/chip (client wall) | 1,789.90 | TTFT p50 7.905 s; 1M cold+extend retrieval pass; replay +0.22%; PP2 local period ~230 ms |
| Prefill C32 | 8 chips, PP4×DP4 | New prompt tok/s/chip (client wall) | 1,936.64 | TTFT p50 13.739 s; replay +0.15%; PP0–3 drained HBM 85.29 / 61.34 / 61.12 / 84.35 GiB |
| Decode 90K C128 | 16 chips, TP2/DCP2×DP16 EP32 MTP5 | Steady emitted / fixed 3.3 / client (tok/s/chip) | 272.30 / 195.98 / 126.01 | 134.71 ms steady step, 71.7% estimated draft acceptance (4.585 tok/verify), zero preemptions |

Known follow-up bottlenecks observed in these captures:

- **Decode device step (~134.8 ms)**: four full unified KV cache copies per
  step (~60 ms total, overlapping in part with async ops) traced to
  `scatter_unified_sparsecore_cache` outputs on colliding prefix/window HMA
  slots; see follow-up work on physical cache slot isolation.
- **Decode host step variance**: step times drifted upward across trials with
  multi-second gaps when `$RESULT_DIR` pointed at remote FUSE storage; keep
  `--result-dir` on local scratch.
- **Prefill PP4 stage gap**: PP2 spends ~148–149 ms across its two visits with
  a ~77–78 ms inter-visit gap inside the ~230 ms cycle, and PP0 sits near the
  90% HBM budget.

## Single-host diagnostic on 4 chips

This recipe exercises a synthetic text model on one TPU7x host with eight
logical devices. It uses the full hidden size, expert count, Top-2048 and
128-token causal window. Original layers 0–3, 26–31 and 54–55 map to 12
physical layers. The six middle layers run twice for 18 target slots. The
optional MTP layer has physical index 12 and a separate draft namespace.

### Run

From the repo root, use a [TorchTPU installation](../../docs/getting_started/installation.md)
with the source checkout and the matching vLLM version. No checkpoint or
tokenizer is needed. Use a new model directory for each configuration.

```bash
python scripts/glm54_bench/prepare.py --output /tmp/glm-loop
python scripts/glm54_bench/serve.py --model /tmp/glm-loop --mode pp1 --dry-run
python scripts/glm54_bench/serve.py --model /tmp/glm-loop --mode pp1
```

The launcher checks the platform plugin and visible devices in a separate
process. Use `--preflight` alone for the host report. The stage mesh check
reports the installed API only. The single-host defaults skip the GCE
metadata query, while the JAX probe still verifies the devices.

After the server is ready (cold `mtp5` compiles eight local workers across
`[16, 32, 48, 1024]`, MTP draft graphs, and spec-decode warmup in ~1,820 s on
one 4-chip v7x host, so `serve.py` defaults `VLLM_ENGINE_READY_TIMEOUT_S=7200`
and `--wait-ready` waits up to 5,400 s by default), run the probe in a second
terminal on the same host.

```bash
python scripts/glm54_bench/smoke.py --wait-ready --boundaries --output /tmp/pp1.json
```

The probe pins requests to DP rank 0. It compares 16 greedy token IDs from
a cold 4,225-token prompt against the same prompt after priming a new cache
salt with 4,112 matching tokens and one different token. The extra 16 matching
tokens cover MTP hash lookahead. The probe requires exactly 4,096 cached tokens
on extend. The 129-token suffix crosses the window length.
A missing usage record or empty token list fails the probe.
The optional boundary sweep checks 127/128/129, 1023/1024/1025,
2047/2048/2049 and 4223/4224/4225 input tokens. The last three include
a second run after priming the prefix.

### Comparisons

Stop the server before changing modes. Keep the same model directory and
give each probe a fresh result path.

| Mode | PP | TP | DCP | DP | EP | Draft tokens |
| --- | --- | --- | --- | --- | --- | --- |
| pp1 | 1 | 1 | 1 | 8 | 8 | 0 |
| dcp1 | 1 | 2 | 1 | 4 | 8 | 0 |
| dcp2 | 1 | 2 | 2 | 4 | 8 | 0 |
| mtp5 | 1 | 2 | 2 | 4 | 8 | 5 |
| pp4 | 4 | 1 | 1 | 2 | 2 | 0 |

- The `PP=1` modes (`pp1`, `dcp1`, `dcp2`, `mtp5`) default to
  `USE_MOE_FUSED_EP_KERNEL=1`, `MOE_FUSED_EP_KERNEL_MIN_TOKENS=0`, and
  `TPU_GLM52_SGL_MOE_DECODE=1` (overridable in the environment before
  launch), while `pp4` keeps the grouped-matmul MoE path.
- Repeat a mode with `serve.py --retain-full-kv` to keep all Loop 1 KV while
  preserving its window mask. Compare the probe token IDs at fixed placement.
- In the three DP4 modes, add `--decode-batch` to **smoke.py** to request
  eight independent sequences per DP rank. Confirm the actual scheduled
  batch and verify rows from the server before reporting full occupancy.
  The MTP5 scheduler logs `GLM Loop verify rows=48` only when all eight
  sequences have five draft tokens and six scheduled positions each. The
  returned counts reflect engine output, including length truncation.
- For a cache replay experiment, `--num-gpu-blocks-override` on **serve.py**
  pins a previously measured per-worker block count. This can skip memory
  profiling. Matching the block count alone does not guarantee a cache hit.
  The API's `num_gpu_blocks` gauge aggregates engines. Use the worker value
  when pinning. The default `--gpu-memory-utilization=0.90` sizes the cache
  during startup. Monitor actual peak device usage, including compile and
  temporary buffers. For a more conservative MTP5 launch use
  `--gpu-memory-utilization=0.75`.
- Retain the command, package versions, layer map, page layout, block counts,
  device memory and server logs alongside each result. A successful HTTP
  probe alone cannot establish intermediate tensor parity, rollback behavior,
  acceptance rate or model accuracy. Dummy initialization is shape dependent.
  Verify identical global weights before comparing different TP layouts.

### Folded prefill

Use a runtime with stage-local meshes. Check the planned transfers offline,
then verify the runtime and start a four-chip PP4 server on one host.

```bash
python scripts/glm54_bench/folded.py --model /tmp/glm-loop
python scripts/glm54_bench/serve.py --mode pp4 --preflight
python scripts/glm54_bench/serve.py --mode pp4 --model /tmp/glm-loop
```

Stages own 4/2/4/2 physical layers and 4/4/8/2 execution slots. The path
0 → 1 → 2 → 1 → 2 → 3 carries the layer-26 index table on the first
1 → 2 transfer and the second gate's input and beta on the next. Stage 2
retains both index tables until the return visit. Each stage processes
one chunk at a time. The two DP columns can have different active requests.
The launcher disables peer replay and dynamic chunk selection for PP4.
For four-chip PP4, `serve.py` defaults to `--pp-handoff-depth 2`, matching
multihost prefill. This interleaves two microbatches across stages 1 and 2
and overlaps stage sends and receives. Pass `--pp-handoff-depth 1` for
synchronous sends. Middle stages snapshot and restore
Cycle-0 Top-K tables and gate state across interleaved visits so both DP
columns advance in EP lockstep while keeping at most seven posted ICI receives
per stage.

In a second terminal, exercise each column in isolation, issue concurrent
multi-chunk requests on both columns, disconnect a stream after its first
event, then check the original request again. Check the server's abort
counter separately to confirm the disconnect reached the scheduler.

```bash
python scripts/glm54_bench/smoke.py --pipeline --boundaries --output /tmp/pp4.json
```

### Long-context probes

Use the prefill command with the PP4 server, then switch to the DP4 MTP5
server for decode. Each client sends eight independent requests per DP
rank. All warmups must finish before the hot wave starts.

```bash
python scripts/glm54_bench/smoke.py --long-context prefill --output /tmp/pp4-long.json
python scripts/glm54_bench/smoke.py --long-context decode --output /tmp/mtp5-long.json
```

| Phase | Requests | Shared prefix | Prime input → output | Hot input → output | Required hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill | 16 | 49152 | 49153 → 1 | 61440 → 1 | 49152 |
| Decode | 32 | 89984 | 89986 → 64 | 90000 → 1024 | 88064 |

The prime diverges immediately after the shared prefix. A prompt ending
exactly at 49152 can lose a page of reuse. Each paired request uses a
fresh salt and the same DP rank. The JSON records client wall time and
the emitted token IDs. These tests exercise the cropped model. Use server
statistics to check actual verify batch occupancy.
