# GLM Loop serving checks

Run the commands from the repository root. Each TPU7x host has four chips
and eight logical devices. Use the same checkout, vLLM environment and
checkpoint on every host. PP4 needs a torch-tpu build with stage-local
Pallas meshes. The launcher selects the performance settings for each
topology. No performance environment variables are required.

| Server | Chips | PP / TP / DCP | DP global / local | EP | Compile sizes |
| --- | ---: | --- | --- | ---: | --- |
| Full prefill | 8 | 4 / 1 / 1 | 4 / 2 | 4 | 16, 1024 |
| Full decode | 16 | 1 / 2 / 2 | 16 / 4 | 32 | 16, 32, 48, 1024 |
| Dummy pp4 | 4 | 4 / 1 / 1 | 2 / 2 | 2 | 16, 1024 |
| Dummy mtp5 | 4 | 1 / 2 / 2 | 4 / 4 | 8 | 16, 32, 48, 1024 |

## E2E benchmark and profile

Start one process per host on a private network. Supply host 0's reachable
address and this host's zero-based rank (0–1 for prefill, 0–3 for decode).
Choose a fresh absolute directory on fast local storage for the launch
plan, asynchronous scheduler logs and XProf traces. Keep host clocks in sync.

Use the official HuggingFace `zai-org/GLM-5.4-FP8` checkpoint directly (78
physical layers plus the MTP layer, 142 shards, block-128x128 FP8) with no
offline weight conversion. `vllm-torchtpu` performs 1-stage online
requantization from block-128x128 FP8 to per-channel FP8 on load. Do not use
the MXFP8 `zai-org/GLM-5.4` checkpoint, which the launcher rejects.

```bash
export LEADER_ADDR=host0 HOST_RANK=0
MODE=prefill  # or decode
MODEL_DIR=/models/GLM-5.4-FP8
RESULT_DIR=/tmp/glm-loop-$MODE
python scripts/glm54_bench/serve.py --mode "$MODE" --model "$MODEL_DIR" \
    --result-dir "$RESULT_DIR"
```

Add `--dry-run` to inspect the same argv and selected environment settings
written to `host-<rank>/launch.json` without starting a worker. With
`--result-dir`, development RPCs are enabled and the API listens on host 0's
loopback port 8000. DP uses port 29500. Omitting the directory disables
instrumentation and development RPCs and exposes the API on all interfaces
of host 0. Profile and max evaluation require the instrumented launch.

On host 0, use the reference token matrices below. The expected SHA-256
digests are pinned in [bench.py](bench.py).
The client checks the matrix digest, primes fresh prefixes, pins each hot
request to its original DP rank and verifies cache hits and output lengths.
For a functional check, substitute `synthetic` for the matrix path.

```bash
python scripts/glm54_bench/smoke.py --wait-ready 7200 --output "$RESULT_DIR/smoke.json"
case "$MODE" in
  prefill) DATA=/data/longbench-code-c64-p49152-e12288.npy ;;
  decode)  DATA=/data/longbench-code-c128-p89984-e16.npy ;;
esac
python scripts/glm54_bench/bench.py "$MODE" "$DATA" "$RESULT_DIR/benchmark.json"
```

The default runs three unprofiled trials per case, then profiles the same
warm service with fresh prefixes. Use `--phase benchmark`, `--phase profile`
or `--phase replay` for a separate run with a new output filename. Replay
runs one unprofiled trial. Choose a fresh service directory for new captures.

| Case | Input | Cached | Benchmark output | Profile output |
| --- | ---: | ---: | ---: | ---: |
| Prefill C16, C32 | 61440 | 49152 | 1 | 1 |
| Decode C128 | 90000 | 88064 | 1024 | 512 |
| Decode capacity C128 | 100000 | 98304 | 1024 | unavailable |

For the separate capacity check use `bench.py decode synthetic-100k` with a
fresh output path. Use `--output-len` to change the hot output length.
Medians count uncached prompt tokens for prefill and emitted tokens for
decode, divided by client wall time and physical chip count. Only the
unprofiled trials contribute. Check preemptions and KV capacity before
interpreting concurrency as sustained occupancy.

Collect the host directories and client JSON files under one result directory.
Check every rank's profile. For decode, reduce the scheduler logs after flush.

```bash
PYTHONPATH=src:. python scripts/glm54_bench/audit_profile.py "$MODE" "$RESULT_DIR" > "$RESULT_DIR/audit.json"
if [ "$MODE" = decode ]; then
  python scripts/glm54_bench/steady.py "$RESULT_DIR" > "$RESULT_DIR/steady.json"
fi
```

`steady.py` finds the longest common full-batch window across all 16 engines.
It counts actual outputs from eight requests with five drafts each, excluding
the initial timestamp and incomplete or final steps. The fixed 3.3 tokens
per verification rate is a comparison metric. Check `runner_steps` for
unpadded row lengths and `sampling-*-rank*.json` for loaded sampling owners.

### Launcher defaults

- Both paths use token IDs, BF16 activations, FP8 KV, up to eight requests
  per DP, 1024 batched tokens and 1,048,576 maximum context. Retaining SWA
  prefix blocks every 2048 tokens aligns both PP4 and DCP2 extensions.
  Dense indexer V2, gathered KV reuse and the Pallas lowering cache default on.
- Full runs load weights directly from official block-128x128 FP8 checkpoints
  with 1-stage online per-channel FP8 requantization at load time. Conflicting
  blockwise requantization environment overrides (`REQUANTIZE_BLOCK_SIZE`,
  `MOE_REQUANTIZE_BLOCK_SIZE`, `ENABLE_QUANTIZED_MATMUL_KERNEL`) are cleared
  from the server environment on both prefill and decode.
- Prefill uses chunked PP4, handoff depth two and serial compilation. Full
  prefill uses the device order `0,2,4,6,1,3,5,7` for paired EP4 reduction
  when the runtime IDs form chip pairs. This changes BF16 reduction order.
  Set `VLLM_TPU_DEVICE_ORDER` to an empty string to use native ordering.
  The launcher disables conflicting decode MoE and sampling settings.
- Decode uses asynchronous MTP5, interleave four, fused draft, skipped MoE
  padding and EP-sharded LM heads with TP-local input embeddings. The target
  uses greedy top tokens or non-greedy sampling according to the request.
  The SGL MoE specialization requires EP32. Kernel guards still apply.
  Parallel precompile starts with the largest bucket. Peer replay requires
  the standard compile cache and waits up to 3300 seconds (1800 on dummy).
  Keep the cache on fast local storage. Existing decode flags can be
  overridden consistently across hosts for controlled comparisons.

## Max-effort non-greedy evaluation

Use the idle instrumented full decode server on host 0, real weights and
the matching local tokenizer. Package the local splits in
[eval_inputs.py](eval_inputs.py) with `duckdb` and a JSON file mapping each
filename to its SHA-256 digest. Existing bundles with extra few-shot rows
are accepted. The client needs `aiohttp` and `transformers`.

```bash
bundle=$(python -m scripts.glm54_bench.eval_inputs "$SPLITS" eval.json.gz --hashes hashes.json)
python -m scripts.glm54_bench.max_eval "$MODEL_DIR" eval.json.gz "$RESULT_DIR/eval" \
    --sha256 "${bundle%% *}" --datasets aime24 aime25 gpqa math500 mmlu humaneval
```

The client sets reasoning effort to `max`, temperature to 1.0, top-p to
0.95, top-k to -1 and the completion budget to 131,072 tokens. It waits for
idle engines and verifies both TP workers' generator seeds on all 16 engines
before each dataset. Seeds 0–3 each cover four engines. AIME runs each
question once per seed, with accuracy averaged over all draws. Other tasks
run once per question. Seeds apply to engine streams. Scheduling and retries
can change individual outputs. Omitting `--datasets` includes GSM8K as well.

Use a new output directory. `run.json` records the intended datasets and
input digest. Each dataset produces raw JSONL and a provisional summary.
Use the offline scorer for final results. It verifies the protocol, trial
identity, question coverage and response fields. Inspect errors, retries,
truncations and unfinished reasoning before reporting a score.

```bash
python -m scripts.glm54_bench.rescore_eval eval.json.gz "$RESULT_DIR/eval" scores.json \
    --verdicts verdicts.jsonl
```

MATH-500 scoring needs `math-verify[antlr4_13_2]==0.9.0`. Only HumanEval
needs `--verdicts`. Run generated code in a separate sandbox. Supply one
JSONL row per question with `id`, `candidate_sha256` (UTF-8 prediction or
empty string), `correct` and `result` (`pass` on success).

## Four-chip dummy model

Prepare the 12-layer FP8 configuration in an empty directory. Pick `pp4`
for prefill or `mtp5` for decode. The launcher probes the host in a child
process before starting vLLM. Use `--dry-run` to inspect the command on CPU.

```bash
python scripts/glm54_bench/prepare.py --output /tmp/glm-loop-12
python scripts/glm54_bench/serve.py --model /tmp/glm-loop-12 --mode mtp5
```

In a second terminal, match the client to the running server. Dummy prefill
uses C8 and C16. Dummy decode uses C32. Both use the same cache checks and
rate definitions as the full benchmark. These runs check execution and
scaling on synthetic weights. Accuracy requires the real checkpoint.

```bash
python scripts/glm54_bench/smoke.py --wait-ready 7200 --boundaries --output /tmp/smoke.json
python scripts/glm54_bench/bench.py decode synthetic /tmp/dummy.json --dummy
```

For a short decode batch use `smoke.py --decode-batch` with an output path.
Leave KV sizing automatic unless replaying a previously measured
`--num-gpu-blocks-override` for the same host and model.
