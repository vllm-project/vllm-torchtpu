# GLM-5.2 FP8 serving benchmarks

Launch one server per topology and reuse it for all waves of that case.
Run on v7x with an official GLM-5.2 FP8 checkpoint, FP8 KV and a 1,048,576-token
context limit. The reference image is
`vllm/vllm-torchtpu:nightly-20261208-722b57f-v0.34.0`. Use the checkout under
test on every host (verify `vllm_torchtpu.__file__`). For PP4, install
`torch-tpu==0.3.0` in that image for stage-local meshes. Decode uses the image runtime.

| Case | Physical allocation | Workload |
| --- | --- | --- |
| prefill | 2 hosts, 8 chips, PP4/TP1/DP4, EP | 49,152 cached + 12,288 new. C16 generates 1 token, C32 generates 16. 1,024-token scheduling budget, synchronous scheduling, MTP off. |
| decode | 4 hosts, 16 chips, TP2/DCP2/DP16, EP32 | 90K/C128, 1,024 generated tokens, MTP5, packed W13, asynchronous scheduling. Compile buckets 16/32/48/1024. |

## Run

On each host set its zero-based host index and the same leader address. Use a
fresh directory per benchmark run. It can be shared across hosts or collected
afterward. The recipe enables vLLM's development RPC for profiling; run the
server on an isolated benchmark network.

```bash
cd scripts/glm52_bench
export LEADER_ADDR=192.0.2.1 HOST_RANK=0  # change HOST_RANK on each peer
export MODEL_PATH=/models/GLM-5.2-FP8 RESULT_DIR=/results/glm52-prefill
./serve.sh prefill
```

Replace the placeholder with the leader IP. For decode, use `./serve.sh decode`
and a separate result directory. The leader serves HTTP on port 8000; peers
run headless. Wait for a successful `/health` before starting the client.

Supply pretokenized LongBench code prompt matrices in NumPy format on the
client. The default SHA-256 checks pin the exact inputs (including row order).
For a separate workload, pass its digest with `--dataset-sha256` and keep its
tokenizer, matrix and digest alongside the results.

| Case | Reference input |
| --- | --- |
| prefill | `longbench-code-c64-p49152-e12288.npy`; C16 uses rows 32–47 and C32 uses rows 0–31 |
| decode | `longbench-code-c128-p89984-e16.npy`; 128 rows of 89,984 prefix + 16 extend token IDs |

Run the matching command once from the leader in a second shell:

```bash
python bench.py prefill /data/longbench-code-c64-p49152-e12288.npy /results/glm52-prefill/client.json
python bench.py decode /data/longbench-code-c128-p89984-e16.npy /results/glm52-decode/client.json
```

The client routes requests explicitly, primes each prefill wave with its own
cache salt, runs two formal trials per concurrency, then profiles a separate
wave. Decode warms with 64 output tokens, measures with 1,024 and profiles
with 512. The client checks cached-token counts and output lengths. Preserve
the client JSON, per-host launch arguments, server logs, step counters and
profiles together. Record the checkout SHA and image digest for comparisons.

## Steady throughput

Collect the `host-*` directories under one root and run:

```bash
python steady.py prefill /results/glm52-prefill
python steady.py decode /results/glm52-decode
```

- **Prefill.** The profiler arms after eight warmup chunks on each DP and
  captures four consecutive 1,024-token chunks. Use consecutive complete
  last-stage XLA model completions, take the slowest DP for each interval,
  then the median interval. New tok/s/chip = 4 × 1,024 / 8 / interval in
  seconds. The JSON includes the intervals; a short trace yields few samples.
- **Decode.** On synchronized host clocks, intersect the windows in which all
  16 DP schedulers emitted tokens for eight requests each. Average the step
  intervals within each DP and then across DPs. Fixed-acceptance output
  tok/s/chip = 128 × 3.3 / 16 / step in seconds. The factor 3.3 includes
  the target token and is a normalization assumption.

### Reference readback

Archived measurements on `develop/glm52-serving@5d6a8c6e7` with the reference
inputs provide a check on the units and aggregation. These are single-run
observations; the table does not define pass/fail thresholds.

| Case | Steady interval | Tokens/s per physical chip | Coverage |
| --- | ---: | ---: | --- |
| Prefill C16 | 135.83 ms | 3,769 new input | 2 complete intervals on all 4 DPs |
| Prefill C32 | 129.85 ms | 3,943 new input | 2 complete intervals on all 4 DPs |
| Decode C128 | 47.76 ms | 552.7 output at fixed 3.3 | 160–161 intervals per DP across all 16 DPs |
