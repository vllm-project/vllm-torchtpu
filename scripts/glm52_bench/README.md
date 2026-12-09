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

Use the same checkout (pinned to a full commit SHA) and image on all hosts.
Mount the checkout at `/workspace/vllm-torchtpu` in the reference image. The
launcher checks which source the interpreter resolves before starting vLLM.
On prefill hosts install `torch-tpu==0.3.0` with `python -m pip install --no-deps torch-tpu==0.3.0`.
Use the image's bundled runtime on decode hosts.

### Start the server on every host

Set `CASE=prefill` on the two prefill hosts, or `CASE=decode` on the four
decode hosts. Set `LEADER_ADDR` to the reachable address of host 0 and
`HOST_RANK` to the local zero-based index (0–1 or 0–3). The leader listens
on port 8000. Peers run headless. The profiling RPC requires an isolated
benchmark network.

```bash
cd /workspace/vllm-torchtpu/scripts/glm52_bench
export CASE=prefill LEADER_ADDR=192.0.2.1 HOST_RANK=0  # set per allocation
export MODEL_PATH=/models/GLM-5.2-FP8 RESULT_DIR=/results/glm52-${CASE}
./serve.sh "$CASE"
```

### Run the benchmark and profile on the leader

Open a second shell on host 0. Set `CASE` and `RESULT_DIR` to match the
server and wait for `curl -fsS http://127.0.0.1:8000/health` to succeed.
Use the reference token matrix for the selected case. The client verifies
its SHA-256. For a different matrix, pass `--dataset-sha256` and record it
as a separate workload.

```bash
cd /workspace/vllm-torchtpu/scripts/glm52_bench
export CASE=prefill RESULT_DIR=/results/glm52-prefill  # or decode and /results/glm52-decode
case "$CASE" in
  prefill) DATA=/data/longbench-code-c64-p49152-e12288.npy ;;
  decode)  DATA=/data/longbench-code-c128-p89984-e16.npy ;;
esac
python bench.py "$CASE" "$DATA" "$RESULT_DIR/client.json" --phase all
```

The default `all` runs the formal benchmark and then a separate XProf wave
for each workload on the same warm service. To run the two tasks separately
on that service, use the following pair in place of the command above.
Each invocation primes its own cache salt. Use a fresh server result directory
for another full run so rank traces and scheduler logs belong to one run.

```bash
python bench.py "$CASE" "$DATA" "$RESULT_DIR/benchmark.json" --phase benchmark
python bench.py "$CASE" "$DATA" "$RESULT_DIR/profile.json" --phase profile
```

| Case | Formal benchmark (profiler off) | Dedicated XProf wave |
| --- | --- | --- |
| Prefill | Prime 49,152 tokens, then send 61,440. Two trials each at C16 (rows 32–47, OSL 1) and C32 (rows 0–31, OSL 16). Formal new tok/s/chip uses client wall time. | Prime again, skip eight full chunks, capture four consecutive 1,024-token chunks per rank. Synchronize DPs within each PP stage. |
| Decode | Warm with 64 output tokens, measure 1,024 at C128. Verify 88,064 cached tokens. The scheduler records the unprofiled steps. | Request 512 output tokens. Wait for eight requests, 48 scheduled tokens and minimum context 90,044 on all DPs, then capture six steps across 32 ranks. |

### Check the capture and open XProf

Collect all host directories under the same `RESULT_DIR` (two for prefill,
four for decode). Run these commands in the benchmark environment:

```bash
python audit_profile.py "$CASE" "$RESULT_DIR" > "$RESULT_DIR/xplane_audit.json"
python steady.py "$CASE" "$RESULT_DIR" > "$RESULT_DIR/steady.json"
```

The audit checks per-rank capture metadata, trace coverage, loss counters,
warnings and errors. Expect 16 rank files per prefill case and 32 for decode.
Even ranks carry the physical-chip TPU and SparseCore trace. Odd ranks
contribute host-side traces. In XProf select a host and the capture under
`host-<rank>/profile/<case>/plugins/profile/<timestamp>/`. For example, with
TensorBoard and its XProf plugin installed, run the following and select the
**Profile** tab. Use `prefill-c32` or `decode-90k-c128` for the other cases.

```bash
tensorboard --logdir "$RESULT_DIR/host-0/profile/prefill-c16"
```

`steady.py prefill` uses the profile waves. It takes consecutive complete
last-stage XLA model completions, the slowest DP per interval and then the
median interval. New tok/s/chip = 4 × 1,024 / 8 / interval in seconds.
`steady.py decode` uses the formal benchmark on synchronized host clocks.
It averages the step times per DP within the common C128 full-batch window,
then across DPs. Fixed-acceptance output tok/s/chip = 128 × 3.3 / 16 / step
in seconds, including the target token in 3.3. Keep the launch arguments,
client JSON, logs, profile metadata, traces, full checkout SHA and image digest.

### Reference readback

Archived measurements on `develop/glm52-serving@5d6a8c6e7` with the reference
inputs provide a check on the units and aggregation. These are single-run
observations; the table does not define pass/fail thresholds.

| Case | Steady interval | Tokens/s per physical chip | Coverage |
| --- | ---: | ---: | --- |
| Prefill C16 | 135.83 ms | 3,769 new input | 2 complete intervals on all 4 DPs |
| Prefill C32 | 129.85 ms | 3,943 new input | 2 complete intervals on all 4 DPs |
| Decode C128 | 47.76 ms | 552.7 output at fixed 3.3 | 160–161 intervals per DP across all 16 DPs |
