# DeepSeek V4.1 prefill/decode disaggregation probe (Probe BC)

Prefill (P) on one v7x-8 (EP8, DP8) with a host-DRAM prefix KV tier, decode (D) on a second
v7x-8 (EP8), Raiden carrying the KV from P to D over DCN, and the proxy on the P host. Phase 1a
saturates P with the AgentX trace at 800 users and caps D's output at 64 tokens, so it measures
what P costs per request: p = 8 / (P requests per second), in rank-seconds.

## Run

Both sides run inside the vLLM TPU image `vllm-torchtpu-dsv41-int:tt020-ts011-dev` with this tree
at `/workspace/vllm-torchtpu` and `OUT` set to a directory both hosts can list (a gs:// prefix).

```bash
# D host: starts EP8 decode, publishes its address, serves until P writes done.
P_DONE_GLOB='<gs glob of P OUT>/done' bash scripts/dsv41_bench/probes/d_ep8.sh
# P host: starts P (p.env), the proxy, then runs the phases.
PHASES='smoke 1a' D_ADDR_GLOB='<gs glob of D OUT>/pd/d_addr' bash scripts/dsv41_bench/probes/p_task.sh
```

`smoke` compares the first token's top-5 logprobs of decode computing a fresh 3K and 20K-token
text from scratch against decode pulling it from P. `1a` writes its verdict (p, hit, host-to-device
rate, host memory) to `$OUT/verdict`.

## What P needs, measured (12-16, phase 1a, steady minutes 29-36)

| Run | Change (one at a time) | P step | P req/s | p |
|---|---|---|---|---|
| bc-p16 | host-tier store window 4x (`VLLM_TPU_HOST_KV_WINDOW_SCALE=4`) | 196.0 ms | 6.04 | 1.32 |
| bc-p17b | + one D2H copy per KV page per storage (Raiden slab pools) | 142.8 ms | 10.01 | 0.80 |
| bc-p18b | + async scheduling on P (`ASYNC_SCHED=1`) | 14 ms per finished request, down from 22 | 9.86 (profiling window) | 0.81 |

Prefix hit reaches 94.6% (minutes 30-40) with the 4x window. Tying InferenceX's B300
disaggregated curve takes p near 0.45; the plan is 0.25. The next loss is balance: while P has a
backlog only about 6 of its 8 engines have work, because the proxy keeps each session on one rank
(`PROXY_PREFIX_MIGRATE_FACTOR` moves it).
