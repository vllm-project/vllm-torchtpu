# DeepSeek V4.1 prefill/decode disaggregation probe (Probe BC)

Prefill (P) on one v7x-8 (EP8, DP8) with a host-DRAM prefix KV tier, decode (D) on a second
v7x-8 (EP8), Raiden carrying the KV from P to D over DCN, and the proxy on the P host. Phase 1a
saturates P with the AgentX trace at 800 users and caps D's output at 64 tokens, so it measures
what P costs per request: p = 8 / (successful requests per second), in rank-seconds, with the
requests and the window as the client counts them (InferenceX scores only those).

Every server starts with InferenceX's speculative config (DSpark K5, sampled drafts, synthetic
acceptance 3.51; `SPECULATIVE_CONFIG` in `start_1p1d_epic.sh`, the `--speculative-config` in
`d16.env`), and the client sends its request inputs (temperature 1, thinking on) under the
harness's 10% failed-request limit.

## Baseline (12-21)

bc-t360a, this tree's recipe (360 GiB host cache), 3600 s at 800 users: 23.88 successful requests
per second, hit 95.80%, p 0.335, errors 0.06%; `pd_score.py` gives 1,317 M tok/$ at x 150 (0.73x
GB300) and 1,096 at x 200 (0.67x). With 300 GiB (bc-p38a, same hours): 18.98, 93.36%, 1,118. Everything that sets a run is pinned:

| Input | Pinned as |
|---|---|
| Code | this branch at a commit; the workbench runs `git archive HEAD`, never a working tree |
| Image | `us-central1-docker.pkg.dev/cloud-tpu-inference-test/vllm-tpu-rdna/vllm-torchtpu-dsv41-int@sha256:75b1fa611ea23893ac52124d897152ca9bb523cd2e3772b6ad70b396104d26f0` (tag `tt020-ts011-dev`) |
| Pod | CDK recipe `shyhuang-dsv41-workbench` (one v7x-8 each for P and D); copy in `../cdk/` |
| Server settings | `p.env` (P) and `d_ep8.sh` (D); a variant overrides one line, nothing else |
| Client | `../agentx/client-lock.txt`, synced into the client venv on every run |
| Trace set | `semianalysis_cc_traces_weka_062126` (a dated snapshot) |

A run is one variable against a control in the same hours: slices differ by a few percent.

## Run

Both sides run inside the vLLM TPU image `vllm-torchtpu-dsv41-int:tt020-ts011-dev` with this tree
at `/workspace/vllm-torchtpu` and `OUT` set to a directory both hosts can list (a gs:// prefix).

```bash
# D host: starts EP8 decode, publishes its address, serves until P writes done.
P_DONE_GLOB='<gs glob of P OUT>/done' bash scripts/dsv41_bench/probes/d_ep8.sh
# P host: starts P (p.env), the proxy, then runs the phases.
PHASES='smoke 1a' D_ADDR_GLOB='<gs glob of D OUT>/pd/d_addr' bash scripts/dsv41_bench/probes/p_task.sh
```

`d16_task.sh` is the D side on a v7x-16 (both hosts, `d16.env`); `p_task.sh` notes how extra P
hosts join. `../cdk/pd_run.sh` wires either layout on CDK.

`smoke` compares the first token's top-5 logprobs of decode computing a fresh 3K and 20K-token
text from scratch against decode pulling it from P. `1a` writes its verdict (p, hit, host-to-device
rate, host memory) to `$OUT/verdict`.

`pd_score.py <P OUT>...` turns phase 1a into tokens per dollar the way InferenceX counts them:
the client's input and output tokens of successful requests over the window, divided by every
chip, with prefill bought in whole v7x-8 hosts and decode from the v7x-16 step sweep below. It
also prints the prefill rate per chip that would tie the target, InferenceX's GB300 NVL72
Dynamo vLLM disaggregated curve (12-21; the tables below were scored against B300), at each decode point.

| Run (12-16/17, 900 s at 800 users) | successful req/s | mean prompt | P prompt tok/s per chip | p | M tok/$ at x 150 (B300 1,134) | at x 210 (B300 881) | old formula at x 150 |
|---|---|---|---|---|---|---|---|
| bc-p22a | 9.33 | 100.6K | 234.7K | 0.858 | 544 (0.48x, 7 P hosts) | 428 (0.49x) | 772 |
| bc-p24a (final e9a216b267) | 10.00 | 102.4K | 256.0K | 0.800 | 577 (0.51x, 6 P hosts) | 461 (0.52x) | 815 |
| bc-p25a | 9.31 | 102.7K | 239.0K | 0.859 | 555 (0.49x, 7 P hosts) | 437 (0.50x) | 771 |

The old formula (426.6 R / (8 + R p / 2)) credited 143.4K tokens per request, the 3600 s colocated
mean, while these windows held 101-103K, and it bought fractional prefill chips. Tying B300 at
x 150 takes about 830K prompt tokens per second per prefill chip at these prompt lengths, 3.2x
bc-p24a; at x 210 no prefill speed is enough, because the decode v7x-16 at 12 per rank carries
too few tokens per chip at a 103K mean prompt.

## What P needs, measured (12-16, phase 1a, steady minutes 29-36)

| Run | Change (one at a time) | P step | P req/s | p |
|---|---|---|---|---|
| bc-p16 | host-tier store window 4x (`VLLM_TPU_HOST_KV_WINDOW_SCALE=4`) | 196.0 ms | 6.04 | 1.32 |
| bc-p17b | + one D2H copy per KV page per storage (Raiden slab pools) | 142.8 ms | 10.01 | 0.80 |
| bc-p18b | + async scheduling on P (`ASYNC_SCHED=1`) | 14 ms per finished request, down from 22 | 9.86 (profiling window) | 0.81 |
| bc-p19m | + move waiting sessions only to idle P ranks (`PROXY_PREFIX_MIGRATE_FACTOR=1`) | | 12.43 (minutes 28-33) | 0.64 |
| bc-p21b | + a finishing rank settles its results after the next launch | 20.0 ms per finished request, down from 24.5 | | |
| bc-p22a | + v2 MoE on P (`MOE_FUSED_EP_KERNEL_IMPL=v2`) | 42.3 us per token, 43.2 before (within noise; kernel 158 us per layer faster) | | |
| bc-p30b | + static 49-slot P expert layout (`TPU_EXPERT_PLACEMENT=dsv41_flash_p8_agentx`) | 81.1 ms mean, down from 90.1 | | |
| bc-p31a | + one proxy admission gate for P rank and D slot (`PROXY_P_RANK_WINDOW=12`) | | 14.11 ok, 10.88 before | |
| bc-pack5a | + host tier stores only the prefix-cacheable span of a block (`host_block_bytes`, 1.23x blocks), 3600 s | 98.6 ms mean | 18.58 ok, 12.05 in bc-p33a the same hours (hit 93.4 vs 87.9%) | 0.43 |

Prefix hit reaches 94.6% (minutes 30-40) with the 4x window. Tying InferenceX's B300
disaggregated curve takes p near 0.45; the plan is 0.25. The largest loss left is lockstep: each
step, seven ranks wait 22-26 ms for the rank whose request is past 262K tokens, whose indexer pays
about 4 ms per layer for a nearly empty last key tile.

## Decode on a v7x-16, measured (12-16, 147K context)

`d16.env` is the best decode setup: the colocated recipe's decode flags, the BF16 head with the
FP8 LM head, and the balanced 25-slot static expert layout with dynamic EPLB off. The workbench
sources it for the DP16 server-step sweep.

| Probe | Change (one at a time) | ms per step at 12 / 16 / 32 / 48 per rank |
|---|---|---|
| pdD4/pdD5 | decode-only EP16 baseline | 16.96 / 17.34 / 22.33 / 28.26 |
| pdD6b | + recipe decode flags | 16.23 / - / - / 28.30 |
| pdD8 | + BF16 head, FP8 LM head | 15.81 / 16.63 / 21.86 / 28.43 |
| pdD9 | + 25-slot static layout, EPLB off | 15.49 / 16.29 / 21.68 / 29.46 |

The static layout loses 3.6% at 48 per rank, where expert load is less even; above 32 per rank
keep dynamic EPLB (`DSV41_EPLB_DYNAMIC=1`).
