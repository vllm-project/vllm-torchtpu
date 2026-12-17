# AgentX c256 on one v7x-8

Replays the InferenceX AgentX trace (agentx-harness 1.0.14) at 256 users for
3600 s against a server started by `run.py`. The server runs with the GB200
speculative config verbatim (DSpark K=5, probabilistic drafting, synthetic
acceptance 3.51) and the settings in `recipe_c256_v7x8.env`. The client sends
the InferenceX B300 recipe's request inputs (temperature 1, thinking on at
reasoning effort high); the Expected rows below predate them (12-17).

## Run

From this tree, in a pod of the CI image the numbers below were measured on:

```
us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/vllm-torchtpu-ci/vllm-torchtpu:12265418edc66d63704a0575fa17b45b6b7f4bfc-v0.31.1rc0
(sha256:c8a2a7f32da95e2cf0a28fff1694113cd7093a1a443fad01e48cc195e33aad95;
 torch-tpu 0.2.0rc1, libtpu 0.0.50, jax 0.11.2)
```

```bash
bash scripts/dsv41_bench/agentx/run_agentx.sh "$OUT"        # 3600 s
bash scripts/dsv41_bench/agentx/run_agentx.sh "$OUT" 900    # a one-variable A/B
```

`run_agentx.sh` loads every variable in the recipe. `--gpu-memory-utilization
0.93` alone does not reproduce the memory layout, because the premapped host
buffer, the slots per rank and the libtpu flags change it too.

The script stops if torch-tpu, libtpu or jax differ from the image above;
set `AGENTX_ALLOW_OTHER_STACK=1` to run anyway. It also writes
`$OUT/provenance.txt` with the tree, the stack and the recipe hash.

To test one change, edit one line of the recipe and compare 900 s runs.

The server takes about 12 minutes to start with a warm compile cache, and
longer when the cache is cold. It then runs a fixed decode bench as a
warm-up, then the sweep (`agentx_sweep.sh`). The sweep includes the
harness's own cache warm-up of about 20 minutes, so a 900 s level takes
about 37 minutes. The sweep writes
`$OUT/run/benchmark/agentx/summary.tsv` with one row per level, as follows:

- x = 1000 / p90 TPOT (ms)
- tokens per $ = tok/s / 4 chips × 3600 / $1.21 per chip-hour

Compare against GPUs only at 3600 s.

## Expected (v7x-8, c256)

| Recipe | Seconds | tokens per $ (M) | x (1/p90 TPOT) |
|---|---|---|---|
| before the last three changes (vocabulary-parallel heads on but inert) | 3600 | 922.6 | 119.7 |
| before the last three changes | 900 | 686.2 | 120.4 |
| + `VLLM_TPU_SRPT_ORDER_WAITING=1` | 900 | 701.3 | 122.0 |
| + `VLLM_TPU_DSPARK_SLOTS_OUTSIDE_BUDGET=1` | 900 | 752.4 | 115.3 |
| + `DSV41_EXTRA_COMPILE_SIZES=160`, heads off | 900 | 773.3 | 117.1 |
| the same recipe, this README's one command | 3600 | 1006.1 | 118.0 |
| + `VLLM_TPU_DSPARK_FUSED_VERIFY=1` (the full recipe) | 900 | 772.7 | 120.7 |
| the full recipe, this README's one command | 3600 | 1020.5 | 119.2 |
| + `VLLM_HTTP_TIMEOUT_KEEP_ALIVE=330` (no connection resets; errors 0.11% → 0.00%), this README's one command | 3600 | 1016.3 | 119.6 |
| + `--renderer-num-workers 8` | 900 | 821.5 | 118.7 |
| + `--api-server-count 4`, sharing one prefix table | 900 | 846.4 | 118.3 |
| the same recipe, this README's one command | 3600 | 1061.1 | 119.0 |
| + `DSV41_EXTRA_COMPILE_SIZES=96,160` (the full recipe) | 900 | 854.1 | 119.5 |
| the full recipe, this README's one command | 3600 | 1069.7 | 120.5 |
| + DSpark drafter rows in draft order, noise drawn in-program; `TPU_DEEPSEEK_V41_FP8_LM_HEAD=1` | 900 | 878.4 | 123.8 |
| the full recipe, this README's one command | 3600 | 1084.9 | 124.8 |
| + MoE scale lookup as a one-hot up to 256 verify rows (code default; decode step -0.11 ms, chunk p50 25.38 vs 25.65 ms; same-day run without it 880.7 at 122.7) | 900 | 868.8 | 123.5 |
| + `MOE_FUSED_EP_PUSH_HEIGHT_RUNGS_LADDER=32,64,128` (same-time run without it: 872.9 at 125.3) | 900 | 875.5 | 125.5 |
| the full recipe, this README's one command | 3600 | 1090.0 | 125.3 |

The 900 s runs score lower than the 3600 s run because the first minutes of
cache warm-up weigh more in a short run.
