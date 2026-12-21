# GLM-5.2 (`glm_5_2`)

`zai-org/GLM-5.2-FP8` (`GlmMoeDsaForCausalLM`, `model_type: glm_moe_dsa`): 78
decoder layers of MLA attention with DeepSeek sparse attention (a top-2048
indexer, shared across three of every four layers), 3 dense MLP layers then 75
MoE layers (256 routed experts, top-8, one shared expert), blockwise FP8
weights (128 x 128 blocks) and one MTP layer.

vLLM's in-tree `GlmMoeDsaForCausalLM` serves it; vllm-torchtpu supplies the TPU
layers listed in [model.py](model.py). This directory is not in
`MODEL_DIRECTORIES`, so it registers nothing.

## Served configuration

Plan `tp1_dp16_ep16` ([plans.py](plans.py)) on a tpu7x 2x2x2 slice (8 chips,
16 devices): attention data parallel over every device (TP1 x DP16), experts
sharded over all 16 (EP16).

```bash
vllm serve zai-org/GLM-5.2-FP8 \
    --tensor-parallel-size 1 --data-parallel-size 16 --enable-expert-parallel \
    --max-model-len 9216 --max-num-seqs 64 --max-num-batched-tokens 1024 \
    --block-size 128 --gpu-memory-utilization 0.9 --kv-cache-dtype fp8 \
    --async-scheduling --no-enable-prefix-caching \
    --enable-ep-weight-filter --safetensors-load-strategy=prefetch \
    --tool-call-parser=glm47 --enable-auto-tool-choice --reasoning-parser=glm45
```

`--max-num-seqs` is per DP engine (64 x 16 = 1024 sequences in flight), and so
is `--max-num-batched-tokens`; `scripts/vllm/benchmarking/configs/glm-5.2-fp8-dp16-ep.sh`
explains both.

## Variants and profiles

Supported: the `default` variant ([variants.py](variants.py)) with the plans in
[plans.py](plans.py), each pinned by a snapshot under `validation/plan_snapshots/`.
Experimental work lives in `experimental/`, which nothing outside it imports.
Select an experimental profile at launch, never with a new environment variable:

```bash
vllm serve zai-org/GLM-5.2-FP8 --additional-config '{"model_plan": {"profile": "<name>"}}'
```

Profiles are listed in `experimental/profiles.py`. Promote a profile by moving
its variant into `variants.py`, adding its plan to `plans.py` and committing the
plan's snapshot.
