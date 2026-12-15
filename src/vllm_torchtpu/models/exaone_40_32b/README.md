# EXAONE 4.0 32B (`exaone_40_32b`)

TPU model directory for
[`LGAI-EXAONE/EXAONE-4.0-32B`](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-32B)
(`Exaone4ForCausalLM`, `model_type: exaone4`): 64 decoder layers, three
sliding-window (4096) layers with RoPE for every NoPE full-attention layer,
per-head RMSNorm on Q and K, and norms on the attention and MLP outputs instead
of their inputs.

- **Support tier**: `Experimental`

## Directory Layout

- `model.py`: the model class this directory registers. It is vLLM's
  `Exaone4ForCausalLM` unchanged: every block runs on a shared TPU path.
- `variants.py`, `plans.py`: the supported variant and parallel plans, as plain
  data. Each plan is pinned by `validation/plan_snapshots/<plan>.json`
  (`tests/models/exaone_40_32b/` checks they match), so a change to a served
  layout shows up as a snapshot diff.
- `kernels/`: model-owned kernels (none yet).
- `experimental/`: work in progress. Nothing outside it imports it.

## Production Configs

| Config | Layout | Serve arguments |
| --- | --- | --- |
| C1: interleaved | 1 host (4 TPU v7x chips, 8 devices), TP8 (plan `tp8`) | `--tensor-parallel-size 8 --max-model-len 131072 --max-num-seqs 32 --max-num-batched-tokens 8192 --block-size 128 --gpu-memory-utilization 0.92` |
