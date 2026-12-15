# MiMo-V2-Flash on vllm-torchtpu

[XiaomiMiMo/MiMo-V2-Flash](https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash):
309B-parameter MoE (256 experts, top-8, sigmoid routing with a correction
bias), 48 layers: 9 full-attention layers (64 query / 4 KV heads) and 39
sliding-window layers (window 128, 64 query / 8 KV heads, attention sinks).
Q/K heads are 192 wide, V heads 128. Layer 0 has a dense MLP. Weights are FP8
with 128x128 block scales.

## Serving

`model.py` is vLLM's model class with one change: the MoE router gets the bf16
hidden states, so the fp32 router weight runs through TpuGateLinear's exact
bf16x3 split instead of one bf16 pass (the cast to fp32 that vLLM does would
otherwise round the weight to bf16 on TPU). `config.py` selects the RPA v3
attention backend (`FLASH_ATTN`), and `model.py` gives the model's layers this
directory's version of it (`adapter/attention.py`), which serves both of the
model's attention quirks:

- the narrower V head is zero-padded to the K width before the kernel and the
  padding is sliced off its output, so K and V share one page layout;
- the sinks of the sliding-window layers seed the online softmax of RPA v3
  (`kernels/rpa_v3_sinks.py`, called through `adapter/attention_interface.py`).

Every other model keeps the shared `FLASH_ATTN` backend and kernel.

`--attention-backend CUSTOM` (batched RPA) is refused: it has no attention
sinks.

`config.py` also turns on `tpu_moe_silu_bf16` (an `--additional-config` key):
the experts' SwiGLU then rounds as upstream `SiluAndMul` does. With gmm_v2's
fused `silu`, MiMo's expert outputs sit about 12x further from a float64
reference than the kernel's own rounding explains, at the same speed. Pass
`--additional-config '{"tpu_moe_silu_bf16": false}'` to opt out.

```bash
vllm serve XiaomiMiMo/MiMo-V2-Flash --tensor-parallel-size 8 \
    --enable-expert-parallel --kv-cache-dtype fp8 --max-model-len 131072
```

## Layout

Supported: the `default` variant ([variants.py](variants.py)) with the plans in
[plans.py](plans.py), each pinned by a snapshot under `validation/plan_snapshots/`.
`kernels/` holds model-owned kernels: RPA v3 with attention sinks, copied from
the shared kernel with that change only. Every other block is a library kernel.
`adapter/` holds the attention backend that runs it and the RPA v3 entry
points, copied from `layers/` with the changes above only.

Experimental work lives in `experimental/`, which nothing outside it imports.
Its profiles (`experimental/profiles.py`) are meant to be selected with
`--additional-config '{"model_plan": {"profile": "<name>"}}'` once a plan
loader reads that key; nothing reads it yet.
