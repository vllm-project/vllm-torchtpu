# Inkling-2-Mini tests (`tests/models/inkling2_mini`)

CPU tests for `src/vllm_torchtpu/models/inkling2_mini/`:

- `test_inkling2_mini.py`: registration, the released `config.json`
  (`released_config.json`) through vLLM's config path, the config hook,
  checkpoint-name coverage of the released layout (pinned by digest), the
  KV-cache spec of the 48 layer visits at TP8, the NVFP4 / MXFP8 expert
  loaders and kernel layouts against a float64 decode, and the looped decoder
  against transformers on a tiny checkpoint: one prefill step, and chunked
  prefill plus decode steps through the paged attention and short-conv ops,
  which carry each visit's KV cache and conv state.
- `test_ops.py`: the attention, short-convolution and attention-residual ops
  against the float64 oracles in `reference.py`; `test_reference_vs_hf.py`
  checks those oracles against transformers and skips where transformers has
  no Inkling2.

`reference_checkpoint.py` builds the tiny checkpoint (and the released
layout). The pinned transformers has no Inkling2 loop model, so
`hf_reference.pt` holds transformers' outputs on it; regenerate it with a
transformers that has `models/inkling2_loop`:

    python tests/models/inkling2_mini/make_hf_reference.py

- **Owners**: TBD
- **Tracking issue**: TBD
