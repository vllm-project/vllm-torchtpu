# Inkling tests (`tests/models/inkling`)

CPU tests for `src/vllm_torchtpu/models/inkling/`:

- `test_inkling.py`: registration, the config hook, the released checkpoint
  layout (pinned by digests of its shard headers and `hf_quant_config.json`)
  loading into every parameter of the full-size model, the NVFP4 / bf16 expert
  loaders and kernel scales against a float64 decode, the router, and the
  decoder against transformers on a tiny checkpoint (`hf_reference.pt`).
- `test_ops.py`: the attention and short-conv ops against the float64 oracles
  in `reference.py` and the segment-loop oracle in `attention_reference.py`;
  `test_reference_vs_hf.py` checks those oracles against transformers.

`reference_checkpoint.py` builds the tiny checkpoint (dense, bf16-expert and
NVFP4-expert layers, sliding and global). `hf_reference.pt` holds the outputs
of transformers >= 5.27 (fp32 router) on it; regenerate it with

    python tests/models/inkling/make_hf_reference.py

- **Owners**: TBD
- **Tracking issue**: TBD
