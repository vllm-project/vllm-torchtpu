# Inkling-2-Small tests (`tests/models/inkling_2_small`)

CPU tests for `src/vllm_torchtpu/models/inkling_2_small/`:

- `test_inkling_2_small.py`: registration, the released `config.json`
  (`released_config.json`) through vLLM's config path, the config hook and the
  quant claim of the `fp8` stub, checkpoint-name coverage of the released
  layout (pinned by digest), the KV-cache spec of the 48 layers at TP16, and
  the plain stack against transformers on a tiny checkpoint (all experts
  MXFP8): one prefill step, and chunked prefill plus decode steps through the
  paged attention and short-conv ops.

The decoder, ops and expert loaders are Inkling-2-Mini's, tested in
`tests/models/inkling2_mini`; the host harness is reused from there.
`tiny_checkpoint.py` cuts Mini's tiny checkpoint to a plain stack. The pinned
transformers has no Inkling2 model, so `hf_reference.pt` holds transformers'
outputs on it; regenerate it with a transformers that has `models/inkling2`:

    python tests/models/inkling_2_small/make_hf_reference.py

- **Owners**: TBD
- **Tracking issue**: TBD
