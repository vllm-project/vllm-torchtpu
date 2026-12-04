# Amazon Ergo (`ergo`)

TPU model directory for
[`Amazon-FMR/Ergo-bf16`](https://huggingface.co/Amazon-FMR/Ergo-bf16) and
[`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo) (MXFP4)
(`ErgoForCausalLM`, `model_type: ergo`): 64 layers, one dense and 63
mixture-of-experts MLPs with 256 routed experts (top 8) and a shared expert,
sliding-window attention with a global layer every fourth layer.

- **Support tier**: `Experimental`.

## Directory Layout

- `config.py`: `ErgoConfig`, registered with `AutoConfig` lazily via
  `patch_registry.py` (`pre_register`, `engine_core`, and `worker_init` stages)
  when vLLM enters config creation or worker init. The pinned vLLM requires a
  transformers release older than the first one that ships the config.
- `layers.py`: FP32 norms, the residual gate and the ReLU² activation.
- `moe.py`: dense MLP, router, routed experts, shared expert, and the DP / TP
  collectives of expert parallelism.
- `model.py`: attention, decoder layer, model and checkpoint name mapping.

## Serving

```bash
vllm serve /path/to/Ergo-bf16 \
  --tensor-parallel-size 8 \
  --data-parallel-size 4 \
  --enable-expert-parallel \
  --enable-ep-weight-filter \
  --safetensors-load-strategy prefetch
```

Experts are sharded by expert parallelism over the `TP * DP` ranks; attention,
the shared expert, the embedding and the output projection are TP-sharded.
With `--enable-ep-weight-filter` (with either a local checkpoint or
`--load-format runai_streamer`), each rank reads only its own rows of the
stacked expert tensors.

## Limitations

- BF16 (`Amazon-FMR/Ergo-bf16`) and MXFP4 (`Amazon-FMR/Ergo`) checkpoints are
  supported; MXFP8 checkpoints are rejected.
- TP, DP attention and EP only: no pipeline parallelism, context parallelism,
  EPLB or LoRA. More than one rank requires `--enable-expert-parallel`.
- Logits are rounded to BF16 and RoPE angles are computed in FP32; the
  reference accumulates logits in FP32 and computes angles in FP64.
- No Ergo reasoning or tool-call parser, and control tokens in user text are
  not sanitized.
- The CPU tests compare against a hand transcription of the transformers
  v5.25.0 reference (`tests/models/ergo/reference.py`), not against upstream.
