# Mistral 3 (`mistral3`)

TPU model directory for Mistral 3 checkpoints in Hugging Face format
(`Mistral3ForConditionalGeneration`, `text_config.model_type: ministral3`),
served text only.

Models:

- [mistralai/Mistral-Medium-3.5-128B](https://huggingface.co/mistralai/Mistral-Medium-3.5-128B):
  dense, 88 layers, hidden 12288, GQA 96/8 (head_dim 128), SiLU MLP 28672,
  vocab 131072 (untied), YaRN RoPE (theta 1e6, factor 64 over 4096),
  static per-tensor FP8 linears (bf16 embedding, lm_head and norms).
  Served at TP8 on one tpu7x 2x2x1 host (`plans.py`).

- **Support tier**: `Experimental`

## Serve

```bash
vllm serve mistralai/Mistral-Medium-3.5-128B --tensor-parallel-size 8 \
  --language-model-only --config-format hf --load-format safetensors --tokenizer-mode hf \
  --max-model-len 8192 --max-num-batched-tokens 8192 --max-num-seqs 32
```

The repository ships both the Hugging Face files and Mistral's native
`consolidated*.safetensors` / `params.json` / `tekken.json`; with `auto`
formats vLLM picks the native ones. The three format flags select the Hugging
Face config, weights and tokenizer (with its `chat_template.jinja`), which is
what this directory and its tests cover.

The chat template answers directly by default (`reasoning_effort: "none"`);
pass `chat_template_kwargs={"reasoning_effort": "high"}` to reason.

## What the code covers

vLLM's own `Mistral3ForConditionalGeneration` (text model `MistralForCausalLM`)
serves the checkpoint: the directory registers only a config hook
(`config.py`, which turns on worker CPU pinning by default), and `model.py`
only names that class. On TPU the FP8 linears load through the TPU `fp8`
quantization config (`layers/adapter/quantization/fp8.py`), which dequantizes
the per-tensor weights and requantizes them per output channel; activations
are quantized dynamically, so the checkpoint's static activation scales are
not used. YaRN RoPE uses the TPU rotary embedding path.

`patch.py` changes vLLM's decoder layer, which every token bucket goes
through. On buckets of at least 128 tokens per TP rank (1024 and up at TP8),
with the FP8 linears of the supported variant, the layer runs sequence
parallel: each residual all-reduce becomes a reduce-scatter over the token
axis, the residual adds, norms and FP8 activation quantization run on this
rank's rows, and the FP8 rows are all-gathered into `qkv_proj` and
`gate_up_proj` (the helpers in `layers/adapter/dense_sequence_parallel.py`,
which Gemma 4 uses too). On buckets of at least 256 tokens per rank a chunk
(the 8192-token bucket at TP8) it does this in four row chunks: with
optimization barriers (`ordered_after`), a chunk's attention reduce-scatter
is issued after the previous chunk's MLP all-gather and its MLP
reduce-scatter after the previous chunk's, so each runs on the SparseCore
beside another chunk's matmuls. There, a Pallas kernel
(`kernels/ragged_paged_attention/v3/rope_inputs.py`) rotates each chunk's q
and k right after its `qkv_proj` and writes them straight into RPA v3's input
layouts, in place of XLA's rotation, concatenation and packing
(`TPU_ROPE_INTO_ATTENTION_INPUTS=0` turns it off). Otherwise it runs its
per-token ops (norms, projections, MLP, and the residual all-reduces) on row
chunks, with attention
on all rows: two chunks where each chunk's all-reduce is still offloaded to
the SparseCore (the 8192-token bucket at TP8 on tpu7x), so one chunk's
all-reduce overlaps the other chunk's matmuls, and one chunk, the upstream
arithmetic, everywhere else (decode buckets, TP1, or no SparseCore offload
threshold in `LIBTPU_INIT_ARGS`). It patches vLLM's `MistralDecoderLayer`
rather than registering a subclass because vLLM builds the layer inside its
own `MistralModel`, and a registered model class would replace the whole
architecture this directory otherwise leaves to vLLM.

## Directory layout

- `model.py`: the served class.
- `patch.py`: sequence parallelism and the chunked all-reduce overlap of the
  decoder layer.
- `variants.py`, `plans.py`, `validation/plan_snapshots/`: the supported
  variant and parallel plan as data, pinned by snapshots for review; no
  serving code reads them.
- `experimental/`: a sandbox for variants; nothing outside it imports it.
