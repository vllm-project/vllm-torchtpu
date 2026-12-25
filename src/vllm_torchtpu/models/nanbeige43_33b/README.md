# Nanbeige 4.3 (`nanbeige43_33b`)

TPU model directory for
[Nanbeige/Nanbeige4.3-33B](https://huggingface.co/Nanbeige/Nanbeige4.3-33B):
dense, 52 layers, hidden 7168, GQA 56/8 (head_dim 128), SiLU MLP 22016,
vocab 166912 (untied), RoPE theta 1.2e8, bf16. Served at TP8 on one tpu7x
2x2x1 host (`plans.py`).

- **Support tier**: `Experimental`

## What the code covers

The checkpoint is `LlamaForCausalLM` with Llama's tensor names and no remote
code, so vLLM's own `LlamaForCausalLM` serves it unchanged: nothing here is
registered, and `model.py` only names that class. The tests pin the three
facts this relies on: the registry resolves the architecture to vLLM's Llama,
every released tensor name loads, and the 1.2e8 RoPE base reaches the rotary
embedding.

The chat template thinks by default (`<think>`); pass
`chat_template_kwargs={"enable_thinking": false}` for direct answers. The
model card's own vLLM line serves with `--reasoning-parser qwen3`.

## Directory layout

- `model.py`: the served class (vLLM's `LlamaForCausalLM`).
- `variants.py`, `plans.py`, `validation/plan_snapshots/`: the supported
  variant and parallel plan as data, pinned by snapshots for review; no
  serving code reads them.
- `experimental/`: a sandbox for variants; nothing outside it imports it.
