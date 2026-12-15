# Mistral Large 3 (`mistral_large_3_675b_instruct_2512`)

Mistral Large 3 675B Instruct (2512): 61 layers of multi-head latent attention
(128 heads, `kv_lora_rank` 512, YaRN RoPE with Llama 4 attention scaling), the
first 3 with a dense MLP and the rest with a mixture of experts (128 routed
experts, top-4, plus one shared expert). The checkpoint ships in Mistral's own
format (`params.json`, `consolidated-*.safetensors`); vLLM converts it to its
`MistralLarge3ForCausalLM` (a `DeepseekV3ForCausalLM`), so no model code lives
here. The TPU blocks it runs on are the shared ones: the MLA attention backend,
the NVFP4 quantized matmul and the fused MoE GMM.

Checkpoints:

- `mistralai/Mistral-Large-3-675B-Instruct-2512-NVFP4` (compressed-tensors
  `nvfp4-pack-quantized`: MLP, shared and routed experts in NVFP4, served W4A16;
  attention, router, embedding and `lm_head` in bf16).

## Serving

Text only, on a tpu7x 2x2x2 slice (16 devices), plan `tp16_ep16`
([plans.py](plans.py)):

    vllm serve mistralai/Mistral-Large-3-675B-Instruct-2512-NVFP4 \
        --tokenizer-mode mistral --config-format mistral --load-format mistral \
        --language-model-only \
        --tensor-parallel-size 16 --enable-expert-parallel \
        --kv-cache-dtype fp8 --block-size 128 \
        --max-model-len 131072 --max-num-batched-tokens 8192

`--language-model-only` skips the vision encoder the checkpoint also carries.

## Layout

- `adapter/quantization/`: the compressed-tensors NVFP4 linear and MoE
  methods. They register the checkpoint's NVFP4 tensors under their
  compressed-tensors names and hand the layers to the shared TPU NVFP4 path.
  `selection.py` wraps the shared method selection to route NVFP4 layers to
  them. Under `adapter/` so this source is in the TPU compile-cache key.
- `patch.py`: when this architecture loads, installs `selection.py`'s
  wrappers; `register()` in `__init__.py` adds it to the patch registry.
- `variants.py`, `plans.py`: the supported variant and parallel plans, each
  plan pinned by a snapshot under `validation/plan_snapshots/`.
- `experimental/`: a sandbox nothing outside it imports, for candidate
  variants and launch profiles that are not served yet.
