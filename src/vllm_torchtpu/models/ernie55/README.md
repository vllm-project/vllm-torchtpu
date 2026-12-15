# ernie55: ERNIE-5.5-Flash-Preview on vllm-torchtpu

`baidu/ERNIE-5.5-Flash-Preview` (`Ernie5_5_MoeForCausalLM`, `model_type:
ernie5_5_moe`; block-FP8 linears, MXFP4 routed experts): 43 layers of HCA
(DeepSeek-V4 heavily compressed attention, 37) and DSA (sparse MLA with a
lightning indexer, 6) attention, mHC residual streams, a dense layer 0 and 42
multi-router latent MoE layers (512 experts, top 10, one shared), multimax
logits. Ported from the vLLM-ERNIE plugin (`vllm_ernie/models/ernie5_5`).

Supported: the `default` variant ([variants.py](variants.py)) with the plans in
[plans.py](plans.py), each pinned by a snapshot under `validation/plan_snapshots/`.

    vllm serve <checkpoint> --trust-remote-code -tp 8 --enable-expert-parallel \
        --kv-cache-dtype fp8 --block-size 128

The KV cache must be fp8. The bundled DSpark draft (`model.mtp.*`) and the
FlashIndexer gates are not served. No chat template ships with the checkpoint
(its tokenizer renders chats in Python), so serve completions.

| file | holds |
|---|---|
| `model.py` | `Ernie5_5_MoeForCausalLM`: decoder layers, mHC, multimax, weight loading |
| `hca.py` | HCA attention: DeepSeek-V4's TPU attention plus the output gate and VHA |
| `dsa.py` | DSA attention: sparse MLA with an attention sink, output gate, VHA |
| `indexer.py` | the DSA lightning indexer and its sliding-window merge |
| `ops/` | torch ops: indexer top-k, sparse MLA with sinks |
| `moe.py` | dense SiTU-GLU MLP and the split-feature-routed latent MoE |
| `loading.py` | checkpoint name mapping, FP8 dequantization of BF16-built layers |
| `hf_config.py` | the HF config class (`AutoConfig` registration) |
| `config.py` | the config hook: unsupported settings, quant config, KV layout |
| `adapter/quantization.py` | the quant config: FP8 linears and MXFP4 experts at the checkpoint's blocks |
| `kernels/` | variants of shared kernels: SMEM-sized compressor calls, the fitted SparseCore gather, sparse MLA with sinks, fixed-scale FP4 |
| `patch.py` | patch-registry callbacks: HF config registration, routing to `kernels/` and `adapter/` |
| `validation/capture.py` | opt-in boundary-tensor capture for float64 parity |

Parity capture (forces eager mode):

    --additional-config '{"ernie55_capture": {"dir": "/tmp/cap", "layers": [0, 1, 7], "max_captures": 2}}'

Experimental work lives in `experimental/`, which nothing outside it imports.
Select an experimental profile at launch, never with a new environment variable:

    vllm serve <checkpoint> --additional-config '{"model_plan": {"profile": "<name>"}}'

Profiles are listed in `experimental/profiles.py`. Promote a profile by moving
its variant into `variants.py`, adding its plan to `plans.py` and committing the
plan's snapshot; `onboard check-model` must pass before review.
