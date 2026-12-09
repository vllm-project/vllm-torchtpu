# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Config hook of the TPU ERNIE 5.5 model: rejects what it does not support
and sets the defaults it needs.

Imported by ``register()`` at plugin load, so it imports only vLLM's
``VerifyAndUpdateConfig`` at module level.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.moe_reference_parity import TOPK_WEIGHTS_FLOAT32_KEY

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

ARCHITECTURE = "Ernie5_5_MoeForCausalLM"
# `--additional-config '{"ernie55_capture": {...}}'` turns on the boundary
# tensor capture of validation/capture.py.
CAPTURE_KEY = "ernie55_capture"
# The TPU quant config of DeepSeek-V4's checkpoint format (block-FP8 linears,
# MXFP4 or FP8 routed experts by `expert_dtype`), which ERNIE 5.5 shares.
_DSV4_QUANT_METHOD = "deepseek_v4_fp8"
# VllmDeepseekV4Fp8Config.KEEP_{EXPERT,LINEAR}_BLOCKS_KEY (not imported: this
# module loads at plugin registration, before JAX may be imported).
_KEEP_EXPERT_BLOCKS_KEY = "tpu_keep_expert_checkpoint_blocks"
_KEEP_LINEAR_BLOCKS_KEY = "tpu_keep_linear_checkpoint_blocks"


class TPUErnie55Config(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        import torch

        model_config = vllm_config.model_config
        parallel = vllm_config.parallel_config
        if model_config.dtype != torch.bfloat16:
            raise NotImplementedError(
                "ERNIE 5.5 on TPU runs in bfloat16; serve with --dtype bfloat16."
            )
        if vllm_config.speculative_config is not None:
            raise NotImplementedError(
                "ERNIE 5.5 on TPU does not serve its DSpark draft; remove "
                "--speculative-config."
            )
        if parallel.pipeline_parallel_size > 1:
            raise NotImplementedError(
                "ERNIE 5.5 on TPU has no pipeline parallelism; use "
                "--pipeline-parallel-size 1."
            )
        if (
            parallel.prefill_context_parallel_size > 1
            or parallel.decode_context_parallel_size > 1
        ):
            raise NotImplementedError(
                "ERNIE 5.5 on TPU has no context parallelism; use "
                "--prefill-context-parallel-size 1 and "
                "--decode-context-parallel-size 1."
            )
        if parallel.enable_eplb:
            raise NotImplementedError(
                "ERNIE 5.5 on TPU has not been validated with EPLB; run without "
                "--enable-eplb."
            )
        cache_config = vllm_config.cache_config
        if not cache_config.cache_dtype.startswith("fp8"):
            # The sparse MLA kernel (DSA layers) and DeepSeek-V4's packed
            # records (HCA layers) both store fp8.
            raise NotImplementedError(
                "ERNIE 5.5 on TPU needs an fp8 KV cache; serve with "
                "--kv-cache-dtype fp8."
            )
        if cache_config.enable_prefix_caching:
            # The HCA compressor states and the DSA indexer cache are not
            # prefix-cached on TPU yet.
            logger.warning(
                "ERNIE 5.5 on TPU does not support prefix caching yet; turning "
                "it off. Pass --no-enable-prefix-caching to silence this."
            )
            cache_config.enable_prefix_caching = False
        # DeepSeek-V4's packed caches (the HCA layers) are block-outermost; the
        # DSA layers' backends declare it too (dsa.py, indexer.py).
        if cache_config.kv_cache_layout is None:
            cache_config.kv_cache_layout = "BLHNC"
        elif cache_config.kv_cache_layout != "BLHNC":
            raise NotImplementedError(
                "ERNIE 5.5 on TPU needs the BLHNC KV cache layout; got "
                f"{cache_config.kv_cache_layout}. Unset VLLM_KV_CACHE_LAYOUT."
            )
        _serve_with_dsv4_quant_config(model_config)
        # The learnable per-expert scales (2-8x) multiply the routing weights,
        # which the reference keeps in fp32.
        vllm_config.additional_config.setdefault(TOPK_WEIGHTS_FLOAT32_KEY, True)
        if CAPTURE_KEY in vllm_config.additional_config:
            # Boundary tensors are read back between ops.
            model_config.enforce_eager = True


def _serve_with_dsv4_quant_config(model_config) -> None:
    """Resolve the checkpoint's `fp8` + `expert_dtype` quantization to
    DeepSeek-V4's quant config, which dispatches the routed experts by
    `expert_dtype` (plain `fp8` would build FP8 experts for MXFP4 weights).

    Runs before vLLM builds the quant config from these fields.
    """
    hf_config = model_config.hf_config
    quant = hf_config.quantization_config
    if model_config.quantization != "fp8" or "expert_dtype" not in quant:
        return
    hf_config.quantization_config = {
        **quant,
        "quant_method": _DSV4_QUANT_METHOD,
        # The model was trained quantization-aware at the checkpoint's blocks
        # (MXFP4 experts, 128x128 FP8 linears); requantizing the experts to
        # coarser blocks costs ~3x the checkpoint's own error and the linears
        # per channel exceed it in max-abs (float64 parity).
        _KEEP_EXPERT_BLOCKS_KEY: True,
        _KEEP_LINEAR_BLOCKS_KEY: True,
    }
    model_config.quantization = _DSV4_QUANT_METHOD
