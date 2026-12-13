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
"""Shared-core interface implementations for experimental Qwen3.8-Flash.

`models/qwen4_exp.register()` registers the architectures, the MTP draft and
the runner subclass by path without importing this package (the model
directory contract). The runner subclass calls `register_runtime()` before the
shared runner builds anything, in every process that serves the model.
"""

from . import plan

QWEN4_EXP_ARCHITECTURES = (
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
)


def _make_adapter(runner):
    # Deferred: inputs imports the model cache, which only a runner needs.
    from .inputs import Qwen4ExpAdapter

    return Qwen4ExpAdapter(runner)


def _make_draft_proposer(runner, vllm_config):
    # Deferred: the proposer copy imports the shared spec decode stack, which
    # only a runner on the last pipeline stage needs.
    from .spec_decode.eagle3 import Eagle3Proposer

    return Eagle3Proposer(runner, vllm_config)


def _freeze_mk_envs() -> None:
    from .megakernel import envs as mk_envs

    mk_envs.freeze_reads()


def _megakernel_compile_key_factors(vllm_config) -> dict:
    from .megakernel import envs as mk_envs

    return mk_envs.compile_key_factors(vllm_config)


_EXP_COMPILE_KEY_OMIT_DEFAULTS = {
    "FUSED_MOE_DECODE_COMPACT_PREQUANT": False,
    "FUSED_MOE_DECODE_COMPACT_SMALL_ROWS": 0,
    "FUSED_MOE_DECODE_FAST_BLOCK_TABLE": False,
    "FUSED_MOE_DECODE_FP8_PACKED_GATHER": False,
    "FUSED_MOE_DECODE_FP8_PACKED_SCALES": False,
    "FUSED_MOE_DECODE_KERNEL_ROUTED_PIPELINE": False,
    "FUSED_MOE_DECODE_RING10_FIT": False,
    "FUSED_MOE_DECODE_ROUTED_TILE_ROWS": 0,
    "FUSED_MOE_DECODE_WEIGHT_RING_BUFFERS": 0,
    "QWEN4_EXP_MOE_FP4": False,
    "QWEN4_EXP_MOE_FP4_BLOCK": 128,
    "QWEN4_EXP_PACK_COMPRESSED_K_128": False,
    "TPU_MOE_NONEP_COMPACT_PREFILL": False,
    "TPU_MOE_NONEP_FAST_FP8_PACK": False,
    "TPU_MOE_NONEP_FP4_W4A8": False,
    "TPU_MOE_NONEP_SORTED_COUNTS": False,
    "TPU_MOE_ROUTER_TOPK": "rowmax",
    "TPU_STREAMIDX_SC2_OVERLAP": False,
    "VLLM_TPU_B128_HC_DECODE_SAFE": False,
    "VLLM_TPU_C128_FAST_COLLECTIVES": False,
    "VLLM_TPU_C128_ROW53_FAST": False,
    "VLLM_TPU_DECODE_TP_AR_VMEM": False,
    "VLLM_TPU_FP8_LINEAR_FAST_QUANT": False,
    "VLLM_TPU_FP8_LINEAR_PREFILL_HIGH_PREC": False,
    "VLLM_TPU_GDN_G1_FAST_VMEM": False,
    "VLLM_TPU_GDN_LOG_TILE8_G1": False,
    "VLLM_TPU_GDN_META_NO_REPEAT": False,
    "VLLM_TPU_GDN_PACK_KB3_DMA": False,
    "VLLM_TPU_GDN_PAIR_VMEM_SAFE": False,
    "VLLM_TPU_GDN_PREFILL_VHEAD_TILE": 0,
    "VLLM_TPU_GDN_SCATTER_FREE_META": False,
    "VLLM_TPU_GDN_SKIP_EMPTY_PER_SEQ": False,
    "VLLM_TPU_HC_CMP_BLOCK_DMA": False,
    "VLLM_TPU_HC_CMP_SINGLE_PASS_VREG": False,
    "VLLM_TPU_HC_DECODE_PREFER_FUSED": False,
    "VLLM_TPU_HC_RESPECT_CONFIG_TILE": False,
    "VLLM_TPU_LMH_FP8_DRAFT": False,
    "VLLM_TPU_LMH_FUSED_TOP_TOKENS": False,
    "VLLM_TPU_MK_HC_MIXER_FUSED": False,
    "VLLM_TPU_MK_L47_SINK_OFF": False,
    "VLLM_TPU_MK_ROW52_HC_SEG_SCATTER": False,
    "VLLM_TPU_MK_ROW52_MOE": False,
    "VLLM_TPU_MK_ROW52_UNION_ATTN": False,
    "VLLM_TPU_MK_ROW52_WRITE_ALL": False,
    "VLLM_TPU_MK_ROW53_BATCHED8": False,
    "VLLM_TPU_MK_SCATTER_BF16_TRIM": False,
    "VLLM_TPU_MK_WHOLESTEP_B96_FAST": False,
    "VLLM_TPU_MK_WHOLESTEP_BS4_FAST": False,
    "VLLM_TPU_MK_WHOLESTEP_ROW52B_FAST": False,
    "VLLM_TPU_MK_WHOLESTEP_ROW52_FAST": False,
    "VLLM_TPU_MK_WHOLESTEP_ROW53_FAST": False,
    "VLLM_TPU_MK_WHOLESTEP_ROW54_FAST": False,
    "VLLM_TPU_MTP_DRAFT_FAST_QSA": False,
    "VLLM_TPU_MTP_DRAFT_NO_PREPICK": False,
    "VLLM_TPU_MTP_FAST_STEP": False,
    "VLLM_TPU_MTP_FUSED_INPUT_FP8": False,
    "VLLM_TPU_MTP_LOAD_FP8": False,
    "VLLM_TPU_MTP_PURE_W8A8_DECODE": False,
    "VLLM_TPU_PLE_FAST_DMA_PREFETCH": False,
    "VLLM_TPU_PLE_SPEC_RING_FOLD": False,
    "VLLM_TPU_PLE_WINDOW_RING": False,
    "VLLM_TPU_PLE_WINDOW_WRITE": False,
    "VLLM_TPU_PREFILL_2048_FAST": False,
    "VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8": False,
    "VLLM_TPU_QSA_DCP_FAST_VMEM": False,
    "VLLM_TPU_QSA_DCP_FUSED_GLOBAL_SORT": False,
    "VLLM_TPU_QSA_DCP_MERGE_TC_THRESHOLD": False,
    "VLLM_TPU_QSA_DRAFT_FUSED_DIRECT": False,
    "VLLM_TPU_QSA_FAST_DCP_STEP": False,
    "VLLM_TPU_QSA_LOAD_FP8": False,
    "VLLM_TPU_QSA_MAIN_SORTFREE_COMPACT": False,
    "VLLM_TPU_QSA_PREFILL_INDEXER_AUTO_KEY_LANES": False,
    "VLLM_TPU_QSA_PREFILL_INDEXER_BF16_REDUCE": False,
    "VLLM_TPU_QSA_PREFILL_INDEXER_DMA_OPTS": False,
    "VLLM_TPU_QSA_PREFILL_INDEXER_SHORT_BQ": 0,
    "VLLM_TPU_QSA_PREFILL_INDEXER_STRIDED_128": False,
    "VLLM_TPU_QSA_PREFILL_PAGE_ALIGN_QB": False,
    "VLLM_TPU_QSA_PREFILL_UNION_DOT16": False,
    "VLLM_TPU_QSA_PREFILL_UNION_VGUARD_NONE": False,
    "VLLM_TPU_QSA_PREFILL_UNION_WALK_PIPE": 0,
    "VLLM_TPU_QSA_SCATTER_FREE_META": False,
    "VLLM_TPU_QSA_SC_GATHER_VMEM_FIT": False,
    "VLLM_TPU_QSA_TOKEN_SHARD_IQ_SLICE": False,
    "VLLM_TPU_QSA_UNION_BURST_ZERO": False,
    "VLLM_TPU_QSA_UNION_FAST_ISSUE": False,
    "VLLM_TPU_QSA_UNION_LOCAL_TAKE": False,
    "VLLM_TPU_ROUTER_TOPK_FAST": False,
}


def _qwen4_exp_compile_key_factors(vllm_config) -> dict:
    from . import envs
    from .ops import qsa_dcp_decode, tp_ar_decode

    factors = dict(plan.compile_key_factors(vllm_config))
    exp_env = {}
    for name, getter in envs.environment_variables.items():
        if name in ("VLLM_TPU_HOST_LEAN", "VLLM_TPU_C128_STEADY_STEP"):
            continue
        try:
            val = getter()
            if name in _EXP_COMPILE_KEY_OMIT_DEFAULTS:
                default_val = _EXP_COMPILE_KEY_OMIT_DEFAULTS[name]
                if type(val) is type(default_val) and val == default_val:
                    continue
            exp_env[name] = val
        except Exception:
            continue
    factors["experimental_env"] = exp_env
    ar_factors = tp_ar_decode.compile_factors()
    if ar_factors:
        factors["tp_ar_decode"] = ar_factors
    dcp_factors = qsa_dcp_decode.compile_factors()
    if dcp_factors:
        factors["qsa_dcp_decode"] = dcp_factors
    return factors


def register_runtime() -> None:
    """Register the runner-side extensions of the experimental model.

    Called by `Qwen38Runner.__init__` before `TPUModelRunner.__init__`, which
    selects the adapter and draft proposer and later computes the compile
    hash. Idempotent.
    """
    from vllm_torchtpu.compilation.tpu_compiler import register_compile_cache_key

    # The runner hands this model its inputs and cache through the adapter.
    from vllm_torchtpu.runner.model_adapters import register_model_adapter

    register_model_adapter(QWEN4_EXP_ARCHITECTURES, _make_adapter)
    # The adapter's metadata walk re-packs block tables by BlockTable version.
    from .runner.metadata import _install_block_table_version

    _install_block_table_version()

    # The MTP draft runs on this directory's copy of the EAGLE/MTP proposer.
    from vllm_torchtpu.spec_decode.proposer_registry import register_draft_proposer

    register_draft_proposer(("Qwen4ExpMTP",), _make_draft_proposer)

    # kernels/ and ops/ are hashed by the shared rule; the pooled cache layout
    # changes graph argument extents, and the model plan changes graphs.
    # VLLM_TPU_ENVS_FREEZE: the served reference read these flags through the
    # shared envs module, which the worker freezes after warmup.
    from vllm_torchtpu import envs as shared_envs  # experimental-env-read: freeze

    from . import envs

    shared_envs.register_freeze_hook(envs.freeze_reads)  # experimental-env-read: freeze
    shared_envs.register_freeze_hook(plan.freeze_reads)  # experimental-env-read: freeze

    register_compile_cache_key(
        "qwen4_exp",
        paths=(
            "vllm_torchtpu/models/qwen4_exp/experimental/pool_layout.py",
            "vllm_torchtpu/models/qwen4_exp/experimental/pd_staging.py",
            "vllm_torchtpu/models/qwen4_exp/experimental/pd_paired.py",
        ),
        env_factors=_qwen4_exp_compile_key_factors,
    )
    # VLLM_TPU_MEGAKERNEL: the megakernel knobs, which the served reference
    # hashed and froze with the shared envs module.
    shared_envs.register_freeze_hook(_freeze_mk_envs)  # experimental-env-read: freeze
    register_compile_cache_key(
        "qwen4_exp_megakernel", env_factors=_megakernel_compile_key_factors
    )
