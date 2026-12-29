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
"""Import-clean vLLM config hook for Tencent Hy4-Flash on TPU.

`register()` imports it in every process, so it imports no framework at load
time; the HF config classes that need transformers are in `config.py`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.hy_v4_flash import settings

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


class TPUHYV4FlashConfig(VerifyAndUpdateConfig):
    """Rejects or adjusts the engine options the TPU Hy4-Flash port needs.

    - Prefix caching is allowed: the IndexPool keeps its pooled keys and
      its tail rings per KV page, and a cache hit ends on a page boundary,
      which is also a group boundary, so a request never reads a shared
      page's ring. Engram reads its n-gram history from the token ids.
    - Only tensor parallelism (with or without expert parallelism) on one
      host is supported.
    - The only speculative decoding is the checkpoint's DFly drafter.
    - The Hy4-Flash kernels need the TensorCore sparse-MLA cache layout.
    - `additional_config["hy4_flash"]` is resolved into the settings that
      every process reads (`settings.resolve`).
    - More speculative tokens than the drafter proposes itself need the
      token memory (`settings.drafter_drafts`).
    """

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        parallel = vllm_config.parallel_config
        if parallel.pipeline_parallel_size != 1:
            raise ValueError("Hy4-Flash on TPU does not support pipeline parallelism")
        if parallel.data_parallel_size != 1:
            raise ValueError("Hy4-Flash on TPU does not support data parallelism")
        if parallel.prefill_context_parallel_size != 1:
            raise ValueError(
                "Hy4-Flash on TPU requires prefill_context_parallel_size=1"
            )
        if parallel.decode_context_parallel_size != 1:
            raise ValueError("Hy4-Flash on TPU requires decode_context_parallel_size=1")
        _check_speculative_decoding(vllm_config)
        text = vllm_config.model_config.hf_text_config
        tp = parallel.tensor_parallel_size
        for name in ("num_attention_heads", "swa_num_attention_heads"):
            if getattr(text, name) % tp:
                raise ValueError(f"{name} must be divisible by tensor_parallel_size")
        heads = (text.engram_max_ngram_size - 1) * text.engram_n_head_per_ngram
        if text.engram_layer_ids and tp > heads:
            raise ValueError("Engram needs at least one hash head per TP rank")
        _check_cache_layout()
        _warn_on_slower_moe_settings()
        # The engine core and the workers read the resolved settings from
        # their copy of the config (`settings.from_config`).
        served = settings.resolve(vllm_config)
        spec = vllm_config.speculative_config
        if spec is not None:
            # More drafts than the drafter proposes need the token memory.
            settings.drafter_drafts(served, spec.num_speculative_tokens)
        if not served.sparse_core_overlap:
            asked = settings.build(
                vllm_config.additional_config[settings.SECTION],
                tp_size=tp,
                sparse_core_overlap=True,
            )
            _warn_without_sparse_core_overlap(asked, served)
        # Here, not at module load: `register()` imports this module.
        from vllm_torchtpu.worker import cpu_pinning

        # Each worker's threads run on its chip's NUMA node after warmup. A
        # default only: `tpu_cpu_pinning: false` still turns it off.
        vllm_config.additional_config.setdefault(cpu_pinning.KEY, True)


def _check_speculative_decoding(vllm_config: VllmConfig) -> None:
    # Here, not at module load: `register()` imports this module.
    from vllm_torchtpu.models.hy_v4_flash.dfly_config import METHOD

    spec = vllm_config.speculative_config
    if spec is None:
        return
    if spec.custom_method != METHOD:
        raise ValueError(
            "Hy4-Flash on TPU speculates only with its DFly drafter: "
            """--speculative-config '{"method": "dfly"}'"""
        )


def _check_cache_layout() -> None:
    """The Hy4-Flash attention kernels (`models/hy_v4_flash/kernels/mla.py`,
    `kernels/mla/tensorcore_kv_write.py`) read and write the sparse-MLA
    caches in the TensorCore layout only."""
    from vllm_torchtpu import envs

    layouts = (envs.TPU_SPARSE_MLA_NOPE_LAYOUT, envs.TPU_SPARSE_MLA_ROPE_LAYOUT)
    if layouts != ("tensorcore", "tensorcore"):
        raise ValueError(
            "Hy4-Flash on TPU needs the TensorCore sparse-MLA cache layout: set "
            "TPU_SPARSE_MLA_NOPE_LAYOUT=tensorcore and "
            f"TPU_SPARSE_MLA_ROPE_LAYOUT=tensorcore (got {layouts})."
        )


def _warn_without_sparse_core_overlap(
    asked: settings.Settings, served: settings.Settings
) -> None:
    """Name the scheduler flag with which the SparseCores work while the
    TensorCore computes (`settings.SPARSE_CORE_OVERLAP_FLAG`, seen in xprof
    traces on a v6e), and the SparseCore paths that `served` lowers from
    `asked` (the same settings with the flag) without it."""
    lowered = [
        f"{name} is {getattr(served, name)} instead of {getattr(asked, name)}"
        for name in ("indexpool_sc_share", "dsa_sc_compact")
        if getattr(served, name) != getattr(asked, name)
    ]
    logger.warning_once(
        "Hy4-Flash: without %s in LIBTPU_INIT_ARGS, prefill chunks read "
        "their Engram rows on the TensorCore instead of overlapping the "
        "reads on the SparseCores%s.",
        settings.SPARSE_CORE_OVERLAP_FLAG,
        "".join(f", and {change}" for change in lowered),
    )


def _warn_on_slower_moe_settings() -> None:
    """Name the MoE settings that the routed experts are faster with.

    Without them the experts still compute the same result: the padding rows
    of a step route to real experts, whose FP8 weights the routed-expert
    kernel then reads, and a step of more than 2,048 tokens (`gmm_v2`) moves
    its routed rows with SparseCore gathers.
    """
    from vllm_torchtpu import envs

    missing = []
    if not envs.TPU_MOE_SKIP_PADDED_TOKENS:
        missing.append("TPU_MOE_SKIP_PADDED_TOKENS=1 (skips the padding rows' routes)")
    if envs.USE_MOE_SPARSE_CORE:
        missing.append(
            "USE_MOE_SPARSE_CORE=0 (moves the routed rows on the TensorCore, "
            "faster on v6e)"
        )
    if missing:
        logger.warning_once(
            "Hy4-Flash: the routed experts run slower without %s.",
            " and ".join(missing),
        )
