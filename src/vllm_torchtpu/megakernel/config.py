# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Megakernel configuration, whatever the model.

* :class:`MegakernelEngineConfig` is what vLLM's configuration fixes for a
  program, as plain values (:meth:`MegakernelEngineConfig.from_vllm_config`).
* The kernel config: each model's megakernels have their own kernel settings
  (K3: ``kimi_k3.config.KernelConfig``), baked into every op's trace. The
  model records its config here when it installs it
  (:func:`set_active_kernel_config`), so the model-agnostic layers
  (``bridge``'s export-cache keys) can key on it without knowing the model.
  One model runs per process, so there is one active config.

No vLLM or torch imports: model kernel configs import this module, and they
stay free of both.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Protocol

from vllm_torchtpu.megakernel import backend


@dataclasses.dataclass(frozen=True)
class MegakernelEngineConfig:
    """What vLLM's configuration fixes for a program, as plain values (the
    same on every rank). Serving builds it with :meth:`from_vllm_config`;
    the standalone tools construct it directly."""

    role: str  # "prefill" or "decode"
    tensor_parallel_size: int
    decode_context_parallel_size: int
    block_size: int
    max_num_seqs: int
    max_model_len: int
    max_num_batched_tokens: int
    num_speculative_tokens: int = 0
    # vLLM's per-batch-size draft count: (min_batch, max_batch, drafts)
    # ranges (None: num_speculative_tokens at every batch size)
    num_speculative_tokens_per_batch_size: tuple[tuple[int, int, int], ...] | None = (
        None
    )
    async_scheduling: bool = True
    synthetic_acceptance_rates: tuple[float, ...] | None = None
    # (draft width, rates) pairs: each width's own synthetic rates (None:
    # every width takes the leading synthetic_acceptance_rates)
    synthetic_acceptance_rates_by_width: (
        tuple[tuple[int, tuple[float, ...]], ...] | None
    ) = None
    kv_cache_dtype: str = "auto"
    mamba_ssm_cache_dtype: str = "auto"
    cp_kv_cache_interleave_size: int | None = None
    # Decoder attention data parallelism: groups of TP / attention_dp ranks,
    # each decoding its own requests with DCP over the group.
    attention_dp: int = 1
    # The GQA DSpark draft's attention data parallelism: 1 (TP32) or attention_dp
    # (None: attention_dp, or 1 with block verification; backend.draft_attention_dp).
    draft_attention_dp: int | None = None
    # False: the decoder keeps Kimi's expert loop over the native layout instead
    # of the new routed expert stream (see ``kimi_k3.kernels.routed_expert_layout``).
    routed_expert_fp8_activations: bool = True
    prefill_moe_v2: bool = False
    prefill_moe_v2_preexpand_scales: bool = False
    # Attention DP2 verify shapes (requests, rows per sequence) at which the
    # decoder runs data-free hot-expert replicas (backend.routed_expert_replica_shapes).
    routed_expert_replica_shapes: tuple[tuple[int, int], ...] = ()
    # Attention DP2 verify shapes (requests, rows per sequence) at which the routed
    # expert stream runs narrow passes (backend.routed_expert_narrow_shapes; default
    # backend.DEFAULT_NARROW_SHAPES for attention DP2 decoders).
    routed_expert_narrow_shapes: tuple[tuple[int, int], ...] = ()
    # A pipeline stage's program: stages, and the stage's context-parallel ranks.
    pipeline_parallel_size: int = 1
    prefill_context_parallel_size: int = 1
    # The pipeline chunk scheduler keeps each step's page-padded rows within the
    # token budget, so the stage needs no window above it.
    step_rows_bounded: bool = False
    # Kimi-K3.1's sparse attention (``kimi_k3.dsa.DsaConfig``); None for K3.
    dsa: Any = None
    # ``(mode, seed)``: Kimi-K3.1's synthetic indexer weights instead of the
    # pre-shard's.
    synthetic_indexer: tuple[str, int] | None = None
    # Whether the pre-shard carries Kimi-K3.1's indexer weights.
    presharded_indexer: bool = False
    # Probabilistic drafts with vLLM's block verification.
    block_verification: bool = False
    # DSpark ring slots in the last MLA layer's pool (PP8 prefill and its
    # decodes; ``backend.ring_pool_slots``).
    ring_pool_slots: int = 0
    # The DSpark ring stored as FP8 with per-token scales (backend.draft_ring_fp8).
    draft_ring_fp8: bool = False

    @classmethod
    def from_vllm_config(cls, vllm_config: Any) -> MegakernelEngineConfig:
        """The configuration of the role ``vllm_config`` selects (raises when
        it does not select the megakernel backend)."""
        role = backend.role(vllm_config)
        if role is None:
            raise ValueError(
                "the megakernel backend is not selected (--load-format megakernel)"
            )
        parallel, scheduler = vllm_config.parallel_config, vllm_config.scheduler_config
        spec = vllm_config.speculative_config
        schedule = (
            spec.num_speculative_tokens_per_batch_size if spec is not None else None
        )
        return cls(
            role=role,
            tensor_parallel_size=int(parallel.tensor_parallel_size),
            decode_context_parallel_size=int(parallel.decode_context_parallel_size),
            block_size=int(vllm_config.cache_config.block_size),
            kv_cache_dtype=str(vllm_config.cache_config.cache_dtype),
            mamba_ssm_cache_dtype=str(vllm_config.cache_config.mamba_ssm_cache_dtype),
            cp_kv_cache_interleave_size=int(parallel.cp_kv_cache_interleave_size),
            max_num_seqs=int(scheduler.max_num_seqs),
            max_model_len=int(vllm_config.model_config.max_model_len),
            max_num_batched_tokens=int(scheduler.max_num_batched_tokens),
            num_speculative_tokens=int(spec.num_speculative_tokens)
            if spec is not None
            else 0,
            num_speculative_tokens_per_batch_size=tuple(
                (int(lo), int(hi), int(k)) for lo, hi, k in schedule
            )
            if schedule
            else None,
            async_scheduling=bool(scheduler.async_scheduling),
            synthetic_acceptance_rates=tuple(spec.synthetic_acceptance_rates)
            if spec is not None and spec.rejection_sample_method == "synthetic"
            else None,
            synthetic_acceptance_rates_by_width=_rates_by_width(
                spec, backend.synthetic_acceptance_lengths(vllm_config)
            ),
            attention_dp=backend.attention_dp(vllm_config),
            draft_attention_dp=backend.draft_attention_dp(vllm_config),
            routed_expert_fp8_activations=backend.routed_expert_fp8_activations(
                vllm_config
            ),
            prefill_moe_v2=backend.prefill_moe_v2(vllm_config),
            prefill_moe_v2_preexpand_scales=backend.prefill_moe_v2_preexpand_scales(
                vllm_config
            ),
            routed_expert_replica_shapes=backend.routed_expert_replica_shapes(
                vllm_config
            ),
            routed_expert_narrow_shapes=backend.routed_expert_narrow_shapes(
                vllm_config
            ),
            pipeline_parallel_size=int(parallel.pipeline_parallel_size),
            prefill_context_parallel_size=int(parallel.prefill_context_parallel_size),
            step_rows_bounded=_pipeline_chunks(vllm_config),
            dsa=_dsa_config(vllm_config),
            synthetic_indexer=backend.synthetic_indexer(vllm_config),
            presharded_indexer=_presharded_indexer(vllm_config),
            block_verification=_block_verification(spec),
            ring_pool_slots=backend.ring_pool_slots(vllm_config),
            draft_ring_fp8=backend.draft_ring_fp8(vllm_config),
        )


def _block_verification(spec: Any) -> bool:
    """Whether ``spec`` asks for probabilistic drafts with block verification."""
    if spec is None:
        return False
    block = spec.rejection_sample_method == "block"
    if block != (spec.draft_sample_method == "probabilistic"):
        raise NotImplementedError(
            "the megakernel needs draft_sample_method='probabilistic' and "
            "rejection_sample_method='block' together (got "
            f"{spec.draft_sample_method!r} and {spec.rejection_sample_method!r})"
        )
    return block


def _dsa_config(vllm_config: Any) -> Any:
    """The text config's DSA configuration, if the model has one."""
    model_config = vllm_config.model_config
    text = getattr(model_config, "hf_text_config", None)
    dsa_config = getattr(text, "dsa_config", None)
    architectures = (
        getattr(getattr(model_config, "hf_config", None), "architectures", None) or []
    )
    if (backend.K31_ARCHITECTURE in architectures) != (dsa_config is not None):
        raise ValueError(
            "Kimi-K3.1 needs both KimiK31ForConditionalGeneration and "
            "text_config.dsa_config"
        )
    if dsa_config is None:
        return None
    from vllm_torchtpu.megakernel.kimi_k3.dsa import DsaConfig

    return DsaConfig.from_text_config(text)


def _presharded_indexer(vllm_config: Any) -> bool:
    """Whether a Kimi-K3.1 pre-shard carries its indexer weights."""
    if _dsa_config(vllm_config) is None:
        return False
    # Not rank_loader's: kernel modules read the kernel config at import,
    # which the runner installs only after this engine config exists.
    from vllm_torchtpu.megakernel.kimi_k3.dsa import presharded_has_indexer

    return presharded_has_indexer(backend.presharded(vllm_config))


def _rates_by_width(
    spec: Any, lengths: dict[int, float] | None
) -> tuple[tuple[int, tuple[float, ...]], ...] | None:
    """Each draft width's synthetic rates from its mean acceptance length,
    by vLLM's own rule (``SpeculativeConfig._acceptance_length_to_rates``)."""
    if lengths is None:
        return None
    if spec is None or spec.rejection_sample_method != "synthetic":
        raise ValueError(
            "synthetic_acceptance_lengths needs --speculative-config "
            "rejection_sample_method synthetic"
        )
    for width, length in lengths.items():
        if width < 1 or not 1.0 <= length <= width + 1:
            raise ValueError(
                f"synthetic_acceptance_lengths: {width} drafts take a mean "
                f"acceptance length in [1, {width + 1}], not {length}"
            )
    to_rates = type(spec)._acceptance_length_to_rates
    return tuple(
        (width, tuple(to_rates(length, width)))
        for width, length in sorted(lengths.items())
    )


class KernelConfig(Protocol):
    """A model's kernel settings."""

    def key(self) -> str:
        """A stable digest of the settings, for caches of compiled kernels."""
        ...


_ACTIVE: KernelConfig | None = None


def set_active_kernel_config(config: KernelConfig) -> None:
    """Record the process's kernel config (the model's install does it)."""
    global _ACTIVE
    _ACTIVE = config


def get_active_kernel_config() -> KernelConfig | None:
    """The active model's kernel config (None: none is installed)."""
    return _ACTIVE


def _pipeline_chunks(vllm_config: Any) -> bool:
    from vllm_torchtpu.core.pp_chunk_scheduler import uses_dynamic_chunks

    return uses_dynamic_chunks(vllm_config)
