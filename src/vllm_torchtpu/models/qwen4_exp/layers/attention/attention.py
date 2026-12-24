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
"""Qwen4Exp attention sublayer: (positions, hidden_states) -> [T, hidden_size]."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, cast

import torch
from torch import nn
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.rotary_embedding import get_rope

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen4_exp.adapter.dense_attn import (
    batched_rpa_attention,
    load_batched_rpa_op,
)
from vllm_torchtpu.models.qwen4_exp.layers.attention.metadata import (
    QsaCompactCache,
    StepAttnMetadata,
    read_num_valid_tokens,
    read_qsa_compact_cache,
)
from vllm_torchtpu.models.qwen4_exp.layers.attention.plan import (
    AttentionDesc,
    AttentionPlan,
    CoreAttn,
    OutProj,
    QKVProj,
    TokamaxQsaRuntime,
    _tokamax_qsa_static_rejection_reason,
    tokamax_qsa_rejection_reason,
)
from vllm_torchtpu.models.qwen4_exp.layers.attention.qsa import (
    DEFAULT_PREFILL_GROUP_SIZE,
    Qwen4ExpQSA,
    dense_max_model_len,
    load_tokamax_qsa_op,
    qsa_rope_params,
)

if TYPE_CHECKING:
    from transformers import Qwen4ExpTextConfig
    from vllm.config import CacheConfig, ModelConfig
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig


class Qwen4ExpAttention(nn.Module):
    """Gated QK-norm attention with optional QSA sparse core."""

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        *,
        model_config: ModelConfig,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
        reduce_results: bool = True,
        attn_batched_rpa: bool = False,
        attn_tokamax_qsa: bool = False,
        core_attn: CoreAttn | None = None,
        qsa_prefill_group_size: int = DEFAULT_PREFILL_GROUP_SIZE,
    ) -> None:
        super().__init__()
        self.num_heads, self.num_kv_heads = _tp_head_counts(config)
        self.head_dim = config.head_dim or (
            config.hidden_size // config.num_attention_heads
        )
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        # Weights (match HF / Qwen3Next parameter names).
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            config.num_attention_heads * 2,  # Q + output gate
            config.num_key_value_heads,
            bias=bool(config.attention_bias),
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=cast("dict[str, object] | None", config.rope_parameters),
        )

        # Static layer default for tokamax QSA grouped prefill; a step may
        # override it via QsaCompactCache. Never derived from tensor shapes.
        if qsa_prefill_group_size < 1:
            raise ValueError(
                f"qsa_prefill_group_size must be >= 1, got {qsa_prefill_group_size}."
            )
        self.qsa_prefill_group_size = qsa_prefill_group_size

        # Resolve the 3-step plan once; forward() only matches on self.plan.
        self.dense_max_model_len = dense_max_model_len(config)
        vllm_config = get_current_vllm_config_or_none()
        spec_config = None if vllm_config is None else vllm_config.speculative_config
        qsa_rope = qsa_rope_params(config, self.head_dim)
        compress_ratio = config.indexer_compress_ratio or 0
        budget = config.indexer_budget or 0
        topk_blocks = budget // compress_ratio if compress_ratio > 0 else 0
        base_desc = AttentionDesc.from_configs(
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            sparse=model_config.max_model_len > self.dense_max_model_len,
            model_config=model_config,
            cache_config=cache_config,
            batched_rpa=attn_batched_rpa,
            tokamax_qsa=attn_tokamax_qsa,
            compress_ratio=compress_ratio,
            topk_blocks=topk_blocks,
            rope_1d_unscaled=qsa_rope is not None,
            rope_dim=0 if qsa_rope is None else qsa_rope[0],
            index_head_dim=config.indexer_head_dim or 0,
            num_speculative_tokens=(
                0 if spec_config is None else spec_config.num_speculative_tokens
            ),
            prefill_group_size=qsa_prefill_group_size,
        )
        tokamax_qsa_static_reason = _tokamax_qsa_static_rejection_reason(base_desc)
        tokamax_qsa_op = (
            load_tokamax_qsa_op() if tokamax_qsa_static_reason is None else None
        )
        self.desc = dataclasses.replace(
            base_desc,
            tokamax_qsa_op_available=tokamax_qsa_op is not None,
        )
        self.plan = AttentionPlan.resolve(self.desc, core_attn=core_attn)
        if self.plan.core_attn is CoreAttn.BATCHED_RPA:
            # Register the tokamax custom op outside torch.compile tracing.
            load_batched_rpa_op()
        if attn_batched_rpa and self.plan.core_attn is not CoreAttn.BATCHED_RPA:
            init_logger(__name__).warning_once(
                "additional_config['tpu_attn_batched_rpa']=True fell back to "
                "core_attn=%s (sparse=%s, kv_layout=%s, kv_cache_dtype=%s, "
                "head_dim=%s).",
                self.plan.core_attn,
                self.desc.sparse,
                self.desc.kv_layout,
                self.desc.kv_cache_dtype,
                self.desc.head_dim,
            )
        if attn_tokamax_qsa and (
            self.plan.core_attn is not CoreAttn.QSA or tokamax_qsa_op is None
        ):
            reason = (
                f"core_attn={self.plan.core_attn}"
                if self.plan.core_attn is not CoreAttn.QSA
                else (
                    tokamax_qsa_static_reason
                    if tokamax_qsa_static_reason is not None
                    else "tokamax qsa_attention op is unavailable"
                )
            )
            init_logger(__name__).warning_once(
                "additional_config['tpu_attn_tokamax_qsa']=True fell back to %s (%s).",
                self.plan.core_attn,
                reason,
            )

        # The plan picks the KV page (lane-folded fp8 for dense Batched RPA and
        # tokamax-backed sparse QSA). Query heads scale by the same fold so
        # num_heads % num_kv_heads holds.
        folded = self.plan.kv_cache_geometry
        self.kv_fold_active = folded is not None
        cache_kv_heads, cache_head_size = folded or (self.num_kv_heads, self.head_dim)
        cache_heads = self.num_heads * cache_kv_heads // self.num_kv_heads
        self.attn = Attention(
            cache_heads,
            cache_head_size,
            self.scaling,
            num_kv_heads=cache_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )

        # Attribute name "indexer" matches HF checkpoint paths self_attn.indexer.*
        self.indexer: Qwen4ExpQSA | None = (
            Qwen4ExpQSA(
                config,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                scaling=self.scaling,
                qkv_layout=self.plan.qkv_layout,
                main_attn_layer_name=self.attn.layer_name,
                quant_config=quant_config,
                prefix=prefix,
                tokamax_op=tokamax_qsa_op,
                default_prefill_group_size=qsa_prefill_group_size,
            )
            if self.plan.core_attn is CoreAttn.QSA
            else None
        )

    def num_valid_tokens(self) -> torch.Tensor | None:
        """Returns the step's real token count from this layer's metadata."""
        return read_num_valid_tokens(self.attn.layer_name)

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        q, kv, gate = self._qkv_proj(positions, hidden_states)
        attn_out = self._core_attn(positions, hidden_states, q, kv)
        return self._out_proj(attn_out, gate)

    def _qkv_proj(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        torch.Tensor,
    ]:
        match self.plan.qkv_proj:
            case QKVProj.UNFUSED:
                qkv, _ = self.qkv_proj(hidden_states)
                q_gate, k, v = qkv.split(
                    [self.q_size * 2, self.kv_size, self.kv_size], dim=-1
                )
                q, gate = q_gate.view(-1, self.num_heads, 2 * self.head_dim).chunk(
                    2, dim=-1
                )
                q = self.q_norm(q).reshape(-1, self.q_size)
                k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).reshape(
                    -1, self.kv_size
                )
                q, k = self.rotary_emb(positions, q, k)
                return (
                    q.view(-1, self.num_heads, self.head_dim),
                    (
                        k.view(-1, self.num_kv_heads, self.head_dim),
                        v.view(-1, self.num_kv_heads, self.head_dim),
                    ),
                    gate.reshape(-1, self.q_size),
                )
            case QKVProj.FUSED:
                raise NotImplementedError("QKVProj.FUSED is wired in a follow-up PR.")

    def _run_rpa_v3(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        # RPA v3 reads the cache with self.attn's heads: on a lane-folded page
        # it would split every head_dim dot product into 128-lane heads.
        assert not self.kv_fold_active, (
            "RPA v3 must not run on a lane-folded fp8 KV page."
        )
        out = self.attn(
            q.reshape(-1, self.q_size),
            k.reshape(-1, self.kv_size),
            v.reshape(-1, self.kv_size),
        )
        return out.view(-1, self.num_heads, self.head_dim)

    def _run_batched_rpa(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        kv_cache = self.attn.kv_cache
        if kv_cache.numel() == 0:
            return torch.zeros_like(q)
        attn_metadata = get_forward_context().attn_metadata
        assert isinstance(attn_metadata, dict)
        metadata = cast("StepAttnMetadata", attn_metadata[self.attn.layer_name])
        k_scale: float | None = None
        v_scale: float | None = None
        if kv_cache.dtype != k.dtype:
            # Upstream vLLM stores static KV scales on private float attrs.
            k_scale = float(cast("float", self.attn._k_scale_float))  # noqa: SLF001
            v_scale = float(cast("float", self.attn._v_scale_float))  # noqa: SLF001
        return batched_rpa_attention(
            q=q,
            k=k,
            v=v,
            kv_cache=kv_cache,
            seq_lens=metadata.seq_lens,
            block_tables=metadata.block_tables,
            query_start_loc=metadata.query_start_loc,
            request_distribution=metadata.request_distribution,
            sm_scale=self.scaling,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    def _static_kv_scales(
        self, kv_cache: torch.Tensor
    ) -> tuple[float | None, float | None]:
        """Python-float K/V scales for an 8-bit pool, (None, None) otherwise."""
        if kv_cache.element_size() != 1:
            return None, None
        # Upstream vLLM stores static KV scales on private float attrs.
        k_scale = float(cast("float", self.attn._k_scale_float))  # noqa: SLF001
        # Same private-attribute access for the value scale.
        v_scale = float(cast("float", self.attn._v_scale_float))  # noqa: SLF001
        return k_scale, v_scale

    def _tokamax_qsa_step_inputs(
        self,
        indexer: Qwen4ExpQSA,
        main_pool: torch.Tensor,
        override: QsaCompactCache | None,
    ) -> tuple[StepAttnMetadata, QsaCompactCache] | str:
        """Resolves and validates step inputs for tokamax QSA, or returns a reason."""
        attn_metadata = get_forward_context().attn_metadata
        if (
            not isinstance(attn_metadata, dict)
            or self.attn.layer_name not in attn_metadata
        ):
            return f"missing attention metadata for '{self.attn.layer_name}'"
        metadata = cast("StepAttnMetadata", attn_metadata[self.attn.layer_name])
        cache = _resolve_tokamax_qsa_cache(indexer, metadata, override=override)
        if cache is None:
            return f"compact QSA side caches are not bound for '{indexer.prefix}'"
        if cache.prefill_group_size is not None and cache.prefill_group_size < 1:
            raise ValueError(
                f"prefill_group_size must be >= 1, got {cache.prefill_group_size}."
            )
        step_desc = (
            self.desc
            if cache.prefill_group_size is None
            else dataclasses.replace(
                self.desc, prefill_group_size=cache.prefill_group_size
            )
        )
        reason = tokamax_qsa_rejection_reason(
            step_desc, _tokamax_qsa_runtime(main_pool, cache)
        )
        if reason is not None:
            return reason
        return metadata, cache

    def _run_tokamax_qsa(
        self,
        hidden_states: torch.Tensor,
        q: torch.Tensor,
        kv: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor | str:
        """Output of the tokamax QSA core, or a rejection reason for plain-XLA.

        Runs when the op is loaded and compact caches are available either via
        an explicit ``QsaCompactCache`` forward-context override or via the
        runner-bound ``indexer.index_pool``/``indexer.raw_ring`` plus
        ``metadata.qsa_raw_ring_indices``. tokamax writes the main KV pool
        itself, so ``self.attn`` is never called here; it only holds the cache
        spec, layer name and KV scales.
        """
        indexer = self.indexer
        if indexer is None or indexer.tokamax_op is None:
            return "tokamax qsa_attention op is unavailable"
        override = read_qsa_compact_cache(indexer.prefix)
        main_pool = self.attn.kv_cache
        if main_pool.numel() == 0:
            # Profiling/warmup runs before the KV pool and QSA side caches are
            # allocated; a lane-folded QSA layer cannot fall back to self.attn.
            if (
                self.kv_fold_active
                or override is not None
                or indexer.raw_ring.numel() > 0
            ):
                return torch.zeros_like(q)
            return "main KV pool is empty and no compact QSA cache is bound"
        step_inputs = self._tokamax_qsa_step_inputs(indexer, main_pool, override)
        if isinstance(step_inputs, str):
            return step_inputs
        metadata, cache = step_inputs
        k_scale, v_scale = self._static_kv_scales(main_pool)
        return indexer.forward_tokamax(
            q=q,
            kv=kv,
            hidden_states=hidden_states,
            main_pool=main_pool,
            metadata=metadata,
            cache=cache,
            k_scale=k_scale,
            v_scale=v_scale,
            prefill_group_size=cache.prefill_group_size,
        )

    def _core_attn(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        q: torch.Tensor,
        kv: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        match self.plan.core_attn:
            case CoreAttn.RPA_V3:
                assert isinstance(kv, tuple)
                k, v = kv
                return self._run_rpa_v3(q, k, v)
            case CoreAttn.BATCHED_RPA:
                assert isinstance(kv, tuple)
                k, v = kv
                return self._run_batched_rpa(q, k, v)
            case CoreAttn.QSA:
                assert self.indexer is not None
                tokamax_result = self._run_tokamax_qsa(hidden_states, q, kv)
                if not isinstance(tokamax_result, str):
                    return tokamax_result
                # Plain-XLA QSA runs self.attn (RPA v3) and kernels/qsa.py on the pool.
                if self.kv_fold_active:
                    raise RuntimeError(
                        "tokamax QSA rejected the lane-folded fp8 KV pool "
                        f"({tokamax_result}); plain-XLA QSA cannot run on a "
                        "lane-folded fp8 KV page."
                    )
                main_pool = self.attn.kv_cache
                if self.indexer.tokamax_op is not None and main_pool.numel() > 0:
                    init_logger(__name__).warning_once(
                        "tokamax QSA fell back to plain-XLA QSA for '%s' (%s).",
                        self.indexer.prefix,
                        tokamax_result,
                    )
                if main_pool.numel() > 0:
                    attn_metadata = get_forward_context().attn_metadata
                    assert isinstance(attn_metadata, dict)
                    metadata = attn_metadata[self.attn.layer_name]
                    kv_scales = torch.stack(
                        [
                            # Upstream vLLM stores KV scales on private buffers.
                            cast("torch.Tensor", self.attn._k_scale),  # noqa: SLF001
                            cast("torch.Tensor", self.attn._v_scale),  # noqa: SLF001
                        ]
                    ).float()
                else:
                    metadata = None
                    kv_scales = None
                return self.indexer(
                    q=q,
                    kv=kv,
                    positions=positions,
                    hidden_states=hidden_states,
                    main_pool=main_pool,
                    metadata=metadata,
                    kv_scales=kv_scales,
                    cos_sin_cache=self.rotary_emb.cos_sin_cache,
                    dense_attn=self.attn,
                )

    def _out_proj(self, attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        match self.plan.out_proj:
            case OutProj.UNFUSED:
                out, _ = self.o_proj(
                    attn_out.reshape(-1, self.q_size) * torch.sigmoid(gate)
                )
                return out
            case OutProj.FUSED:
                raise NotImplementedError("OutProj.FUSED is wired in a follow-up PR.")


def _resolve_tokamax_qsa_cache(
    indexer: Qwen4ExpQSA,
    metadata: StepAttnMetadata,
    *,
    override: QsaCompactCache | None,
) -> QsaCompactCache | None:
    """Compact indexer caches for tokamax QSA: override, or runner-bound."""
    if override is not None:
        return override
    if (
        indexer.index_pool.numel() > 0
        and indexer.raw_ring.numel() > 0
        and metadata.qsa_raw_ring_indices is not None
    ):
        return QsaCompactCache(
            index_pool=indexer.index_pool,
            raw_ring=indexer.raw_ring,
            raw_ring_indices=metadata.qsa_raw_ring_indices,
        )
    return None


def _dim(tensor: torch.Tensor, axis: int) -> int:
    """``tensor.shape[axis]``, or 0 when the tensor has too few dims."""
    return int(tensor.shape[axis]) if tensor.ndim > axis else 0


def _tokamax_qsa_runtime(
    main_pool: torch.Tensor, cache: QsaCompactCache
) -> TokamaxQsaRuntime:
    """Pool facts of one step for ``_tokamax_qsa_supported``."""
    return TokamaxQsaRuntime(
        op_available=True,
        has_compact_cache=True,
        main_pool_dtype=main_pool.dtype,
        main_pages=_dim(main_pool, 0),
        page_size=_dim(main_pool, 1),
        pool_lane_dim=int(main_pool.shape[-1]) if main_pool.ndim > 0 else 0,
        index_pages=_dim(cache.index_pool, 0),
        index_blocks_per_page=2 * _dim(cache.index_pool, 1),
        shared_index_tables=cache.index_block_tables is None,
        ring_size=_dim(cache.raw_ring, 1),
    )


def _tp_head_counts(config: Qwen4ExpTextConfig) -> tuple[int, int]:
    tp = get_tensor_model_parallel_world_size()
    assert config.num_attention_heads % tp == 0
    kv = config.num_key_value_heads
    assert (kv % tp == 0) if kv >= tp else (tp % kv == 0)
    return config.num_attention_heads // tp, max(1, kv // tp)
