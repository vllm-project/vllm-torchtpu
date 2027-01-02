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
"""Folded PP4 Prefill Cycle-0 and Cycle-1 MLA adapters with explicit GKV slots.

Provenance: model-owned specializations extracted at commit ``b9816568b5`` from:
* ``src/vllm_torchtpu/layers/adapter/attention.py``
  (``_build_sparse_mla_export_gathered_into_slot_op``,
  ``_build_sparse_mla_gathered_slot_prefix_lse_op``, and
  ``_build_sparse_mla_prefix_read_lse_op``). Changes from source: namespaced
  under ``pallas::glm_loop_pp4_*``, ``preserve_q=True`` (PP4 Prefill always runs
  at ``dcp_size=1``), and Bank-A prefix ops read ``k_scale`` from ``source_mla``.
* ``src/vllm_torchtpu/layers/adapter/custom_ops/mla_attention_op.py``
  (``VllmTPUMultiHeadLatentAttentionWrapper.forward``). Changes from source:
  threads ``gkv_slot: GkvSlotHandle | None`` explicitly into ``mla_attn`` with
  zero ``layer.__dict__`` side-channel mutations, and omits kimi/llama4/DCP-qrep
  and ``prefill_group`` branches unused on PP4 Prefill.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, cast

import jax
import torch
from torch.tpu import pallas
from vllm.model_executor.layers.attention.attention import get_attention_context

from vllm_torchtpu.kernels.mla.kv_cache_utils import KVCacheType
from vllm_torchtpu.layers.adapter.attention import (
    PallasMLAttentionBackendImpl,
    _use_glm52_sparse_mla,
    sparse_mla_sc_gather_ring,
)
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import VllmTPUMLAAttention
from vllm_torchtpu.models.glm_loop.adapter.dual_bank_mla import merge_attn_lse_pair
from vllm_torchtpu.models.glm_loop.experimental.adapter.mla_common import (
    GkvSlotHandle,
    empty_cache_probe_output,
    project_out,
    project_q_nope,
)
from vllm_torchtpu.models.glm_loop.experimental.ops.gkv_slots import (
    sparse_mla_attend_from_chunk0_into_slot,
    sparse_mla_attention_unified_into_slot,
    sparse_mla_from_gathered_kv_slot,
    sparse_mla_prepare_chunk0_into_slot,
)
from vllm_torchtpu.models.glm_loop.experimental.ops.swa_compact import (
    dual_bank_window_compact_unified,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    get_vllm_model_wrapper_context,
)
from vllm_torchtpu.pcp_sharding_plan import PcpShardingPlanName
from vllm_torchtpu.rope_in_graph import extract_rotary_cos_sin, rotate_fp32

if TYPE_CHECKING:
    from vllm.config import VllmConfig


@dataclass(frozen=True)
class _SourceMlaRef:
    """Non-``nn.Module`` holder for Cycle 0's attention core."""

    mla: VllmTPUMLAAttention


def _build_export_slot_op(
    layer: VllmTPUMLAAttention,
    *,
    num_slot_chunks: int,
    layer_idx: int,
    chunk_cap: int,
):
    """Build Cycle-0 unified sparse MLA op writing in place into a GKV slot."""
    vllm_context = get_vllm_model_wrapper_context()
    config = cast("VllmConfig | None", vllm_context.vllm_config)
    gather_ring = sparse_mla_sc_gather_ring(config)
    tune_glm52 = _use_glm52_sparse_mla(config)
    impl = cast(PallasMLAttentionBackendImpl, layer.impl)
    k_scale = None
    if layer.kv_cache_quantized_dtype is not None:
        _, k_scale, _ = impl._get_kv_scales(layer)
    (unified_spec,) = layer.mla_kv_spec

    def _run_core(
        kv_cache_u: jax.Array,
        ql_nope: jax.Array,
        q_pe: jax.Array,
        kv_c_normed: jax.Array,
        k_pe: jax.Array,
        topk_indices: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
        slot_nope_bufs: tuple[jax.Array, ...],
        slot_rope_bufs: tuple[jax.Array, ...],
        slot_lens_buf: jax.Array,
    ) -> tuple[jax.Array, ...]:
        new_kv, out, new_nope, new_rope, new_lens = (
            sparse_mla_attention_unified_into_slot(
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                kv_cache_u,
                topk_indices,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                slot_nope_bufs,
                slot_rope_bufs,
                slot_lens_buf,
                layer_idx,
                chunk_cap,
                vllm_context.mesh,
                unified_spec,
                sm_scale=layer.scale,
                k_scale=k_scale,
                sparsecore_gather_ring=gather_ring,
                tune_glm52=tune_glm52,
            )
        )
        return new_kv, out, *new_nope, *new_rope, new_lens

    if num_slot_chunks == 1:

        def export_core_1(
            kv_cache_u: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            kv_c_normed: jax.Array,
            k_pe: jax.Array,
            topk_indices: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
            gn0: jax.Array,
            gr0: jax.Array,
            slot_lens: jax.Array,
        ) -> tuple[jax.Array, ...]:
            return _run_core(
                kv_cache_u,
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                topk_indices,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                (gn0,),
                (gr0,),
                slot_lens,
            )

        core_fn: Any = export_core_1
        donate_argnums: tuple[int, ...] = (0, 10, 11, 12)
    elif num_slot_chunks == 8:

        def export_core_8(
            kv_cache_u: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            kv_c_normed: jax.Array,
            k_pe: jax.Array,
            topk_indices: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
            gn0: jax.Array,
            gn1: jax.Array,
            gn2: jax.Array,
            gn3: jax.Array,
            gn4: jax.Array,
            gn5: jax.Array,
            gn6: jax.Array,
            gn7: jax.Array,
            gr0: jax.Array,
            gr1: jax.Array,
            gr2: jax.Array,
            gr3: jax.Array,
            gr4: jax.Array,
            gr5: jax.Array,
            gr6: jax.Array,
            gr7: jax.Array,
            slot_lens: jax.Array,
        ) -> tuple[jax.Array, ...]:
            return _run_core(
                kv_cache_u,
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                topk_indices,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                (gn0, gn1, gn2, gn3, gn4, gn5, gn6, gn7),
                (gr0, gr1, gr2, gr3, gr4, gr5, gr6, gr7),
                slot_lens,
            )

        core_fn = export_core_8
        donate_argnums = (0, *range(10, 27))
    else:
        raise ValueError(
            f"Unsupported persistent gathered-KV slot chunk count: {num_slot_chunks}"
        )

    layer_id = layer.layer_name.replace(".", "_")
    op_name = (
        f"pallas::glm_loop_pp4_export_slot{num_slot_chunks}_c{chunk_cap}_{layer_id}"
    )
    export_op = pallas.jax_op(op_name, core_fn, donate_argnums=donate_argnums)

    def _fake_export_slot(
        kv_cache_u,
        ql_nope,
        q_pe,
        kv_c_normed,
        k_pe,
        topk_indices,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        *slot_tensors,
    ):
        del q_pe, kv_c_normed, k_pe, topk_indices
        del seq_lens, block_tables, query_start_loc, request_distribution
        out_shape = (ql_nope.size(0), layer.num_heads, layer.kv_lora_rank)
        return (
            torch.empty_like(kv_cache_u),
            ql_nope.new_empty(out_shape),
            *(torch.empty_like(t) for t in slot_tensors),
        )

    export_op.register_fake(_fake_export_slot)

    def export_slot_impl(
        unified_cache: torch.Tensor,
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        topk_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        block_tables: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_distribution: torch.Tensor,
        slot_nope_bufs: tuple[torch.Tensor, ...],
        slot_rope_bufs: tuple[torch.Tensor, ...],
        slot_lens_buf: torch.Tensor,
    ) -> torch.Tensor:
        res = export_op(
            unified_cache,
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            topk_indices,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            *slot_nope_bufs,
            *slot_rope_bufs,
            slot_lens_buf,
        )
        new_unified = res[0]
        outputs = res[1]
        new_nope = res[2 : 2 + num_slot_chunks]
        new_rope = res[2 + num_slot_chunks : 2 + 2 * num_slot_chunks]
        new_lens = res[-1]
        unified_cache.copy_(new_unified)
        for i in range(num_slot_chunks):
            slot_nope_bufs[i].copy_(new_nope[i])
        for i in range(num_slot_chunks):
            slot_rope_bufs[i].copy_(new_rope[i])
        slot_lens_buf.copy_(new_lens)
        return outputs

    return export_slot_impl


def _build_c0_barrier_op() -> Any:
    """Scheduling barrier anchoring Chunk-0 SC gather before W_UK_T transposes."""

    def c0_barrier_core(
        q_nope: jax.Array,
        q_pe: jax.Array,
        c0_nope: jax.Array,
        c0_rope: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return jax.lax.optimization_barrier((q_nope, q_pe, c0_nope, c0_rope))

    op = pallas.jax_op(
        "pallas::glm_loop_pp4_c0_barrier",
        c0_barrier_core,
        donate_argnums=(2, 3),
    )
    op.register_fake(
        lambda qn, qp, c0n, c0r: (
            torch.empty_like(qn),
            torch.empty_like(qp),
            torch.empty_like(c0n),
            torch.empty_like(c0r),
        )
    )
    return op


# Registered once at import (outside Dynamo) so compiled forwards emit the
# scheduling barrier op directly without tracing into pallas.jax_op.
_C0_BARRIER_OP = _build_c0_barrier_op()


def _build_c0_prepare_slot_op(
    layer: VllmTPUMLAAttention,
    *,
    num_slot_chunks: int,
    layer_idx: int,
    chunk_cap: int,
):
    """Build early KV-scatter + Chunk-0 SC gather op into persistent slot 0."""
    vllm_context = get_vllm_model_wrapper_context()
    config = cast("VllmConfig | None", vllm_context.vllm_config)
    gather_ring = sparse_mla_sc_gather_ring(config)
    tune_glm52 = _use_glm52_sparse_mla(config)
    (unified_spec,) = layer.mla_kv_spec
    num_heads = layer.num_heads
    lkv_dim = layer.kv_lora_rank
    rope_dim = layer.qk_rope_head_dim

    def c0_prepare_core(
        kv_cache_u: jax.Array,
        kv_c_normed: jax.Array,
        k_pe: jax.Array,
        topk_indices: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
        gn0: jax.Array,
        gr0: jax.Array,
        slot_lens: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        return sparse_mla_prepare_chunk0_into_slot(
            kv_c_normed,
            k_pe,
            kv_cache_u,
            topk_indices,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            gn0,
            gr0,
            slot_lens,
            num_heads=num_heads,
            lkv_dim=lkv_dim,
            rope_dim=rope_dim,
            num_slot_chunks=num_slot_chunks,
            layer_idx=layer_idx,
            chunk_cap=chunk_cap,
            mesh=vllm_context.mesh,
            spec=unified_spec,
            sparsecore_gather_ring=gather_ring,
            tune_glm52=tune_glm52,
        )

    layer_id = layer.layer_name.replace(".", "_")
    op_name = (
        f"pallas::glm_loop_pp4_c0_prepare_slot{num_slot_chunks}_c{chunk_cap}_{layer_id}"
    )
    prep_op = pallas.jax_op(
        op_name,
        c0_prepare_core,
        donate_argnums=(0, 8, 9, 10),
    )

    def _fake_c0_prepare(
        kv_cache_u,
        kv_c_normed,
        k_pe,
        topk_indices,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        gn0,
        gr0,
        slot_lens,
    ):
        del kv_c_normed, k_pe, seq_lens, block_tables, query_start_loc
        del request_distribution
        return (
            torch.empty_like(kv_cache_u),
            torch.empty_like(gn0),
            torch.empty_like(gr0),
            torch.empty_like(slot_lens),
            topk_indices.new_empty((topk_indices.size(0),), dtype=torch.int32),
            torch.empty_like(topk_indices),
        )

    prep_op.register_fake(_fake_c0_prepare)

    def c0_prepare_impl(
        unified_cache: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        topk_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        block_tables: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_distribution: torch.Tensor,
        slot_nope_0: torch.Tensor,
        slot_rope_0: torch.Tensor,
        slot_lens_buf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        (
            new_unified,
            c0_nope,
            c0_rope,
            new_lens,
            kv_lens,
            phys_idx,
        ) = prep_op(
            unified_cache,
            kv_c_normed,
            k_pe,
            topk_indices,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            slot_nope_0,
            slot_rope_0,
            slot_lens_buf,
        )
        unified_cache.copy_(new_unified)
        slot_lens_buf.copy_(new_lens)
        return c0_nope, c0_rope, kv_lens, phys_idx

    return c0_prepare_impl


def _build_c0_attend_slot_op(
    layer: VllmTPUMLAAttention,
    *,
    num_slot_chunks: int,
    layer_idx: int,
    chunk_cap: int,
):
    """Build Cycle-0 attention op consuming pre-gathered Chunk 0 in slot 0."""
    vllm_context = get_vllm_model_wrapper_context()
    config = cast("VllmConfig | None", vllm_context.vllm_config)
    gather_ring = sparse_mla_sc_gather_ring(config)
    tune_glm52 = _use_glm52_sparse_mla(config)
    impl = cast(PallasMLAttentionBackendImpl, layer.impl)
    k_scale = None
    if layer.kv_cache_quantized_dtype is not None:
        _, k_scale, _ = impl._get_kv_scales(layer)

    def _run_attend(
        kv_cache_u: jax.Array,
        ql_nope: jax.Array,
        q_pe: jax.Array,
        kv_lens: jax.Array,
        physical_indices: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
        slot_nope_bufs: tuple[jax.Array, ...],
        slot_rope_bufs: tuple[jax.Array, ...],
    ) -> tuple[jax.Array, ...]:
        out, new_nope, new_rope = sparse_mla_attend_from_chunk0_into_slot(
            ql_nope,
            q_pe,
            kv_cache_u,
            kv_lens,
            physical_indices,
            query_start_loc,
            request_distribution,
            slot_nope_bufs,
            slot_rope_bufs,
            layer_idx,
            chunk_cap,
            vllm_context.mesh,
            sm_scale=layer.scale,
            k_scale=k_scale,
            sparsecore_gather_ring=gather_ring,
            tune_glm52=tune_glm52,
        )
        return out, *new_nope, *new_rope

    if num_slot_chunks == 1:

        def attend_core_1(
            kv_cache_u: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            kv_lens: jax.Array,
            physical_indices: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
            gn0: jax.Array,
            gr0: jax.Array,
        ) -> tuple[jax.Array, ...]:
            return _run_attend(
                kv_cache_u,
                ql_nope,
                q_pe,
                kv_lens,
                physical_indices,
                query_start_loc,
                request_distribution,
                (gn0,),
                (gr0,),
            )

        core_fn: Any = attend_core_1
        donate_argnums: tuple[int, ...] = (7, 8)
    elif num_slot_chunks == 8:

        def attend_core_8(
            kv_cache_u: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            kv_lens: jax.Array,
            physical_indices: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
            gn0: jax.Array,
            gn1: jax.Array,
            gn2: jax.Array,
            gn3: jax.Array,
            gn4: jax.Array,
            gn5: jax.Array,
            gn6: jax.Array,
            gn7: jax.Array,
            gr0: jax.Array,
            gr1: jax.Array,
            gr2: jax.Array,
            gr3: jax.Array,
            gr4: jax.Array,
            gr5: jax.Array,
            gr6: jax.Array,
            gr7: jax.Array,
        ) -> tuple[jax.Array, ...]:
            return _run_attend(
                kv_cache_u,
                ql_nope,
                q_pe,
                kv_lens,
                physical_indices,
                query_start_loc,
                request_distribution,
                (gn0, gn1, gn2, gn3, gn4, gn5, gn6, gn7),
                (gr0, gr1, gr2, gr3, gr4, gr5, gr6, gr7),
            )

        core_fn = attend_core_8
        donate_argnums = tuple(range(7, 23))
    else:
        raise ValueError(
            f"Unsupported persistent gathered-KV slot chunk count: {num_slot_chunks}"
        )

    layer_id = layer.layer_name.replace(".", "_")
    op_name = (
        f"pallas::glm_loop_pp4_c0_attend_slot{num_slot_chunks}_c{chunk_cap}_{layer_id}"
    )
    attend_op = pallas.jax_op(op_name, core_fn, donate_argnums=donate_argnums)

    def _fake_c0_attend(
        kv_cache_u,
        ql_nope,
        q_pe,
        kv_lens,
        physical_indices,
        query_start_loc,
        request_distribution,
        *slot_tensors,
    ):
        del kv_cache_u, q_pe, kv_lens, physical_indices
        del query_start_loc, request_distribution
        out_shape = (ql_nope.size(0), layer.num_heads, layer.kv_lora_rank)
        return (
            ql_nope.new_empty(out_shape),
            *(torch.empty_like(t) for t in slot_tensors),
        )

    attend_op.register_fake(_fake_c0_attend)

    def c0_attend_impl(
        unified_cache: torch.Tensor,
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_lens: torch.Tensor,
        physical_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_distribution: torch.Tensor,
        c0_nope: torch.Tensor,
        c0_rope: torch.Tensor,
        slot_nope_bufs: tuple[torch.Tensor, ...],
        slot_rope_bufs: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        res = attend_op(
            unified_cache,
            ql_nope,
            q_pe,
            kv_lens,
            physical_indices,
            query_start_loc,
            request_distribution,
            c0_nope,
            *slot_nope_bufs[1:],
            c0_rope,
            *slot_rope_bufs[1:],
        )
        outputs = res[0]
        new_nope = res[1 : 1 + num_slot_chunks]
        new_rope = res[1 + num_slot_chunks : 1 + 2 * num_slot_chunks]
        for i in range(num_slot_chunks):
            slot_nope_bufs[i].copy_(new_nope[i])
        for i in range(num_slot_chunks):
            slot_rope_bufs[i].copy_(new_rope[i])
        return outputs

    return c0_attend_impl


def _build_prefix_slot_op(
    layer: VllmTPUMLAAttention,
    *,
    num_slot_chunks: int,
    layer_idx: int,
    chunk_cap: int,
):
    """Build Cycle-1 Bank A op reading directly from a persistent HBM slot."""
    vllm_context = get_vllm_model_wrapper_context()
    config = cast("VllmConfig | None", vllm_context.vllm_config)
    gather_ring = sparse_mla_sc_gather_ring(config)
    tune_glm52 = _use_glm52_sparse_mla(config)
    impl = cast(PallasMLAttentionBackendImpl, layer.impl)
    source_layer: VllmTPUMLAAttention = (
        layer.source_mla if isinstance(layer, PrefillPP4Cycle1MLAAttention) else layer
    )
    k_scale = None
    if source_layer.kv_cache_quantized_dtype is not None:
        _, k_scale, _ = impl._get_kv_scales(source_layer)

    def _run_prefix(
        ql_nope: jax.Array,
        q_pe: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
        slot_nope_bufs: tuple[jax.Array, ...],
        slot_rope_bufs: tuple[jax.Array, ...],
        slot_lens_buf: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return sparse_mla_from_gathered_kv_slot(
            ql_nope,
            q_pe,
            slot_nope_bufs,
            slot_rope_bufs,
            slot_lens_buf,
            query_start_loc,
            request_distribution,
            layer_idx,
            chunk_cap,
            vllm_context.mesh,
            sm_scale=layer.scale,
            k_scale=k_scale,
            sparsecore_gather_ring=gather_ring,
            tune_glm52=tune_glm52,
            preserve_q=True,
        )

    if num_slot_chunks == 1:

        def prefix_core_1(
            ql_nope: jax.Array,
            q_pe: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
            gn0: jax.Array,
            gr0: jax.Array,
            slot_lens: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return _run_prefix(
                ql_nope,
                q_pe,
                query_start_loc,
                request_distribution,
                (gn0,),
                (gr0,),
                slot_lens,
            )

        core_fn: Any = prefix_core_1
    elif num_slot_chunks == 8:

        def prefix_core_8(
            ql_nope: jax.Array,
            q_pe: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
            gn0: jax.Array,
            gn1: jax.Array,
            gn2: jax.Array,
            gn3: jax.Array,
            gn4: jax.Array,
            gn5: jax.Array,
            gn6: jax.Array,
            gn7: jax.Array,
            gr0: jax.Array,
            gr1: jax.Array,
            gr2: jax.Array,
            gr3: jax.Array,
            gr4: jax.Array,
            gr5: jax.Array,
            gr6: jax.Array,
            gr7: jax.Array,
            slot_lens: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return _run_prefix(
                ql_nope,
                q_pe,
                query_start_loc,
                request_distribution,
                (gn0, gn1, gn2, gn3, gn4, gn5, gn6, gn7),
                (gr0, gr1, gr2, gr3, gr4, gr5, gr6, gr7),
                slot_lens,
            )

        core_fn = prefix_core_8
    else:
        raise ValueError(
            f"Unsupported persistent gathered-KV slot chunk count: {num_slot_chunks}"
        )

    layer_id = layer.layer_name.replace(".", "_")
    op_name = (
        f"pallas::glm_loop_pp4_prefix_slot{num_slot_chunks}_c{chunk_cap}_{layer_id}"
    )
    op = pallas.jax_op(op_name, core_fn, donate_argnums=None)

    def _fake_prefix_slot(ql_nope, *rest, **kwargs):
        del rest, kwargs
        return (
            torch.empty_like(ql_nope),
            ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
        )

    op.register_fake(_fake_prefix_slot)
    return op


def _build_window_compact_ops(
    layer: VllmTPUMLAAttention,
    *,
    window_size: int,
    allow_compact_window: bool,
):
    """Build Cycle-1 unified SWA-128 ops (inline-prior + standalone LSE)."""
    vllm_context = get_vllm_model_wrapper_context()
    config = cast("VllmConfig | None", vllm_context.vllm_config)
    gather_ring = sparse_mla_sc_gather_ring(config)
    impl = cast(PallasMLAttentionBackendImpl, layer.impl)
    k_scale = None
    if layer.kv_cache_quantized_dtype is not None:
        _, k_scale, _ = impl._get_kv_scales(layer)
    use_compact = bool(allow_compact_window and window_size == 128 and gather_ring)
    layer_id = layer.layer_name.replace(".", "_")

    def core_prior(
        kv_cache_u: jax.Array,
        ql_nope: jax.Array,
        q_pe: jax.Array,
        kv_c_normed: jax.Array,
        k_pe: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
        prior_out: jax.Array,
        prior_lse: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        (unified_spec,) = layer.mla_kv_spec
        new_kv, out = dual_bank_window_compact_unified(
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            kv_cache_u,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            vllm_context.mesh,
            unified_spec,
            window_size=window_size,
            sm_scale=layer.scale,
            k_scale=k_scale,
            sparsecore_gather_ring=gather_ring,
            allow_compact_window=use_compact,
            prior=(prior_out, prior_lse),
            return_lse=False,
        )
        return new_kv, out

    prior_op = pallas.jax_op(
        f"pallas::glm_loop_pp4_window_prior_{layer_id}",
        core_prior,
        donate_argnums=(0,),
    )
    prior_op.register_fake(
        lambda kv_cache_u, ql_nope, *rest, **kw: (
            torch.empty_like(kv_cache_u),
            torch.empty_like(ql_nope),
        )
    )

    def core_lse(
        kv_cache_u: jax.Array,
        ql_nope: jax.Array,
        q_pe: jax.Array,
        kv_c_normed: jax.Array,
        k_pe: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        (unified_spec,) = layer.mla_kv_spec
        new_kv, out, lse = dual_bank_window_compact_unified(
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            kv_cache_u,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            vllm_context.mesh,
            unified_spec,
            window_size=window_size,
            sm_scale=layer.scale,
            k_scale=k_scale,
            sparsecore_gather_ring=gather_ring,
            allow_compact_window=use_compact,
            prior=None,
            return_lse=True,
        )
        return new_kv, out, lse

    lse_op = pallas.jax_op(
        f"pallas::glm_loop_pp4_window_lse_{layer_id}",
        core_lse,
        donate_argnums=(0,),
    )
    lse_op.register_fake(
        lambda kv_cache_u, ql_nope, *rest, **kw: (
            torch.empty_like(kv_cache_u),
            torch.empty_like(ql_nope),
            ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
        )
    )
    return prior_op, lse_op


def _build_prefix_read_lse_op(layer: "PrefillPP4Cycle1MLAAttention"):
    """Build fallback read-only Bank A op reading Cycle 0's unified KV cache."""
    from vllm_torchtpu.layers.core.attention_interface import (
        sparse_mla_attention_unified,
    )

    vllm_context = get_vllm_model_wrapper_context()
    config = cast("VllmConfig | None", vllm_context.vllm_config)
    gather_ring = sparse_mla_sc_gather_ring(config)
    tune_glm52 = _use_glm52_sparse_mla(config)
    impl = cast(PallasMLAttentionBackendImpl, layer.impl)
    source_layer = layer.source_mla
    k_scale = None
    if source_layer.kv_cache_quantized_dtype is not None:
        _, k_scale, _ = impl._get_kv_scales(source_layer)

    def core_u(
        kv_cache_u: jax.Array,
        ql_nope: jax.Array,
        q_pe: jax.Array,
        topk_indices: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        (unified_spec,) = source_layer.mla_kv_spec
        return sparse_mla_attention_unified(
            ql_nope,
            q_pe,
            None,
            None,
            kv_cache_u,
            topk_indices,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            vllm_context.mesh,
            unified_spec,
            sm_scale=layer.scale,
            k_scale=k_scale,
            sparsecore_gather_ring=gather_ring,
            tune_glm52=tune_glm52,
            skip_kv_update=True,
            return_lse=True,
        )

    op = pallas.jax_op(
        f"pallas::glm_loop_pp4_prefix_read_lse_{layer.layer_name.replace('.', '_')}",
        core_u,
        donate_argnums=None,
    )
    op.register_fake(
        lambda kv_cache_u, ql_nope, *rest, **kw: (
            torch.empty_like(ql_nope),
            ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
        )
    )

    def call_op(
        source_kv_cache: tuple[torch.Tensor, ...] | list[torch.Tensor],
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        topk_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        block_tables: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_distribution: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert len(source_kv_cache) == 1
        return op(
            source_kv_cache[0],
            ql_nope,
            q_pe,
            topk_indices,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
        )

    return call_op


class PrefillPP4Cycle0MLAAttention(VllmTPUMLAAttention):
    """Cycle-0 MLA core on folded PP4 middle stages exporting into a GKV slot."""

    supported_pcp_sharding_plans: ClassVar[frozenset[PcpShardingPlanName]] = frozenset()
    _pp4_slot_layer_idx: int
    _pp4_export_slot_ops: dict[int, Any]
    _pp4_c0_prepare_ops: dict[int, Any]
    _pp4_c0_attend_ops: dict[int, Any]

    @classmethod
    def bind(
        cls,
        mla_attn: VllmTPUMLAAttention,
        *,
        slot_layer_idx: int,
    ) -> "PrefillPP4Cycle0MLAAttention":
        mla_attn.__class__ = cls
        bound = cast(PrefillPP4Cycle0MLAAttention, mla_attn)
        bound._pp4_slot_layer_idx = slot_layer_idx
        bound._pp4_export_slot_ops = {}
        bound._pp4_c0_prepare_ops = {}
        bound._pp4_c0_attend_ops = {}
        return bound

    def prebuild_slot_export_op(
        self, *, num_slot_chunks: int, layer_idx: int, chunk_cap: int
    ) -> None:
        self._pp4_slot_layer_idx = layer_idx
        self._pp4_export_slot_ops[num_slot_chunks] = _build_export_slot_op(
            self,
            num_slot_chunks=num_slot_chunks,
            layer_idx=layer_idx,
            chunk_cap=chunk_cap,
        )
        if (
            len(self.mla_kv_spec) == 1
            and self.mla_kv_spec[0].cache_type is KVCacheType.UNIFIED
        ):
            self._pp4_c0_prepare_ops[num_slot_chunks] = _build_c0_prepare_slot_op(
                self,
                num_slot_chunks=num_slot_chunks,
                layer_idx=layer_idx,
                chunk_cap=chunk_cap,
            )
            self._pp4_c0_attend_ops[num_slot_chunks] = _build_c0_attend_slot_op(
                self,
                num_slot_chunks=num_slot_chunks,
                layer_idx=layer_idx,
                chunk_cap=chunk_cap,
            )

    def prepare_chunk0(
        self,
        unified_cache: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: Any,
        gkv_slot: GkvSlotHandle,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        impl = cast(PallasMLAttentionBackendImpl, self.impl)
        kv_c_normed_flat, k_pe_flat = impl._quantized_kv_latents(
            self, kv_c_normed, k_pe
        )
        prep_op = self._pp4_c0_prepare_ops.get(gkv_slot.num_chunks)
        if prep_op is None:
            prep_op = _build_c0_prepare_slot_op(
                self,
                num_slot_chunks=gkv_slot.num_chunks,
                layer_idx=self._pp4_slot_layer_idx,
                chunk_cap=gkv_slot.chunk_cap,
            )
            self._pp4_c0_prepare_ops[gkv_slot.num_chunks] = prep_op
        return prep_op(
            unified_cache,
            kv_c_normed_flat,
            k_pe_flat,
            topk_indices,
            attn_metadata.seq_lens,
            attn_metadata.block_tables,
            attn_metadata.query_start_loc,
            attn_metadata.request_distribution,
            gkv_slot.nope_chunks[0],
            gkv_slot.rope_chunks[0],
            gkv_slot.kv_lens,
        )

    def attend_from_chunk0(
        self,
        unified_cache: torch.Tensor,
        q: tuple[torch.Tensor, torch.Tensor],
        c0_nope: torch.Tensor,
        c0_rope: torch.Tensor,
        kv_lens: torch.Tensor,
        physical_indices: torch.Tensor,
        attn_metadata: Any,
        gkv_slot: GkvSlotHandle,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q_nope, q_pe = q
        input_dtype = q_nope.dtype
        attn_heads = q_nope.shape[-2]
        ql_nope = project_q_nope(self, q_nope)
        ql_nope_flat = ql_nope.view(-1, attn_heads, self.kv_lora_rank)
        q_pe_flat = q_pe.view(-1, attn_heads, self.qk_rope_head_dim)
        attend_op = self._pp4_c0_attend_ops.get(gkv_slot.num_chunks)
        if attend_op is None:
            attend_op = _build_c0_attend_slot_op(
                self,
                num_slot_chunks=gkv_slot.num_chunks,
                layer_idx=self._pp4_slot_layer_idx,
                chunk_cap=gkv_slot.chunk_cap,
            )
            self._pp4_c0_attend_ops[gkv_slot.num_chunks] = attend_op
        outputs = attend_op(
            unified_cache,
            ql_nope_flat,
            q_pe_flat,
            kv_lens,
            physical_indices,
            attn_metadata.query_start_loc,
            attn_metadata.request_distribution,
            c0_nope,
            c0_rope,
            gkv_slot.nope_chunks,
            gkv_slot.rope_chunks,
        )
        return project_out(self, outputs, input_dtype, output)

    def forward(
        self,
        q: tuple[torch.Tensor, torch.Tensor],
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        output: torch.Tensor | None = None,
        *,
        gkv_slot: GkvSlotHandle | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if gkv_slot is None:
            return super().forward(q, kv_c_normed, k_pe, output=output, **kwargs)
        attn_metadata, _, kv_cache, _ = get_attention_context(self.layer_name)
        if isinstance(kv_cache, torch.Tensor) and kv_cache.numel() == 0:
            return empty_cache_probe_output(self, q[0], output)
        if not (isinstance(kv_cache, (tuple, list)) and len(kv_cache) == 1):
            return super().forward(q, kv_c_normed, k_pe, output=output, **kwargs)

        topk_indices = kwargs.get("topk_indices")
        assert topk_indices is not None, "PrefillPP4Cycle0MLAAttention needs topk"
        q_nope, q_pe = q
        input_dtype = q_nope.dtype
        attn_heads = q_nope.shape[-2]
        ql_nope = project_q_nope(self, q_nope)
        ql_nope_flat = ql_nope.view(-1, attn_heads, self.kv_lora_rank)
        q_pe_flat = q_pe.view(-1, attn_heads, self.qk_rope_head_dim)
        impl = cast(PallasMLAttentionBackendImpl, self.impl)
        kv_c_normed_flat, k_pe_flat = impl._quantized_kv_latents(
            self, kv_c_normed, k_pe
        )
        export_op = self._pp4_export_slot_ops.get(gkv_slot.num_chunks)
        if export_op is None:
            export_op = _build_export_slot_op(
                self,
                num_slot_chunks=gkv_slot.num_chunks,
                layer_idx=self._pp4_slot_layer_idx,
                chunk_cap=gkv_slot.chunk_cap,
            )
            self._pp4_export_slot_ops[gkv_slot.num_chunks] = export_op
        outputs = export_op(
            kv_cache[0],
            ql_nope_flat,
            q_pe_flat,
            kv_c_normed_flat,
            k_pe_flat,
            topk_indices,
            attn_metadata.seq_lens,
            attn_metadata.block_tables,
            attn_metadata.query_start_loc,
            attn_metadata.request_distribution,
            gkv_slot.nope_chunks,
            gkv_slot.rope_chunks,
            gkv_slot.kv_lens,
        )
        return project_out(self, outputs, input_dtype, output)


class PrefillPP4Cycle1MLAAttention(VllmTPUMLAAttention):
    """Cycle-1 MLA core on folded PP4 middle stages reading GKV slot + SWA-128."""

    supported_pcp_sharding_plans: ClassVar[frozenset[PcpShardingPlanName]] = frozenset()
    loop_source_layer_name: str | None
    loop_swa_window: int | None
    dcp_sharded: bool
    _source_mla_ref: _SourceMlaRef
    _pp4_slot_layer_idx: int
    _pp4_allow_compact_window: bool
    _pp4_prefix_slot_ops: dict[int, Any]
    _pp4_window_prior_op: Any
    _pp4_window_lse_op: Any
    _pp4_prefix_read_lse_op: Any

    @property
    def source_mla(self) -> VllmTPUMLAAttention:
        return self._source_mla_ref.mla

    @classmethod
    def bind(
        cls,
        mla_attn: VllmTPUMLAAttention,
        *,
        source_mla: VllmTPUMLAAttention,
        window_size: int,
        swa_kv_cache: bool,
        dcp_sharded: bool = True,
        slot_layer_idx: int = 0,
        allow_compact_window: bool = True,
    ) -> "PrefillPP4Cycle1MLAAttention":
        mla_attn.__class__ = cls
        bound = cast(PrefillPP4Cycle1MLAAttention, mla_attn)
        bound.loop_source_layer_name = source_mla.layer_name
        bound._source_mla_ref = _SourceMlaRef(source_mla)
        bound.loop_swa_window = window_size
        bound.sliding_window = window_size if swa_kv_cache else None
        bound.dcp_sharded = dcp_sharded
        bound._pp4_slot_layer_idx = slot_layer_idx
        bound._pp4_allow_compact_window = allow_compact_window
        bound._pp4_prefix_slot_ops = {}
        bound._pp4_window_prior_op = None
        bound._pp4_window_lse_op = None
        bound._pp4_prefix_read_lse_op = None
        return bound

    def prebuild_slot_prefix_op(
        self, *, num_slot_chunks: int, layer_idx: int, chunk_cap: int
    ) -> None:
        self._pp4_slot_layer_idx = layer_idx
        self._pp4_prefix_slot_ops[num_slot_chunks] = _build_prefix_slot_op(
            self,
            num_slot_chunks=num_slot_chunks,
            layer_idx=layer_idx,
            chunk_cap=chunk_cap,
        )

    def process_weights_after_loading(self) -> None:
        if getattr(self, "_tpu_mla_weights_processed", False):
            return
        source_mla = self.source_mla
        if (
            not hasattr(source_mla, "W_UK_T")
            and not getattr(source_mla, "_tpu_mla_weights_processed", False)
            and hasattr(source_mla, "kv_b_proj")
        ):
            source_mla.process_weights_after_loading()
        self.W_UK_T = source_mla.W_UK_T
        self.W_UV = source_mla.W_UV
        for attr in (
            "W_UK_T_scale",
            "W_UV_scale",
            "_q_scale",
            "_q_scale_float",
            "_k_scale",
            "_k_scale_float",
            "_v_scale",
            "_v_scale_float",
        ):
            if hasattr(source_mla, attr):
                setattr(self, attr, getattr(source_mla, attr))
        self._pp4_window_prior_op, self._pp4_window_lse_op = _build_window_compact_ops(
            self,
            window_size=int(self.loop_swa_window or 128),
            allow_compact_window=self._pp4_allow_compact_window,
        )
        self._pp4_prefix_read_lse_op = _build_prefix_read_lse_op(self)
        self._tpu_mla_weights_processed = True

    def forward(
        self,
        q: tuple[torch.Tensor, torch.Tensor],
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        output: torch.Tensor | None = None,
        *,
        gkv_slot: GkvSlotHandle | None = None,
        **kwargs,
    ) -> torch.Tensor:
        attn_metadata, _, kv_cache, _ = get_attention_context(self.layer_name)
        if isinstance(kv_cache, torch.Tensor) and kv_cache.numel() == 0:
            return empty_cache_probe_output(self, q[0], output)

        source_metadata, _, source_kv_cache, _ = get_attention_context(
            cast(str, self.loop_source_layer_name)
        )
        q_nope, q_pe = q
        input_dtype = q_nope.dtype
        attn_heads = q_nope.shape[-2]
        ql_nope = project_q_nope(self, q_nope)
        ql_nope_flat = ql_nope.view(-1, attn_heads, self.kv_lora_rank)
        q_pe_flat = q_pe.view(-1, attn_heads, self.qk_rope_head_dim)
        impl = cast(PallasMLAttentionBackendImpl, self.impl)
        kv_c_normed_flat, k_pe_flat = impl._quantized_kv_latents(
            self, kv_c_normed, k_pe
        )
        if self._pp4_window_prior_op is None or self._pp4_window_lse_op is None:
            self._pp4_window_prior_op, self._pp4_window_lse_op = (
                _build_window_compact_ops(
                    self,
                    window_size=int(self.loop_swa_window or 128),
                    allow_compact_window=self._pp4_allow_compact_window,
                )
            )

        assert isinstance(kv_cache, (tuple, list)) and len(kv_cache) == 1
        (unified_win_cache,) = kv_cache

        if gkv_slot is not None:
            prefix_slot_op = self._pp4_prefix_slot_ops.get(gkv_slot.num_chunks)
            if prefix_slot_op is None:
                prefix_slot_op = _build_prefix_slot_op(
                    self,
                    num_slot_chunks=gkv_slot.num_chunks,
                    layer_idx=self._pp4_slot_layer_idx,
                    chunk_cap=gkv_slot.chunk_cap,
                )
                self._pp4_prefix_slot_ops[gkv_slot.num_chunks] = prefix_slot_op
            prefix_out, prefix_lse = prefix_slot_op(
                ql_nope_flat,
                q_pe_flat,
                source_metadata.query_start_loc,
                source_metadata.request_distribution,
                *gkv_slot.nope_chunks,
                *gkv_slot.rope_chunks,
                gkv_slot.kv_lens,
            )
            new_u, outputs = self._pp4_window_prior_op(
                unified_win_cache,
                ql_nope_flat,
                q_pe_flat,
                kv_c_normed_flat,
                k_pe_flat,
                attn_metadata.seq_lens,
                attn_metadata.block_tables,
                attn_metadata.query_start_loc,
                attn_metadata.request_distribution,
                prefix_out,
                prefix_lse,
            )
            unified_win_cache.copy_(new_u)
            return project_out(self, outputs, input_dtype, output)

        # Fallback when slot GKV is inactive (e.g., non-8-aligned rows or
        # share_gather_kv=False): read Bank A directly + Bank B compact SWA.
        topk_indices = kwargs.get("topk_indices")
        assert topk_indices is not None
        if self._pp4_prefix_read_lse_op is None:
            self._pp4_prefix_read_lse_op = _build_prefix_read_lse_op(self)
        shared_bank = (
            isinstance(source_kv_cache, (tuple, list))
            and len(source_kv_cache) == 1
            and unified_win_cache is source_kv_cache[0]
        )
        if shared_bank:
            new_u, window_out, window_lse = self._pp4_window_lse_op(
                unified_win_cache,
                ql_nope_flat,
                q_pe_flat,
                kv_c_normed_flat,
                k_pe_flat,
                attn_metadata.seq_lens,
                attn_metadata.block_tables,
                attn_metadata.query_start_loc,
                attn_metadata.request_distribution,
            )
            unified_win_cache.copy_(new_u)
            prefix_out, prefix_lse = self._pp4_prefix_read_lse_op(
                source_kv_cache,
                ql_nope_flat,
                q_pe_flat,
                topk_indices,
                source_metadata.seq_lens,
                source_metadata.block_tables,
                source_metadata.query_start_loc,
                source_metadata.request_distribution,
            )
            outputs, _ = merge_attn_lse_pair(
                prefix_out, prefix_lse, window_out, window_lse
            )
        else:
            prefix_out, prefix_lse = self._pp4_prefix_read_lse_op(
                source_kv_cache,
                ql_nope_flat,
                q_pe_flat,
                topk_indices,
                source_metadata.seq_lens,
                source_metadata.block_tables,
                source_metadata.query_start_loc,
                source_metadata.request_distribution,
            )
            new_u, outputs = self._pp4_window_prior_op(
                unified_win_cache,
                ql_nope_flat,
                q_pe_flat,
                kv_c_normed_flat,
                k_pe_flat,
                attn_metadata.seq_lens,
                attn_metadata.block_tables,
                attn_metadata.query_start_loc,
                attn_metadata.request_distribution,
                prefix_out,
                prefix_lse,
            )
            unified_win_cache.copy_(new_u)
        return project_out(self, outputs, input_dtype, output)


def _project_and_split_q(
    wrapper: Any,
    q_c: torch.Tensor | None,
    hidden_states: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Run q_a_layernorm + q_b_proj (or q_proj) and split into (q_nope, q_pe)."""
    if q_c is not None:
        q_c = wrapper.q_a_layernorm(q_c)
        q = wrapper.q_b_proj(q_c)[0]
    else:
        q = wrapper.q_proj(hidden_states)[0]
    q = q.view(-1, wrapper.num_heads * wrapper.dcp_group_size, wrapper.qk_head_dim)
    q_nope, q_pe = q.split([wrapper.qk_nope_head_dim, wrapper.qk_rope_head_dim], dim=-1)
    return q_c, q_nope, q_pe


def _finalize_mla_output(
    wrapper: Any,
    attn_out: torch.Tensor,
    hidden_states: torch.Tensor,
    output_gate: torch.Tensor | None,
) -> torch.Tensor:
    if output_gate is not None:
        attn_out *= output_gate.sigmoid()
    elif wrapper.g_proj is not None:
        attn_out *= wrapper.g_proj(hidden_states)[0].sigmoid()
    return wrapper.o_proj(attn_out)[0]


def forward_pp4_mla_wrapper(
    wrapper: Any,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    *,
    gkv_slot: GkvSlotHandle | None = None,
) -> torch.Tensor:
    """Run ``VllmTPUMultiHeadLatentAttentionWrapper`` with explicit ``gkv_slot``."""
    q_c, kv_lora, output_gate = wrapper._project_qkv_a(hidden_states)

    # Shared-Indexer Cycle-0 early Chunk-0 SC gather:
    # topk_indices is already available at layer entry, so write this layer's
    # KV cache first (preserving strict KV-write causality), launch Chunk-0
    # SparseCore gather immediately into GKV slot 0, and overlap it with
    # q_a_layernorm -> q_b_proj -> q_pe RoPE before W_UK_T transposes.
    mla_attn = wrapper.mla_attn
    if (
        gkv_slot is not None
        and isinstance(mla_attn, PrefillPP4Cycle0MLAAttention)
        and wrapper.is_sparse
        and (wrapper.indexer is None or wrapper.skip_topk)
        and q_c is not None
        and kv_lora.dtype == torch.bfloat16
    ):
        attn_metadata, _, kv_cache, _ = get_attention_context(mla_attn.layer_name)
        is_unified_kv = (
            isinstance(kv_cache, (tuple, list))
            and len(kv_cache) == 1
            and len(mla_attn.mla_kv_spec) == 1
            and mla_attn.mla_kv_spec[0].cache_type is KVCacheType.UNIFIED
        )
        rotary_emb = wrapper.rotary_emb
        rotary_params = (
            extract_rotary_cos_sin(rotary_emb, positions, kv_lora)
            if rotary_emb is not None
            else None
        )
        if is_unified_kv and (rotary_emb is None or rotary_params is not None):
            kv_c_normed, k_pe = wrapper._split_kv_lora(kv_lora)
            k_pe = k_pe.unsqueeze(1)
            if rotary_params is not None and rotary_emb is not None:
                cos, sin, is_neox = rotary_params
                k_pe_dtype = k_pe.dtype
                k_pe = rotate_fp32(
                    k_pe,
                    cos,
                    sin,
                    num_tokens=k_pe.shape[0],
                    head_size=rotary_emb.head_size,
                    rotary_dim=rotary_emb.rotary_dim,
                    is_neox_style=is_neox,
                ).to(dtype=k_pe_dtype)
            topk_index = wrapper.topk_indices_buffer
            assert topk_index is not None
            topk_indices = topk_index[: hidden_states.shape[0]]
            c0_nope, c0_rope, kv_lens, phys_idx = mla_attn.prepare_chunk0(
                kv_cache[0],
                kv_c_normed,
                k_pe,
                topk_indices,
                attn_metadata,
                gkv_slot,
            )
            _, q_nope, q_pe = _project_and_split_q(wrapper, q_c, hidden_states)
            if rotary_params is not None and rotary_emb is not None:
                cos, sin, is_neox = rotary_params
                q_pe_dtype = q_pe.dtype
                q_pe = rotate_fp32(
                    q_pe,
                    cos,
                    sin,
                    num_tokens=q_pe.shape[0],
                    head_size=rotary_emb.head_size,
                    rotary_dim=rotary_emb.rotary_dim,
                    is_neox_style=is_neox,
                ).to(dtype=q_pe_dtype)
            # Anchor Chunk-0 SC gather completion alongside q_b_proj + q_pe RoPE
            # so XLA schedules it ahead of W_UK_T's SparseCore data formatting.
            q_nope, q_pe, c0_nope, c0_rope = _C0_BARRIER_OP(
                q_nope, q_pe, c0_nope, c0_rope
            )
            attn_out = mla_attn.attend_from_chunk0(
                kv_cache[0],
                (q_nope, q_pe),
                c0_nope,
                c0_rope,
                kv_lens,
                phys_idx,
                attn_metadata,
                gkv_slot,
            )
            return _finalize_mla_output(wrapper, attn_out, hidden_states, output_gate)

    q_c, q_nope, q_pe = _project_and_split_q(wrapper, q_c, hidden_states)
    kv_c_normed, k_pe = wrapper._split_kv_lora(kv_lora)
    k_pe = k_pe.unsqueeze(1)

    if wrapper.rotary_emb is not None:
        q_pe_dtype = q_pe.dtype
        k_pe_dtype = k_pe.dtype
        q_pe, k_pe = wrapper.rotary_emb(positions, q_pe, k_pe)
        q_pe = q_pe.to(dtype=q_pe_dtype)
        k_pe = k_pe.to(dtype=k_pe_dtype)

    topk_indices = None
    if wrapper.is_sparse:
        if wrapper.indexer is not None and not wrapper.skip_topk:
            topk_index = wrapper.indexer(
                hidden_states, q_c, positions, wrapper.indexer_rope_emb
            )
        else:
            topk_index = wrapper.topk_indices_buffer
        assert topk_index is not None
        topk_indices = topk_index[: hidden_states.shape[0]]

    attn_out = wrapper.mla_attn(
        (q_nope, q_pe),
        kv_c_normed,
        k_pe,
        output_shape=(q_nope.shape[0], wrapper.num_heads * wrapper.v_head_dim),
        topk_indices=topk_indices,
        q_dcp_replicated=None,
        gkv_slot=gkv_slot,
    )
    return _finalize_mla_output(wrapper, attn_out, hidden_states, output_gate)
