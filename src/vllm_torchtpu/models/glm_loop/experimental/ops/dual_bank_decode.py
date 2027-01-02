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
"""Pure stateless JAX ops for GLM-Loop Decode ephemeral GKV and Dual-Bank Decode.

Provenance: extracted from ``src/vllm_torchtpu/layers/core/attention_interface.py``
(commit ``98c1cb1732``). Zero environment reads, zero ``nn.Module`` state.
"""

from __future__ import annotations

import functools
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental import shard_map
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

import vllm_torchtpu.kernels.mla.sparse.dual_bank_decode as sparse_mla_dual_bank_decode
import vllm_torchtpu.kernels.mla.sparse.tuned_block_sizes as sparse_mla_tuning
from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME
from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.kv_cache_utils import KVCacheType, SparseMLAKVCacheSpec
from vllm_torchtpu.kernels.mla.sparse import (
    kernel as sparse_mla_kernel,
)
from vllm_torchtpu.kernels.mla.sparse import (
    native_sc_gather,
)
from vllm_torchtpu.kernels.mla.sparse.kernel import (
    sparse_ragged_paged_attention as sparse_mla_ragged_paged_attention,
)
from vllm_torchtpu.kernels.quantized_matmul.util import xla_prequantized_matmul
from vllm_torchtpu.layers.core.attention_interface import (
    _matches_glm52_mla_bucket,
    _sparse_mla_gather_kwargs,
    sparse_mla_cache_partition_spec,
    sparse_mla_write_unified_kv_shard,
)
from vllm_torchtpu.models.glm_loop.experimental.ops.gkv_slots import GATHERED_KV_SLOTS
from vllm_torchtpu.utils import local_device_kind

_DECODE_DCP2_TUNED_BUCKETS = (32, 48)


def _matches_decode_dcp2_shape(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    topk: int,
) -> bool:
    """Shared shape/hardware guard for GLM-5.4 DCP=2 tuned Decode buckets."""
    tokens = int(ql_nope.shape[0])
    return (
        tokens in _DECODE_DCP2_TUNED_BUCKETS
        and topk == 2048
        and ql_nope.shape == (tokens, 64, 512)
        and q_pe.shape == (tokens, 64, 64)
        and ql_nope.dtype == q_pe.dtype == jnp.bfloat16
        and sparse_mla_kernel.supports_split_q(ql_nope, q_pe)
        and native_sc_gather.supports_quarter_batches(tokens)
    )


def _matches_decode_dcp2_bucket(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    topk_indices: jax.Array,
) -> bool:
    """Match GLM-5.4 DCP=2 Decode buckets (T in {32, 48}) eligible for
    quarter-batch live-row SC gather and fast-row bz=8 split-Q MLA."""
    tokens = int(ql_nope.shape[0])
    return (
        topk_indices.ndim == 2
        and topk_indices.shape[0] == tokens
        and _matches_decode_dcp2_shape(ql_nope, q_pe, int(topk_indices.shape[1]))
        and _matches_glm52_mla_bucket(ql_nope, q_pe, topk_indices, tokens=tokens)
    )


def _chunk_kwargs_from_override(chunk_tokens_override: int | None) -> dict[str, int]:
    """Build sparse MLA chunk-size kwargs strictly from the caller override."""
    if chunk_tokens_override is None:
        return {}
    chunk = int(chunk_tokens_override)
    batch = sparse_mla_kernel.DEFAULT_ATTENTION_KERNEL_BATCH_SIZE
    if chunk % batch:
        raise ValueError(
            f"chunk_tokens_override={chunk} must be a multiple of the "
            f"sparse MLA attention kernel batch size ({batch})."
        )
    return {"gather_and_attention_chunk_size": chunk}


def _resolve_split_q(ql_nope: jax.Array, q_pe: jax.Array, split_q: bool | None) -> bool:
    """Resolve split-Q strictly from caller flag and tensor alignment."""
    return bool(split_q) and sparse_mla_kernel.supports_split_q(ql_nope, q_pe)


def pack_gathered_kv_slots(
    nope_chunks: tuple[jax.Array, ...],
    rope_chunks: tuple[jax.Array, ...],
    num_tokens: int,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
    """Pack gathered NOPE/ROPE chunks into 8 fixed-rank ``[num_tokens, ...]`` slots."""
    topk = nope_chunks[0].shape[1]
    rope_rows = rope_chunks[0].shape[1]
    if (
        num_tokens % GATHERED_KV_SLOTS != 0
        or topk % GATHERED_KV_SLOTS != 0
        or rope_rows % GATHERED_KV_SLOTS != 0
    ):
        raise ValueError(
            f"Gathered-KV slot packing requires num_tokens ({num_tokens}), "
            f"topk ({topk}) and rope_rows ({rope_rows}) divisible by "
            f"{GATHERED_KV_SLOTS}"
        )
    step = num_tokens // GATHERED_KV_SLOTS
    if len(nope_chunks) == GATHERED_KV_SLOTS and all(
        c.shape[0] == step for c in nope_chunks
    ):
        return (
            tuple(
                c.reshape(num_tokens, topk // GATHERED_KV_SLOTS, 128)
                for c in nope_chunks
            ),
            tuple(
                c.reshape(num_tokens, rope_rows // GATHERED_KV_SLOTS, 128)
                for c in rope_chunks
            ),
        )
    full_nope = (
        nope_chunks[0]
        if len(nope_chunks) == 1
        else jnp.concatenate(nope_chunks, axis=0)
    )
    full_rope = (
        rope_chunks[0]
        if len(rope_chunks) == 1
        else jnp.concatenate(rope_chunks, axis=0)
    )
    return (
        tuple(
            full_nope[i * step : (i + 1) * step].reshape(
                num_tokens, topk // GATHERED_KV_SLOTS, 128
            )
            for i in range(GATHERED_KV_SLOTS)
        ),
        tuple(
            full_rope[i * step : (i + 1) * step].reshape(
                num_tokens, rope_rows // GATHERED_KV_SLOTS, 128
            )
            for i in range(GATHERED_KV_SLOTS)
        ),
    )


def unpack_gathered_kv_slots(
    nope_slots: tuple[jax.Array, ...],
    rope_slots: tuple[jax.Array, ...],
    chunk_size: int,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
    """Unpack 8 ``[num_tokens, ...]`` slots back into per-chunk NOPE/ROPE buffers."""
    if len(nope_slots) != GATHERED_KV_SLOTS or len(rope_slots) != GATHERED_KV_SLOTS:
        raise ValueError(
            f"Expected {GATHERED_KV_SLOTS} nope/rope slots, got "
            f"{len(nope_slots)} and {len(rope_slots)}"
        )
    num_tokens = nope_slots[0].shape[0]
    topk = nope_slots[0].shape[1] * GATHERED_KV_SLOTS
    rope_rows = rope_slots[0].shape[1] * GATHERED_KV_SLOTS
    num_chunks = (num_tokens + chunk_size - 1) // chunk_size
    if num_chunks == GATHERED_KV_SLOTS and num_tokens == GATHERED_KV_SLOTS * chunk_size:
        return (
            tuple(s.reshape(chunk_size, topk, 128) for s in nope_slots),
            tuple(s.reshape(chunk_size, rope_rows, 128) for s in rope_slots),
        )
    step = num_tokens // GATHERED_KV_SLOTS
    full_nope = jnp.concatenate(
        [s.reshape(step, topk, 128) for s in nope_slots], axis=0
    )
    full_rope = jnp.concatenate(
        [s.reshape(step, rope_rows, 128) for s in rope_slots], axis=0
    )
    if num_chunks == 1:
        return (full_nope,), (full_rope,)
    return (
        tuple(
            full_nope[i * chunk_size : min((i + 1) * chunk_size, num_tokens)]
            for i in range(num_chunks)
        ),
        tuple(
            full_rope[i * chunk_size : min((i + 1) * chunk_size, num_tokens)]
            for i in range(num_chunks)
        ),
    )


def sparse_mla_export_gathered_unified(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    kv_cache: jax.Array,
    topk_indices: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    mesh: Mesh,
    spec: SparseMLAKVCacheSpec,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    *,
    sparsecore_gather_ring: bool = True,
    tune_glm52: bool = False,
    chunk_tokens_override: int | None = None,
    split_q: bool | None = None,
) -> tuple[
    jax.Array,
    jax.Array,
    tuple[jax.Array, ...],
    tuple[jax.Array, ...],
    jax.Array,
]:
    """Cycle-0 DCP=1 unified sparse MLA exporting 8-slot packed gathered KV."""
    assert spec.cache_type is KVCacheType.UNIFIED
    lkv_dim, rope_dim = ql_nope.shape[-1], q_pe.shape[-1]
    word_bytes = kv_cache_utils.WORD_BYTES
    lane_bytes = kv_cache_utils.TILE_LANE_BYTES
    assert lkv_dim == word_bytes * lane_bytes and rope_dim * 2 == lane_bytes, (
        "unified sparse MLA requires fp8 nope=512 and rope=64, "
        f"got {lkv_dim}+{rope_dim}"
    )

    cache_spec = sparse_mla_cache_partition_spec()
    in_specs: tuple[Any, ...] = (
        P(None, None, None),
        P(None, None, None),
        P(None, None),
        P(None, None),
        cache_spec,
        P(None),
        P(None),
        P(None),
        P(None),
        P(None),
    )
    out_specs: tuple[Any, ...] = (
        P(None, None, None),
        cache_spec,
        *([P(None, None, None)] * GATHERED_KV_SLOTS),
        *([P(None, None, None)] * GATHERED_KV_SLOTS),
        P(None),
    )
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    cache_layout = sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT
    chunk_kwargs: dict[str, Any] = {
        **_chunk_kwargs_from_override(chunk_tokens_override),
        **_sparse_mla_gather_kwargs(sparsecore_gather_ring),
    }
    use_split_q = _resolve_split_q(ql_nope, q_pe, split_q)
    if (
        tune_glm52
        and sparsecore_gather_ring
        and chunk_tokens_override is None
        and sparse_mla_kernel.supports_split_q(ql_nope, q_pe)
    ):
        blocks = sparse_mla_tuning.unified_prefill_blocks(
            ql_nope, q_pe, topk_indices.shape
        )
        if blocks:
            chunk_kwargs.update(blocks)
            use_split_q = True
    effective_sm_scale = sm_scale or 1.0

    def _local(q_n, q_r, k_c, k_r, c, topk_idx, s_len, b_tab, q_loc, r_dist):
        updated_cache = sparse_mla_write_unified_kv_shard(
            c, k_c, k_r, s_len, b_tab, q_loc, spec=spec
        )
        raw_kv_lens = jnp.sum(topk_idx >= 0, axis=-1).astype(jnp.int32)
        if use_split_q:
            q, split_kwargs = q_n, {"q_pe": q_r}
        else:
            q, split_kwargs = jnp.concatenate([q_n, q_r], axis=-1), {}
        output, nope_chunks, rope_chunks = cast(
            tuple[jax.Array, tuple[jax.Array, ...], tuple[jax.Array, ...]],
            sparse_mla_ragged_paged_attention(
                q,
                updated_cache,
                None,
                topk_idx,
                b_tab,
                q_loc,
                r_dist,
                sm_scale=effective_sm_scale,
                k_scale=dequant_scale,
                return_lse=False,
                cache_layout=cache_layout,
                return_gathered_kv=True,
                **chunk_kwargs,
                **split_kwargs,
            ),
        )
        nope_slots, rope_slots = pack_gathered_kv_slots(
            nope_chunks, rope_chunks, q_n.shape[0]
        )
        return (
            output[..., :lkv_dim],
            updated_cache,
            *nope_slots,
            *rope_slots,
            raw_kv_lens,
        )

    results = jax.jit(
        shard_map.shard_map(
            _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False
        )
    )(
        ql_nope,
        q_pe,
        kv_c_normed,
        k_pe,
        kv_cache,
        topk_indices,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
    )
    output = results[0]
    new_kv_cache = results[1]
    nope_slots = tuple(results[2 : 2 + GATHERED_KV_SLOTS])
    rope_slots = tuple(results[2 + GATHERED_KV_SLOTS : 2 + 2 * GATHERED_KV_SLOTS])
    raw_kv_lens = results[-1]
    return new_kv_cache, output, nope_slots, rope_slots, raw_kv_lens


def _sparse_mla_dcp_unified_impl(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    kv_cache: jax.Array,
    local_topk_indices: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    mesh: Mesh,
    spec: SparseMLAKVCacheSpec,
    sm_scale: float | None,
    k_scale: float | None,
    *,
    fn_name: str,
    dcp_size: int,
    interleave_size: int,
    dcp_axis_name: str,
    sparsecore_gather_ring: bool,
    tune_glm52: bool,
    export_gathered_kv: bool,
    has_topk_cap: bool,
    topk_cap: int | None,
    topk_cap_chunk: int | None,
    chunk_tokens_override: int | None,
    split_q: bool | None,
) -> tuple[jax.Array, ...]:
    """Shared DCP>1 unified sparse MLA implementation for Prelude/Coda and Cycle-0."""
    assert spec.cache_type is KVCacheType.UNIFIED
    if dcp_size <= 1:
        raise ValueError(f"{fn_name} requires dcp_size > 1, got {dcp_size}")
    if dcp_axis_name not in mesh.axis_names or mesh.shape[dcp_axis_name] != dcp_size:
        raise ValueError(
            f"dcp_size={dcp_size} does not match mesh axis {dcp_axis_name!r} "
            f"in {mesh.shape}"
        )
    num_tokens = ql_nope.shape[0]
    if local_topk_indices.shape[0] != dcp_size * num_tokens:
        raise ValueError(
            f"expected {dcp_size * num_tokens} local_topk_indices rows, got "
            f"{local_topk_indices.shape[0]}"
        )

    replicated_3d = P(None, None, None)
    cache_spec = sparse_mla_cache_partition_spec(dcp_size, dcp_axis_name)
    in_specs = (
        replicated_3d,
        replicated_3d,
        P(None, None),
        P(None, None),
        cache_spec,
        P(dcp_axis_name, None),
        P(None),
        P(None),
        P(None),
        P(None),
    )
    out_specs: tuple[Any, ...] = (
        cache_spec,
        P(dcp_axis_name, None, None),
        P(dcp_axis_name, None),
    )
    if export_gathered_kv:
        out_specs = (
            *out_specs,
            P(dcp_axis_name, None, None),
            P(dcp_axis_name, None, None),
            P(dcp_axis_name),
        )

    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    cache_layout = sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT
    use_split_q = _resolve_split_q(ql_nope, q_pe, split_q)
    gather_kwargs = _sparse_mla_gather_kwargs(sparsecore_gather_ring)
    default_chunk_kwargs = _chunk_kwargs_from_override(chunk_tokens_override)
    effective_sm_scale = sm_scale or 1.0

    def _local(q_n, q_r, k_c, k_r, c, topk_idx, s_len, b_tab, q_loc, r_dist):
        updated_cache = sparse_mla_write_unified_kv_shard(
            c,
            k_c,
            k_r,
            s_len,
            b_tab,
            q_loc,
            spec=spec,
            dcp_size=dcp_size,
            interleave_size=interleave_size,
            dcp_axis_name=dcp_axis_name,
        )
        raw_kv_lens = (
            jnp.sum(topk_idx >= 0, axis=-1).astype(jnp.int32)
            if export_gathered_kv
            else None
        )
        owns = jnp.any(topk_idx >= 0, axis=-1)
        topk_idx = topk_idx.at[:, 0].set(jnp.where(owns, topk_idx[:, 0], jnp.int32(0)))
        tune_decode = (
            tune_glm52
            and sparsecore_gather_ring
            and not has_topk_cap
            and chunk_tokens_override is None
            and dcp_size == 2
            and interleave_size == 4
            and _matches_decode_dcp2_bucket(q_n, q_r, topk_idx)
        )
        if use_split_q or tune_decode:
            q, split_kwargs = q_n, {"q_pe": q_r, "lse_lane_dense": True}
        else:
            q, split_kwargs = jnp.concatenate([q_n, q_r], axis=-1), {}
        eff_topk_cap = (
            topk_cap
            if (not export_gathered_kv and topk_cap and topk_idx.shape[-1] > topk_cap)
            else None
        )
        if tune_decode:
            chunk_kwargs: dict[str, Any] = {"attention_kernel_batch_size": 8}
        elif eff_topk_cap and topk_cap_chunk is not None:
            chunk_kwargs = {"gather_and_attention_chunk_size": int(topk_cap_chunk)}
        else:
            chunk_kwargs = default_chunk_kwargs
        local_block_tables = jnp.mod(b_tab, jnp.int32(spec.num_pages))
        if export_gathered_kv:
            assert raw_kv_lens is not None
            output, lse, nope_chunks, rope_chunks = cast(
                tuple[
                    jax.Array,
                    jax.Array,
                    tuple[jax.Array, ...],
                    tuple[jax.Array, ...],
                ],
                sparse_mla_kernel.sparse_ragged_paged_attention(
                    q,
                    updated_cache,
                    None,
                    topk_idx,
                    local_block_tables,
                    q_loc,
                    r_dist,
                    sm_scale=effective_sm_scale,
                    k_scale=dequant_scale,
                    return_lse=True,
                    cache_layout=cache_layout,
                    topk_cap=None,
                    use_live_rows=tune_decode,
                    return_gathered_kv=True,
                    **chunk_kwargs,
                    **gather_kwargs,
                    **split_kwargs,
                ),
            )
            gathered_nope = (
                nope_chunks[0]
                if len(nope_chunks) == 1
                else jnp.concatenate(nope_chunks, axis=0)
            )
            gathered_rope = (
                rope_chunks[0]
                if len(rope_chunks) == 1
                else jnp.concatenate(rope_chunks, axis=0)
            )
            lse = jnp.where(owns[:, None], lse, -jnp.inf)
            return (
                updated_cache,
                output[..., : q_n.shape[-1]],
                lse,
                gathered_nope,
                gathered_rope,
                raw_kv_lens,
            )

        output, lse = cast(
            tuple[jax.Array, jax.Array],
            sparse_mla_kernel.sparse_ragged_paged_attention(
                q,
                updated_cache,
                None,
                topk_idx,
                local_block_tables,
                q_loc,
                r_dist,
                sm_scale=effective_sm_scale,
                k_scale=dequant_scale,
                return_lse=True,
                cache_layout=cache_layout,
                topk_cap=eff_topk_cap,
                use_live_rows=tune_decode,
                **chunk_kwargs,
                **gather_kwargs,
                **split_kwargs,
            ),
        )
        lse = jnp.where(owns[:, None], lse, -jnp.inf)
        return (updated_cache, output[..., : q_n.shape[-1]], lse)

    return jax.jit(
        shard_map.shard_map(
            _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False
        )
    )(
        ql_nope,
        q_pe,
        kv_c_normed,
        k_pe,
        kv_cache,
        local_topk_indices,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
    )


def sparse_mla_dcp_export_gathered_unified(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    kv_cache: jax.Array,
    local_topk_indices: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    mesh: Mesh,
    spec: SparseMLAKVCacheSpec,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    *,
    dcp_size: int,
    interleave_size: int,
    dcp_axis_name: str = DCP_AXIS_NAME,
    sparsecore_gather_ring: bool = True,
    tune_glm52: bool = False,
    has_topk_cap: bool = False,
    chunk_tokens_override: int | None = None,
    split_q: bool | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Cycle-0 DCP>1 unified sparse MLA exporting rank-local gathered KV."""
    return cast(
        tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        _sparse_mla_dcp_unified_impl(
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            kv_cache,
            local_topk_indices,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            mesh,
            spec,
            sm_scale,
            k_scale,
            fn_name="sparse_mla_dcp_export_gathered_unified",
            dcp_size=dcp_size,
            interleave_size=interleave_size,
            dcp_axis_name=dcp_axis_name,
            sparsecore_gather_ring=sparsecore_gather_ring,
            tune_glm52=tune_glm52,
            export_gathered_kv=True,
            has_topk_cap=has_topk_cap,
            topk_cap=None,
            topk_cap_chunk=None,
            chunk_tokens_override=chunk_tokens_override,
            split_q=split_q,
        ),
    )


def sparse_mla_dcp_standard_unified(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    kv_cache: jax.Array,
    local_topk_indices: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    mesh: Mesh,
    spec: SparseMLAKVCacheSpec,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    *,
    dcp_size: int,
    interleave_size: int,
    dcp_axis_name: str = DCP_AXIS_NAME,
    sparsecore_gather_ring: bool = True,
    tune_glm52: bool = False,
    topk_cap: int | None = None,
    topk_cap_chunk: int | None = None,
    chunk_tokens_override: int | None = None,
    split_q: bool | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Prelude/Coda DCP>1 unified sparse MLA with T in {32, 48} decode tuning."""
    return cast(
        tuple[jax.Array, jax.Array, jax.Array],
        _sparse_mla_dcp_unified_impl(
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            kv_cache,
            local_topk_indices,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            mesh,
            spec,
            sm_scale,
            k_scale,
            fn_name="sparse_mla_dcp_standard_unified",
            dcp_size=dcp_size,
            interleave_size=interleave_size,
            dcp_axis_name=dcp_axis_name,
            sparsecore_gather_ring=sparsecore_gather_ring,
            tune_glm52=tune_glm52,
            export_gathered_kv=False,
            has_topk_cap=bool(topk_cap),
            topk_cap=topk_cap,
            topk_cap_chunk=topk_cap_chunk,
            chunk_tokens_override=chunk_tokens_override,
            split_q=split_q,
        ),
    )


def sparse_mla_from_gathered_kv(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    gathered_nope_slots: tuple[jax.Array, ...] | jax.Array,
    gathered_rope_slots: tuple[jax.Array, ...] | jax.Array,
    raw_kv_lens: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    mesh: Mesh,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    *,
    sparsecore_gather_ring: bool = True,
    tune_glm52: bool = False,
    preserve_q: bool = False,
    chunk_tokens_override: int | None = None,
    split_q: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Cycle-1 DCP=1 Bank A sparse MLA consuming Cycle-0's ephemeral gathered KV."""
    lkv_dim, rope_dim = ql_nope.shape[-1], q_pe.shape[-1]
    word_bytes = kv_cache_utils.WORD_BYTES
    lane_bytes = kv_cache_utils.TILE_LANE_BYTES
    assert lkv_dim == word_bytes * lane_bytes and rope_dim * 2 == lane_bytes, (
        "unified sparse MLA requires fp8 nope=512 and rope=64, "
        f"got {lkv_dim}+{rope_dim}"
    )
    slot_mode = isinstance(gathered_nope_slots, tuple)
    if slot_mode:
        assert isinstance(gathered_rope_slots, tuple)
        if (
            len(gathered_nope_slots) != GATHERED_KV_SLOTS
            or len(gathered_rope_slots) != GATHERED_KV_SLOTS
        ):
            raise ValueError(
                f"Expected {GATHERED_KV_SLOTS} gathered NOPE/ROPE slots, got "
                f"{len(gathered_nope_slots)} and {len(gathered_rope_slots)}"
            )
        topk = gathered_nope_slots[0].shape[1] * GATHERED_KV_SLOTS
        g_in_specs: tuple[Any, ...] = (
            *([P(None, None, None)] * GATHERED_KV_SLOTS),
            *([P(None, None, None)] * GATHERED_KV_SLOTS),
        )
        g_args: tuple[Any, ...] = (*gathered_nope_slots, *gathered_rope_slots)
    else:
        assert not isinstance(gathered_rope_slots, tuple)
        topk = gathered_nope_slots.shape[1]
        g_in_specs = (P(None, None, None), P(None, None, None))
        g_args = (gathered_nope_slots, gathered_rope_slots)

    in_specs: tuple[Any, ...] = (
        P(None, None, None),
        P(None, None, None),
        P(None),
        P(None),
        P(None),
        *g_in_specs,
    )
    out_specs = (P(None, None, None), P(None, None))
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    cache_layout = sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT
    chunk_kwargs: dict[str, Any] = {
        **_chunk_kwargs_from_override(chunk_tokens_override),
        **_sparse_mla_gather_kwargs(sparsecore_gather_ring),
    }
    use_split_q = _resolve_split_q(ql_nope, q_pe, split_q)
    if (
        tune_glm52
        and sparsecore_gather_ring
        and chunk_tokens_override is None
        and sparse_mla_kernel.supports_split_q(ql_nope, q_pe)
    ):
        blocks = sparse_mla_tuning.unified_prefill_blocks(
            ql_nope, q_pe, (ql_nope.shape[0], topk)
        )
        if blocks:
            chunk_kwargs.update(blocks)
            use_split_q = True
    chunk_size = int(
        chunk_kwargs.get(
            "gather_and_attention_chunk_size",
            sparse_mla_kernel.DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE,
        )
    )
    effective_sm_scale = sm_scale or 1.0

    def _local(q_n, q_r, kv_lens_raw, q_loc, r_dist, *g_bufs):
        owns = kv_lens_raw > 0
        safe_kv_lens = jnp.where(owns, kv_lens_raw, jnp.int32(1))
        if use_split_q:
            q, split_kwargs = q_n, {"q_pe": q_r, "lse_lane_dense": True}
        else:
            q, split_kwargs = jnp.concatenate([q_n, q_r], axis=-1), {}
        if slot_mode:
            g_nope, g_rope = unpack_gathered_kv_slots(
                g_bufs[:GATHERED_KV_SLOTS],
                g_bufs[GATHERED_KV_SLOTS:],
                chunk_size=chunk_size,
            )
        else:
            g_nope, g_rope = g_bufs[0], g_bufs[1]
        output, lse = cast(
            tuple[jax.Array, jax.Array],
            sparse_mla_kernel.sparse_attention_from_gathered_kv(
                q,
                g_nope,
                g_rope,
                safe_kv_lens,
                q_loc,
                r_dist,
                sm_scale=effective_sm_scale,
                k_scale=dequant_scale,
                return_lse=True,
                cache_layout=cache_layout,
                preserve_q=preserve_q,
                **chunk_kwargs,
                **split_kwargs,
            ),
        )
        lse = jnp.where(owns[:, None], lse, -jnp.inf)
        return output[..., :lkv_dim], lse

    return jax.jit(
        shard_map.shard_map(
            _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False
        )
    )(
        ql_nope,
        q_pe,
        raw_kv_lens,
        query_start_loc,
        request_distribution,
        *g_args,
    )


def sparse_mla_dcp_from_gathered_kv(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    gathered_nope: jax.Array,
    gathered_rope: jax.Array,
    raw_kv_lens: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    mesh: Mesh,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    *,
    dcp_size: int,
    interleave_size: int,
    dcp_axis_name: str = DCP_AXIS_NAME,
    sparsecore_gather_ring: bool = True,
    tune_glm52: bool = False,
    has_topk_cap: bool = False,
    chunk_tokens_override: int | None = None,
    split_q: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """DCP Cycle-1 Bank A sparse MLA consuming Cycle-0's ephemeral gathered KV."""
    if dcp_size <= 1:
        raise ValueError(
            f"sparse_mla_dcp_from_gathered_kv requires dcp_size > 1, got {dcp_size}"
        )
    if dcp_axis_name not in mesh.axis_names or mesh.shape[dcp_axis_name] != dcp_size:
        raise ValueError(
            f"dcp_size={dcp_size} does not match mesh axis {dcp_axis_name!r} "
            f"in {mesh.shape}"
        )
    num_tokens = ql_nope.shape[0]
    if gathered_nope.shape[0] != dcp_size * num_tokens:
        raise ValueError(
            f"expected {dcp_size * num_tokens} sharded gathered_nope rows, "
            f"got {gathered_nope.shape[0]}"
        )
    replicated_3d = P(None, None, None)
    in_specs = (
        replicated_3d,
        replicated_3d,
        P(dcp_axis_name, None, None),
        P(dcp_axis_name, None, None),
        P(dcp_axis_name),
        P(None),
        P(None),
    )
    out_specs = (
        P(dcp_axis_name, None, None),
        P(dcp_axis_name, None),
    )
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    cache_layout = sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT
    use_split_q = _resolve_split_q(ql_nope, q_pe, split_q)
    gather_kwargs = _sparse_mla_gather_kwargs(sparsecore_gather_ring)
    default_chunk_kwargs = _chunk_kwargs_from_override(chunk_tokens_override)
    effective_sm_scale = sm_scale or 1.0

    def _local(q_n, q_r, g_nope, g_rope, kv_lens_raw, q_loc, r_dist):
        owns = kv_lens_raw > 0
        safe_kv_lens = jnp.where(owns, kv_lens_raw, jnp.int32(1))
        tune_decode = (
            tune_glm52
            and sparsecore_gather_ring
            and not has_topk_cap
            and chunk_tokens_override is None
            and dcp_size == 2
            and interleave_size == 4
            and g_nope.shape[0] == q_n.shape[0]
            and _matches_decode_dcp2_shape(q_n, q_r, int(g_nope.shape[1]))
        )
        if use_split_q or tune_decode:
            q, split_kwargs = q_n, {"q_pe": q_r, "lse_lane_dense": True}
        else:
            q, split_kwargs = jnp.concatenate([q_n, q_r], axis=-1), {}
        chunk_kwargs = (
            {"attention_kernel_batch_size": 8} if tune_decode else default_chunk_kwargs
        )
        output, lse = cast(
            tuple[jax.Array, jax.Array],
            sparse_mla_kernel.sparse_attention_from_gathered_kv(
                q,
                g_nope,
                g_rope,
                safe_kv_lens,
                q_loc,
                r_dist,
                sm_scale=effective_sm_scale,
                k_scale=dequant_scale,
                return_lse=True,
                cache_layout=cache_layout,
                use_live_rows=tune_decode,
                **chunk_kwargs,
                **gather_kwargs,
                **split_kwargs,
            ),
        )
        lse = jnp.where(owns[:, None], lse, -jnp.inf)
        return output[..., : q_n.shape[-1]], lse

    return jax.jit(
        shard_map.shard_map(
            _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False
        )
    )(
        ql_nope,
        q_pe,
        gathered_nope,
        gathered_rope,
        raw_kv_lens,
        query_start_loc,
        request_distribution,
    )


def sparse_mla_dual_bank_decode_from_gathered_kv(
    kv_cache: jax.Array,
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    gathered_nope: jax.Array | tuple[jax.Array, ...],
    gathered_rope: jax.Array | tuple[jax.Array, ...],
    raw_kv_lens: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    include_window: jax.Array,
    mesh: Mesh,
    spec: SparseMLAKVCacheSpec,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    *,
    window_size: int = 128,
    dcp_size: int = 1,
    use_fast_rows: bool = False,
    dcp_window_split: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fused single-kernel single-softmax Cycle-1 Decode Dual-Bank attention."""
    assert spec.cache_type is KVCacheType.UNIFIED
    slot_mode = isinstance(gathered_nope, tuple)
    if slot_mode:
        assert isinstance(gathered_rope, tuple)
        if (
            len(gathered_nope) != GATHERED_KV_SLOTS
            or len(gathered_rope) != GATHERED_KV_SLOTS
        ):
            raise ValueError(
                f"Expected {GATHERED_KV_SLOTS} gathered NOPE/ROPE slots, got "
                f"{len(gathered_nope)} and {len(gathered_rope)}"
            )
        g_in_specs: tuple[Any, ...] = (
            *([P(None, None, None)] * GATHERED_KV_SLOTS),
            *([P(None, None, None)] * GATHERED_KV_SLOTS),
        )
        g_args: tuple[Any, ...] = (*gathered_nope, *gathered_rope)
    else:
        assert not isinstance(gathered_rope, tuple)
        g_in_specs = (P(None, None, None), P(None, None, None))
        g_args = (gathered_nope, gathered_rope)

    in_specs: tuple[Any, ...] = (
        P(None),
        P(None, None, None),
        P(None, None, None),
        P(None, None),
        P(None, None),
        P(None),
        P(None),
        P(None),
        P(None),
        P(None),
        P(),
        *g_in_specs,
    )
    out_specs = (
        P(None),
        P(None, None, None),
        P(None, None),
    )
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    effective_sm_scale = sm_scale or 1.0
    num_tokens = int(ql_nope.shape[0])
    batch_size = 4 if num_tokens <= 16 else 8

    def _local(
        c,
        q_n,
        q_r,
        k_c,
        k_r,
        kv_lens_raw,
        s_len,
        b_tab,
        q_loc,
        r_dist,
        inc_win,
        *g_bufs,
    ):
        if slot_mode:
            nope_chunks, rope_chunks = unpack_gathered_kv_slots(
                g_bufs[:GATHERED_KV_SLOTS],
                g_bufs[GATHERED_KV_SLOTS:],
                chunk_size=num_tokens,
            )
            g_n, g_r = nope_chunks[0], rope_chunks[0]
        else:
            g_n, g_r = g_bufs[0], g_bufs[1]
        return sparse_mla_dual_bank_decode.sparse_mla_dual_bank_decode_step(
            c,
            q_n,
            q_r,
            k_c,
            k_r,
            g_n,
            g_r,
            kv_lens_raw,
            s_len,
            b_tab,
            q_loc,
            r_dist,
            inc_win,
            spec=spec,
            sm_scale=effective_sm_scale,
            k_scale=dequant_scale,
            window_size=window_size,
            attention_kernel_batch_size=batch_size,
            use_fast_rows=use_fast_rows,
            zero_padding_rows=(dcp_size == 1),
            dcp_window_split=bool(dcp_size == 2 and dcp_window_split),
        )

    return jax.jit(
        shard_map.shard_map(
            _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False
        )
    )(
        kv_cache,
        ql_nope,
        q_pe,
        kv_c_normed,
        k_pe,
        raw_kv_lens,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        include_window,
        *g_args,
    )


_HBM_FP8_MAX_TOKENS = 128
_HBM_FP8_N_ALIGN = 128
_HBM_FP8_NBUF = 2
_HBM_FP8_MAX_VMEM_BYTES = 16 * 1024 * 1024
_HBM_FP8_TUNED_DEVICE_KINDS = frozenset({"TPU7x"})
_HBM_FP8_NN = (((1,), (0,)), ((), ()))


@functools.cache
def _on_hbm_fp8_tuned_generation() -> bool:
    return local_device_kind() in _HBM_FP8_TUNED_DEVICE_KINDS


def _select_hbm_fp8_bk(m: int, k_dim: int, n_dim: int) -> int:
    """Choose contiguous K-tile extent fitting within ``_HBM_FP8_MAX_VMEM_BYTES``."""
    candidates = (512, 256) if m <= 64 else (256,)
    act_out_bytes = m * k_dim + m * n_dim * 6 + n_dim * 4
    for bk in candidates:
        if k_dim % bk != 0:
            continue
        wbuf_bytes = min(_HBM_FP8_NBUF, k_dim // bk) * bk * n_dim
        if act_out_bytes + wbuf_bytes <= _HBM_FP8_MAX_VMEM_BYTES:
            return bk
    return 0


def prequantized_fp8_matmul_hbm(
    x_q: jax.Array,
    x_scale: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
) -> jax.Array:
    """Bit-exact HBM-streaming FP8 matmul for hoisted Decode ``q_b_proj``.

    On Shared-Indexer Decode layers where ``fused_qkv_a_proj`` is pre-split,
    XLA Memory Space Assignment prefetches ``w_q_a`` (``12.0 MiB``) into VMEM
    right before ``q_b_proj`` (``16.0 MiB``), leaving ``q_b_proj`` in HBM where
    XLA's default HBM matmul stalls against the concurrent ``sc_native_sc_gather``
    (``~22 us``). Streaming contiguous K-major weight rows ``[bk, N]`` through a
    double-buffered DMA ring cuts ``q_b_proj`` to ``~10 us`` (~10.3 MiB VMEM)
    while staying bit-exact with ``xla_prequantized_matmul``.

    This is separate from ``kernels/quantized_matmul/fp8_skinny.py``, which
    targets ``M <= 16`` bf16 activations with online quantization; here ``x_q``
    is already pre-quantized FP8 and decode buckets reach ``M = 128``.

    Limited to ``_HBM_FP8_TUNED_DEVICE_KINDS`` (TPU v7x) where float32-accum
    ``fp8 x fp8`` matches ``xla_prequantized_matmul`` bit-for-bit; falls back
    to ``xla_prequantized_matmul`` on other generations, prefill buckets
    (``M > 128``), or unaligned shapes.
    """
    x_q_fp8 = jax.lax.bitcast_convert_type(x_q, jnp.float8_e4m3fn)
    m, k_dim = x_q_fp8.shape
    _, n_dim = w_q.shape
    bk = (
        _select_hbm_fp8_bk(m, k_dim, n_dim)
        if _on_hbm_fp8_tuned_generation()
        and w_q.dtype == jnp.float8_e4m3fn
        and 0 < m <= _HBM_FP8_MAX_TOKENS
        and m % 8 == 0
        and n_dim % _HBM_FP8_N_ALIGN == 0
        else 0
    )
    if bk == 0:
        return xla_prequantized_matmul(
            x_q_fp8, x_scale, w_q, w_scale, out_dtype=jnp.bfloat16
        )

    n_tiles = k_dim // bk
    eff_nbuf = min(_HBM_FP8_NBUF, n_tiles)
    w_scale_2d = jnp.expand_dims(w_scale, axis=0)

    def _kernel(x_ref, xs_ref, ws_ref, w_hbm, out_ref, wbuf, sem, acc_ref):
        def copy(j):
            return pltpu.make_async_copy(
                w_hbm.at[pl.ds(j * bk, bk), :],
                wbuf.at[j % eff_nbuf],
                sem.at[j % eff_nbuf],
            )

        for j in range(eff_nbuf):
            copy(j).start()
        for j in range(n_tiles):
            copy(j).wait()
            y = jax.lax.dot_general(
                x_ref[:, j * bk : (j + 1) * bk],
                wbuf[j % eff_nbuf],
                _HBM_FP8_NN,
                preferred_element_type=jnp.float32,
            )
            if j == 0:
                acc_ref[...] = y
            else:
                acc_ref[...] += y
            if j + eff_nbuf < n_tiles:
                copy(j + eff_nbuf).start()
        out_ref[...] = ((acc_ref[...] * xs_ref[...]) * ws_ref[...]).astype(jnp.bfloat16)

    with jax.named_scope("glm_loop_decode_fp8_hbm_matmul"):
        return pl.pallas_call(
            _kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(1,),
                in_specs=[
                    pl.BlockSpec((m, k_dim), lambda g: (0, 0)),
                    pl.BlockSpec((m, 1), lambda g: (0, 0)),
                    pl.BlockSpec((1, n_dim), lambda g: (0, 0)),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=pl.BlockSpec((m, n_dim), lambda g: (0, 0)),
                scratch_shapes=[
                    pltpu.VMEM((eff_nbuf, bk, n_dim), jnp.float8_e4m3fn),
                    pltpu.SemaphoreType.DMA((eff_nbuf,)),
                    pltpu.VMEM((m, n_dim), jnp.float32),
                ],
            ),
            out_shape=jax.ShapeDtypeStruct((m, n_dim), jnp.bfloat16),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
            name=f"glm_loop_decode_fp8_hbm_k{bk}_b{eff_nbuf}",
        )(x_q_fp8, x_scale, w_scale_2d, w_q)
