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
"""Pure stateless JAX ops for persistent gathered-KV ping-pong slots.

Provenance: extracted from ``src/vllm_torchtpu/layers/core/attention_interface.py``
(commit ``b9816568b5``). Zero environment reads, zero ``nn.Module`` state.
"""

from __future__ import annotations

from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.experimental import shard_map
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

import vllm_torchtpu.kernels.mla.sparse.tuned_block_sizes as sparse_mla_tuning
from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.kv_cache_utils import KVCacheType
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla_kernel
from vllm_torchtpu.kernels.mla.sparse.kernel import (
    sparse_ragged_paged_attention as sparse_mla_ragged_paged_attention,
)
from vllm_torchtpu.layers.core.attention_interface import (
    _resolve_sparse_mla_split_q,
    _sparse_mla_gather_kwargs,
    sparse_mla_chunk_kwargs,
    sparse_mla_write_unified_kv_shard,
)

GATHERED_KV_SLOTS = 8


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


def resolve_sparse_mla_slot_chunk_kwargs(
    ql_nope: jax.Array | Any,
    q_pe: jax.Array | Any,
    topk: int,
    *,
    num_slot_chunks: int,
    chunk_cap: int,
    sparsecore_gather_ring: bool = True,
    tune_glm52: bool = False,
) -> tuple[dict[str, Any], int, bool]:
    """Resolve consistent chunk kwargs, chunk count, and split-Q for slot ops."""
    num_tokens = int(ql_nope.shape[0])
    base_chunk_kwargs = sparse_mla_chunk_kwargs()
    has_explicit_chunk = "gather_and_attention_chunk_size" in base_chunk_kwargs
    chunk_kwargs: dict[str, Any] = {
        **base_chunk_kwargs,
        **_sparse_mla_gather_kwargs(sparsecore_gather_ring),
    }
    split_q = (
        _resolve_sparse_mla_split_q(ql_nope, q_pe)
        if isinstance(ql_nope, jax.Array)
        else False
    )
    if (
        tune_glm52
        and sparsecore_gather_ring
        and not has_explicit_chunk
        and isinstance(ql_nope, jax.Array)
        and isinstance(q_pe, jax.Array)
        and sparse_mla_kernel.supports_split_q(ql_nope, q_pe)
    ):
        blocks = sparse_mla_tuning.unified_prefill_blocks(
            ql_nope, q_pe, (num_tokens, topk)
        )
        if blocks:
            chunk_kwargs.update(blocks)
            split_q = True
    elif (
        tune_glm52
        and sparsecore_gather_ring
        and not has_explicit_chunk
        and num_tokens == 1024
        and int(ql_nope.shape[1]) == 64
        and int(ql_nope.shape[2]) == 512
        and int(q_pe.shape[2]) == 64
        and topk == 2048
    ):
        chunk_kwargs.update(
            {
                "gather_and_attention_chunk_size": 128,
                "attention_kernel_batch_size": 8,
            }
        )
        split_q = True
    chunk_size = int(
        chunk_kwargs.get(
            "gather_and_attention_chunk_size",
            sparse_mla_kernel.DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE,
        )
    )
    num_chunks = (num_tokens + chunk_size - 1) // chunk_size
    if num_chunks > num_slot_chunks or chunk_size > chunk_cap:
        chunk_size = min(chunk_cap, num_tokens)
        chunk_kwargs["gather_and_attention_chunk_size"] = chunk_size
        num_chunks = (num_tokens + chunk_size - 1) // chunk_size
    if num_chunks > num_slot_chunks:
        raise ValueError(
            f"Token count {num_tokens} needs {num_chunks} chunks of {chunk_size}, "
            f"exceeding persistent slot capacity {num_slot_chunks}x{chunk_cap}"
        )
    return chunk_kwargs, num_chunks, split_q


def sparse_mla_attention_unified_into_slot(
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
    slot_nope_bufs: tuple[jax.Array, ...],
    slot_rope_bufs: tuple[jax.Array, ...],
    slot_lens_buf: jax.Array,
    layer_idx: int,
    chunk_cap: int,
    mesh: Mesh,
    spec: kv_cache_utils.SparseMLAKVCacheSpec,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    *,
    sparsecore_gather_ring: bool = True,
    tune_glm52: bool = False,
) -> tuple[
    jax.Array,
    jax.Array,
    tuple[jax.Array, ...],
    tuple[jax.Array, ...],
    jax.Array,
]:
    """Cycle-0 unified sparse MLA writing gathered KV in place into a slot."""
    if spec.cache_type is not KVCacheType.UNIFIED:
        raise ValueError(
            "sparse_mla_attention_unified_into_slot requires KVCacheType.UNIFIED"
        )
    lkv_dim, rope_dim = ql_nope.shape[-1], q_pe.shape[-1]
    word_bytes = kv_cache_utils.WORD_BYTES
    lane_bytes = kv_cache_utils.TILE_LANE_BYTES
    assert lkv_dim == word_bytes * lane_bytes and rope_dim * 2 == lane_bytes, (
        "unified sparse MLA requires fp8 nope=512 and rope=64, "
        f"got {lkv_dim}+{rope_dim}"
    )
    num_slot_chunks = len(slot_nope_bufs)
    if len(slot_rope_bufs) != num_slot_chunks:
        raise ValueError("slot_nope_bufs and slot_rope_bufs length mismatch")
    topk = int(topk_indices.shape[-1])
    chunk_kwargs, num_chunks, split_q = resolve_sparse_mla_slot_chunk_kwargs(
        ql_nope,
        q_pe,
        topk,
        num_slot_chunks=num_slot_chunks,
        chunk_cap=chunk_cap,
        sparsecore_gather_ring=sparsecore_gather_ring,
        tune_glm52=tune_glm52,
    )
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    cache_layout = sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT
    effective_sm_scale = sm_scale or 1.0
    cache_spec = P(None, None) if kv_cache.ndim == 2 else P(None, None, None)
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
        *([P(None, None, None)] * num_slot_chunks),
        *([P(None, None, None)] * num_slot_chunks),
        P(None, None),
    )
    out_specs: tuple[Any, ...] = (
        P(None, None, None),
        cache_spec,
        *([P(None, None, None)] * num_slot_chunks),
        *([P(None, None, None)] * num_slot_chunks),
        P(None, None),
    )

    def _local(
        q_n,
        q_r,
        k_c,
        k_r,
        c,
        topk_idx,
        s_len,
        b_tab,
        q_loc,
        r_dist,
        *slot_args,
    ):
        nope_in = slot_args[:num_slot_chunks]
        rope_in = slot_args[num_slot_chunks : 2 * num_slot_chunks]
        lens_in = slot_args[-1]
        updated_cache = sparse_mla_write_unified_kv_shard(
            c,
            k_c,
            k_r,
            s_len,
            b_tab,
            q_loc,
            spec=spec,
        )
        raw_kv_lens = jnp.sum(topk_idx >= 0, axis=-1).astype(jnp.int32)
        if split_q:
            q, split_kwargs = q_n, {"q_pe": q_r}
        else:
            q, split_kwargs = jnp.concatenate([q_n, q_r], axis=-1), {}
        kv_token_offset = jnp.int32(layer_idx * chunk_cap)
        output, updated_active_nope, updated_active_rope = cast(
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
                out_nope_bufs=nope_in[:num_chunks],
                out_rope_bufs=rope_in[:num_chunks],
                kv_token_offset=kv_token_offset,
                **chunk_kwargs,
                **split_kwargs,
            ),
        )
        updated_nope = (*updated_active_nope, *nope_in[num_chunks:])
        updated_rope = (*updated_active_rope, *rope_in[num_chunks:])
        updated_lens = jax.lax.dynamic_update_slice(
            lens_in, raw_kv_lens[None, :], (layer_idx, 0)
        )
        return (
            output[..., :lkv_dim],
            updated_cache,
            *updated_nope,
            *updated_rope,
            updated_lens,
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
        *slot_nope_bufs,
        *slot_rope_bufs,
        slot_lens_buf,
    )
    out = results[0]
    new_kv_cache = results[1]
    new_nope = tuple(results[2 : 2 + num_slot_chunks])
    new_rope = tuple(results[2 + num_slot_chunks : 2 + 2 * num_slot_chunks])
    new_lens = results[-1]
    return new_kv_cache, out, new_nope, new_rope, new_lens


def sparse_mla_from_gathered_kv_slot(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    slot_nope_bufs: tuple[jax.Array, ...],
    slot_rope_bufs: tuple[jax.Array, ...],
    slot_lens_buf: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    layer_idx: int,
    chunk_cap: int,
    mesh: Mesh,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    *,
    sparsecore_gather_ring: bool = True,
    tune_glm52: bool = False,
    preserve_q: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Cycle-1 Bank A sparse MLA reading directly from a persistent HBM slot."""
    lkv_dim, rope_dim = ql_nope.shape[-1], q_pe.shape[-1]
    word_bytes = kv_cache_utils.WORD_BYTES
    lane_bytes = kv_cache_utils.TILE_LANE_BYTES
    assert lkv_dim == word_bytes * lane_bytes and rope_dim * 2 == lane_bytes, (
        "unified sparse MLA requires fp8 nope=512 and rope=64, "
        f"got {lkv_dim}+{rope_dim}"
    )
    num_slot_chunks = len(slot_nope_bufs)
    if len(slot_rope_bufs) != num_slot_chunks:
        raise ValueError("slot_nope_bufs and slot_rope_bufs length mismatch")
    topk = int(slot_nope_bufs[0].shape[1])
    chunk_kwargs, num_chunks, split_q = resolve_sparse_mla_slot_chunk_kwargs(
        ql_nope,
        q_pe,
        topk,
        num_slot_chunks=num_slot_chunks,
        chunk_cap=chunk_cap,
        sparsecore_gather_ring=sparsecore_gather_ring,
        tune_glm52=tune_glm52,
    )
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    cache_layout = sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT
    effective_sm_scale = sm_scale or 1.0
    in_specs: tuple[Any, ...] = (
        P(None, None, None),
        P(None, None, None),
        P(None),
        P(None),
        *([P(None, None, None)] * num_chunks),
        *([P(None, None, None)] * num_chunks),
        P(None, None),
    )
    out_specs = (
        P(None, None, None),
        P(None, None),
    )

    def _local(q_n, q_r, q_loc, r_dist, *slot_args):
        active_nope = slot_args[:num_chunks]
        active_rope = slot_args[num_chunks : 2 * num_chunks]
        lens_in = slot_args[-1]
        raw_kv_lens = jax.lax.dynamic_slice(lens_in, (layer_idx, 0), (1, q_n.shape[0]))[
            0
        ]
        owns = raw_kv_lens > 0
        safe_kv_lens = jnp.where(owns, raw_kv_lens, jnp.int32(1))
        if split_q:
            q, split_kwargs = q_n, {"q_pe": q_r, "lse_lane_dense": True}
        else:
            q, split_kwargs = jnp.concatenate([q_n, q_r], axis=-1), {}
        kv_token_offset = jnp.int32(layer_idx * chunk_cap)
        output, lse = cast(
            tuple[jax.Array, jax.Array],
            sparse_mla_kernel.sparse_attention_from_gathered_kv(
                q,
                active_nope,
                active_rope,
                safe_kv_lens,
                q_loc,
                r_dist,
                sm_scale=effective_sm_scale,
                k_scale=dequant_scale,
                return_lse=True,
                cache_layout=cache_layout,
                kv_token_offset=kv_token_offset,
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
        query_start_loc,
        request_distribution,
        *slot_nope_bufs[:num_chunks],
        *slot_rope_bufs[:num_chunks],
        slot_lens_buf,
    )
