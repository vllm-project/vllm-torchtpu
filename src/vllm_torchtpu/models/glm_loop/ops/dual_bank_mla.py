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
"""Pure JAX dual-bank sparse MLA ops for GLM-Loop later cycles.

Provenance: adapted from ``sparse_mla_attention`` and ``sparse_mla_attention_dcp``
in ``src/vllm_torchtpu/layers/core/attention_interface.py`` (at commit
``d5d5a0e59c``). Changes from the shared ops:
* ``dual_bank_prefix_read_lse`` is read-only over Cycle 0's KV cache (no write
  or donation) and returns ``(output, lse)`` for external dual-bank merge.
* ``dual_bank_window_lse`` writes Cycle 1's KV cache and attends a causal
  sliding window built by ``build_causal_window_indices``, returning
  ``(new_nope, new_rope, output, lse)``.

Provides Bank A (read-only Cycle-0 sparse prefix attention returning
``(out, lse)``) and Bank B (write+read causal sliding-window attention
returning ``(new_nope, new_rope, out, lse)``) over the native split
``(nope, rope)`` sparse MLA KV cache.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental import shard_map
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME
from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.kv_cache_utils import SparseMLAKVCacheSpec
from vllm_torchtpu.kernels.mla.ragged_addressing import _row_positions
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla_kernel
from vllm_torchtpu.layers.core.attention_interface import (
    _resolve_sparse_mla_split_q,
    _sparse_mla_gather_kwargs,
    sparse_mla_cache_partition_spec,
    sparse_mla_chunk_kwargs,
    sparse_mla_write_kv_shard,
)


def build_causal_window_indices(
    num_tokens: int,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    window_size: int,
    num_seqs: jax.Array | int | None = None,
) -> jax.Array:
    """Build per-token causal sliding-window indices ``[pos, pos-1, ..., pos-(W-1)]``.

    Uses the exact same ``_row_positions`` rule as the KV cache writers so
    prefill, chunked prefill, and decode window lookups never drift from the
    written cache slots. Out-of-bounds positions (< 0) and padded tokens are
    masked with ``-1`` at the tail of each row (left-packed valid prefix).
    """
    _, _, pos, valid = _row_positions(
        num_tokens, seq_lens, query_start_loc, num_seqs=num_seqs
    )
    offsets = jnp.arange(0, -window_size, -1, dtype=jnp.int32)
    window = pos[:, None] + offsets[None, :]
    return jnp.where(valid[:, None] & (window >= 0), window, jnp.int32(-1))


def _check_sparse_mla_dims(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    nope_spec: SparseMLAKVCacheSpec,
    rope_spec: SparseMLAKVCacheSpec,
) -> str:
    lkv_dim, rope_dim = ql_nope.shape[-1], q_pe.shape[-1]
    word_bytes = kv_cache_utils.WORD_BYTES
    lane_bytes = kv_cache_utils.TILE_LANE_BYTES
    assert lkv_dim == word_bytes * lane_bytes and rope_dim * 2 == lane_bytes, (
        "dual-bank sparse MLA needs nope head_dim="
        f"{word_bytes * lane_bytes} and rope head_dim={lane_bytes // 2}, "
        f"got {lkv_dim}+{rope_dim}"
    )
    if nope_spec.layout is not rope_spec.layout:
        raise ValueError(
            "sparse MLA attention requires matching NoPE and RoPE layouts; "
            f"got {nope_spec.layout.value} and {rope_spec.layout.value}"
        )
    return nope_spec.layout.value


def dual_bank_prefix_read_lse(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_cache_nope: jax.Array,
    kv_cache_rope: jax.Array,
    topk_indices: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    mesh: Mesh,
    nope_spec: SparseMLAKVCacheSpec,
    rope_spec: SparseMLAKVCacheSpec,
    *,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    sparsecore_gather_ring: bool = True,
    dcp_size: int = 1,
    dcp_axis_name: str = DCP_AXIS_NAME,
) -> tuple[jax.Array, jax.Array]:
    """Read-only Bank A attention over Cycle 0's split ``(nope, rope)`` cache.

    Never writes to or donates ``kv_cache_nope`` / ``kv_cache_rope``. Returns
    ``(output, lse)`` where ``output`` has shape ``[T, H, lkv_dim]`` (or
    ``[dcp_size * T, H, lkv_dim]`` sharded over ``dcp_axis_name`` under DCP)
    and ``lse`` has shape ``[T, H]`` (or ``[dcp_size * T, H]``) in ``float32``
    (``-inf`` for rows with no valid top-k).
    """
    cache_layout = _check_sparse_mla_dims(ql_nope, q_pe, nope_spec, rope_spec)
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    split_q = _resolve_sparse_mla_split_q(ql_nope, q_pe)
    gather_kwargs = _sparse_mla_gather_kwargs(sparsecore_gather_ring)

    is_dcp = dcp_size > 1
    if is_dcp:
        if dcp_axis_name not in mesh.axis_names:
            raise ValueError(
                f"dcp_size={dcp_size} requires a mesh with a "
                f"{dcp_axis_name!r} axis, got {mesh.axis_names}."
            )
        if mesh.shape[dcp_axis_name] != dcp_size:
            raise ValueError(
                f"dcp_size={dcp_size} does not match mesh axis "
                f"{dcp_axis_name!r} of size {mesh.shape[dcp_axis_name]}."
            )
        num_tokens = ql_nope.shape[0]
        if topk_indices.shape[0] != dcp_size * num_tokens:
            raise ValueError(
                "topk_indices must carry one row per (rank, token): "
                f"expected {dcp_size * num_tokens} rows for {num_tokens} tokens "
                f"at dcp_size={dcp_size}, got {topk_indices.shape[0]}."
            )

    q_spec = P(None, None, None)
    cache_spec = (
        sparse_mla_cache_partition_spec(dcp_size, dcp_axis_name)
        if is_dcp
        else sparse_mla_cache_partition_spec()
    )
    topk_spec = P(dcp_axis_name, None) if is_dcp else P(None)
    out_spec = P(dcp_axis_name, None, None) if is_dcp else P(None, None, None)
    lse_spec = P(dcp_axis_name, None) if is_dcp else P(None, None)

    in_specs = (
        q_spec,  # ql_nope
        q_spec,  # q_pe
        cache_spec,  # kv_cache_nope
        cache_spec,  # kv_cache_rope
        topk_spec,  # topk_indices
        P(None),  # block_tables
        P(None),  # query_start_loc
        P(None),  # request_distribution
    )
    out_specs = (out_spec, lse_spec)

    def _local(
        ql_nope_,
        q_pe_,
        kv_nope_,
        kv_rope_,
        topk_idx_,
        block_tables_,
        query_start_loc_,
        request_distribution_,
    ):
        owns = jnp.any(topk_idx_ >= 0, axis=-1)
        safe_topk = topk_idx_.at[:, 0].set(
            jnp.where(owns, topk_idx_[:, 0], jnp.int32(0))
        )

        if split_q:
            q, split_kwargs = ql_nope_, {"q_pe": q_pe_, "lse_lane_dense": True}
        else:
            q, split_kwargs = jnp.concatenate([ql_nope_, q_pe_], axis=-1), {}

        topk_cap = envs.TPU_DCP_MLA_TOPK_CAP if is_dcp else None
        if not (
            topk_cap
            and cache_layout == sparse_mla_kernel.SPARSECORE_CACHE_LAYOUT
            and safe_topk.shape[-1] > topk_cap
        ):
            topk_cap = None
        chunk_kwargs = (
            {"gather_and_attention_chunk_size": envs.TPU_DCP_MLA_TOPK_CAP_CHUNK}
            if topk_cap
            else sparse_mla_chunk_kwargs()
        )
        local_block_tables = (
            jnp.mod(block_tables_, jnp.int32(nope_spec.num_pages))
            if is_dcp
            else block_tables_
        )
        output, lse = sparse_mla_kernel.sparse_ragged_paged_attention(
            q,
            kv_nope_,
            kv_rope_,
            safe_topk,
            local_block_tables,
            query_start_loc_,
            request_distribution_,
            sm_scale=sm_scale or 1.0,
            k_scale=dequant_scale,
            return_lse=True,
            cache_layout=cache_layout,
            topk_cap=topk_cap,
            **chunk_kwargs,
            **gather_kwargs,
            **split_kwargs,
        )
        lse = jnp.where(owns[:, None], lse, -jnp.inf)
        return output[..., : ql_nope_.shape[-1]], lse

    return jax.jit(
        shard_map.shard_map(
            _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False
        )
    )(
        ql_nope,
        q_pe,
        kv_cache_nope,
        kv_cache_rope,
        topk_indices,
        block_tables,
        query_start_loc,
        request_distribution,
    )


def dual_bank_window_lse(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    kv_cache_nope: jax.Array,
    kv_cache_rope: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    mesh: Mesh,
    nope_spec: SparseMLAKVCacheSpec,
    rope_spec: SparseMLAKVCacheSpec,
    *,
    window_size: int,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    sparsecore_gather_ring: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Bank B op: writes Cycle 1's KV cache and attends its causal sliding window.

    Returns ``(new_kv_cache_nope, new_kv_cache_rope, output, lse)`` with
    ``output`` in ``ql_nope.dtype`` (``[T, H, lkv_dim]``) and ``lse`` in
    ``float32`` (``[T, H]``).
    """
    cache_layout = _check_sparse_mla_dims(ql_nope, q_pe, nope_spec, rope_spec)
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    split_q = _resolve_sparse_mla_split_q(ql_nope, q_pe)
    chunk_kwargs = {
        **sparse_mla_chunk_kwargs(),
        **_sparse_mla_gather_kwargs(sparsecore_gather_ring),
    }

    cache_spec = sparse_mla_cache_partition_spec()
    in_specs = (
        P(None, None, None),  # ql_nope
        P(None, None, None),  # q_pe
        P(None, None),  # kv_c_normed
        P(None, None),  # k_pe
        cache_spec,  # kv_cache_nope
        cache_spec,  # kv_cache_rope
        P(None),  # seq_lens
        P(None),  # block_tables
        P(None),  # query_start_loc
        P(None),  # request_distribution
    )
    out_specs = (
        cache_spec,  # updated nope cache
        cache_spec,  # updated rope cache
        P(None, None, None),  # output
        P(None, None),  # lse
    )

    def _local(
        ql_nope_,
        q_pe_,
        kv_c_normed_,
        k_pe_,
        kv_nope_,
        kv_rope_,
        seq_lens_,
        block_tables_,
        query_start_loc_,
        request_distribution_,
    ):
        num_seqs = request_distribution_[2]
        kv_nope_, kv_rope_ = sparse_mla_write_kv_shard(
            kv_nope_,
            kv_rope_,
            kv_c_normed_,
            k_pe_,
            seq_lens_,
            block_tables_,
            query_start_loc_,
            nope_spec=nope_spec,
            rope_spec=rope_spec,
            num_seqs=num_seqs,
        )
        window_idx = build_causal_window_indices(
            ql_nope_.shape[0],
            seq_lens_,
            query_start_loc_,
            window_size,
            num_seqs=num_seqs,
        )
        owns = jnp.any(window_idx >= 0, axis=-1)
        safe_idx = window_idx.at[:, 0].set(
            jnp.where(owns, window_idx[:, 0], jnp.int32(0))
        )
        if split_q:
            q, split_kwargs = ql_nope_, {"q_pe": q_pe_, "lse_lane_dense": True}
        else:
            q, split_kwargs = jnp.concatenate([ql_nope_, q_pe_], axis=-1), {}
        output, lse = sparse_mla_kernel.sparse_ragged_paged_attention(
            q,
            kv_nope_,
            kv_rope_,
            safe_idx,
            block_tables_,
            query_start_loc_,
            request_distribution_,
            sm_scale=sm_scale or 1.0,
            k_scale=dequant_scale,
            return_lse=True,
            cache_layout=cache_layout,
            **chunk_kwargs,
            **split_kwargs,
        )
        lse = jnp.where(owns[:, None], lse, -jnp.inf)
        return kv_nope_, kv_rope_, output[..., : ql_nope_.shape[-1]], lse

    return jax.jit(
        shard_map.shard_map(
            _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False
        )
    )(
        ql_nope,
        q_pe,
        kv_c_normed,
        k_pe,
        kv_cache_nope,
        kv_cache_rope,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
    )
