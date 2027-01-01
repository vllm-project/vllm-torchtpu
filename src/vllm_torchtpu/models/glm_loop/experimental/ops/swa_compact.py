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
"""Pure stateless JAX op for compact SWA-128 Bank B with inline prior merge.

Provenance: extracted from ``sparse_mla_attention_unified`` in
``src/vllm_torchtpu/layers/core/attention_interface.py`` (commit ``b9816568b5``).
Hoists unified KV shard scatter outside the compact/fallback branch so
``kv_cache`` donates in place with zero extra copies, and merges Bank A's
``(prior_out, prior_lse)`` inline inside the compact VMEM SWA-128 kernel.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import shard_map
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.kv_cache_utils import KVCacheLayout, KVCacheType
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla_kernel
from vllm_torchtpu.kernels.mla.sparse import (
    window_compact as sparse_mla_window_compact,
)
from vllm_torchtpu.kernels.mla.sparse.kernel import (
    sparse_ragged_paged_attention as sparse_mla_ragged_paged_attention,
)
from vllm_torchtpu.layers.core.attention_interface import (
    _resolve_sparse_mla_split_q,
    _sparse_mla_gather_kwargs,
    sparse_mla_chunk_kwargs,
    sparse_mla_write_unified_kv_shard,
)


def dual_bank_window_compact_unified(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    kv_cache: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    mesh: Mesh,
    spec: kv_cache_utils.SparseMLAKVCacheSpec,
    *,
    window_size: int = 128,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    sparsecore_gather_ring: bool = True,
    allow_compact_window: bool = True,
    prior: tuple[jax.Array, jax.Array] | None = None,
    return_lse: bool = True,
) -> tuple[jax.Array, ...]:
    """Unified-cache Bank B causal SWA op with optional inline Bank-A prior."""
    if spec.cache_type is not KVCacheType.UNIFIED:
        raise ValueError(
            "dual_bank_window_compact_unified requires KVCacheType.UNIFIED"
        )
    lkv_dim, rope_dim = ql_nope.shape[-1], q_pe.shape[-1]
    word_bytes = kv_cache_utils.WORD_BYTES
    lane_bytes = kv_cache_utils.TILE_LANE_BYTES
    assert lkv_dim == word_bytes * lane_bytes and rope_dim * 2 == lane_bytes, (
        "unified sparse MLA requires fp8 nope=512 and rope=64, "
        f"got {lkv_dim}+{rope_dim}"
    )
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    cache_layout = sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT
    effective_sm_scale = sm_scale or 1.0
    split_q = _resolve_sparse_mla_split_q(ql_nope, q_pe)
    chunk_kwargs: dict[str, Any] = {
        **sparse_mla_chunk_kwargs(),
        **_sparse_mla_gather_kwargs(sparsecore_gather_ring),
    }
    cache_spec = P(None, None) if kv_cache.ndim == 2 else P(None, None, None)
    prior_specs = (P(None, None, None), P(None, None)) if prior is not None else ()
    in_specs = (
        P(None, None, None),
        P(None, None, None),
        P(None, None),
        P(None, None),
        cache_spec,
        P(None),
        P(None),
        P(None),
        P(None),
        *prior_specs,
    )
    out_specs: tuple[Any, ...] = (
        (P(None, None, None), P(None, None), cache_spec)
        if return_lse
        else (P(None, None, None), cache_spec)
    )
    allow_compact_swa128 = (
        allow_compact_window and spec.layout is KVCacheLayout.SPARSECORE
    )

    def _local(
        q_n,
        q_r,
        k_c,
        k_r,
        c,
        s_len,
        b_tab,
        q_loc,
        r_dist,
        *prior_args,
    ):
        local_prior = (prior_args[0], prior_args[1]) if prior is not None else None

        def _default_path(
            cache_in,
            qn,
            qr,
            kc,
            kr,
            sl,
            bt,
            ql,
            rd,
            *,
            do_kv_update: bool = True,
            return_updated_cache: bool = True,
            apply_prior: bool = local_prior is not None,
        ):
            local_kv = (
                sparse_mla_write_unified_kv_shard(
                    cache_in, kc, kr, sl, bt, ql, spec=spec
                )
                if do_kv_update
                else cache_in
            )
            local_idx = kv_cache_utils.build_causal_window_indices(
                qn.shape[0], sl, ql, window_size
            )
            owns = jnp.any(local_idx >= 0, axis=-1)
            safe_idx = local_idx.at[:, 0].set(
                jnp.where(owns, local_idx[:, 0], jnp.int32(0))
            )
            if split_q:
                q, split_kwargs = qn, {"q_pe": qr, "lse_lane_dense": True}
            else:
                q, split_kwargs = jnp.concatenate([qn, qr], axis=-1), {}
            output, lse = sparse_mla_ragged_paged_attention(
                q,
                local_kv,
                None,
                safe_idx,
                bt,
                ql,
                rd,
                sm_scale=effective_sm_scale,
                k_scale=dequant_scale,
                return_lse=True,
                cache_layout=cache_layout,
                **chunk_kwargs,
                **split_kwargs,
            )
            lse = jnp.where(owns[:, None], lse, -jnp.inf)
            out_slice = output[..., :lkv_dim]
            if apply_prior:
                assert local_prior is not None
                out_slice, lse = sparse_mla_window_compact.merge_attn_lse_pair_jax(
                    local_prior[0], local_prior[1], out_slice, lse
                )
            if return_lse or not apply_prior:
                return (
                    (out_slice, lse, local_kv)
                    if return_updated_cache
                    else (out_slice, lse)
                )
            return (out_slice, local_kv) if return_updated_cache else (out_slice,)

        if allow_compact_swa128 and sparse_mla_window_compact.can_use_compact_swa128(
            q_n,
            q_r,
            k_c,
            k_r,
            c,
            s_len,
            b_tab,
            q_loc,
            r_dist,
            page_size=spec.page_size,
            window_size=window_size,
            skip_kv_update=False,
            return_lse=return_lse,
            dequant_scale=dequant_scale,
            sm_scale=effective_sm_scale,
            dcp_size=1,
            prior=local_prior,
        ):
            updated_cache = sparse_mla_write_unified_kv_shard(
                c,
                k_c,
                k_r,
                s_len,
                b_tab,
                q_loc,
                spec=spec,
            )
            return sparse_mla_window_compact.compact_swa128_with_fallback(
                updated_cache,
                q_n,
                q_r,
                k_c,
                k_r,
                s_len,
                b_tab,
                q_loc,
                r_dist,
                write_fn=None,
                fallback_fn=lambda cache_in, qn, qr, kc, kr, sl, bt, ql, rd: (
                    _default_path(
                        cache_in,
                        qn,
                        qr,
                        kc,
                        kr,
                        sl,
                        bt,
                        ql,
                        rd,
                        do_kv_update=False,
                        return_updated_cache=False,
                        apply_prior=False,
                    )
                ),
                sm_scale=effective_sm_scale,
                prior=local_prior,
                return_lse=return_lse,
            )
        return _default_path(c, q_n, q_r, k_c, k_r, s_len, b_tab, q_loc, r_dist)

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
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        *(prior if prior is not None else ()),
    )
    if return_lse:
        output, lse, new_kv_cache = results
        return new_kv_cache, output, lse
    output, new_kv_cache = results
    return new_kv_cache, output
