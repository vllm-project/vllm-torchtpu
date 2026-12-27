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
"""Decode DP MSA op (``decode_dp_attention``, DECODE_DP.md).

The rank attends only its own requests' rows (the step's owner-major slots,
`dp_plan`), over all 4 KV heads, with its own pages: `msa_local_heads` (the
DCP kernels as a group of one rank). No collective. 4-bit caches only (the
D cache dtype).

Full layers write, score, select and attend, and return the packed
candidates; Shared layers (MSA index reuse) write and attend over the Full
layer's candidates. The per-owner metadata comes from `dp_plan.plan`
(``[group, ...]``); the op picks this rank's row.
"""

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas

from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_dcp,
    msa_fp4,
    msa_local_heads,
)


def _mine(x: jax.Array, rank: jax.Array) -> jax.Array:
    return jax.lax.dynamic_index_in_dim(x, rank.reshape(-1)[0], 0, keepdims=False)


def dp_attend(
    q, k, v, index_q, index_k, kv_cache, index_cache, scale_cache, rank,
    seq_lens, block_tables, query_start_loc, distribution, candidates=None,
    *, sm_scale, topk, init_blocks, local_blocks, interpret=False,
):  # fmt: skip
    """JAX body: ``q [cap, G * Hg, D]`` unrotated, ``k``/``v``/``index_q
    [cap, G, D]``, ``index_k [cap, D]``; plan metadata ``[group, ...]``.
    Returns ``(kv_cache, index_cache, scale_cache, out [cap, G * Hg, D],
    candidates [cap, G * 2 * topk])``."""
    sl, bt, cu, dist = (_mine(x, rank) for x in (seq_lens, block_tables, query_start_loc, distribution))
    if candidates is None:
        return msa_local_heads.msa_forward_local_heads(
            q, k, v, index_q, index_k, kv_cache, index_cache, sl, bt, cu, dist,
            sm_scale=sm_scale, topk=topk, init_blocks=init_blocks,
            local_blocks=local_blocks, scale_cache=scale_cache,
            interpret=interpret, return_candidates=True,
        )  # fmt: skip
    kv_cache, index_cache, scale_cache = msa_dcp.msa_write_dcp(
        k, v, index_k, kv_cache, index_cache, sl, bt, cu,
        rank=0, dcp=1, scale_cache=scale_cache, interpret=interpret,
    )  # fmt: skip
    part, lse = msa_dcp.msa_attend_dcp(
        msa_fp4.rotate_queries(q), kv_cache, candidates[None], sl, bt, cu,
        sm_scale=sm_scale, topk=topk, rank=0, dcp=1, scale_cache=scale_cache,
        interpret=interpret,
    )  # fmt: skip
    part = jnp.where((lse > -jnp.inf)[..., None], part, jnp.zeros_like(part))
    out = msa_fp4.unrotate_output(jnp.swapaxes(part, 0, 1))
    return kv_cache, index_cache, scale_cache, out, candidates


@functools.cache
def get_msa_dp_op(
    sm_scale: float, topk: int, init_blocks: int, local_blocks: int, shared: bool
) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """Torch op over `dp_attend`; ``shared`` takes the Full layer's
    candidates. Updates the caches in place; returns ``(out, candidates)``."""
    common = dict(sm_scale=sm_scale, topk=topk, init_blocks=init_blocks, local_blocks=local_blocks)

    def full(
        q: jax.Array, k: jax.Array, v: jax.Array, iq: jax.Array, ik: jax.Array,
        kv: jax.Array, idx: jax.Array, sc: jax.Array, rank: jax.Array,
        sl: jax.Array, bt: jax.Array, cu: jax.Array, dist: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:  # fmt: skip
        return dp_attend(q, k, v, iq, ik, kv, idx, sc, rank, sl, bt, cu, dist, **common)

    def shared_body(
        q: jax.Array, k: jax.Array, v: jax.Array, iq: jax.Array, ik: jax.Array,
        kv: jax.Array, idx: jax.Array, sc: jax.Array, rank: jax.Array,
        sl: jax.Array, bt: jax.Array, cu: jax.Array, dist: jax.Array,
        cand: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:  # fmt: skip
        return dp_attend(q, k, v, iq, ik, kv, idx, sc, rank, sl, bt, cu, dist, cand, **common)

    body = shared_body if shared else full

    name = (
        f"pallas::minimax_m3_msa_dp{'_shared' if shared else ''}"
        f"_t{topk}_i{init_blocks}_l{local_blocks}_s{sm_scale:.8f}"
    ).replace(".", "p")
    jax_op = pallas.jax_op(name, body, donate_argnums=(5, 6, 7))

    def _fake(q, k, v, iq, ik, kv, idx, sc, *rest):
        cand = (
            torch.empty_like(rest[-1])
            if shared
            else q.new_empty((q.shape[0], k.shape[1] * 2 * topk), dtype=torch.float32)
        )
        return (torch.empty_like(kv), torch.empty_like(idx), torch.empty_like(sc), torch.empty_like(q), cand)

    jax_op.register_fake(_fake)

    def op(q, k, v, index_q, index_k, kv_cache, index_cache, scale_cache, rank, plan, candidates=None):
        meta = (plan["seq_lens"], plan["block_tables"], plan["query_start_loc"], plan["distribution"])
        extra = (candidates,) if shared else ()
        new_kv, new_idx, new_sc, out, cand = jax_op(
            q, k, v, index_q, index_k, kv_cache, index_cache, scale_cache, rank, *meta, *extra
        )
        kv_cache.copy_(new_kv)
        index_cache.copy_(new_idx)
        scale_cache.copy_(new_sc)
        return out, cand

    return op


PLAN_KEYS = ("row_src", "row_dst", "seq_lens", "block_tables", "query_start_loc", "distribution")


@functools.cache
def get_dp_plan_op(group: int, max_reqs: int = 0) -> Callable[..., dict[str, torch.Tensor]]:
    """Torch op over `dp_plan.plan`: the step's owner-major layout from the
    replicated metadata; ``positions`` gives the step's (padded) row count.
    ``pages_per_rank`` (the owner-local KV pool size, known only once the KV
    caches are bound) is a traced int32 ``[1]`` input, so the op is built
    eagerly at model init: Dynamo traces through a `functools.cache` wrapper
    and `pallas.jax_op` cannot be built inside a compiled forward."""
    from vllm_torchtpu.models.minimax_m3.experimental import dp_plan

    def body(
        positions: jax.Array,
        query_start_loc: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        distribution: jax.Array,
        pages_per_rank: jax.Array,
    ) -> tuple[jax.Array, ...]:
        p = dp_plan.plan(
            query_start_loc, seq_lens, block_tables, distribution,
            num_tokens=positions.shape[0], group=group, pages_per_rank=pages_per_rank[0],
            max_reqs=max_reqs,
        )  # fmt: skip
        return tuple(p[k] for k in PLAN_KEYS)

    jax_op = pallas.jax_op(f"pallas::minimax_m3_dp_plan_g{group}_m{max_reqs}", body)

    def _fake(positions, cu, sl, bt, dist, ppr):
        t, s = positions.shape[0], sl.shape[0]
        cap = t // group
        s_r = dp_plan.owner_slots(s, cap, max_reqs)
        width = bt.numel() // s
        i32 = dict(dtype=torch.int32, device=positions.device)
        return (
            torch.empty((group * cap,), **i32),
            torch.empty((t,), **i32),
            torch.empty((group, s_r), dtype=sl.dtype, device=sl.device),
            torch.empty((group, s_r * width), dtype=bt.dtype, device=bt.device),
            torch.empty((group, s_r + 1), **i32),
            torch.empty((group, 3), **i32),
        )

    jax_op.register_fake(_fake)

    def op(positions, metadata, pages_per_rank: int) -> dict[str, torch.Tensor]:
        ppr = torch.full(
            (1,), pages_per_rank, dtype=torch.int32, device=positions.device
        )
        out = jax_op(
            positions,
            metadata.query_start_loc,
            metadata.seq_lens,
            metadata.block_tables,
            metadata.request_distribution,
            ppr,
        )
        return dict(zip(PLAN_KEYS, out))

    return op
