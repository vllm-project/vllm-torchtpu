# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark decode step on one host: the stack's verify call, the commits
and the draft call, chained on device.

One step of ``B`` requests (:class:`DSparkSpec`):

1. stack verify (``stack.StackSpec(rows=6 B, group=6)``): request ``b``'s
   rows are ``[anchor, d_1 .. d_5]`` at positions ``base .. base + 5``; the
   call leaves every row's greedy target id (``target_ids``, SMEM), each
   request's first verify position (``first_positions``, SMEM), the draft
   features after boundary A of layers 37-39 (``draft_features`` [P, 3 *
   5120], HBM) and the cache content for the commit;
2. target commit (``commit.commit_kernel`` for the stack's spec);
3. draft call (``draft.draft_kernel``): the acceptance of ``d_1 .. d_5``
   against the targets at its start (greedy, or the synthetic rule), then
   the draft step over the features, leaving the next drafts and each
   request's anchor and base;
4. draft commit: the draft's context rows (the verify rows' positions) into
   the three draft SWA pools (``commit.CommitSpec(swa_only=True)``); the
   block rows are not written (the next step's context rows overwrite their
   positions before any read);
5. the next step's rows ``[anchor, d'_1 .. d'_5]`` at ``base .. base + 5``.

The hand-offs between the calls are the calls' own outputs (SMEM outputs
become the next call's scalar-prefetch operands), with a few XLA ops on
``[B, 6]`` tables between them. Both communicating calls start with a
barrier over the ranks.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.deepseek_v41.kernels import commit, draft, stack

I32 = jnp.int32
VERIFY = stack.VERIFY_ROWS  # rows per request: the anchor and 5 drafts
BLOCK = draft.BLOCK  # drafts per request
# Stack scalars that differ by rank (the rest are replicated).
PER_RANK = ("rank", "engram_consts")
# The stack's read-only cache operands and the commit pools they live in.
CACHE_POOLS = {
    "swa_pool": "swa",
    "record_pool": "records",
    "record_scale_pool": "scales",
    "index_key_pool": "index_keys",
    "ring_pool": "rings",
}
# Step inputs the stack takes as (HBM) cache operands after the pools.
TABLES = ("index_pages_r2", "index_pages_r1")


@dataclasses.dataclass(frozen=True)
class DSparkSpec:
    """The DSpark step of one host: the stack's verify spec and the draft's
    spec over the same requests (:meth:`of` builds both)."""

    stack: stack.StackSpec
    draft: draft.DraftSpec

    @classmethod
    def of(cls, requests: int, *, synthetic: bool = False, **stack_fields):
        st = stack.StackSpec(rows=VERIFY * requests, group=VERIFY, **stack_fields)
        shards = st.shard_of_rank
        identity = shards == tuple(range(len(shards)))
        # The draft reads its routed experts in the EP layout only (its
        # operands hold no TP expert blob), at every batch size.
        dr = draft.DraftSpec(
            requests=requests,
            synthetic=synthetic,
            shard_of_rank=() if identity else shards,
            moe_layout="ep",
        )
        return cls(stack=st, draft=dr)

    def __post_init__(self):
        st, dr = self.stack, self.draft
        if st.group != VERIFY or st.requests != dr.requests:
            raise ValueError("the stack must verify the draft's requests")
        if dr.verify_padded != st.padded:
            raise ValueError("draft features and verify rows must share padding")
        if dr.attention.swa_columns != st.swa_columns:
            raise ValueError("the draft reads the stack's SWA page tables")
        if tuple(dr.shard_of_rank or range(dr.ranks)) != tuple(st.shard_of_rank):
            raise ValueError("both calls hold the same shard on each rank")

    @property
    def requests(self) -> int:
        return self.draft.requests

    @property
    def commit(self) -> commit.CommitSpec:
        return commit.CommitSpec.for_stack(self.stack)

    @property
    def draft_commit(self) -> commit.CommitSpec:
        """The draft's 3 SWA pools, written at the verify rows' positions."""
        return dataclasses.replace(self.commit, layers=draft.LAYERS, swa_only=True)

    def draft_pool_shape(self) -> tuple[int, ...]:
        return self.draft_commit.pool_shapes()["swa"][0]


def next_rows(spec: DSparkSpec, accept, drafts, live):
    """The next verify rows from the draft call's outputs: ``accept`` [bp,
    128] (lane 1 anchor, lane 2 base) and ``drafts`` [bp, 128] (lanes 0..4).
    Returns ``(ids, positions, lengths)`` [P] int32 (padding rows: id 0,
    position -1, length 0) and the drafts [B * 5] the next draft call
    verifies."""
    b, p = spec.requests, spec.stack.padded
    anchor, base = accept[:b, 1], accept[:b, 2]
    new = drafts[:b, :BLOCK]
    ids = jnp.concatenate([anchor[:, None], new], axis=1).reshape(-1)
    positions = (base[:, None] + jnp.arange(VERIFY, dtype=I32)).reshape(-1)
    pad = p - VERIFY * b
    row_live = jnp.repeat(jnp.arange(b) < live, VERIFY)
    ids = jnp.where(row_live, ids, 0)
    positions = jnp.where(row_live, positions, -1)
    ids = jnp.concatenate([ids, jnp.zeros(pad, I32)])
    positions = jnp.concatenate([positions, jnp.full(pad, -1, I32)])
    lengths = jnp.where(positions >= 0, positions + 1, 0)
    return ids, positions, lengths, new.reshape(-1)


def chain(spec: DSparkSpec, mesh, max_position: int, *, seed: int = 0):
    """``f(n, scalars, weights, pools, d_state, d_vmem, d_weights, d_pools)``:
    ``n`` chained DSpark steps inside one shard_map'd ``fori_loop``.

    ``scalars`` / ``weights`` / ``pools``: the stack's step scalars (with the
    indexer's page tables, :data:`TABLES`), weights and commit pools
    (per-rank arrays on a leading rank axis); ``d_state``: ``drafts`` [B * 5]
    (the drafts the first verify carries) and ``thresholds`` [8]
    (synthetic rule); ``d_vmem``: the draft's VMEM operands
    (:data:`draft.VMEM_NAMES`, ``sink`` per rank); ``d_weights``: the draft's
    weights (:func:`draft.weight_shapes`, per-rank arrays stacked, the
    :data:`draft.REPLICATED_WEIGHTS` replicated); ``d_pools``: the draft SWA
    pools [ranks, 3, pages, 128, 128]. Returns the last step's next ids
    [ranks, P], the tokens emitted over the ``n`` steps per rank [ranks, 1]
    and the updated pools."""
    st, dr = spec.stack, spec.draft
    (axis,) = mesh.axis_names
    kernel = stack.stack_kernel(st)
    committer = commit.commit_kernel(spec.commit)
    draft_committer = commit.commit_kernel(spec.draft_commit)
    d_call, d_weight_names, d_out_names = draft.draft_kernel(dr, max_position, axis)
    scalar_names = list(st.scalar_shapes())
    weight_names = list(st.weight_shapes())
    shapes = st.weight_shapes()
    out_names = list(st.output_shapes())
    pool_names = list(spec.commit.pool_shapes())
    b, t = spec.requests, st.rows

    def local(n, scalars, weights, pools, d_state, d_vmem, d_weights, d_pools):
        pools = {k: v.reshape(v.shape[1:]) for k, v in pools.items()}
        d_pools = d_pools.reshape(d_pools.shape[1:])
        scalars = dict(scalars)
        tables = [scalars.pop(k) for k in TABLES]
        scalars = {k: v[0] if k in PER_RANK else v for k, v in scalars.items()}
        scalars["rank"] = scalars["rank"].reshape(1)
        ws = [
            weights[k].reshape(shapes[k][0])
            if shapes[k][2] and weights[k].shape != shapes[k][0]
            else weights[k]
            for k in weight_names
        ]
        dv = [d_vmem[k][0] if k == "sink" else d_vmem[k] for k in draft.VMEM_NAMES]
        dws = [
            d_weights[k] if k in draft.REPLICATED_WEIGHTS else d_weights[k][0]
            for k in d_weight_names
        ]

        def step(i, carry):
            sc, pools, d_pools, drafts, tokens = carry
            caches = [pools[CACHE_POOLS[k]] for k in CACHE_POOLS] + tables
            outs = dict(
                zip(out_names, kernel(*(sc[k] for k in scalar_names), *ws, *caches))
            )
            committed = committer(
                sc["positions"],
                sc["swa_pages"],
                sc["swa_first"],
                sc["blocks"],
                jnp.arange(b, dtype=I32),
                *(pools[k] for k in pool_names),
                outs["swa_rows"],
                outs["records"],
                outs["record_scales"],
                outs["index_keys"],
                outs["ring_rows"],
            )
            pools = dict(zip(pool_names, committed))
            d_scalars = {
                "live": sc["live"],
                "first": outs["first_positions"],
                "targets": outs["target_ids"][:t],
                "drafts": drafts,
                "thresholds": d_state["thresholds"],
                "seed": jnp.stack([jnp.int32(seed), i]).astype(I32),
                "swa_pages": sc["swa_pages"],
                "swa_first": sc["swa_first"],
                "swa_min": sc["swa_min"],
                "prior": sc["prior"],
                "mapped": outs["mapped"],
            }
            d_outs = dict(
                zip(
                    d_out_names,
                    d_call(
                        jnp.ones((1,), I32),
                        *(d_scalars[k] for k in draft.SCALAR_NAMES),
                        *dv,
                        outs["draft_features"],
                        *dws,
                        d_pools,
                    ),
                )
            )
            (d_pools,) = draft_committer(
                sc["positions"],
                sc["swa_pages"],
                sc["swa_first"],
                sc["blocks"],
                jnp.arange(b, dtype=I32),
                d_pools,
                d_outs["ctx_kv_out"].astype(jnp.bfloat16),
            )
            accept = d_outs["accept_out"]
            live = sc["live"][0]
            ids, positions, lengths, drafts = next_rows(
                spec, accept, d_outs["drafts_out"], live
            )
            advance = jnp.where(jnp.arange(b) < live, accept[:b, 0] + 1, 0)
            tokens = tokens + jnp.sum(advance)
            sc = dict(sc)
            sc["ids"], sc["positions"], sc["lengths"] = ids, positions, lengths
            # Engram: each request's chunk moves on by its emitted tokens; its
            # n-gram history takes the last three mapped ids it emitted.
            sc["chunk_start"] = sc["chunk_start"] + advance
            mapped = outs["mapped"][:t].reshape(b, VERIFY)
            last = jnp.clip(accept[:b, 0], 0, VERIFY - 1)
            history = jnp.stack(
                [
                    jnp.take_along_axis(mapped, jnp.maximum(last - k, 0)[:, None], 1)[
                        :, 0
                    ]
                    for k in range(3)
                ],
                axis=1,
            )
            sc["prior"] = history.reshape(-1)
            return sc, pools, d_pools, drafts, tokens

        init = (scalars, pools, d_pools, d_state["drafts"], jnp.zeros((), I32))
        sc, pools, d_pools, _, tokens = lax.fori_loop(0, n, step, init)
        return (
            sc["ids"][None],
            tokens.reshape(1, 1),
            {k: v[None] for k, v in pools.items()},
            d_pools[None],
        )

    scalar_specs: dict[str, Any] = {
        k: P(axis) if k in PER_RANK else P() for k in scalar_names
    }
    scalar_specs |= {k: P() for k in TABLES}
    weight_specs = {k: P(axis) if shapes[k][2] else P() for k in weight_names}
    pool_specs = {k: P(axis) for k in pool_names}
    d_vmem_specs = {k: P(axis) if k == "sink" else P() for k in draft.VMEM_NAMES}
    d_weight_specs = {
        k: P() if k in draft.REPLICATED_WEIGHTS else P(axis) for k in d_weight_names
    }
    fn = jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(
            P(),
            scalar_specs,
            weight_specs,
            pool_specs,
            {"drafts": P(), "thresholds": P()},
            d_vmem_specs,
            d_weight_specs,
            P(axis),
        ),
        out_specs=(P(axis), P(axis), pool_specs, P(axis)),
        check_vma=False,
    )
    return jax.jit(fn, donate_argnums=(3, 7)), d_weight_names
