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
"""A decode MoE step's routing, from router scores to physical slots, in one kernel.

The sigmoid router with a choice bias (MiniMax M3) and redundant expert copies
(``layers/adapter/moe_redundant.py``, ``replica_moves``) otherwise run as a
chain of small dependent ops per MoE layer: the router matmul (its weight
staged into VMEM by XLA), the biased top-k kernel, the renormalization, the
padding mask, the skip-padded id mask, the expert hit and per-rank load
reductions, the replica moves kernel and the folded MoE's routing plan
(``moe_route_plan.fold_plan``). Each costs a near fixed launch at decode
sizes. This kernel does the same arithmetic in one call, on the scores
transposed once in VMEM (experts on sublanes, tokens on lanes), so each top-k
pass reduces across vregs instead of across lanes.

Optional stages, each the chain's result bit for bit on tpu7x:

- ``gate``: the router matmul too, from the bf16 rows and the bf16 gate
  weight, as one dot: the same single-pass bf16 MXU product with f32
  accumulation as XLA's default-precision dot of the widened operands (a dot
  split along the hidden dim would add its partial sums in another order);
- ``experts_start``: the fold plan of this rank's slots instead of the
  ``[T, K]`` weights and slots. A step that takes the folded MoE reads only
  the plan, and the plan's outputs all stay in VMEM: an output XLA keeps in
  HBM (the unread ``[T, K]`` arrays, a scalar valid count) is written back
  by DMA at the end of the call, ~0.6 us on tpu7x whatever its size.

The selection rule (ties to the lowest id), the move walk and the plan are
the chain's; the renormalization adds the four picks in the order XLA's row
sum adds them on tpu7x (measured, see `_kernel`).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import moe_replica_assign as _assign
from vllm_torchtpu.kernels.collectives import tp_all_reduce
from vllm_torchtpu.kernels.router_topk import NEG

_LANES = 128
# Tokens per call: the [experts, tokens] working arrays stay a few vregs.
MAX_TOKENS = 512
# Calls of at most this many tokens state their duration to XLA
# (`cost_estimate`): ~1.8 us + 4 ns/token, fitted on tpu7x profiles. On the
# decode microbenchmark it let XLA hide weight prefetches under the call at
# 16..96 tokens; above 128 it moved others into view (a 2 us copy-done per
# MoE layer at 352 tokens), so larger calls stay unestimated.
EST_MAX_TOKENS = 128
EST_FIXED_US = 1.8
EST_US_PER_TOKEN = 0.004
# Up to this many tokens the router matmul streams the gate through the MXU
# against the rows (scores come out [E, T], no transpose); above it the rows
# stream against the gate. The same products and sums either way (bitwise
# on tpu7x); the kernel is 0.04-0.18 us faster at T <= 128 this way, 0.06-0.15
# us slower at T >= 192 (anvil).
_GATE_STREAMS_MAX_TOKENS = 128
# The call's VMEM limit. XLA reserves a kernel's whole limit for the length of
# the call, and without one a call reserves the default scoped limit (24-32
# MiB), which memory-space assignment then cannot use to keep or prefetch
# buffers across it. The kernel's own scratch needs ~0.25 MiB at 128 tokens
# and ~1.2 MiB at 512 (deviceless tpu7x compiles, router + fold plan); its
# operands are XLA's buffers, outside the limit.
_VMEM_LIMIT_BYTES = 4 << 20


def supported(num_tokens: int, num_experts: int, topk: int) -> bool:
    """Shapes the kernel lays out: whole sublane tiles of tokens and the
    experts on one lane tile; top-4, the renorm sum order matched on device."""
    return (
        0 < num_tokens <= MAX_TOKENS
        and num_tokens % 8 == 0
        and num_experts == _LANES
        and topk == 4
    )


def cost_estimate(num_tokens: int, hidden: int, router: bool) -> pl.CostEstimate:
    """The call's expected duration, stated as flops (XLA times a custom call
    by its flops alone; `tp_all_reduce.cost_estimate`). Without it the call
    looks free to memory-space assignment."""
    us = EST_FIXED_US + EST_US_PER_TOKEN * num_tokens
    return pl.CostEstimate(
        flops=int(us * tp_all_reduce.PEAK_FLOPS_PER_US),
        transcendentals=0,
        bytes_accessed=num_tokens * (hidden * 2 if router else _LANES * 4)
        + (_LANES * hidden * 2 if router else 0),
    )


def _pad_lanes(v: jax.Array, tp: int, fill) -> jax.Array:
    """``[R, T]`` padded to ``[R, tp]`` columns with ``fill``."""
    t = v.shape[1]
    if tp == t:
        return v
    return jnp.concatenate([v, jnp.full((v.shape[0], tp - t), fill, v.dtype)], axis=1)


def _to_lanes(rows: jax.Array, tp: int) -> jax.Array:
    """``[T, 128]`` rows as ``[128, tp]`` (tokens on lanes, zero padded)."""
    t = rows.shape[0]
    if tp != t:
        rows = jnp.concatenate([rows, jnp.zeros((tp - t, _LANES), rows.dtype)])
    return rows.T


def _to_rows(cols: jax.Array, t: int) -> jax.Array:
    """``[8, tp]`` columns as ``[t, 8]`` rows (the transpose of `_to_lanes`)."""
    cols = jnp.concatenate([cols, jnp.zeros((_LANES - 8, cols.shape[1]), cols.dtype)])
    return cols.T[:t, :8]


def _dot_nt(u: jax.Array, v: jax.Array) -> jax.Array:
    """``u @ v.T`` with f32 accumulation."""
    return lax.dot_general(
        u, v, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )


def _row_counts(onehot: jax.Array, tp: int) -> jax.Array:
    """``[8, R]`` (each row the same): the number of set columns of each row
    of the 0/1 ``onehot`` ``[R, tp]``, as an exact small-integer matmul."""
    return lax.dot_general(
        jnp.ones((8, tp), jnp.bfloat16),
        onehot.astype(jnp.bfloat16),
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )


def _kernel(*refs, topk, scale, ep, local, slots, k, router, groups, cost=False):
    it = iter(refs)
    a_ref = next(it)  # router: bf16 rows [T, H]; else f32 router logits [T, E]
    g_ref = next(it) if router else None
    b_ref, pad_ref, mv_vmem = next(it), next(it), next(it)
    st_ref = next(it) if groups else None
    # Outputs: the fold plan (group sizes, revert rows, weights, valid count)
    # with ``groups``, else the [T, K] weights and slots.
    plan_refs = tuple(next(it) for _ in range(4)) if groups else ()
    w_ref, ids_ref = (None, None) if groups else (next(it), next(it))
    ld_ref, mv_ref = next(it), next(it)
    # The moves table reaches SMEM one entry at a time, a lane rotate and a
    # push to the scalar core each (unrolled, so the cost grows with the
    # table; it runs beside the router's matmul): a DMA of it into SMEM, even
    # started first, held the call ~0.8 us longer on tpu7x at EP8.
    mv = mv_vmem[...]
    for i in range(mv_ref.shape[0]):
        mv_ref[i] = mv[0, i]

    t = a_ref.shape[0]
    n = b_ref.shape[1]
    tp = pl.cdiv(t, _LANES) * _LANES
    f32 = jnp.float32
    # [n, tp] unbiased scores, experts on sublanes. Same sigmoid as XLA's
    # logistic on tpu7x (device checks).
    if g_ref is None:
        s = _to_lanes(jax.nn.sigmoid(a_ref[...]), tp)
    elif t <= _GATE_STREAMS_MAX_TOKENS:
        s = _pad_lanes(jax.nn.sigmoid(_dot_nt(g_ref[...], a_ref[...])), tp, 0.0)
    else:
        s = _to_lanes(jax.nn.sigmoid(_dot_nt(a_ref[...], g_ref[...])), tp)
    bias = jnp.broadcast_to(b_ref[...], (n, n)).T[:, :1]  # [n, 1]
    x = s + bias
    x = jnp.where(x > NEG, x, NEG)
    masked = jnp.finfo(f32).min
    iota = lax.broadcasted_iota(jnp.int32, (n, tp), 0)
    picks, idxs, ws = [], [], []
    for _ in range(topk):
        m = jnp.max(x, axis=0, keepdims=True)
        idx = jnp.min(jnp.where(x == m, iota, n - 1), axis=0, keepdims=True)
        hit = iota == idx
        ws.append(jnp.max(jnp.where(hit, s, -jnp.inf), axis=0, keepdims=True))
        picks.append(hit)
        idxs.append(idx)
        x = jnp.where(hit, masked, x)
    # Renormalize, scale and round as the XLA chain does. Its 4-wide row sum
    # adds lane i to lane i + 2, then the two halves: (w0 + w2) + (w1 + w3),
    # bit for bit on tpu7x (65536 rows); a left-to-right sum differs in ~31%
    # of rows by 1 ulp.
    total = (ws[0] + ws[2]) + (ws[1] + ws[3])
    total = jnp.maximum(total, 1e-20)
    wdt = (plan_refs[2] if groups else w_ref).dtype
    padded = _pad_lanes(pad_ref[...], tp, 1) != 0
    row8 = lax.broadcasted_iota(jnp.int32, (8, tp), 0)
    w8 = jnp.zeros((8, tp), f32)
    ids8 = jnp.full((8, tp), -1, jnp.int32)
    touched = jnp.zeros((n, tp), jnp.bool_)
    for j in range(topk):
        w = (ws[j] / total) * scale
        wq = jnp.where(padded, 0.0, w.astype(wdt).astype(f32))
        live = wq != 0  # padded tokens and zero weights route nowhere
        w8 = jnp.where(row8 == j, wq, w8)
        ids8 = jnp.where(row8 == j, jnp.where(live, idxs[j], -1), ids8)
        touched = touched | (picks[j] & live)
    # Routed rows per expert (lane e), as an exact small integer matmul. The
    # move walk on the scalar core takes each rank's load and each move's
    # expert weight (1 per hit expert, or with ``cost`` `move_costs` of its
    # rows: TPU_MOE_REPLICA_ASSIGN_COST), packed into a few lane sums: loads
    # in `bits`-bit fields, weights in `wbits`-bit fields, each sum an integer
    # below 2**24 (exact in f32).
    counts = _row_counts(touched, tp)[:1]  # [1, E]
    weight = _assign.move_costs(counts, t) if cost else (counts > 0).astype(f32)
    wmax = _assign.max_move_cost(t) if cost else 1
    lane = lax.broadcasted_iota(jnp.int32, (1, _LANES), 1)
    bits = (local * wmax).bit_length()  # a load is at most `local * wmax`
    per = 24 // bits
    fields = []
    for r0 in range(0, ep, per):
        place = jnp.zeros((1, _LANES), f32)
        for r in range(r0, min(ep, r0 + per)):
            place = jnp.where(lane // local == r, float(1 << bits * (r - r0)), place)
        fields.append(jnp.sum(weight * place).astype(jnp.int32))
    # Each move's expert weight, `wbits` bits per move.
    wbits = wmax.bit_length()
    wper = 24 // wbits
    flags = []
    for i0 in range(0, k, wper):
        place = jnp.zeros((1, _LANES), f32)
        for i in range(i0, min(k, i0 + wper)):
            place = place + jnp.where(
                lane == mv_ref[2 * i], float(1 << wbits * (i - i0)), 0.0
            )
        flags.append(jnp.sum(weight * place).astype(jnp.int32))
    for r in range(ep):
        ld_ref[r] = fields[r // per] >> bits * (r % per) & (1 << bits) - 1
    ws = [flags[i // wper] >> wbits * (i % wper) & (1 << wbits) - 1 for i in range(k)]
    phys = jnp.where(ids8 >= 0, ids8 // local * slots + ids8 % local, -1)
    if cost:

        def ehp(i):
            e = mv_ref[2 * i]
            return e, e // local, mv_ref[2 * i + 1] // slots

        state = _assign.cost_walk(ld_ref, lambda i: ws[i], ehp, k)
        for i in range(k):
            moved = jnp.where(state[i], mv_ref[2 * i], -1)
            phys = jnp.where(
                jnp.logical_and(ids8 == moved, ids8 >= 0), mv_ref[2 * i + 1], phys
            )
    else:
        for i in range(k):
            e = mv_ref[2 * i]
            p = mv_ref[2 * i + 1]
            h = e // local
            r = p // slots
            mv = jnp.logical_and(ws[i] > 0, ld_ref[h] > ld_ref[r] + 1)
            d = jnp.where(mv, 1, 0)
            ld_ref[h] = ld_ref[h] - d
            ld_ref[r] = ld_ref[r] + d
            moved = jnp.where(mv, e, -1)
            phys = jnp.where(jnp.logical_and(ids8 == moved, ids8 >= 0), p, phys)
    if st_ref is not None:
        _fold_plan(
            phys, w8, st_ref[0], *plan_refs, t=t, tp=tp, topk=topk, groups=groups
        )
        return
    w_ref[...] = _to_rows(w8, t)[:, :topk].astype(w_ref.dtype)
    ids_ref[...] = _to_rows(phys, t)[:, :topk]


def _fold_plan(
    phys, w8, start, sz_ref, rev_ref, fw_ref, nv_ref, *, t, tp, topk, groups
):
    """`moe_route_plan.fold_plan` of the routes ``phys`` / ``w8`` ``[8, tp]``
    (route j in row j, tokens on lanes; padded routes -1 / 0): the stable
    sort of the routes by local slot, invalid routes in bucket ``groups``
    last. Every term is a count of 0/1 indicators (exact in f32); slots on
    sublanes. The valid count goes out in every lane of ``nv_ref`` [1, 128]
    (VMEM)."""
    f32 = jnp.float32
    ns = pl.cdiv(groups + 1, 8) * 8  # slots + the invalid bucket, on sublanes
    lane_t = lax.broadcasted_iota(jnp.int32, (1, tp), 1)
    sub = lax.broadcasted_iota(jnp.int32, (ns, tp), 0)
    row8 = lax.broadcasted_iota(jnp.int32, (8, tp), 0)
    fw8 = jnp.zeros((8, tp), f32)
    onehot, before = [], []
    row = jnp.zeros((ns, tp), f32)
    for j in range(topk):
        loc = phys[j : j + 1, :] - start
        # As fold_plan with skip_padded: a non-finite weight counts as 0 (x - x
        # is NaN exactly for them), and a zero-weight route is no route.
        wj = w8[j : j + 1, :]
        wj = jnp.where(wj - wj == 0, wj, 0.0)
        valid = (loc >= 0) & (loc < groups) & (wj != 0)
        fw8 = jnp.where(row8 == j, jnp.where(valid, wj, 0.0), fw8)
        key = jnp.where(lane_t < t, jnp.where(valid, loc, groups), -1)
        oh = (sub == key).astype(f32)
        onehot.append(oh)
        before.append(row)
        row = row + oh
    row_b = row.astype(jnp.bfloat16)  # at most topk per entry: exact
    tri_t = (  # [tp, tp], 1 where row token < column token
        lax.broadcasted_iota(jnp.int32, (tp, tp), 0)
        < lax.broadcasted_iota(jnp.int32, (tp, tp), 1)
    ).astype(jnp.bfloat16)
    tri_s = (  # [ns, ns], 1 where column slot < row slot
        lax.broadcasted_iota(jnp.int32, (ns, ns), 1)
        < lax.broadcasted_iota(jnp.int32, (ns, ns), 0)
    ).astype(jnp.bfloat16)
    earlier = jnp.dot(row_b, tri_t, preferred_element_type=f32)  # [ns, tp]
    lower = jnp.dot(tri_s, row_b, preferred_element_type=f32)  # [ns, tp]
    first = jnp.sum(lower, axis=1, keepdims=True) + earlier
    rev8 = jnp.full((8, tp), -1, jnp.int32)
    for j in range(topk):
        pos = jnp.sum(onehot[j] * (first + before[j]), axis=0, keepdims=True)
        rev8 = jnp.where((row8 == j) & (lane_t < t), pos.astype(jnp.int32), rev8)
    # Routes per slot: row sums of `row` (slot s on lane s).
    counts = lax.dot_general(
        jnp.ones((8, tp), jnp.bfloat16),
        row_b,
        (((1,), (1,)), ((), ())),
        preferred_element_type=f32,
    )[:1]  # [1, ns]
    sz_ref[...] = counts[:, :groups].astype(jnp.int32)
    lane_s = lax.broadcasted_iota(jnp.int32, (1, ns), 1)
    nv = jnp.sum(jnp.where(lane_s < groups, counts, 0.0), axis=1, keepdims=True)
    nv_ref[...] = jnp.broadcast_to(nv, nv_ref.shape).astype(jnp.int32)
    rev_ref[...] = rev8[:topk]
    fw_ref[...] = _to_rows(fw8, t)[:, :topk].astype(fw_ref.dtype)


@functools.partial(
    jax.jit,
    static_argnames=(
        "topk",
        "scale",
        "ep",
        "local",
        "slots",
        "weights_dtype",
        "groups",
        "cost",
        "interpret",
    ),
)
def route_select(
    logits: jax.Array,
    bias: jax.Array,
    padding: jax.Array,
    moves: jax.Array,
    *,
    topk: int,
    scale: float,
    ep: int,
    local: int,
    slots: int,
    weights_dtype=jnp.bfloat16,
    gate: jax.Array | None = None,
    experts_start: jax.Array | None = None,
    groups: int = 0,
    cost: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    """``(weights [T, K], physical slots [T, K])`` of a step's sigmoid router,
    or with ``groups`` their fold plan instead.

    ``logits`` ``[T, E]`` f32: the router's logits, scored as
    ``sigmoid(logits)``; with ``gate`` ``[E, H]`` bf16, ``logits`` is the
    bf16 rows ``[T, H]`` instead and the kernel computes them as
    ``rows @ gate.T`` (f32). ``bias`` ``[E]``: the choice bias (picks are the
    top-k of ``scores + bias``, ties to the lowest id); ``padding`` ``[T]``:
    nonzero on padded tokens; ``moves``: the layer's
    `moe_replica_assign.moves_table`. The weights are
    the picked scores renormalized to sum 1, times ``scale``, in
    ``weights_dtype``, zero on padded tokens. A route with a zero weight maps
    to slot -1; the others to their expert's native slot (rank ``e //
    local``, ``slots`` per rank) unless `replica_moves`' walk moves the
    expert to its copy (``cost``: its row-weighted walk).

    With ``groups`` and ``experts_start`` (this rank's slots are
    ``experts_start + [0, groups)``), ``moe_route_plan.fold_plan``'s
    ``(group_sizes [G], revert_t [K, Tp], weights [T, K], valid_count [1])``
    of those routes instead, with ``skip_padded``: a zero or non-finite
    weight is no route (the same plan without it for finite weights, as no
    zero-weight route has a slot here).
    """
    t = logits.shape[0]
    n = bias.shape[0]
    if not supported(t, n, topk):
        raise ValueError(f"route_select: unsupported shape T={t}, E={n}, topk={topk}")
    router = gate is not None
    if router and (
        logits.shape[1] % _LANES or tuple(gate.shape) != (n, logits.shape[1])
    ):
        raise ValueError(f"route_select: gate {gate.shape} for rows {logits.shape}")
    fold = groups > 0
    if fold and (experts_start is None or groups >= _LANES):
        raise ValueError(f"route_select: fold plan over {groups} slots")
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    tp = pl.cdiv(t, _LANES) * _LANES
    args = [logits.astype(jnp.bfloat16 if router else jnp.float32)]
    in_specs = [vmem]
    if router:
        args.append(gate.astype(jnp.bfloat16))
        in_specs.append(vmem)
    args += [
        bias.astype(jnp.float32).reshape(1, n),
        padding.astype(jnp.int32).reshape(1, t),
        moves.astype(jnp.int32).reshape(1, -1),
    ]
    in_specs += [vmem, vmem, vmem]
    if fold:
        assert experts_start is not None
        args.append(jnp.reshape(experts_start, (1,)).astype(jnp.int32))
        in_specs.append(smem)
        out_shape = [
            jax.ShapeDtypeStruct((1, groups), jnp.int32),
            jax.ShapeDtypeStruct((topk, tp), jnp.int32),
            jax.ShapeDtypeStruct((t, topk), weights_dtype),
            jax.ShapeDtypeStruct((1, _LANES), jnp.int32),
        ]
    else:
        out_shape = [
            jax.ShapeDtypeStruct((t, topk), weights_dtype),
            jax.ShapeDtypeStruct((t, topk), jnp.int32),
        ]
    out_specs = [vmem] * len(out_shape)
    scratch = [
        pltpu.SMEM((ep,), jnp.int32),
        pltpu.SMEM(moves.shape, jnp.int32),
    ]
    out = pl.pallas_call(
        functools.partial(
            _kernel,
            topk=topk,
            scale=float(scale),
            ep=ep,
            local=local,
            slots=slots,
            k=moves.shape[0] // 2,
            router=router,
            groups=groups if fold else 0,
            cost=cost,
        ),
        out_shape=tuple(out_shape),
        in_specs=in_specs,
        out_specs=tuple(out_specs),
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_VMEM_LIMIT_BYTES),
        cost_estimate=(
            cost_estimate(t, logits.shape[1], router) if t <= EST_MAX_TOKENS else None
        ),
        interpret=interpret,
        name="moe_route_select",
    )(*args)
    if not fold:
        return out
    sizes, revert_t, fold_w, valid = out
    return sizes.reshape(groups), revert_t, fold_w, valid[0, :1]
