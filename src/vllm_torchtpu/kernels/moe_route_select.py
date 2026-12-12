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
chain of small dependent ops per MoE layer: the biased top-k kernel, the
renormalization, the padding mask, the skip-padded id mask, the expert hit
and per-rank load reductions, and the replica moves kernel. Each costs a near
fixed launch at decode sizes. This kernel does the same arithmetic in one
call, on the scores transposed once in VMEM (experts on sublanes, tokens on
lanes), so each top-k pass reduces across vregs instead of across lanes.

The result is the chain's, bit for bit on tpu7x: the same selection rule
(ties to the lowest id), the same move walk, and the renormalization in the
order XLA's row sum adds the four picks there (measured, see `_kernel`).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.router_topk import NEG

_LANES = 128
# Tokens per call: the [experts, tokens] working arrays stay a few vregs.
MAX_TOKENS = 512


def supported(num_tokens: int, num_experts: int, topk: int) -> bool:
    """Shapes the kernel lays out: whole sublane tiles of tokens and the
    experts on one lane tile; top-4, the renorm sum order matched on device."""
    return (
        0 < num_tokens <= MAX_TOKENS
        and num_tokens % 8 == 0
        and num_experts == _LANES
        and topk == 4
    )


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


def _kernel(
    s_ref,
    b_ref,
    pad_ref,
    mv_ref,
    w_ref,
    ids_ref,
    vec_ref,
    sm_ref,
    ld_ref,
    sem,
    *,
    topk,
    scale,
    ep,
    local,
    slots,
    k,
):
    t, n = s_ref.shape
    tp = pl.cdiv(t, _LANES) * _LANES
    f32 = jnp.float32
    s = _to_lanes(s_ref[...], tp)  # [n, tp] unbiased scores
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
    pad = pad_ref[...]
    if tp != t:
        pad = jnp.concatenate([pad, jnp.ones((1, tp - t), pad.dtype)], axis=1)
    padded = pad != 0
    row8 = lax.broadcasted_iota(jnp.int32, (8, tp), 0)
    w8 = jnp.zeros((8, tp), f32)
    ids8 = jnp.full((8, tp), -1, jnp.int32)
    touched = jnp.zeros((n, tp), jnp.bool_)
    for j in range(topk):
        w = (ws[j] / total) * scale
        wq = jnp.where(padded, 0.0, w.astype(w_ref.dtype).astype(f32))
        live = wq != 0  # padded tokens and zero weights route nowhere
        w8 = jnp.where(row8 == j, wq, w8)
        ids8 = jnp.where(row8 == j, jnp.where(live, idxs[j], -1), ids8)
        touched = touched | (picks[j] & live)
    # Experts hit (lane e) and each rank's load (lane r), as small exact
    # integer matmuls, then to SMEM for the move walk on the scalar core.
    hit_n = lax.dot_general(
        jnp.ones((8, tp), jnp.bfloat16),
        touched.astype(jnp.bfloat16),
        (((1,), (1,)), ((), ())),
        preferred_element_type=f32,
    )
    hit01 = (hit_n > 0).astype(f32)
    home = (
        lax.broadcasted_iota(jnp.int32, (n, _LANES), 0) // local
        == lax.broadcasted_iota(jnp.int32, (n, _LANES), 1)
    ).astype(jnp.bfloat16)
    load = jnp.dot(hit01.astype(jnp.bfloat16), home, preferred_element_type=f32)
    r8 = lax.broadcasted_iota(jnp.int32, (8, _LANES), 0)
    vec_ref[...] = jnp.where(r8 == 0, hit01, load).astype(jnp.int32)
    # Nothing left to overlap: the walk needs the counts in SMEM first.
    cp = pltpu.make_async_copy(vec_ref, sm_ref, sem)
    cp.start()
    cp.wait()
    for r in range(ep):
        ld_ref[r] = sm_ref[1, r]
    phys = jnp.where(ids8 >= 0, ids8 // local * slots + ids8 % local, -1)
    for i in range(k):
        e = mv_ref[2 * i]
        p = mv_ref[2 * i + 1]
        h = e // local
        r = p // slots
        mv = jnp.logical_and(sm_ref[0, e] > 0, ld_ref[h] > ld_ref[r] + 1)
        d = jnp.where(mv, 1, 0)
        ld_ref[h] = ld_ref[h] - d
        ld_ref[r] = ld_ref[r] + d
        moved = jnp.where(mv, e, -1)
        phys = jnp.where(jnp.logical_and(ids8 == moved, ids8 >= 0), p, phys)
    w_ref[...] = _to_rows(w8, t)[:, :topk].astype(w_ref.dtype)
    ids_ref[...] = _to_rows(phys, t)[:, :topk]


@functools.partial(
    jax.jit,
    static_argnames=(
        "topk",
        "scale",
        "ep",
        "local",
        "slots",
        "weights_dtype",
        "interpret",
    ),
)
def route_select(
    scores: jax.Array,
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
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """``(weights [T, K], physical slots [T, K])`` of a step's sigmoid router.

    ``scores`` ``[T, E]`` f32: the router's sigmoid scores; ``bias`` ``[E]``:
    the choice bias (picks are the top-k of ``scores + bias``, ties to the
    lowest id); ``padding`` ``[T]``: nonzero on padded tokens; ``moves``: the
    layer's `moe_replica_assign.moves_table`. The weights are the picked
    scores renormalized to sum 1, times ``scale``, in ``weights_dtype``, zero
    on padded tokens. A route with a zero weight maps to slot -1; the others
    to their expert's native slot (rank ``e // local``, ``slots`` per rank)
    unless `replica_moves`' walk moves the expert to its copy.
    """
    t, n = scores.shape
    if not supported(t, n, topk):
        raise ValueError(f"route_select: unsupported shape T={t}, E={n}, topk={topk}")
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    return pl.pallas_call(
        functools.partial(
            _kernel,
            topk=topk,
            scale=float(scale),
            ep=ep,
            local=local,
            slots=slots,
            k=moves.shape[0] // 2,
        ),
        out_shape=(
            jax.ShapeDtypeStruct((t, topk), weights_dtype),
            jax.ShapeDtypeStruct((t, topk), jnp.int32),
        ),
        in_specs=[vmem, vmem, vmem, smem],
        out_specs=(vmem, vmem),
        scratch_shapes=[
            pltpu.VMEM((8, _LANES), jnp.int32),
            pltpu.SMEM((8, _LANES), jnp.int32),
            pltpu.SMEM((ep,), jnp.int32),
            pltpu.SemaphoreType.DMA(()),
        ],
        interpret=interpret,
        name="moe_route_select",
    )(
        scores.astype(jnp.float32),
        bias.astype(jnp.float32).reshape(1, n),
        padding.astype(jnp.int32).reshape(1, t),
        moves.astype(jnp.int32),
    )
