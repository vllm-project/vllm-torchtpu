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
"""The EP one-hot MoE step's routing metadata in one kernel.

From one rank's physical routed ids ``[T, K]`` and routing weights it builds
everything the dense one-hot permute, the grouped matmul and the one-hot
combine read (``fused_moe_gmm.prepare_routed_gmm_inputs`` and ``moe_gmm``):

- ``group_sizes`` ``[G]``: routes per local expert slot;
- ``dispatch`` ``[T, M]`` (``M = T * K``): ``dispatch[t, p] = 1`` when row
  ``p`` of the expert-sorted routes belongs to token ``t``;
- ``combine`` ``[T, M]``: the same with the route's weight on valid routes;
- ``computed`` ``[M]``: 1 on the sorted rows the grouped matmul writes.

The sorted order is the stable sort of the routes by local slot, invalid
routes (another rank's slots, zero weights) last, as the counting sort there.
A route's row is ``base[e] + earlier[t, e] + earlier-in-token``, with ``e``
its slot: every term is a count of 0/1 indicators, so slots sit on lanes,
tokens on sublanes, and the two prefix sums are matmuls of small exact
integers (bf16 in, f32 out). Every output is an exact integer or a copy of
one weight, so the result equals the XLA path's bit for bit.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Slots live on one vreg's lanes (local slots + the invalid bucket).
_LANES = 128
# Decode buckets: the whole-array kernel holds a few f32 [T, T * K] values
# (1 MiB each at the cap), well inside the default scoped VMEM.
MAX_TOKENS = 256
MAX_ROUTES = 1024


def supported(num_tokens: int, topk: int, local_num_experts: int) -> bool:
    """Shapes the kernel lays out: token counts in whole bf16 sublane tiles
    (the prefix matmul's operand), every slot plus the invalid bucket on
    lanes, and at most MAX_ROUTES routes."""
    return (
        0 < num_tokens <= MAX_TOKENS
        and num_tokens % 16 == 0
        and topk >= 1
        and num_tokens * topk <= MAX_ROUTES
        and local_num_experts + 1 <= _LANES
    )


def _routes(start_ref, ids_ref, w_ref, *, num_experts, skip_padded):
    """Per route (t, k): its sorted row ``pos[k]`` ``[T, 1]`` (f32, exact),
    its weight ``w`` ``[T, K]`` (f32, zero on invalid routes) and the routes
    per slot ``counts`` ``[1, E]`` (slot ``num_experts`` holds the invalid ones)."""
    t, topk = ids_ref.shape
    f32 = jnp.float32
    lane = lax.broadcasted_iota(jnp.int32, (t, _LANES), 1)

    local = ids_ref[...] - start_ref[0]
    w = w_ref[...].astype(f32)
    # Non-finite weights count as 0 (x - x is NaN exactly for them).
    w = jnp.where(w - w == 0, w, 0.0)
    valid = (local >= 0) & (local < num_experts)
    w = jnp.where(valid, w, 0.0)
    if skip_padded:
        valid = valid & (w != 0)
    keys = jnp.where(valid, local, num_experts)

    # onehot[k][t, e]: route (t, k) goes to slot e; before[k][t, e]: routes
    # (t, k' < k) to slot e.
    onehot, before = [], []
    row = jnp.zeros((t, _LANES), f32)
    for k in range(topk):
        oh = (keys[:, k : k + 1] == lane).astype(f32)
        onehot.append(oh)
        before.append(row)
        row = row + oh
    tri_t = (  # [T, T], 1 where column token < row token
        lax.broadcasted_iota(jnp.int32, (t, t), 1)
        < lax.broadcasted_iota(jnp.int32, (t, t), 0)
    ).astype(jnp.bfloat16)
    tri_e = (  # [E, E], 1 where row slot < column slot
        lax.broadcasted_iota(jnp.int32, (_LANES, _LANES), 0)
        < lax.broadcasted_iota(jnp.int32, (_LANES, _LANES), 1)
    ).astype(jnp.bfloat16)
    row_b = row.astype(jnp.bfloat16)  # at most topk: exact
    earlier_tokens = jnp.dot(tri_t, row_b, preferred_element_type=f32)
    lower_slots = jnp.dot(row_b, tri_e, preferred_element_type=f32)
    base = jnp.sum(lower_slots, axis=0, keepdims=True)  # [1, E]
    counts = jnp.sum(row, axis=0, keepdims=True)  # [1, E]
    first = base + earlier_tokens  # [T, E]
    pos = [
        jnp.sum(onehot[k] * (first + before[k]), axis=1, keepdims=True)
        for k in range(topk)
    ]
    return pos, w, counts


def _kernel(
    start_ref,
    ids_ref,
    w_ref,
    sizes_ref,
    dispatch_ref,
    combine_ref,
    computed_ref,
    *,
    num_experts,
    skip_padded,
):
    t, topk = ids_ref.shape
    m = t * topk
    f32 = jnp.float32
    pos, w, counts = _routes(
        start_ref, ids_ref, w_ref, num_experts=num_experts, skip_padded=skip_padded
    )

    p_lane = lax.broadcasted_iota(jnp.int32, (t, m), 1).astype(f32)
    dispatch = jnp.zeros((t, m), f32)
    combine = jnp.zeros((t, m), f32)
    for k in range(topk):
        hit = (pos[k] == p_lane).astype(f32)
        dispatch = dispatch + hit
        combine = combine + hit * w[:, k : k + 1]

    sizes_ref[...] = counts[:, :num_experts].astype(jnp.int32)
    dispatch_ref[...] = dispatch.astype(dispatch_ref.dtype)
    combine_ref[...] = combine.astype(combine_ref.dtype)
    lane = lax.broadcasted_iota(jnp.int32, (1, _LANES), 1)
    valid_routes = jnp.sum(
        jnp.where(lane < num_experts, counts, 0.0), axis=1, keepdims=True
    )
    rows = lax.broadcasted_iota(jnp.int32, (m,), 0).astype(f32)
    computed_ref[...] = (rows < valid_routes.reshape(1)).astype(jnp.int32)


def _fold_kernel(
    start_ref,
    ids_ref,
    w_ref,
    sizes_ref,
    revert_t_ref,
    weights_ref,
    valid_ref,
    *,
    num_experts,
    skip_padded,
):
    t, topk = ids_ref.shape
    pos, w, counts = _routes(
        start_ref, ids_ref, w_ref, num_experts=num_experts, skip_padded=skip_padded
    )
    lane = lax.broadcasted_iota(jnp.int32, (t, _LANES), 1)
    # Route k's rows in lane k, then one transpose puts tokens on lanes; the
    # tokens are padded to whole lane tiles with -1 (no row) for it.
    cols = jnp.zeros((t, _LANES), jnp.float32)
    for k in range(topk):
        cols = jnp.where(lane == k, pos[k], cols)
    tp = revert_t_ref.shape[1]
    if tp != t:
        cols = jnp.concatenate([cols, jnp.full((tp - t, _LANES), -1.0, cols.dtype)])
    revert_t_ref[...] = cols.T[:topk].astype(jnp.int32)
    weights_ref[...] = w.astype(weights_ref.dtype)
    sizes_ref[...] = counts[:, :num_experts].astype(jnp.int32)
    valid = jnp.sum(
        jnp.where(lane[:1] < num_experts, counts, 0.0), axis=1, keepdims=True
    )
    # Emit valid_count in VMEM [1, _LANES] matching moe_route_select (avoids
    # mixed SMEM/HBM output_memory_space_colors and DMA writeback stall).
    valid_ref[...] = jnp.broadcast_to(valid.astype(jnp.int32), valid_ref.shape)


@functools.partial(
    jax.jit,
    static_argnames=(
        "num_experts",
        "skip_padded",
        "dispatch_dtype",
        "combine_dtype",
        "interpret",
    ),
)
def route_plan(
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    experts_start: jax.Array,
    *,
    num_experts: int,
    skip_padded: bool,
    dispatch_dtype=jnp.bfloat16,
    combine_dtype=jnp.bfloat16,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``(group_sizes [G], dispatch [T, M], combine [T, M], computed [M])``
    for physical ids ``topk_ids`` ``[T, K]`` (this rank's slots are
    ``experts_start + [0, num_experts)``) and their weights.

    ``skip_padded``: zero-weight routes are invalid too (``fused_moe_gmm``'s
    ``skip_padded_tokens``). ``computed`` is int32 (1: written by the GMM).
    """
    t, topk = topk_ids.shape
    m = t * topk
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    sizes, dispatch, combine, computed = pl.pallas_call(
        functools.partial(_kernel, num_experts=num_experts, skip_padded=skip_padded),
        out_shape=(
            jax.ShapeDtypeStruct((1, num_experts), jnp.int32),
            jax.ShapeDtypeStruct((t, m), dispatch_dtype),
            jax.ShapeDtypeStruct((t, m), combine_dtype),
            jax.ShapeDtypeStruct((m,), jnp.int32),
        ),
        in_specs=[smem, vmem, vmem],
        out_specs=(vmem, vmem, vmem, vmem),
        interpret=interpret,
        name="moe_route_plan",
    )(
        jnp.reshape(experts_start, (1,)).astype(jnp.int32),
        topk_ids.astype(jnp.int32),
        topk_weights,
    )
    return sizes.reshape(num_experts), dispatch, combine, computed


# `fold_plan` builds no [T, T * K] matrices: its largest values are the
# [T, T] prefix operand and a few f32 [T, 128] arrays (~4 MiB at T=768).
FOLD_MAX_TOKENS = 768


def _fold_vmem_limit_bytes(t: int) -> int:
    """Explicit tight scoped VMEM limit for `fold_plan` (matches
    `moe_route_select`'s 4 MiB floor at small T and scales cleanly to T=768)."""
    if t <= 256:
        return 4 << 20
    if t <= 512:
        return 8 << 20
    return 16 << 20


def fold_supported(num_tokens: int, topk: int, local_num_experts: int) -> bool:
    """`fold_plan`'s shapes: tokens in whole bf16 sublane tiles (the prefix
    matmul's operand), every slot plus the invalid bucket on lanes."""
    return (
        0 < num_tokens <= FOLD_MAX_TOKENS
        and num_tokens % 16 == 0
        and 1 <= topk <= _LANES
        and local_num_experts + 1 <= _LANES
    )


@functools.partial(jax.jit, static_argnames=("num_experts", "skip_padded", "interpret"))
def fold_plan(
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    experts_start: jax.Array,
    *,
    num_experts: int,
    skip_padded: bool,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``(group_sizes [G], revert_t [K, Tp], weights [T, K], valid_count [1])``
    for the folded decode MoE kernel (``gmm_decode_stream_fold``), from the
    same inputs as `route_plan`: ``revert_t[k, t]`` is route (t, k)'s row in
    the expert-sorted order (the counting sort's ``argsort_revert_indices``,
    transposed, its tokens padded to ``Tp``, T rounded up to whole lane tiles,
    with -1), ``weights`` the routing weights with invalid routes zeroed
    (in ``topk_weights``' dtype) and ``valid_count`` the valid routes."""
    t, topk = topk_ids.shape
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    sizes, revert_t, weights, valid = pl.pallas_call(
        functools.partial(
            _fold_kernel, num_experts=num_experts, skip_padded=skip_padded
        ),
        out_shape=(
            jax.ShapeDtypeStruct((1, num_experts), jnp.int32),
            jax.ShapeDtypeStruct((topk, pl.cdiv(t, _LANES) * _LANES), jnp.int32),
            jax.ShapeDtypeStruct((t, topk), topk_weights.dtype),
            jax.ShapeDtypeStruct((1, _LANES), jnp.int32),
        ),
        in_specs=[smem, vmem, vmem],
        out_specs=(vmem, vmem, vmem, vmem),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=_fold_vmem_limit_bytes(t)
        ),
        interpret=interpret,
        name="moe_route_plan_fold",
    )(
        jnp.reshape(experts_start, (1,)).astype(jnp.int32),
        topk_ids.astype(jnp.int32),
        topk_weights,
    )
    return sizes.reshape(num_experts), revert_t, weights, valid[0, :1]
