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
"""The ragged all-to-all exchange's local expert steps
(`ragged_a2a_core`): the one-hot permute, expert MLP and combine over at most
a given number of local routes (`onehot_moe_local_routes`, the local-routes
path of the fused-MoE copy `fused_moe.fused_moe_func`), the sorted route
plans, and the expert kernel that sends each output row to its owner
(`fused_moe_scatter`, `fused_moe_scatter_planned`). Each step computes the
expert outputs that the grouped-matmul path of `fused_moe_func` computes.
"""

import dataclasses
import functools

import jax
from jax import numpy as jnp

from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info
from vllm_torchtpu.layers.core import fused_moe_gmm

from ..kernels.gmm_v2 import (
    DEFAULT_SCATTER_STAGE_SLOTS,
    ScatterStage,
    get_packing_factor,
    gmm_v2_mlp_scatter,
    mlp_unsupported_reason,
    scatter_rows_supported,
)
from ..kernels.row_copy import gather_rows
from . import gmm
from .gmm import _MLP_KERNEL_MAX_ROWS, QUANTIZE_ACTIVATIONS

# Largest decode step (routed rows) the auto threshold moves to the one-hot
# path for the ragged all-to-all exchange. The one-hot matmuls grow with
# tokens x routed rows, so larger steps keep the SparseCore kernels.
_ONEHOT_DECODE_CAP = 3840


def resolve_onehot_permute_threshold(
    step_routed_rows: int = 0, *, explicit: int = -1
) -> int:
    """Routed-row count at/below which MoE permute+combine run as TensorCore
    one-hot matmuls instead of the SparseCore gather/reduce kernels.

    Auto (``explicit`` negative) resolves to ``min(SC block rows - 1,
    fused_moe_gmm._ONEHOT_AUTO_CAP)`` on SparseCore TPUs and 0 elsewhere, raised to
    ``step_routed_rows`` (at most ``_ONEHOT_DECODE_CAP``), which the ragged
    all-to-all exchange passes so its full decode step takes the one-hot path
    while larger buckets keep the SparseCore kernels. An ``explicit`` value
    (the exchange's ``tpu_moe_exchange.onehot_permute_threshold``, with
    ONEHOT_MOE_PERMUTE_THRESHOLD's meaning) wins: 0 disables the one-hot path,
    a positive value forces that threshold.
    """
    if explicit >= 0:
        return explicit
    sc_info = get_sparse_core_info()
    if sc_info is None:
        return 0
    block_rows = sc_info.num_lanes * sc_info.num_cores * sc_info.num_subcores
    threshold = min(block_rows - 1, fused_moe_gmm._ONEHOT_AUTO_CAP)

    return max(threshold, min(step_routed_rows, _ONEHOT_DECODE_CAP))


# Row buckets of the planned owner combine's scattering expert kernel below
# its 64-row tile (see scatter_mlp_buckets; the other callers keep gmm_v2's
# default): decode steps route ~10 rows to an expert, so a 16-row body covers
# most tiles.
_SCATTER_MLP_BUCKETS = (16, 32)


def scatter_mlp_buckets(rows_per_expert: float) -> tuple[int, ...]:
    """Row buckets of the scattering expert kernel for experts that get
    ``rows_per_expert`` routes on average: the buckets below that are left
    out. Each bucket compiles a gate/up and a down body; at 128 tokens per
    member (~27 rows per expert) the 16-row bodies ran rarely and made the
    tile loop's code an instruction overlay reloaded at every call."""
    return tuple(
        b
        for i, b in enumerate(_SCATTER_MLP_BUCKETS)
        if b >= rows_per_expert or i + 1 == len(_SCATTER_MLP_BUCKETS)
    )


def _valid_group_sizes(
    ids: jax.Array, valid: jax.Array, local_num_experts: int
) -> jax.Array:
    """Routes per local expert: a one-hot count of the valid flat ``ids``."""
    counts = jax.nn.one_hot(
        jnp.where(valid, ids, 0), local_num_experts, dtype=jnp.int32
    ) * valid[:, None].astype(jnp.int32)
    return counts.sum(axis=0)


def local_expert_routing(
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array,
    local_num_experts: int,
) -> tuple[jax.Array, jax.Array]:
    """EP routing in local expert ids: a route to another rank's expert gets
    id -1 and weight 0."""
    local_ids = topk_ids - experts_start
    valid = (local_ids >= 0) & (local_ids < local_num_experts)
    topk_weights = jnp.where(valid, topk_weights, jnp.zeros_like(topk_weights))
    topk_ids = jnp.where(valid, local_ids, jnp.full_like(local_ids, -1))
    return topk_weights, topk_ids


def sort_local_routes(
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    *,
    local_num_experts: int,
    max_local_routes: int,
    skip_padded_tokens: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """The first ``max_local_routes`` flat routes (``token * topk + k``) in
    expert order, where the one-hot path of ``prepare_routed_gmm_inputs``
    places them: ``(route_sorted, weights_sorted, valid_sorted, group_sizes)``.

    ``topk_ids`` [S, K] holds local expert ids, -1 for no local expert
    (``skip_padded_tokens`` also drops zero-weight routes). Valid routes sort
    first, each expert's in route order; ``valid_sorted`` flags them. One
    sort orders packed (expert, route) keys and carries the weights, so no
    gather or inverse permutation is needed.
    """
    ids = topk_ids.reshape(-1)
    weights = topk_weights.reshape(-1)
    num_routes = ids.shape[0]
    valid = (ids >= 0) & (weights != 0) if skip_padded_tokens else ids >= 0
    keys = jnp.where(valid, ids, local_num_experts)
    route_bits = max(1, (num_routes - 1).bit_length())
    assert local_num_experts.bit_length() + route_bits < 32
    route = jnp.arange(num_routes, dtype=jnp.int32)
    # Keys are unique, so the order is the stable argsort of the expert ids.
    packed, weights_sorted = jax.lax.sort(
        (jnp.left_shift(keys, route_bits) | route, weights), num_keys=1
    )
    packed = packed[:max_local_routes]
    weights_sorted = weights_sorted[:max_local_routes]
    route_sorted = jnp.bitwise_and(packed, (1 << route_bits) - 1)
    valid_sorted = jnp.right_shift(packed, route_bits) < local_num_experts
    group_sizes = _valid_group_sizes(ids, valid, local_num_experts)
    return route_sorted, weights_sorted, valid_sorted, group_sizes


def onehot_moe_local_routes(
    hidden_states: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array | None,
    w2: jax.Array,
    w2_scale: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    *,
    max_local_routes: int,
    padded_hidden_size: int,
    activation: str,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    fused_mlp: bool = False,
    weight_lookahead: bool = False,
) -> jax.Array:
    """One-hot permute, expert GMM and one-hot combine over the first
    ``max_local_routes`` routes in expert order.

    The caller guarantees that at most ``max_local_routes`` routes are valid
    (local expert ids, ``topk_ids`` >= 0). Valid routes sort first, so every
    one of them keeps the position it has in the one-hot path of
    ``prepare_routed_gmm_inputs`` and ``moe_gmm`` (``sort_local_routes``),
    and the permuted rows, GMM rows and combine weights are the ones that path
    computes; the matmuls skip the rows of the invalid routes. The expert GMM
    is `gmm.expert_mlp` (``fused_mlp``, ``weight_lookahead``), as in
    `fused_moe.moe_gmm`.
    """
    num_tokens = hidden_states.shape[0]
    topk = topk_ids.shape[1]
    route_sorted, weights_sorted, valid_sorted, group_sizes = sort_local_routes(
        topk_weights,
        topk_ids,
        local_num_experts=w1.shape[0],
        max_local_routes=max_local_routes,
        skip_padded_tokens=skip_padded_tokens,
    )
    token_sorted = route_sorted // topk

    onehot = jax.nn.one_hot(token_sorted, num_tokens, dtype=hidden_states.dtype)
    x = onehot @ hidden_states
    x = jnp.pad(x, ((0, 0), (0, padded_hidden_size - x.shape[1])))
    gmm2_res = gmm.expert_mlp(
        x,
        w1,
        w1_scale,
        w2,
        w2_scale,
        group_sizes,
        activation=activation,
        rhs_quant_dtype=rhs_quant_dtype,
        fused_mlp=fused_mlp,
        weight_lookahead=weight_lookahead,
    )
    # Rows past the computed prefix are never written by the GMM.
    computed = jnp.arange(gmm2_res.shape[0], dtype=jnp.int32) < group_sizes.sum(
        dtype=jnp.int32
    )
    gmm2_res = jnp.where(computed[:, None], gmm2_res, 0)
    combine = onehot.T.astype(gmm2_res.dtype) * weights_sorted * valid_sorted
    return (combine @ gmm2_res).astype(x.dtype)


def scatter_moe_supported(
    hidden_states,
    w1,
    w2,
    w1_scale,
    w2_scale,
    *,
    num_routes: int,
    max_local_routes: int,
    activation: str,
    use_sparse_core: bool,
    onehot_moe_permute_threshold: int,
    owner_output_mode: str = "off",
    dense_expert_threshold: int = 0,
    rhs_quant_dtype=None,
    row_gather: bool = False,
    stage: ScatterStage | None = None,
) -> bool:
    """Whether `fused_moe_scatter` takes these static shapes: the EP step runs
    the local-routes one-hot path of `fused_moe_func` with the fused expert
    kernel, within `gmm.expert_mlp`'s row cap and `gmm_v2_mlp`'s admission.
    ``row_gather``: the routes' rows come from `gather_rows`, not the one-hot
    permute, so neither its bound nor the row cap applies (the expert kernel
    computes only the routes a step has). ``stage``: the expert kernel's row
    stages, whose VMEM it counts (default: its default stage slots, no owner
    tail); with ``stage.wave`` the routes' rows land while it runs
    (`fused_moe_scatter_planned`'s ``wave_lhs``), which takes whole fp8 tiles
    of rows. ``owner_output_mode`` and ``dense_expert_threshold``:
    `fused_moe_func`'s (owner output mode "on" keeps it off the local-routes
    path, so this refuses, and so do steps the dense-expert kernel takes).

    The exchange calls `gmm_v2_mlp_scatter` itself, so this admission does not
    depend on the decode path a2a_fused_expert_mlp, which picks
    `gmm.expert_mlp`'s kernels."""
    if w1_scale is None or w2_scale is None:
        return False
    # Compact 3D uint8 E4M3 block scales need global scales, which the expert
    # kernel's scatter form does not take.
    if any(s.ndim == 3 and s.dtype == jnp.uint8 for s in (w1_scale, w2_scale)):
        return False
    if w1_scale.ndim == 3:
        w1_scale = jax.ShapeDtypeStruct(
            w1_scale.shape[:2] + (1,) + w1_scale.shape[2:], w1_scale.dtype
        )
    if w2_scale.ndim == 3:
        w2_scale = jax.ShapeDtypeStruct(
            w2_scale.shape[:2] + (1,) + w2_scale.shape[2:], w2_scale.dtype
        )
    num_tokens, hidden_size = hidden_states.shape
    local_routes = min(max_local_routes or num_routes, num_routes)
    if not (
        use_sparse_core
        and (row_gather or local_routes <= onehot_moe_permute_threshold)
        and owner_output_mode != "on"
        and not (0 < num_tokens <= dense_expert_threshold)
        and (row_gather or local_routes <= _MLP_KERNEL_MAX_ROWS)
        and w1.dtype == w2.dtype
        and get_packing_factor(w1.dtype, rhs_quant_dtype) == 1
        and w1.shape[1] == hidden_size
        and w2.shape[2] == hidden_size
        and scatter_rows_supported(hidden_states.dtype, hidden_size)
    ):
        return False
    rows = jax.ShapeDtypeStruct((local_routes, hidden_size), hidden_states.dtype)
    reason = mlp_unsupported_reason(
        # Only its shape and dtype are read.
        # pyrefly: ignore[bad-argument-type]
        rows,
        w1,
        w1_scale,
        w2,
        w2_scale,
        # Only its shape and dtype are read.
        # pyrefly: ignore[bad-argument-type]
        jax.ShapeDtypeStruct((w1.shape[0],), jnp.int32),
        fuse_act=activation,
        maybe_quantize_lhs=QUANTIZE_ACTIVATIONS,
        rhs_quant_dtype=rhs_quant_dtype,
        stage=stage or ScatterStage(DEFAULT_SCATTER_STAGE_SLOTS),
    )
    return reason is None


# Row stage slots of the planned owner combine's expert kernel where its VMEM
# holds them (`scatter_moe_stage`): a tile's rows may still be leaving while
# the next three tiles compute.
WIDE_SCATTER_STAGE_SLOTS = 4


def scatter_moe_stage(*args, stage: ScatterStage, **kwargs) -> ScatterStage | None:
    """``stage`` with WIDE_SCATTER_STAGE_SLOTS row stage slots where
    `scatter_moe_supported` (``args``, ``kwargs``) takes it with them, else
    with DEFAULT_SCATTER_STAGE_SLOTS where it takes those, else None. The
    slots change only what the expert kernel holds in VMEM, not its rows."""
    for slots in (WIDE_SCATTER_STAGE_SLOTS, DEFAULT_SCATTER_STAGE_SLOTS):
        candidate = dataclasses.replace(stage, slots=slots)
        if scatter_moe_supported(*args, stage=candidate, **kwargs):
            return candidate
    return None


def scatter_route_plan(
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array,
    row_member: jax.Array,
    row_dest: jax.Array,
    *,
    local_num_experts: int,
    topk: int,
    skip_padded_tokens: bool,
    max_local_routes: int,
    dtype,
):
    """The local routes of `fused_moe_scatter`'s rows in expert order: per
    sorted route, its row and destination (member, row), and the routes per
    local expert. Sorted entries past the local routes are never computed.
    The routing is masked as `fused_moe_func`'s one-hot EP path masks it and
    sorted by its `sort_local_routes`, so the rows are the ones it computes."""
    topk_weights = topk_weights.astype(dtype)
    topk_weights = jnp.where(jnp.isfinite(topk_weights), topk_weights, 0)
    topk_weights, topk_ids = local_expert_routing(
        topk_weights, topk_ids, experts_start, local_num_experts
    )
    route_sorted, _, _, group_sizes = sort_local_routes(
        topk_weights,
        topk_ids,
        local_num_experts=local_num_experts,
        max_local_routes=max_local_routes,
        skip_padded_tokens=skip_padded_tokens,
    )
    token_sorted = route_sorted // topk
    dest_member = row_member[token_sorted]
    dest_row = row_dest.reshape(-1)[route_sorted]
    return token_sorted, group_sizes, dest_member, dest_row


@functools.partial(
    jax.jit,
    static_argnames=(
        "topk",
        "activation",
        "rhs_quant_dtype",
        "skip_padded_tokens",
        "max_local_routes",
        "num_recv_rows",
        "num_extra_recv_rows",
        "axis",
        "num_members",
        "collective_id",
    ),
)
def fused_moe_scatter(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array,
    w2_scale: jax.Array,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array,
    row_member: jax.Array,
    row_dest: jax.Array,
    me: jax.Array,
    expected: jax.Array,
    extra: tuple[jax.Array, ...] | None = None,
    tail=None,
    *,
    topk: int,
    activation: str,
    rhs_quant_dtype=None,
    skip_padded_tokens: bool = False,
    max_local_routes: int,
    num_recv_rows: int,
    num_extra_recv_rows: int = 0,
    axis,
    num_members,
    collective_id: int,
):
    """The EP local-routes path of `fused_moe_func` up to the expert outputs,
    which go to their owners instead of being combined here.

    Row `r` of ``hidden_states`` belongs to member ``row_member[r]``; its
    route ``k`` lands at row ``row_dest[r, k]`` of that member's receive
    buffer, unweighted (the owner applies the routing weights). Returns this
    member's receive buffer, with ``extra`` the (receive, second receive) pair,
    with ``tail`` the engine's owner sums (see `gmm_v2_mlp_scatter`);
    ``expected`` counts the rows other members send here. Expert outputs are the
    ones `fused_moe_func` combines (same permute, same GMM rows).
    """
    token_sorted, group_sizes, dest_member, dest_row = scatter_route_plan(
        topk_weights,
        topk_ids,
        experts_start,
        row_member,
        row_dest,
        local_num_experts=w1.shape[0],
        topk=topk,
        skip_padded_tokens=skip_padded_tokens,
        max_local_routes=max_local_routes,
        dtype=hidden_states.dtype,
    )
    return fused_moe_scatter_planned(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        token_sorted,
        group_sizes,
        dest_member,
        dest_row,
        me,
        expected,
        extra,
        tail=tail,
        activation=activation,
        rhs_quant_dtype=rhs_quant_dtype,
        num_recv_rows=num_recv_rows,
        num_extra_recv_rows=num_extra_recv_rows,
        axis=axis,
        num_members=num_members,
        collective_id=collective_id,
    )


def onehot_permute(hidden_states: jax.Array, token_sorted: jax.Array) -> jax.Array:
    """Rows ``token_sorted`` of ``hidden_states`` (out of range: a zero row)
    by a one-hot matmul."""
    num_tokens = hidden_states.shape[0]
    # As fused_moe_func's one-hot paths: non-finite values stay with their token.
    hidden_states = jnp.where(jnp.isfinite(hidden_states), hidden_states, 0)
    onehot = jax.nn.one_hot(token_sorted, num_tokens, dtype=hidden_states.dtype)
    return onehot @ hidden_states


# Its own jit puts its ops under a jit(fused_moe_scatter_planned) name scope in
# HLO dumps and profiles, whichever traced caller runs it.
@functools.partial(
    jax.jit,
    static_argnames=(
        "activation",
        "rhs_quant_dtype",
        "num_recv_rows",
        "num_extra_recv_rows",
        "axis",
        "num_members",
        "collective_id",
        "row_gather",
        "fp8_combine",
        "buckets",
        "stage_slots",
    ),
)
def fused_moe_scatter_planned(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array,
    w2_scale: jax.Array,
    token_sorted: jax.Array,
    group_sizes: jax.Array,
    dest_member: jax.Array,
    dest_row: jax.Array,
    me: jax.Array,
    expected: jax.Array,
    extra: tuple[jax.Array, ...] | None = None,
    src_rows=None,
    tail=None,
    row_scale=None,
    wave_lhs=None,
    *,
    activation: str,
    rhs_quant_dtype=None,
    num_recv_rows: int,
    num_extra_recv_rows: int = 0,
    axis,
    num_members,
    collective_id: int,
    row_gather: bool = False,
    fp8_combine: bool = False,
    buckets: tuple[int, ...] | None = None,
    stage_slots: int = DEFAULT_SCATTER_STAGE_SLOTS,
):
    """`fused_moe_scatter` from its route plan (see `scatter_route_plan`):
    sorted route ``j`` computes row ``token_sorted[j]`` of ``hidden_states``
    (out of range: a zero row) with the expert its position in
    ``group_sizes`` names, and its output goes to row ``dest_row[j]`` of
    member ``dest_member[j]``.

    ``row_gather``: ``hidden_states`` holds whole-tile rows [R, 16, H / 16]
    and `gather_rows` copies out the computed routes' rows, the same rows
    the one-hot permute gives; ``src_rows`` [1] (default R) bounds the rows
    they come from. ``row_scale`` [R] (with ``row_gather``): ``hidden_states``
    holds fp8 row words [R, 8, H / 32] and row ``r`` stands for bf16
    ``hidden_states[r] * row_scale[r]`` (see `gather_rows`).

    ``wave_lhs`` = (recv, row_scale_sorted, wave_sems, sentinels, runs): the
    routes' rows instead land while the expert kernel runs (see
    `gmm_v2_mlp_scatter`), fp8 row words in runs, sorted route ``j``'s
    where ``runs`` (`local_route_plan`'s sender regions) puts it, with token
    scale ``row_scale_sorted[j]``, and ``sentinels[0]`` more rows on the
    last semaphore; ``hidden_states`` and ``token_sorted`` are not read. The
    routes are a multiple of 16.

    ``fp8_combine`` (with ``tail``): the output rows travel as fp8 with a
    float32 scale each (see `gmm_v2_mlp_scatter`). ``stage_slots``: see
    `gmm_v2_mlp_scatter`."""
    # Compact 3D uint8 E4M3 block scales need global scales, which the expert
    # kernel's scatter form does not take (`scatter_moe_supported` refuses
    # them).
    for name, scale in (("w1_scale", w1_scale), ("w2_scale", w2_scale)):
        if scale.ndim == 3 and scale.dtype == jnp.uint8:
            raise ValueError(
                f"Compact 3D uint8 {name} requires its corresponding global scale."
            )
    if w1_scale.ndim == 3:
        w1_scale = jnp.expand_dims(w1_scale, 2)
    if w2_scale.ndim == 3:
        w2_scale = jnp.expand_dims(w2_scale, 2)
    if wave_lhs is not None:
        x = None
    elif row_gather:
        # The expert kernel takes rows in whole 16-row tiles; it pads the
        # same way when the routes are not.
        pad = -token_sorted.shape[0] % 16
        if pad:
            token_sorted, dest_member, dest_row = (
                jnp.pad(a, (0, pad)) for a in (token_sorted, dest_member, dest_row)
            )
        if src_rows is None:
            src_rows = jnp.full((1,), hidden_states.shape[0], jnp.int32)
        x = gather_rows(hidden_states, token_sorted, group_sizes, src_rows, row_scale)
    else:
        x = onehot_permute(hidden_states, token_sorted)
    return gmm_v2_mlp_scatter(
        x,
        w1,
        w2,
        group_sizes,
        w1_scale,
        w2_scale,
        jnp.array([0], dtype=jnp.int32),
        dest_member,
        dest_row,
        me,
        expected,
        extra,
        tail,
        wave_lhs,
        num_recv_rows=num_recv_rows,
        num_extra_recv_rows=num_extra_recv_rows,
        axis=axis,
        num_members=num_members,
        collective_id=collective_id,
        fuse_act=activation,
        buckets=buckets,
        maybe_quantize_lhs=QUANTIZE_ACTIVATIONS,
        rhs_quant_dtype=rhs_quant_dtype,
        fp8_combine=fp8_combine,
        stage_slots=stage_slots,
    )
