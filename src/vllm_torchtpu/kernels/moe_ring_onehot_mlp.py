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
"""The decode one-hot MoE of ring-replicated W8A16 experts in one Pallas call.

``ring_replica_onehot_routing_from_scores`` followed by gmm_v2's fused
gate/up + down GMM (per-channel FP8 weights, bf16 rows), bit for bit, without
the call boundary between them: the routing's top-k already says which
experts this rank runs no matter how the ring placement levels the groups
(those no placement moves), so the first of them starts streaming its
weights while the placement, the sort, the sorted rows (kept in VMEM) and
the GMM's tile metadata are computed; a decode MLP is bound on that weight
stream. Each expert's weights then stream in column chunks a few at a time,
and its gate/up and down matmuls run on each chunk once it lands: gmm_v2's
256-column matmuls, scales, activation and masks, in the same order.
"""

import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.megablox import gmm_v2
from vllm_torchtpu.kernels.moe_ring_placement import (
    ROWS_PER_EXPERT_LOAD,
    _iota,
    _round_up,
    _rows_exclusive_cumsum,
    _rows_reduce,
    _sorted_row_block,
    check_onehot_routing_from_scores,
    onehot_routes,
    onehot_sort,
)
from vllm_torchtpu.kernels.router_topk import GATHER_LANE_ROWS

# Column chunks of an expert's gate (and up) and down weights, and how many
# chunks stream at once. Measured on tpu7x (Inkling-2-Small decode, 4608 x
# 2304 + 1152 x 4608 FP8 weights per expert): one chunk each ran 0.6-1.5 us
# slower per layer, finer chunks or fewer in flight left the stream idle
# between them; other shapes take the same split unmeasured.
W13_CHUNKS = 3
W2_CHUNKS = 2
CHUNKS_IN_FLIGHT = 3
# The call declares its scratch plus this, not gmm_v2's whole-VMEM limit: XLA
# keeps a call's declared VMEM clear of its VMEM operands and of the weight
# prefetches that span it (as the decode rel-sink attention calls do).
_VMEM_MARGIN = 8 << 20
_LANES = 128
_MXU_COLUMNS = 256


def _configs(routes, hidden_dtype, w1, w1_scale, w2, w2_scale, activation):
    """gmm_v2's configs of the fused call, as ``gmm_v2(..., down_rhs=w2)``
    derives them, and its VMEM limit."""
    vmem_limit = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9)
    lhs = jax.ShapeDtypeStruct((routes, w1.shape[1]), hidden_dtype)
    cfgs = gmm_v2.make_gmm_configs(
        lhs,
        w1,
        w1_scale,
        None,
        jax.ShapeDtypeStruct((w1.shape[0],), jnp.int32),
        jax.ShapeDtypeStruct((1,), jnp.int32),
        tile_info=gmm_v2.calculate_tiling,
        vmem_limit_bytes=vmem_limit
        - gmm_v2.fused_down_vmem_bytes(routes, w2, w2_scale, hidden_dtype),
        out_dtype=None,
        acc_dtype=None,
        maybe_quantize_lhs=False,
        zero_initialize=False,
        fuse_act=activation,
    )
    return gmm_v2.with_down(cfgs, w2, w2_scale, hidden_dtype), vmem_limit


def onehot_mlp_applies(
    tokens, topk, hidden_dtype, w1, w1_scale, w2, w2_scale, activation
) -> bool:
    """Whether ``ring_replica_onehot_mlp_from_scores`` serves a call that
    ``fused_moe_gmm`` would route in the routing kernel and run on gmm_v2's
    fused down GMM: routes in whole sublane tiles of the rows (it slices them
    at tile offsets), fewer local experts than a lane tile holds (the tile
    metadata sits on one), weights that split into whole lane blocks per
    chunk, and every expert's rows in one GMM tile (a token routes to an
    expert at most once)."""
    routes = tokens * topk
    sublanes = pltpu.get_tpu_info().get_sublane_tiling(hidden_dtype)
    if (
        tokens > GATHER_LANE_ROWS
        or topk != 8
        or routes % sublanes
        or w1.shape[0] >= _LANES
    ):
        return False
    cfgs, _ = _configs(routes, hidden_dtype, w1, w1_scale, w2, w2_scale, activation)
    return (
        cfgs.dims.size_lhs_sublane == sublanes
        and cfgs.out_size_n % (W13_CHUNKS * _LANES) == 0
        and cfgs.down_size_n % (W2_CHUNKS * _MXU_COLUMNS) == 0
        and tokens + sublanes - 1 <= cfgs.tiles.tile_m
    )


def _tile_metadata(sizes):
    """gmm_v2's tile metadata (``fill_metadata``) of the group sizes when
    every group fits one tile, from ``onehot_sort``'s sizes (local experts on
    sublanes): int32 [8, lanes] with the touched local experts in order on
    row 0, their first sorted rows on row 1 (the routes' total after the
    last), and their count on row 2."""
    touched = (sizes > 0).astype(jnp.int32)
    tile = _iota(sizes.shape, 1)
    hit = (touched > 0) & (_rows_exclusive_cumsum(touched) == tile)
    count = _rows_reduce(touched, jnp.add)[:1]
    group = _rows_reduce(jnp.where(hit, _iota(sizes.shape, 0), 0), jnp.add)[:1]
    start = _rows_reduce(jnp.where(hit, _rows_exclusive_cumsum(sizes), 0), jnp.add)
    start = jnp.where(tile[:1] == count, _rows_reduce(sizes, jnp.add)[:1], start[:1])
    return jnp.concatenate(
        [group, start, count, jnp.zeros((5, sizes.shape[1]), jnp.int32)], axis=0
    )


def _onehot_mlp_kernel(
    group_ref,
    choice_ref,
    scores_ref,
    x_ref,
    valid_ref,
    w1_hbm,
    w1s_hbm,
    w2_hbm,
    w2s_hbm,
    # Outputs
    combine_ref,
    computed_ref,
    out_hbm,
    # Scratch
    lhs_vmem,
    w1_buf,
    w1s_buf,
    w2_buf,
    w2s_buf,
    h_buf,
    out_buf,
    partial_out_ref,
    meta_vmem,
    meta_smem,
    chunk_sems,
    scale_sems,
    out_sems,
    smem_sems,
    *,
    placement: dict,
    select: tuple[int, float],
    cfgs: gmm_v2.GmmConfigs,
):
    f32, i32 = jnp.float32, jnp.int32
    per_group, replicas = placement["per_group"], placement["replicas"]
    first_replica = per_group - replicas
    tiles, sub = cfgs.tiles, cfgs.dims.size_lhs_sublane
    half, n_out = cfgs.out_size_n, cfgs.down_size_n
    cw1, cw2 = half // W13_CHUNKS, n_out // W2_CHUNKS
    chunks = W13_CHUNKS + W2_CHUNKS

    # An expert's weights as chunks: W13_CHUNKS column slabs of its gate and
    # up weights (with its scales), then W2_CHUNKS of its down weights.
    def chunk_copies(expert, c, slot):
        if c < W13_CHUNKS:
            copies = [
                pltpu.make_async_copy(
                    w1_hbm.at[expert, :, cols],
                    w1_buf.at[slot, :, cols],
                    chunk_sems.at[slot, c],
                )
                for cols in (pl.ds(c * cw1, cw1), pl.ds(half + c * cw1, cw1))
            ]
        else:
            cols = pl.ds((c - W13_CHUNKS) * cw2, cw2)
            copies = [
                pltpu.make_async_copy(
                    w2_hbm.at[expert, :, cols],
                    w2_buf.at[slot, :, cols],
                    chunk_sems.at[slot, c],
                )
            ]
        if c == 0:
            copies += [
                pltpu.make_async_copy(
                    w1s_hbm.at[expert], w1s_buf.at[slot], scale_sems.at[slot, 0]
                ),
                pltpu.make_async_copy(
                    w2s_hbm.at[expert], w2s_buf.at[slot], scale_sems.at[slot, 1]
                ),
            ]
        return copies

    def start_chunk(expert, c, slot):
        for copy in chunk_copies(expert, c, slot):
            copy.start()

    def wait_chunk(c, slot):
        for copy in chunk_copies(0, c, slot):
            copy.wait()

    def start_expert(expert):
        for c in range(min(CHUNKS_IN_FLIGHT, chunks)):
            start_chunk(expert, c, 0)

    r = onehot_routes(
        group_ref,
        choice_ref,
        scores_ref,
        valid_ref,
        combine_dtype=combine_ref.dtype,
        select=select,
        **placement,
    )
    topk, rows = r.ids.shape
    routes = rows * topk
    # The GMM's first tile is the lowest touched local expert: one no
    # placement moves (below first_replica) whenever any is touched. Its
    # index goes to the scalar unit straight from the reduction. Routes run
    # elsewhere, and padding tokens' routes, are -1: kept out of the min.
    immovable = (r.static_local >= 0) & (r.static_local < first_replica)
    first = jnp.min(jnp.where(immovable, r.static_local, per_group))
    streaming = first < per_group
    pl.when(streaming)(lambda: start_expert(first))

    sort = onehot_sort(r, rows_per_expert_load=ROWS_PER_EXPERT_LOAD, **placement)
    meta_vmem[...] = _tile_metadata(sort.sizes)
    meta_copy = pltpu.make_async_copy(meta_vmem, meta_smem, smem_sems.at[0])
    meta_copy.start()
    valid_routes = sort.valid_routes
    computed_ref[...] = (_iota((1, routes), 1) < valid_routes).astype(i32)
    combine_ref[...] = jnp.zeros_like(combine_ref)
    # The sorted rows, into VMEM (``_onehot_routing_kernel``'s matmuls).
    block = _sorted_row_block(rows)
    for first_row in range(0, routes, block):
        size = min(block, routes - first_row)

        @pl.when(first_row < valid_routes)
        def _(first_row=first_row, size=size):
            sorted_row = first_row + _iota((size, rows), 0)
            hits = [sort.position[k : k + 1] == sorted_row for k in range(topk)]
            dispatch = functools.reduce(jnp.add, [h.astype(f32) for h in hits])
            combine = functools.reduce(
                jnp.add,
                [jnp.where(h, r.weights[k : k + 1], 0.0) for k, h in enumerate(hits)],
            )
            lhs_vmem[pl.ds(first_row, size)] = jnp.dot(
                dispatch.astype(x_ref.dtype), x_ref[...], preferred_element_type=f32
            ).astype(lhs_vmem.dtype)
            combine_ref[:, first_row : first_row + size] = combine.T.astype(
                combine_ref.dtype
            )

    meta_copy.wait()
    group_of, start_of, num_tiles = meta_smem.at[0], meta_smem.at[1], meta_smem[2, 0]

    def out_copy(i, slot):
        row_start = start_of[i] // sub
        row_end = jnp.where(
            i == num_tiles - 1, pl.cdiv(start_of[i + 1], sub), start_of[i + 1] // sub
        )
        return pltpu.make_async_copy(
            out_buf.at[slot, pl.ds(0, row_end - row_start)],
            out_hbm.at[pl.ds(row_start, row_end - row_start)],
            out_sems.at[slot],
        )

    first_bucket = max(tiles.min_bucket_m // tiles.bucket_base, 1) - 1
    buckets = [
        tiles.bucket_base * (b + 1)
        for b in range(first_bucket, tiles.tile_m // tiles.bucket_base)
    ]

    def run_tile(i, slot, bucket_m):
        """gmm_v2's inner_kernel step of tile ``i`` (its first-and-last K
        step with the fused down GMM) in ``bucket_m`` rows, one weight chunk
        at a time, starting the stream's next chunks as each lands. The
        whole tile is one region: split across calls, the same matmuls did
        not round alike."""
        m_start, m_end = start_of[i], start_of[i + 1]
        m_offset = pl.multiple_of(m_start - m_start % sub, sub)
        row = _iota((bucket_m, _MXU_COLUMNS), 0)
        mask = (m_start - m_offset <= row) & (row < m_end - m_offset)
        out = out_buf.at[slot].reshape(-1, n_out)
        for c in range(chunks):
            wait_chunk(c, slot)
            ahead = c + CHUNKS_IN_FLIGHT
            if ahead < chunks:
                start_chunk(group_of[i], ahead, slot)
            else:
                pl.when(i + 1 < num_tiles)(
                    functools.partial(
                        start_chunk,
                        group_of[jnp.minimum(i + 1, num_tiles - 1)],
                        ahead - chunks,
                        1 - slot,
                    )
                )
            if c < W13_CHUNKS:
                lhs = lhs_vmem[pl.ds(m_offset, bucket_m)]
                for j in range(c * cw1 // _LANES, (c + 1) * cw1 // _LANES):
                    gate, up = (
                        pl.ds(j * _LANES, _LANES),
                        pl.ds(half + j * _LANES, _LANES),
                    )
                    w = jnp.concatenate([w1_buf[slot, :, gate], w1_buf[slot, :, up]], 1)
                    scale = jnp.concatenate(
                        [w1s_buf[slot, 0, :, gate], w1s_buf[slot, 0, :, up]], 1
                    )
                    acc = jnp.zeros((bucket_m, _MXU_COLUMNS), f32)
                    block_acc = jnp.matmul(lhs, w, preferred_element_type=f32)
                    block_acc *= scale
                    acc += block_acc
                    act = gmm_v2.apply_act_fn(acc, cfgs.fuse_act)
                    h_buf[pl.ds(0, bucket_m), pl.ds(j * _LANES, _LANES)] = jnp.where(
                        mask[:, :_LANES], act, 0
                    ).astype(cfgs.out_dtype)
            else:
                h = h_buf[pl.ds(0, bucket_m), :]
                first_col = (c - W13_CHUNKS) * cw2
                for col in range(first_col, first_col + cw2, _MXU_COLUMNS):
                    cols = pl.ds(col, _MXU_COLUMNS)
                    acc = jnp.zeros((bucket_m, _MXU_COLUMNS), f32)
                    block_acc = jnp.matmul(
                        h, w2_buf[slot, :, cols], preferred_element_type=f32
                    )
                    block_acc *= w2s_buf[slot, 0, :, cols]
                    acc += block_acc
                    out[pl.ds(0, bucket_m), cols] = jnp.where(mask, acc, 0).astype(
                        out.dtype
                    )
        # The rows a tile shares with the previous one (gmm_v2's partial_out).
        zeros = jnp.zeros_like(partial_out_ref)
        out_buf[slot, 0] += jnp.where(i == 0, zeros, partial_out_ref[...])
        m_end_local = m_end - m_offset
        partial_out_ref[...] = jnp.where(
            m_end_local % sub == 0, zeros, out_buf[slot, m_end_local // sub]
        )

    @pl.when(num_tiles > 0)
    def _():
        pl.when(jnp.logical_not(streaming))(lambda: start_expert(group_of[0]))

        def body(i, carry):
            slot = i % 2

            @pl.when(i >= 2)
            def _():
                out_copy(i - 2, slot).wait()

            m_end_local = start_of[i + 1] - (start_of[i] - start_of[i] % sub)
            bucket = m_end_local // tiles.bucket_base
            if first_bucket:
                bucket = jnp.maximum(bucket - first_bucket, 0)
            lax.switch(
                bucket, [functools.partial(run_tile, i, slot, b) for b in buckets]
            )
            out_copy(i, slot).start()
            return carry

        lax.fori_loop(0, num_tiles, body, 0)
        for back in (2, 1):

            @pl.when(num_tiles >= back)
            def _(back=back):
                last = num_tiles - back
                out_copy(last, last % 2).wait()


def ring_replica_onehot_mlp_from_scores(
    choice: jax.Array,
    scores: jax.Array,
    hidden_states: jax.Array,
    experts_start: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array,
    w2: jax.Array,
    w2_scale: jax.Array,
    *,
    topk: int,
    scale: float,
    activation: str,
    num_groups: int,
    replicas: int,
    partner: int,
    valid_tokens: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``ring_replica_onehot_routing_from_scores`` and the grouped matmuls of
    its sorted rows (gmm_v2 with ``fuse_act=activation``, ``down_rhs=w2``,
    bf16 rows, per-channel FP8 scales), bit for bit, in one call; the caller
    checks ``onehot_mlp_applies``.

    Args:
        choice, scores, hidden_states, experts_start, topk, scale,
            num_groups, replicas, partner, valid_tokens: as
            ``ring_replica_onehot_routing_from_scores`` (``weights_dtype`` is
            the rows' dtype, ``experts_per_group`` the local experts less
            ``replicas`` and ``partner``).
        w1, w1_scale: the local experts' gate|up weights and their FP32
            scales, ``[local experts, hidden, 2 * inter]`` and ``[local
            experts, 1, 1, 2 * inter]``.
        w2, w2_scale: their down weights and scales, ``[local experts, inter,
            hidden]`` and ``[local experts, 1, 1, hidden]``.

    Returns:
        ``(combine, computed, rows)``: the routing's ``combine`` and
        ``computed`` and the MLP output of its sorted rows, ``[routes,
        hidden]``, valid on the computed prefix.
    """
    tokens, hidden = hidden_states.shape
    routes = tokens * topk
    local_experts = w1.shape[0]
    per_group = local_experts - replicas - partner
    check_onehot_routing_from_scores(
        choice,
        scores,
        topk=topk,
        num_groups=num_groups,
        experts_per_group=per_group,
        replicas=replicas,
    )
    if valid_tokens is None:
        valid_tokens = jnp.full((1,), tokens, jnp.int32)
    cfgs, vmem_limit = _configs(
        routes, hidden_states.dtype, w1, w1_scale, w2, w2_scale, activation
    )
    tiles, sub, n_out = cfgs.tiles, cfgs.dims.size_lhs_sublane, cfgs.down_size_n
    # A partner replica (the last local expert) runs no decode route.
    placement = dict(groups=num_groups, per_group=per_group, replicas=replicas)
    group = lax.div(experts_start.astype(jnp.int32), placement["per_group"]).reshape(1)
    valid = jnp.broadcast_to(
        valid_tokens.astype(jnp.int32).reshape(1, 1), (1, _round_up(tokens, 128))
    )
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    scratch_shapes = [
        pltpu.VMEM((routes + tiles.tile_m, hidden), hidden_states.dtype),
        pltpu.VMEM((2, *w1.shape[1:]), w1.dtype),
        pltpu.VMEM((2, *w1_scale.shape[1:]), jnp.float32),
        pltpu.VMEM((2, *w2.shape[1:]), w2.dtype),
        pltpu.VMEM((2, *w2_scale.shape[1:]), jnp.float32),
        pltpu.VMEM((tiles.tile_m, cfgs.out_size_n), cfgs.out_dtype),
        pltpu.VMEM((2, tiles.tile_m // sub, sub, n_out), cfgs.down_out_dtype),
        pltpu.VMEM((sub, n_out), cfgs.down_out_dtype),
        pltpu.VMEM((8, _round_up(tokens, 128)), jnp.int32),
        pltpu.SMEM((8, _round_up(tokens, 128)), jnp.int32),
        pltpu.SemaphoreType.DMA((2, W13_CHUNKS + W2_CHUNKS)),
        pltpu.SemaphoreType.DMA((2, 2)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((1,)),
    ]
    scratch_bytes = sum(
        math.prod(x.shape) * jnp.dtype(x.dtype).itemsize
        for x in scratch_shapes
        if not isinstance(x, pltpu.SemaphoreType) and x.memory_space == pltpu.VMEM
    )
    vmem_limit = min(vmem_limit, scratch_bytes + _VMEM_MARGIN)
    combine, computed, rows = pl.pallas_call(
        functools.partial(
            _onehot_mlp_kernel, placement=placement, select=(topk, scale), cfgs=cfgs
        ),
        out_shape=(
            jax.ShapeDtypeStruct((tokens, routes), hidden_states.dtype),
            jax.ShapeDtypeStruct((1, routes), jnp.int32),
            # In HBM, where the combine reads the rows: XLA would otherwise
            # place them in VMEM and copy them out after the call.
            pltpu.HBM((routes // sub, sub, n_out), hidden_states.dtype),
        ),
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM), vmem, vmem, vmem, vmem]
        + [hbm] * 4,
        out_specs=(vmem, vmem, hbm),
        scratch_shapes=scratch_shapes,
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit, disable_bounds_checks=True
        ),
        name=f"ring_onehot_mlp-g_{local_experts}-m_{routes}-k_{hidden}-n_{n_out}",
        cost_estimate=gmm_v2.get_cost_estimate(cfgs),
    )(
        group,
        choice.astype(jnp.float32),
        scores.astype(jnp.float32),
        hidden_states,
        valid,
        w1,
        w1_scale.astype(jnp.float32),
        w2,
        w2_scale.astype(jnp.float32),
    )
    return combine, computed.reshape(-1), rows.reshape(routes, n_out)
