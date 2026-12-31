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
"""The routing plan of one shard in one TensorCore kernel.

At the decode buckets the sharded plan (host.build_routing_tables_sharded and
the shard_ helpers after it) is a few hundred integers turned into tables by
about 66 separate XLA operations per layer, most shorter than 0.2 us, plus two
slab scatters the SparseCore runs ahead of the activation all-gather. Their
cost is launching, not work. This kernel reads the gathered routing payload
and writes the same integers in one launch.

Every quantity is an integer. The prefix sums, the transposes and the slab
scatter are matmuls over 0/1 matrices with the integer operand split into
bytes, so each product is exact in any matmul precision and every sum stays
below 2**24, where float32 holds integers exactly.

The per-pair matrices are [pairs, pairs], which outgrows the decode buckets;
past them chunked_routing_plan builds the same integers 128 pairs at a time
and leaves the two slab scatters to the caller (the SparseCore).

Orientation: the per-expert tables are built with the expert on sublanes and
the destination shard on lanes ([e_total, 128], lanes past ep zero), which is
the [G, ep] layout the expert kernel reads, and the per-pair tables with the
pair on lanes, the order the payload carries them in.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.fused_moe.v2.host import (
    COUNT_RECV_ALIGNED_ROWS,
    COUNT_RECV_MIRROR,
    COUNT_RECV_ROWS,
    COUNT_SELF_MIRROR,
    COUNT_SEND_ALIGNED_ROWS,
    COUNT_SEND_MIRROR,
    COUNT_SEND_ROWS,
    COUNT_VISITS,
    HIDDEN_LANE_BLOCK,
    N_COUNTS,
    ROWBLK,
    act_scale_slab_rows,
    align_up,
    off_shard_slab_row,
    pow2_shift,
    token_gather_window_rows,
)

LANES = HIDDEN_LANE_BLOCK
SUBLANES = 8
ROWBLK_SHIFT = ROWBLK.bit_length() - 1
LANE_SHIFT = pow2_shift(LANES, "lanes")
# Lane blocks of the packed per-expert output, in this order: run start,
# aligned rows and contribution offset (blocks), push destination (blocks),
# true rows; then one lane each for the slab rows, slab base and visit list.
PACKED_TABLES = 5
PACKED_ROWS_LANE = 40
PACKED_BASE_LANE = 41
PACKED_VISIT_LANE = 42
# Rows of the per-pair table (pairs on lanes): the arrival row each selection
# comes back on, its scale-mirror element, and 1 where the pair routes nowhere.
PAIR_POS = 0
PAIR_MIRROR = 1
PAIR_NOWHERE = 2
# The widest pair row and the longest slab the kernel is built for. Past them
# the per-pair matrices outgrow the decode buckets this kernel exists for.
MAX_PAIR_LANES = 256
MAX_SLAB_ROWS = 4096


class PlanShape(NamedTuple):
    ep: int
    e_total: int
    topk: int
    t_local: int
    block: int
    tile_m: int
    shard_stride: int
    scale_at: int
    count_at: int
    width: int

    @property
    def g_local(self):
        return self.e_total // self.ep

    @property
    def pairs(self):
        return self.t_local * self.topk

    @property
    def pair_lanes(self):
        return align_up(self.pairs, LANES)

    @property
    def gather_rows(self):
        return self.shard_stride + token_gather_window_rows(self.tile_m)

    @property
    def scale_rows(self):
        return act_scale_slab_rows(self.shard_stride)

    @property
    def scatter_rows(self):
        return align_up(max(self.gather_rows, self.scale_rows * LANES), LANES)


def plan_kernel_fits(shape: PlanShape) -> bool:
    """Whether this kernel is built for the shape; otherwise the XLA plan runs."""
    return (
        shape.ep == SUBLANES
        and shape.e_total % shape.ep == 0
        and shape.g_local % SUBLANES == 0
        and PACKED_TABLES * shape.ep <= PACKED_ROWS_LANE
        and shape.pair_lanes <= MAX_PAIR_LANES
        and shape.scale_at == shape.pair_lanes
        and shape.count_at - shape.scale_at == align_up(shape.t_local, LANES)
        and shape.t_local <= LANES
        and shape.scatter_rows <= MAX_SLAB_ROWS
        and shape.width % LANES == 0
        and shape.gather_rows % LANES == 0
        and shape.pairs + (ROWBLK - 1) < 2**16 // shape.ep
    )


def _bytes_for(bound):
    return max(1, (int(bound).bit_length() + 7) // 8)


def _exact_matmul(a, b01, bound, *, nt=False):
    """``a @ b01`` (or ``a @ b01.T``) for integer a in [0, bound], b01 in {0, 1}.

    Each byte of `a` is a float32 integer below 256 and so exact in any
    matmul precision; the byte products are summed in float32 and shifted
    back as integers.
    """
    dims = (((1,), (1,)), ((), ())) if nt else (((1,), (0,)), ((), ()))

    def byte_product(k):
        part = ((a >> (8 * k)) & 255).astype(jnp.float32)
        return lax.dot_general(
            part, b01, dims, preferred_element_type=jnp.float32
        ).astype(jnp.int32)

    out = byte_product(0)
    for k in range(1, _bytes_for(bound)):
        out = out + (byte_product(k) << (8 * k))
    return out


def _iota(shape, axis):
    return lax.broadcasted_iota(jnp.int32, shape, axis)


def _strict_upper(n):
    """[n, n] float32, 1 where row < column: x @ it is an exclusive prefix."""
    return (_iota((n, n), 0) < _iota((n, n), 1)).astype(jnp.float32)


def _strict_lower(n):
    """[n, n] float32, 1 where column < row: it @ x is an exclusive prefix."""
    return (_iota((n, n), 1) < _iota((n, n), 0)).astype(jnp.float32)


def _pick_lane(x, lane):
    """Column `lane` of x as [rows, 1]: a slice where the lane is static, a
    masked lane sum where it is a traced value."""
    if isinstance(lane, int):
        return x[:, lane : lane + 1]
    return jnp.sum(jnp.where(_iota(x.shape, 1) == lane, x, 0), axis=1, keepdims=True)


def _pick_sublane(x, row):
    """Row `row` of x as [1, lanes]."""
    return jnp.sum(jnp.where(_iota(x.shape, 0) == row, x, 0), axis=0, keepdims=True)


def _column_to_row(col, lanes):
    """A [n, 1] column as a [1, lanes] row (n <= lanes, the rest zero)."""
    n = col.shape[0]
    diag = _iota((n, lanes), 0) == _iota((n, lanes), 1)
    return jnp.sum(jnp.where(diag, col, 0), axis=0, keepdims=True)


def _mirror_run_tiles(run_start, run_rows, shift):
    last = run_start + jnp.maximum(run_rows, 1) - 1
    return jnp.where(run_rows > 0, (last >> shift) - (run_start >> shift) + 1, 0)


class _ExpertTables(NamedTuple):
    recv_base_t: jax.Array  # [E, 128]: receive base per (expert, shard)
    run_start_t: jax.Array  # [E, 128]: run start per (expert, token shard)
    my_run_start: jax.Array  # [G, 128]: this shard's experts' rows of it
    slab_base: jax.Array  # [G, 1]
    my_true: jax.Array  # [G, 128]: true rows of this shard's experts


def _expert_tables(s, true_t, me, rows_scratch, write_out, counts_out, packed_out):
    """The per-expert tables, from the [E, 128] rows-per-(expert, token shard)
    count table: writes the count table and the packed table through their
    (VMEM, HBM) pairs and starts each copy out as soon as it is final, and
    returns what the per-pair tables are built from."""
    counts_ref, counts_hbm = counts_out
    packed_ref, packed_hbm = packed_out
    ep, E, G, P = s.ep, s.e_total, s.g_local, s.pairs
    shift = pow2_shift(s.tile_m, "tile_m")
    first = me * G
    lane_ep = _iota((E, LANES), 1)
    aligned_t = (true_t + (ROWBLK - 1)) & jnp.int32(-ROWBLK)  # 0 past ep
    expert_rows_all = jnp.sum(aligned_t, axis=1, keepdims=True)  # [E, 1]

    run_bound = P + ROWBLK
    # Exclusive prefix over the token shards (lanes): where each run starts in
    # its expert's slab.
    run_start_t = _exact_matmul(aligned_t, _strict_upper(LANES), run_bound)
    # Exclusive prefix over the experts (sublanes), per token shard, with the
    # expert totals in lane ep: the receive base, and the slab base.
    with_totals = jnp.where(lane_ep == ep, expert_rows_all, aligned_t)
    recv_base_t = _exact_matmul_lhs01(
        _strict_lower(E), with_totals, run_bound * ep * ep
    )
    tiles_t = _mirror_run_tiles(run_start_t, aligned_t, shift)

    # This shard's own experts: rows [first, first + G) of each table.
    def mine(table):
        rows_scratch[...] = table
        return rows_scratch[pl.ds(pl.multiple_of(first, SUBLANES), G), :]

    my_true = mine(true_t)
    my_aligned = mine(aligned_t)
    my_run_start = mine(run_start_t)
    my_recv_base = mine(recv_base_t)
    my_tiles = mine(tiles_t)
    lane_g = _iota((G, LANES), 1)
    on_ep = lane_g < ep
    my_run_start = jnp.where(on_ep, my_run_start, 0)
    head = my_recv_base[0:1, :]
    group_off = jnp.where(on_ep, my_recv_base - head, 0)
    slab_base = _pick_lane(my_recv_base - head, ep)  # [G, 1]
    my_recv_base = jnp.where(on_ep, my_recv_base, 0)
    expert_rows = jnp.sum(my_aligned, axis=1, keepdims=True)  # [G, 1]

    # Contribution offsets: the regions this shard sends, per destination in
    # destination order, each region its experts in order.
    out_total = jnp.sum(my_aligned, axis=0, keepdims=True)  # [1, 128]
    contrib_base = _exact_matmul(
        jnp.broadcast_to(out_total, (SUBLANES, LANES)),
        _strict_upper(LANES),
        run_bound * G,
    )[0:1, :]
    contrib_off = jnp.where(on_ep, contrib_base + group_off, 0)

    # The count table, closed by the expert kernel's scalar core.
    lane_c = _iota((1, LANES), 1)
    is_me = (lane_c == me).astype(jnp.int32)
    other = jnp.where(lane_c < ep, 1 - is_me, 0)
    col = functools.partial(jnp.sum, axis=0, keepdims=True)
    active = jnp.sum((expert_rows > 0).astype(jnp.int32), axis=0, keepdims=True)
    count_rows = {
        COUNT_SEND_ROWS: col(my_true) * other,
        COUNT_RECV_ROWS: is_me * (col(true_t) - col(my_true)),
        COUNT_SEND_ALIGNED_ROWS: col(my_aligned) * other,
        COUNT_RECV_ALIGNED_ROWS: is_me * (col(aligned_t) - col(my_aligned)),
        COUNT_VISITS: is_me * active,
        COUNT_SEND_MIRROR: col(my_tiles) * other,
        COUNT_RECV_MIRROR: is_me * (col(tiles_t) - col(my_tiles)),
        COUNT_SELF_MIRROR: is_me * col(my_tiles),
    }
    sub_c = _iota((N_COUNTS, LANES), 0)
    counts = jnp.zeros((N_COUNTS, LANES), jnp.int32)
    for row, value in count_rows.items():
        counts = jnp.where(sub_c == row, value, counts)
    counts_ref[...] = counts
    write_out(counts_ref, counts_hbm)

    # The visit list: experts with rows, most rows first, ties by index.
    key = _iota((G, 1), 0) - expert_rows * G  # [G, 1], all distinct
    key_row = _column_to_row(key, LANES)  # [1, 128]
    real = _iota((1, LANES), 1) < G
    rank = jnp.sum(
        jnp.where(real & (key_row < key), 1, 0), axis=1, keepdims=True
    )  # [G, 1]
    rank_row = jnp.where(real, _column_to_row(rank, LANES), -1)
    perm = jnp.sum(
        jnp.where(rank_row == _iota((G, LANES), 0), _iota((G, LANES), 1), 0),
        axis=1,
        keepdims=True,
    )
    visit = jnp.minimum(perm, G - 1)

    # The five [G, ep] tables side by side, then placed 8 lanes apart.
    tables = jnp.concatenate(
        [
            my_run_start >> ROWBLK_SHIFT,
            jnp.where(on_ep, my_aligned, 0) >> ROWBLK_SHIFT,
            contrib_off >> ROWBLK_SHIFT,
            my_recv_base >> ROWBLK_SHIFT,
            jnp.where(on_ep, my_true, 0),
        ],
        axis=1,
    )  # [G, 5 * 128]
    src_lane = _iota((PACKED_TABLES * LANES, LANES), 0)
    dst_lane = _iota((PACKED_TABLES * LANES, LANES), 1)
    lane_in = src_lane & (LANES - 1)
    table_of = src_lane >> LANE_SHIFT
    place = (
        (lane_in < ep) & (dst_lane == (table_of << pow2_shift(ep, "ep")) + lane_in)
    ).astype(jnp.float32)
    packed = _exact_matmul(tables, place, run_bound * ep * E)
    packed = jnp.where(lane_g == PACKED_ROWS_LANE, expert_rows, packed)
    packed = jnp.where(lane_g == PACKED_BASE_LANE, slab_base, packed)
    packed = jnp.where(lane_g == PACKED_VISIT_LANE, visit, packed)
    packed_ref[...] = packed
    write_out(packed_ref, packed_hbm)
    return _ExpertTables(recv_base_t, run_start_t, my_run_start, slab_base, my_true)


def _plan_kernel(
    s: PlanShape,
    me_ref,
    ex_hbm,
    packed_hbm,
    counts_hbm,
    pos_ref,
    gather_hbm,
    scale_hbm,
    rows_scratch,
    ex_ref,
    packed_ref,
    counts_ref,
    gather_ref,
    scale_ref,
    sems,
):
    ep, E, G, K, P, PL = s.ep, s.e_total, s.g_local, s.topk, s.pairs, s.pair_lanes
    shift = pow2_shift(s.tile_m, "tile_m")
    me = me_ref[0, 0]
    first = me * G
    # The payload is read from HBM, and the tables the expert kernel reads
    # are written to HBM, by the kernel's own DMAs: as VMEM operands each was
    # a copy between memory spaces of its own, waited on in series.
    pltpu.sync_copy(ex_hbm, ex_ref)
    out_copies = []

    def write_out(vm, hbm):
        copy = pltpu.make_async_copy(vm, hbm, sems.at[len(out_copies)])
        copy.start()
        out_copies.append(copy)

    # The payload arrives lane-dense, source shard i's row as rows
    # [i * W, i * W + W) of 128 lanes; a strided load gathers each 128-pair
    # chunk of every shard.
    W = s.width // LANES
    pairs = jnp.concatenate(
        [ex_ref[pl.ds(c, ep, stride=W), :] for c in range(PL // LANES)], axis=1
    )  # [ep, PL]: shard s's pairs on row s
    valid = _iota((1, PL), 1) < P

    # Rows per (expert, token shard): the payload's own per-expert counts
    # (layer._pack_routing_exchange; a pair routed nowhere is in none), read
    # like the pairs and transposed. E is a multiple of 8 (plan_kernel_fits),
    # so dropping the lane padding is a sublane slice.
    C = s.count_at // LANES
    rows = jnp.concatenate(
        [ex_ref[pl.ds(C + c, ep, stride=W), :] for c in range(pl.cdiv(E, LANES))],
        axis=1,
    )  # [ep, E rounded up to lanes]: shard s's counts on row s
    true_t = jnp.concatenate(
        [rows, jnp.zeros((LANES - ep, rows.shape[1]), jnp.int32)], axis=0
    ).T[:E]
    t = _expert_tables(
        s,
        true_t,
        me,
        rows_scratch,
        write_out,
        (counts_ref, counts_hbm),
        (packed_ref, packed_hbm),
    )
    recv_base_t, run_start_t = t.recv_base_t, t.run_start_t
    my_run_start, slab_base = t.my_run_start, t.slab_base

    # Earlier pairs with the same expert, for every pair on lanes: x @ upper.
    upper = _strict_upper(PL)

    # This shard's own pairs: the arrival row and the mirror element each
    # selection comes back on.
    my_pairs = _pick_sublane(pairs, me)  # [1, PL]
    hit = (my_pairs == _iota((E, PL), 0)) & valid  # [E, PL]
    hit_f = hit.astype(jnp.float32)
    earlier = jnp.dot(hit_f, upper, preferred_element_type=jnp.float32).astype(
        jnp.int32
    )
    rank_in_expert = jnp.sum(jnp.where(hit, earlier, 0), axis=0, keepdims=True)
    recv_me = _pick_lane(recv_base_t, me)  # [E, 1]
    start_me = _pick_lane(run_start_t, me)
    mirror_base = ((recv_me >> shift) + 2 * _iota((E, 1), 0)) * s.tile_m + (
        start_me & (s.tile_m - 1)
    )
    pos = jnp.sum(jnp.where(hit, recv_me, 0), axis=0, keepdims=True) + rank_in_expert
    mirror = (
        jnp.sum(jnp.where(hit, mirror_base, 0), axis=0, keepdims=True) + rank_in_expert
    )
    # A pair routed nowhere (expert e_total) looks up nothing, so both tables
    # hold its rank among such pairs of its own routing block.
    nowhere = (my_pairs == E) & valid
    block_shift = pow2_shift(s.block, "routing block")
    same_block = (
        (_iota((PL, PL), 0) < _iota((PL, PL), 1))
        & ((_iota((PL, PL), 0) >> block_shift) == (_iota((PL, PL), 1) >> block_shift))
    ).astype(jnp.float32)
    nowhere_rank = jnp.dot(
        jnp.broadcast_to(nowhere.astype(jnp.float32), (SUBLANES, PL)),
        same_block,
        preferred_element_type=jnp.float32,
    ).astype(jnp.int32)[0:1, :]
    pos = jnp.where(nowhere, nowhere_rank, pos)
    mirror = jnp.where(nowhere, nowhere_rank, mirror)
    sub_p = _iota((SUBLANES, PL), 0)
    pos_ref[...] = jnp.where(
        sub_p == PAIR_POS,
        pos,
        jnp.where(
            sub_p == PAIR_MIRROR,
            mirror,
            jnp.where(sub_p == PAIR_NOWHERE, nowhere.astype(jnp.int32), 0),
        ),
    )

    # Every shard's pairs on this shard's experts: the slab row each computes
    # on, and that row's token number and activation scale. Slab row r is
    # lane r % 128 of block r // 128, so [r == row] factors into a one-hot of
    # the lane, shared by every block, and a mask of the pairs in each block:
    # the scatter is one [blocks * values, pairs] @ [lanes, pairs].T matmul per
    # source shard, rather than a [slab rows, pairs] one-hot per shard.
    expert_g = _iota((G, PL), 0) + first
    token_sub = _iota((LANES, PL), 0)
    token_of_lane = ((_iota((1, PL), 1).astype(jnp.float32) + 0.5) * (1.0 / K)).astype(
        jnp.int32
    )
    spread = (token_sub == token_of_lane).astype(jnp.float32)  # [128, PL]
    value_sub = _iota((SUBLANES, LANES), 0)
    blocks = s.scatter_rows // LANES
    gathered = jnp.zeros((blocks * SUBLANES, LANES), jnp.int32)
    for src in range(ep):
        hit = (pairs[src : src + 1, :] == expert_g) & valid  # [G, PL]
        earlier = jnp.dot(
            hit.astype(jnp.float32), upper, preferred_element_type=jnp.float32
        ).astype(jnp.int32)
        base = slab_base + _pick_lane(my_run_start, src)  # [G, 1]
        row = jnp.sum(jnp.where(hit, base + earlier, 0), axis=0, keepdims=True)
        on_me = jnp.sum(hit.astype(jnp.int32), axis=0, keepdims=True) > 0
        row = jnp.where(on_me, row, -1)  # [1, PL]
        # Per token (lanes): its number in bytes 0-1, its scale bits in 2-5.
        token = src * s.t_local + _iota((SUBLANES, LANES), 1)
        bits_at = src * W + s.scale_at // LANES
        bits = ex_ref[bits_at : bits_at + 1, :]
        per_token = jnp.where(
            value_sub < 2,
            (token >> (8 * value_sub)) & 255,
            jnp.where(value_sub < 6, (bits >> (8 * (value_sub - 2))) & 255, 0),
        ).astype(jnp.float32)
        per_pair = jnp.dot(per_token, spread, preferred_element_type=jnp.float32)
        onto_lane = (token_sub == (row & (LANES - 1))).astype(jnp.float32)
        block_of = row >> LANE_SHIFT  # -1 for a pair off this shard
        per_block = jnp.concatenate(
            [jnp.where(block_of == b, per_pair, 0.0) for b in range(blocks)], axis=0
        )  # [blocks * 8, PL]
        gathered = gathered + lax.dot_general(
            per_block,
            onto_lane,
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.int32)
    lane = _iota((1, LANES), 1)
    for b in range(blocks):
        byte = [gathered[b * SUBLANES + k : b * SUBLANES + k + 1, :] for k in range(6)]
        live = b * LANES + lane < s.shard_stride
        if b < s.gather_rows // LANES:
            token_row = jnp.where(live, byte[0] + (byte[1] << 8), 0)
            token_row = jnp.clip(token_row, 0, max(s.ep * s.t_local - 1, 0))
            gather_ref[b : b + 1, :] = token_row
        if b < s.scale_rows:
            bits_row = byte[2] | (byte[3] << 8) | (byte[4] << 16) | (byte[5] << 24)
            bits_row = jnp.where(live, bits_row, 0)
            scale_ref[b : b + 1, :] = pltpu.bitcast(bits_row, jnp.float32)
    write_out(gather_ref, gather_hbm)
    write_out(scale_ref, scale_hbm)
    for copy in out_copies:
        copy.wait()


def _exact_matmul_lhs01(lhs01, b, bound):
    """``lhs01 @ b`` for lhs01 in {0, 1} and integer b in [0, bound]."""

    def byte_product(k):
        part = ((b >> (8 * k)) & 255).astype(jnp.float32)
        return jnp.dot(lhs01, part, preferred_element_type=jnp.float32).astype(
            jnp.int32
        )

    out = byte_product(0)
    for k in range(1, _bytes_for(bound)):
        out = out + (byte_product(k) << (8 * k))
    return out


class PlanOutputs(NamedTuple):
    packed: jax.Array
    pair_table: jax.Array
    count_lanes: jax.Array
    kernel_tables: tuple
    token_gather: jax.Array
    scale_slab: jax.Array
    expert_rows: jax.Array
    slab_base: jax.Array
    visit: jax.Array
    counts: jax.Array
    pos: jax.Array
    mirror_pos: jax.Array


@functools.cache
def _build(shape: PlanShape, interpret: bool):
    s = shape
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    shapes = dict(
        packed=((s.g_local, LANES), jnp.int32),
        counts=((N_COUNTS, LANES), jnp.int32),
        gather=((s.gather_rows // LANES, LANES), jnp.int32),
        scale=((s.scale_rows, LANES), jnp.float32),
    )
    return pl.pallas_call(
        functools.partial(_plan_kernel, s),
        in_specs=[smem, hbm],
        out_specs=[hbm, hbm, vmem, hbm, hbm],
        out_shape=[
            pltpu.HBM(*shapes["packed"]),
            pltpu.HBM(*shapes["counts"]),
            jax.ShapeDtypeStruct((SUBLANES, s.pair_lanes), jnp.int32),
            pltpu.HBM(*shapes["gather"]),
            pltpu.HBM(*shapes["scale"]),
        ],
        scratch_shapes=[
            pltpu.VMEM((s.e_total, LANES), jnp.int32),
            pltpu.VMEM((s.ep * s.width // LANES, LANES), jnp.int32),
            pltpu.VMEM(*shapes["packed"]),
            pltpu.VMEM(*shapes["counts"]),
            pltpu.VMEM(*shapes["gather"]),
            pltpu.VMEM(*shapes["scale"]),
            pltpu.SemaphoreType.DMA((4,)),
        ],
        interpret=interpret,
        name="moe_routing_plan",
    )


def routing_plan(exchange, rank, shape: PlanShape, *, interpret=False) -> PlanOutputs:
    """Every routing table one shard's expert kernel and combine read.

    exchange is the gathered [ep, width] payload (layer._pack_routing_exchange
    rows), rank this shard's [1, 1] index. The outputs equal the sharded XLA
    plan's, except the scale slab's elements past the slab's last row, which
    nothing reads and which are zero here.
    """
    s = shape
    ep = s.ep
    # Both 128-lane views are the same bytes as the gathered payload and the
    # flat token gather, so neither reshape moves data.
    payload = exchange.reshape(s.ep * s.width // LANES, LANES)
    packed, counts, pos, gather, scale = _build(s, interpret)(
        rank, pltpu.with_memory_space_constraint(payload, pltpu.HBM)
    )

    def table(k):
        return packed[:, k * ep : (k + 1) * ep]

    kernel_tables = (table(0), table(1), table(2), table(3), table(4))
    return PlanOutputs(
        packed=packed,
        pair_table=pos,
        count_lanes=counts,
        kernel_tables=kernel_tables,
        token_gather=gather.reshape(s.gather_rows),
        scale_slab=scale,
        expert_rows=packed[:, PACKED_ROWS_LANE],
        slab_base=packed[:, PACKED_BASE_LANE],
        visit=packed[:, PACKED_VISIT_LANE],
        counts=counts[:, :ep],
        pos=pos[PAIR_POS, : s.pairs].reshape(s.t_local, s.topk),
        mirror_pos=pos[PAIR_MIRROR, : s.pairs].reshape(s.t_local, s.topk),
    )


def chunked_plan_fits(shape: PlanShape) -> bool:
    """Whether chunked_routing_plan is built for the shape (prefill buckets)."""
    s = shape
    return (
        s.ep == SUBLANES
        and s.e_total % LANES == 0
        # An expert id's lane tile, e_total's (routed nowhere) included, is a
        # sublane of one tile.
        and s.e_total // LANES < SUBLANES
        and s.e_total % s.ep == 0
        and s.g_local % SUBLANES == 0
        and s.g_local <= LANES
        and PACKED_TABLES * s.ep <= PACKED_ROWS_LANE
        and s.t_local > LANES
        and s.pairs % LANES == 0
        and s.pairs // LANES <= LANES
        and s.block % LANES == 0
        # The mirror offset of an expert's run, tile_m added, is one byte.
        and 2 * s.tile_m <= 256
        and s.scale_at == s.pairs
        and s.count_at - s.scale_at == align_up(s.t_local, LANES)
        and s.width % LANES == 0
        and off_shard_slab_row(s.shard_stride, s.ep) < 2**24
    )


def _byte_rows(value, n_bytes):
    """[8 * n_bytes, 128] bf16: the bytes of an [8, 128] integer tile, low first."""
    return jnp.concatenate(
        [(value >> (8 * k)) & 255 for k in range(n_bytes)], axis=0
    ).astype(jnp.bfloat16)


def _chunked_plan_kernel(
    s: PlanShape,
    me_ref,
    ex_hbm,
    packed_hbm,
    counts_hbm,
    pair_hbm,
    slab_hbm,
    bits_hbm,
    rows_scratch,
    pairs_ref,
    count_rows_ref,
    scale_rows_ref,
    own_t_ref,
    carry_ref,
    one_b_ref,
    spread_ref,
    packed_ref,
    counts_ref,
    flags_ref,
    flags_sm,
    pair_ref,
    slab_ref,
    bits_ref,
    sems,
):
    ep, E, G, K, P = s.ep, s.e_total, s.g_local, s.topk, s.pairs
    W = s.width // LANES
    NC = P // LANES  # 128-pair chunks per shard
    NCP = align_up(NC, SUBLANES)
    NT = align_up(s.t_local, LANES) // LANES  # 128-token rows per shard
    NA = E // LANES  # lane tiles of an expert id; e_total is tile NA, lane 0
    tm = s.tile_m
    me = me_ref[0, 0]
    first = me * G
    count_row = s.count_at // LANES
    scale_row = s.scale_at // LANES
    # The count sections first: the per-expert tables need only them, and
    # are built while the pairs arrive.
    copies_in = {}
    for what, src_row, dst, rows, sem in (
        ("counts", count_row, count_rows_ref, SUBLANES, 0),
        ("pairs", 0, pairs_ref, NCP, 1),
        ("scales", scale_row, scale_rows_ref, align_up(NT, SUBLANES), 1),
    ):
        n = {"counts": NA, "pairs": NC, "scales": NT}[what]
        for src in range(ep):
            copy = pltpu.make_async_copy(
                ex_hbm.at[pl.ds(src * W + src_row, n)],
                dst.at[pl.ds(src * rows, n)],
                sems.at[sem],
            )
            copy.start()
            copies_in.setdefault(what, []).append(copy)
    for copy in copies_in["counts"]:
        copy.wait()
    out_copies = []

    def write_out(vm, hbm):
        copy = pltpu.make_async_copy(vm, hbm, sems.at[2 + len(out_copies)])
        copy.start()
        out_copies.append(copy)

    # Rows per (expert, token shard), from the payload's own count section:
    # [source, expert] transposed to [expert, source].
    count_rows = jnp.concatenate(
        [count_rows_ref[pl.ds(a, ep, stride=SUBLANES), :] for a in range(NA)], axis=1
    )  # [ep, E]
    true_t = jnp.transpose(
        jnp.concatenate([count_rows, jnp.zeros((LANES - ep, E), jnp.int32)], axis=0)
    )  # [E, 128]
    t = _expert_tables(
        s,
        true_t,
        me,
        rows_scratch,
        write_out,
        (counts_ref, counts_hbm),
        (packed_ref, packed_hbm),
    )
    # Pairs each source shard routes to this shard's experts, for the scalar
    # core to skip the shards that route none here.
    flags_ref[...] = jnp.broadcast_to(
        jnp.sum(t.my_true, axis=0, keepdims=True), (SUBLANES, LANES)
    )
    flags_copy = pltpu.make_async_copy(flags_ref, flags_sm, sems.at[0])
    flags_copy.start()

    # This shard's own pairs: the arrival row each comes back on, its
    # expert's receive base plus its rank among the shard's earlier pairs
    # with that expert (a pair routed nowhere: its rank among such pairs of
    # its routing block). Chunk by chunk, the rank within the chunk is a
    # pair-against-pair compare and the earlier chunks are a carried count
    # per expert, kept with the bases in an [expert // 128, expert % 128]
    # tile; the lookup is that tile's bytes times the one-hot of
    # expert % 128, picked at sublane expert // 128. The mirror element is the
    # arrival row moved to the expert's mirror tile, a looked-up offset.
    for copy in copies_in["pairs"] + copies_in["scales"]:
        copy.wait()
    own = pairs_ref[pl.ds(pl.multiple_of(me * NCP, SUBLANES), NCP), :]
    own_t_ref[...] = jnp.transpose(
        jnp.concatenate([own, jnp.zeros((LANES - NCP, LANES), jnp.int32)], axis=0)
    )  # [128, 128]: chunk c's pairs down column c
    # Lane `me` of the receive bases and run starts, as rows of experts:
    # [8, 128] one-hot of lane me times each table's bytes, transposed.
    pick_me = (_iota((SUBLANES, LANES), 1) == me).astype(jnp.bfloat16)

    def lane_me(table, bound):
        return functools.reduce(
            lambda acc, k: acc
            + (
                lax.dot_general(
                    pick_me,
                    ((table >> (8 * k)) & 255).astype(jnp.bfloat16),
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                ).astype(jnp.int32)
                << (8 * k)
            ),
            range(_bytes_for(bound)),
            0,
        )  # [8, E], every row the same

    n_pos = _bytes_for(P + (ROWBLK - 1) * E)
    recv_row = lane_me(t.recv_base_t, P + (ROWBLK - 1) * E)
    # mirror - arrival row = 2 * tile_m * expert + mirror_off - tile_m.
    off_row = lane_me(t.run_start_t & (tm - 1), tm - 1) - (recv_row & (tm - 1)) + tm
    sub8 = _iota((SUBLANES, LANES), 0)
    recv_tile, off_tile = (
        functools.reduce(
            lambda tile, a: jnp.where(
                sub8 == a, row[:, a * LANES : (a + 1) * LANES], tile
            ),
            range(NA),
            jnp.zeros((SUBLANES, LANES), jnp.int32),
        )
        for row in (recv_row, off_row)
    )
    off_bytes = _byte_rows(off_tile, 1)
    nowhere_cell = (sub8 == NA) & (_iota((SUBLANES, LANES), 1) == 0)
    sub128 = _iota((LANES, LANES), 0)
    earlier = sub128 < _iota((LANES, LANES), 1)
    # The carried counts first, so that no chunk's lookup waits on the
    # previous chunk's count coming out of the MXU.
    carry = jnp.zeros((SUBLANES, LANES), jnp.int32)
    for c in range(NC):
        if c % (s.block // LANES) == 0:
            carry = jnp.where(nowhere_cell, 0, carry)
        carry_ref[c] = carry
        x = own[c : c + 1, :]
        one_b = (sub128 == (x & (LANES - 1))).astype(jnp.bfloat16)
        one_b_ref[c] = one_b
        carry = carry + lax.dot_general(
            (sub8 == (x >> LANE_SHIFT)).astype(jnp.bfloat16),
            one_b,
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.int32)
    for c in range(NC):
        x = own[c : c + 1, :]
        rank = jnp.sum(
            ((own_t_ref[:, c : c + 1] == x) & earlier).astype(jnp.int32),
            axis=0,
            keepdims=True,
        )
        one_a = sub8 == (x >> LANE_SHIFT)
        tiles = jnp.concatenate(
            [_byte_rows(recv_tile + carry_ref[c], n_pos), off_bytes]
        )
        looked = jnp.dot(
            tiles, one_b_ref[c], preferred_element_type=jnp.float32
        ).astype(jnp.int32)
        picked = [
            jnp.sum(
                jnp.where(one_a, looked[k * SUBLANES : (k + 1) * SUBLANES], 0),
                axis=0,
                keepdims=True,
            )
            for k in range(n_pos + 1)
        ]
        pos = functools.reduce(
            lambda acc, k: acc + (picked[k] << (8 * k)), range(n_pos), rank
        )
        pair_ref[0, c : c + 1, :] = pos
        pair_ref[1, c : c + 1, :] = jnp.where(
            x == E, pos, pos + 2 * tm * x + picked[n_pos] - tm
        )
    write_out(pair_ref, pair_hbm)

    # Every shard's pairs on this shard's experts: the row of this shard's
    # slab each computes on, its expert's slab base plus the run start of its
    # source plus its rank among the source's earlier pairs with its expert.
    # One [G, 128] @ [128, 256] matmul per chunk gives each expert's earlier
    # pairs in the chunk (strict upper half) and its total (ones). The pair's
    # row + 1 is the one nonzero term of its column; 0 means another shard.
    # Each pair also takes its token's activation scale bits, for the scale
    # slab's scatter: K chunks are one row of 128 tokens, and the m-th chunk
    # of a row reads it through the m-th of K fixed spreading one-hots, so
    # one matmul per source spreads the bytes of every token row.
    spread_ref[...] = jnp.concatenate(
        [sub128 == ((m * LANES + _iota((LANES, LANES), 1)) // K) for m in range(K)],
        axis=1,
    ).astype(jnp.bfloat16)
    flags_copy.wait()
    sentinel = off_shard_slab_row(s.shard_stride, ep) - me * s.shard_stride
    rank_and_count = jnp.concatenate(
        [earlier, jnp.ones((LANES, LANES), jnp.bool_)], axis=1
    ).astype(jnp.bfloat16)
    sub_g = _iota((G, LANES), 0)
    NT8 = align_up(NT, SUBLANES)
    for src in range(ep):
        rows = pl.ds(src * NCP, NC)

        @pl.when(flags_sm[0, src] > 0)
        def _(src=src):
            base = (t.slab_base + _pick_lane(t.my_run_start, src) + 1).astype(
                jnp.float32
            )  # [G, 1]
            carry = jnp.zeros((G, LANES), jnp.float32)
            for c0 in range(0, NC, SUBLANES):
                n = min(SUBLANES, NC - c0)
                xs = pairs_ref[pl.ds(src * NCP + c0, n), :]
                hits = jnp.concatenate(
                    [sub_g == xs[j : j + 1, :] - first for j in range(n)], axis=0
                )  # [n * G, 128]
                both = jnp.dot(
                    hits.astype(jnp.bfloat16),
                    rank_and_count,
                    preferred_element_type=jnp.float32,
                )
                out = []
                for j in range(n):
                    hit = hits[j * G : (j + 1) * G]
                    part = both[j * G : (j + 1) * G]
                    row = jnp.sum(
                        jnp.where(hit, part[:, :LANES] + base + carry, 0.0),
                        axis=0,
                        keepdims=True,
                    )
                    carry = carry + part[:, LANES:]
                    out.append(
                        jnp.where(row == 0.0, sentinel, row.astype(jnp.int32) - 1)
                    )
                slab_ref[pl.ds(src * NCP + c0, n), :] = jnp.concatenate(out, axis=0)
            token_rows = scale_rows_ref[pl.ds(src * NT8, NT8), :]
            spread = jnp.dot(
                _byte_rows(token_rows, 4),
                spread_ref[...],
                preferred_element_type=jnp.float32,
            ).astype(jnp.int32)  # [4 * NT8, K * 128]: (byte, token row) x (m, pair)
            for m in range(K):
                block = spread[:, m * LANES : (m + 1) * LANES]
                bits = functools.reduce(
                    lambda acc, k: acc | (block[k * NT8 : (k + 1) * NT8] << (8 * k)),
                    range(1, 4),
                    block[:NT8],
                )  # [NT8, 128]: chunk K * q + m on row q
                n_m = -(-(NC - m) // K)
                bits_ref[pl.ds(src * NCP + m, n_m, stride=K), :] = bits[:n_m]

        @pl.when(flags_sm[0, src] == 0)
        def _(rows=rows):
            slab_ref[rows, :] = jnp.full((NC, LANES), sentinel, jnp.int32)
            bits_ref[rows, :] = jnp.zeros((NC, LANES), jnp.int32)

    write_out(slab_ref, slab_hbm)
    write_out(bits_ref, bits_hbm)
    for copy in out_copies:
        copy.wait()


class ChunkedPlanOutputs(NamedTuple):
    packed: jax.Array
    count_lanes: jax.Array
    slab_row: jax.Array
    pair_scale_bits: jax.Array
    pos: jax.Array
    mirror_pos: jax.Array


@functools.cache
def _build_chunked(shape: PlanShape, interpret: bool):
    s = shape
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    nc = s.pairs // LANES
    ncp = align_up(nc, SUBLANES)
    nt8 = align_up(align_up(s.t_local, LANES) // LANES, SUBLANES)
    packed = ((s.g_local, LANES), jnp.int32)
    counts = ((N_COUNTS, LANES), jnp.int32)
    pair = ((2, nc, LANES), jnp.int32)
    per_pair = ((s.ep * ncp, LANES), jnp.int32)
    return pl.pallas_call(
        functools.partial(_chunked_plan_kernel, s),
        in_specs=[smem, hbm],
        out_specs=[hbm] * 5,
        out_shape=[
            pltpu.HBM(*packed),
            pltpu.HBM(*counts),
            pltpu.HBM(*pair),
            pltpu.HBM(*per_pair),
            pltpu.HBM(*per_pair),
        ],
        scratch_shapes=[
            pltpu.VMEM((s.e_total, LANES), jnp.int32),
            pltpu.VMEM((s.ep * ncp, LANES), jnp.int32),
            pltpu.VMEM((s.ep * SUBLANES, LANES), jnp.int32),
            pltpu.VMEM((s.ep * nt8, LANES), jnp.int32),
            pltpu.VMEM((LANES, LANES), jnp.int32),
            pltpu.VMEM((nc, SUBLANES, LANES), jnp.int32),
            pltpu.VMEM((nc, LANES, LANES), jnp.bfloat16),
            pltpu.VMEM((LANES, s.topk * LANES), jnp.bfloat16),
            pltpu.VMEM(*packed),
            pltpu.VMEM(*counts),
            pltpu.VMEM((SUBLANES, LANES), jnp.int32),
            pltpu.SMEM((SUBLANES, LANES), jnp.int32),
            pltpu.VMEM(*pair),
            pltpu.VMEM(*per_pair),
            pltpu.VMEM(*per_pair),
            pltpu.SemaphoreType.DMA((7,)),
        ],
        interpret=interpret,
        name="moe_routing_plan_chunked",
    )


def chunked_routing_plan(
    exchange, rank, shape: PlanShape, *, interpret=False
) -> ChunkedPlanOutputs:
    """routing_plan's tables at the prefill buckets, where its per-pair
    matrices do not fit: the per-expert tables, this shard's arrival and
    mirror rows, and for every shard's pairs the slab row (local_slab_rows:
    rebased onto this shard's slab, the off-shard sentinel elsewhere) and the
    token's activation scale bits, for the caller's slab scatters. Every
    integer equals the sharded XLA plan's, except the scale bits of pairs
    off this shard, which the scatter drops.
    """
    s = shape
    payload = exchange.reshape(s.ep * s.width // LANES, LANES)
    packed, counts, pair, slab, bits = _build_chunked(s, interpret)(
        rank, pltpu.with_memory_space_constraint(payload, pltpu.HBM)
    )

    def flat(per_pair):
        return per_pair.reshape(s.ep, -1)[:, : s.pairs].reshape(-1)

    return ChunkedPlanOutputs(
        packed=packed,
        count_lanes=counts,
        slab_row=flat(slab),
        pair_scale_bits=flat(bits),
        pos=pair[0].reshape(s.t_local, s.topk),
        mirror_pos=pair[1].reshape(s.t_local, s.topk),
    )
