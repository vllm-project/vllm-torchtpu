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
"""SparseCore dispatch of the capacity exchange's fp8 token rows.

The capacity exchange sends each token row that reaches a member once, the
receiver copies its routes' rows into route order, and only then can the
expert kernel start. Here a SparseCore kernel sends one row per route straight
into the sender's region of the receiver's buffer, at a row the sender plans
from its own routing (`sc_local_send_plan`; `local_route_plan` maps the
receiver's route order to these rows): local expert by local expert
("waves"), each wave signalling its own DMA semaphore in the receiver's
TensorCore memory. The SC kernel exits as soon as its DMAs are issued, so a
TensorCore kernel can compute on the waves that have landed while later ones
are in flight.

Protocol, per call:
- The receive buffer and the wave semaphores are outputs of the dispatch
  kernel, so they are a member's only once its kernel runs: a barrier over
  the members (barrier semaphore with a collective id) keeps peers from
  writing earlier.
- A count-based barrier is exact only if every member hears from every other
  member in every call: one that expects nothing from a peer could otherwise
  finish, enter the next call and signal its barrier while the peer still
  counts this one. A member that has no route for a peer therefore sends it
  one sentinel row on the extra semaphore ``num_waves``, into a row past the
  routes' rows.
- Mosaic puts a DMA's send semaphore on its source's core type, so the send
  semaphore is an SC semaphore, output by the dispatch kernel and waited for
  every row sent by `sc_drain`, which also holds the source rows alive. XLA
  drops a kernel whose result nothing reads and frees the source rows after
  their last reader: `after_drain` makes the consumer's result read the
  drain's.
- The consumer waits ``group_sizes[e]`` rows on wave semaphore ``e`` and
  ``sentinels`` rows on semaphore ``num_waves`` (`local_route_plan`'s), one
  row's bytes per row.
"""

import functools
from typing import NamedTuple, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen3_5.experimental.kernels.exchange_plan import (
    _divider,
    _sublane_scan_excl,
)

logger = init_logger(__name__)

I32 = jnp.int32
# Header words of a send table ([#sends, 0, ...]); the sends follow, so the
# table stays whole 16-word SMEM rows.
TABLE_HEADER = 16
# A send packs (wave, destination - this member mod members, source token,
# landing row) high to low, so that sorting the words orders the sends. The
# waves take the bits below the sign: local experts and the sentinel wave.
_LAND_BITS = 15
_SRC_BITS = 7
_DST_BITS = 4
_WAVE_BITS = 5
_SRC_SHIFT = _LAND_BITS
_DST_SHIFT = _SRC_SHIFT + _SRC_BITS
_WAVE_SHIFT = _DST_SHIFT + _DST_BITS
# Mosaic's tensor core axis of the wave semaphores' memory.
_TC_AXIS = "tc"
_SUBLANES = 8
_LANES = 128
_HALF = _LANES // 2
_EMPTY_WORD = -1 << 16
# A local expert's bins: one per destination, padded to a multiple of 8.
_COUNTERS = 8
# A table slot (< 1024: sends and sentinels) below the landing row.
_SLOT_BITS = 10


def sc_dispatch_supported(
    *, num_members: int, num_tokens: int, local_num_experts: int, recv_rows: int
) -> bool:
    """Whether a send packs into one word: sentinel rows included, the
    landing rows, tokens, members and waves fit their fields."""
    return (
        recv_rows + num_members <= 1 << _LAND_BITS
        and num_tokens <= 1 << _SRC_BITS
        and num_members <= 1 << _DST_BITS
        and local_num_experts + 1 <= 1 << _WAVE_BITS
    )


def recv_buffer_rows(recv_rows: int, num_members: int) -> int:
    """Rows of the receive buffer: ``recv_rows`` route rows, then one sentinel
    row per member, rounded up to whole 16-row groups."""
    return pl.cdiv(recv_rows + num_members, 16) * 16


def _send_plan_kernel(
    ep_ref,
    fits_ref,
    words_ref,
    table_ref,
    mine_ref,
    *,
    num_members,
    local_num_experts,
    tp_size,
    recv_rows,
    region_rows,
):
    """`sc_local_send_plan`'s table: ``words_ref`` [1, K, S] holds this
    member's routes, and a bin's base row at its destination follows from
    them alone: the start of this member's region (``region_rows`` rows per
    member), then its routes there of lower local experts. ``fits_ref`` is
    1: whole-group sizes never overflow."""
    _, topk, num_tokens = words_ref.shape
    num_local = local_num_experts
    ranks = num_members * tp_size
    rank_of = _divider(num_local, ranks * num_local)
    tp_of = _divider(tp_size, ranks)
    assert rank_of is not None and tp_of is not None  # sc_local_send_plan checked
    # A (local expert, destination - this member mod members) bin is row
    # local * dst_pad + rot of the bins: the bins in send order.
    dst_pad = -(-num_members // _COUNTERS) * _COUNTERS
    bins = -(-num_local * dst_pad // 16) * 16
    ep = ep_ref[0]
    me = ep // tp_size
    # A 0 in fits_ref would match no TP rank: nothing would be computed.
    my_tp = jnp.where(fits_ref[0] != 0, ep % tp_size, -1)

    def decode(word):
        ids = word >> 16
        routed = (ids >= 0) & (ids < ranks * num_local)
        rank = rank_of(jnp.where(routed, ids, 0))
        dest = tp_of(rank)
        computed = routed & (rank - dest * tp_size == my_tp)
        rot = dest - me
        return (
            computed,
            ids - rank * num_local,
            jnp.where(rot < 0, rot + num_members, rot),
        )

    def iota(shape, axis):
        return lax.broadcasted_iota(I32, shape, axis)

    shape = (_SUBLANES, _LANES)
    row = iota(shape, 0)
    lane = iota(shape, 1)
    upper = lane >= _HALF
    # Past half a lane row of tokens, one k's routes per row of [16, 128];
    # up to it, two k's per row of [8, 128].
    wide = num_tokens > _HALF
    mshape = (2 * _SUBLANES, _LANES) if wide else shape
    mrow = iota(mshape, 0)

    # This member's routes. Per route: its bin, and the token's routes of
    # lower k in the bin.
    if wide:
        # Route k of token t at row k, lane t.
        num_rows = topk
        mine_ref[...] = jnp.full(mshape, _EMPTY_WORD, I32)
        mine_ref[:topk, :num_tokens] = words_ref[0]
        computed, local, rot = decode(mine_ref[...])
        col = jnp.where(computed, local * dst_pad + rot, -1)
        same = jnp.zeros(mshape, I32)
        for d in range(1, topk):
            same = same + ((mrow >= d) & (pltpu.roll(col, d, 0) == col)).astype(I32)
    else:
        # Route k of token t at row k // 2, lane t (even k) or 64 + t (odd k).
        num_rows = -(-topk // 2)
        mine_ref[...] = jnp.full((2, *shape), _EMPTY_WORD, I32)
        for k in range(topk):
            p = k // 2
            mine_ref[k % 2, p : p + 1, :num_tokens] = words_ref[0, k : k + 1, :]
        computed, local, rot = decode(
            jnp.where(upper, pltpu.roll(mine_ref[1], _HALF, 1), mine_ref[0])
        )
        col = jnp.where(computed, local * dst_pad + rot, -1)
        other = pltpu.roll(col, _HALF, 1)
        same = (upper & (other == col)).astype(I32)
        for d in range(1, num_rows):
            lower_k = row >= d
            for x in (col, other):
                same = same + (lower_k & (pltpu.roll(x, d, 0) == col)).astype(I32)

    # Per bin and token: the routes of earlier tokens in the bin (MXU over a
    # strictly lower token mask), and the bin's routes (all tokens).
    bin_row = iota((bins, _LANES), 0)
    hist = jnp.zeros((bins, _LANES), I32)
    for p in range(num_rows):
        hist = hist + (bin_row == col[p : p + 1]).astype(I32)
    src = iota((_LANES, 2 * _LANES), 0)
    dst = iota((_LANES, 2 * _LANES), 1)
    if wide:
        token_mask = (dst >= _LANES) | (src < dst)
    else:
        hist = hist + pltpu.roll(hist, _HALF, 1)
        token_mask = (src < _HALF) & ((dst >= _LANES) | (src < (dst & (_HALF - 1))))
    counts = _count_mxu(hist.astype(jnp.bfloat16), token_mask.astype(jnp.bfloat16))
    earlier_tokens = counts[:, :_LANES]
    per_bin = counts[:, _LANES:].astype(I32)
    # This member's region at each destination, its routes there by local
    # expert: a bin's base row follows the bins of lower local experts.
    below = jnp.full((dst_pad, _LANES), me * region_rows, I32).astype(jnp.float32)
    parts = []
    for e in range(num_local):
        parts.append(below)
        below = below + counts[e * dst_pad : (e + 1) * dst_pad, _LANES:]
    if bins > num_local * dst_pad:
        parts.append(jnp.zeros((bins - num_local * dst_pad, _LANES), jnp.float32))
    base_row = jnp.concatenate(parts)
    # The routes of lower bins (the send order), bytes through the MXU.
    bin_lane = iota((bins, _LANES), 1)
    split = jnp.where(
        bin_lane == 0, per_bin & 0xFF, jnp.where(bin_lane == 1, per_bin >> 8, 0)
    )
    depth = -(-bins // _LANES) * _LANES
    if depth > bins:
        split = jnp.concatenate([split, jnp.zeros((depth - bins, _LANES), I32)])
    lower = iota((bins, depth), 1) < iota((bins, depth), 0)
    before = _count_mxu(lower.astype(jnp.bfloat16), split.astype(jnp.bfloat16))
    before = before[:, 0:1] + 256 * before[:, 1:2]
    # Per route: landing row (high bits) and table slot (low bits), read
    # from its bin's row. Packed in float32 below 2^24; past half a lane row
    # of tokens they take more bits: packed in int32.
    if wide:
        slot_bits = (topk * num_tokens).bit_length()
        assert max(recv_rows, num_members * num_tokens * topk) << slot_bits < 1 << 31
        tokens_i = earlier_tokens.astype(I32)
        key = (tokens_i + base_row.astype(I32)) << slot_bits
        key = key + tokens_i + before.astype(I32)
    else:
        slot_bits = _SLOT_BITS
        key = (earlier_tokens + base_row) * (1 << slot_bits) + earlier_tokens + before
        key = key.astype(I32)
    found = jnp.zeros(mshape, I32)
    for p in range(num_rows):
        hit = jnp.where(bin_row == col[p : p + 1], key, 0)
        found = jnp.where(mrow == p, jnp.sum(hit, axis=0, keepdims=True), found)
    land = (found >> slot_bits) + same
    slot = (found & ((1 << slot_bits) - 1)) + same
    dst_bits = dst_pad.bit_length() - 1
    token = iota(mshape, 1) if wide else lane & (_HALF - 1)
    send = (
        jnp.left_shift(col >> dst_bits, _WAVE_SHIFT)
        | jnp.left_shift(col & (dst_pad - 1), _DST_SHIFT)
        | jnp.left_shift(token, _SRC_SHIFT)
        | land
    )
    pos = jnp.where(col >= 0, TABLE_HEADER + slot, -1)

    # A sentinel per destination this member sends nothing, after the routes.
    sends = per_bin[:dst_pad]
    for e in range(1, num_local):
        sends = sends + per_bin[e * dst_pad : (e + 1) * dst_pad]
    dshape = (dst_pad, _LANES)
    none = ((sends == 0) & (iota(dshape, 0) < num_members)).astype(I32)
    dst_diag = iota(dshape, 0) == iota(dshape, 1)
    num_routes = jnp.sum(sends, axis=0, keepdims=True)
    num_none = jnp.sum(none, axis=0, keepdims=True)
    none_at = jnp.sum(jnp.where(dst_diag, none, 0), axis=0, keepdims=True)
    none_before = jnp.sum(
        jnp.where(dst_diag, _sublane_scan_excl(none), 0), axis=0, keepdims=True
    )
    s_pos = jnp.where(none_at != 0, TABLE_HEADER + num_routes + none_before, -1)
    s_send = (
        jnp.left_shift(num_local, _WAVE_SHIFT)
        | jnp.left_shift(lane[:1], _DST_SHIFT)
        | (recv_rows + me)
    )

    # The table through the MXU: byte b of each send to row (b, slot // 128),
    # lane slot % 128.
    pos = jnp.concatenate([pos[p : p + 1] for p in range(num_rows)] + [s_pos], 1)
    send = jnp.concatenate([send[p : p + 1] for p in range(num_rows)] + [s_send], 1)
    width = pos.shape[1]
    tshape = (-(-table_ref.shape[0] // (_SUBLANES * _LANES)) * _SUBLANES, _LANES)
    hit = iota((tshape[0], width), 0) == pos >> 7
    by_byte = jnp.concatenate(
        [jnp.where(hit, (send >> (8 * b)) & 0xFF, 0) for b in range(4)]
    )
    at_lane = (iota((_LANES, width), 0) == (pos & (_LANES - 1))) & (pos >= 0)
    table = lax.dot_general(
        by_byte.astype(jnp.bfloat16),
        at_lane.astype(jnp.bfloat16),
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(I32)
    table = sum(
        jnp.left_shift(table[b * tshape[0] : (b + 1) * tshape[0]], 8 * b)
        for b in range(4)
    )
    header = (iota(tshape, 0) == 0) & (iota(tshape, 1) == 0)
    table = jnp.where(header, num_routes + num_none, table)
    table_ref[...] = table[: table_ref.shape[0] // _LANES].reshape(-1)


def _count_mxu(lhs, rhs):
    return jnp.dot(lhs, rhs, preferred_element_type=jnp.float32)


def _staged_kernel(
    ep_ref, fits_ref, words_ref, out_ref, table_ref, mine_ref, sem, **kwargs
):
    """`_send_plan_kernel` writing the table to a VMEM stage, then copying it
    to the HBM output."""
    _send_plan_kernel(ep_ref, fits_ref, words_ref, table_ref, mine_ref, **kwargs)
    copy = pltpu.make_async_copy(table_ref, out_ref, sem.at[0])
    copy.start()
    copy.wait()


def sender_region_rows(num_tokens: int, topk: int) -> int:
    """Rows of one sender's region of a receive buffer (`sc_local_send_plan`):
    every route of its tokens, in whole 16-row groups."""
    return pl.cdiv(num_tokens * topk, 16) * 16


def sc_local_send_plan_supported(
    *,
    num_members: int,
    num_tokens: int,
    topk: int,
    local_num_experts: int,
    tp_size: int,
) -> bool:
    """Whether `sc_local_send_plan` takes this dispatch: a send packs into one
    word over the regions' rows (`sc_dispatch_supported`), a member's tokens
    fit a lane row, top-k is at most 15 (as for `local_route_plan`, which
    maps the route order to these rows), and the multiply-shift divisions
    are exact. Up to 64 tokens two k share a lane row, and a route's landing
    row and table slot are packed in float32: the slots must fit their field
    and the packed value be exact."""
    recv_rows = num_members * sender_region_rows(num_tokens, topk)
    ranks = num_members * tp_size
    f32_exact = 1 << (jnp.finfo(jnp.float32).nmant + 1)
    half_fits = num_tokens > _HALF or (
        topk * num_tokens + num_members <= 1 << _SLOT_BITS
        and recv_rows << _SLOT_BITS <= f32_exact
    )
    return (
        sc_dispatch_supported(
            num_members=num_members,
            num_tokens=num_tokens,
            local_num_experts=local_num_experts,
            recv_rows=recv_rows,
        )
        and num_tokens <= _LANES
        and topk <= 15
        and half_fits
        and _divider(local_num_experts, ranks * local_num_experts) is not None
        and _divider(tp_size, ranks) is not None
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "num_members",
        "local_num_experts",
        "tp_size",
    ),
)
def sc_local_send_plan(
    routes,
    ep_rank,
    *,
    num_members: int,
    local_num_experts: int,
    tp_size: int,
) -> jax.Array:
    """The send table of this member's SC dispatch into sender regions, from
    its own routing only: no member waits for the others' routing to send.

    ``routes`` [K, S] int32: this member's route k of token t, expert id in
    the high 16 bits, bf16 weight in the low 16 (as `local_route_plan`
    takes the routing). ``ep_rank`` [1]: this rank's EP rank, DP position
    ``ep_rank // tp_size``.

    Each receiver's buffer holds one region of ``R`` = `sender_region_rows`
    rows per member: member m's routes to receiver r land at rows ``m * R +``
    their rank among them in (local expert, token, k) order, so the landing
    rows depend on this member's routes alone. A route is sent when its
    receiver computes it (as `local_route_plan` decides on a step that fits:
    whole-group sizes never overflow), and a member that sends a receiver
    nothing sends it a sentinel row at ``num_members * R + m``. The table
    holds the sends wave-major (local expert), then by destination starting
    after this member, then by token. `local_route_plan`'s
    ``sender_regions`` maps the route order to these rows.

    One kernel: this member's routes per (local expert, destination) bin
    give each bin's base row in its region at the destination, and each
    route finds its bin's base row, the earlier routes in its bin and its
    table slot through one-hot matmuls."""
    topk, num_tokens = routes.shape
    num_local = local_num_experts
    if not sc_local_send_plan_supported(
        num_members=num_members,
        num_tokens=num_tokens,
        topk=topk,
        local_num_experts=num_local,
        tp_size=tp_size,
    ):
        raise ValueError(
            f"sc_local_send_plan does not take {num_members} members x TP "
            f"{tp_size}, {num_tokens} tokens, top-{topk}, {num_local} local "
            "experts"
        )
    region_rows = sender_region_rows(num_tokens, topk)
    table_len = TABLE_HEADER + pl.cdiv(topk * num_tokens + num_members, 16) * 16
    out_shape = pltpu.HBM((pl.cdiv(table_len, _LANES) * _LANES,), I32)
    out_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    if num_tokens > _HALF:
        mine = pltpu.VMEM((2 * _SUBLANES, _LANES), I32)
    else:
        mine = pltpu.VMEM((2, _SUBLANES, _LANES), I32)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    (table,) = pl.pallas_call(
        functools.partial(
            _staged_kernel,
            num_members=num_members,
            local_num_experts=num_local,
            tp_size=tp_size,
            recv_rows=num_members * region_rows,
            region_rows=region_rows,
        ),
        out_shape=[out_shape],
        in_specs=[smem, smem, pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=[out_spec],
        scratch_shapes=[
            pltpu.VMEM(out_shape.shape, I32),
            mine,
            pltpu.SemaphoreType.DMA((1,)),
        ],
        name=(
            f"sc_local_send_plan-d_{num_members}-s_{num_tokens}-k_{topk}-l_{num_local}"
        ),
    )(ep_rank.astype(I32), jnp.ones((1,), I32), routes[None])
    if table.shape[0] != table_len:
        table = table[:table_len]
    return table


class StageLayout(NamedTuple):
    """What `sc_dispatch`'s stages are tuned for: the chip, the exchange's DP
    members (the dispatch's) and TP size (the dispatches that share the
    links), its local experts (the waves), hidden size and top-k (a wave's
    bytes). Not the tokens: a layout's every step size takes its stages."""

    chip: pltpu.ChipVersion
    num_members: int
    tp_size: int
    local_num_experts: int
    hidden: int
    topk: int


# `sc_dispatch`'s stages by layout (`tuned_stages`); a layout not listed takes
# none and logs that once.
TUNED_STAGES: dict[StageLayout, tuple[tuple[int, int], ...]] = {
    # Measured on the 16-chip decode benchmark (Qwen3.8-2.4T, DP8 x TP4, EP32).
    StageLayout(pltpu.ChipVersion.TPU_7X, 8, 4, 16, 8192, 10): ((2, 12000),),
}


def tuned_stages(
    *, num_members: int, tp_size: int, local_num_experts: int, hidden: int, topk: int
) -> tuple[tuple[int, int], ...]:
    """`sc_dispatch`'s stages for this exchange layout on this chip, from
    TUNED_STAGES (none for a layout it does not list, which logs a warning
    once per layout)."""
    layout = StageLayout(
        # TpuInfo types it as ChipVersionBase; TPUs report a ChipVersion.
        cast(pltpu.ChipVersion, pltpu.get_tpu_info().chip_version),
        num_members,
        tp_size,
        local_num_experts,
        hidden,
        topk,
    )
    stages = TUNED_STAGES.get(layout)
    if stages is None:
        # Python-side, while the exchange is traced: once per layout, not per
        # traced step size.
        logger.warning_once(
            "SC dispatch: TUNED_STAGES lists no stages for %s, so its waves are "
            "sent without pauses (see TUNED_STAGES in "
            "models/qwen3_5/experimental/kernels/sc_dispatch.py)",
            layout,
        )
        return ()
    return stages


def _sc_mesh():
    return plsc.ScalarSubcoreMesh(axis_name="core", num_cores=1)


def sc_dispatch(
    src_words,
    table,
    *,
    axis: str,
    num_members: int,
    num_waves: int,
    recv_rows: int,
    collective_id: int,
    stages: tuple[tuple[int, int], ...] = (),
):
    """Sends this member's rows by its `sc_local_send_plan` table; call inside
    shard_map on every member of mesh axis ``axis`` (``num_members``), same
    sizes on all.

    ``src_words`` [S, *row] uint32 (in HBM): the source rows, token-major
    (`fp8_source_rows`), best as a ref (`jax.new_ref`), whose value after this
    call goes to `sc_drain`: XLA cannot recompute a ref's rows, so the drain
    holds the very buffer the copies read. Returns ``(recv, wave_sems,
    send_sem)``: the receive buffer [`recv_buffer_rows`, *row] (route rows from
    0, sentinel rows from ``recv_rows``), ``num_waves + 1`` TC DMA semaphores
    (the last one counts sentinel rows) and the SC DMA semaphore of this
    member's sends, for `sc_drain`. The rows may still be in flight, and
    their copies still reading the source rows, when this returns: a consumer
    waits for them on the wave semaphores.

    ``stages``: (first wave, nanoseconds) pairs, waves increasing. Before its
    first send of wave ``first wave`` or later, each member pauses that long
    (open loop: there is no clock to read), so the earlier waves have the
    links to themselves for a while and land first instead of interleaved
    with every later row.
    """
    firsts = [first for first, _ in stages]
    if firsts != sorted(set(firsts)) or not all(
        0 < first <= num_waves and nanos > 0 for first, nanos in stages
    ):
        raise ValueError(
            f"sc_dispatch stages {stages} must be (first wave, nanoseconds) "
            f"pairs with increasing first waves in [1, {num_waves}] and "
            "positive delays"
        )
    sc_mesh = _sc_mesh()
    tc_mesh = pltpu.create_tensorcore_mesh(_TC_AXIS, num_cores=1)

    def body(src_hbm, tbl_hbm, recv, wave_sems, send_sems, tbl_s, tbl_sem):
        tbl_copy = pltpu.make_async_copy(tbl_hbm, tbl_s, tbl_sem)
        tbl_copy.start()
        me = lax.axis_index(axis)
        if num_members > 1:
            barrier = pltpu.get_barrier_semaphore()
            for k in range(1, num_members):
                peer = lax.rem(me + k, num_members)
                pl.semaphore_signal(barrier, 1, device_id={axis: peer})
            pl.semaphore_wait(barrier, num_members - 1)
        tbl_copy.wait()

        @pl.loop(0, tbl_s[0])
        def _(i):
            word = tbl_s[TABLE_HEADER + i]
            srl = lax.shift_right_logical
            land = word & ((1 << _LAND_BITS) - 1)
            src = srl(word, _SRC_SHIFT) & ((1 << _SRC_BITS) - 1)
            rot = srl(word, _DST_SHIFT) & ((1 << _DST_BITS) - 1)
            wave = srl(word, _WAVE_SHIFT)
            if stages:
                # Sends are wave-major: once, at the first send past the stage.
                # Before the first send: the header's last word, 0 (wave 0).
                prev_wave = srl(tbl_s[TABLE_HEADER - 1 + i], _WAVE_SHIFT)
                for first, nanos in stages:
                    pl.when((wave >= first) & (prev_wave < first))(
                        functools.partial(pl.delay, nanos)
                    )
            pltpu.async_remote_copy(
                src_hbm.at[src],
                recv.at[land],
                send_sems.at[0],
                wave_sems.at[wave],
                device_id={axis: lax.rem(me + rot, num_members), _TC_AXIS: 0},
            )

    return pl.kernel(
        body,
        out_type=(
            pltpu.HBM(
                (recv_buffer_rows(recv_rows, num_members), *src_words.shape[1:]),
                src_words.dtype,
            ),
            pltpu.SemaphoreType.DMA((num_waves + 1,)) @ tc_mesh,
            pltpu.SemaphoreType.DMA((1,)) @ sc_mesh,
        ),
        mesh=sc_mesh,
        scratch_types=[pltpu.SMEM(table.shape, I32), pltpu.SemaphoreType.DMA(())],
        compiler_params=pltpu.CompilerParams(collective_id=collective_id),
        name="sc_dispatch",
        # Inferred from pl.kernel's decorator form, which takes one argument.
        # pyrefly: ignore[bad-argument-count]
    )(src_words, table)


def _wait_rows(n, wait, limit):
    """Waits ``n`` (dynamic) rows by static power-of-two waits ``wait(b)`` of
    at most min(64, limit) rows."""
    big = 1
    while big * 2 <= min(64, limit):
        big *= 2

    @pl.loop(0, n // big)
    def _(i):
        wait(big)

    b = big // 2
    while b:
        pl.when((n & b) != 0)(functools.partial(wait, b))
        b //= 2


def sc_drain(send_sem, src_words, table, *, axis: str, after=None):
    """Waits for every row this member's `sc_dispatch` over mesh axis
    ``axis`` sent (``table``'s count) from ``src_words``, which it keeps alive
    until then. ``after``: an operand it takes unread, so that XLA issues it
    only once that exists. Returns a copy of ``table``, for `after_drain`:
    XLA drops this kernel if nothing reads its result, and with it frees the
    source rows while the copies may still read them."""
    sc_mesh = _sc_mesh()
    sem_ref = jax.new_ref(send_sem, memory_space=pltpu.SEMAPHORE @ sc_mesh)
    unread = () if after is None else (after,)

    def body(sem_r, src_hbm, tbl_hbm, *refs):
        out_hbm, tbl_s, tbl_sem = refs[-3:]
        pltpu.async_copy(tbl_hbm, tbl_s, tbl_sem).wait()

        def wait(b):
            # A descriptor of b rows: its wait counts b rows' bytes.
            rows = src_hbm.at[pl.ds(0, b)]
            pltpu.make_async_remote_copy(
                rows, rows, sem_r.at[0], sem_r.at[0], device_id={axis: 0}
            ).wait_send()

        _wait_rows(tbl_s[0], wait, src_words.shape[0])
        pltpu.async_copy(tbl_s, out_hbm, tbl_sem).wait()

    return pl.kernel(
        body,
        out_type=jax.ShapeDtypeStruct(table.shape, I32),
        mesh=sc_mesh,
        scratch_types=[pltpu.SMEM(table.shape, I32), pltpu.SemaphoreType.DMA(())],
        name="sc_dispatch_drain",
        # Inferred from pl.kernel's decorator form, which takes one argument.
        # pyrefly: ignore[bad-argument-count]
    )(sem_ref, src_words, table, *unread)


def after_drain(x, drained):
    """``x``, once `sc_drain`'s result ``drained`` exists: its first element
    rewritten with itself (a send count is never negative), so that XLA keeps
    the drain, and the source rows until it ends. On the consumer's result,
    right after the consumer, the drain runs beside the consumer: XLA issues
    an SC kernel only just early enough before its first reader, here before
    the consumer, and the consumer does not wait for it."""
    first = (0,) * x.ndim
    keep = jnp.where(drained[0] >= 0, x[first], jnp.zeros((), x.dtype))
    return x.at[first].set(keep)
