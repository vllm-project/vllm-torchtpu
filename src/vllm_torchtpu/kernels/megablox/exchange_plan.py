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
"""Single-launch Pallas planning kernel for ragged all-to-all dispatch.

Given the DP group's gathered packed routing words, this kernel derives in one
VMEM/SMEM launch whether the step fits every rank's capacity buffers, the
per-destination send/receive counts and offsets within the local TP column,
the compacted send-row index table, and each received row's landing slot.

When redundant expert slots are configured via ``replica_plan``, the kernel
also runs an 8-round deterministic per-step bisection across replicated expert
groups so every rank independently chooses identical load-balanced serving
slots from the gathered routing words.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_I32 = jnp.int32
_LANES = 128
_SUBLANES = 8
# Empty route slot sentinel: signed 16-bit ID field equal to -1.
_EMPTY_WORD = -1 << 16
# Balanced replica table limits: instances on sublanes, groups on lanes.
REPLICA_INSTANCES = 8
REPLICA_GROUPS = 128
_RANK_INSTANCES = 16
_PLAN_SLOTS = 1024
_INST_SLOT_ROW_OFFSET = 8
_HELD_ROW_OFFSET = 16
_GROUP_ROW_OFFSET = 32
REPLICA_PLAN_SHAPE = (_GROUP_ROW_OFFSET + _PLAN_SLOTS // _LANES, _LANES)
# Kernel envelope limits and bitfield constants.
_MAX_RANKS = 64
_MAX_MEMBERS = _MAX_RANKS
_MAX_TOPK = 15
_MAX_BYTE_SUM = 255
# Signed 16-bit upper field holds (slot_id << order_bits) | order in [0, 2^15).
_MAX_SIGNED_SLOT_BITS = 15
# Per-step bisection rounds, route hash key width, and bisection iterations.
# Top-k selects distinct experts per token, so one expert receives at most
# _MAX_MEMBERS * _LANES = 8192 routes; bit_length(8192) = 14 guarantees exact
# integer bisection convergence across [lo, lo + group_count].
_SPLIT_ROUNDS = 8
_KEY_BITS = 9
_BISECT_STEPS = (_MAX_MEMBERS * _LANES).bit_length()
_BITS_PER_WORD = 32
_RANKS_PER_COUNTER = 8
_WORD_SHIFT_MASK = 31
_HALF_WORD_BITS = 16
_DIVIDER_MIN_SHIFT = 8
_DIVIDER_MAX_SHIFT = 31
_INT32_SIGN_BIT = 1 << 31
_INT32_MODULUS = 1 << 32
_NIBBLE_MASK = 0x0F0F0F0F
_BYTE_PAIR_MASK = 0x00FF00FF
_LOW_HALF_MASK = 0xFFFF
_BIT_PAIR_MASK = 0x00010001
_HALF_WORD_LANES = 16
# Odd prime multipliers mixing a token's primary-slot sum and route primary
# slot; right-shifting by _KEY_SHIFT_PRE discards low-entropy sum bits before
# taking the low _KEY_BITS (9) bits as a deterministic bucket key in [0, 512).
_KEY_TOTAL_MUL = 1031
_KEY_PRIMARY_MUL = 7
_KEY_SHIFT_PRE = 3
_INF_LOAD = 1 << 20
_NIBBLE_SHIFT = 4
_BYTE_SHIFT = 8
_LANE_SHIFT = 7
_RANK_WORD_SHIFT = 5
_COUNTER_WORD_SHIFT = 3
_NIBBLE_POS_SHIFT = 2
_WORDS_NDIM = 3
_REPLICAS_NDIM = 2
_REPLICAS_ROWS = 3
_NIBBLE_BIN_PAIRS: tuple[tuple[int, int], ...] = ((0, 4), (2, 6), (1, 5), (3, 7))


class ExchangePlan(NamedTuple):
    """Capacity exchange dispatch plan for one EP rank.

    Attributes:
        overflow: Scalar bool indicating some rank exceeds row or route capacity.
        send_start: Per-destination start offset ``[D]`` in the send buffer.
        send_sizes: Per-destination send counts ``[D]`` (zero on overflow).
        send_landing: Per-destination receive offset ``[D]`` on remote peers.
        recv_sizes: Per-source receive counts ``[D]`` (zero on overflow).
        count: Single-element int32 count of active rows written to send buffer.
        src_rows: Single-element int32 total rows received by this rank.
        send_index: Token index ``[rows]`` of each active send row below ``count``.
        in_row: Receive row ``[D, S]`` for every routed token reaching this rank.
        serving: Optional balanced serving slots ``[K, D, S]`` when
            ``replica_plan`` is supplied.
    """

    overflow: jax.Array
    send_start: jax.Array
    send_sizes: jax.Array
    send_landing: jax.Array
    recv_sizes: jax.Array
    count: jax.Array
    src_rows: jax.Array
    send_index: jax.Array
    in_row: jax.Array
    serving: jax.Array | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class ExchangePlanConfig:
    """Static shape and capacity configuration for ``exchange_plan``.

    Attributes:
        tp_size: Tensor-parallel size per DP member (power of two).
        slots_per_rank: Physical expert slots hosted on each EP rank.
        rows: Capacity buffer row limit per rank.
        routes: Capacity buffer route limit per rank.
        order_bits: Trailing owner-order bits packed below the slot ID.
        interpret: Whether to execute the Pallas kernel in CPU interpret mode.
    """

    tp_size: int
    slots_per_rank: int
    rows: int
    routes: int
    order_bits: int = 0
    interpret: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class ExchangePlanGeometry:
    """Exchange dimensions checked for ``exchange_plan`` kernel admission.

    Attributes:
        num_members: DP group size.
        tp_size: Tensor-parallel size per DP member (power of two).
        num_tokens: Tokens per DP member.
        topk: Active experts routed per token.
        slots_per_rank: Physical expert slots hosted per EP rank.
        order_bits: Trailing owner-order bits packed below the slot ID.
    """

    num_members: int
    tp_size: int
    num_tokens: int
    topk: int
    slots_per_rank: int
    order_bits: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class _FastDivider:
    """Exact integer floor division via shift or multiply-shift over a bounded range."""

    mul: int
    shift: int

    def divide(self, value: jax.Array) -> jax.Array:
        """Compute ``value // divisor`` for non-negative values in range.

        Args:
            value: Non-negative int32 array within the validated divider range.

        Returns:
            Elementwise floor-divided int32 array.
        """
        if self.mul == 1:
            return value >> self.shift
        return (value * self.mul) >> self.shift


@dataclasses.dataclass(frozen=True, slots=True)
class _PlanSpec:
    """Derived static kernel geometry for ``_plan_kernel``."""

    num_members: int
    tp_size: int
    num_tokens: int
    topk: int
    slots_per_rank: int
    rows: int
    routes: int
    order_bits: int
    groups: int
    members: int
    ranks: int
    num_words: int
    num_counters: int


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class _PlanInputs[T]:
    """PyTree container for ``exchange_plan`` kernel inputs."""

    ep_rank: T
    words: T
    replica_plan: T | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class _PlanOutputs[T]:
    """PyTree container for ``exchange_plan`` kernel outputs."""

    send_start: T
    send_sizes: T
    send_landing: T
    recv_sizes: T
    overflow: T
    count: T
    src_rows: T
    send_index: T
    in_row: T
    serving: T | None = None


class _PlanScratch[T](NamedTuple):
    """PyTree container for ``exchange_plan`` VMEM scratch buffers."""

    slabs: T
    reach: T


class _PrimaryRouteState(NamedTuple):
    """Per-route primary IDs, replica group IDs, and route load totals."""

    primary_slots: list[jax.Array]
    group_ids: list[jax.Array]
    total: jax.Array
    prim_load: jax.Array
    group_totals: jax.Array


def _divider(divisor: int, limit: int) -> _FastDivider | None:
    """Build an exact shift or multiply-shift divider for ``0 <= x < limit``.

    Args:
        divisor: Positive integer divisor.
        limit: Exclusive upper bound on dividend values.

    Returns:
        ``_FastDivider`` when an exact 32-bit representation exists, else ``None``.
    """
    if divisor <= 0 or limit <= 0:
        return None
    if divisor & (divisor - 1) == 0:
        return _FastDivider(mul=1, shift=divisor.bit_length() - 1)
    sample = np.arange(limit, dtype=np.int64)
    expected = sample // divisor
    for shift in range(_DIVIDER_MIN_SHIFT, _DIVIDER_MAX_SHIFT):
        mul = (1 << shift) // divisor + 1
        if (limit - 1) * mul < _INT32_SIGN_BIT and np.array_equal(
            (sample * mul) >> shift, expected
        ):
            return _FastDivider(mul=mul, shift=shift)
    return None


def _shapes(num_members: int, tp_size: int) -> tuple[int, int, int, int]:
    """Compute padded member rows, total EP ranks, reach words, and counter words.

    Args:
        num_members: DP group size.
        tp_size: Tensor-parallel size per DP member.

    Returns:
        Tuple ``(padded_members, total_ranks, num_reach_words, num_counter_words)``.
    """
    members = -(-num_members // _SUBLANES) * _SUBLANES
    ranks = num_members * tp_size
    num_words = -(-ranks // _BITS_PER_WORD)
    num_counters = -(-ranks // _RANKS_PER_COUNTER)
    return members, ranks, num_words, num_counters


def max_packed_slots(order_bits: int) -> int:
    """Return the exclusive physical slot limit representable in signed 16-bit words.

    Routing words store ``(slot_id << order_bits) | order`` in the signed upper
    16-bit field (values in ``[0, 2^15)``; negative values denote empty slots).

    Args:
        order_bits: Trailing owner-order bit width in ``[0, 15)``.

    Returns:
        Maximum number of physical slots ``1 << (15 - order_bits)``.

    Raises:
        ValueError: If ``order_bits`` is outside ``[0, 15)``.
    """
    if order_bits < 0 or order_bits >= _MAX_SIGNED_SLOT_BITS:
        msg = f"order_bits must be in [0, {_MAX_SIGNED_SLOT_BITS}), got {order_bits}"
        raise ValueError(msg)
    return 1 << (_MAX_SIGNED_SLOT_BITS - order_bits)


def exchange_plan_supported(geometry: ExchangePlanGeometry) -> bool:
    """Check whether ``exchange_plan`` supports the requested exchange geometry.

    Supports at most 128 tokens per member, 64 EP ranks, power-of-two TP size,
    top-k at most 15 (4-bit route counters), member-summed counts within one
    unsigned byte, ``0 <= order_bits < 15``, and total physical slots within
    the signed 16-bit packed limit ``1 << (15 - order_bits)``.

    Args:
        geometry: Static exchange dimensions and packed owner-order bit width.

    Returns:
        ``True`` if ``exchange_plan`` can run this geometry.
    """
    if (
        geometry.num_members <= 0
        or geometry.tp_size <= 0
        or geometry.num_tokens <= 0
        or geometry.topk <= 0
        or geometry.slots_per_rank <= 0
        or geometry.order_bits < 0
        or geometry.order_bits >= _MAX_SIGNED_SLOT_BITS
    ):
        return False
    members, ranks, _, _ = _shapes(geometry.num_members, geometry.tp_size)
    num_slots = ranks * geometry.slots_per_rank
    return (
        geometry.num_tokens <= _LANES
        and ranks <= _MAX_RANKS
        and geometry.tp_size & (geometry.tp_size - 1) == 0
        and geometry.topk <= _MAX_TOPK
        and geometry.topk * members <= _MAX_BYTE_SUM
        and num_slots <= max_packed_slots(geometry.order_bits)
        and _divider(geometry.slots_per_rank, num_slots) is not None
    )


def _lane_scan(x: jax.Array) -> jax.Array:
    """Compute an inclusive prefix sum along the minor lane axis.

    Args:
        x: Int32 array whose minor axis has length ``_LANES``.

    Returns:
        Inclusive prefix sum array with the same shape as ``x``.
    """
    lane = jax.lax.broadcasted_iota(_I32, x.shape, x.ndim - 1)
    step = 1
    while step < x.shape[-1]:
        x = x + jnp.where(lane >= step, pltpu.roll(x, step, x.ndim - 1), 0)
        step *= 2
    return x


def _sublane_scan(x: jax.Array) -> jax.Array:
    """Compute an inclusive prefix sum along axis 0 (sublanes).

    Args:
        x: Int32 array.

    Returns:
        Inclusive prefix sum array with the same shape as ``x``.
    """
    row = jax.lax.broadcasted_iota(_I32, x.shape, 0)
    step = 1
    while step < x.shape[0]:
        x = x + jnp.where(row >= step, pltpu.roll(x, step, 0), 0)
        step *= 2
    return x


def _sublane_scan_excl(x: jax.Array) -> jax.Array:
    """Compute an exclusive prefix sum along axis 0 (sublanes).

    Args:
        x: Int32 array.

    Returns:
        Exclusive prefix sum array with the same shape as ``x``.
    """
    return _sublane_scan(x) - x


def _sublane_sum(x: jax.Array) -> jax.Array:
    """Sum across axis 0 (sublanes) and replicate the sum to every sublane.

    Args:
        x: Int32 array whose leading dimension is a power of two.

    Returns:
        Array of the same shape holding the column sum in every sublane.
    """
    step = 1
    while step < x.shape[0]:
        x = x + pltpu.roll(x, step, 0)
        step *= 2
    return x


def _compact_lanes(bits: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Compact active lane indices to the left while preserving lane order.

    For each row of the 0/1 array ``bits`` ``[N, 128]``, returns ``(indices,
    prefix)`` where ``indices[r, i]`` is the lane of the ``(i + 1)``-th set bit
    in row ``r`` (or 0 past the set bits) and ``prefix`` is the inclusive lane
    prefix count.

    Args:
        bits: Int32 0/1 mask array of shape ``[N, 128]``.

    Returns:
        Tuple ``(compacted_lane_indices, inclusive_prefix_counts)``.
    """
    width = bits.shape[1]
    lane = jax.lax.broadcasted_iota(_I32, bits.shape, 1)
    prefix = _lane_scan(bits)
    val = jnp.where(bits != 0, lane, -1)
    shift = jnp.where(bits != 0, lane + 1 - prefix, 0)
    step = 1
    while step < width:
        moves = (shift & step) != 0
        arrives = (pltpu.roll(moves.astype(_I32), width - step, 1) != 0) & (
            lane < width - step
        )
        val = jnp.where(
            arrives, pltpu.roll(val, width - step, 1), jnp.where(moves, -1, val)
        )
        shift = jnp.where(
            arrives, pltpu.roll(shift, width - step, 1), jnp.where(moves, 0, shift)
        )
        step *= 2
    return jnp.maximum(val, 0), prefix


def _column_mask(column: int, tp_size: int, word_idx: int, ranks: int) -> int:
    """Build the signed int32 bitmask selecting one TP column in a 32-rank word.

    Args:
        column: TP column offset ``0 <= column < tp_size``.
        tp_size: Tensor-parallel stride between ranks in the same column.
        word_idx: 32-rank reach word index (0 for ranks 0..31, 1 for 32..63).
        ranks: Total number of EP ranks.

    Returns:
        Signed 32-bit integer mask with bit ``b`` set iff
        ``(32 * word_idx + b) < ranks`` and ``(32 * word_idx + b) % tp_size == column``.
    """
    mask = 0
    word_base = word_idx * _BITS_PER_WORD
    for bit_pos in range(_BITS_PER_WORD):
        rank = word_base + bit_pos
        if rank < ranks and rank % tp_size == column:
            mask |= 1 << bit_pos
    return mask - _INT32_MODULUS if mask >= _INT32_SIGN_BIT else mask


def _group_replica_instances(
    replicas: np.ndarray, *, num_slots: int
) -> dict[int, dict[int, int]]:
    """Validate and group active redundant slots by primary slot and replica index.

    Args:
        replicas: ``[3, C]`` table ``[own_slot, primary_slot, replica_idx]``.
        num_slots: Total physical expert slots ``ep_size * slots_per_rank``.

    Returns:
        Mapping ``primary_slot -> {0: primary_slot, replica_idx: own_slot, ...}``.

    Raises:
        ValueError: If any slot or replica index is out of range or duplicated.
    """
    own, primary, index = (np.asarray(row, dtype=np.int64) for row in replicas)
    active_positions = np.flatnonzero(primary >= 0)
    primary_slots = {int(primary[pos]) for pos in active_positions}
    used_own_slots: set[int] = set()
    instances: dict[int, dict[int, int]] = {}
    for pos in active_positions:
        own_slot = int(own[pos])
        prim_slot = int(primary[pos])
        replica_idx = int(index[pos])
        if not (0 <= own_slot < num_slots and 0 <= prim_slot < num_slots):
            msg = (
                f"replica entry {pos} has out-of-range slot "
                f"(own={own_slot}, primary={prim_slot}, num_slots={num_slots})"
            )
            raise ValueError(msg)
        if replica_idx < 1 or replica_idx >= REPLICA_INSTANCES:
            msg = (
                f"replica_idx {replica_idx} out of range [1, {REPLICA_INSTANCES - 1}]; "
                f"the balanced replica choice takes at most {REPLICA_INSTANCES} "
                "instances"
            )
            raise ValueError(msg)
        if own_slot in primary_slots:
            msg = f"replica slot {own_slot} collides with a primary slot"
            raise ValueError(msg)
        if own_slot in used_own_slots:
            msg = f"duplicate physical replica slot {own_slot}"
            raise ValueError(msg)
        used_own_slots.add(own_slot)
        group_map = instances.setdefault(prim_slot, {0: prim_slot})
        if replica_idx in group_map:
            msg = f"duplicate replica_idx {replica_idx} for primary slot {prim_slot}"
            raise ValueError(msg)
        group_map[replica_idx] = own_slot
    return instances


def _populate_replica_rows(
    instances: dict[int, dict[int, int]], *, slots_per_rank: int
) -> tuple[np.ndarray, dict[int, list[int]]]:
    """Populate group rank/slot/lookup rows and validate distinct hosting ranks.

    Args:
        instances: Validated mapping ``primary_slot -> {inst_idx: slot}``.
        slots_per_rank: Physical expert slots hosted on each EP rank.

    Returns:
        Tuple ``(table, held_by_rank)``.

    Raises:
        ValueError: If two instances of the same expert sit on the same rank.
    """
    table = np.full(REPLICA_PLAN_SHAPE, -1, np.int64)
    held: dict[int, list[int]] = {}
    for group_idx, prim_slot in enumerate(instances):
        seen_ranks: set[int] = set()
        for inst_idx, slot in sorted(instances[prim_slot].items()):
            rank = slot // slots_per_rank
            if rank in seen_ranks:
                msg = f"primary slot {prim_slot} has multiple instances on rank {rank}"
                raise ValueError(msg)
            seen_ranks.add(rank)
            table[inst_idx, group_idx] = rank
            table[_INST_SLOT_ROW_OFFSET + inst_idx, group_idx] = slot
            held.setdefault(rank, []).append(_LANES * inst_idx + group_idx)
        table[_GROUP_ROW_OFFSET + prim_slot // _LANES, prim_slot % _LANES] = group_idx
    return table, held


def replica_plan_table(
    replicas: np.ndarray, *, slots_per_rank: int, ep_size: int
) -> np.ndarray:
    """Build the ``[40, 128]`` int32 replica lookup table for ``exchange_plan``.

    Row layout:
    - ``0..7``: hosting rank of instance ``j`` of replicated group ``g`` (``-1``
      when unused).
    - ``8..15``: physical slot of instance ``j`` of group ``g``.
    - ``16..31``: replicated instances hosted on rank ``r``, encoded as
      ``128 * j + g``.
    - ``32..39``: group ID of physical slot ``s`` at ``[32 + s // 128, s % 128]``
      (``-1`` when not replicated).

    Args:
        replicas: ``[3, C]`` int32 array ``[own_slot, primary_slot, replica_idx]``.
        slots_per_rank: Physical expert slots hosted on each EP rank.
        ep_size: Total number of EP ranks.

    Returns:
        ``[40, 128]`` int32 table consumed by ``exchange_plan``.

    Raises:
        ValueError: If table geometry, slot bounds, replica indices, distinct
            hosting ranks, or per-rank instance caps are violated.
    """
    replicas_arr = np.asarray(replicas)
    if replicas_arr.ndim != _REPLICAS_NDIM or replicas_arr.shape[0] != _REPLICAS_ROWS:
        msg = f"replicas must have shape [3, C], got {replicas_arr.shape}"
        raise ValueError(msg)
    if slots_per_rank <= 0 or ep_size <= 0:
        msg = (
            f"slots_per_rank and ep_size must be positive, got "
            f"slots_per_rank={slots_per_rank}, ep_size={ep_size}"
        )
        raise ValueError(msg)

    num_slots = ep_size * slots_per_rank
    if num_slots > _PLAN_SLOTS or ep_size > _LANES:
        msg = (
            f"{num_slots} slots over {ep_size} ranks: the balanced replica choice "
            f"takes at most {_PLAN_SLOTS} slots and {_LANES} ranks"
        )
        raise ValueError(msg)

    instances = _group_replica_instances(replicas_arr, num_slots=num_slots)
    if len(instances) > REPLICA_GROUPS:
        msg = (
            f"{len(instances)} replicated experts over {num_slots} slots and "
            f"{ep_size} ranks: the balanced replica choice takes at most "
            f"{REPLICA_GROUPS}, {_PLAN_SLOTS} and {_LANES}"
        )
        raise ValueError(msg)

    table, held = _populate_replica_rows(instances, slots_per_rank=slots_per_rank)
    for rank, entries in held.items():
        if len(entries) > _RANK_INSTANCES:
            msg = (
                f"rank {rank} holds {len(entries)} instances of replicated experts; "
                f"the balanced replica choice takes at most {_RANK_INSTANCES}"
            )
            raise ValueError(msg)
        table[_HELD_ROW_OFFSET : _HELD_ROW_OFFSET + len(entries), rank] = entries
    return table.astype(np.int32)


def _nibble_totals(counters: list[jax.Array]) -> jax.Array:
    """Sum packed 4-bit counter words across all members and lanes.

    Args:
        counters: List of ``[members, 128]`` int32 arrays packing 8 4-bit bins
            per 32-bit word.

    Returns:
        ``[1, 128]`` int32 array with total count for bin ``b`` in lane ``b``.
    """
    parts = []
    for counter in counters:
        for nibbles in (
            counter & _NIBBLE_MASK,
            (counter >> _NIBBLE_SHIFT) & _NIBBLE_MASK,
        ):
            per_lane = nibbles.sum(axis=0, keepdims=True)
            parts.extend(
                [
                    per_lane & _BYTE_PAIR_MASK,
                    (per_lane >> _BYTE_SHIFT) & _BYTE_PAIR_MASK,
                ]
            )
    totals = jnp.concatenate(parts, axis=0).sum(axis=1, keepdims=True)
    lane = jax.lax.broadcasted_iota(_I32, (1, _LANES), 1)
    out = jnp.zeros((1, _LANES), _I32)
    # Pair ordering: (even, low)->{0,4}, (even, high)->{2,6}, (odd, low)->{1,5},
    # (odd, high)->{3,7}, with the lower bin in the low 16-bit half.
    for word_idx in range(len(counters)):
        for pair_idx, (bin0, bin1) in enumerate(_NIBBLE_BIN_PAIRS):
            packed = totals[4 * word_idx + pair_idx : 4 * word_idx + pair_idx + 1, :]
            out = jnp.where(
                lane == _RANKS_PER_COUNTER * word_idx + bin0,
                packed & _LOW_HALF_MASK,
                out,
            )
            out = jnp.where(
                lane == _RANKS_PER_COUNTER * word_idx + bin1,
                packed >> _HALF_WORD_BITS,
                out,
            )
    return out


def _lookup_table_rows(
    table_rows: list[jax.Array], index: jax.Array, members: int
) -> jax.Array:
    """Gather ``table_rows[index // 128][index % 128]`` via lane gathers.

    Args:
        table_rows: List of ``[1, 128]`` int32 lookup rows.
        index: ``[members, 128]`` int32 index matrix.
        members: Padded member row count (multiple of 8).

    Returns:
        Gathered ``[members, 128]`` int32 matrix.
    """
    high_bits = index >> _LANE_SHIFT
    low_bits = index & (_LANES - 1)
    parts = []
    for sublane_block in range(members // _SUBLANES):
        part = jnp.zeros((_SUBLANES, _LANES), _I32)
        block_slice = slice(sublane_block * _SUBLANES, (sublane_block + 1) * _SUBLANES)
        low_bits_block = low_bits[block_slice]
        high_bits_block = high_bits[block_slice]
        for row_idx, row_vals in enumerate(table_rows):
            got = jnp.take_along_axis(
                jnp.broadcast_to(row_vals, (_SUBLANES, _LANES)),
                low_bits_block,
                axis=1,
            )
            part = jnp.where(high_bits_block == row_idx, got, part)
        parts.append(part)
    return jnp.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]


def _accumulate_nibble_bin(
    counters: list[jax.Array], bin_idx: jax.Array
) -> list[jax.Array]:
    """Increment packed 4-bit counter bins at ``bin_idx`` across words.

    Args:
        counters: Existing list of packed nibble counter arrays.
        bin_idx: Non-negative bin index (out-of-range indices are ignored).

    Returns:
        Updated list of packed nibble counter arrays.
    """
    one = jnp.left_shift(1, (bin_idx & (_RANKS_PER_COUNTER - 1)) << _NIBBLE_POS_SHIFT)
    word = bin_idx >> _COUNTER_WORD_SHIFT
    return [
        counter + jnp.where(word == word_idx, one, 0)
        for word_idx, counter in enumerate(counters)
    ]


def _count_primary_routes(
    slabs_ref: jax.Ref, tab_ref: jax.Ref, *, spec: _PlanSpec, div: _FastDivider
) -> _PrimaryRouteState:
    """Extract primary slots, group IDs, and per-rank/per-group route totals.

    Args:
        slabs_ref: Padded gathered routing words ``[K, members, 128]``.
        tab_ref: Replica plan table ``[40, 128]``.
        spec: Static kernel geometry.
        div: Exact floor divider for ``slots_per_rank``.

    Returns:
        ``_PrimaryRouteState`` containing extracted primaries, groups, token
        primary sums, primary rank loads, and per-group route counts.
    """
    shape = (spec.members, _LANES)
    num_slots = spec.ranks * spec.slots_per_rank
    num_group_rows = -(-num_slots // _LANES)
    group_rows = [
        tab_ref[_GROUP_ROW_OFFSET + idx : _GROUP_ROW_OFFSET + idx + 1, :]
        for idx in range(num_group_rows)
    ]
    primary_slots: list[jax.Array] = []
    total = jnp.zeros(shape, _I32)
    for k in range(spec.topk):
        prim = (slabs_ref[k] >> _HALF_WORD_BITS) >> spec.order_bits
        prim = jnp.where(prim < num_slots, prim, -1)
        primary_slots.append(prim)
        total = total + jnp.maximum(prim, 0)

    group_counters = -(-spec.groups // _RANKS_PER_COUNTER)
    rank_count = [jnp.zeros(shape, _I32) for _ in range(spec.num_counters)]
    group_count = [jnp.zeros(shape, _I32) for _ in range(group_counters)]
    group_ids: list[jax.Array] = []
    for prim in primary_slots:
        routed = prim >= 0
        gid = jnp.where(
            routed,
            _lookup_table_rows(group_rows, jnp.maximum(prim, 0), spec.members),
            -1,
        )
        group_ids.append(gid)
        rank = jnp.where(
            routed,
            div.divide(jnp.maximum(prim, 0)),
            _RANKS_PER_COUNTER * spec.num_counters,
        )
        rank_count = _accumulate_nibble_bin(rank_count, rank)
        g_bin = jnp.where(gid >= 0, gid, _RANKS_PER_COUNTER * group_counters)
        group_count = _accumulate_nibble_bin(group_count, g_bin)

    return _PrimaryRouteState(
        primary_slots=primary_slots,
        group_ids=group_ids,
        total=total,
        prim_load=_nibble_totals(rank_count),
        group_totals=_nibble_totals(group_count),
    )


def _rank_share(
    held_rows: list[jax.Array], alloc: jax.Array, sublanes: jax.Array
) -> jax.Array:
    """Compute per-rank route totals contributed by allocated replica instances.

    Args:
        held_rows: List of 16 ``[1, 128]`` rows listing instances held per rank.
        alloc: ``[8, 128]`` route allocation across ``(instance, group)``.
        sublanes: ``[8, 128]`` sublane index iota.

    Returns:
        ``[1, 128]`` int32 array with rank ``r``'s allocated routes in lane ``r``.
    """
    out = jnp.zeros((1, _LANES), _I32)
    for entry in held_rows:
        col = jnp.take_along_axis(
            alloc, jnp.broadcast_to(entry & (_LANES - 1), (_SUBLANES, _LANES)), axis=1
        )
        matched = (sublanes == (entry >> _LANE_SHIFT)) & (entry >= 0)
        out = out + jnp.where(matched, col, 0).sum(axis=0, keepdims=True)
    return out


def _bisect_group_target(
    others: jax.Array, valid: jax.Array, group_counts: jax.Array
) -> jax.Array:
    """Water-fill each group's routes over its valid instance ranks via bisection.

    Args:
        others: ``[8, 128]`` rank loads excluding this group's current share.
        valid: ``[8, 128]`` bool mask of active instances per group.
        group_counts: ``[8, 128]`` broadcasted per-group route totals.

    Returns:
        ``[8, 128]`` target integer route allocation per instance and group.
    """
    lo = jnp.broadcast_to(jnp.min(others, axis=0, keepdims=True), (_SUBLANES, _LANES))
    hi = lo + group_counts
    for _ in range(_BISECT_STEPS):
        mid = (lo + hi + 1) >> 1
        fits = _sublane_sum(jnp.maximum(mid - others, 0)) <= group_counts
        lo = jnp.where(fits, mid, lo)
        hi = jnp.where(fits, hi, mid - 1)
    target = jnp.maximum(lo - others, 0)
    leftover = group_counts - _sublane_sum(target)
    at_level = (others <= lo) & valid
    extra = at_level & (_sublane_scan(at_level.astype(_I32)) <= leftover)
    return target + jnp.where(extra, 1, 0)


def _balance_replica_splits(
    tab_ref: jax.Ref, prim_load: jax.Array, group_totals: jax.Array
) -> jax.Array:
    """Run 8 rounds of damped simultaneous water-filling over replicated groups.

    Args:
        tab_ref: Replica plan table ``[40, 128]``.
        prim_load: ``[1, 128]`` initial primary routes per rank.
        group_totals: ``[1, 128]`` total routes per replicated group.

    Returns:
        ``[8, 128]`` inclusive prefix sums over instance allocations per group.
    """
    sublanes = jax.lax.broadcasted_iota(_I32, (_SUBLANES, _LANES), 0)
    inst_rank = tab_ref[0:REPLICA_INSTANCES, :]
    valid = inst_rank >= 0
    held_rows = [
        tab_ref[_HELD_ROW_OFFSET + idx : _HELD_ROW_OFFSET + idx + 1, :]
        for idx in range(_RANK_INSTANCES)
    ]
    group_counts_8 = jnp.broadcast_to(group_totals, (_SUBLANES, _LANES))
    base = prim_load - _rank_share(
        held_rows, jnp.where(sublanes == 0, group_counts_8, 0), sublanes
    )
    num_inst = jnp.maximum(_sublane_sum(valid.astype(_I32)), 1)
    alloc = jnp.where(valid, group_counts_8 // num_inst, 0)
    alloc = alloc + jnp.where(sublanes == 0, group_counts_8 - _sublane_sum(alloc), 0)

    for _ in range(_SPLIT_ROUNDS):
        load = jnp.broadcast_to(
            base + _rank_share(held_rows, alloc, sublanes), (_SUBLANES, _LANES)
        )
        others = jnp.take_along_axis(load, jnp.maximum(inst_rank, 0), axis=1) - alloc
        others = jnp.where(valid, others, _INF_LOAD)
        target = _bisect_group_target(others, valid, group_counts_8)
        alloc = (alloc + target) >> 1
        alloc = alloc + jnp.where(
            sublanes == 0, group_counts_8 - _sublane_sum(alloc), 0
        )
    return _sublane_scan(alloc)


def _assign_serving_slots(
    tab_ref: jax.Ref,
    serve_ref: jax.Ref,
    routes: _PrimaryRouteState,
    cumulative_alloc: jax.Array,
    *,
    spec: _PlanSpec,
) -> None:
    """Assign each routed token's serving slot from balanced cumulative splits.

    Args:
        tab_ref: Replica plan table ``[40, 128]``.
        serve_ref: Output reference ``[K, members, 128]`` for serving slots.
        routes: Extracted primary slots, group IDs, and token primary sums.
        cumulative_alloc: ``[8, 128]`` cumulative instance allocations per group.
        spec: Static kernel geometry.
    """
    inst_slot = tab_ref[_INST_SLOT_ROW_OFFSET : _INST_SLOT_ROW_OFFSET + _SUBLANES, :]
    cum_rows = [
        jnp.broadcast_to(cumulative_alloc[idx : idx + 1, :], (_SUBLANES, _LANES))
        for idx in range(REPLICA_INSTANCES - 1)
    ]
    slot_rows = [
        jnp.broadcast_to(inst_slot[idx : idx + 1, :], (_SUBLANES, _LANES))
        for idx in range(REPLICA_INSTANCES)
    ]
    n_row = jnp.broadcast_to(routes.group_totals, (_SUBLANES, _LANES))
    key_mask = (1 << _KEY_BITS) - 1

    for k in range(spec.topk):
        prim, gid = routes.primary_slots[k], routes.group_ids[k]
        key = (
            (routes.total * _KEY_TOTAL_MUL + prim * _KEY_PRIMARY_MUL) >> _KEY_SHIFT_PRE
        ) & key_mask
        parts = []
        for sublane_block in range(spec.members // _SUBLANES):
            block_slice = slice(
                sublane_block * _SUBLANES, (sublane_block + 1) * _SUBLANES
            )
            group_ids_8 = jnp.maximum(gid[block_slice], 0)
            bucket = (
                key[block_slice] * jnp.take_along_axis(n_row, group_ids_8, axis=1)
            ) >> _KEY_BITS
            inst = jnp.zeros((_SUBLANES, _LANES), _I32)
            for idx in range(REPLICA_INSTANCES - 1):
                inst = inst + (
                    jnp.take_along_axis(cum_rows[idx], group_ids_8, axis=1) <= bucket
                ).astype(_I32)
            slot = prim[block_slice]
            for idx in range(1, REPLICA_INSTANCES):
                slot = jnp.where(
                    inst == idx,
                    jnp.take_along_axis(slot_rows[idx], group_ids_8, axis=1),
                    slot,
                )
            parts.append(jnp.where(gid[block_slice] >= 0, slot, prim[block_slice]))
        serve_ref[k] = jnp.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]


def _build_reach_and_counters(
    slabs_ref: jax.Ref,
    serve_ref: jax.Ref | None,
    reach_ref: jax.Ref,
    *,
    spec: _PlanSpec,
    div: _FastDivider,
) -> tuple[list[jax.Array], list[jax.Array]]:
    """Build per-token EP reach bitmasks and 4-bit per-rank route counters.

    Args:
        slabs_ref: Padded gathered routing words ``[K, members, 128]``.
        serve_ref: Optional balanced serving slots ``[K, members, 128]``.
        reach_ref: Scratch reference ``[num_words, members, 128]`` to populate.
        spec: Static kernel geometry.
        div: Exact floor divider for ``slots_per_rank``.

    Returns:
        Tuple ``(reach_words, counter_words)``.
    """
    shape = (spec.members, _LANES)
    num_slots = spec.ranks * spec.slots_per_rank
    reach = [jnp.zeros(shape, _I32) for _ in range(spec.num_words)]
    counters = [jnp.zeros(shape, _I32) for _ in range(spec.num_counters)]
    for k in range(spec.topk):
        if serve_ref is not None:
            slot = serve_ref[k]
        else:
            slot = slabs_ref[k] >> _HALF_WORD_BITS
            if spec.order_bits:
                slot = slot >> spec.order_bits
        routed = (slot >= 0) & (slot < num_slots)
        rank = jnp.where(
            routed,
            div.divide(jnp.maximum(slot, 0)),
            _RANKS_PER_COUNTER * spec.num_counters,
        )
        bit = jnp.left_shift(1, rank & _WORD_SHIFT_MASK)
        for word_idx in range(spec.num_words):
            in_word = routed & ((rank >> _RANK_WORD_SHIFT) == word_idx)
            reach[word_idx] = reach[word_idx] | jnp.where(in_word, bit, 0)
        counters = _accumulate_nibble_bin(counters, rank)
    for word_idx in range(spec.num_words):
        reach_ref[word_idx] = reach[word_idx]
    return reach, counters


def _count_received_rows_excess(
    _unused: jax.Array, *, reach: list[jax.Array], rows: int
) -> jax.Array:
    """Count maximum received unique token rows across all ranks minus ``rows``.

    Args:
        _unused: Dummy operand required by ``jax.lax.cond``.
        reach: Per-token EP rank reach bitmasks.
        rows: Capacity row budget per rank.

    Returns:
        Scalar int32 ``max_received_rows - rows``.
    """
    most = jnp.int32(0)
    for reach_word in reach:
        for bit_pos in range(_HALF_WORD_LANES):
            pair_sum = ((reach_word >> bit_pos) & _BIT_PAIR_MASK).sum(
                axis=0, keepdims=True
            )
            pair_sum = pair_sum.sum(axis=1, keepdims=True)
            pair_max = jnp.maximum(
                pair_sum & _LOW_HALF_MASK, pair_sum >> _HALF_WORD_BITS
            )
            most = jnp.maximum(most, jnp.max(pair_max))
    return most - rows


def _no_received_overflow(_unused: jax.Array) -> jax.Array:
    """Return a negative sentinel when received rows cannot exceed capacity.

    Args:
        _unused: Dummy operand required by ``jax.lax.cond``.

    Returns:
        Scalar int32 ``-1``.
    """
    return jnp.int32(-1)


def _check_capacity_overflow(
    reach: list[jax.Array], counters: list[jax.Array], *, spec: _PlanSpec
) -> jax.Array:
    """Determine whether any rank exceeds its row or route capacity buffer.

    Args:
        reach: Per-token EP rank reach bitmasks.
        counters: Packed 4-bit per-rank route counters.
        spec: Static kernel geometry.

    Returns:
        Scalar boolean array set to ``True`` on overflow.
    """
    parts = []
    for counter in counters:
        for nibbles in (
            counter & _NIBBLE_MASK,
            (counter >> _NIBBLE_SHIFT) & _NIBBLE_MASK,
        ):
            per_lane = nibbles.sum(axis=0, keepdims=True)
            parts.extend(
                [
                    per_lane & _BYTE_PAIR_MASK,
                    (per_lane >> _BYTE_SHIFT) & _BYTE_PAIR_MASK,
                ]
            )
    totals = jnp.concatenate(parts, axis=0).sum(axis=1, keepdims=True)
    max_routes = jnp.max(
        jnp.maximum(totals & _LOW_HALF_MASK, totals >> _HALF_WORD_BITS)
    )
    worst = max_routes - spec.routes

    for col in range(spec.tp_size):
        mask0 = _column_mask(col, spec.tp_size, 0, spec.ranks)
        sent = jax.lax.population_count(reach[0] & mask0)
        for word_idx in range(1, spec.num_words):
            mask_w = _column_mask(col, spec.tp_size, word_idx, spec.ranks)
            sent = sent + jax.lax.population_count(reach[word_idx] & mask_w)
        worst = jnp.maximum(worst, jnp.max(sent.sum(axis=1, keepdims=True)) - spec.rows)

    recv_excess = jax.lax.cond(
        max_routes > spec.rows,
        functools.partial(_count_received_rows_excess, reach=reach, rows=spec.rows),
        _no_received_overflow,
        0,
    )
    return jnp.maximum(worst, recv_excess) > 0


def _select_reach_word(reach: list[jax.Array], rank: jax.Array) -> jax.Array:
    """Select the 32-rank bitmask word holding ``rank``.

    Args:
        reach: List of 1 or 2 reach bitmask arrays.
        rank: EP rank index (scalar or array).

    Returns:
        Reach bitmask word covering ``rank``.
    """
    if len(reach) > 1:
        return jnp.where(rank >= _BITS_PER_WORD, reach[1], reach[0])
    return reach[0]


def _write_column_schedule(
    reach: list[jax.Array],
    outputs: _PlanOutputs[jax.Ref],
    ep_rank: jax.Array,
    overflow: jax.Array,
    *,
    spec: _PlanSpec,
) -> None:
    """Write TP-column send/receive sizes, offsets, landing indices, and ``in_row``.

    Args:
        reach: Per-token EP rank reach bitmasks.
        outputs: Output kernel references.
        ep_rank: Local EP rank scalar.
        overflow: Global capacity overflow flag.
        spec: Static kernel geometry.
    """
    shape = (spec.members, _LANES)
    tp_col = ep_rank % spec.tp_size
    dp_idx = ep_rank // spec.tp_size
    lane = jax.lax.broadcasted_iota(_I32, shape, 1)
    row = jax.lax.broadcasted_iota(_I32, shape, 0)

    counts = jnp.zeros(shape, _I32)
    for member in range(spec.num_members):
        target_rank = member * spec.tp_size + tp_col
        word = _select_reach_word(reach, target_rank)
        reached = ((word >> (target_rank & _WORD_SHIFT_MASK)) & 1).sum(
            axis=1, keepdims=True
        )
        counts = jnp.where(lane == member, reached, counts)
    counts = jnp.where(overflow, 0, counts)

    send_sizes = jnp.where(row == dp_idx, counts, 0).sum(axis=0, keepdims=True)
    landing = jnp.where(row < dp_idx, counts, 0).sum(axis=0, keepdims=True)
    recv_sizes = jnp.where(lane == dp_idx, counts, 0).sum(axis=1, keepdims=True)
    send_start = _lane_scan(send_sizes) - send_sizes
    recv_start = _sublane_scan_excl(jnp.broadcast_to(recv_sizes, shape))

    outputs.send_start[...] = send_start[0, : spec.num_members]
    outputs.send_sizes[...] = send_sizes[0, : spec.num_members]
    outputs.send_landing[...] = landing[0, : spec.num_members]
    outputs.recv_sizes[...] = jnp.where(
        row == lane, jnp.broadcast_to(recv_sizes, shape), 0
    ).sum(axis=0)[: spec.num_members]

    my_word = _select_reach_word(reach, ep_rank)
    mine = (my_word >> (ep_rank & _WORD_SHIFT_MASK)) & 1
    outputs.in_row[...] = recv_start + _lane_scan(mine) - 1
    outputs.overflow[0] = overflow.astype(_I32)
    outputs.src_rows[0] = recv_sizes.sum()


def _fill_send_index_tile(
    compacted_ids: jax.Array, base8: jax.Array, tile_idx: int, *, num_members: int
) -> jax.Array:
    """Compute one ``[8, 128]`` tile of the compacted ``send_index`` vector.

    Args:
        compacted_ids: ``[members, 128]`` compacted source indices per destination.
        base8: ``[8, 128]`` starting send offsets per destination member.
        tile_idx: Tile index along the flattened send buffer.
        num_members: Active DP member count.

    Returns:
        ``[8, 128]`` int32 tile of source indices for send rows in this tile.
    """
    tile_size = _SUBLANES * _LANES
    row_pos = (
        tile_idx * tile_size
        + jax.lax.broadcasted_iota(_I32, (_SUBLANES, _LANES), 0) * _LANES
        + jax.lax.broadcasted_iota(_I32, (_SUBLANES, _LANES), 1)
    )
    member = jnp.zeros((_SUBLANES, _LANES), _I32) - 1
    for dst in range(num_members):
        member = member + (base8[:, dst : dst + 1] <= row_pos).astype(_I32)
    member = jnp.maximum(member, 0)
    local_pos = jnp.clip(
        row_pos - jnp.take_along_axis(base8, member, axis=1), 0, _LANES - 1
    )
    out = jnp.zeros((_SUBLANES, _LANES), _I32)
    for dst in range(num_members):
        picked = jnp.take_along_axis(
            jnp.broadcast_to(compacted_ids[dst : dst + 1, :], (_SUBLANES, _LANES)),
            local_pos,
            axis=1,
        )
        out = jnp.where(member == dst, picked, out)
    return out


def _write_send_index(
    reach_ref: jax.Ref,
    outputs: _PlanOutputs[jax.Ref],
    ep_rank: jax.Array,
    *,
    spec: _PlanSpec,
) -> None:
    """Compact local tokens per destination member into ``outputs.send_index``.

    Args:
        reach_ref: Scratch reference ``[num_words, members, 128]``.
        outputs: Output kernel references.
        ep_rank: Local EP rank scalar.
        spec: Static kernel geometry.
    """
    shape = (spec.members, _LANES)
    tp_col = ep_rank % spec.tp_size
    dp_idx = ep_rank // spec.tp_size
    lane = jax.lax.broadcasted_iota(_I32, shape, 1)
    row = jax.lax.broadcasted_iota(_I32, shape, 0)

    own = [
        reach_ref[word_idx, pl.ds(dp_idx, 1), :] for word_idx in range(spec.num_words)
    ]
    target_rank = row * spec.tp_size + tp_col
    word = _select_reach_word(own, target_rank)
    to_member = jnp.where(
        row < spec.num_members, (word >> (target_rank & _WORD_SHIFT_MASK)) & 1, 0
    )
    compacted_ids, prefix = _compact_lanes(to_member)
    sizes = prefix[:, _LANES - 1 : _LANES]
    base = jnp.where(
        row == lane, _sublane_scan_excl(jnp.broadcast_to(sizes, shape)), 0
    ).sum(axis=0, keepdims=True)
    base8 = jnp.broadcast_to(base, (_SUBLANES, _LANES))

    for tile_idx in range(outputs.send_index.shape[0] // _SUBLANES):
        outputs.send_index[tile_idx * _SUBLANES : (tile_idx + 1) * _SUBLANES, :] = (
            _fill_send_index_tile(
                compacted_ids, base8, tile_idx, num_members=spec.num_members
            )
        )
    outputs.count[0] = jnp.minimum(sizes.sum(), spec.rows)


def _plan_kernel(
    inputs: _PlanInputs[jax.Ref],
    outputs: _PlanOutputs[jax.Ref],
    scratch: _PlanScratch[jax.Ref],
    *,
    spec: _PlanSpec,
) -> None:
    """Compute the full dispatch plan and optional replica balance in one launch.

    Args:
        inputs: Kernel input refs (``ep_rank``, ``words``, optional ``replica_plan``).
        outputs: Kernel output refs for sizes, offsets, indices, and serving slots.
        scratch: VMEM scratch refs for padded slabs and reach bitmasks.
        spec: Derived static geometry for this exchange step.
    """
    div = _divider(spec.slots_per_rank, spec.ranks * spec.slots_per_rank)
    if div is None:
        msg = f"No exact divider for slots_per_rank={spec.slots_per_rank}"
        raise ValueError(msg)

    shape = (spec.members, _LANES)
    for k in range(spec.topk):
        scratch.slabs[k] = jnp.full(shape, _EMPTY_WORD, _I32)
        scratch.slabs[k, : spec.num_members, : spec.num_tokens] = inputs.words[:, k, :]

    if spec.groups > 0:
        if inputs.replica_plan is None or outputs.serving is None:
            msg = "replica_plan and serving refs are required when groups > 0"
            raise ValueError(msg)
        route_state = _count_primary_routes(
            scratch.slabs, inputs.replica_plan, spec=spec, div=div
        )
        cumulative_alloc = _balance_replica_splits(
            inputs.replica_plan, route_state.prim_load, route_state.group_totals
        )
        _assign_serving_slots(
            inputs.replica_plan,
            outputs.serving,
            route_state,
            cumulative_alloc,
            spec=spec,
        )

    reach, counters = _build_reach_and_counters(
        scratch.slabs, outputs.serving, scratch.reach, spec=spec, div=div
    )
    overflow = _check_capacity_overflow(reach, counters, spec=spec)
    ep_rank = inputs.ep_rank[0]
    _write_column_schedule(reach, outputs, ep_rank, overflow, spec=spec)
    _write_send_index(scratch.reach, outputs, ep_rank, spec=spec)


def _validate_exchange_inputs(
    words: jax.Array,
    config: ExchangePlanConfig,
    replica_plan: jax.Array | None,
) -> tuple[int, int, int, int]:
    """Validate ``exchange_plan`` inputs and return ``(D, K, S, groups)``.

    Args:
        words: Gathered routing words ``[D, K, S]`` int32.
        config: Static exchange configuration.
        replica_plan: Optional ``[40, 128]`` replica plan table.

    Returns:
        Tuple ``(num_members, topk, num_tokens, groups)``.

    Raises:
        ValueError: If shapes, dtypes, capacity bounds, or replica limits fail.
    """
    if words.ndim != _WORDS_NDIM:
        msg = f"exchange_plan expects 3D words [D, K, S], got shape {words.shape}"
        raise ValueError(msg)
    if words.dtype != _I32:
        msg = f"exchange_plan requires int32 words, got dtype {words.dtype}"
        raise ValueError(msg)
    num_members, topk, num_tokens = words.shape
    if config.rows <= 0 or config.routes <= 0:
        msg = (
            "exchange_plan requires positive rows and routes, "
            f"got rows={config.rows}, routes={config.routes}"
        )
        raise ValueError(msg)
    max_slots = max_packed_slots(config.order_bits)
    geometry = ExchangePlanGeometry(
        num_members=num_members,
        tp_size=config.tp_size,
        num_tokens=num_tokens,
        topk=topk,
        slots_per_rank=config.slots_per_rank,
        order_bits=config.order_bits,
    )
    if not exchange_plan_supported(geometry):
        msg = (
            f"exchange_plan does not take {num_members} members x TP "
            f"{config.tp_size}, {num_tokens} tokens, top-{topk}, "
            f"{config.slots_per_rank} slots per rank, "
            f"order_bits={config.order_bits} (max_packed_slots={max_slots})"
        )
        raise ValueError(msg)
    groups = 0
    if replica_plan is not None:
        if replica_plan.shape != REPLICA_PLAN_SHAPE:
            msg = f"replica_plan must be {REPLICA_PLAN_SHAPE}, got {replica_plan.shape}"
            raise ValueError(msg)
        num_slots = num_members * config.tp_size * config.slots_per_rank
        if num_slots > _PLAN_SLOTS:
            msg = (
                f"exchange_plan with replica_plan supports at most {_PLAN_SLOTS} "
                f"physical slots, got {num_slots}"
            )
            raise ValueError(msg)
        groups = REPLICA_GROUPS
    return num_members, topk, num_tokens, groups


@functools.partial(jax.jit, static_argnames=("config",))
def exchange_plan(
    words: jax.Array,
    ep_rank: jax.Array,
    config: ExchangePlanConfig,
    *,
    replica_plan: jax.Array | None = None,
) -> ExchangePlan:
    """Compute the capacity exchange dispatch plan from gathered routing words.

    ``words`` ``[D, K, S]`` int32 carries each member's packed route words with
    the slot ID in the upper 16 bits (shifted left by ``config.order_bits``
    when owner order is also packed); empty slots carry ID ``-1``. When
    ``replica_plan`` is supplied, the upper IDs carry primary slots and the
    kernel selects load-balanced serving slots via 8-round per-step bisection.

    Args:
        words: Gathered packed routing words ``[D, K, S]`` int32.
        ep_rank: Single-element int32 array holding this rank's EP index.
        config: Static exchange geometry, capacities, and execution options.
        replica_plan: Optional ``[40, 128]`` int32 table from
            ``replica_plan_table``.

    Returns:
        ``ExchangePlan`` populated for ``ep_rank``.
    """
    num_members, topk, num_tokens, groups = _validate_exchange_inputs(
        words, config, replica_plan
    )
    members, ranks, num_words, num_counters = _shapes(num_members, config.tp_size)
    index_rows = -(-config.rows // (_SUBLANES * _LANES)) * _SUBLANES
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)

    spec = _PlanSpec(
        num_members=num_members,
        tp_size=config.tp_size,
        num_tokens=num_tokens,
        topk=topk,
        slots_per_rank=config.slots_per_rank,
        rows=config.rows,
        routes=config.routes,
        order_bits=config.order_bits,
        groups=groups,
        members=members,
        ranks=ranks,
        num_words=num_words,
        num_counters=num_counters,
    )
    in_specs = _PlanInputs(
        ep_rank=smem, words=vmem, replica_plan=vmem if groups else None
    )
    out_shape = _PlanOutputs(
        send_start=jax.ShapeDtypeStruct((num_members,), _I32),
        send_sizes=jax.ShapeDtypeStruct((num_members,), _I32),
        send_landing=jax.ShapeDtypeStruct((num_members,), _I32),
        recv_sizes=jax.ShapeDtypeStruct((num_members,), _I32),
        overflow=jax.ShapeDtypeStruct((1,), _I32),
        count=jax.ShapeDtypeStruct((1,), _I32),
        src_rows=jax.ShapeDtypeStruct((1,), _I32),
        send_index=jax.ShapeDtypeStruct((index_rows, _LANES), _I32),
        in_row=jax.ShapeDtypeStruct((members, _LANES), _I32),
        serving=jax.ShapeDtypeStruct((topk, members, _LANES), _I32) if groups else None,
    )
    out_specs = _PlanOutputs(
        send_start=vmem,
        send_sizes=vmem,
        send_landing=vmem,
        recv_sizes=vmem,
        overflow=smem,
        count=smem,
        src_rows=smem,
        send_index=vmem,
        in_row=vmem,
        serving=vmem if groups else None,
    )
    scratch = _PlanScratch(
        slabs=pltpu.VMEM((topk, members, _LANES), _I32),
        reach=pltpu.VMEM((num_words, members, _LANES), _I32),
    )
    suffix = "-balanced" if groups else ""
    raw = pl.pallas_call(
        functools.partial(_plan_kernel, spec=spec),
        out_shape=out_shape,
        in_specs=[in_specs],
        out_specs=out_specs,
        scratch_shapes=[scratch],
        interpret=config.interpret,
        name=(
            f"exchange_plan-d_{num_members}-t_{config.tp_size}"
            f"-s_{num_tokens}-r_{config.rows}{suffix}"
        ),
    )(_PlanInputs(ep_rank=ep_rank, words=words, replica_plan=replica_plan))

    serving = (
        raw.serving[:, :num_members, :num_tokens] if raw.serving is not None else None
    )
    return ExchangePlan(
        overflow=raw.overflow[0] != 0,
        send_start=raw.send_start,
        send_sizes=raw.send_sizes,
        send_landing=raw.send_landing,
        recv_sizes=raw.recv_sizes,
        count=raw.count,
        src_rows=raw.src_rows,
        send_index=raw.send_index.reshape(-1)[: config.rows],
        in_row=raw.in_row[:num_members, :num_tokens],
        serving=serving,
    )
