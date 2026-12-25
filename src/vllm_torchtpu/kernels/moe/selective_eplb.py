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
"""Selective MoE expert replication and SMEM prefill load balancing.

Provides:
  - Cyclic replica-shift and owner-table builders for uniform and selective
    (partial-slot) expert replication across EP ranks.
  - A deterministic, two-owner SMEM Pallas diffusion router for prefill
    (``route_replicated_prefill_experts``).
"""

from __future__ import annotations

import functools

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
from jax import lax

DEFAULT_PREFILL_MIN_TOKENS = 128

_DIFFUSION_ITERS = 8
_Q8_SHIFT = 8
_Q8_ONE = 1 << _Q8_SHIFT
_Q8_HALF = _Q8_ONE // 2
_Q8_MASK = _Q8_ONE - 1
_DAMPING_Q8 = 205  # round(0.8 * 256)


def resolve_expert_replication(
    num_experts: int, ep_size: int, num_redundant_experts: int = 0
) -> tuple[int, int]:
    """Split a redundant-expert budget into full and per-rank extra replicas.

    Args:
        num_experts: Total logical experts (positive multiple of ``ep_size``).
        ep_size: Number of EP ranks (``>= 1``).
        num_redundant_experts: Extra physical expert slots across all EP ranks,
            matching vLLM's ``EPLBConfig.num_redundant_experts`` (``0`` disables
            replication; must be a non-negative multiple of ``ep_size``).

    Returns:
        ``(num_replicas, extra_slots_per_rank)`` where each rank holds
        ``num_replicas * (num_experts // ep_size) + extra_slots_per_rank``
        physical slots.

    Raises:
        ValueError: If counts are out of range, misaligned with ``ep_size``, or
            require more than ``ep_size`` copies of any expert.
    """
    if ep_size < 1 or num_experts < 1 or num_experts % ep_size != 0:
        raise ValueError(
            f"num_experts ({num_experts}) must be a positive multiple of "
            f"ep_size ({ep_size} >= 1)."
        )
    if num_redundant_experts < 0 or num_redundant_experts % ep_size != 0:
        raise ValueError(
            f"num_redundant_experts ({num_redundant_experts}) must be a "
            f"non-negative multiple of ep_size ({ep_size})."
        )
    num_primary = num_experts // ep_size
    extra_per_rank = num_redundant_experts // ep_size
    num_replicas = 1 + extra_per_rank // num_primary
    extra_slots_per_rank = extra_per_rank % num_primary
    max_replicas = num_replicas + (1 if extra_slots_per_rank > 0 else 0)
    if max_replicas > ep_size:
        raise ValueError(
            f"num_redundant_experts ({num_redundant_experts}) requires "
            f"{max_replicas} copies per expert, exceeding ep_size ({ep_size})."
        )
    return num_replicas, extra_slots_per_rank


def build_replica_shifts(
    num_experts: int, ep_size: int, num_replicas: int
) -> tuple[tuple[int, ...], ...]:
    """Build cyclic EP rank shifts of shape ``[num_replicas, num_primary]``.

    Primary expert ``e = primary_rank * num_primary + slot`` resides on
    ``primary_rank`` at local slot ``slot`` (``shifts[0][slot] == 0``). Replica
    ``k`` resides on ``(primary_rank + shifts[k][slot]) % ep_size`` at local
    slot ``k * num_primary + slot``.
    """
    if ep_size < 1 or num_experts < 1 or num_experts % ep_size != 0:
        raise ValueError(
            f"num_experts ({num_experts}) must be a positive multiple of "
            f"ep_size ({ep_size} >= 1)."
        )
    if not 1 <= num_replicas <= ep_size:
        raise ValueError(f"num_replicas ({num_replicas}) must be in [1, {ep_size}].")
    num_primary = num_experts // ep_size
    shifts: list[tuple[int, ...]] = [(0,) * num_primary]
    if num_replicas == 1:
        return tuple(shifts)

    step = max(1, ep_size // num_primary)
    # Odd offsets first so replica 1 avoids s_a + s_b == 0 (mod ep_size) pairs.
    offsets = [o for o in range(1, step) if o % 2 == 1] + [
        o for o in range(1, step) if o % 2 == 0
    ]
    pool: list[int] = []
    seen: set[int] = {0}
    for offset in offsets:
        for slot in range(num_primary):
            shift = (offset + slot * step) % ep_size
            if shift not in seen:
                pool.append(shift)
                seen.add(shift)
    for shift in range(1, ep_size):
        if shift not in seen:
            pool.append(shift)
            seen.add(shift)

    used_global: set[int] = {0}
    cursor = 0
    for replica in range(1, num_replicas):
        row: list[int] = []
        for slot in range(num_primary):
            used_slot = {shifts[prev][slot] for prev in range(replica)}
            picked: int | None = None
            for _ in range(len(pool)):
                candidate = pool[cursor % len(pool)]
                cursor += 1
                if candidate not in used_global and candidate not in used_slot:
                    picked = candidate
                    break
            if picked is None:
                picked = next(c for c in pool if c not in used_slot)
            used_global.add(picked)
            row.append(picked)
        shifts.append(tuple(row))
    return tuple(shifts)


def build_selective_replica_shifts(
    num_experts: int,
    ep_size: int,
    extra_slots_per_rank: int,
    *,
    num_replicas: int = 1,
) -> tuple[tuple[int, ...], ...]:
    """Build rank shifts for selective replication of leading primary slots.

    Returns ``num_replicas`` rows of length ``num_primary`` followed by one row
    of length ``extra_slots_per_rank`` covering primary slots
    ``[0, extra_slots_per_rank)``. Prefers odd shifts below ``ep_size // 2`` to
    avoid 2-cycles and spread each rank's partners across distinct EP ranks.
    """
    if ep_size < 2 or num_experts < 1 or num_experts % ep_size != 0:
        raise ValueError(
            f"num_experts ({num_experts}) must be a positive multiple of "
            f"ep_size ({ep_size} >= 2)."
        )
    num_primary = num_experts // ep_size
    if not 1 <= extra_slots_per_rank < num_primary:
        raise ValueError(
            f"extra_slots_per_rank ({extra_slots_per_rank}) must be in "
            f"[1, {num_primary})."
        )
    if not 1 <= num_replicas < ep_size:
        raise ValueError(f"num_replicas ({num_replicas}) must be in [1, {ep_size}).")
    base_shifts = build_replica_shifts(num_experts, ep_size, num_replicas)
    half = ep_size // 2
    pool: list[int] = (
        [s for s in range(1, half) if s % 2 == 1]
        + [s for s in range(2, half + 1) if s % 2 == 0]
        + ([half] if half % 2 == 1 else [])
        + [s for s in range(half + 1, ep_size) if s % 2 == 1]
        + [s for s in range(half + 1, ep_size) if s % 2 == 0]
    )
    used_global = {s for row in base_shifts for s in row}
    extra_row: list[int] = []
    for slot in range(extra_slots_per_rank):
        used_slot = {base_shifts[k][slot] for k in range(num_replicas)}
        picked = next(
            (c for c in pool if c not in used_global and c not in used_slot),
            None,
        )
        if picked is None:
            picked = next(c for c in pool if c not in used_slot)
        used_global.add(picked)
        extra_row.append(picked)
    return (*base_shifts, tuple(extra_row))


def build_replica_owners(
    num_experts: int,
    ep_size: int,
    num_replicas: int,
    *,
    extra_slots_per_rank: int = 0,
) -> tuple[tuple[int, ...], ...]:
    """Return the owner EP rank table of shape ``[num_experts, num_owners]``.

    When ``extra_slots_per_rank == 0``, ``num_owners == num_replicas``.
    Otherwise ``num_owners == num_replicas + 1``: slots
    ``expert % num_primary < extra_slots_per_rank`` store their extra replica
    rank in the last column, and remaining (cold) slots repeat their primary
    rank.
    """
    if extra_slots_per_rank < 0:
        raise ValueError(
            f"extra_slots_per_rank must be >= 0, got {extra_slots_per_rank}."
        )
    if extra_slots_per_rank > 0:
        shifts = build_selective_replica_shifts(
            num_experts,
            ep_size,
            extra_slots_per_rank,
            num_replicas=num_replicas,
        )
    else:
        shifts = build_replica_shifts(num_experts, ep_size, num_replicas)
    num_primary = num_experts // ep_size
    owners: list[tuple[int, ...]] = []
    for expert in range(num_experts):
        primary_rank, slot = divmod(expert, num_primary)
        base = tuple(
            (primary_rank + shifts[k][slot]) % ep_size for k in range(num_replicas)
        )
        if extra_slots_per_rank > 0:
            extra_rank = (
                (primary_rank + shifts[-1][slot]) % ep_size
                if slot < extra_slots_per_rank
                else primary_rank
            )
            owners.append((*base, extra_rank))
        else:
            owners.append(base)
    return tuple(owners)


def _prefill_diffusion_smem_kernel(
    counts_ref,
    replica_shifts_ref,
    rank_ref,
    thresholds_ref,
    frac_q8_ref,
    loads_ref,
    cold_loads_ref,
    *,
    ep_size: int,
    num_primary: int,
    num_replicated: int,
    min_tokens: int,
) -> None:
    """Compute Q8 replica split thresholds in SMEM via damped load diffusion.

    Cold slots (``slot >= num_replicated``) are folded once into
    ``cold_loads_ref``. Uses float32 division with a one-step integer correction
    to match truncating integer division whenever ``|load0 - load1| * 205 <=
    2**24`` and ``load0 + load1 + 1 <= 2**24``.
    """
    hot_threshold = jnp.int32(min_tokens)
    ep_i32 = jnp.int32(ep_size)
    q8_shift = jnp.int32(_Q8_SHIFT)
    q8_one = jnp.int32(_Q8_ONE)
    q8_half = jnp.int32(_Q8_HALF)
    damping = jnp.int32(_DAMPING_Q8)

    def init_rank(rank, _carry):
        def init_replicated(slot, _inner):
            expert = rank * num_primary + slot
            frac_q8_ref[rank * num_replicated + slot] = jnp.where(
                counts_ref[expert] >= hot_threshold, q8_half, jnp.int32(0)
            )

        lax.fori_loop(0, num_replicated, init_replicated, None)
        if num_replicated < num_primary:
            cold_sum = lax.fori_loop(
                num_replicated,
                num_primary,
                lambda slot, acc: acc + counts_ref[rank * num_primary + slot],
                jnp.int32(0),
            )
            cold_loads_ref[rank] = cold_sum << q8_shift
        else:
            cold_loads_ref[rank] = jnp.int32(0)

    lax.fori_loop(0, ep_size, init_rank, None)

    def diffusion_step(_step, _carry):
        def reset_load(rank, _inner):
            loads_ref[rank] = cold_loads_ref[rank]

        lax.fori_loop(0, ep_size, reset_load, None)

        def accum_rank(rank, _inner):
            def accum_slot(slot, _slot_carry):
                count = counts_ref[rank * num_primary + slot]
                frac = frac_q8_ref[rank * num_replicated + slot]
                loads_ref[rank] = loads_ref[rank] + count * (q8_one - frac)
                peer_rank = rank + replica_shifts_ref[slot]
                peer_rank = jnp.where(
                    peer_rank >= ep_i32, peer_rank - ep_i32, peer_rank
                )
                loads_ref[peer_rank] = loads_ref[peer_rank] + count * frac

            lax.fori_loop(0, num_replicated, accum_slot, None)

        lax.fori_loop(0, ep_size, accum_rank, None)

        def scale_load(rank, _inner):
            loads_ref[rank] = loads_ref[rank] >> q8_shift

        lax.fori_loop(0, ep_size, scale_load, None)

        def update_rank(rank, _inner):
            load0 = loads_ref[rank]

            def update_slot(slot, _slot_carry):
                expert = rank * num_primary + slot
                idx = rank * num_replicated + slot
                is_hot = counts_ref[expert] >= hot_threshold
                peer_rank = rank + replica_shifts_ref[slot]
                peer_rank = jnp.where(
                    peer_rank >= ep_i32, peer_rank - ep_i32, peer_rank
                )
                load1 = loads_ref[peer_rank]
                num = (load0 - load1) * damping
                den = load0 + load1 + jnp.int32(1)
                abs_num = jnp.where(num >= 0, num, -num)
                quot = (abs_num.astype(jnp.float32) / den.astype(jnp.float32)).astype(
                    jnp.int32
                )
                quot = jnp.where(
                    (quot + jnp.int32(1)) * den <= abs_num,
                    quot + jnp.int32(1),
                    jnp.where(quot * den > abs_num, quot - jnp.int32(1), quot),
                )
                step = jnp.where(num >= 0, quot, -quot)
                next_frac = jnp.clip(frac_q8_ref[idx] + step, jnp.int32(0), q8_one)
                frac_q8_ref[idx] = jnp.where(is_hot, next_frac, jnp.int32(0))

            lax.fori_loop(0, num_replicated, update_slot, None)

        lax.fori_loop(0, ep_size, update_rank, None)

    lax.fori_loop(0, _DIFFUSION_ITERS, diffusion_step, None)

    my_rank = rank_ref[0]

    def write_replicated(slot, _carry):
        thresholds_ref[slot] = frac_q8_ref[my_rank * num_replicated + slot]
        primary_rank = my_rank - replica_shifts_ref[slot]
        primary_rank = jnp.where(
            primary_rank < jnp.int32(0), primary_rank + ep_i32, primary_rank
        )
        thresholds_ref[num_primary + slot] = frac_q8_ref[
            primary_rank * num_replicated + slot
        ]

    lax.fori_loop(0, num_replicated, write_replicated, None)
    if num_replicated < num_primary:

        def write_cold(slot, _carry):
            thresholds_ref[slot] = jnp.int32(0)

        lax.fori_loop(num_replicated, num_primary, write_cold, None)


def _prefill_diffusion_smem(
    counts: jax.Array,
    replica_shifts: tuple[int, ...],
    ep_rank: jax.Array,
    *,
    ep_size: int,
    num_primary: int,
    min_tokens: int,
    interpret: bool = False,
) -> jax.Array:
    """Return this rank's ``[num_primary + num_replicated]`` Q8 thresholds."""
    num_replicated = len(replica_shifts)
    shifts_arr = jnp.asarray(replica_shifts, dtype=jnp.int32)
    return pl.pallas_call(
        functools.partial(
            _prefill_diffusion_smem_kernel,
            ep_size=ep_size,
            num_primary=num_primary,
            num_replicated=num_replicated,
            min_tokens=min_tokens,
        ),
        out_shape=jax.ShapeDtypeStruct((num_primary + num_replicated,), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pltpu.SMEM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
            scratch_shapes=(
                pltpu.SMEM((ep_size * num_replicated,), jnp.int32),
                pltpu.SMEM((ep_size,), jnp.int32),
                pltpu.SMEM((ep_size,), jnp.int32),
            ),
        ),
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        interpret=interpret,
        name=f"moe_prefill_diffusion_ep{ep_size}_p{num_primary}_r{num_replicated}",
    )(counts, shifts_arr, ep_rank.reshape((1,)))


def route_replicated_prefill_experts(
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    ep_rank: jax.Array,
    *,
    ep_size: int,
    num_primary: int,
    num_replicas: int,
    extra_slots_per_rank: int = 0,
    min_tokens: int = DEFAULT_PREFILL_MIN_TOKENS,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Route replicated prefill tokens to local expert slots without collectives.

    Every valid ``(token, slot)`` pair (``0 <= id < num_experts`` and non-zero
    weight) is assigned to exactly one owner rank. Experts with fewer than
    ``min_tokens`` tokens or without a replica stay on their primary owner.

    Args:
        topk_ids: Global expert IDs of shape ``[num_tokens, top_k]``.
        topk_weights: Routing weights matching ``topk_ids.shape``.
        ep_rank: Scalar or shape-``(1,)`` integer EP rank for this device.
        ep_size: Number of EP ranks (``>= 2``).
        num_primary: Primary experts per EP rank (``>= 1``).
        num_replicas: Full replica count per expert.
        extra_slots_per_rank: Additional selectively replicated leading slots
            per rank.
        min_tokens: Minimum token count for an expert to split across replicas.
        interpret: Run the SMEM Pallas kernel in interpret mode (for CPU tests).

    Returns:
        ``(local_ids, masked_weights)`` with owned pairs mapped to
        ``[0, num_primary + num_replicated)`` and all other pairs set to
        ``(-1, 0.0)``.

    Raises:
        ValueError: If shapes or replication parameters are invalid.
        NotImplementedError: If the layout does not have exactly 2 owners per
            replicated expert.
    """
    if topk_ids.ndim != 2 or topk_weights.shape != topk_ids.shape:
        raise ValueError(
            f"Expected matching 2D topk_ids and topk_weights, got "
            f"{topk_ids.shape} and {topk_weights.shape}."
        )
    if min_tokens < 1:
        raise ValueError(f"min_tokens must be >= 1, got {min_tokens}.")
    if extra_slots_per_rank < 0:
        raise ValueError(
            f"extra_slots_per_rank must be >= 0, got {extra_slots_per_rank}."
        )
    if ep_size < 2 or num_primary < 1:
        raise ValueError(
            f"Expected ep_size >= 2 and num_primary >= 1, got "
            f"ep_size={ep_size}, num_primary={num_primary}."
        )
    num_owners = num_replicas + (1 if extra_slots_per_rank > 0 else 0)
    if num_owners != 2:
        raise NotImplementedError(
            "route_replicated_prefill_experts only supports 2 owners per "
            f"replicated expert, got {num_owners}."
        )

    num_experts = num_primary * ep_size
    if extra_slots_per_rank > 0:
        shifts = build_selective_replica_shifts(
            num_experts,
            ep_size,
            extra_slots_per_rank,
            num_replicas=num_replicas,
        )
    else:
        shifts = build_replica_shifts(num_experts, ep_size, num_replicas)
    replica_shifts = shifts[1]
    num_replicated = len(replica_shifts)

    valid = (topk_ids >= 0) & (topk_ids < num_experts) & (topk_weights != 0)
    safe_ids = jnp.where(valid, topk_ids.astype(jnp.int32), jnp.int32(0))
    counts = (
        jnp.zeros((num_experts,), dtype=jnp.int32)
        .at[safe_ids.reshape(-1)]
        .add(valid.reshape(-1).astype(jnp.int32))
    )

    # Bit-mix (token_idx, expert_id) so periodic token patterns split evenly.
    token_idx = jnp.arange(topk_ids.shape[0], dtype=jnp.uint32)[:, None]
    hashed = (token_idx * jnp.uint32(0x9E3779B1)) ^ (
        safe_ids.astype(jnp.uint32) * jnp.uint32(0x85EBCA6B)
    )
    hashed = hashed ^ (hashed >> jnp.uint32(16))
    hashed = hashed * jnp.uint32(0x7FEB352D)
    hashed = hashed ^ (hashed >> jnp.uint32(15))

    # Match against this rank's local slot table to avoid [T, K] gathers.
    rank = jnp.asarray(ep_rank, dtype=jnp.int32).reshape(())
    shifts_flat = jnp.asarray((*shifts[0], *replica_shifts), dtype=jnp.int32)
    slots_flat = jnp.asarray(
        (*range(num_primary), *range(num_replicated)), dtype=jnp.int32
    )
    is_replica = jnp.asarray(
        (False,) * num_primary + (True,) * num_replicated, dtype=jnp.bool_
    )
    local_global_ids = (
        (rank + ep_size - shifts_flat) % ep_size
    ) * num_primary + slots_flat

    thresholds = _prefill_diffusion_smem(
        counts,
        replica_shifts,
        rank,
        ep_size=ep_size,
        num_primary=num_primary,
        min_tokens=min_tokens,
        interpret=interpret,
    )
    bucket = (hashed & jnp.uint32(_Q8_MASK)).astype(jnp.int32)
    slot_ok = jnp.where(
        is_replica[None, None, :],
        bucket[:, :, None] < thresholds[None, None, :],
        bucket[:, :, None] >= thresholds[None, None, :],
    )

    slot_keep = (safe_ids[:, :, None] == local_global_ids[None, None, :]) & slot_ok
    keep = valid & jnp.any(slot_keep, axis=-1)
    local_slot = jnp.argmax(slot_keep, axis=-1).astype(jnp.int32)
    local_ids = jnp.where(keep, local_slot, jnp.full_like(local_slot, -1))
    masked_weights = jnp.where(keep, topk_weights, jnp.zeros_like(topk_weights))
    return local_ids, masked_weights
