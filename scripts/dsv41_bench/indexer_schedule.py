# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Joint request grouping and ordering for the two-stage Indexer model."""

import argparse
import itertools
import sys
import time
from collections.abc import Iterator, Sequence
from functools import cache, lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numba import njit

_MAX_REQUESTS = 48
_MAX_LENGTH = 1 << 20
_QUERY_ROWS = 6
_HEAD, _TAIL, _SINGLE = 5, 6, 7
_INFINITY = np.iinfo(np.int64).max
_DEFAULT_BUDGET_NS = 4_000_000


class KernelGeometry(NamedTuple):
    """Tile and lane sizes use key positions after compression."""

    score_tile: int = 32768
    select_block: int = 16
    subcores: int = 32
    compression: int = 1


_DEFAULT_GEOMETRY = KernelGeometry()
_WORKLOAD_GEOMETRY = KernelGeometry(score_tile=65536)
_L14_GEOMETRY = KernelGeometry(score_tile=65536, select_block=8, compression=2)


class BlockTopKGeometry(NamedTuple):
    """Configuration of a streaming selector that reads precomputed maxima.

    `publish_slice_blocks` is the number of fine maxima read per refinement DMA.
    """

    maxima_block: int = 8
    lanes: int = 16
    k: int = 512
    publish: int = 2048
    publish_slice_blocks: int = 65536


_L20_TOPK = BlockTopKGeometry()
_L14_TOPK = BlockTopKGeometry(publish=0)


class StageSample(NamedTuple):
    """Ordered raw context lengths and measured device times for one group."""

    lengths: Sequence[int] | np.ndarray
    scores_ns: float | None = None
    topk_ns: float | None = None


class Schedule(NamedTuple):
    """Ordered groups use zero-based request indices."""

    makespan_ns: int
    groups: tuple[tuple[int, ...], ...]
    lower_bound_ns: int
    optimal: bool


class WorkloadSchedule(NamedTuple):
    """Predicted time in work units. Groups use zero-based request indices."""

    makespan_work: int
    groups: tuple[tuple[int, ...], ...]
    lower_bound_work: int
    optimal: bool


@njit(cache=True, inline="always")
def _stage_times(calibration, units, peak):
    a, c, d, e, f, _, _, _ = calibration
    return (a + c * units + 500) // 1000, (d + e * units + f * peak + 500) // 1000


@njit(cache=True, nogil=True)
def _group_work(order, offset, size, units, blocks, subcores, track_peak):
    total = 0
    peak = 0
    rows = blocks.shape[1]
    if rows * size <= subcores or not track_peak:
        for p in range(size):
            request = order[offset + p]
            total += units[request]
            peak = max(peak, blocks[request, -1])
    else:
        loads = np.zeros(subcores, dtype=np.int64)
        core = 0
        for p in range(size):
            request = order[offset + p]
            total += units[request]
            for h in range(rows):
                loads[core] += blocks[request, h]
                peak = max(peak, loads[core])
                core += 1
                if core == subcores:
                    core = 0
    return total, peak


@njit(cache=True, nogil=True)
def _group_times(order, offset, size, units, blocks, subcores, calibration):
    total, peak = _group_work(
        order, offset, size, units, blocks, subcores, calibration[4] != 0
    )
    return _stage_times(calibration, total, peak)


@njit(cache=True, nogil=True)
def _evaluate(order, sizes, count, units, blocks, subcores, model, switches):
    if count == 1:
        size = sizes[0]
        score, select = _group_times(
            order, 0, size, units, blocks, subcores, model[size]
        )
        return score + select + model[size, _SINGLE]

    ready = finish = offset = previous = 0
    for i in range(count):
        size = sizes[i]
        score, select = _group_times(
            order, offset, size, units, blocks, subcores, model[size]
        )
        if i == 0:
            ready = model[size, _HEAD] + score
            finish = ready + select
        else:
            ready += switches[previous, size] + score
            finish = max(ready, finish) + select
        offset += size
        previous = size
    return finish + model[previous, _TAIL]


@njit(cache=True, nogil=True)
def _seed(orders, max_groups, units, blocks, subcores, model, switches):
    n = len(units)
    max_size = len(model) - 1
    sizes = np.zeros(n, dtype=np.int64)
    cost = _INFINITY
    best_order = orders[0].copy()
    best_sizes = sizes.copy()
    best_count = 0
    for count in range((n + max_size - 1) // max_size, max_groups + 1):
        for i in range(count):
            sizes[i] = (n + count - i - 1) // count
        for order in orders:
            predicted = _evaluate(
                order, sizes, count, units, blocks, subcores, model, switches
            )
            if predicted < cost:
                best_order[:] = order
                best_sizes[:] = sizes
                best_count = count
                cost = predicted
    return best_order, best_sizes, best_count, cost


@njit(cache=True, nogil=True)
def _lower_bounds(shortest, max_groups, units, blocks, subcores, model, switches):
    """Relax membership and switch sources for the two remaining chains."""
    n = len(units)
    max_size = len(model) - 1
    rows = blocks.shape[1]
    minimum_score = np.zeros(max_size + 1, dtype=np.int64)
    minimum_select = np.zeros(max_size + 1, dtype=np.int64)
    minimum_switch = np.zeros(max_size + 1, dtype=np.int64)
    min_units = max_units = min_blocks = max_peak = previous_waves = 0
    for b in range(1, max_size + 1):
        first, last = shortest[b - 1], shortest[n - b]
        min_units += units[first]
        max_units += units[last]
        min_blocks += blocks[first].sum()
        waves = (rows * b + subcores - 1) // subcores
        if subcores < rows:
            max_peak = waves * blocks[shortest[-1], -1]
        elif waves > previous_waves:
            max_peak += blocks[shortest[n - waves], -1]
            previous_waves = waves
        min_peak = max(blocks[first, -1], (min_blocks + subcores - 1) // subcores)
        minimum_score[b], _ = _stage_times(
            model[b], max_units if model[b, 1] < 0 else min_units, 0
        )
        _, minimum_select[b] = _stage_times(
            model[b],
            max_units if model[b, 3] < 0 else min_units,
            max_peak if model[b, 4] < 0 else min_peak,
        )
        minimum_switch[b] = switches[1:, b].min()

    score_suffix = np.full((max_groups, n), _INFINITY, dtype=np.int64)
    select_suffix = np.full((max_groups, n), _INFINITY, dtype=np.int64)
    for slots in range(1, max_groups):
        for remaining in range(1, n):
            lo = max(1, remaining - (slots - 1) * max_size)
            for b in range(lo, min(remaining, max_size) + 1):
                score, select = minimum_score[b], minimum_select[b]
                if b == remaining:
                    rest_score = select + model[b, _TAIL]
                    rest_select = model[b, _TAIL]
                else:
                    rest_score = score_suffix[slots - 1, remaining - b]
                    rest_select = select_suffix[slots - 1, remaining - b]
                score_suffix[slots, remaining] = min(
                    score_suffix[slots, remaining],
                    minimum_switch[b] + score + rest_score,
                )
                select_suffix[slots, remaining] = min(
                    select_suffix[slots, remaining], select + rest_select
                )

    bound = _INFINITY
    slots = max_groups - 1
    for b in range(max(1, n - slots * max_size), max_size + 1):
        score, select = minimum_score[b], minimum_select[b]
        if b == n:
            cost = score + select + model[b, _SINGLE]
        else:
            ready = score + model[b, _HEAD]
            cost = max(
                ready + score_suffix[slots, n - b],
                ready + select + select_suffix[slots, n - b],
            )
        bound = min(bound, cost)
    return bound, score_suffix, select_suffix


@njit(cache=True, inline="always")
def _random_index(state, limit):
    # Park-Miller state belongs to one solve, including when workers overlap.
    state = (state * 48271) % 2147483647
    return state, state % limit


@njit(cache=True, nogil=True)
def _mutate(order, sizes, count, max_groups, max_size, state):
    state, kind = _random_index(state, 4)
    if kind < 2:
        state, first = _random_index(state, len(order))
        state, second = _random_index(state, len(order))
        order[first], order[second] = order[second], order[first]
        return count, state

    state, group = _random_index(state, count)
    size = sizes[group]
    if kind == 2 and group + 1 < count:
        next_size = sizes[group + 1]
        start = sizes[:group].sum()
        middle = start + size
        end = middle + next_size
        order[start:end] = np.concatenate((order[middle:end], order[start:middle]))
        sizes[group], sizes[group + 1] = next_size, size
        return count, state

    state, choice = _random_index(state, 2)
    if count < max_groups and size > 1 and choice == 0:
        state, cut = _random_index(state, size - 1)
        sizes[group + 2 : count + 1] = sizes[group + 1 : count].copy()
        sizes[group], sizes[group + 1] = cut + 1, size - cut - 1
        return count + 1, state
    if group + 1 == count:
        return count, state

    total = size + sizes[group + 1]
    state, choice = _random_index(state, 2)
    if total <= max_size and choice == 0:
        sizes[group] = total
        sizes[group + 1 : count - 1] = sizes[group + 2 : count].copy()
        return count - 1, state
    lo, hi = max(1, total - max_size), min(max_size, total - 1)
    state, cut = _random_index(state, hi - lo + 1)
    sizes[group], sizes[group + 1] = lo + cut, total - lo - cut
    return count, state


@njit(cache=True, nogil=True)
def _restart(
    best_order,
    best_sizes,
    best_count,
    best_cost,
    state,
    bound,
    max_groups,
    units,
    blocks,
    subcores,
    model,
    switches,
):
    current_order, current_sizes = best_order.copy(), best_sizes.copy()
    current_count, current_cost = best_count, best_cost
    trial_order, trial_sizes = best_order.copy(), best_sizes.copy()
    for i in range(64):
        if best_cost == bound:
            break
        trial_order[:] = current_order
        trial_sizes[:] = current_sizes
        count, state = _mutate(
            trial_order, trial_sizes, current_count, max_groups, len(model) - 1, state
        )
        cost = _evaluate(
            trial_order, trial_sizes, count, units, blocks, subcores, model, switches
        )
        if cost < best_cost:
            best_order[:] = trial_order
            best_sizes[:] = trial_sizes
            best_count, best_cost = count, cost
        if cost <= current_cost or i < 3:
            current_order[:] = trial_order
            current_sizes[:] = trial_sizes
            current_count, current_cost = count, cost
    return best_count, best_cost, state


@cache
def warmup() -> None:
    """Compile the host loops before admitting online batches."""
    order = np.arange(2, dtype=np.int64)
    orders = order.reshape(1, -1)
    units = np.ones(2, dtype=np.int64)
    blocks = np.ones((2, _QUERY_ROWS), dtype=np.int64)
    subcores = _DEFAULT_GEOMETRY.subcores
    model = np.zeros((3, 8), dtype=np.int64)
    switches = np.zeros((3, 3), dtype=np.int64)
    plan, sizes, count, cost = _seed(
        orders, 2, units, blocks, subcores, model, switches
    )
    _lower_bounds(order, 2, units, blocks, subcores, model, switches)
    _restart(
        plan, sizes, count, cost, 1, -1, 2, units, blocks, subcores, model, switches
    )
    _group_work(order, 0, 2, units, blocks, subcores, True)
    _group_times(order, 0, 2, units, blocks, subcores, model[2])
    _evaluate(order, sizes, count, units, blocks, subcores, model, switches)


def _groups(order, sizes, count):
    ends = itertools.accumulate(int(size) for size in sizes[:count])
    return tuple(
        tuple(int(index) for index in order[start:end])
        for start, end in itertools.pairwise(itertools.chain((0,), ends))
    )


def _distinct_orders(
    requests: tuple[int, ...], lengths: tuple[int, ...]
) -> Iterator[tuple[int, ...]]:
    if not requests:
        yield ()
        return
    previous = 0
    for i, request in enumerate(requests):
        length = lengths[request]
        if length == previous:
            continue
        previous = length
        for tail in _distinct_orders(requests[:i] + requests[i + 1 :], lengths):
            yield (request, *tail)


def _distinct_groups(
    requests: tuple[int, ...], lengths: tuple[int, ...], size: int
) -> Iterator[tuple[int, ...]]:
    if size == 0:
        yield ()
        return
    previous = 0
    for i in range(len(requests) - size + 1):
        request = requests[i]
        length = lengths[request]
        if length == previous:
            continue
        previous = length
        for tail in _distinct_groups(requests[i + 1 :], lengths, size - 1):
            yield (request, *tail)


def _prove(
    shortest,
    lengths,
    units,
    blocks,
    subcores,
    model,
    switches,
    max_groups,
    bound,
    score_suffix,
    select_suffix,
    groups,
    cost,
    deadline,
):
    max_size = len(model) - 1

    @lru_cache(maxsize=4096)
    def best_group(requests):
        size = len(requests)
        calibration = model[size]
        if size * blocks.shape[1] <= subcores or calibration[4] == 0:
            candidates = (requests,)
        else:
            candidates = _distinct_orders(requests, lengths)
        best_select = _INFINITY
        for candidate in candidates:
            if deadline is not None and time.perf_counter_ns() >= deadline:
                raise TimeoutError
            order = np.asarray(candidate, dtype=np.int64)
            score, select = _group_times(
                order, 0, size, units, blocks, subcores, calibration
            )
            if select < best_select:
                best_select = select
                best = candidate, int(score), int(select)
        return best

    def search(unused, prefix, ready, finish, previous):
        nonlocal groups, cost
        slots = max_groups - len(prefix) - 1
        remaining = len(unused)
        for size in range(
            max(1, remaining - slots * max_size), min(remaining, max_size) + 1
        ):
            for requests in _distinct_groups(unused, lengths, size):
                if cost == bound:
                    return
                if deadline is not None and time.perf_counter_ns() >= deadline:
                    raise TimeoutError
                group, score, select = best_group(requests)
                if previous:
                    score_ready = ready + int(switches[previous, size]) + score
                    select_done = max(finish, score_ready) + select
                else:
                    score_ready = int(model[size, _HEAD]) + score
                    select_done = score_ready + select
                if size == remaining:
                    predicted = (
                        select_done + int(model[size, _TAIL])
                        if previous
                        else score + select + int(model[size, _SINGLE])
                    )
                    if predicted < cost:
                        groups, cost = (*prefix, group), predicted
                elif (
                    max(
                        score_ready + int(score_suffix[slots, remaining - size]),
                        select_done + int(select_suffix[slots, remaining - size]),
                    )
                    < cost
                ):
                    chosen = set(group)
                    rest = tuple(index for index in unused if index not in chosen)
                    search(rest, (*prefix, group), score_ready, select_done, size)

    try:
        search(tuple(int(index) for index in shortest), (), 0, 0, 0)
    except TimeoutError:
        return groups, cost, cost == bound
    return groups, cost, True


def _validate_integer(values, name: str, lo: int, hi: int) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.kind not in "iu" or np.any(array < lo) or np.any(array > hi):
        raise ValueError(f"{name} must contain integers in [{lo}, {hi}]")
    return np.asarray(array, dtype=np.int64)


def _visible_keys(lengths: np.ndarray, compression: int) -> np.ndarray:
    visible = np.maximum(0, lengths[:, None] + np.arange(1 - _QUERY_ROWS, 1))
    return visible // compression


def _div_up(values, divisor: int):
    return (values + divisor - 1) // divisor


def _request_work(
    lengths: np.ndarray, geometry: KernelGeometry
) -> tuple[np.ndarray, np.ndarray]:
    visible = _visible_keys(lengths, geometry.compression)
    return (
        _div_up(visible[:, -1], geometry.score_tile),
        _div_up(visible, geometry.select_block),
    )


def _selection_work(
    visible: np.ndarray, block_size: int, config: BlockTopKGeometry
) -> np.ndarray:
    """Estimate row work from visible maxima, candidate fetches and ranks."""
    maxima_block, lanes, k, publish, publish_slice_blocks = config
    fold = block_size // maxima_block
    live_blocks = _div_up(visible, block_size)
    fine_blocks = _div_up(visible, maxima_block)
    fine_publish = fold > 1 and publish > 0
    parent_cap = publish if fine_publish else _div_up(k + bool(publish), lanes) * lanes
    parents = np.minimum(live_blocks, parent_cap)
    fetched = np.minimum(fine_blocks, publish) if fine_publish else parents
    fetch_block = maxima_block if fine_publish else block_size

    # Radix prepares the histogram, prefixes its counts and finds the bucket
    # for each byte of an FP32 score. Charge a lane-aligned scan of its inputs.
    buckets = _div_up(1 << np.iinfo(np.uint8).bits, lanes) * lanes
    histogram = 3 * np.dtype(np.float32).itemsize * buckets

    def rank(entries):
        return _div_up(entries, lanes) * lanes + histogram

    # Each fetched block issues a DMA and waits for its completion.
    work = rank(live_blocks) + 2 * lanes * fetched + rank(fetched * fetch_block)
    if fine_publish:
        children = _div_up(parents * fold, lanes) * lanes
        slices = _div_up(fine_blocks, publish_slice_blocks)
        # Each slice looks up parent IDs, gathers fine maxima and stores them
        # in the candidate buffer. The final rank reads that buffer once.
        work += 3 * slices * children + rank(children)
    elif publish:
        work += rank(live_blocks)
    return work + _div_up(k + publish, lanes) * lanes


def _fit_stage(features, times, stage: str, active: tuple[bool, ...]) -> np.ndarray:
    design = np.asarray(features, dtype=np.float64)[:, active]
    target = np.asarray(times, dtype=np.float64)
    if not np.all(np.isfinite(target) & (target >= 0)):
        raise ValueError(f"{stage} timings must be finite and nonnegative")
    scale = np.maximum(1, np.abs(design).max(axis=0))
    design = design / scale
    weights, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank < design.shape[1]:
        raise ValueError(
            f"{stage} needs samples with more varied group sizes or lengths"
        )
    if np.any(weights < 0):
        # A nonnegative least-squares optimum lies on a face of the work
        # model. There are at most four coefficients to consider.
        weights = np.zeros_like(weights)
        best_error = np.linalg.norm(target)
        for count in range(1, len(weights)):
            for columns in itertools.combinations(range(len(weights)), count):
                subset = design[:, columns]
                fit, _, _, _ = np.linalg.lstsq(subset, target, rcond=None)
                if np.any(fit < 0):
                    continue
                error = np.linalg.norm(subset @ fit - target)
                if error < best_error:
                    best_error = error
                    weights.fill(0)
                    weights[list(columns)] = fit
    result = np.zeros(len(active))
    result[list(active)] = weights / scale * 1000
    return result


def fit_calibration(
    samples: Sequence[StageSample],
    max_size: int,
    *,
    geometry: KernelGeometry = _DEFAULT_GEOMETRY,
    base: Sequence[Sequence[int]] | np.ndarray | None = None,
) -> np.ndarray:
    """Fit shared stage coefficients from per-group device timings in ns.

    Scores uses 1, request count and tiles. Top-K uses 1, waves, tiles and
    busiest-subcore blocks. Shared weights are nonnegative. Fit either stage
    with a base table from the same geometry, or fit both to create a new
    table. A base preserves head, tail and single-group overheads, which
    require pipeline timings.
    """
    i32 = np.iinfo(np.int32)
    _validate_integer(geometry, "Kernel geometry", 1, i32.max)
    if not 1 <= max_size <= _MAX_REQUESTS:
        raise ValueError("Expected 1 <= K <= 48")
    coefficients = np.zeros((max_size, 8), dtype=np.float64)
    if base is not None:
        values = _validate_integer(base, "Base calibration", i32.min, i32.max)
        if values.shape != coefficients.shape:
            raise ValueError("Expected K base calibration rows of 8 coefficients")
        coefficients[:] = values

    scores_features, topk_features = [], []
    scores_times, topk_times = [], []
    subcores = geometry.subcores
    sizes = np.arange(1, max_size + 1, dtype=np.int64)
    waves = (_QUERY_ROWS * sizes + subcores - 1) // subcores
    for sample in samples:
        lengths = _validate_integer(sample.lengths, "Context lengths", 1, _MAX_LENGTH)
        if lengths.ndim != 1 or not 1 <= len(lengths) <= max_size:
            raise ValueError("A sample must contain 1 to K ordered context lengths")
        units, blocks = _request_work(lengths, geometry)
        size = len(lengths)
        if sample.scores_ns is not None:
            scores_features.append((1, size, int(units.sum())))
            scores_times.append(sample.scores_ns)
        if sample.topk_ns is not None:
            order = np.arange(size, dtype=np.int64)
            total, peak = _group_work(order, 0, size, units, blocks, subcores, True)
            topk_features.append((1, waves[size - 1], total, peak))
            topk_times.append(sample.topk_ns)

    if base is None and not (scores_times and topk_times):
        raise ValueError("Fitting just one stage requires a base calibration")
    if not scores_times and not topk_times:
        raise ValueError("Expected at least one measured stage")
    if scores_times:
        intercept, per_request, per_tile = _fit_stage(
            scores_features, scores_times, "Scores", (True, max_size > 1, True)
        )
        coefficients[:, 0] = intercept + per_request * sizes
        coefficients[:, 1] = per_tile
    if topk_times:
        intercept, per_wave, per_tile, per_peak = _fit_stage(
            topk_features,
            topk_times,
            "Top-K",
            (True, bool(waves[-1] != waves[0]), True, True),
        )
        coefficients[:, 2] = intercept + per_wave * waves
        coefficients[:, 3] = per_tile
        coefficients[:, 4] = per_peak
    coefficients = np.rint(coefficients)
    if not np.all(
        np.isfinite(coefficients)
        & (coefficients >= i32.min)
        & (coefficients <= i32.max)
    ):
        raise ValueError("Fitted coefficients exceed the signed 32-bit range")
    return coefficients.astype(np.int64)


def _validate_limits(n: int, max_groups: int, max_size: int, budget_ns: int) -> None:
    if not (
        1 <= n <= _MAX_REQUESTS
        and 1 <= max_size <= n
        and 1 <= max_groups <= n
        and max_groups * max_size >= n
    ):
        raise ValueError("Expected 1 <= N <= 48, 1 <= G,K <= N and G*K >= N")
    if budget_ns < 0:
        raise ValueError("Search budget must be nonnegative")


def solve(
    lengths: Sequence[int] | np.ndarray,
    max_groups: int,
    coefficients: Sequence[Sequence[int]] | np.ndarray,
    switches: Sequence[Sequence[int]] | np.ndarray | None = None,
    *,
    geometry: KernelGeometry = _DEFAULT_GEOMETRY,
    exact: bool = False,
    budget_ns: int = _DEFAULT_BUDGET_NS,
) -> Schedule:
    """Search group sizes and both levels of request order.

    Coefficient rows are a, c, d, e, f, head, tail, single for sizes 1..K.
    The optional K by K matrix gives score switch overheads. Lengths use raw
    tokens and are compressed according to geometry. Call warmup
    during worker initialization to keep JIT compilation off the online path.
    """
    lengths = _validate_integer(lengths, "Context lengths", 1, _MAX_LENGTH)
    i32 = np.iinfo(np.int32)
    _validate_integer(geometry, "Kernel geometry", 1, i32.max)
    coefficients = _validate_integer(coefficients, "Calibration", i32.min, i32.max)
    if lengths.ndim != 1 or coefficients.ndim != 2 or coefficients.shape[1] != 8:
        raise ValueError("Expected N lengths and K rows of 8 coefficients")
    max_size = len(coefficients)
    _validate_limits(len(lengths), max_groups, max_size, budget_ns)
    model = np.zeros((max_size + 1, 8), dtype=np.int64)
    model[1:] = coefficients
    edges = np.zeros((max_size + 1, max_size + 1), dtype=np.int64)
    if switches is not None:
        values = _validate_integer(switches, "Switch costs", i32.min, i32.max)
        if values.shape != (max_size, max_size):
            raise ValueError("Expected a K by K switch matrix")
        edges[1:, 1:] = values
    units, blocks = _request_work(lengths, geometry)
    return Schedule(
        *_search(
            lengths,
            max_groups,
            geometry.subcores,
            units,
            blocks,
            model,
            edges,
            exact,
            budget_ns,
        )
    )


def solve_workload(
    lengths: Sequence[int] | np.ndarray,
    max_groups: int,
    max_size: int,
    *,
    geometry: KernelGeometry = _WORKLOAD_GEOMETRY,
    topk: BlockTopKGeometry = _L20_TOPK,
    exact: bool = False,
    budget_ns: int = _DEFAULT_BUDGET_NS,
) -> WorkloadSchedule:
    """Search using key-tile work and the busiest subcore's selection work.

    Scores counts the fine maxima a score tile can produce per query row.
    Top-K counts lane-aligned scans, histogram work, DMA issue/waits and
    output. The resulting integer is a work estimate, reported in work units.
    """
    lengths = _validate_integer(lengths, "Context lengths", 1, _MAX_LENGTH)
    if lengths.ndim != 1:
        raise ValueError("Expected N context lengths")
    _validate_limits(len(lengths), max_groups, max_size, budget_ns)
    i32 = np.iinfo(np.int32)
    _validate_integer(geometry, "Kernel geometry", 1, i32.max)
    _validate_integer(topk[:3], "Block Top-K geometry", 1, i32.max)
    _validate_integer([topk.publish], "Published block count", 0, i32.max)
    _validate_integer([topk.publish_slice_blocks], "Publication slice size", 1, i32.max)
    fold, remainder = divmod(geometry.select_block, topk.maxima_block)
    if (
        remainder
        or fold < 1
        or fold & (fold - 1)
        or topk.lanes % geometry.select_block
        or topk.k % topk.lanes
        or topk.publish % topk.lanes
        or (
            fold > 1
            and topk.publish
            and (topk.publish <= topk.k or fold > topk.maxima_block)
        )
    ):
        raise ValueError("Expected a supported lane-aligned Block Top-K geometry")

    visible = _visible_keys(lengths, geometry.compression)
    units = _div_up(visible[:, -1], geometry.score_tile)
    row_work = _selection_work(visible, geometry.select_block, topk)
    score_tile_work = int(_div_up(geometry.score_tile, topk.maxima_block))
    total_work = (
        int(units.sum()) * score_tile_work + int(row_work.max()) * row_work.size
    )
    if total_work > (_INFINITY - 500) // 1000:
        raise ValueError("Estimated work exceeds the integer range")
    model = np.zeros((max_size + 1, 8), dtype=np.int64)
    # Reuse the affine cost evaluator with exact integer work per tile and row.
    model[1:, 1] = 1000 * score_tile_work
    model[1:, 4] = 1000
    edges = np.zeros((max_size + 1, max_size + 1), dtype=np.int64)
    return WorkloadSchedule(
        *_search(
            lengths,
            max_groups,
            geometry.subcores,
            units,
            row_work,
            model,
            edges,
            exact,
            budget_ns,
        )
    )


def solve_by_length(
    lengths: Sequence[int] | np.ndarray,
    max_groups: int,
    max_size: int,
    *,
    baseline_groups: int | None = None,
    exact: bool = False,
    budget_ns: int = _DEFAULT_BUDGET_NS,
) -> WorkloadSchedule:
    """Use sum of KV lengths for Scores and maximum KV length for Top-K.

    A tie prefers a balanced, input-order plan with `baseline_groups`
    groups, defaulting to `max_groups`. Costs are in KV length units.
    """
    lengths = _validate_integer(lengths, "KV lengths", 1, _MAX_LENGTH)
    if lengths.ndim != 1:
        raise ValueError("Expected N KV lengths")
    lengths = np.ascontiguousarray(lengths)
    n = len(lengths)
    _validate_limits(n, max_groups, max_size, budget_ns)
    if baseline_groups is None:
        baseline_groups = max_groups
    if not 1 <= baseline_groups <= max_groups or baseline_groups * max_size < n:
        raise ValueError("The baseline group count must cover N within the limits")

    # One independent work slot per request makes the group peak max(lengths).
    slots = max_size
    blocks = lengths[:, None]
    model = np.zeros((max_size + 1, 8), dtype=np.int64)
    model[1:, 1] = model[1:, 4] = 1000
    edges = np.zeros((max_size + 1, max_size + 1), dtype=np.int64)
    _, groups, lower, optimal = _search(
        lengths, max_groups, slots, lengths, blocks, model, edges, exact, budget_ns
    )

    # Johnson's rule orders these jobs by descending Top-K work because
    # every group's Scores work is at least its Top-K work.
    groups = tuple(
        tuple(sorted(group))
        for group in sorted(
            groups, key=lambda group: max(lengths[i] for i in group), reverse=True
        )
    )
    order = np.fromiter(itertools.chain.from_iterable(groups), dtype=np.int64, count=n)
    sizes = np.array([len(group) for group in groups], dtype=np.int64)
    cost = int(
        _evaluate(order, sizes, len(groups), lengths, blocks, slots, model, edges)
    )

    original = np.arange(n, dtype=np.int64)
    baseline = (n + baseline_groups - 1 - original[:baseline_groups]) // baseline_groups
    baseline_cost = int(
        _evaluate(
            original, baseline, baseline_groups, lengths, blocks, slots, model, edges
        )
    )
    if baseline_cost == cost:
        groups = _groups(original, baseline, baseline_groups)
    return WorkloadSchedule(cost, groups, lower, optimal or cost == lower)


def _search(
    lengths, max_groups, subcores, units, blocks, model, edges, exact, budget_ns
):
    warmup()
    deadline = time.perf_counter_ns() + budget_ns
    n, max_size = len(lengths), len(model) - 1
    identity = np.arange(n, dtype=np.int64)
    if max_size == 1:
        # Johnson's rule after folding the constant switch cost into scores.
        score = (model[1, 0] + model[1, 1] * units + 500) // 1000 + edges[1, 1]
        peak = blocks[:, -1]
        if subcores < blocks.shape[1]:
            peak = np.maximum.reduce(
                [blocks[:, h::subcores].sum(axis=1) for h in range(subcores)]
            )
        select = (model[1, 2] + model[1, 3] * units + model[1, 4] * peak + 500) // 1000
        late = score > select
        order = np.lexsort((np.where(late, -select, score), late))
        sizes = np.ones(n, dtype=np.int64)
        cost = int(_evaluate(order, sizes, n, units, blocks, subcores, model, edges))
        return cost, _groups(order, sizes, n), cost, True

    shortest = np.argsort(lengths, kind="stable")
    longest = shortest[::-1]
    alternating = np.empty_like(identity)
    alternating[::2] = longest[: (n + 1) // 2]
    alternating[1::2] = shortest[: n // 2]
    orders = np.stack((identity, shortest, longest, alternating))
    order, sizes, count, cost = _seed(
        orders, max_groups, units, blocks, subcores, model, edges
    )
    bound, score_suffix, select_suffix = _lower_bounds(
        shortest, max_groups, units, blocks, subcores, model, edges
    )

    state = 1
    if n > 9:
        while cost > bound and time.perf_counter_ns() < deadline:
            count, cost, state = _restart(
                order,
                sizes,
                count,
                cost,
                state,
                bound,
                max_groups,
                units,
                blocks,
                subcores,
                model,
                edges,
            )
    groups = _groups(order, sizes, count)
    optimal = cost == bound
    if not optimal and (exact or n <= 9):
        groups, cost, optimal = _prove(
            shortest,
            tuple(int(length) for length in lengths),
            units,
            blocks,
            subcores,
            model,
            edges,
            max_groups,
            bound,
            score_suffix,
            select_suffix,
            groups,
            cost,
            None if exact else deadline,
        )
    return int(cost), groups, int(cost if optimal else bound), optimal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "calibration",
        nargs="?",
        type=Path,
        help="Optional K rows of a c d e f head tail single and K by K switch costs",
    )
    parser.add_argument(
        "--exact", action="store_true", help="Search until optimality is proven"
    )
    parser.add_argument(
        "--length-only", action="store_true", help="Schedule directly from KV lengths"
    )
    parser.add_argument(
        "--baseline-groups",
        type=int,
        help="Length-only mode's uniform group count for ties, defaulting to G",
    )
    parser.add_argument(
        "--layer",
        choices=("L14", "L20"),
        default="L20",
        help="Workload geometry preset",
    )
    parser.add_argument("--score-tile", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--select-block", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--subcores", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--compression", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--maxima-block", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--select-lanes", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--topk", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--publish", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--publish-slice-blocks", type=int, default=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        n, max_groups, max_size, *lengths = map(int, sys.stdin.read().split())
        if len(lengths) != n or not 1 <= max_size <= n:
            raise ValueError("Expected N G K followed by exactly N context lengths")
        if args.length_only:
            if args.calibration is not None:
                raise ValueError(
                    "--length-only and a calibration file are mutually exclusive"
                )
            solution = solve_by_length(
                lengths,
                max_groups,
                max_size,
                baseline_groups=args.baseline_groups,
                exact=args.exact,
            )
            unit = "KV length units"
        else:
            if args.baseline_groups is not None:
                raise ValueError("--baseline-groups requires --length-only")
            defaults = _DEFAULT_GEOMETRY
            if args.calibration is None:
                defaults = _L14_GEOMETRY if args.layer == "L14" else _WORKLOAD_GEOMETRY
            geometry = KernelGeometry(
                getattr(args, "score_tile", defaults.score_tile),
                getattr(args, "select_block", defaults.select_block),
                getattr(args, "subcores", defaults.subcores),
                getattr(args, "compression", defaults.compression),
            )
            if args.calibration is None:
                preset = _L14_TOPK if args.layer == "L14" else _L20_TOPK
                topk = BlockTopKGeometry(
                    getattr(args, "maxima_block", preset.maxima_block),
                    getattr(args, "select_lanes", preset.lanes),
                    getattr(args, "topk", preset.k),
                    getattr(args, "publish", preset.publish),
                    getattr(args, "publish_slice_blocks", preset.publish_slice_blocks),
                )
                solution = solve_workload(
                    lengths,
                    max_groups,
                    max_size,
                    geometry=geometry,
                    topk=topk,
                    exact=args.exact,
                )
                unit = "work units"
            else:
                values = list(map(int, args.calibration.read_text().split()))
                end = 8 * max_size
                if len(values) not in (end, end + max_size**2):
                    raise ValueError(
                        "Expected K calibration rows and an optional K by K matrix"
                    )
                coefficients = np.asarray(values[:end], dtype=np.int64).reshape(
                    max_size, 8
                )
                switches = (
                    np.asarray(values[end:], dtype=np.int64).reshape(max_size, max_size)
                    if len(values) > end
                    else None
                )
                solution = solve(
                    lengths,
                    max_groups,
                    coefficients,
                    switches,
                    geometry=geometry,
                    exact=args.exact,
                )
                unit = "ns"
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))

    cost, groups, lower, optimal = solution
    print(cost, len(groups), sep="\n")
    for group in groups:
        print(len(group), *(request + 1 for request in group))
    message = "optimal"
    if not optimal:
        message = f"best found, optimality unproven (lower bound {lower} {unit})"
    if unit != "ns":
        message += f" (cost in {unit})"
    print(message, file=sys.stderr)


if __name__ == "__main__":
    # Both entry points must use the import name recorded in Numba's cache.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scripts.dsv41_bench.indexer_schedule import main as run

    run()
