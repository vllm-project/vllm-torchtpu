# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-step-lagged v7x decode grouping for the L14 and L20 score widths."""

from bisect import bisect_left
from concurrent.futures import Future, ThreadPoolExecutor
from functools import cache
from typing import NamedTuple

import numpy as np
import torch

from vllm_torchtpu.kernels.deepseek_v41.index_selection import grouped_decode
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8 import tuned

_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dsv41-indexer")


def _request_rows(bounds, rows: int, chunk: int) -> np.ndarray | None:
    if not bounds or rows % chunk or not 0 < bounds[-1] <= rows:
        return None
    n = bisect_left(bounds, bounds[-1])
    query_tile = tuned.PACKED_FP8_MQA_CONFIG.query_tile
    if not n or n * query_tile % chunk:
        return None
    offsets = np.asarray(bounds[: n + 1], dtype=np.int32)
    counts = np.diff(offsets)
    # The score model budgets one query tile for each request.
    if counts.min() > 0 and counts.max() <= query_tile:
        return offsets
    return None


@cache
def _cut_profiles(num_slots: int) -> np.ndarray:
    slots = np.arange(1, num_slots)
    quarters = (0, 0.25, 0.5, 0.75, 1)
    templates = (
        (0, 1 / 3, 2 / 3, 1, 1),
        (0, 2 / 3, 3 / 4, 11 / 12, 1),
        (0, 1 / 6, 1 / 2, 5 / 6, 1),
        (1, 1, 1, 1, 1),
        (0, 0.55, 0.85, 1, 1),
    )
    profiles = [np.interp(slots / num_slots, quarters, points) for points in templates]
    profiles.insert(4, np.minimum(slots / 2, 1))
    return np.stack(profiles)


def _candidate_cuts(requests: int, slots: int, chunk_requests: int) -> np.ndarray:
    """Try the tuned profiles and larger first groups with a balanced tail."""
    candidates = [_cut_profiles(slots) * requests]
    tail_slots = np.arange(1, slots)[:, None]
    tail_progress = np.minimum(np.arange(slots - 1) / tail_slots, 1)
    for first in range(2 * chunk_requests, requests, chunk_requests):
        candidates.append(first + (requests - first) * tail_progress)
    # Round ties to the earlier request.
    targets = np.ceil(np.concatenate(candidates) - 0.5).astype(np.int32)
    cuts = np.pad(targets, ((0, 0), (1, 1)))
    cuts[:, -1] = requests
    return cuts


class _Plan(NamedTuple):
    offsets: np.ndarray
    cuts: np.ndarray
    device_bounds: torch.Tensor


class IndexerScheduler:
    def __init__(self) -> None:
        self.pending: Future[np.ndarray] | None = None
        self.current: _Plan | None = None

    def _solve(
        self, lengths: np.ndarray, rows: np.ndarray, chunk: int, slots: int
    ) -> np.ndarray:
        chunk_requests = chunk // tuned.PACKED_FP8_MQA_CONFIG.query_tile
        cuts = _candidate_cuts(len(rows) - 1, slots, chunk_requests)
        bounds = rows[cuts]
        starts, ends = bounds[:, :-1], bounds[:, 1:]
        tile = tuned.PACKED_FP8_MQA_CONFIG.key_tile
        sc = tuned.V7X_SPARSE_CORE
        wave = sc.num_cores * sc.num_subcores
        block = sc.num_lanes
        query = np.arange(rows[-1])
        visible = np.repeat(lengths - rows[1:] + 1, np.diff(rows)) + query
        wave_cost = tuned.GROUPED_DECODE_SELECT_WAVE_COST * (
            (ends - starts + wave - 1) // wave
        )
        plans = []
        # L14 has one key per two tokens. L20 publishes over the full sequence.
        for compression in (2, 1):
            tiles = (lengths // compression + tile - 1) // tile
            ready = np.r_[0, np.cumsum(tiles)][cuts[:, 1:]]
            work = np.zeros((len(query) + 1, wave), np.int32)
            work[query + 1, query % wave] = (
                visible // compression + block - 1
            ) // block
            np.cumsum(work, axis=0, out=work)
            busiest = (work[ends] - work[starts]).max(axis=-1)
            select = busiest / (tile // block) + wave_cost
            # Unroll finish[i] = max(ready[i], finish[i-1]) + select[i].
            select_tail = np.cumsum(select[:, ::-1], axis=1)[:, ::-1]
            plans.append(cuts[(ready + select_tail).max(axis=1).argmin()])
        return np.stack(plans)

    def _project(
        self,
        cuts: np.ndarray | None,
        rows: np.ndarray,
        chunk: int,
        slots: int,
    ) -> np.ndarray:
        n = len(rows) - 1
        if cuts is None or cuts.shape[1] != slots + 1:
            requests = chunk // tuned.PACKED_FP8_MQA_CONFIG.query_tile
            initial = np.minimum(requests * np.arange(slots + 1), n)
            initial[-1] = n
            return np.tile(initial, (2, 1))
        old_n = cuts[0, -1]
        return (cuts * n + old_n // 2) // old_n

    def advance(
        self, lengths, bounds, rows: int, device: torch.device
    ) -> torch.Tensor | None:
        """Use last step's plan and solve on this step's length snapshot."""
        chunk, slots = grouped_decode.slot_layout(rows)
        offsets = _request_rows(bounds, rows, chunk)
        if offsets is None or lengths is None:
            if self.pending is not None:
                self.pending.cancel()
            self.pending = self.current = None
            return None
        current = self.current
        same_rows = current is not None and np.array_equal(offsets, current.offsets)
        n = len(offsets) - 1
        cuts = self.pending.result() if self.pending is not None else None
        if cuts is None or not same_rows or cuts.shape[1] != slots + 1:
            cuts = self._project(cuts, offsets, chunk, slots)
        snapshot = np.array(lengths[:n], np.int32)
        self.pending = _POOL.submit(self._solve, snapshot, offsets, chunk, slots)
        if current is None or not same_rows or not np.array_equal(cuts, current.cuts):
            plan = torch.from_numpy(offsets[cuts])
            current = _Plan(offsets, cuts, plan.to(device, non_blocking=True))
        self.current = current
        return current.device_bounds

    def replay(self, bounds, rows: int, device: torch.device) -> torch.Tensor | None:
        """Project this step's cuts when CED compacts the decode batch."""
        chunk, slots = grouped_decode.slot_layout(rows)
        offsets = _request_rows(bounds, rows, chunk)
        current = self.current
        if offsets is None or current is None:
            return None
        if current.cuts.shape[1] == slots + 1 and np.array_equal(
            offsets, current.offsets
        ):
            return current.device_bounds
        cuts = self._project(current.cuts, offsets, chunk, slots)
        return torch.from_numpy(offsets[cuts]).to(device, non_blocking=True)
