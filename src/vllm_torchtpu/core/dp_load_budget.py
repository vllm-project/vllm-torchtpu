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
"""Step token budget chosen from the server-wide request load.

A smaller prefill chunk shortens every step that carries one, so requests
that are decoding wait less per token while prompts take more steps. Under
EP-DP lockstep every rank's step runs at the largest token bucket of any
rank, so one rank's chunk sets the step time of all of them, and the load
that decides the trade-off is the whole server's, not one rank's: with
agentic traffic a rank's own request count is too sparse to tell a light
server from a busy one.

Every rank of a one-host DP group writes its running and waiting request
counts into its row of a small shared-memory block. Whichever rank schedules
folds their sum into one exponentially weighted moving average of the
server-wide load, kept in the block with the budget level it selects, so
every rank reads the same level. Rank 0 unlinks the block's file once every
rank has attached; the mappings keep it alive. A rank also marks in its row
when it last scheduled a step that carries a prompt chunk with more to come,
so the others know the group's next step will carry prefill anyway, and when it
last scheduled one that carries any prompt chunk, so a rank scheduling the same
step after it knows that step carries prefill.

Levels are (load, tokens) pairs: from a smoothed load of ``load`` requests
the step budget is ``tokens``; loads ascend, tokens need not. A level is left
once the load falls below ``HYSTERESIS`` times its threshold. Below the first
level the step budget is ``max_num_batched_tokens``, which the TPU platform
lowers to ``BASE_TOKENS`` when larger (never below a decode step of
``max_num_seqs`` requests).
"""

from __future__ import annotations

import fcntl
import math
import mmap
import os
import time
from typing import NamedTuple

import numpy as np


class Level(NamedTuple):
    load: float
    tokens: int


# Calibrated on one configuration only: DeepSeek-V4.1-Flash AgentX (idle gaps
# capped at 300 s), DP8 lockstep on one 2x2x1 host with a base budget of 1024
# tokens. There the smoothed load stays below 8 at client concurrency 4-16,
# spans 2-14 at 32, 6-29 at 64 (mean 13.5, p90 20), sits mostly at 22-90 at
# 128 and at 100-180 at 256 (p95 177); at 320 the queue holds it at 200-270.
# Smaller chunks raise decode speed but cut prefill throughput, and every
# chunk-carrying lockstep step pays a fixed cost, so up to 64 the base budget
# holds except at the top of c64's load (the 256 chunk starts above its p90),
# the smallest level covers the 128-class load only, and a growing queue gets
# the 256 chunk back. Only a queue past what 256 concurrent requests build
# (prefill-bound: every step's budget filled by prompt chunks; c256 reaches it
# rarely, at the top of its load) takes the 512 chunk, which drains it with
# fewer fixed step costs per prompt token.
BASE_TOKENS = 1024
LEVELS = (Level(24.0, 256), Level(32.0, 128), Level(128.0, 256), Level(192.0, 512))
TAU_S = 20.0
HYSTERESIS = 0.75

# Per-rank row words, then the state words of the block after the rows.
_ATTACHED, _RUNNING, _WAITING, _PREFILL_AT, _CHUNK_AT = range(5)
_ROW = 5
_T_LAST, _EMA, _LOAD_LAST, _LEVEL = range(4)
# A rank's prefill mark counts for this long: a rank with a chunk to come
# schedules again within a step, so an older mark is from a rank that stopped.
# A step longer than this (not seen on DeepSeek-V4.1, ~25 ms with a 1024-token
# chunk) only makes the other ranks hold paced chunks as without the mark; a
# rank that stops with a fresh mark lets them run unpaced for at most this.
PREFILL_MARK_S = 0.5
# A rank's any-chunk mark counts for this long: the ranks schedule a lockstep
# step right after the same earlier step's outputs come back, so their marks of
# one step land close together, while steps are several ms apart (a decode-only
# step of DeepSeek-V4.1 takes ~4.5 ms). A rank that schedules more than this
# after another misses its mark and holds a paced chunk as without it. Assumes
# lockstep steps much longer than this: with steps of ~2 ms or less a rank can
# read the previous step's mark and run a paced chunk on a step of its own.
ROUND_S = 0.002


def smooth(ema: float, held_load: float, dt: float, tau_s: float) -> float:
    """The moving average after the load held ``held_load`` for ``dt`` s."""
    return ema + (1.0 - math.exp(-max(dt, 0.0) / tau_s)) * (held_load - ema)


def select_level(levels: tuple[Level, ...], level: int, load: float) -> int:
    """The level (-1: none) after ``load``, moving one way per call."""
    while level + 1 < len(levels) and load >= levels[level + 1].load:
        level += 1
    while level >= 0 and load < HYSTERESIS * levels[level].load:
        level -= 1
    return level


class LoadBudget:
    """The step token budget for the server-wide load, shared by the ranks of
    one host.

    ``path`` names the shared block (``None``: one rank, kept in this
    process). ``clock`` returns seconds on a clock every rank shares.
    """

    def __init__(
        self,
        rank: int,
        world: int,
        path: str | None,
        clock=None,
        levels: tuple[Level, ...] = LEVELS,
        tau_s: float = TAU_S,
    ):
        self.levels = levels
        self.tau_s = tau_s
        self.rank = rank
        self._clock = clock
        self._fd = None
        self._path = path
        nwords = _ROW * world + 4
        if path is None:
            self._words = np.zeros(nwords, dtype=np.float64)
        else:
            self._fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
            nbytes = nwords * 8
            with self._locked():
                if os.fstat(self._fd).st_size < nbytes:
                    os.ftruncate(self._fd, nbytes)
            self._mmap = mmap.mmap(self._fd, nbytes)
            self._words = np.ndarray(nwords, dtype=np.float64, buffer=self._mmap)
        self._rows = self._words[: _ROW * world].reshape(world, _ROW)
        self._state = self._words[_ROW * world :]
        with self._locked():
            self._rows[rank] = (1.0, 0.0, 0.0, -math.inf, -math.inf)
            stale = not self.now() - self._state[_T_LAST] <= 10 * tau_s
            if rank == 0 or stale:
                self._state[:] = (-math.inf, 0.0, 0.0, -1.0)

    def now(self) -> float:
        return self._clock() if self._clock is not None else time.monotonic()

    def _locked(self):
        return _Flock(self._fd)

    def publish(self, num_running: int, num_waiting: int) -> None:
        self._rows[self.rank, _RUNNING : _WAITING + 1] = (num_running, num_waiting)

    def publish_prefill(self, prefilling: bool, chunk: bool = False) -> None:
        """Whether the step this rank just scheduled carries a prompt chunk
        whose prompt has more chunks to come (``prefilling``), and whether it
        carries a prompt chunk at all (``chunk``, implied by ``prefilling``)."""
        now = self.now()
        self._rows[self.rank, _PREFILL_AT] = now if prefilling else -math.inf
        self._rows[self.rank, _CHUNK_AT] = now if prefilling or chunk else -math.inf

    def others_prefilling(self) -> bool:
        """Whether the step this rank schedules carries another rank's prompt
        chunk anyway: that rank's latest step carries one with more to come,
        or it just scheduled this step with one."""
        now = self.now()
        fresh = (self._rows[:, _PREFILL_AT] >= now - PREFILL_MARK_S) | (
            self._rows[:, _CHUNK_AT] >= now - ROUND_S
        )
        return bool(fresh.sum() > fresh[self.rank])

    def budget(self) -> int | None:
        """The step token budget now, or None below the first level."""
        with self._locked():
            if (
                self._path is not None
                and self.rank == 0
                and self._rows[:, _ATTACHED].all()
            ):
                os.unlink(self._path)
                self._path = None
            now = self.now()
            load = float(self._rows[:, _RUNNING : _WAITING + 1].sum())
            t_last, ema, load_last, level = self._state
            if not math.isfinite(t_last):
                ema = load
            else:
                # The load held load_last since t_last.
                ema = smooth(ema, load_last, now - t_last, self.tau_s)
            level = select_level(self.levels, int(level), ema)
            self._state[:] = (now, ema, load, float(level))
        return None if level < 0 else self.levels[level].tokens

    @property
    def smoothed_load(self) -> float:
        return float(self._state[_EMA])


class _Flock:
    def __init__(self, fd: int | None):
        self.fd = fd

    def __enter__(self):
        if self.fd is not None:
            fcntl.flock(self.fd, fcntl.LOCK_EX)

    def __exit__(self, *exc):
        if self.fd is not None:
            fcntl.flock(self.fd, fcntl.LOCK_UN)


def block_path(parallel_config) -> str:
    """The shared block of one server's DP group, named by the DP master
    address its ranks share. vLLM picks that port free at startup, so two
    servers on one host get different blocks (with elastic EP every server
    keeps the default port and they would share one)."""
    return (
        f"/dev/shm/vllm_tpu_dp_load_{os.getuid()}_"
        f"{parallel_config.data_parallel_master_ip}_"
        f"{parallel_config.data_parallel_master_port}"
    )
