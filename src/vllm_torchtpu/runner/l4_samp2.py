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
"""Controller for in-graph counter-based VPS uniforms (``VLLM_TPU_VPS_INGRAPH_RNG``).

Manages the per-runner device int32 counter, tracks precompiled VRNG shape keys
so serving never compiles an un-warmed VRNG graph, skips chunks containing
per-request seeded generators, and coordinates all-rank TP agreement via
``runner/l4_agree.py`` so every rank always runs the same RNG stream.
"""

from __future__ import annotations

import collections
import hashlib
import time
from collections.abc import Callable
from typing import Any

import torch

from vllm_torchtpu.layers.adapter.sample import vps_rng
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

AGREE_EVERY = 200
LOG_EVERY = 5000
LOG_EVERY_S = 10.0
WRAP = 1 << 32
NOTE = "vrng"


def _tp_rank() -> int:
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        return int(get_tensor_model_parallel_rank())
    except Exception:  # noqa: BLE001 - no TP group (tests, single chip)
        return 0


def _event() -> Any:
    ev = torch.tpu.Event()
    ev.record()
    return ev


def seeded_chunk(input_batch: Any, start: int, end: int) -> bool:
    """Whether any request in ``[start, end)`` carries a per-request RNG seed."""
    gens = getattr(input_batch, "generators", None)
    if not gens:
        return False
    return any(start <= int(i) < end for i in gens)


class VrngCtl:
    """Per-runner state for in-graph VPS RNG: agreement, warm keys, counter."""

    AGREE_NAME = NOTE
    AGREE_WIDTH = 4

    def __init__(
        self,
        seed: int | None,
        device: Any,
        period: int = AGREE_EVERY,
    ) -> None:
        self.seed = int(seed or 0)
        self.device = device
        self.counter0 = vps_rng.vps_initial_counter(self.seed)
        self.counter: torch.Tensor | None = None
        self.period = max(1, int(period))
        self.warm: set[tuple[Any, ...]] = set()
        self.failed = False
        self.agreed = False
        self.local_disabled: list[str] = []
        self.boundaries = 0
        self.serving_calls = 0
        self.vrng_calls = 0
        self.wrap_logged = False
        self.stats: collections.Counter[str] = collections.Counter()
        self.rank: int | None = None
        self.al_dev: torch.Tensor | None = None
        self.al_pending: collections.deque[tuple[torch.Tensor, Any, int]] = (
            collections.deque()
        )
        self.al_last: tuple[list[int], int] | None = None
        self.path: dict[str, list[int]] = {"vrng": [0, 0, 0], "base": [0, 0, 0]}
        self.t_log = time.monotonic()
        self.event_fn: Callable[[], Any] | None = None
        self.agreement: Any = None
        logger.info(
            "VPS in-graph RNG: VLLM_TPU_VPS_INGRAPH_RNG on (seed=%d, "
            "counter0=%d, agree_period=%d)",
            self.seed,
            self.counter0,
            self.period,
        )

    def counter_word(self) -> int:
        """Exact current int32 counter value tracked on host without device reads."""
        x = (self.counter0 + self.vrng_calls) % WRAP
        return x - WRAP if x >= (1 << 31) else x

    def device_counter(self) -> torch.Tensor:
        if self.counter is None:
            self.counter = torch.tensor(self.counter_word(), dtype=torch.int32).to(
                self.device
            )
        return self.counter

    def advanced(self, nxt: torch.Tensor) -> None:
        """Store the updated counter returned by one in-graph RNG verify call."""
        self.counter = nxt
        self.vrng_calls += 1

    @staticmethod
    def key(
        local_logits: torch.Tensor,
        num_bonus: int,
        num_target: int,
        accept_shape: tuple[int, ...],
        fb_path: bool,
        fallback_rows: int,
        extra: tuple[Any, ...] = (),
    ) -> tuple[Any, ...]:
        """Shape key for one compiled VRNG verify program."""
        return (
            tuple(local_logits.shape),
            str(local_logits.dtype),
            int(num_bonus),
            int(num_target),
            tuple(accept_shape),
            bool(fb_path),
            int(fallback_rows) if fb_path else 0,
            tuple(extra),
        )

    def warm_key(self, key: tuple[Any, ...]) -> None:
        self.warm.add(key)

    def fingerprint(self) -> int:
        raw = repr(sorted(repr(k) for k in self.warm)).encode()
        return int(hashlib.sha1(raw).hexdigest()[:15], 16)

    def _rank(self) -> int:
        if self.rank is None:
            self.rank = _tp_rank()
        return self.rank

    def _step(self) -> int:
        return self.agreement.step if self.agreement is not None else self.serving_calls

    def wish(self) -> bool:
        return not self.local_disabled

    def agree_period(self) -> int:
        return self.period

    def disable_locally(self, why: str) -> None:
        """Record a rank-local disable that propagates at the next boundary."""
        if why not in self.local_disabled:
            self.local_disabled.append(why)
            logger.error(
                "VPS in-graph RNG: local disable on TP rank %d (%s); every "
                "rank falls back to base draws at the next agreement",
                self._rank(),
                why,
            )

    def local_vector(self) -> list[int]:
        return [
            int(self.wish()),
            int(bool(self.local_disabled)),
            self.fingerprint(),
            self.counter_word(),
        ]

    def apply(self, rows: list[list[int]]) -> None:
        """Apply gathered agreement rows identically on every TP rank."""
        self.boundaries += 1
        n = self._step()
        wants, disabled, fps, ctrs = (list(c) for c in zip(*rows))
        why = []
        if any(disabled):
            why.append(
                f"local disable on TP ranks {[r for r, d in enumerate(disabled) if d]}"
            )
        if len(set(fps)) != 1:
            why.append("unequal warm-key sets across TP ranks")
        if len(set(ctrs)) != 1:
            why.append(f"unequal counters across TP ranks {ctrs}")
        if why and not self.failed:
            self.failed = True
            logger.error(
                "VPS in-graph RNG agreement at engine step %d: %s; keeping "
                "base draws for the rest of the run (TP rank %d)",
                n,
                "; ".join(why),
                self._rank(),
            )
        agreed = not self.failed and all(wants)
        if agreed != self.agreed or self.boundaries == 1:
            logger.info(
                "VPS in-graph RNG agreement at engine step %d: vrng %s "
                "(wishes %d/%d) warm_keys=%d counter=%d (TP rank %d)",
                n,
                "on" if agreed else "off",
                sum(wants),
                len(wants),
                len(self.warm),
                ctrs[0],
                self._rank(),
            )
        self.agreed = agreed

    def begin(self, runner: Any, key: tuple[Any, ...], start: int, end: int) -> bool:
        """Return whether this VPS verify call should use the in-graph RNG path."""
        if not getattr(runner, "warmup_done", False):
            return False
        self.serving_calls += 1
        use = False
        if self.failed:
            self.stats["failed"] += 1
        elif not self.agreed:
            self.stats["unagreed"] += 1
        elif self.vrng_calls >= WRAP:
            self.stats["wrapped"] += 1
            if not self.wrap_logged:
                self.wrap_logged = True
                logger.info(
                    "VPS in-graph RNG: %d calls reached 2**32 counter wrap; "
                    "using base draws for the rest of the run (TP rank %d)",
                    self.vrng_calls,
                    self._rank(),
                )
        elif key not in self.warm:
            self.stats["cold"] += 1
        elif seeded_chunk(getattr(runner, "input_batch", None), start, end):
            self.stats["seeded"] += 1
        else:
            self.stats["vrng"] += 1
            use = True
        if self.serving_calls % LOG_EVERY == 0:
            logger.info(
                "VPS in-graph RNG counts serving_calls=%d %s counter_calls=%d "
                "(TP rank %d)",
                self.serving_calls,
                " ".join(f"{k}={v}" for k, v in sorted(self.stats.items())),
                self.vrng_calls,
                self._rank(),
            )
        return use

    def note_call(self, use: bool, md: Any, num_active: int) -> None:
        """Accumulate host-side per-path call, row, and drafted token counts."""
        p = self.path["vrng" if use else "base"]
        p[0] += 1
        p[1] += int(num_active)
        dl = getattr(md, "draft_lengths_cpu", None)
        if dl is not None:
            p[2] += int(sum(int(x) for x in dl[:num_active]))

    def al_total(self) -> torch.Tensor:
        """The device ``[accepted, drafted, spec_rows]`` total, zeros before
        the first call (VLLM_TPU_VFY_FOLD_STATE adds to it in the verify)."""
        if self.al_dev is None:
            self.al_dev = torch.zeros(3, dtype=torch.int64, device=self.device)
        return self.al_dev

    def add_al(self, al: torch.Tensor) -> None:
        """Accumulate one call's device ``[accepted, drafted, spec_rows]``."""
        al64 = al.to(torch.int64)
        self.al_dev = al64 if self.al_dev is None else self.al_dev + al64

    def maybe_log(self, now: float | None = None) -> None:
        """Periodically issue a non-blocking D2H copy of acceptance-length stats."""
        now = time.monotonic() if now is None else now
        while self.al_pending:
            host, ev, at_call = self.al_pending[0]
            if not ev.query():
                break
            self.al_pending.popleft()
            self.al_last = (host.tolist(), at_call)
        if now - self.t_log < LOG_EVERY_S:
            return
        self.t_log = now
        if self.al_dev is not None:
            ev_fn = self.event_fn or _event
            self.al_pending.append(
                (self.al_dev.to("cpu", non_blocking=True), ev_fn(), self.vrng_calls)
            )
        acc, dra, rows = self.al_last[0] if self.al_last else [0, 0, 0]
        at_call = self.al_last[1] if self.al_last else 0
        v, b = self.path["vrng"], self.path["base"]
        logger.info(
            "VPS in-graph RNG AL t=%.3f vrng calls=%d rows=%d drafted=%d | "
            "base calls=%d rows=%d drafted=%d | device(vrng) accepted=%d "
            "drafted=%d rows=%d al=%.4f at_call=%d",
            now,
            v[0],
            v[1],
            v[2],
            b[0],
            b[1],
            b[2],
            acc,
            dra,
            rows,
            1.0 + acc / rows if rows else 0.0,
            at_call,
        )
