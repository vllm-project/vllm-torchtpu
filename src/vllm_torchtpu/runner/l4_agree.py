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
"""Shared engine-step clock and TP CPU-group agreement for multi-path verify levers.

Levers such as VFY-ONE (``runner/vfy_one.py``) and in-graph RNG
(``runner/l4_samp2.py``) select between compiled programs carrying different TP
collectives or uniform streams, so every TP rank must select the exact same
path on every step. ``Agreement`` drives one shared engine-step clock (ticked
once per serving ``execute_model``) and performs a single fixed-width CPU-group
``all_gather`` at periodic boundaries so every registered lever computes an
identical decision across all ranks. Unequal headers or a failed gather
fail-stop immediately.
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Callable
from typing import Any

import torch

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Header word 0 of every rank's vector ("VPAG").
MAGIC = 0x56504147
# Header words: MAGIC, schema hash, engine step, boundary index.
HEADER = 4
# Fixed int64 entries per rank per gather (header + lever vectors + padding).
CAP = 64


def _tp_rank() -> int:
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        return int(get_tensor_model_parallel_rank())
    except Exception:  # noqa: BLE001 - no TP group (tests, single chip)
        return 0


def gather(vec: list[int]) -> list[list[int]]:
    """Gather every TP rank's ``vec`` over the TP CPU process group.

    Returns ``[list(vec)]`` when no TP group is initialized or ``world_size <= 1``.
    Raises ``RuntimeError`` on collective failure (fail-stop).
    """
    try:
        from vllm.distributed.parallel_state import get_tp_group

        g = get_tp_group()
        world = int(getattr(g, "world_size", 1))
    except Exception:  # noqa: BLE001 - no TP group (tests, single chip)
        return [list(vec)]
    if world <= 1:
        return [list(vec)]
    t = torch.tensor([int(v) for v in vec], dtype=torch.int64)
    out = [torch.zeros_like(t) for _ in range(world)]
    try:
        torch.distributed.all_gather(out, t, group=g.cpu_group)
    except Exception as exc:
        raise RuntimeError(
            "VPS agreement: TP ranks could not agree on verify paths "
            "(CPU-group all_gather failed); stopping to prevent rank divergence"
        ) from exc
    return [o.tolist() for o in out]


@dataclasses.dataclass
class _Slot:
    name: str
    width: int
    lever: Any


def _schema(slots: list[_Slot]) -> int:
    raw = repr([(s.name, s.width) for s in slots]).encode()
    return int(hashlib.sha1(raw).hexdigest()[:15], 16)


class Agreement:
    """Per-runner engine-step clock and registered agreement levers."""

    def __init__(self) -> None:
        self.slots: list[_Slot] = []
        self.schema = _schema([])
        self.step = 0
        self.boundaries = 0
        self.gathers = 0
        self.periods: tuple[int, ...] | None = None
        # Optional test transport override; None uses module-level ``gather``.
        self.transport: Callable[[list[int]], list[list[int]]] | None = None
        self.rank: int | None = None

    def add(self, lever: Any) -> None:
        """Register ``lever`` before the first serving step."""
        name, width = str(lever.AGREE_NAME), int(lever.AGREE_WIDTH)
        if self.step:
            raise RuntimeError(
                f"VPS agreement: lever {name!r} registered at engine step "
                f"{self.step}; levers must join before the first serving step"
            )
        if not name or any(s.name == name for s in self.slots):
            raise ValueError(
                f"VPS agreement: lever name {name!r} is empty or already registered"
            )
        used = sum(s.width for s in self.slots)
        if width < 1 or HEADER + used + width > CAP:
            raise ValueError(
                f"VPS agreement: lever {name!r} needs {width} entries; "
                f"{CAP - HEADER - used} of {CAP} are free"
            )
        self.slots.append(_Slot(name, width, lever))
        self.slots.sort(key=lambda s: s.name)
        self.schema = _schema(self.slots)
        lever.agreement = self

    def _rank(self) -> int:
        if self.rank is None:
            self.rank = _tp_rank()
        return self.rank

    def _freeze(self) -> None:
        self.periods = tuple(max(0, int(s.lever.agree_period())) for s in self.slots)
        every = sorted({p for p in self.periods if p > 0})
        logger.info(
            "VPS agreement: levers %s on one engine-step clock; boundaries at "
            "step 1%s; one CPU-group all_gather of %d int64 per rank per "
            "boundary (TP rank %d)",
            "+".join(f"{s.name}({s.width})" for s in self.slots),
            "".join(f", every {p} steps" for p in every),
            CAP,
            self._rank(),
        )

    def tick(self, runner: Any) -> bool:
        """Advance the serving engine-step clock once per ``execute_model`` and
        run agreement at boundaries. Returns whether this step was a boundary."""
        if not getattr(runner, "warmup_done", False):
            return False
        self.step += 1
        if self.periods is None:
            self._freeze()
        assert self.periods is not None
        n = self.step
        boundary = n == 1 or any(p > 0 and n % p == 0 for p in self.periods)
        if boundary:
            self._agree()
        return boundary

    def local_vector(self) -> list[int]:
        """Build this rank's fixed-width ``CAP``-entry agreement vector."""
        out = [MAGIC, self.schema, self.step, self.boundaries]
        for s in self.slots:
            vec = [int(v) for v in s.lever.local_vector()]
            if len(vec) != s.width:
                raise RuntimeError(
                    f"VPS agreement: lever {s.name!r} gave {len(vec)} entries, "
                    f"registered {s.width}"
                )
            out.extend(vec)
        return out + [0] * (CAP - len(out))

    def _agree(self) -> None:
        vec = self.local_vector()
        send = self.transport if self.transport is not None else gather
        rows = [list(r) for r in send(vec)]
        self.gathers += 1
        self.boundaries += 1
        if any(len(r) != CAP for r in rows):
            raise RuntimeError(
                f"VPS agreement at engine step {self.step}: gathered rows of "
                f"{sorted({len(r) for r in rows})} entries, expected {CAP}"
            )
        heads = [tuple(r[:HEADER]) for r in rows]
        if len(set(heads)) != 1:
            raise RuntimeError(
                f"VPS agreement at engine step {self.step}: TP rank headers "
                f"differ {heads}; stopping to prevent rank divergence "
                f"(TP rank {self._rank()})"
            )
        off = HEADER
        for s in self.slots:
            s.lever.apply([r[off : off + s.width] for r in rows])
            off += s.width

    def counts(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "boundaries": self.boundaries,
            "gathers": self.gathers,
            "levers": [s.name for s in self.slots],
            "periods": self.periods,
        }


def for_runner(runner: Any) -> Agreement:
    """Return ``runner._l4_agree``, creating it on first use."""
    agree = runner.__dict__.get("_l4_agree")
    if agree is None:
        agree = Agreement()
        runner._l4_agree = agree
    return agree


def register(runner: Any, lever: Any) -> Agreement:
    """Register ``lever`` on ``runner``'s engine-step ``Agreement``."""
    agree = for_runner(runner)
    agree.add(lever)
    return agree
