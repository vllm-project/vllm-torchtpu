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
"""Fused single-program VPS verify controller (``VLLM_TPU_VPS_VFY_ONE``).

On a single-chunk VPS fallback step with folded Mamba read offsets
(``VLLM_TPU_VPS_FUSED_READ_OFFSETS=1``), VFY-ONE fuses local-logit selection,
local LM-head projection, ``vp_verify_fb``, read-offset operand calculation,
and fallback-stats accumulation into one compiled program
(``tpu_runner._vfy_one_compiled`` or ``_vfy_one_rng_compiled``). Mode 2
additionally fuses a drafter-supplied seed body when the drafter exposes
``vfy_seed_spec`` / ``vfy_seed_warm_spec`` / ``vfy_seed_static``; otherwise
mode 2 cleanly runs as mode 1.

Because the fused verify program and the split VPS path place their TP
all-gather in different programs, all TP ranks coordinate enablement and warm
key fingerprints on ``runner/l4_agree.py``'s shared engine-step clock.
"""

from __future__ import annotations

import collections
import dataclasses
import hashlib
from collections.abc import Callable
from typing import Any

import torch

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

LEVER = "vfyone"
AGREE_EVERY = 200
LOG_EVERY = 5000


@dataclasses.dataclass
class VfyChunk:
    """Deferred local-logit inputs handed from ``execute_model`` to
    ``sample_tokens`` for the fused VFY-ONE program."""

    hidden: torch.Tensor
    indices: torch.Tensor | None


@dataclasses.dataclass
class VfySeedSpec:
    """Optional drafter seed body traced inside the VFY-ONE verify program."""

    fn: Callable[..., Any]
    args: tuple[Any, ...]
    base_args: tuple[Any, ...]


def key(*args: Any) -> tuple[Any, ...]:
    """Program shape key: tensors by ``(shape, dtype)``, sequences element-wise
    with an aliasing flag, dtypes by name, callables by qualified name."""
    out: list[Any] = []
    for a in args:
        if isinstance(a, torch.Tensor):
            out.append(("T", tuple(a.shape), str(a.dtype)))
        elif isinstance(a, (list, tuple)):
            out.append(("L", key(*a), len({id(x) for x in a}) == len(a)))
        elif isinstance(a, torch.dtype):
            out.append(("D", str(a)))
        elif callable(a):
            out.append(
                (
                    "F",
                    getattr(a, "__module__", ""),
                    getattr(a, "__qualname__", repr(a)),
                )
            )
        else:
            out.append(("V", a))
    return tuple(out)


def versions(args: tuple[Any, ...]) -> tuple[int | None, ...] | None:
    """In-place version counters of tensor entries in ``args`` (None if any
    tensor does not track versions, e.g. inference tensors)."""
    out: list[int | None] = []
    for a in args:
        if isinstance(a, torch.Tensor):
            try:
                out.append(int(a._version))
            except Exception:  # noqa: BLE001 - inference tensors track no version
                return None
        else:
            out.append(None)
    return tuple(out)


def same_args(a: tuple[Any, ...], b: tuple[Any, ...]) -> bool:
    """True when tensors are identical objects and non-tensors compare equal."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if isinstance(x, torch.Tensor) or isinstance(y, torch.Tensor):
            if x is not y:
                return False
        elif x != y:
            return False
    return True


def _tp_rank() -> int:
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        return int(get_tensor_model_parallel_rank())
    except Exception:  # noqa: BLE001 - no TP group (tests, single chip)
        return 0


class VfyOne:
    """Per-runner state of VFY-ONE: agreement, warm keys, and diagnostics."""

    AGREE_NAME = LEVER
    AGREE_WIDTH = 5

    def __init__(self, mode: int, period: int = AGREE_EVERY) -> None:
        assert mode in (1, 2), mode
        self.mode = mode
        self.period = max(1, int(period))
        self.failed = False
        self.local_disabled: list[str] = []
        self.engaged = False
        self.boundaries = 0
        self.serving = 0
        self.warm: set[tuple[Any, ...]] = set()
        self.fp_cache: tuple[int, int] | None = None
        self.static_reason: str | None = None
        self.seed_reason: str | None = None
        self.step_active = False
        self.logits_dtype: torch.dtype | None = None
        self.acc_zero: torch.Tensor | None = None
        self.programs = 0
        self.rss = [0, 0]
        self.stats: collections.Counter[str] = collections.Counter()
        self.engaged_logged = False
        self.rank: int | None = None
        self.agreement: Any = None
        raw = repr((self.mode,)).encode()
        self.config_hash = int(hashlib.sha1(raw).hexdigest()[:15], 16)

    def static(self, runner: Any) -> str:
        """Return empty string if runner can use VFY-ONE, else the reason why not."""
        if self.static_reason is None:
            if getattr(runner, "_vps_head", None) is None:
                reason = "no_vps_head"
            elif not getattr(runner, "_vps_fb_path", False):
                reason = "no_vps_fallback_path"
            elif not getattr(runner, "_vps_ro_fold", False):
                reason = "no_fused_read_offsets"
            elif getattr(runner, "mamba_slot_read_offsets", None) is None:
                reason = "no_read_offsets"
            else:
                reason = ""
            self.static_reason = reason
            if reason:
                logger.warning(
                    "VLLM_TPU_VPS_VFY_ONE=%d stays off on this runner: %s",
                    self.mode,
                    reason,
                )
        return self.static_reason

    def seed_on(self, runner: Any) -> bool:
        """Whether mode 2 can fold the drafter's seed into the verify program."""
        if self.seed_reason is None:
            drafter = getattr(runner, "drafter", None)
            if (
                not getattr(runner, "_is_async_drafter", False)
                or not hasattr(drafter, "vfy_seed_spec")
                or not hasattr(drafter, "vfy_seed_warm_spec")
                or not hasattr(drafter, "vfy_seed_static")
            ):
                reason = "no_vfy_seed_drafter"
            elif not drafter.vfy_seed_static():
                reason = "seed_flags"
            else:
                reason = ""
            self.seed_reason = reason
            if self.mode == 2 and reason:
                logger.warning(
                    "VLLM_TPU_VPS_VFY_ONE=2: draft seed stays with drafter (%s); "
                    "VFY-ONE runs as mode 1",
                    reason,
                )
        return self.seed_reason == ""

    def _rank(self) -> int:
        if self.rank is None:
            self.rank = _tp_rank()
        return self.rank

    def begin_step(self, runner: Any) -> None:
        """Count serving steps once per ``execute_model`` before agreement tick."""
        self.step_active = False
        if not getattr(runner, "warmup_done", False):
            return
        self.serving += 1
        if self.serving % LOG_EVERY == 0:
            self.log_counts()

    def agree_period(self) -> int:
        return self.period

    def disable_locally(self, why: str) -> None:
        """Record a rank-local disable that propagates at the next boundary."""
        if why not in self.local_disabled:
            self.local_disabled.append(why)
            logger.error(
                "VLLM_TPU_VPS_VFY_ONE: local disable on TP rank %d (%s); "
                "every rank reverts to split VPS at next agreement",
                self._rank(),
                why,
            )

    def fingerprint(self) -> int:
        n = len(self.warm)
        if self.fp_cache is None or self.fp_cache[0] != n:
            raw = repr(sorted(repr(k) for k in self.warm)).encode()
            self.fp_cache = (n, int(hashlib.sha1(raw).hexdigest()[:15], 16))
        return self.fp_cache[1]

    def local_vector(self) -> list[int]:
        disabled = bool(self.local_disabled)
        return [
            int(not disabled),
            int(disabled),
            self.fingerprint(),
            self.config_hash,
            self.serving,
        ]

    def apply(self, rows: list[list[int]]) -> None:
        """Apply gathered agreement rows identically on every TP rank."""
        self.boundaries += 1
        en, dis, fps, cfgs, ns = (list(c) for c in zip(*rows))
        why = []
        if len(set(cfgs)) != 1:
            why.append("unequal VFY-ONE settings across TP ranks")
        if len(set(fps)) != 1:
            why.append("unequal warm-key sets across TP ranks")
        if len(set(ns)) != 1:
            why.append(f"serving step counts differ across TP ranks {ns}")
        if any(dis):
            why.append(
                f"local disable on TP ranks {[r for r, d in enumerate(dis) if d]}"
            )
        if why and not self.failed:
            self.failed = True
            logger.error(
                "VLLM_TPU_VPS_VFY_ONE agreement at serving step %d: %s; "
                "keeping split VPS for the rest of the run (TP rank %d)",
                self.serving,
                "; ".join(why),
                self._rank(),
            )
        engaged = not self.failed and min(en) == 1
        if engaged != self.engaged or self.boundaries == 1:
            logger.info(
                "VLLM_TPU_VPS_VFY_ONE agreement at serving step %d: vfy %s "
                "(enable %d/%d ranks) (TP rank %d)",
                self.serving,
                "on" if engaged else "off",
                sum(en),
                len(en),
                self._rank(),
            )
        self.engaged = engaged

    def decide(self, runner: Any, single_chunk: bool) -> bool:
        """Decide in ``execute_model`` whether to defer local logits to VFY-ONE."""
        self.step_active = False
        if not self.engaged or self.failed or not single_chunk:
            return False
        if self.static(runner):
            return False
        self.step_active = True
        return True

    def warm_check(self, call: tuple[Any, ...]) -> bool:
        """Return whether ``call``'s shape key was precompiled."""
        return key(*call[1:]) in self.warm

    def note(self, what: str) -> None:
        self.stats[what] += 1
        if what == "vfy" and not self.engaged_logged:
            self.engaged_logged = True
            self.log_counts(first=True)

    def log_counts(self, first: bool = False) -> None:
        s = self.stats
        logger.info(
            "VLLM_TPU_VPS_VFY_ONE%s: mode=%d seed=%s vfy=%d vfy_vrng=%d "
            "cold=%d no_ro=%d programs=%d agreed=%s failed=%s boundaries=%d "
            "serving=%d (TP rank %d)",
            " engaged" if first else "",
            self.mode,
            self.seed_reason == "" and self.mode == 2,
            s["vfy"],
            s["vfy_vrng"],
            s["cold"],
            s["no_ro"],
            self.programs,
            self.engaged,
            self.failed,
            self.boundaries,
            self.serving,
            self._rank(),
        )


def from_env(envs_mod: Any) -> VfyOne | None:
    """Build ``VfyOne`` when ``VLLM_TPU_VPS_VFY_ONE`` is enabled, else None."""
    mode = envs_mod.vfy_one_value()
    if not mode:
        return None
    v = VfyOne(mode)
    logger.info(
        "VLLM_TPU_VPS_VFY_ONE=%d armed: agreement every %d serving steps",
        mode,
        AGREE_EVERY,
    )
    return v
