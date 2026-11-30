# SPDX-License-Identifier: Apache-2.0
"""Wave 20 pure-host L6 lever ``mkctx`` (VLLM_TPU_L6_MK_CTX).

Host-only trim of ``Qwen38SegmentDriver.try_forward`` on whole-step calls.
Zero compiled programs, zero compile-key changes, zero call-ABI changes:

* caches the whole-step context-manager factories (``set_model_tag("model_mk_whole")``,
  ``set_vllm_model_wrapper_context(mesh, cfg)``, ``set_current_vllm_config(cfg)``)
  in ``_StackedContexts`` once per ``(cfg, mesh)`` instead of creating an
  ``ExitStack`` with three per-call imports (even when ``VLLM_TPU_MK_WHOLE_DIRECT_EXEC``
  is off);
* memoizes ``_whole_eligible(runner, n_req, rows)`` once per ``try_forward``
  instead of running its numpy max twice (once for ``whole_above == "stock"``
  and again for the whole-step branch);
* imports ``qwen38_wholestep_call`` once instead of per call.

CHECK mode (``VLLM_TPU_L6_MK_CTX_CHECK=N > 0``, bounded by
``VLLM_TPU_L6_CHECK_STEPS``): every Nth whole-step call re-evaluates
``_whole_eligible`` and verifies the cached ``(cfg, mesh)`` identity against
what ``_contexts`` would enter; any mismatch logs an ERROR and turns the lever
off for the rest of the process.
"""

from __future__ import annotations

import os
from typing import Any

from vllm_torchtpu.core import l6_ab as _l6_ab
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

MKCTX = "mkctx"

_CHECK: list[int | None] = [None]
_TURN: list[int] = [0]
_WSC: list[Any] = [None]


def _check_every() -> int:
    v = _CHECK[0]
    if v is None:
        raw = os.environ.get("VLLM_TPU_L6_MK_CTX_CHECK", "").strip()
        v = int(raw) if raw else 0
        if v < 0:
            raise ValueError(f"VLLM_TPU_L6_MK_CTX_CHECK must be >= 0, got {v}")
        _CHECK[0] = v
    return v


def check_turn(lever: str = MKCTX) -> bool:
    """Whether this on-call runs its CHECK (every Nth call, inside the CHECK window)."""
    every = _check_every()
    if every <= 0:
        return False
    _TURN[0] += 1
    if _TURN[0] < every:
        return False
    _TURN[0] = 0
    return _l6_ab.check_allowed()


def _reset_for_tests() -> None:
    _CHECK[0] = None
    _TURN[0] = 0
    _WSC[0] = None


def wsc_module() -> Any:
    """``megakernel_runtime.qwen38_wholestep_call``, imported once."""
    m = _WSC[0]
    if m is None:
        from vllm_torchtpu.megakernel_runtime import qwen38_wholestep_call as m

        _WSC[0] = m
    return m


def mkctx_on(driver: Any) -> bool:
    """The lever's state for this call (False once a CHECK found a mismatch)."""
    return _l6_ab.on(MKCTX) and not driver.__dict__.get("_l6_mkctx_off", False)


def note_whole() -> None:
    if _l6_ab.ACTIVE:
        _l6_ab.note(MKCTX, "whole")


def _whole_cfg(driver: Any, runner: Any) -> Any:
    """The config ``Qwen38SegmentDriver._contexts(runner, "model_mk_whole")`` enters."""
    cfg = getattr(driver, "whole_cfg", None)
    return cfg or (getattr(driver, "cfg", None) or runner.vllm_config)


def whole_contexts(driver: Any, runner: Any) -> Any:
    """``_contexts(runner, "model_mk_whole")`` from factories resolved once
    (falls back to ``_contexts`` with ``noaot``, whose env override is per call)."""
    if getattr(driver, "noaot", False):
        return driver._contexts(runner, "model_mk_whole")
    cfg = _whole_cfg(driver, runner)
    mesh = runner.mesh
    cached = driver.__dict__.get("_l6_mkctx_ctx")
    if cached is None or cached[0] is not cfg or cached[1] is not mesh:
        from vllm.compilation.backends import set_model_tag
        from vllm.config import set_current_vllm_config

        from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
            set_vllm_model_wrapper_context,
        )

        cached = (
            cfg,
            mesh,
            (
                lambda: set_model_tag("model_mk_whole"),
                lambda: set_vllm_model_wrapper_context(mesh=mesh, vllm_config=cfg),
                lambda: set_current_vllm_config(cfg),
            ),
        )
        driver._l6_mkctx_ctx = cached
    from vllm_torchtpu.megakernel_runtime.qwen38_driver import _StackedContexts

    return _StackedContexts(cached[2])


def mkctx_check(driver: Any, runner: Any, n_req: int, rows: int, elig: Any) -> None:
    """CHECK turn: compare memoized eligibility and cached context config/mesh
    against what stock ``_whole_eligible`` / ``_contexts`` would produce."""
    bad = []
    want = driver._whole_eligible(runner, n_req, rows)
    if elig is not None and bool(elig) != bool(want):
        bad.append(f"whole_eligible memo {elig} != {want}")
    if not getattr(driver, "noaot", False):
        cached = driver.__dict__.get("_l6_mkctx_ctx")
        cfg = _whole_cfg(driver, runner)
        if cached is not None and (cached[0] is not cfg or cached[1] is not runner.mesh):
            bad.append("cached whole-step config/mesh differs from _contexts")
    if bad:
        driver._l6_mkctx_off = True
        _l6_ab.note(MKCTX, "mismatch")
        logger.error(
            "q38 L6 MK-CTX: CHECK mismatch (%s); the lever is off for the rest of this process",
            "; ".join(bad),
        )
    else:
        _l6_ab.note(MKCTX, "check_ok")
