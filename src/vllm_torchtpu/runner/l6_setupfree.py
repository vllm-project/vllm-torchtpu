# SPDX-License-Identifier: Apache-2.0
"""Wave 20 pure-host L6 lever ``setupfree`` (VLLM_TPU_L6_SETUP_FREE): ping-pong
refcount-checked ``AttentionMetadata`` object sets on ``l6_steady``'s fast path.

Instead of allocating 59 fresh ``AttentionMetadata`` objects and a per-layer
dict on every steady decode step, keeps two sets and alternates between them,
rewriting the per-step fields in place ONLY when ``sys.getrefcount`` proves
that nothing outside the kept set still holds a reference to the dict or any
of its objects (e.g., an in-flight drafter chunk or multi-chunk step). If any
reference is still live, falls back cleanly to a fresh ``l6_steady._clone``.

CHECK mode (``VLLM_TPU_L6_SETUP_FREE_CHECK=N > 0``, bounded by
``VLLM_TPU_L6_CHECK_STEPS``): compares the reused set against a fresh clone
(layer names, sharing, object types, keys, and field object identity); on any
mismatch, logs an ERROR, disables the lever for the process, and returns the
fresh clone.
"""

from __future__ import annotations

import itertools
import os
import sys
from collections.abc import Callable
from typing import Any

from vllm_torchtpu.core import l6_ab as _l6_ab
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

LEVER = "setupfree"

_CHECK: list[int | None] = [None]


def check_every() -> int:
    v = _CHECK[0]
    if v is None:
        raw = os.environ.get("VLLM_TPU_L6_SETUP_FREE_CHECK", "").strip()
        v = int(raw) if raw else 0
        if v < 0:
            raise ValueError(f"VLLM_TPU_L6_SETUP_FREE_CHECK must be >= 0, got {v}")
        _CHECK[0] = v
    return v if _l6_ab.check_allowed() else 0


def _reset_for_tests() -> None:
    _CHECK[0] = None


def on(runner: Any) -> bool:
    """The lever's state for this step; off, any kept sets are dropped."""
    if _l6_ab.on(LEVER) and not runner.__dict__.get("_l6_sf_off", False):
        return True
    runner.__dict__.pop("_l6_sf", None)
    return False


def drop(runner: Any) -> None:
    """Forget the kept sets."""
    runner.__dict__.pop("_l6_sf", None)


_getrc = sys.getrefcount


class _Set:
    __slots__ = ("layer", "objs", "md", "ad", "dicts", "want", "cache")


class _Store:
    __slots__ = ("sig", "cache", "sets", "nxt", "since_check")


def _counts(s: _Set) -> tuple:
    return _getrc(s.layer), list(map(_getrc, s.objs))


_PROBE: list = []


def _probe() -> tuple[int, int]:
    if not _PROBE:
        p = _Set()
        p.layer = {}
        p.objs = [object()]
        lc, oc = _counts(p)
        _PROBE.append((lc, oc[0]))
    return _PROBE[0]


def _sig(c: Any) -> tuple:
    return (tuple(c.name_idx), tuple((tuple(t), m) for t, m in c.groups))


def _steps(runner: Any, ctx: Any) -> tuple[dict, dict]:
    step_all = {
        "input_positions": runner.position_ids,
        "seq_lens": ctx.seq_lens,
        "query_start_loc": ctx.query_start_loc,
        "request_distribution": ctx.request_distribution,
    }
    step_m = dict(
        step_all,
        mamba_slot_read_offsets=ctx.mamba_slot_read_offsets,
        mamba_request_distribution=ctx.mamba_request_distribution,
    )
    return step_all, step_m


def _keep(per_layer: dict, c: Any) -> _Set:
    objs: list = [None] * len(c.groups)
    refs = [0] * len(c.groups)
    for name, i in c.name_idx:
        objs[i] = per_layer[name]
        refs[i] += 1
    s = _Set()
    s.layer = per_layer
    s.objs = objs
    s.dicts = [o.__dict__ for o in objs]
    s.md = [d for d, (_t, m) in zip(s.dicts, c.groups) if m]
    s.ad = [d for d, (_t, m) in zip(s.dicts, c.groups) if not m]
    lc, oc = _probe()
    s.want = (lc, [oc + k for k in refs])
    s.cache = c
    return s


def clone(
    c: Any, runner: Any, ctx: Any, stock: Callable[[Any, Any, Any], dict]
) -> dict:
    """STEADY's per-layer metadata for a fast step (cache ``c``): the kept set
    whose turn it is, rewritten in place when free; else ``stock(c, runner, ctx)``."""
    st = runner.__dict__.get("_l6_sf")
    if st is None or st.cache is not c:
        sig = _sig(c)
        if st is None or st.sig != sig:
            if st is not None:
                _l6_ab.note(LEVER, "reset")
            since = st.since_check if st is not None else 0
            st = _Store()
            st.sig = sig
            st.sets = [None, None]
            st.nxt = 0
            st.since_check = since
            runner._l6_sf = st
        st.cache = c
    k = st.nxt
    st.nxt = 1 - k
    s = st.sets[k]
    if s is None:
        per_layer = stock(c, runner, ctx)
        st.sets[k] = _keep(per_layer, c)
        _l6_ab.note(LEVER, "fill")
        return per_layer
    if _counts(s) != s.want:
        _l6_ab.note(LEVER, "busy")
        return stock(c, runner, ctx)
    step_all, step_m = _steps(runner, ctx)
    if s.cache is not c:
        list(map(dict.update, s.dicts, [t for t, _m in c.groups]))
        s.cache = c
        _l6_ab.note(LEVER, "retemplate")
    list(map(dict.update, s.md, itertools.repeat(step_m)))
    list(map(dict.update, s.ad, itertools.repeat(step_all)))
    _l6_ab.note(LEVER, "reuse")
    out = s.layer
    if _check_due(st):
        _l6_ab.note(LEVER, "check")
        ref = stock(c, runner, ctx)
        why = _differ(ref, out)
        if why is not None:
            _disable(runner, why)
            return ref
    return out


def _check_due(st: _Store) -> bool:
    n = check_every()
    if n <= 0:
        return False
    st.since_check += 1
    if st.since_check >= n:
        st.since_check = 0
        return True
    return False


def _differ(ref: dict, out: dict) -> str | None:
    if list(ref) != list(out):
        return "layer names"
    first_r: dict[int, str] = {}
    first_o: dict[int, str] = {}
    for name in ref:
        a, b = ref[name], out[name]
        if first_r.setdefault(id(a), name) != first_o.setdefault(id(b), name):
            return f"{name}: object sharing"
        if type(a) is not type(b):
            return f"{name}: type"
        da, db = a.__dict__, b.__dict__
        if list(da) != list(db):
            return f"{name}: keys"
        for key, v in da.items():
            if db[key] is not v:
                return f"{name}.{key}: value"
    return None


def _disable(runner: Any, detail: str) -> None:
    runner._l6_sf_off = True
    drop(runner)
    _l6_ab.note(LEVER, "mismatch")
    logger.error(
        "q38 L6 SETUPFREE: CHECK mismatch in the metadata set (%s); the lever is off "
        "for the rest of this process",
        detail,
    )
