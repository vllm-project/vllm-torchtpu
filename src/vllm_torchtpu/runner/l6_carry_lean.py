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
"""q38 L6 lever clean (RBPAR port, ``VLLM_TPU_L6_CARRY_LEAN``): lever carry's
host check and record without per-request Python loops (default off).

Ported from the private branch's ``runner/l6_carry_lean.py`` (3b7cd58eaf,
_forms/hix). Same key, default and decisions, as a uniform switch (this tree
has no l6_ab). It acts only next to lever carry (runner/decode_carry.py); off,
carry runs its stock check and record.

**Check.** ``decode_carry._check`` builds the mapped-position tuple and the
rejected-count vector with Python generators over the requests every step,
and ``_record`` builds the mapped tuple again. The lean check
(:func:`fast`) keeps every other stock condition as it is (step pairing,
chunk, config and layout, previous results, totals, the scheduled-count bytes,
the request-id tuple, the sequence-length test, both padding compares, the
position compare and the shapes) and replaces only:

* the mapped tuple by one dict compare of the previous results'
  ``req_id_to_index_copy`` against a copy taken at the record (equal dicts
  give every recorded request its recorded position, so ``map_same`` holds;
  unequal dicts hand the step to the stock check, which may still carry with
  ``map_same`` either way);
* the rejected-count generator by ``np.fromiter(map(dict.__getitem__, ...))``
  (same values; a missing request hands the step to the stock check);
* the source-tag test by a read that assigns no tag (an untagged result is
  never the recorded one).

So the lean form accepts only a step the stock check accepts, with the same
state and ``map_same`` True; any other step gets the stock check's decision and
reason. The private form also drops the request-order, scheduled-count,
position and padding compares by reading the STEADY reorder verdict
(``fast_seq``) and a writer scan of the host mirrors; this port keeps those
C-level compares instead, so it needs no STEADY epoch and no claim about other
writers, at a few microseconds per step.

**Record.** On a chunk the lean check accepted this step (carried, or a
carried chunk that fell back to the uploads; the batch is the checked one
either way), ``_record`` updates the state in place: step, source tag, ``S``
and ``pos`` by ``np.copyto``, the device tensors, the mapping copy and the
substitution. The request ids, scheduled counts, target, totals,
``step_delta``, the mapped tuple and both padding snapshots are what a stock
record would store: this step's check found them equal, and between the check
(``begin``) and the record (``fused_prepare``) ``_prepare_inputs`` only reads
the host mirrors. Otherwise the stock record runs and the mapping copy is
stamped on the new state. The mapping is copied (``dict(...)``) where the
private form keeps a reference, so no later change to the previous results'
dict can reach the recorded one.

``VLLM_TPU_L6_CARRY_LEAN_CHECK=N``: every N lean accepts the stock check runs
as well and must return the same state with ``map_same`` True; a mismatch logs
one ERROR, counts ``mismatch``, uses the stock result and turns the lean form
off for the process. ``VLLM_TPU_L6_CHECK_STEPS`` bounds it, as every L6 CHECK
mode.

Engagement: one ``L6 CARRY_LEAN (q38): on`` line, then ``L6 CARRY_LEAN (q38):
fast=.. full=.. inplace=.. stamp=.. check=.. mismatch=..`` at most every 20 s
(``fast``: lean accepts; ``full``: handed to the stock check; ``inplace`` /
``stamp``: records). Host-only; excluded from the compile cache key.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import decode_carry as _dc

logger = init_logger(__name__)

# Read at import; tests set the module globals.
ENABLED = bool(envs.VLLM_TPU_L6_CARRY_LEAN)
CHECK_EVERY = int(envs.VLLM_TPU_L6_CARRY_LEAN_CHECK)

_KEYS = ("fast", "full", "inplace", "stamp", "check", "mismatch")
_COUNTS: dict[str, int] = dict.fromkeys(_KEYS, 0)
_LOG_NS = 20_000_000_000
_log_t: list[int | None] = [None]


def _reset_for_tests() -> None:
    _COUNTS.update(dict.fromkeys(_KEYS, 0))
    _log_t[0] = None


def _note(key: str) -> None:
    _COUNTS[key] += 1
    now = time.monotonic_ns()
    if _log_t[0] is None:
        _log_t[0] = now
        logger.info(
            "L6 CARRY_LEAN (q38): on (VLLM_TPU_L6_CARRY_LEAN=1, check every %d)",
            CHECK_EVERY,
        )
        return
    if now - _log_t[0] >= _LOG_NS:
        logger.info(
            "L6 CARRY_LEAN (q38): %s",
            " ".join(f"{k}={v}" for k, v in _COUNTS.items()),
        )
        _log_t[0] = now


def on(runner: Any) -> bool:
    """The lever's state (False once a CHECK found a mismatch)."""
    return ENABLED and not runner.__dict__.get("_l6_clean_off", False)


def fast(runner, start_index, num_reqs, nsched, total, padded_total, target, layout_plan):
    """The recorded carry state (``map_same`` set) when the lean test holds,
    else None. Reads only: assigns no tag and notes nothing."""
    st = runner.__dict__.get("_l6_carry_state")
    if st is None or getattr(st, "map_d", None) is None:
        return None
    step = _dc.step_seq(runner)
    if st.step != step - 1:
        return None
    if start_index != 0 or num_reqs != runner.input_batch.num_reqs:
        return None
    if not envs.VLLM_TPU_POSTFWD_FUSED or not _dc._layout_ok(
        runner, layout_plan, padded_total
    ):
        return None
    if not _dc._pre_ok(runner):
        return None
    pre = runner._pre_async_results
    t = pre.__dict__.get("_l6_carry_tag")  # decode_carry.tag(pre) without assigning
    if t is not None and t == st.src_tag:
        return None
    if (
        total != st.total
        or padded_total != st.padded_total
        or target != st.target
        or nsched.tobytes() != st.nsched_b
    ):
        return None
    if tuple(runner.input_batch.req_ids[:num_reqs]) != st.req_ids:
        return None
    if pre.req_id_to_index_copy != st.map_d:
        return None
    rec = runner.__dict__.get("_l6_carry_rej")
    if rec is None or rec[0] != st.step or rec[1] != st.src_tag:
        return None
    try:
        r_prev = np.fromiter(map(rec[2].__getitem__, st.req_ids), np.int64, num_reqs)
    except KeyError:
        return None
    d_s = runner.seq_lens_np[:num_reqs] - st.S
    if not np.all(d_s + r_prev == st.step_delta):
        return None
    if not np.array_equal(runner.seq_lens_np[num_reqs:target], st.seq_pad):
        return None
    if not np.array_equal(
        runner.positions_np[:total], st.pos + np.repeat(d_s, st.nsched)
    ):
        return None
    if not np.array_equal(runner.positions_np[total:padded_total], st.pos_pad):
        return None
    if (
        int(st.input_ids.shape[0]) != padded_total
        or int(st.positions.shape[0]) != padded_total
    ):
        return None
    st.map_same = True
    st.lean_step = step
    return st


def check(runner, start_index, num_reqs, nsched, total, padded_total, target, layout_plan):
    """``decode_carry._check``'s (state, reason): the lean accept when it
    holds, else the stock check."""
    args = (runner, start_index, num_reqs, nsched, total, padded_total, target, layout_plan)
    st = fast(*args)
    if st is None:
        _note("full")
        return _dc._check(*args)
    _note("fast")
    if CHECK_EVERY > 0 and _dc.check_allowed(runner):
        k = runner.__dict__.get("_l6_clean_since", 0) + 1
        if k < CHECK_EVERY:
            runner._l6_clean_since = k
            return st, ""
        runner._l6_clean_since = 0
        _note("check")
        ref = _dc._check(*args)
        if ref[0] is not st or ref[1] != "" or st.map_same is not True:
            _disable(
                runner,
                f"stock check gave {ref[1] or 'carry'} with map_same="
                f"{getattr(ref[0], 'map_same', None)}",
            )
            st.lean_step = -1
            return ref
    return st, ""


def _disable(runner: Any, detail: str) -> None:
    runner._l6_clean_off = True
    _note("mismatch")
    logger.error(
        "q38 L6 CARRY_LEAN: CHECK mismatch (%s); the lean carry check is off for "
        "the rest of this process",
        detail,
    )


def record(runner, ctx, num_reqs, nsched, seq_lens, positions, input_ids, pending, subst):
    """In-place record of a chunk the lean check accepted this step (True),
    else False (the stock record runs)."""
    st = ctx.carry
    step = _dc.step_seq(runner)
    if (
        st is None
        or getattr(st, "lean_step", -1) != step
        or runner.__dict__.get("_l6_carry_state") is not st
    ):
        return False
    pre = runner._pre_async_results
    st.step = step
    st.src_tag = _dc.tag(pre)
    np.copyto(st.S, runner.seq_lens_np[:num_reqs])
    np.copyto(st.pos, runner.positions_np[: st.total])
    st.seq_lens = seq_lens
    st.positions = positions
    st.input_ids = input_ids
    st.map_d = dict(pre.req_id_to_index_copy)
    st.seq_idx_dev = pending[1]
    st.pos_idx_dev = pending[2]
    st.qsl_dev = ctx.qsl_dev
    st.subst = subst
    st.map_same = False
    st.lean_step = -1
    ctx.recorded = True
    _note("inplace")
    return True


def stamp(runner: Any, st: Any) -> None:
    """After a stock record: the mapping copy the lean check compares."""
    st.map_d = dict(runner._pre_async_results.req_id_to_index_copy)
    st.lean_step = -1
    _note("stamp")
