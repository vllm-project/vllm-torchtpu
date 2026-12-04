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
"""q38 L6-STEADY remainder (RBPAR port): reorder + chunk-count reuse and the
no-op upstream reorder skip (default off).

The private branch's ``runner/l6_steady.py`` (lever ``steady``,
``VLLM_TPU_L6_STEADY_STEP``) has four parts. This tree already covers two of
them under its own keys: the attention-metadata reuse
(``VLLM_TPU_STEADY_DECODE_METADATA`` / ``VLLM_TPU_STEADY_METADATA_REUSE``) and
the block-table upload reuse (``VLLM_TPU_BLOCK_TABLE_UPLOAD_REUSE``). This
module ports the other two, under the same key, as a uniform switch (no
in-process A/B windows):

* **Reorder + chunk count** (:func:`reorder_and_count`):
  ``_reorder_batch_for_rpa`` and ``_count_input_chunks`` results are reused
  when no request joined, left, resumed or was preempted, the batch order
  equals the order the last full reorder left, the per-request scheduled
  token counts and the set of requests with drafts are unchanged, the chunk
  configuration is unchanged, there is no PCP manager (its chunking reads
  ``num_computed``), and the last full step was all windowed (a pure decode /
  verify batch). Then the reorder is provably a no-op (every partition pass
  of an already partitioned order swaps nothing) and the count is a function
  of the key. The DP step coordination still runs (it may be a collective).
* **Upstream reorder** (:func:`upstream_skip`, from the TPU runner's
  ``_may_reorder_batch``): vLLM's ``reorder_batch_to_split_decodes_and_prefills``
  is a no-op when every request is in its decode region (scheduled tokens <=
  the threshold, ``num_computed > 0``, ``num_computed >= num_prompt``); then it
  is skipped.

``VLLM_TPU_L6_STEADY_STEP_CHECK=N`` (diagnostic): every N fast steps (per
part) the full path runs as well and the results are compared; a mismatch
logs one ERROR, counts ``mismatch`` and turns this module off for the process
(the full result is the one used).

Engagement: an ``L6 STEADY (q38)`` line every 20 s per process with the counts
``ro_fast`` / ``ro_full`` (reorder + count), ``up_skip`` / ``up_run``
(upstream reorder), ``check`` and ``mismatch``. Host-only; excluded from the
compile cache key.
"""

from __future__ import annotations

import time
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Read at import; tests set the module globals.
ENABLED = bool(envs.VLLM_TPU_L6_STEADY_STEP)
CHECK_EVERY = int(envs.VLLM_TPU_L6_STEADY_STEP_CHECK)

_COUNTS: dict[str, int] = {}
_LOG_NS = 20_000_000_000
_log_t: list[int | None] = [None]


def _reset_for_tests() -> None:
    _COUNTS.clear()
    _COUNTS.update(ro_fast=0, ro_full=0, up_skip=0, up_run=0, check=0, mismatch=0)
    _log_t[0] = None


_reset_for_tests()


def _note(key: str) -> None:
    _COUNTS[key] += 1
    now = time.monotonic_ns()
    if _log_t[0] is None:
        _log_t[0] = now
        logger.info(
            "L6 STEADY (q38): on (VLLM_TPU_L6_STEADY_STEP=1, check every %d)",
            CHECK_EVERY,
        )
        return
    if now - _log_t[0] >= _LOG_NS:
        logger.info(
            "L6 STEADY (q38): %s",
            " ".join(f"{k}={v}" for k, v in _COUNTS.items()),
        )
        _log_t[0] = now


def on(runner: Any) -> bool:
    """False once a CHECK found a mismatch on this runner."""
    return ENABLED and not runner.__dict__.get("_l6_steady_off", False)


def _disable(runner: Any, what: str, detail: str) -> None:
    runner._l6_steady_off = True
    runner.__dict__.pop("_l6_steady_ro", None)
    _note("mismatch")
    logger.error(
        "q38 L6 STEADY: CHECK mismatch in %s (%s); the steady fast path is off "
        "for the rest of this process",
        what,
        detail,
    )


class _Counter:
    __slots__ = ("since_check",)

    def __init__(self) -> None:
        self.since_check = 0


def _check_due(cache: Any) -> bool:
    if CHECK_EVERY <= 0:
        return False
    cache.since_check += 1
    if cache.since_check >= CHECK_EVERY:
        cache.since_check = 0
        return True
    return False


# --------------------------------------------------------------------------
# Reorder + chunk count


class _RoCache:
    __slots__ = ("batch", "req_ids", "sched", "spec", "cfg", "result", "since_check")


def _ro_cfg(runner: Any) -> tuple:
    return (
        runner.most_model_len,
        runner.num_reqs_most_model_len,
        runner.num_reqs_max_model_len,
        getattr(runner, "_static_verify_q_len", None),
    )


def _reorder_try(runner: Any, so: Any):
    """The cached ``(num_decode, num_windowed, num_chunks, max_chunk_reqs)``,
    ``("check", cached)`` on a CHECK step, or None."""
    c = runner.__dict__.get("_l6_steady_ro")
    if c is None:
        return None
    cached = so.scheduled_cached_reqs
    if (
        so.scheduled_new_reqs
        or so.finished_req_ids
        or getattr(cached, "resumed_req_ids", None)
        or getattr(so, "preempted_req_ids", None)
        or runner.pcp_manager is not None
        or runner.input_batch is not c.batch
        or runner.input_batch.req_ids != c.req_ids
        or so.num_scheduled_tokens != c.sched
        or so.scheduled_spec_decode_tokens.keys() != c.spec
        or _ro_cfg(runner) != c.cfg
    ):
        return None
    if _check_due(c):
        return ("check", c.result)
    _note("ro_fast")
    return c.result


def reorder_and_count(runner: Any, so: Any) -> tuple[int, int, int, int]:
    """``runner._reorder_batch_for_rpa`` then ``runner._count_input_chunks`` as
    (num_decode, num_windowed, num_chunks, max_chunk_reqs), or the last full
    call's results on a step whose batch, order and schedule it left (the
    reorder is then a no-op). Called by both runners' execute_model when on."""
    attempt = _reorder_try(runner, so)
    if attempt is not None and attempt[0] != "check":
        return attempt
    num_decode, num_windowed = runner._reorder_batch_for_rpa(so)
    num_chunks, max_chunk_reqs = runner._count_input_chunks(so)
    result = (num_decode, num_windowed, num_chunks, max_chunk_reqs)
    _reorder_record(runner, so, result, attempt)
    return result


def _reorder_record(runner: Any, so: Any, result: tuple, attempt: Any) -> None:
    if isinstance(attempt, tuple) and attempt and attempt[0] == "check":
        _note("check")
        if tuple(attempt[1]) != tuple(result):
            _disable(runner, "reorder / chunk count", f"{attempt[1]} != {result}")
            return
    else:
        _note("ro_full")
    batch = runner.input_batch
    if result[1] != batch.num_reqs or runner.pcp_manager is not None:
        # A prefill / mixed segment: its order may depend on more than the key.
        runner.__dict__.pop("_l6_steady_ro", None)
        return
    prev = runner.__dict__.get("_l6_steady_ro")
    c = _RoCache()
    c.batch = batch
    c.req_ids = list(batch.req_ids)
    c.sched = dict(so.num_scheduled_tokens)
    c.spec = frozenset(so.scheduled_spec_decode_tokens)
    c.cfg = _ro_cfg(runner)
    c.result = tuple(result)
    c.since_check = prev.since_check if prev is not None else 0
    runner._l6_steady_ro = c


# --------------------------------------------------------------------------
# Upstream (vLLM) batch reorder inside update_states


def upstream_reorder_noop(runner: Any, so: Any) -> bool:
    """True when vLLM's ``reorder_batch_to_split_decodes_and_prefills`` would
    swap nothing: every request is in its decode region (scheduled tokens <=
    the threshold, num_computed > 0, num_computed >= num_prompt)."""
    threshold = getattr(runner, "reorder_batch_threshold", None)
    if threshold is None:
        return False
    batch = runner.input_batch
    req_ids = batch.req_ids
    n = len(req_ids)
    if n == 0:
        return False
    sched = so.num_scheduled_tokens
    if max(sched[r] for r in req_ids) > threshold:
        return False
    nc = batch.num_computed_tokens_cpu[:n]
    if not (nc > 0).all():
        return False
    return bool((nc >= batch.num_prompt_tokens[:n]).all())


def upstream_skip(runner: Any, so: Any, run_full) -> bool:
    """Called from ``_may_reorder_batch`` when on. Returns True when the
    upstream reorder was skipped (provably a no-op); otherwise runs it
    through ``run_full()`` (on a CHECK step too, then requires no swap) and
    returns False."""
    if not upstream_reorder_noop(runner, so):
        _note("up_run")
        return False
    c = runner.__dict__.get("_l6_steady_up")
    if c is None:
        c = runner._l6_steady_up = _Counter()
    if _check_due(c):
        _note("check")
        before = list(runner.input_batch.req_ids)
        run_full()
        if list(runner.input_batch.req_ids) != before:
            _disable(
                runner,
                "upstream reorder",
                "it swapped a batch the predicate called a no-op",
            )
        return True
    _note("up_skip")
    return True
