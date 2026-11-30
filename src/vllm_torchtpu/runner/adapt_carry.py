# SPDX-License-Identifier: Apache-2.0
"""Wave 20 pure-host L6 lever ``adcarry`` (VLLM_TPU_L6_ADAPT_CARRY): pure-host
steady-step input reuse for ``Qwen4ExpAdapter`` (H0-1(c) + H0-1(a)).

**100% pure-host — zero new compiled TPU programs.** Calls the exact existing
``fused_step_inputs`` (or ``VLLM_TPU_PREFWD_PREP_FOLD``) program with identical
tensor shapes and dtypes, eliminating host-side preparation and H2D uploads on
steady decode/verify steps:

* **H0-1(c) Identity scalars & row-map reuse**: when the adapter's previous
  call was a single full chunk over the exact same ``req_ids`` in the exact
  same order (and ``begin_step()`` swapped that exact dict into
  ``_previous_rows``), every previous row is its own index ``i``. Reuses a
  cached ``[0, n, 0, 1, ..., n-1, -1, ...]`` device scalars tensor and reuses
  ``_previous_rows`` directly, skipping the per-request Python loop,
  ``np.full``, ``scalars.tobytes()``, and H2D upload.
* **H0-1(a) Steady-step cached device n-gram window reuse** (when
  ``VLLM_TPU_QWEN4_NGRAM_WINDOW == "1"``): when H0-1(c) holds, the previous
  step scheduled ``spec_window`` tokens on every live row (pure spec verify, so
  ``recent_lengths[i] == spec_window``), every live row's host context
  advanced monotonically by ``delta in [1, spec_window]`` (ruling out any
  preemption/reset/prefill), every current host context ``>= width =
  spec_window - 1 + ngram_size - 1`` (so even max async rejection ``K`` leaves
  ``positions >= 0``), and the cached device window has shape ``(rows, width+1)``
  with ``win_live_n <= n`` (so padded rows ``[n:rows]`` are all zero), every
  n-gram column of every live row is 100% covered by ``merge_recent_ngram_context``
  from the on-device ``_recent`` record. Reuses the previous device window
  directly, skipping ``ngram_window_from_host`` and the window H2D upload.

Works uniformly for BOTH ``_prepare_inputs_fused`` AND ``prep_fold_args``
(``VLLM_TPU_PREFWD_PREP_FOLD=1``). Automatically falls back on any request
admission, eviction, reorder, preemption, Disagg PD arrival, multi-chunk step,
or prefill step.

CHECK mode (``VLLM_TPU_L6_ADAPT_CARRY_CHECK=N > 0``, bounded by
``VLLM_TPU_L6_CHECK_STEPS``): compares cached identity scalars / row map and
reused window invariants against fresh stock computation on every Nth steady
step; any mismatch logs an ERROR, disables the lever for the process, and
returns the fresh stock uploads.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.core import l6_ab as _l6_ab
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

LEVER = "adcarry"
_IDSCALARS_MAX = 32
_CHECK: list[int | None] = [None]


def _check_every() -> int:
    v = _CHECK[0]
    if v is None:
        raw = os.environ.get("VLLM_TPU_L6_ADAPT_CARRY_CHECK", "").strip()
        v = int(raw) if raw else 0
        if v < 0:
            raise ValueError(f"VLLM_TPU_L6_ADAPT_CARRY_CHECK must be >= 0, got {v}")
        _CHECK[0] = v
    return v if _l6_ab.check_allowed() else 0


def _reset_for_tests() -> None:
    _CHECK[0] = None


def on(adapter: Any) -> bool:
    """Whether pure-host ``adcarry`` is active for ``adapter`` this step."""
    return _l6_ab.on(LEVER) and not adapter.__dict__.get("_adc_off", False)


def drop_caches(adapter: Any) -> None:
    """Drop every cached host/device entry on ``adapter``."""
    d = adapter.__dict__
    d.pop("_adc_rows", None)
    d.pop("_adc_win", None)
    d.pop("_adc_idscalars", None)


def _check_turn(adapter: Any) -> bool:
    every = _check_every()
    if every <= 0:
        return False
    n = adapter.__dict__.get("_adc_chk_n", 0) + 1
    adapter._adc_chk_n = n
    return n % every == 0


def _width(adapter: Any) -> int:
    return max(adapter.spec_window - 1, 0) + adapter.config.ngram_size - 1


def rows_reusable(
    rec: Any, ids: tuple, previous_rows: dict, row_start: int, full: bool
) -> bool:
    """H0-1(c): previous adapter call was a single full chunk over ``ids`` and
    ``begin_step`` swapped that exact dict into ``_previous_rows``."""
    return (
        full
        and row_start == 0
        and rec is not None
        and rec[1] == ids
        and previous_rows is rec[2]
    )


def window_reusable(
    win: Any,
    rows: int,
    width: int,
    n: int,
    ctx: np.ndarray,
    prev_rec: Any,
    spec_window: int,
    rows_ok: bool,
) -> bool:
    """H0-1(a): cached device window may stand in for a fresh host upload."""
    if (
        not rows_ok
        or win is None
        or prev_rec is None
        or spec_window <= 0
        or n <= 0
        or win[0] != (rows, width + 1)
        or win[1] > n
    ):
        return False
    prev_ctx = prev_rec[3]
    prev_nsched = prev_rec[4]
    if prev_ctx is None or prev_nsched is None:
        return False
    if prev_ctx.shape[0] != n or prev_nsched.shape[0] != n:
        return False
    if not bool(np.all(prev_nsched == spec_window)):
        return False
    delta = ctx - prev_ctx
    if not bool(np.all((delta >= 1) & (delta <= spec_window))):
        return False
    return bool(np.all(ctx >= width))


def _identity_scalars(adapter: Any, n: int, rows: int) -> torch.Tensor:
    cache = adapter.__dict__.get("_adc_idscalars")
    if cache is None:
        cache = adapter._adc_idscalars = {}
    key = (n, rows)
    dev = cache.get(key)
    if dev is None:
        host = np.full(2 + rows, -1, dtype=np.int64)
        host[0] = 0
        host[1] = n
        host[2 : 2 + n] = np.arange(n, dtype=np.int64)
        dev = adapter._scalars_upload(host)
        if len(cache) >= _IDSCALARS_MAX:
            cache.pop(next(iter(cache)))
        cache[key] = dev
    return dev


def _loop_scalars(
    adapter: Any, req_ids: list, row_start: int, n: int, rows: int
) -> tuple[np.ndarray, dict]:
    host = np.full(2 + rows, -1, dtype=np.int64)
    host[0] = row_start
    host[1] = n
    prev = adapter._previous_rows
    pending = {}
    for i in range(n):
        rid = req_ids[row_start + i]
        host[2 + i] = prev.get(rid, -1)
        pending[rid] = row_start + i
    return host, pending


def _fresh_window(
    adapter: Any, runner: Any, row_start: int, n: int, rows: int
) -> np.ndarray:
    from vllm_torchtpu.models.vllm.qwen4_exp.inputs import ngram_window_from_host

    return ngram_window_from_host(
        runner.input_batch.token_ids_cpu_tensor.numpy(),
        runner.input_batch.num_computed_tokens_cpu,
        row_start,
        n,
        rows,
        _width(adapter),
        adapter.config.eos_token_id,
    )


def _step_nsched(runner: Any, n: int) -> np.ndarray | None:
    arr = runner.__dict__.get("_l6_step_nsched")
    if arr is None:
        return None
    a = np.asarray(arr, dtype=np.int64)
    return a.copy() if a.shape == (n,) else None


def fused_host_args(
    adapter: Any, row_start: int, num_requests: int, rows: int, token_store: Any
):
    """Drop-in pure-host replacement for ``adapter._fused_host_args`` +
    ``adapter._scalars_upload(scalars)`` returning
    ``(scalars_dev, previous, current, window, store)``, or ``None`` when the
    lever stands down (caller runs stock path)."""
    if (
        not adapter.spec_window
        or envs.VLLM_TPU_QWEN4_FUSED_PREP_CHECK
        or not on(adapter)
    ):
        return None
    runner = adapter.runner
    req_ids = runner.input_batch.req_ids
    ids = tuple(req_ids[row_start : row_start + num_requests])
    full = row_start == 0 and num_requests == runner.input_batch.num_reqs
    prev_rec = adapter.__dict__.get("_adc_rows")
    rows_ok = rows_reusable(
        prev_rec, ids, adapter._previous_rows, row_start, full
    )

    if rows_ok:
        scalars_dev = _identity_scalars(adapter, num_requests, rows)
        pending = adapter._previous_rows
        _l6_ab.note(LEVER, "rows_reused")
    else:
        host, pending = _loop_scalars(
            adapter, req_ids, row_start, num_requests, rows
        )
        scalars_dev = adapter._scalars_upload(host)
        _l6_ab.note(LEVER, "rows_built")

    previous, current = adapter._recent_buffers(runner.device)
    window = envs.VLLM_TPU_QWEN4_NGRAM_WINDOW == "1"
    ctx_np = (
        np.asarray(
            runner.input_batch.num_computed_tokens_cpu[
                row_start : row_start + num_requests
            ],
            dtype=np.int64,
        ).copy()
        if full
        else None
    )
    win_reused = False
    if window:
        width = _width(adapter)
        win = adapter.__dict__.get("_adc_win")
        if full and ctx_np is not None and window_reusable(
            win, rows, width, num_requests, ctx_np, prev_rec, adapter.spec_window, rows_ok
        ):
            store = win[2]
            win_reused = True
            _l6_ab.note(LEVER, "win_reused")
        else:
            store = adapter._host_upload(
                _fresh_window(adapter, runner, row_start, num_requests, rows)
            )
            if full:
                adapter._adc_win = ((rows, width + 1), num_requests, store)
            else:
                adapter.__dict__.pop("_adc_win", None)
            _l6_ab.note(LEVER, "win_uploaded")
    else:
        store = token_store

    if (rows_ok or win_reused) and _check_turn(adapter):
        _l6_ab.note(LEVER, "checked")
        bad = []
        ref_host, ref_pending = _loop_scalars(
            adapter, req_ids, row_start, num_requests, rows
        )
        if not torch.equal(scalars_dev.cpu(), torch.from_numpy(ref_host)):
            bad.append("scalars")
        if pending != ref_pending:
            bad.append("pending_rows")
        if win_reused:
            # Padded tail rows must be identically zero as in _fresh_window.
            win_cpu = store.cpu()
            if tuple(win_cpu.shape) != (rows, _width(adapter) + 1):
                bad.append("win_shape")
            elif num_requests < rows and bool((win_cpu[num_requests:] != 0).any()):
                bad.append("win_padded_nonzero")
        if bad:
            _l6_ab.note(LEVER, "mismatch")
            logger.error(
                "q38 L6 ADAPT_CARRY CHECK MISMATCH fields=%s; disabling adcarry for this process",
                ",".join(bad),
            )
            adapter._adc_off = True
            drop_caches(adapter)
            scalars_dev = adapter._scalars_upload(ref_host)
            pending = ref_pending
            if window:
                store = adapter._host_upload(
                    _fresh_window(adapter, runner, row_start, num_requests, rows)
                )
            adapter._current_rows.update(pending)
            return scalars_dev, previous, current, window, store

    adapter._current_rows.update(pending)
    if full:
        nsched_snap = _step_nsched(runner, num_requests)
        adapter._adc_rows = (
            _l6_ab.step_seq(),
            ids,
            adapter._current_rows,
            ctx_np,
            nsched_snap,
        )
    else:
        adapter.__dict__.pop("_adc_rows", None)
    return scalars_dev, previous, current, window, store
