# SPDX-License-Identifier: Apache-2.0
"""Wave 20 pure-host L6 lever ``ptrims`` (VLLM_TPU_L6_PREP_TRIMS): host-side
input-preparation trims for ``_prepare_inputs`` and ``_build_mamba_state_indices``.

Pure-host only (zero compiled programs, zero device changes):

1. ``tokens`` (``_prepare_inputs`` general path, ``max_num_scheduled_tokens > 1``,
   which includes every speculative-decode verify step): caches
   ``(req_indices, arange, row_off, tok_np, tok_tensor)`` keyed by
   ``(start_index, num_reqs, stride, nsched.tobytes())`` (bounded LRU of 32),
   eliminating ``np.repeat``, per-request ``np.concatenate`` slice lists,
   temporary allocations, and ``torch.from_numpy`` wrapping on steady steps.
   Supports ``defer_input_ids_fill`` (``VLLM_TPU_PREP_LAZY_INPUT_IDS``) and
   composes cleanly with ``VLLM_TPU_HD_REQVEC=1``.
2. ``mamba_slots`` (``_build_mamba_state_indices``): looks up live request slots
   via ``list(map(slot_by_req_id.__getitem__, ids))`` (falling back on KeyError
   to pop free slots in exact request order) and writes them in one numpy slice
   assignment instead of per-request ATen tensor indexing.
3. ``comb`` (``_prepare_inputs`` combined RPA / GDN request distribution):
   replaces 6 separate tensor index writes with one numpy slice assignment.

CHECK mode (``VLLM_TPU_L6_PREP_TRIMS_CHECK=N > 0``, bounded by
``VLLM_TPU_L6_CHECK_STEPS``): compares every trimmed output against the stock
computation on every Nth step; on any mismatch, overwrites with the stock
result, logs an ERROR, and turns the lever off for the rest of the process.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch

from vllm_torchtpu.core import l6_ab as _l6_ab
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

LEVER = "ptrims"
_IDX_CACHE_MAX = 32

_CHECK: list[int | None] = [None]


def check_every() -> int:
    v = _CHECK[0]
    if v is None:
        raw = os.environ.get("VLLM_TPU_L6_PREP_TRIMS_CHECK", "").strip()
        v = int(raw) if raw else 0
        if v < 0:
            raise ValueError(f"VLLM_TPU_L6_PREP_TRIMS_CHECK must be >= 0, got {v}")
        _CHECK[0] = v
    return v if _l6_ab.check_allowed() else 0


def _reset_for_tests() -> None:
    _CHECK[0] = None


def on(runner: Any) -> bool:
    """The lever's state for this step (False once a CHECK found a mismatch)."""
    return _l6_ab.on(LEVER) and not runner.__dict__.get("_l6_ptrims_off", False)


def drop(runner: Any) -> None:
    """Forget every cached array (the lever is off this step)."""
    runner.__dict__.pop("_l6_ptrims_idx", None)


class _State:
    __slots__ = ("seq", "check", "since_check")

    def __init__(self) -> None:
        self.seq = -1
        self.check = False
        self.since_check = 0


def begin(runner: Any) -> _State | None:
    """Called once per ``_prepare_inputs``: None when the lever is off (the
    stock code runs and caches are dropped), else the step's state with its
    CHECK decision."""
    if not on(runner):
        drop(runner)
        return None
    st = runner.__dict__.get("_l6_ptrims_st")
    if st is None:
        st = runner._l6_ptrims_st = _State()
    seq = _l6_ab.step_seq()
    if st.seq != seq:
        st.seq = seq
        n = check_every()
        st.check = False
        if n > 0:
            st.since_check += 1
            if st.since_check >= n:
                st.since_check = 0
                st.check = True
    _l6_ab.note(LEVER, "steps")
    return st


def _disable(runner: Any, what: str, detail: str) -> None:
    runner._l6_ptrims_off = True
    drop(runner)
    _l6_ab.note(LEVER, "mismatch")
    logger.error(
        "q38 L6 PTRIMS: CHECK mismatch in %s (%s); the input-prep trims are off "
        "for the rest of this process",
        what,
        detail,
    )


def tokens(
    runner: Any,
    st: _State,
    start_index: int,
    num_reqs: int,
    nsched: np.ndarray,
    total: int,
    *,
    defer_input_ids_fill: bool = False,
) -> np.ndarray:
    """Write ``positions_np[:total]`` (and ``input_ids_cpu[:total]`` unless
    ``defer_input_ids_fill`` is True) from cached index arrays. Returns
    ``req_indices`` so deferred input-id fill callers can keep it."""
    ib = runner.input_batch
    stride = int(ib.token_ids_cpu.shape[1])
    key = (start_index, num_reqs, stride, nsched.tobytes())
    cache = runner.__dict__.get("_l6_ptrims_idx")
    if cache is None:
        cache = runner._l6_ptrims_idx = {}
    ent = cache.get(key)
    if ent is None:
        req_indices = np.repeat(
            runner.arange_np[start_index : start_index + num_reqs], nsched
        )
        arange = np.concatenate([runner.arange_np[:n] for n in nsched])
        row_off = req_indices * stride
        tok = np.empty(
            total, dtype=np.result_type(runner.positions_np.dtype, row_off.dtype)
        )
        ent = (req_indices, arange, row_off, tok, torch.from_numpy(tok))
        if len(cache) >= _IDX_CACHE_MAX:
            cache.pop(next(iter(cache)))
        cache[key] = ent
        _l6_ab.note(LEVER, "idx_build")
    else:
        _l6_ab.note(LEVER, "idx_hit")
    req_indices, arange, row_off, tok, tok_t = ent
    positions_np = runner.positions_np[:total]
    np.add(ib.num_computed_tokens_cpu[req_indices], arange, out=positions_np)
    if not defer_input_ids_fill:
        np.add(positions_np, row_off, out=tok)
        torch.index_select(
            ib.token_ids_cpu_tensor.flatten(),
            0,
            tok_t,
            out=runner.input_ids_cpu[:total],
        )
    if st.check:
        _l6_ab.note(LEVER, "check")
        ref_pos, ref_ids = _stock_tokens(
            runner, start_index, num_reqs, nsched, total, defer_input_ids_fill
        )
        why = None
        if not np.array_equal(ref_pos, positions_np):
            why = "positions"
        elif ref_ids is not None and not torch.equal(
            ref_ids, runner.input_ids_cpu[:total]
        ):
            why = "input ids"
        if why is not None:
            positions_np[:] = ref_pos
            if ref_ids is not None:
                runner.input_ids_cpu[:total] = ref_ids
            _disable(runner, "token indices", why)
    return req_indices


def _stock_tokens(
    runner: Any,
    start_index: int,
    num_reqs: int,
    nsched: np.ndarray,
    total: int,
    defer_input_ids_fill: bool = False,
):
    """The stock general path into fresh arrays, for CHECK."""
    ib = runner.input_batch
    req_indices = np.repeat(
        runner.arange_np[start_index : start_index + num_reqs], nsched
    )
    arange = np.concatenate([runner.arange_np[:n] for n in nsched])
    pos = np.empty(total, dtype=runner.positions_np.dtype)
    np.add(ib.num_computed_tokens_cpu[req_indices], arange, out=pos)
    if defer_input_ids_fill:
        return pos, None
    token_indices = pos + req_indices * ib.token_ids_cpu.shape[1]
    ids = torch.index_select(
        ib.token_ids_cpu_tensor.flatten(), 0, torch.from_numpy(token_indices)
    )
    return pos, ids


def mamba_slots(
    runner: Any, indices: torch.Tensor, start_index: int, num_live: int
) -> None:
    """The stock per-request loop of ``_build_mamba_state_indices`` (``indices``
    already zero-filled): look up each live request's slot, pop a fresh one
    for a request without, in request order; then one numpy write."""
    ids = runner.input_batch.req_ids[start_index : start_index + num_live]
    slots = _gather_slots(runner, ids)
    if num_live > 0:
        indices.numpy()[:num_live] = slots
    _l6_ab.note(LEVER, "mamba")
    st = runner.__dict__.get("_l6_ptrims_st")
    if st is not None and st.check and st.seq == _l6_ab.step_seq():
        _l6_ab.note(LEVER, "check")
        ref = torch.zeros_like(indices)
        for i, req_id in enumerate(ids):
            ref[i] = runner._mamba_slot_by_req_id[req_id]
        if not torch.equal(ref, indices):
            indices.copy_(ref)
            _disable(runner, "mamba slot indices", "values")


def _gather_slots(runner: Any, ids: list) -> list[int]:
    slot_by_req_id = runner._mamba_slot_by_req_id
    try:
        return list(map(slot_by_req_id.__getitem__, ids))
    except KeyError:
        pass
    slots = []
    free = runner._free_mamba_slots
    for req_id in ids:
        assert req_id is not None
        slot = slot_by_req_id.get(req_id)
        if slot is None:
            slot = free.pop()
            slot_by_req_id[req_id] = slot
        slots.append(slot)
    return slots


def comb(
    runner: Any,
    st: _State,
    combined: torch.Tensor,
    num_decode: int,
    num_windowed: int,
    num_reqs: int,
) -> None:
    """The six stock ``combined[i] = ...`` writes as one numpy assignment."""
    combined.numpy()[:6] = (
        num_decode,
        num_decode,
        num_reqs,
        num_windowed,
        num_windowed,
        num_reqs,
    )
    _l6_ab.note(LEVER, "comb")
    if st.check:
        _l6_ab.note(LEVER, "check")
        ref = combined.clone()
        ref[0] = num_decode
        ref[1] = num_decode
        ref[2] = num_reqs
        ref[3] = num_windowed
        ref[4] = num_windowed
        ref[5] = num_reqs
        if not torch.equal(ref, combined):
            combined.copy_(ref)
            _disable(runner, "combined request distribution", "values")
