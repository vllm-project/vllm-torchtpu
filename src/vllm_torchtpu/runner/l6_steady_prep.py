# SPDX-License-Identifier: Apache-2.0
"""Wave 21 pure-host L6 levers ``steadyprep`` and ``fastcommit``.

100% pure-host — zero new compiled TPU programs, zero device math changes, zero
edits to ``layers/core/attention_metadata.py``:

* **``steadyprep`` (``VLLM_TPU_L6_STEADY_PREP=1``)**:
  - ``sched_try`` / ``sched_record``: caches per-chunk
    ``(use_max_model_len, nsched_np, max_nsched, total_toks, end_index, qsl)``
    when ``(start_index, ib.num_reqs, rpa_num_decode_reqs, most/max config)``
    and the request IDs + scheduled token counts match (reusing
    ``_l6_steady_ro.fast_seq`` in O(1) when active). Also copies cached
    ``query_start_loc_np`` instead of recomputing ``np.cumsum`` and skips
    redundant ``_check_attention_schedule``.
  - ``rej_try`` / ``rej_record``: caches async rejected-token upload tensors
    ``(rejected_seq_idx, rejected_pos_idx)`` and ``nsched`` key while
    ``(start_index, num_reqs, target_num_reqs, padded_total, nsched_bytes,
    pos_tuple)`` repeats, skipping per-step ``np.full``, Python loop, and
    ``torch.from_numpy().numpy().tobytes()`` hashing below REQVEC's threshold.
  - ``mamba_try`` / ``mamba_record``: caches the uploaded ``mamba_state_indices``
    device tensor while no slot was freed/reallocated (verified in O(1) via
    ``_mamba_slot_by_req_id.keys() <= requests.keys()``) and the slice
    ``req_ids[start:start+num_live]`` + ``target_num_reqs`` matches.

* **``fastcommit`` (``VLLM_TPU_L6_FAST_COMMIT=1``)**:
  - ``extract_valid_tokens``: NumPy extraction of valid sampled tokens from
    ``pre_next_tokens_cpu`` across *all* batch sizes (removing REQVEC's 48-req
    floor and avoiding PyTorch mask/split/tolist tensor allocations).
  - ``commit_token_ids``: direct in-place CPython slice assignment
    ``output_token_ids[-n:] = sampled`` plus batched NumPy scatter into
    ``input_batch.token_ids_cpu`` when NumPy-backed.

CHECK modes (``VLLM_TPU_L6_STEADY_PREP_CHECK=N``,
``VLLM_TPU_L6_FAST_COMMIT_CHECK=N``, bounded by ``VLLM_TPU_L6_CHECK_STEPS``)
verify cached values against stock computation every Nth fast step and disable
the offending lever on mismatch.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch

from vllm_torchtpu.core import l6_ab as _l6_ab
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

STEADYPREP = "steadyprep"
FASTCOMMIT = "fastcommit"

_CHECK_SP: list[int | None] = [None]
_CHECK_FC: list[int | None] = [None]
_ID_ARANGE_CACHE: dict[int, np.ndarray] = {}


def _parse_check(slot: list[int | None], env_name: str) -> int:
    v = slot[0]
    if v is None:
        raw = os.environ.get(env_name, "").strip()
        v = int(raw) if raw else 0
        if v < 0:
            raise ValueError(f"{env_name} must be >= 0, got {v}")
        slot[0] = v
    return v if _l6_ab.check_allowed() else 0


def _reset_for_tests() -> None:
    _CHECK_SP[0] = None
    _CHECK_FC[0] = None
    _ID_ARANGE_CACHE.clear()


def _identity_arange(n: int) -> np.ndarray:
    arr = _ID_ARANGE_CACHE.get(n)
    if arr is None:
        arr = np.arange(n, dtype=np.int32)
        arr.setflags(write=False)
        if len(_ID_ARANGE_CACHE) >= 32:
            _ID_ARANGE_CACHE.pop(next(iter(_ID_ARANGE_CACHE)))
        _ID_ARANGE_CACHE[n] = arr
    return arr


def _check_due(cache: Any, slot: list[int | None], env_name: str) -> bool:
    n = _parse_check(slot, env_name)
    if n <= 0:
        return False
    cache.since_check += 1
    if cache.since_check >= n:
        cache.since_check = 0
        return True
    return False


# ---------------------------------------------------------------------------
# steadyprep: schedule + QSL, async rejected uploads, and mamba state indices


def sp_on(runner: Any) -> bool:
    return _l6_ab.on(STEADYPREP) and not runner.__dict__.get("_l6_sp_off", False)


def sp_drop(runner: Any) -> None:
    d = runner.__dict__
    d.pop("_l6_sp_sched", None)
    d.pop("_l6_sp_rej", None)
    d.pop("_l6_sp_mamba", None)


def _sp_disable(runner: Any, what: str, detail: str) -> None:
    runner._l6_sp_off = True
    sp_drop(runner)
    _l6_ab.note(STEADYPREP, "mismatch")
    logger.error(
        "q38 L6 STEADYPREP: CHECK mismatch in %s (%s); off for rest of process",
        what,
        detail,
    )


class _SchedCache:
    __slots__ = (
        "meta_key",
        "req_ids",
        "sched_pairs",
        "ro_req_ids",
        "ro_sched",
        "nsched_np",
        "nsched_bytes",
        "max_nsched",
        "total_toks",
        "use_max",
        "end_index",
        "qsl_prefix",
        "since_check",
    )


def sched_try(
    runner: Any,
    scheduler_output: Any,
    start_index: int,
    ib_num_reqs: int,
    rpa_num_decode_reqs: int,
):
    """Return ``("fast", cached)``, ``("check", cached)``, or ``None``."""
    c = runner.__dict__.get("_l6_sp_sched")
    if c is None:
        return None
    meta_key = (
        start_index,
        ib_num_reqs,
        rpa_num_decode_reqs,
        runner.most_model_len,
        runner.num_reqs_most_model_len,
        runner.num_reqs_max_model_len,
    )
    if c.meta_key != meta_key:
        return None
    ro = runner.__dict__.get("_l6_steady_ro")
    seq = _l6_ab.step_seq()
    sched = scheduler_output.num_scheduled_tokens
    if (
        ro is not None
        and ro.fast_seq == seq
        and c.ro_req_ids is ro.req_ids
        and c.ro_sched is ro.sched
    ):
        pass
    else:
        if runner.input_batch.req_ids[start_index:ib_num_reqs] != c.req_ids:
            return None
        if not all(sched.get(r) == n for r, n in c.sched_pairs):
            return None
    if _check_due(c, _CHECK_SP, "VLLM_TPU_L6_STEADY_PREP_CHECK"):
        return ("check", c)
    _l6_ab.note(STEADYPREP, "sched_fast")
    return ("fast", c)


def sched_apply_qsl(runner: Any, c: _SchedCache) -> None:
    num_reqs = len(c.nsched_np)
    qsl = runner.query_start_loc_np
    np.copyto(qsl[: num_reqs + 1], c.qsl_prefix)
    qsl[num_reqs + 1 :] = c.total_toks


def sched_record(
    runner: Any,
    scheduler_output: Any,
    start_index: int,
    ib_num_reqs: int,
    rpa_num_decode_reqs: int,
    end_index: int,
    use_max_model_len: bool,
    nsched_np: np.ndarray,
    max_nsched: int,
    total_toks: int,
    attempt: Any = None,
) -> None:
    if attempt is not None and attempt[0] == "check":
        _l6_ab.note(STEADYPREP, "check")
        ref_c = attempt[1]
        if (
            ref_c.use_max != use_max_model_len
            or ref_c.end_index != end_index
            or ref_c.max_nsched != max_nsched
            or ref_c.total_toks != int(total_toks)
            or not np.array_equal(ref_c.nsched_np, nsched_np)
        ):
            _sp_disable(runner, "schedule", "cached schedule differed from stock")
            return
    else:
        _l6_ab.note(STEADYPREP, "sched_full")
    prev = runner.__dict__.get("_l6_sp_sched")
    c = _SchedCache()
    c.meta_key = (
        start_index,
        ib_num_reqs,
        rpa_num_decode_reqs,
        runner.most_model_len,
        runner.num_reqs_most_model_len,
        runner.num_reqs_max_model_len,
    )
    req_slice = list(runner.input_batch.req_ids[start_index:ib_num_reqs])
    sched = scheduler_output.num_scheduled_tokens
    c.req_ids = req_slice
    c.sched_pairs = tuple((r, sched[r]) for r in req_slice)
    ro = runner.__dict__.get("_l6_steady_ro")
    if ro is not None and start_index == 0 and end_index == ib_num_reqs:
        c.ro_req_ids = ro.req_ids
        c.ro_sched = ro.sched
    else:
        c.ro_req_ids = None
        c.ro_sched = None
    nsched_ro = np.array(nsched_np, dtype=np.int32, copy=True)
    nsched_ro.setflags(write=False)
    c.nsched_np = nsched_ro
    c.nsched_bytes = nsched_ro.tobytes()
    c.max_nsched = int(max_nsched)
    c.total_toks = int(total_toks)
    c.use_max = bool(use_max_model_len)
    c.end_index = int(end_index)
    qsl = np.empty(len(nsched_ro) + 1, dtype=runner.query_start_loc_np.dtype)
    qsl[0] = 0
    np.cumsum(nsched_ro, out=qsl[1:])
    qsl.setflags(write=False)
    c.qsl_prefix = qsl
    c.since_check = prev.since_check if prev is not None else 0
    runner._l6_sp_sched = c


class _RejCache:
    __slots__ = (
        "key",
        "pos_tuple",
        "seq_idx_slice",
        "seq_idx_bytes",
        "subtract_idx",
        "since_check",
    )


def rej_try(
    runner: Any,
    start_index: int,
    num_reqs: int,
    target_num_reqs: int,
    padded_total: int,
    nsched: np.ndarray,
):
    c = runner.__dict__.get("_l6_sp_rej")
    if c is None:
        return None
    req_ids = runner.input_batch.req_ids[start_index : start_index + num_reqs]
    pos_map = runner._pre_async_results.req_id_to_index_copy
    pos_tuple = tuple(pos_map.get(r, -1) for r in req_ids)
    key = (start_index, num_reqs, target_num_reqs, padded_total, nsched.tobytes())
    if c.key != key or c.pos_tuple != pos_tuple:
        return None
    if _check_due(c, _CHECK_SP, "VLLM_TPU_L6_STEADY_PREP_CHECK"):
        return ("check", c)
    _l6_ab.note(STEADYPREP, "rej_fast")
    return ("fast", c)


def rej_record(
    runner: Any,
    start_index: int,
    num_reqs: int,
    target_num_reqs: int,
    padded_total: int,
    nsched: np.ndarray,
    seq_idx_np: np.ndarray,
    pos_idx_np: np.ndarray,
    subtract_idx: tuple[torch.Tensor, torch.Tensor],
    seq_idx_bytes: bytes | None = None,
    attempt: Any = None,
) -> None:
    if attempt is not None and attempt[0] == "check":
        _l6_ab.note(STEADYPREP, "check")
        ref_c = attempt[1]
        if (
            not np.array_equal(seq_idx_np[:num_reqs], ref_c.seq_idx_slice)
            or ref_c.subtract_idx[0] is not subtract_idx[0]
            or ref_c.subtract_idx[1] is not subtract_idx[1]
        ):
            _sp_disable(runner, "rejected_idx", "cached rejected index differed")
            return
    else:
        _l6_ab.note(STEADYPREP, "rej_full")
    prev = runner.__dict__.get("_l6_sp_rej")
    c = _RejCache()
    req_ids = runner.input_batch.req_ids[start_index : start_index + num_reqs]
    pos_map = runner._pre_async_results.req_id_to_index_copy
    c.key = (start_index, num_reqs, target_num_reqs, padded_total, nsched.tobytes())
    c.pos_tuple = tuple(pos_map.get(r, -1) for r in req_ids)
    sl = np.array(seq_idx_np[:num_reqs], dtype=np.int32, copy=True)
    sl.setflags(write=False)
    c.seq_idx_slice = sl
    c.seq_idx_bytes = seq_idx_bytes if seq_idx_bytes is not None else sl.tobytes()
    c.subtract_idx = subtract_idx
    c.since_check = prev.since_check if prev is not None else 0
    runner._l6_sp_rej = c


class _MambaCache:
    __slots__ = ("ver", "start_index", "num_live", "target_num_reqs", "ids", "dev", "since_check")


def bump_mamba_ver(runner: Any) -> None:
    runner._l6_sp_mamba_ver = runner.__dict__.get("_l6_sp_mamba_ver", 0) + 1


def mamba_try(runner: Any, start_index: int, num_reqs: int, target_num_reqs: int):
    c = runner.__dict__.get("_l6_sp_mamba")
    if c is None:
        return None
    req_ids = runner.input_batch.req_ids
    num_live = max(0, min(num_reqs, len(req_ids) - start_index))
    if (
        c.ver != runner.__dict__.get("_l6_sp_mamba_ver", 0)
        or c.start_index != start_index
        or c.num_live != num_live
        or c.target_num_reqs != target_num_reqs
    ):
        return None
    if not (runner._mamba_slot_by_req_id.keys() <= runner.requests.keys()):
        return None
    if req_ids[start_index : start_index + num_live] != c.ids:
        return None
    if _check_due(c, _CHECK_SP, "VLLM_TPU_L6_STEADY_PREP_CHECK"):
        return ("check", c)
    _l6_ab.note(STEADYPREP, "mamba_fast")
    return ("fast", c.dev)


def mamba_record(
    runner: Any,
    start_index: int,
    num_live: int,
    target_num_reqs: int,
    dev: torch.Tensor,
    attempt: Any = None,
) -> None:
    if attempt is not None and attempt[0] == "check":
        _l6_ab.note(STEADYPREP, "check")
        if not torch.equal(dev, attempt[1]):
            _sp_disable(runner, "mamba_state_indices", "cached device tensor differed")
            return
    else:
        _l6_ab.note(STEADYPREP, "mamba_full")
    prev = runner.__dict__.get("_l6_sp_mamba")
    c = _MambaCache()
    c.ver = runner.__dict__.get("_l6_sp_mamba_ver", 0)
    c.start_index = start_index
    c.num_live = num_live
    c.target_num_reqs = target_num_reqs
    c.ids = list(runner.input_batch.req_ids[start_index : start_index + num_live])
    c.dev = dev
    c.since_check = prev.since_check if prev is not None else 0
    runner._l6_sp_mamba = c


# ---------------------------------------------------------------------------
# fastcommit: _modify_prev_results + _update_placeholder


_PLACEHOLDER_PAD: tuple[list[int], ...] = tuple([0] * k for k in range(16))


def fc_on(runner: Any) -> bool:
    return _l6_ab.on(FASTCOMMIT) and not runner.__dict__.get("_l6_fc_off", False)


def fc_check_due(runner: Any) -> bool:
    st = runner.__dict__.get("_l6_fc_st")
    if st is None:
        class _St:
            since_check = 0

        st = runner._l6_fc_st = _St()
    return _check_due(st, _CHECK_FC, "VLLM_TPU_L6_FAST_COMMIT_CHECK")


def fc_extract_tokens(
    runner: Any, pre_next_tokens_cpu: torch.Tensor, invalid_token_id: int
) -> list[list[int]]:
    """Extract per-request valid token lists via NumPy for any batch size."""
    arr = pre_next_tokens_cpu.numpy()
    valid_np = arr != invalid_token_id
    gen_lens = valid_np.sum(axis=1).tolist()
    flat = arr[valid_np].tolist()
    out: list[list[int]] = []
    off = 0
    for n_ in gen_lens:
        out.append(flat[off : off + n_])
        off += n_
    _l6_ab.note(FASTCOMMIT, "extract")
    if fc_check_due(runner):
        _l6_ab.note(FASTCOMMIT, "check")
        valid_mask = pre_next_tokens_cpu != invalid_token_id
        ref_lens = valid_mask.sum(dim=1).tolist()
        ref = [seq.tolist() for seq in pre_next_tokens_cpu[valid_mask].split(ref_lens)]
        if ref != out:
            runner._l6_fc_off = True
            _l6_ab.note(FASTCOMMIT, "mismatch")
            logger.error(
                "q38 L6 FASTCOMMIT: CHECK mismatch in extract_tokens; off for rest of process"
            )
            return ref
    return out


def placeholder_zeros(n_new: int) -> list[int]:
    return _PLACEHOLDER_PAD[n_new] if n_new < 16 else [0] * n_new
