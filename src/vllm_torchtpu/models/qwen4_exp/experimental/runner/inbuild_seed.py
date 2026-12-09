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
"""Builds a GDN crossing step's seed-copy plan from arrays (VLLM_TPU_INBUILD).

When a request's state column advances,
``Qwen38Runner._collect_mamba_state_seed_copies`` walks every mamba group (36 GDN
window-log groups and the PLE group on Qwen3.8-Flash) and, inside each, every crossing:
block ids are read one tensor scalar at a time into Python lists that ``torch.tensor``
then converts. On a Qwen3.8-Flash decode leg a crossing step spent 1.58 ms more in that
phase than other steps on the last rank, and crossings fell on 51.5% of the steps where
the device waited for the last rank against 25.1% of the others; at that geometry the
collector's host part is 0.80 ms for one crossing and 1.12 ms for two on a CPU replay.

With the switch on, the crossings the collector detects are planned with numpy over
views of the groups' host block tables: one gather of the source and destination columns
per group for all crossings, and the packed seed rows, the read-offset migrate pairs and
the seed destinations as arrays in the collector's order (group-major, crossing-minor).
The uploads (``stage_h2d_upload``, dtypes, bucket lengths), the compiled calls and their
order are the collector's, so no device program changes. Only the speculative-checkpoint
path (read offsets present, window > 1) is taken here; the collector keeps every other
configuration. Qwen38Runner's collector has no VLLM_TPU_GDN_SEED_COPY_PACKED path (that
path is in TPUModelRunner's collector), so neither does this plan.

``VLLM_TPU_INBUILD_CHECK=N`` (0 = off): on every N-th crossing step the collector's own
per-group loop and tail (``_stock_calls``) build their host operands too, and the two
call lists are compared exactly (call names and order, operand dtypes, shapes and
values, pool buffers, output lengths); a mismatch is logged with both lists and the
collector's list is dispatched. ``install`` refuses (RuntimeError) a collector whose
source differs from the one ``_stock_calls`` and ``host_calls`` transcribe.

Lines, per rank: ``q38 INBUILD engaged ...`` at the first crossing step, and every
LOG_EVERY crossing steps ``q38 INBUILD rank=.. steps=.. crossings=.. build_us=..
stock_us=.. checks=.. mismatches=..`` (build_us: mean host us of the array plan and its
operands; stock_us: mean host us of the collector's loop and tail on checked steps).

Host only: both keys are in the compile-key ignore set; default off.
"""

from __future__ import annotations

import hashlib
import inspect
import time
from collections.abc import Callable, Collection, Sequence
from typing import Protocol, TypedDict, TypeVar, cast

import numpy as np
import torch

from vllm_torchtpu import (  # experimental-env-read: shared runner flags
    envs as shared_envs,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ENABLED = shared_envs.VLLM_TPU_INBUILD  # experimental-env-read: shared runner flags
CHECK = shared_envs.VLLM_TPU_INBUILD_CHECK  # experimental-env-read: shared runner flags
# At a 17.7 ms step with crossings on about a third of the steps: a line every ~100 s.
LOG_EVERY = 2000
MAX_MISMATCH_LOGS = 20
# sha256 of the normalized sources (blank lines dropped, lines right-stripped) of
# Qwen38Runner._collect_mamba_state_seed_copies and _spec_seed_copies and of
# TPUModelRunner._pad_to_bucket, as ``_stock_calls`` and ``host_calls`` transcribe
# them (with the VLLM_TPU_INBUILD hook in the collector).
COLLECTOR_SHA256 = "8ea280ab0e575e82819a1bdb5dfc824d948d1fe74d1718a77978a409b117b4f2"

_T = TypeVar("_T")
_RawBuffers = Sequence[torch.Tensor]
_CopyPlanEntry = tuple[int, _RawBuffers]
_HostCall = tuple[str, tuple[np.ndarray, ...], _RawBuffers | None, int | None]


class _State(TypedDict):
    steps: int
    crossings: int
    build_ns: int
    stock_ns: int
    checks: int
    mismatches: int
    mismatch_logs: int
    engaged: bool
    rank: int | None


class _BlockTableEntry(Protocol):
    def get_cpu_tensor(self) -> torch.Tensor: ...


class _InputBatchLike(Protocol):
    req_ids: Sequence[str]
    block_table: Sequence[_BlockTableEntry]


class _RunnerLike(Protocol):
    _mamba_copy_plan: Sequence[_CopyPlanEntry]
    _mamba_offset_seeded: set[str]
    input_batch: _InputBatchLike
    _pool_block_split: int
    _mamba_ckpt_window: int
    mamba_slot_read_offsets: torch.Tensor | None
    _pending_mamba_state_copies: list[
        tuple[_RawBuffers | None, torch.Tensor, torch.Tensor]
    ]

    def _bucket_len(self, n: int) -> int: ...

    def _pad_to_bucket(self, items: list[_T], pad: _T = ...) -> list[_T]: ...


class _Qwen38RunnerCls(Protocol):
    @property
    def _collect_mamba_state_seed_copies(self) -> Callable[..., object]: ...
    @property
    def _spec_seed_copies(self) -> Callable[..., object]: ...


class _TPUModelRunnerCls(Protocol):
    @property
    def _pad_to_bucket(self) -> Callable[..., object]: ...

    @staticmethod
    def _bucket_len(n: int) -> int: ...


class _RunnerModule(Protocol):
    @property
    def Qwen38Runner(self) -> _Qwen38RunnerCls: ...
    @property
    def TPUModelRunner(self) -> _TPUModelRunnerCls: ...
    @property
    def stage_h2d_upload(
        self,
    ) -> Callable[[_RunnerLike, torch.Tensor], torch.Tensor]: ...
    @property
    def _rollback_offsets_migrate(
        self,
    ) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], object]: ...
    @property
    def _rollback_offsets_seed(
        self,
    ) -> Callable[[torch.Tensor, torch.Tensor], object]: ...
    @property
    def _spec_seed_rows_compiled(
        self,
    ) -> Callable[
        [torch.Tensor, torch.Tensor, int, int | None],
        tuple[torch.Tensor, torch.Tensor],
    ]: ...
    @property
    def _spec_seed_rows_impl(
        self,
    ) -> Callable[
        [torch.Tensor, torch.Tensor, int, int | None],
        tuple[torch.Tensor, torch.Tensor],
    ]: ...


_S: _State = {
    "steps": 0,
    "crossings": 0,
    "build_ns": 0,
    "stock_ns": 0,
    "checks": 0,
    "mismatches": 0,
    "mismatch_logs": 0,
    "engaged": False,
    "rank": None,
}
_RM: list[_RunnerModule] = []


def _runner_module() -> _RunnerModule:
    if not _RM:
        from vllm_torchtpu.models.qwen4_exp.experimental.runner import runner

        _RM.append(cast(_RunnerModule, runner))
    return _RM[0]


def source_sha256(*fns: Callable[..., object]) -> str:
    h = hashlib.sha256()
    for fn in fns:
        src = inspect.getsource(inspect.unwrap(fn))
        h.update(
            "\n".join(
                line.rstrip() for line in src.splitlines() if line.strip()
            ).encode()
        )
        h.update(b"\0")
    return h.hexdigest()


def collector_sha256() -> str:
    rm = _runner_module()
    cls = rm.Qwen38Runner
    return source_sha256(
        cls._collect_mamba_state_seed_copies,
        cls._spec_seed_copies,
        rm.TPUModelRunner._pad_to_bucket,
    )


def install() -> None:
    """Checks the collector's source against COLLECTOR_SHA256 when the switch is on."""
    if not ENABLED:
        return
    got = collector_sha256()
    if got != COLLECTOR_SHA256:
        raise RuntimeError(
            "VLLM_TPU_INBUILD: Qwen38Runner._collect_mamba_state_seed_copies (or "
            "_spec_seed_copies / TPUModelRunner._pad_to_bucket) differs from the "
            f"source inbuild_seed.py transcribes (sha256 {got}, expected "
            f"{COLLECTOR_SHA256}); unset VLLM_TPU_INBUILD or bring inbuild_seed.py up "
            "to date"
        )


class Plan:
    """Holds a crossing step's migrate pairs, seed destinations and packed seed rows."""

    __slots__ = ("log_src", "log_dst", "spec_dsts", "spec")

    def __init__(
        self,
        log_src: np.ndarray,
        log_dst: np.ndarray,
        spec_dsts: np.ndarray,
        spec: list[tuple[_RawBuffers, np.ndarray]],
    ) -> None:
        # int64 [n]: window-log groups' old-owner sources, migrated to log_dst
        self.log_src = log_src
        self.log_dst = log_dst  # int64 [n]
        # int64 [m]: destinations whose read offset is zeroed
        self.spec_dsts = spec_dsts
        # [(raws, int64 [r, 4 + window])] per pool-buffer set, first-seen order
        self.spec = spec


_EMPTY = np.zeros(0, dtype=np.int64)


class _Views:
    """Keeps flat numpy views of the mamba groups' host block tables for a copy plan."""

    __slots__ = (
        "plan",
        "log_gids",
        "tensors",
        "flat",
        "width",
        "same_width",
        "is_log",
        "kidx",
        "nkeys",
    )

    def __init__(
        self, plan: Sequence[_CopyPlanEntry], log_gids: Collection[int]
    ) -> None:
        self.plan = plan
        self.log_gids = log_gids
        n = len(plan)
        self.tensors: list[torch.Tensor | None] = [None] * n
        self.flat: list[np.ndarray | None] = [None] * n
        self.width = np.zeros(n, dtype=np.int64)
        self.same_width = False
        self.is_log = np.array([gid in log_gids for gid, _raws in plan], dtype=bool)
        first: dict[tuple[int, ...], int] = {}
        self.kidx = np.array(
            [
                first.setdefault(tuple(id(raw) for raw in raws), len(first))
                for _gid, raws in plan
            ],
            dtype=np.int64,
        )
        self.nkeys = len(first)

    def refresh(self, tables: Sequence[_BlockTableEntry]) -> None:
        changed = False
        for i, (gid, _raws) in enumerate(self.plan):
            t = tables[gid].get_cpu_tensor()
            if t is not self.tensors[i]:
                a = t.numpy()
                if a.ndim != 2 or not a.flags.c_contiguous:
                    a = np.ascontiguousarray(a)
                self.tensors[i] = t
                self.flat[i] = a.reshape(-1)
                self.width[i] = a.shape[1]
                changed = True
        if changed:
            self.same_width = bool((self.width == self.width[0]).all())


_VIEWS: list[_Views] = []


def _log_gids(runner: _RunnerLike) -> Collection[int]:
    return getattr(runner, "_mamba_window_log_gids", ())


def _views(runner: _RunnerLike) -> _Views:
    plan = runner._mamba_copy_plan
    log_gids = _log_gids(runner)
    if not _VIEWS or _VIEWS[0].plan is not plan or _VIEWS[0].log_gids is not log_gids:
        _VIEWS[:] = [_Views(plan, log_gids)]
    v = _VIEWS[0]
    v.refresh(runner.input_batch.block_table)
    return v


def build(
    runner: _RunnerLike, crossings: list[tuple[int, int, int]], window: int
) -> Plan:
    """Plans ``crossings`` ((row, prev, curr) a request) with numpy over all groups."""
    c = np.asarray(crossings, dtype=np.int64).reshape(-1, 3)
    rows, prevs, currs = c[:, 0], c[:, 1], c[:, 2]
    k = len(rows)
    req_ids = runner.input_batch.req_ids
    seeded = runner._mamba_offset_seeded
    owner = np.fromiter(
        (req_ids[r] not in seeded for r in rows.tolist()), dtype=bool, count=k
    )
    v = _views(runner)
    plan = v.plan
    ng = len(plan)
    if ng == 0:
        return Plan(_EMPTY, _EMPTY, _EMPTY, [])
    # Columns gathered per group: prev (k), curr (k), then prev + t for t < window (k x
    # window), the last clamped into the row and masked below.
    cols = prevs[:, None] + np.arange(window, dtype=np.int64)
    gathered = None
    widths = v.width
    top = max(int(currs.max()), int(prevs.max()))
    if top >= int(widths.min()):
        raise IndexError(
            f"seed-copy column {top} past a block table of width "
            f"{int(widths.min())}: {crossings}"
        )
    idx = None
    for i in range(ng):
        width = int(widths[i])
        if idx is None or not v.same_width:
            idx = np.concatenate(
                [
                    rows * width + prevs,
                    rows * width + currs,
                    (rows[:, None] * width + np.minimum(cols, width - 1)).reshape(-1),
                ]
            )
        flat_i = v.flat[i]
        assert flat_i is not None
        if gathered is None:
            gathered = np.empty((ng, len(idx)), dtype=flat_i.dtype)
        np.take(flat_i, idx, out=gathered[i])
    assert gathered is not None
    g64 = gathered.astype(np.int64)
    src = g64[:, :k]
    dst = g64[:, k : 2 * k]
    valid = (src != dst) & (src != 0) & (dst != 0)
    if not valid.any():
        return Plan(_EMPTY, _EMPTY, _EMPTY, [])
    ckpt = g64[:, 2 * k :].reshape(ng, k, window)
    ckpt[cols[None, :, :] >= widths[:, None, None]] = 0
    is_log = v.is_log[:, None]
    # Window-log groups name checkpoint 0 (the state block) in every column; the others
    # read their pre-crossing checkpoint blocks, the state block where a column is past
    # the row or on the null block.
    ckpt = np.where(is_log[:, :, None] | (ckpt == 0), src[:, :, None], ckpt)
    packed = np.empty((ng, k, 4 + window), dtype=np.int64)
    packed[:, :, 0] = src
    packed[:, :, 1] = owner[None, :]
    packed[:, :, 2] = 1
    packed[:, :, 3] = dst
    packed[:, :, 4:] = ckpt
    log_mask = valid & is_log & ~owner[None, :]
    dst_mask = valid & (~is_log | owner[None, :])
    spec = []
    if v.nkeys == 1:
        first = int(np.argmax(valid.any(axis=1)))
        spec.append((plan[first][1], packed[valid]))
    else:
        has = valid.any(axis=1)
        order: dict[int, int] = {}
        for i in np.flatnonzero(has).tolist():
            order.setdefault(int(v.kidx[i]), i)
        for key, first in order.items():
            m = valid & (v.kidx == key)[:, None]
            spec.append((plan[first][1], packed[m]))
    return Plan(src[log_mask], dst[log_mask], dst[dst_mask], spec)


def _padded(values: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(n, dtype=np.int64)
    out[: len(values)] = values
    return out


def _rows_shape(
    bucket: Callable[[int], int], num_rows: int, split: int
) -> tuple[int, int]:
    """`_spec_seed_copies`' (in_len, out_len) for ``num_rows`` packed rows."""
    out_len = bucket(num_rows * split)
    return (out_len + split - 1) // split, out_len


def host_calls(plan: Plan, window: int, split: int) -> list[_HostCall]:
    """Lists the collector tail's device calls of ``plan`` with host operands.

    In the collector's order and bucket shapes: ("migrate", (src, dst), None, None),
    ("seed", (dst,), None, None), then ("rows", (packed,), raws, out_len) per
    pool-buffer set.
    """
    bucket = _runner_module().TPUModelRunner._bucket_len
    calls: list[_HostCall] = []
    if len(plan.log_src):
        n = bucket(len(plan.log_src))
        calls.append(
            (
                "migrate",
                (_padded(plan.log_src, n), _padded(plan.log_dst, n)),
                None,
                None,
            )
        )
    if len(plan.spec_dsts):
        calls.append(
            (
                "seed",
                (_padded(plan.spec_dsts, bucket(len(plan.spec_dsts))),),
                None,
                None,
            )
        )
    for raws, rows in plan.spec:
        in_len, out_len = _rows_shape(bucket, len(rows), split)
        # Padding rows are [0, 1, 0, 0, 0...]: (0, 0) null-block self-copies.
        packed = np.zeros((in_len, 4 + window), dtype=np.int64)
        packed[:, 1] = 1
        packed[: len(rows)] = rows
        calls.append(("rows", (packed,), raws, out_len))
    return calls


def _stock_calls(
    runner: _RunnerLike, crossings: list[tuple[int, int, int]], window: int
) -> list[_HostCall]:
    """Runs the collector's loop and tail (speculative path) up to the host operands."""
    req_ids = runner.input_batch.req_ids
    log_gids = _log_gids(runner)
    per_raw_spec: dict[tuple[int, ...], tuple[_RawBuffers, list[list[int]]]] = {}
    spec_dsts: list[int] = []
    log_offset_pairs: list[tuple[int, int]] = []
    for gid, raws in runner._mamba_copy_plan:
        bt = runner.input_batch.block_table[gid].get_cpu_tensor()
        row_width = bt.shape[1]
        window_log = gid in log_gids
        pairs: list[tuple[int, int]] = []
        spec_rows: list[list[int]] = []
        for row, prev, curr in crossings:
            src = int(bt[row, prev])
            dst = int(bt[row, curr])
            if src == dst or src == 0 or dst == 0:
                continue
            pairs.append((src, dst))
            new_owner = req_ids[row] not in runner._mamba_offset_seeded
            if window_log:
                row_ckpts = [src] * window
                if new_owner:
                    spec_dsts.append(dst)
                else:
                    log_offset_pairs.append((src, dst))
                spec_rows.append([src, int(new_owner), 1, dst, *row_ckpts])
                continue
            row_ckpts = []
            for t in range(window):
                col = prev + t
                ckpt = int(bt[row, col]) if col < row_width else 0
                row_ckpts.append(ckpt if ckpt != 0 else src)
            spec_dsts.append(dst)
            spec_rows.append([src, int(new_owner), 1, dst, *row_ckpts])
        if not pairs:
            continue
        key = tuple(id(raw) for raw in raws)
        per_raw_spec.setdefault(key, (raws, []))[1].extend(spec_rows)
    calls: list[_HostCall] = []
    if log_offset_pairs:
        log_offset_pairs = runner._pad_to_bucket(log_offset_pairs, pad=(0, 0))
        src_t = torch.tensor([s for s, _ in log_offset_pairs], dtype=torch.long)
        dst_t = torch.tensor([d for _, d in log_offset_pairs], dtype=torch.long)
        calls.append(("migrate", (src_t.numpy(), dst_t.numpy()), None, None))
    if spec_dsts:
        dst_t = torch.tensor(runner._pad_to_bucket(spec_dsts), dtype=torch.long)
        calls.append(("seed", (dst_t.numpy(),), None, None))
    split = runner._pool_block_split
    pad = [0, 1, 0, 0] + [0] * window
    for raws, rows in per_raw_spec.values():
        in_len, out_len = _rows_shape(runner._bucket_len, len(rows), split)
        rows = rows + [pad] * (in_len - len(rows))
        packed = torch.tensor(rows, dtype=torch.long).numpy()
        calls.append(("rows", (packed,), raws, out_len))
    return calls


def calls_equal(a: list[_HostCall], b: list[_HostCall]) -> bool:
    """Compares call names, order, operand dtypes, shapes, values, pool buffers and
    output lengths."""
    if len(a) != len(b):
        return False
    for (na, xa, ra, la), (nb, xb, rb, lb) in zip(a, b):
        if na != nb or la != lb or len(xa) != len(xb):
            return False
        for p, q in zip(xa, xb):
            if p.dtype != q.dtype or p.shape != q.shape or not np.array_equal(p, q):
                return False
        if (ra is None) != (rb is None):
            return False
        if (
            ra is not None
            and rb is not None
            and (len(ra) != len(rb) or any(p is not q for p, q in zip(ra, rb)))
        ):
            return False
    return True


def describe_calls(calls: list[_HostCall]) -> str:
    return " ".join(
        f"{name}{[x.tolist() for x in ops]}" for name, ops, _raws, _n in calls
    )


def dispatch(runner: _RunnerLike, calls: list[_HostCall]) -> None:
    """Uploads each call's operands and makes the call, queueing the selected copies."""
    rm = _runner_module()
    offsets = runner.mamba_slot_read_offsets
    assert offsets is not None
    split = runner._pool_block_split
    for name, ops, raws, out_len in calls:
        dev = [rm.stage_h2d_upload(runner, torch.from_numpy(x)) for x in ops]
        if name == "migrate":
            # Writes only new checkpoint 0 blocks, so it runs before the seed and the
            # selection.
            rm._rollback_offsets_migrate(offsets, dev[0], dev[1])
        elif name == "seed":
            rm._rollback_offsets_seed(offsets, dev[0])
        else:
            fn = (
                rm._spec_seed_rows_compiled
                if dev[0].device.type == "tpu"
                else rm._spec_seed_rows_impl
            )
            src_t, dst_t = fn(offsets, dev[0], split, out_len)
            runner._pending_mamba_state_copies.append((raws, src_t, dst_t))


def _rank() -> int:
    rank = _S["rank"]
    if rank is None:
        try:
            from vllm.distributed import parallel_state

            rank = int(parallel_state.get_tensor_model_parallel_rank())
        except Exception:
            rank = -1
        _S["rank"] = rank
    return rank


def stage(runner: _RunnerLike, crossings: list[tuple[int, int, int]]) -> bool:
    """Stages the crossings' seed copies, or returns False off the checkpoint path."""
    window = runner._mamba_ckpt_window
    if runner.mamba_slot_read_offsets is None or window <= 1:
        return False
    st = _S
    t0 = time.perf_counter_ns()
    calls = host_calls(
        build(runner, crossings, window), window, runner._pool_block_split
    )
    t1 = time.perf_counter_ns()
    st["steps"] += 1
    st["crossings"] += len(crossings)
    st["build_ns"] += t1 - t0
    if not st["engaged"]:
        st["engaged"] = True
        logger.info(
            "q38 INBUILD engaged rank=%d: crossing seed plans from arrays (%d mamba "
            "groups, %d window-log, window %d, exact check every %s crossing steps)",
            _rank(),
            len(runner._mamba_copy_plan),
            len(_log_gids(runner)),
            window,
            CHECK or "no",
        )
    if CHECK and st["steps"] % CHECK == 0:
        t2 = time.perf_counter_ns()
        ref = _stock_calls(runner, crossings, window)
        st["stock_ns"] += time.perf_counter_ns() - t2
        st["checks"] += 1
        if not calls_equal(calls, ref):
            st["mismatches"] += 1
            if st["mismatch_logs"] < MAX_MISMATCH_LOGS:
                st["mismatch_logs"] += 1
                logger.error(
                    "q38 INBUILD MISMATCH rank=%d step=%d crossings=%s array calls: "
                    "%s | stock calls: %s",
                    _rank(),
                    st["steps"],
                    crossings,
                    describe_calls(calls),
                    describe_calls(ref),
                )
            calls = ref
    dispatch(runner, calls)
    if st["steps"] % LOG_EVERY == 0:
        logger.info(
            "q38 INBUILD rank=%d steps=%d crossings=%d build_us=%.1f stock_us=%.1f "
            "checks=%d mismatches=%d",
            _rank(),
            st["steps"],
            st["crossings"],
            st["build_ns"] / st["steps"] / 1e3,
            st["stock_ns"] / max(st["checks"], 1) / 1e3,
            st["checks"],
            st["mismatches"],
        )
    return True
