# SPDX-License-Identifier: Apache-2.0
"""Builds a GDN crossing step's seed-copy plan from arrays (VLLM_TPU_INBUILD).

q38 ix-r3 INBUILD (lead ruling 93 L414, ruling 98 L443). When a request's state column
advances, ``TPUModelRunner._collect_mamba_state_seed_copies`` walks every mamba group
(36 GDN window-log groups and the PLE group on Qwen3.8-Flash, 59 KV cache groups in all)
and, inside each, every crossing: block ids are read one tensor scalar at a time into
Python lists that ``torch.tensor`` then converts. On the H110 leg (j-89ebf626, 500-1380
s, last rank) a crossing step spends 1.58 ms more in that phase than other steps, and
crossings fall on 51.5 % of the steps where the device waited for the last rank against
25.1 % of the others (q38flash-ix r3/inbuild/data/split_89ebf626.md). At that geometry
the collector's host part is 0.80 ms for one crossing and 1.12 ms for two on a CPU
replay (r3/inbuild/tools/bench_seed2.py).

With the switch on, the crossings the collector detects are planned with numpy over
views of the groups' host block tables: one gather of the source and destination columns
per group for all crossings, and the packed seed rows, the read-offset migrate pairs and
the seed destinations as arrays in the collector's order (group-major, crossing-minor).
The uploads (dtypes, bucket lengths), the compiled calls and their order are the
collector's, so no device program changes. Only the speculative-checkpoint path (read
offsets present, window > 1) is taken here; the collector keeps every other
configuration.

``VLLM_TPU_INBUILD_CHECK=N`` (0 = off): on every N-th crossing step the collector's own
per-group loop and tail (``_stock_calls``) build their host operands too, and the two
call lists are compared exactly (call names and order, operand dtypes, shapes and
values, pool buffers); a mismatch is logged with both lists and the stock list is
dispatched. The check's host time is charged to its own ``host_phases`` mark,
``inbuild_check``. ``install`` refuses (RuntimeError) a collector whose source differs
from the one ``_stock_calls`` and ``host_calls`` transcribe.

Lines, per rank: ``q38 INBUILD engaged ...`` at the first crossing step, and every
LOG_EVERY crossing steps ``q38 INBUILD rank=.. steps=.. crossings=.. build_us=..
stock_us=.. checks=.. mismatches=..`` (build_us: mean host us of the array plan and its
operands; stock_us: mean host us of the stock loop and tail on checked steps).

Host only: both keys are in the compile-key ignore set; default off.
"""

from __future__ import annotations

import hashlib
import inspect
import time
from typing import Any

import numpy as np
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import host_phases

logger = init_logger(__name__)

ENABLED = envs.VLLM_TPU_INBUILD
CHECK = envs.VLLM_TPU_INBUILD_CHECK
# At a 17.7 ms step with crossings on about a third of the steps: a line every ~100 s.
LOG_EVERY = 2000
MAX_MISMATCH_LOGS = 20
# sha256 of the normalized sources (blank lines dropped, lines right-stripped) of
# TPUModelRunner._collect_mamba_state_seed_copies, _spec_seed_copies and _pad_to_bucket,
# as ``_stock_calls`` and ``host_calls`` transcribe them (b1 form at c1e1a6f5ef plus the
# INBUILD hook).
COLLECTOR_SHA256 = "5e0085b3f6e70881e6bbe46ec9fade27dd9998113692e8daab18771c524397ab"

_S: dict[str, Any] = {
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
_TR: list[Any] = []


def _runner_module():
    if not _TR:
        from vllm_torchtpu.runner import tpu_runner

        _TR.append(tpu_runner)
    return _TR[0]


def source_sha256(*fns) -> str:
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
    cls = _runner_module().TPUModelRunner
    return source_sha256(
        cls._collect_mamba_state_seed_copies, cls._spec_seed_copies, cls._pad_to_bucket
    )


def install() -> None:
    """Checks the collector's source against COLLECTOR_SHA256 when the switch is on."""
    if not ENABLED:
        return
    got = collector_sha256()
    if got != COLLECTOR_SHA256:
        raise RuntimeError(
            "VLLM_TPU_INBUILD: TPUModelRunner._collect_mamba_state_seed_copies (or "
            "_spec_seed_copies / _pad_to_bucket) differs from the source "
            f"runner/inbuild_seed.py transcribes (sha256 {got}, expected "
            f"{COLLECTOR_SHA256}); unset VLLM_TPU_INBUILD or bring inbuild_seed.py up "
            "to date"
        )


class Plan:
    """Holds a crossing step's migrate pairs, seed destinations and packed seed rows."""

    __slots__ = ("log_src", "log_dst", "spec_dsts", "spec")

    def __init__(self, log_src, log_dst, spec_dsts, spec):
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

    def __init__(self, plan, log_gids):
        self.plan = plan
        self.log_gids = log_gids
        n = len(plan)
        self.tensors: list[Any] = [None] * n
        self.flat: list[Any] = [None] * n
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

    def refresh(self, tables) -> None:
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


def _views(runner) -> _Views:
    plan = runner._mamba_copy_plan
    log_gids = runner._mamba_window_log_gids
    if not _VIEWS or _VIEWS[0].plan is not plan or _VIEWS[0].log_gids is not log_gids:
        _VIEWS[:] = [_Views(plan, log_gids)]
    v = _VIEWS[0]
    v.refresh(runner.input_batch.block_table)
    return v


def build(runner, crossings: list[tuple[int, int, int]], window: int) -> Plan:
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
    for i in range(ng):
        width = int(widths[i])
        if i == 0 or not v.same_width:
            idx = np.concatenate(
                [
                    rows * width + prevs,
                    rows * width + currs,
                    (rows[:, None] * width + np.minimum(cols, width - 1)).reshape(-1),
                ]
            )
        if gathered is None:
            gathered = np.empty((ng, len(idx)), dtype=v.flat[i].dtype)
        np.take(v.flat[i], idx, out=gathered[i])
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


def host_calls(
    plan: Plan, window: int
) -> list[tuple[str, tuple[np.ndarray, ...], Any]]:
    """Lists the collector tail's device calls of ``plan`` with host operands.

    In the collector's order and bucket shapes: ("migrate", (src, dst), None),
    ("seed", (dst,), None), then ("rows", (packed,), raws) per pool-buffer set.
    """
    bucket = _runner_module().TPUModelRunner._bucket_len
    calls: list[tuple[str, tuple[np.ndarray, ...], Any]] = []
    if len(plan.log_src):
        n = bucket(len(plan.log_src))
        calls.append(
            ("migrate", (_padded(plan.log_src, n), _padded(plan.log_dst, n)), None)
        )
    if len(plan.spec_dsts):
        calls.append(
            ("seed", (_padded(plan.spec_dsts, bucket(len(plan.spec_dsts))),), None)
        )
    for raws, rows in plan.spec:
        # Bucket padding rows are [0, 1, 0, 0, 0...]: (0, 0) null-block self-copies.
        packed = np.zeros((bucket(len(rows)), 4 + window), dtype=np.int64)
        packed[:, 1] = 1
        packed[: len(rows)] = rows
        calls.append(("rows", (packed,), raws))
    return calls


def _stock_calls(runner, crossings: list[tuple[int, int, int]], window: int) -> list:
    """Runs the collector's loop and tail (speculative path) up to the host operands."""
    req_ids = runner.input_batch.req_ids
    log_gids = runner._mamba_window_log_gids
    per_raw_spec: dict[tuple[int, ...], tuple[list, list[list[int]]]] = {}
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
    calls: list[tuple[str, tuple[np.ndarray, ...], Any]] = []
    if log_offset_pairs:
        log_offset_pairs = runner._pad_to_bucket(log_offset_pairs, pad=(0, 0))
        src_t = torch.tensor([s for s, _ in log_offset_pairs], dtype=torch.long)
        dst_t = torch.tensor([d for _, d in log_offset_pairs], dtype=torch.long)
        calls.append(("migrate", (src_t.numpy(), dst_t.numpy()), None))
    if spec_dsts:
        calls.append(
            (
                "seed",
                (
                    torch.tensor(
                        runner._pad_to_bucket(spec_dsts), dtype=torch.long
                    ).numpy(),
                ),
                None,
            )
        )
    for raws, rows in per_raw_spec.values():
        rows = runner._pad_to_bucket(rows, pad=[0, 1, 0, 0] + [0] * window)
        calls.append(("rows", (torch.tensor(rows, dtype=torch.long).numpy(),), raws))
    return calls


def calls_equal(a: list, b: list) -> bool:
    """Compares call names, order, operand dtypes, shapes, values and pool buffers."""
    if len(a) != len(b):
        return False
    for (na, xa, ra), (nb, xb, rb) in zip(a, b):
        if na != nb or len(xa) != len(xb):
            return False
        for p, q in zip(xa, xb):
            if p.dtype != q.dtype or p.shape != q.shape or not np.array_equal(p, q):
                return False
        if (ra is None) != (rb is None):
            return False
        if ra is not None and (
            len(ra) != len(rb) or any(p is not q for p, q in zip(ra, rb))
        ):
            return False
    return True


def describe_calls(calls: list) -> str:
    return " ".join(f"{name}{[x.tolist() for x in ops]}" for name, ops, _raws in calls)


def dispatch(runner, calls: list) -> None:
    """Uploads each call's operands and makes the call, queueing the selected copies."""
    tr = _runner_module()
    device = runner.device
    offsets = runner.mamba_slot_read_offsets
    assert offsets is not None
    for name, ops, raws in calls:
        dev = [torch.from_numpy(x).to(device, non_blocking=True) for x in ops]
        if name == "migrate":
            # Writes only new checkpoint 0 blocks, so it runs before the seed and the
            # selection.
            tr._rollback_offsets_migrate(offsets, dev[0], dev[1])
        elif name == "seed":
            tr._rollback_offsets_seed(offsets, dev[0])
        else:
            fn = (
                tr._spec_seed_rows_compiled
                if dev[0].device.type == "tpu"
                else tr._spec_seed_rows_impl
            )
            src_t, dst_t = fn(offsets, dev[0], runner._pool_block_split)
            runner._pending_mamba_state_copies.append((raws, src_t, dst_t))


def _rank() -> int:
    if _S["rank"] is None:
        try:
            from vllm.distributed import parallel_state

            _S["rank"] = int(parallel_state.get_tensor_model_parallel_rank())
        except Exception:
            _S["rank"] = -1
    return _S["rank"]


def stage(runner, crossings: list[tuple[int, int, int]]) -> bool:
    """Stages the crossings' seed copies, or returns False off the checkpoint path."""
    window = runner._mamba_ckpt_window
    if runner.mamba_slot_read_offsets is None or window <= 1:
        return False
    st = _S
    t0 = time.perf_counter_ns()
    calls = host_calls(build(runner, crossings, window), window)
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
            len(runner._mamba_window_log_gids),
            window,
            CHECK or "no",
        )
    if CHECK and st["steps"] % CHECK == 0:
        # The check's own host time goes to the inbuild_check phase, not to
        # prepare_inputs.
        host_phases.mark("prepare_inputs")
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
        host_phases.mark("inbuild_check")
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
