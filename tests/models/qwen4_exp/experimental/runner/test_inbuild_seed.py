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
"""VLLM_TPU_INBUILD (models/qwen4_exp/experimental/runner/inbuild_seed.py): the
array-built GDN seed-copy plan against Qwen38Runner's collector.

A decode run over planted events (admission of a new owner, finish with row and block
recycling, page edges that append a block to every mamba group, GDN block-edge crossings
of one or several requests, a PLE row shorter than the checkpoint window, null and
repeated blocks) is driven twice, switch off and switch on with the exact check on every
crossing step, at pool block splits 1 and 2. Every step must stage the same uploads
(values, dtypes, shapes, call order, count), the same pending copies, the same columns
and the same read offsets; the check
must count every crossing step and no mismatch. A planted wrong plan must be caught and
the stock plan dispatched in its place. CPU only: the device calls run their eager
implementations.
"""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.models.qwen4_exp.experimental.runner import inbuild_seed
from vllm_torchtpu.models.qwen4_exp.experimental.runner import runner as runner_mod
from vllm_torchtpu.models.qwen4_exp.experimental.runner.runner import Qwen38Runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

STRIDE = 16  # mamba state block size (tokens per column)
WINDOW = 4  # 1 + 3 drafts
NUM_LOG = 6  # window-log GDN groups
MAX_REQS = 12
COLS = 12
NUM_BLOCKS = 4096
SCHED = 4  # tokens scheduled per decode request (1 + drafts)


class _Run:
    """Holds one fake runner; two instances fed the same script stay identical."""

    def __init__(self, split=1):
        self.pool = torch.zeros((NUM_BLOCKS, 2), dtype=torch.float32)
        groups = NUM_LOG + 1  # the last group is the PLE short conv (no window log)
        self.tables = [
            torch.zeros((MAX_REQS, COLS), dtype=torch.int32) for _ in range(groups)
        ]
        block_table = [SimpleNamespace(get_cpu_tensor=lambda: None)] + [
            SimpleNamespace(get_cpu_tensor=lambda t=t: t) for t in self.tables
        ]
        self.req_ids = [None] * MAX_REQS
        self.computed = np.zeros(MAX_REQS, dtype=np.int64)
        self.ns = SimpleNamespace(
            requests={},
            # Every group lives on the one pool, each with its own raws list (as the
            # copy plan builds them).
            _mamba_copy_plan=[(gid + 1, [self.pool]) for gid in range(groups)],
            scheduler_config=SimpleNamespace(async_scheduling=False),
            speculative_config=None,
            _pre_async_results=None,
            _mamba_state_pos={},
            _mamba_offset_seeded=set(),
            _mamba_state_block_size=STRIDE,
            _pool_block_split=split,
            bm_pool_layout=None,
            _mamba_ckpt_window=WINDOW,
            _mamba_window_log_gids=frozenset(range(1, NUM_LOG + 1)),
            cache_config=SimpleNamespace(block_size=STRIDE),
            block_size=STRIDE,
            device="cpu",
            mamba_slot_read_offsets=torch.arange(NUM_BLOCKS, dtype=torch.int32)
            % WINDOW,
            _pending_mamba_state_copies=[],
            _registered_h2d_sources=set(),
            _unfenced_h2d_sources=[],
            input_batch=SimpleNamespace(
                req_ids=self.req_ids,
                num_computed_tokens_cpu=self.computed,
                block_table=block_table,
            ),
        )
        self.ns._bucket_len = TPUModelRunner._bucket_len
        self.ns._pad_to_bucket = TPUModelRunner._pad_to_bucket
        self.ns._spec_seed_copies = Qwen38Runner._spec_seed_copies.__get__(self.ns)
        self.ns._mamba_column_stride = TPUModelRunner._mamba_column_stride.__get__(
            self.ns
        )

    # --- events -------------------------------------------------------------

    def admit(self, row, req_id, computed, blocks):
        """Admits a request at `row` with its columns per group from `blocks[g]`."""
        self.req_ids[row] = req_id
        self.computed[row] = computed
        self.ns.requests[req_id] = object()
        for g, t in enumerate(self.tables):
            t[row].zero_()
            t[row, : len(blocks[g])] = torch.tensor(blocks[g], dtype=torch.int32)

    def finish(self, row):
        """Finishes the request at `row`; the last live row moves into its slot."""
        req_id = self.req_ids[row]
        del self.ns.requests[req_id]
        self.ns._mamba_offset_seeded.discard(req_id)
        last = max(r for r, rid in enumerate(self.req_ids) if rid is not None)
        if last != row:
            self.req_ids[row] = self.req_ids[last]
            self.computed[row] = self.computed[last]
            for t in self.tables:
                t[row] = t[last]
        self.req_ids[last] = None
        self.computed[last] = 0
        for t in self.tables:
            t[last].zero_()

    def page_edge(self, row, col, blocks):
        """Appends a block at the request's column `col` in every group."""
        for g, t in enumerate(self.tables):
            t[row, col] = blocks[g]

    def seed_offsets(self):
        """Marks every live request's read offset seeded, as the reset does."""
        for r in self.req_ids:
            if r is not None:
                self.ns._mamba_offset_seeded.add(r)


def _record(monkeypatch):
    calls = []
    mig, seed, rows = (
        runner_mod._rollback_offsets_migrate,
        runner_mod._rollback_offsets_seed,
        runner_mod._spec_seed_rows_impl,
    )

    def r_mig(o, s, d):
        calls.append(("migrate", s.clone(), d.clone()))
        return mig(o, s, d)

    def r_seed(o, d):
        calls.append(("seed", d.clone()))
        return seed(o, d)

    def r_rows(o, p, split, out_len):
        calls.append(("rows", p.clone(), out_len))
        return rows(o, p, split, out_len)

    monkeypatch.setattr(runner_mod, "_rollback_offsets_migrate", r_mig)
    monkeypatch.setattr(runner_mod, "_rollback_offsets_seed", r_seed)
    monkeypatch.setattr(runner_mod, "_spec_seed_rows_impl", r_rows)
    return calls


def _same_tensor(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


def _same_arg(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and _same_tensor(a, b)
    return a == b


def _same_calls(a, b):
    return len(a) == len(b) and all(
        x[0] == y[0]
        and len(x) == len(y)
        and all(_same_arg(p, q) for p, q in zip(x[1:], y[1:]))
        for x, y in zip(a, b)
    )


def _same_pending(a, b):
    return len(a) == len(b) and all(
        ra == rb and _same_tensor(sa, sb) and _same_tensor(da, db)
        for (ra, sa, da), (rb, sb, db) in zip(a, b)
    )


def _script(seed=0, steps=160):
    """Per step: the events in order (finish / admit / edge, rows as the packed
    batch has them) and the accepted
    token counts per row."""
    rnd = random.Random(seed)
    next_block = [100]
    n_req = [0]
    live = []  # per row: {"id", "pos", "cols"}

    def fresh():
        next_block[0] += 1
        return next_block[0]

    def admit(events, pos):
        n_req[0] += 1
        cols = pos // STRIDE + 2
        blocks = [[fresh() for _ in range(cols)] for _ in range(NUM_LOG + 1)]
        if rnd.random() < 0.3:
            blocks[NUM_LOG][1] = 0  # a null checkpoint column in the PLE row
        if rnd.random() < 0.3:
            # repeated block in two groups: a crossing into that column is skipped there
            # (src == dst)
            for g in (0, NUM_LOG):
                blocks[g][cols - 1] = blocks[g][cols - 2]
        events.append(("admit", (len(live), f"r{n_req[0]}", pos, blocks)))
        live.append({"id": f"r{n_req[0]}", "pos": pos, "cols": cols})

    script = []
    events = []
    for _ in range(8):
        admit(events, 3 * STRIDE + rnd.randrange(STRIDE))
    script.append((events, None))
    for _ in range(steps):
        events = []
        for row in reversed(range(len(live))):
            full = live[row]["pos"] + 3 * SCHED >= (COLS - 1) * STRIDE
            if full or (rnd.random() < 0.04 and len(live) > 4):
                events.append(("finish", (row,)))
                last = len(live) - 1
                if row != last:
                    live[row] = live[last]
                live.pop()
        if len(live) < MAX_REQS and rnd.random() < 0.15:
            # lands right before a column edge, so the new owner crosses in its first
            # step
            admit(events, rnd.randrange(1, 6) * STRIDE - rnd.randrange(1, 3))
        accepted = {}
        for row, r in enumerate(live):
            # the column one past this step's last token, allocated ahead as the
            # scheduler's lookahead does (now and then left unallocated, so a crossing
            # lands on the null block)
            need = (r["pos"] + SCHED - 1) // STRIDE + 1
            if need >= r["cols"] and need < COLS and rnd.random() > 0.05:
                events.append(
                    ("edge", (row, need, [fresh() for _ in range(NUM_LOG + 1)]))
                )
                r["cols"] = need + 1
            n = rnd.randint(1, SCHED)
            accepted[row] = n
            r["pos"] += n
        script.append((events, accepted))
    return script


def _drive(run, script, record):
    """Runs the script; returns per step the calls, pending copies, columns, offsets."""
    trace = []
    for events, accepted in script:
        for ev, args in events:
            if ev == "admit":
                run.admit(*args)
            elif ev == "finish":
                run.finish(*args)
            elif ev == "edge":
                run.page_edge(*args)
        if accepted is None:
            run.seed_offsets()
            continue
        record.clear()
        run.ns._pending_mamba_state_copies = []
        run.ns._unfenced_h2d_sources = []
        live = [r for r in run.req_ids if r is not None]
        assert run.req_ids[: len(live)] == live  # packed
        sched = SimpleNamespace(num_scheduled_tokens={r: SCHED for r in live})
        Qwen38Runner._collect_mamba_state_seed_copies(run.ns, sched, 0, len(live))
        run.seed_offsets()
        for row, n in accepted.items():
            run.computed[row] += n
        trace.append(
            (
                list(record),
                # pool buffers named by role, so two runs compare
                [
                    (
                        tuple("pool" if x is run.pool else id(x) for x in raws),
                        src_t,
                        dst_t,
                    )
                    for raws, src_t, dst_t in run.ns._pending_mamba_state_copies
                ],
                dict(run.ns._mamba_state_pos),
                run.ns.mamba_slot_read_offsets.clone(),
                [
                    (h.dtype, tuple(h.shape), h.tolist())
                    for h, _cb in run.ns._unfenced_h2d_sources
                ],
            )
        )
    return trace


@pytest.fixture
def stats():
    saved = dict(inbuild_seed._S)
    inbuild_seed._S.update(
        steps=0,
        crossings=0,
        build_ns=0,
        stock_ns=0,
        checks=0,
        mismatches=0,
        mismatch_logs=0,
    )
    yield inbuild_seed._S
    inbuild_seed._S.clear()
    inbuild_seed._S.update(saved)


@pytest.mark.parametrize("split", [1, 2])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_planted_events_stage_the_stock_plan(monkeypatch, stats, seed, split):
    record = _record(monkeypatch)
    script = _script(seed)
    monkeypatch.setattr(inbuild_seed, "ENABLED", False)
    off = _drive(_Run(split), script, record)
    monkeypatch.setattr(inbuild_seed, "ENABLED", True)
    monkeypatch.setattr(inbuild_seed, "CHECK", 1)
    on = _drive(_Run(split), script, record)
    assert len(off) == len(on)
    crossing_steps = 0
    multi = 0
    new_owner_steps = 0
    for (ca, pa, sa, oa, ua), (cb, pb, sb, ob, ub) in zip(off, on):
        assert _same_calls(ca, cb)
        assert _same_pending(pa, pb)
        assert sa == sb
        assert torch.equal(oa, ob)
        assert ua == ub
        if ca:
            crossing_steps += 1
            rows_call = [c for c in ca if c[0] == "rows"][0][1]
            real = int((rows_call[:, 2] != 0).sum())
            multi += real > NUM_LOG + 1
            new_owner_steps += int(
                (rows_call[:, 1] == 1).logical_and(rows_call[:, 2] != 0).any()
            )
    # The script must exercise the cases it plants.
    assert crossing_steps >= 20
    assert multi >= 3  # steps where several requests cross
    assert new_owner_steps >= 1  # a newly admitted owner crossing in its first step
    # The switch-on run planned every step that staged a seed with arrays and checked
    # each one exactly.
    assert stats["checks"] == stats["steps"]
    assert stats["steps"] >= crossing_steps
    assert stats["mismatches"] == 0


def test_check_catches_a_wrong_plan_and_dispatches_the_stock_one(monkeypatch, stats):
    record = _record(monkeypatch)
    script = _script(3, steps=60)
    monkeypatch.setattr(inbuild_seed, "ENABLED", False)
    off = _drive(_Run(), script, record)
    real_build = inbuild_seed.build
    planted = {"n": 0}

    def wrong_build(runner, crossings, window):
        plan = real_build(runner, crossings, window)
        if planted["n"] == 0 and plan.spec:
            planted["n"] += 1
            rows = plan.spec[0][1].copy()
            rows[0, 3] += 1  # one destination block off by one
            plan.spec[0] = (plan.spec[0][0], rows)
        return plan

    monkeypatch.setattr(inbuild_seed, "build", wrong_build)
    monkeypatch.setattr(inbuild_seed, "ENABLED", True)
    monkeypatch.setattr(inbuild_seed, "CHECK", 1)
    on = _drive(_Run(), script, record)
    assert planted["n"] == 1
    assert stats["mismatches"] == 1
    for (ca, pa, sa, oa, ua), (cb, pb, sb, ob, ub) in zip(off, on):
        assert _same_calls(ca, cb)
        assert _same_pending(pa, pb)
        assert torch.equal(oa, ob)
        assert ua == ub


def test_unchecked_wrong_plan_would_differ(monkeypatch, stats):
    """Shows the planted error reaches the staged rows when nothing checks it."""
    record = _record(monkeypatch)
    script = _script(3, steps=60)
    monkeypatch.setattr(inbuild_seed, "ENABLED", False)
    off = _drive(_Run(), script, record)
    real_build = inbuild_seed.build
    planted = {"n": 0}

    def wrong_build(runner, crossings, window):
        plan = real_build(runner, crossings, window)
        if planted["n"] == 0 and plan.spec:
            planted["n"] += 1
            rows = plan.spec[0][1].copy()
            rows[0, 3] += 1
            plan.spec[0] = (plan.spec[0][0], rows)
        return plan

    monkeypatch.setattr(inbuild_seed, "build", wrong_build)
    monkeypatch.setattr(inbuild_seed, "ENABLED", True)
    monkeypatch.setattr(inbuild_seed, "CHECK", 0)
    on = _drive(_Run(), script, record)
    assert not all(_same_calls(a[0], b[0]) for a, b in zip(off, on))


def test_off_speculative_path_keeps_the_collector(monkeypatch, stats):
    """Declines without read offsets or at window 1, leaving the collector's path."""
    run = _Run()
    run.ns.mamba_slot_read_offsets = None
    assert inbuild_seed.stage(run.ns, [(0, 1, 2)]) is False
    run.ns.mamba_slot_read_offsets = torch.zeros(8, dtype=torch.int32)
    run.ns._mamba_ckpt_window = 1
    assert inbuild_seed.stage(run.ns, [(0, 1, 2)]) is False
    assert stats["steps"] == 0


def test_install_refuses_a_changed_collector(monkeypatch):
    monkeypatch.setattr(inbuild_seed, "ENABLED", True)
    inbuild_seed.install()  # the source this copy was written against
    monkeypatch.setattr(inbuild_seed, "COLLECTOR_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="VLLM_TPU_INBUILD"):
        inbuild_seed.install()
    monkeypatch.setattr(inbuild_seed, "ENABLED", False)
    inbuild_seed.install()  # off: nothing is checked


def test_keys_registered_default_off_compile_ignored(monkeypatch):
    for key in ("VLLM_TPU_INBUILD", "VLLM_TPU_INBUILD_CHECK"):
        monkeypatch.delenv(key, raising=False)
    assert envs.environment_variables["VLLM_TPU_INBUILD"]() is False
    assert envs.environment_variables["VLLM_TPU_INBUILD_CHECK"]() == 0
    for key in ("VLLM_TPU_INBUILD", "VLLM_TPU_INBUILD_CHECK"):
        assert key in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    off = tpu_compiler._tpu_compile_env_factors()
    monkeypatch.setenv("VLLM_TPU_INBUILD", "1")
    monkeypatch.setenv("VLLM_TPU_INBUILD_CHECK", "50")
    assert tpu_compiler._tpu_compile_env_factors() == off
