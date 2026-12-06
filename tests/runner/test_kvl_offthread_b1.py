# SPDX-License-Identifier: Apache-2.0
"""q38 r3 LANDOFF: repack plans from a planner process (VLLM_TPU_KVL_OFFTHREAD).

Run with Q38_FORM=b1 (the key exists only in _forms/b1); skipped otherwise.
A staged TP8 / DCP4 consumer rank on the served landing path (routed compact
staging, QWEN4_EXP_PD_FAST_ADMIT packed chunks, paired main KV, split
compressed keys, MTP draft owners, a GDN owner) gets planted reservations;
the planner process's plan must equal ``plan_repack``'s exactly.
"""

import contextlib
import os
import signal
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.models.vllm.qwen4_exp import pd_staging as st

pytestmark = pytest.mark.skipif(
    not hasattr(st.StagedConsumer, "plan_snapshot"),
    reason="needs Q38_FORM=b1 (r3 LANDOFF)",
)

from vllm_torchtpu.runner import kvl_inwait, kvl_offthread  # noqa: E402

_DRAFT = "mtp.layers.48.self_attn"
_TARGET = "model.layers.3.self_attn"
_TARGET2 = "model.layers.7.self_attn"
_GDN = "model.layers.0.linear_attn"
_N = 20000


def _consumer():
    c = object.__new__(st.StagedConsumer)
    c.rank = st.RankSlice(tp_size=8, tp_rank=1, num_kv_heads=2, main_dcp=4)
    c.ratio, c.dst_block, c.src_block, c._state_entry = 4, 512, 3200, 0
    c.route = st.pd_route.RouteGeometry(
        tp=8,
        dcp=4,
        dst_block=512,
        src_block=3200,
        ratio=4,
        ssm_rows_src=2048,
        conv_rows_src=256,
        ssm_rows_dst=256,
    )
    c.shared = None
    c._dst_owner = {_DRAFT: 0, _TARGET: 1, _DRAFT + ".raw_ring": 2, _GDN: 4}
    c._dst_compressed = {
        _DRAFT + ".compressed_k": (3, 64),
        _TARGET + ".compressed_k": (3, 0),
    }
    c._main_pairs = {_TARGET: (_TARGET, _TARGET2)}
    c._dcp_owners = {_TARGET + ".compressed_k"}
    c._gdn_names = [_GDN]
    names = list(c._dst_owner) + list(c._dst_compressed) + [_TARGET2]
    c._src_owner = {name: i for i, name in enumerate(names)}
    c.src_groups = [None] * len(names)
    c._zero_draft = {}
    c._repack_shape = (8192, 8192, 36)
    c._split_gdn = False
    c._null_rows = (256, 512)
    c._fast_admit = True
    c.draft_kv = True
    c.reservations, c.skips, c.tokens, c.draft_zero = {}, {}, {}, {}
    c.free = torch.ones(4096, dtype=torch.int8)
    return c


def _tables(base=0):
    return [
        list(range(1000 + base, 1100 + base)),
        list(range(2000 + base, 2100 + base)),
        [3000 + base],
        list(range(4000 + base, 4100 + base)),
        [5000 + base],
    ]


def _plant(c, uuid, page_base, skip=0, hit=0, tables_base=0):
    """A reservation as ``reserve`` leaves it, and its load metadata."""
    c.reservations[uuid] = {
        name: list(range(page_base, page_base + 400)) for name in c._src_owner
    }
    c.skips[uuid] = (skip, [skip // 3200] * len(c.src_groups))
    c.tokens[uuid] = _N
    if hit:
        c.draft_zero[uuid] = hit
    return SimpleNamespace(
        uuid=uuid, num_tokens=_N, group_block_ids=_tables(tables_base)
    )


def _inline(c, uuid, tables):
    plan = c.plan_repack(uuid, tables, _N)
    return plan, c.__dict__.get("last_draft_rows", st._ROWS_UNSET)


class _Worker:
    def __init__(self, staging, sharded=True):
        self._staging = staging
        self._sync_repack = True
        self.tp_rank = 1
        self._pending_repacks: dict = {}
        self._sharded = sharded

    def _stage3_sharded_consumer(self):
        return self._sharded


def _wait(cond, timeout=120.0):
    t0 = time.monotonic()
    while not cond():
        if time.monotonic() - t0 > timeout:
            raise AssertionError("timed out")
        time.sleep(0.01)


@pytest.fixture
def engaged(monkeypatch):
    monkeypatch.setattr(kvl_inwait, "ENABLED", True)
    monkeypatch.setattr(kvl_inwait, "OFFTHREAD", True)
    monkeypatch.setattr(kvl_inwait, "ACTIVE", False)
    monkeypatch.setattr(kvl_inwait, "install_mq_hook", lambda: None)
    monkeypatch.setattr(kvl_inwait, "_S", kvl_inwait._State())
    monkeypatch.setenv("QWEN4_EXP_PD_EARLY_POLL", "1")
    c = _consumer()
    w = _Worker(c)
    line = kvl_inwait.engage(w)
    assert "engaged=1" in line and "offthread=1" in line and "poll_defer=1" in line, (
        line
    )
    off = kvl_inwait._S.off
    assert off is not None and "planner=pid=" in line
    # A user over fs.pipe-user-pages-soft gets 2-page pipes; root in the pod does not.
    assert off.pipe_bytes > 0
    yield c, w, off
    off.close()


def _check_equal(off_planned, inline):
    plan, rows = inline
    assert kvl_offthread.same_plan(off_planned.plan, plan)
    assert off_planned.draft_rows == rows


def test_planner_plan_equals_the_inline_plan(engaged):
    c, w, off = engaged
    metas = [
        _plant(c, 11, 1),
        _plant(c, 12, 500, skip=4096),
        _plant(c, 13, 1000, skip=4096, hit=9600, tables_base=50),
    ]
    for m in metas:
        kvl_inwait.reserved(m)
    _wait(lambda: off.c["answered"] >= 3)
    assert off.ready and off.c["errors"] == 0
    for i, m in enumerate(metas):
        tables = [list(t) for t in m.group_block_ids]
        pending = (m.uuid, tables, _N)
        w._pending_repacks[f"r{i}"] = pending
        planned = kvl_inwait.take(f"r{i}", pending)
        assert planned is not None
        assert planned.zero_end == c.draft_zero_end(m.uuid, _N)
        _check_equal(planned, _inline(c, m.uuid, tables))
    assert off.c["used"] == 3 and off.c["verified"] == 3 and off.dead is None
    assert (
        len(c.plan_repack(11, _tables(), _N).chunks) == 2
    )  # two programs' worth of rows
    # The draft gap case zero-fills rows: the plan carries the counts the
    # inline plan reports.
    assert c.draft_zero_end(13, _N) == 9600


def _plant_take(c, uuid, page_base, skip=0):
    """A reservation as ``_take_pages`` leaves it: one take cut per owner, and
    the take kept for the planner."""
    owners = list(c._src_owner)
    counts = [300 + 10 * i for i in range(len(owners))]
    take = np.arange(page_base, page_base + sum(counts), dtype=np.int64)
    flat, pages, cursor = take.tolist(), {}, 0
    for name, count in zip(owners, counts):
        pages[name] = flat[cursor : cursor + count]
        cursor += count
    c.reservations[uuid] = pages
    c._last_take = (pages, owners, counts, take)
    c.skips[uuid] = (skip, [skip // 3200] * len(c.src_groups))
    c.tokens[uuid] = _N
    return SimpleNamespace(uuid=uuid, num_tokens=_N, group_block_ids=_tables())


def test_the_take_goes_as_one_array_and_plans_as_the_lists_do(engaged, monkeypatch):
    from vllm_torchtpu.runner import host_phases

    c, w, off = engaged
    spans = []
    monkeypatch.setattr(host_phases, "_hook", lambda n, a, b: spans.append((n, b - a)))
    sent = []
    orig_dumps = kvl_offthread.pickle.dumps

    def dumps(msg, *args, **kwargs):
        if isinstance(msg, tuple) and msg and msg[0] == "plan":
            sent.append(msg[3])
        return orig_dumps(msg, *args, **kwargs)

    monkeypatch.setattr(kvl_offthread.pickle, "dumps", dumps)
    metas = []
    for uuid, base, skip in ((21, 1, 0), (22, 100, 4096)):
        metas.append(_plant_take(c, uuid, base, skip=skip))
        kvl_inwait.reserved(metas[-1])
        assert "_last_take" not in c.__dict__  # consumed by the hand-off
    stale = _plant_take(c, 23, 200)
    c._last_take = (dict(c.reservations[23]), *c._last_take[1:])  # not these pages
    kvl_inwait.reserved(stale)
    _wait(lambda: off.c["answered"] >= 3)
    assert off.c["errors"] == 0
    # The first take names its owners, the second leans on them, the stale
    # stash falls back to the lists.
    assert sent[0][0] == "take" and sent[0][1] == list(c._src_owner)
    assert sent[1][0] == "take" and sent[1][1] is None
    assert isinstance(sent[2], dict)
    assert isinstance(sent[0][3], np.ndarray)
    for i, m in enumerate([*metas, stale]):
        tables = [list(t) for t in m.group_block_ids]
        pending = (m.uuid, tables, _N)
        w._pending_repacks[f"t{i}"] = pending
        planned = kvl_inwait.take(f"t{i}", pending)
        assert planned is not None
        _check_equal(planned, _inline(c, m.uuid, tables))
    names = [n for n, _ in spans]
    assert names.count("kvl_send") == 3 and all(d >= 0 for _, d in spans)


def test_a_restore_keeps_a_plan_made_before_it_and_drops_rolled_back_ones(engaged):
    from vllm_torchtpu.models.vllm.qwen4_exp.pd_connector import (
        Qwen4ExpRaidenWorker as QW,
    )

    c, w, off = engaged
    a = _plant(c, 21, 1)
    kvl_inwait.reserved(a)
    saved = QW._stage3_admission_snapshot(w)
    b = _plant(c, 22, 500)  # reserved after the snapshot: rolled back below
    kvl_inwait.reserved(b)
    QW._stage3_admission_restore(w, saved)
    assert 21 in c.reservations and 22 not in c.reservations
    b2 = _plant(c, 22, 900, skip=4096)  # re-reserved on other pages
    kvl_inwait.reserved(b2)
    # An older reservation put back by a restore after a re-reserve: the newer
    # plan must not be used for it.
    d1 = _plant(c, 23, 1300)
    kvl_inwait.reserved(d1)
    saved_d = QW._stage3_admission_snapshot(w)
    c.reservations.pop(23)
    d2 = _plant(c, 23, 1700)
    kvl_inwait.reserved(d2)
    QW._stage3_admission_restore(w, saved_d)
    _wait(lambda: off.c["answered"] >= 5)
    pa = (21, [list(t) for t in a.group_block_ids], _N)
    planned = off.take(pa)
    assert planned is not None
    _check_equal(planned, _inline(c, 21, pa[1]))
    pb = (22, [list(t) for t in b2.group_block_ids], _N)
    planned = off.take(pb)
    assert planned is not None
    _check_equal(planned, _inline(c, 22, pb[1]))
    assert c.skips[22][0] == 4096
    pd = (23, [list(t) for t in d1.group_block_ids], _N)
    assert off.take(pd) is None  # job made for d2's pages; d1's are back
    assert off.c["stale"] == 1


def test_a_cancel_drops_the_plan_and_changed_tables_plan_inline(engaged):
    c, w, off = engaged
    e = _plant(c, 31, 1)
    kvl_inwait.reserved(e)
    f = _plant(c, 32, 500)
    kvl_inwait.reserved(f)
    _wait(lambda: off.c["answered"] >= 2)
    c.release(31)  # cancelled before landing
    off.sweep()
    assert 31 not in off.jobs and 31 not in off.results
    assert off.take((31, _tables(), _N)) is None and off.c["nojob"] == 1
    # Tables that differ from the snapshot's: inline.
    assert off.take((32, _tables(7), _N)) is None and off.c["stale"] == 1


def test_landed_load_with_a_job_skips_the_inwait_queue(engaged):
    c, w, off = engaged
    m = _plant(c, 41, 1)
    kvl_inwait.reserved(m)
    w._pending_repacks["r41"] = (41, _tables(), _N)
    kvl_inwait.enqueue("r41")
    assert not kvl_inwait._S.queue
    w._pending_repacks["r42"] = (42, _tables(), _N)  # reserved before engage: no job
    kvl_inwait.enqueue("r42")
    assert list(kvl_inwait._S.queue) == ["r42"]


def test_prioritize_leaves_planner_held_loads_out_of_the_inwait_queue(engaged):
    c, w, off = engaged
    kvl_inwait.reserved(_plant(c, 81, 1))
    w._pending_repacks["r81"] = (81, _tables(), _N)
    w._pending_repacks["r82"] = (82, _tables(), _N)  # reserved before engage: no job
    kvl_inwait.prioritize(["r81", "r82"])
    assert list(kvl_inwait._S.queue) == ["r82"]


def test_a_stale_reservation_is_refused_by_identity(engaged):
    c, w, off = engaged
    m = _plant(c, 91, 1)
    kvl_inwait.reserved(m)
    _wait(lambda: off.c["answered"] >= 1)
    _plant(c, 91, 1)  # the same pages in a new reservation (released and re-reserved)
    assert off.take((91, _tables(), _N)) is None and off.c["stale"] == 1


def test_poll_defer_is_bounded_by_four_steps(engaged):
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        TPURaidenConnectorWorker,
    )
    from vllm_torchtpu.models.vllm.qwen4_exp.pd_connector import (
        Qwen4ExpRaidenWorker as QW,
    )

    polls = []
    base = TPURaidenConnectorWorker._poll_finished
    TPURaidenConnectorWorker._poll_finished = lambda self, engine: polls.append(engine)
    try:
        worker = object.__new__(QW)
        worker._stage3_sharded_consumer = lambda: True
        pattern = []
        for step in range(12):
            kvl_inwait.step()
            kvl_inwait.poll_point(copy_landed=True)
            n = len(polls)
            QW._poll_finished(worker, step)
            pattern.append(len(polls) > n)
        # Four deferred polls at most, then a poll whatever the copy's state.
        assert pattern == [False] * 4 + [True] + [False] * 4 + [True] + [False] * 2
        kvl_inwait.step()
        kvl_inwait.poll_point(copy_landed=False)  # a step with wait polls
        QW._poll_finished(worker, "w")
        assert polls[-1] == "w"
        kvl_inwait.step()
        kvl_inwait.poll_point(copy_landed=True)
        kvl_inwait.step()  # a point not followed by a poll is dropped at the next step
        QW._poll_finished(worker, "x")
        assert polls[-1] == "x"
        # Not a sharded consumer: the poll holds the outcome drain, never skipped.
        worker._stage3_sharded_consumer = lambda: False
        kvl_inwait.step()
        kvl_inwait.poll_point(copy_landed=True)
        QW._poll_finished(worker, "y")
        assert polls[-1] == "y"
    finally:
        TPURaidenConnectorWorker._poll_finished = base
    d = kvl_inwait._S.defer.c
    assert d["cap_hits"] == 2


def _bounded(fn, limit=1.0):
    t0 = time.monotonic()
    out = fn()
    assert time.monotonic() - t0 < limit
    return out


def test_a_dead_planner_falls_back_inline_without_blocking(engaged, caplog):
    c, w, off = engaged
    m = _plant(c, 51, 1)
    kvl_inwait.reserved(m)
    _wait(lambda: off.c["answered"] >= 1)
    off.proc.kill()
    _wait(lambda: off.dead is not None, 30)
    m2 = _plant(c, 52, 500)
    _bounded(lambda: kvl_inwait.reserved(m2))
    p = (51, [list(t) for t in m.group_block_ids], _N)
    w._pending_repacks["r51"] = p
    assert _bounded(lambda: kvl_inwait.take("r51", p)) is None  # inline
    with caplog.at_level("WARNING"):
        off.sweep()
    assert "planner down" in caplog.text
    w._pending_repacks["r52"] = (52, _tables(), _N)
    kvl_inwait.enqueue("r52")
    assert list(kvl_inwait._S.queue) == ["r52"]  # back to the in-wait units


def test_a_stuck_planner_is_declared_dead(engaged, monkeypatch):
    c, w, off = engaged
    _wait(lambda: off.ready)
    os.kill(off.proc.pid, signal.SIGSTOP)
    try:
        monkeypatch.setattr(kvl_offthread, "STUCK_S", 0.5)
        for i in range(
            40
        ):  # more than the pipe holds: the sender blocks, not the caller
            _bounded(lambda i=i: kvl_inwait.reserved(_plant(c, 100 + i, 1 + i)), 0.5)
        time.sleep(0.6)
        off.sweep()
        assert off.dead is not None and "unanswered" in off.dead
        p = (100, _tables(), _N)
        assert _bounded(lambda: off.take(p)) is None
    finally:
        with contextlib.suppress(OSError):
            os.kill(off.proc.pid, signal.SIGCONT)


def test_the_planner_process_loads_no_tpu_runtime(engaged):
    c, w, off = engaged
    kvl_inwait.reserved(_plant(c, 61, 1))
    _wait(lambda: off.c["answered"] >= 1)
    with open(f"/proc/{off.proc.pid}/maps") as f:
        maps = f.read()
    assert "libtpu" not in maps and "torch_tpu" not in maps and "_jax" not in maps
    assert "route" not in off.left_out and "rank" not in off.left_out


def test_offthread_without_inwait_is_refused(monkeypatch):
    monkeypatch.setattr(kvl_inwait, "ENABLED", False)
    monkeypatch.setattr(kvl_inwait, "OFFTHREAD", True)
    monkeypatch.setattr(kvl_inwait, "_S", kvl_inwait._State())
    with pytest.raises(ValueError, match="VLLM_TPU_KVL_INWAIT"):
        kvl_inwait.engage(_Worker(_consumer()))


def test_same_plan_sees_one_changed_row():
    c = _consumer()
    _plant(c, 71, 1)
    tables = _tables()
    a = c.plan_snapshot(c.reservations[71], *c.skips[71], 0, tables, _N)
    b = c.plan_snapshot(c.reservations[71], *c.skips[71], 0, tables, _N)
    assert kvl_offthread.same_plan(a, b)
    host, shapes = b.plan.chunks[0]
    host = host.copy()
    host[5] += 1
    b.plan.chunks[0] = (host, shapes)
    assert not kvl_offthread.same_plan(a, b)
    assert isinstance(a.plan.chunks[0][0], np.ndarray)
