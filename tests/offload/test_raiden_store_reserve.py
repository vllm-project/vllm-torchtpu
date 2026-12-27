# SPDX-License-Identifier: Apache-2.0
"""`staging_store_reserve_rows`: staging rows loads leave free for stores."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tests.offload.test_raiden_staging import (
    FakeKVCacheStore,
    _key,
    _seeded_load,
    _step,
    make_manager,
)
from vllm_torchtpu.offload import raiden_staging as rs


def _sched(rows, **kw):
    store = FakeKVCacheStore()
    manager = make_manager(store, device_block_size_factor=1, num_blocks=64)
    return store, manager, rs.StagedTransferScheduler(manager, rows, 2, **kw)


def _land_all(store, staged, seen):
    """Complete every load not seen yet and retire its unpack on all ranks."""
    loads = store.calls_named("load")
    for call in loads[seen:]:
        store.complete_load(call.args[0])
    out = _step(staged)
    staged.on_unpacked(dict.fromkeys(out.unpacks, 2))
    return len(loads), out


def test_parse_and_validate():
    key = rs.STORE_RESERVE_ROWS_KEY
    assert key == "staging_store_reserve_rows"
    assert rs.parse_store_reserve_rows({}) == 0
    assert rs.parse_store_reserve_rows({key: ""}) == 0
    assert rs.parse_store_reserve_rows({key: "8"}) == 8
    assert rs.parse_store_reserve_rows({key: 64}) == 64
    for bad in (True, -1, "x", 1.5, "1.5", float("nan"), float("inf")):
        with pytest.raises(ValueError):
            rs.parse_store_reserve_rows({key: bad})
    rs.validate_store_reserve_rows(0, 0)
    rs.validate_store_reserve_rows(127, 128)
    with pytest.raises(ValueError, match="needs staging_blocks"):
        rs.validate_store_reserve_rows(4, 0)
    for too_many in (128, 129):
        with pytest.raises(ValueError, match="loads need at least one row"):
            rs.validate_store_reserve_rows(too_many, 128)
    with pytest.raises(ValueError):
        _sched(4, store_reserve_rows=4)


def test_off_is_unchanged():
    _, _, default = _sched(8)
    _, _, off = _sched(8, store_reserve_rows=0)
    assert (off.max_part_rows, off.store_reserve) == (default.max_part_rows, 0)
    store, manager, staged = _sched(8, store_reserve_rows=0)
    keys = [_key(i) for i in range(8)]
    _seeded_load(store, manager, keys)
    staged.add_load_job(1, keys, list(range(30, 38)), "r")
    _step(staged)
    # Loads take every row, as before.
    assert [len(c.args[1]) for c in store.calls_named("load")] == [4, 4]
    assert staged.rows.num_free == 0
    assert staged.stats["load_reserve_held"] == 0


def test_loads_leave_reserve_free_stores_still_get_rows():
    store, manager, staged = _sched(8, store_reserve_rows=2)
    assert (staged.max_part_rows, staged.store_reserve) == (4, 2)
    keys = [_key(i) for i in range(8)]
    _seeded_load(store, manager, keys)
    staged.add_load_job(1, keys, list(range(30, 38)), "r")  # parts of 4
    _step(staged)
    # The second part would leave 0 < 2 free rows: it waits.
    assert len(store.calls_named("load")) == 1
    assert staged.rows.num_free == 4
    assert staged.stats["load_reserve_held"] >= 1
    # A store may use every free row, the reserve included.
    skeys = [_key(100 + i) for i in range(4)]
    manager.prepare_store(skeys, SimpleNamespace(req_id="u"))
    out = rs.StagedStepOutput()
    assert staged.add_urgent_store_job(9, skeys, [60, 61, 62, 63], out)
    assert staged.rows.num_free == 0
    # The store's save finishes and returns its rows.
    ((pid, _),) = out.urgent_packs.items()
    staged.on_fenced({pid: 2})
    (save,) = store.calls_named("save")
    store.complete_save(save.args[0])
    _step(staged)
    assert staged.rows.num_free == 4
    # The first load lands; the second launches, still leaving the reserve.
    _land_all(store, staged, 0)
    _step(staged)
    assert len(store.calls_named("load")) == 2
    assert staged.rows.num_free == 4
    _land_all(store, staged, 1)
    _step(staged)
    assert staged.rows.num_free == 8
    assert not staged.has_pending_work()


def _rescue_case(reserve):
    """Loads queued for every row, a store queued behind them, then the
    store's source block is reallocated (TPU_RAIDEN_STAGED_RESCUE flush)."""
    store, manager, staged = _sched(4, store_reserve_rows=reserve)
    manager.prepare_store([_key(100)], SimpleNamespace(req_id="w"))
    staged.add_store_job(5, [_key(100)], [40])
    keys = [_key(i) for i in range(4)]
    _seeded_load(store, manager, keys)
    staged.add_load_job(6, keys, [50, 51, 52, 53], "r")  # parts of 2
    first = _step(staged)
    assert first.packs == {}  # loads first: the store waits
    out = rs.StagedStepOutput()
    staged.flush({5}, out, reallocated={40})
    return staged, out


def test_rescue_finds_rows_only_with_reserve():
    staged, out = _rescue_case(0)
    assert staged.rows.num_free == 0
    assert out.urgent_packs == {}
    assert staged.stats["store_cancelled_queued_parts"] == 1
    staged, out = _rescue_case(1)
    assert len(out.urgent_packs) == 1
    assert staged.stats["store_rescued_urgent_parts"] == 1
    assert staged.stats["store_cancelled_queued_parts"] == 0


@pytest.mark.parametrize("rows,reserve", [(4, 3), (8, 6), (8, 7), (5, 3)])
def test_large_load_does_not_deadlock(rows, reserve):
    store, manager, staged = _sched(rows, store_reserve_rows=reserve)
    # Parts are capped so one always fits an idle pool with the reserve.
    assert staged.max_part_rows <= rows - reserve
    assert staged.store_reserve == reserve
    n = 2 * rows
    keys = [_key(i) for i in range(n)]
    _seeded_load(store, manager, keys)
    staged.add_load_job(1, keys, list(range(n)), "r")
    seen, finished = 0, {}
    for _ in range(4 * n):
        seen, out = _land_all(store, staged, seen)
        finished.update(out.finished_load_jobs)
        assert staged.rows.num_free >= reserve
        if 1 in finished:
            break
    assert finished == {1: "r"}
    assert sum(len(c.args[1]) for c in store.calls_named("load")) == n
    assert not staged.has_pending_work()


def test_stats_line_counts_reserve_holds():
    now = [0.0]
    store, manager, staged = _sched(
        8, store_reserve_rows=2, log_interval_s=60.0, clock=lambda: now[0]
    )
    keys = [_key(i) for i in range(8)]
    _seeded_load(store, manager, keys)
    staged.add_load_job(1, keys, list(range(30, 38)), "r")
    _step(staged)
    held = staged.stats["load_reserve_held"]
    assert held >= 1
    now[0] = 61.0
    with patch.object(rs.logger, "info") as info:
        assert staged.maybe_log()
    msg = info.call_args_list[0].args[0] % info.call_args_list[0].args[1:]
    assert f"loads held by store reserve {held} (reserve 2 rows)" in msg
    # Off: the line is unchanged.
    store, manager, off = _sched(8, log_interval_s=60.0, clock=lambda: now[0])
    _seeded_load(store, manager, keys)
    off.add_load_job(1, keys, list(range(30, 38)), "r")
    _step(off)
    now[0] = 122.0
    with patch.object(rs.logger, "info") as info:
        assert off.maybe_log()
    msg = info.call_args_list[0].args[0] % info.call_args_list[0].args[1:]
    assert msg.endswith("0/8 staging rows free")
