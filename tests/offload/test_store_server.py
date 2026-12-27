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
"""Out-of-process partition stores (O1, `offload/store_server.py`): real
store-server processes, each running a `RaidenOffloadingManager` on the fake
Raiden store, driven through `RemoteRaidenManager` behind the unchanged
`PartitionedRaidenManager` / `PartitionedStagedScheduler`. Every result must
be byte-equal (canonical repr of the normalized results) to the same script on in-process
managers. CPU only."""

import contextlib
import json
import os
import time
from dataclasses import asdict
from unittest.mock import patch

import pytest
from vllm.v1.kv_offload.base import LookupResult, ScheduleEndContext

from tests.offload import store_server_fakes as fakes
from tests.offload import test_raiden_partitioned as tp
from tests.offload.test_raiden_store_offload import (
    _ctx,
    _key,
    sub_hashes,
)
from vllm_torchtpu.core.partitioned_block_pool import PartitionedBlockPool
from vllm_torchtpu.offload import raiden_staging as rs
from vllm_torchtpu.offload.partitioned_manager import (
    PartitionedRaidenManager,
    PartitionedStagedScheduler,
)
from vllm_torchtpu.offload.raiden_store import FinishedJob, RaidenLoadStoreSpec
from vllm_torchtpu.offload.store_server import (
    RemoteRaidenManager,
    StoreServerConfig,
    StoreServerError,
    start_store_servers,
)

FAKES = "tests.offload.store_server_fakes:"
CALLS = FAKES + "calls"
PARTS = 2
BPR = 8
F = 2  # sub-hashes per key


def _kwargs(name):
    return dict(
        name=name,
        registry=True,
        device_block_size_factor=F,
        num_blocks=16,
        world_size=1,
    )


def _configs(debug=True, **over):
    return [
        StoreServerConfig(
            name=f"p{p}",
            kwargs={**_kwargs(f"p{p}"), **over},
            attrs={"_poll_loads_with_remote": True},
            factory=fakes.FACTORY,
            debug=debug,
        )
        for p in range(PARTS)
    ]


class _Local:
    """In-process twin of a proxy's test controls."""

    def __init__(self, manager):
        self.m = manager

    def debug_call(self, path, *args, **kwargs):
        if ":" in path:
            from vllm_torchtpu.offload.store_server import _resolve

            return _resolve(path)(self.m, *args, **kwargs)
        obj = self.m
        for part in path.split("."):
            obj = getattr(obj, part)
        return obj(*args, **kwargs) if callable(obj) else obj


def _in_process():
    managers = []
    for p in range(PARTS):
        with patch.dict(os.environ, {"PYTHONHASHSEED": "0"}):
            m = fakes.fake_manager(**_kwargs(f"p{p}"))
        m._poll_loads_with_remote = True
        managers.append(m)
    return managers, [_Local(m) for m in managers]


def _remote():
    with patch.dict(os.environ, {"PYTHONHASHSEED": "0"}):
        proxies = start_store_servers(_configs(), timeout_s=300)
    return proxies, proxies


def _pm(managers):
    pm = PartitionedRaidenManager(managers, BPR)
    pool = PartitionedBlockPool(PARTS * BPR, True, 16, partitions=PARTS)
    pm.bind_pool(pool)
    return pm, pool


def _norm(x):
    """Results as plain data."""
    if isinstance(x, LookupResult):
        return ("LookupResult", x.name)
    if isinstance(x, FinishedJob):
        d = asdict(x)
        d["op"] = x.op.value
        return ("FinishedJob", sorted(d.items()))
    if isinstance(x, RaidenLoadStoreSpec):
        return ("Spec", list(x.keys), x.pinned, x.host_block_ids, x.remote_keys)
    if type(x).__name__ == "PrepareStoreOutput":
        return (
            "Prepare",
            list(x.keys_to_store),
            _norm(x.store_spec),
            list(x.evicted_keys),
        )
    if type(x).__name__ == "OffloadingEvent":
        return ("Event", list(x.keys), x.removed, x.medium.name)
    if isinstance(x, dict):
        return ("dict", sorted((_norm(k), _norm(v)) for k, v in x.items()))
    if isinstance(x, (set, frozenset)):
        return ("set", sorted(_norm(v) for v in x))
    if isinstance(x, (list, tuple)):
        return [_norm(v) for v in x]
    return x


def _canon(results) -> bytes:
    """Canonical bytes of normalized results (repr, not pickle: pickle's memo
    depends on object identity, which differs across processes)."""
    return repr(_norm(results)).encode()


def _script(pm, pool, ctl):
    """save on p0, load on p0, cross-partition REMOTE load on p1, eviction
    event, drain, stats, lifecycle; returns every result."""
    rec = []
    for rid, p in (("a", 0), ("b", 0), ("c", 1)):
        pool.owner[rid] = p
        pool.requests[p] += 1
        rec.append(pm.on_new_request(_ctx(rid)))
    keys = [_key(1), _key(2)]
    subs = [h for k in keys for h in sub_hashes(k, F)]
    # Prefix walk: miss (prefetched, then the per-key lookups).
    pm.prefetch_lookups("a", keys)
    rec.append([pm.lookup(k, _ctx("a")) for k in keys[:1]])
    # Save on p0.
    rec.append(pm.prepare_store(keys, _ctx("a")))
    rec.append(pm.lookup(keys[0], _ctx("a")))  # in flight: HIT_PENDING
    pm.submit_store_job(5, keys, [3, 4])
    rec.append(pm.has_pending_work())
    rec.append(pm.poll_finished_jobs())
    rec.append(pm.is_job_launched(5))
    ctl[0].debug_call("_store.complete_save", subs)
    rec.append(pm.poll_finished_jobs())
    rec.append(pm.has_pending_work())
    pm.complete_store(keys, _ctx("a"))
    # Load on p0 for b (prefetched walk: HIT, HIT).
    pm.prefetch_lookups("b", keys)
    rec.append([pm.lookup(k, _ctx("b")) for k in keys])
    rec.append(pm.lookup(_key(9), _ctx("b")))  # not prefetched: a direct call
    pm.touch(keys, _ctx("b"))
    spec = pm.prepare_load(keys, _ctx("b"))
    rec.append(spec)
    pm.submit_load_job(
        6, keys, [6, 7], "b", pinned=spec.pinned, host_block_ids=spec.host_block_ids
    )
    ctl[0].debug_call("_store.complete_load", subs)
    rec.append(pm.poll_finished_jobs())
    pm.complete_load(keys, _ctx("b"))
    # Owner-only: c (p1) misses locally; p0's copy is published in p1's
    # registry view, so c's lookup resolves REMOTE and reads it.
    ctl[1].debug_call(FAKES + "publish_remote", sub_hashes(keys[0], F), "fake-p0")
    pm.prefetch_lookups("c", keys)
    rec.append([pm.lookup(k, _ctx("c")) for k in keys])
    spec = pm.prepare_load(keys[:1], _ctx("c"))
    rec.append(spec)
    pm.submit_load_job(
        7,
        keys[:1],
        [BPR + 2],
        "c",
        pinned=spec.pinned,
        host_block_ids=spec.host_block_ids,
    )
    rec.append(pm.poll_finished_jobs())
    ctl[1].debug_call("_store.complete_remote_read", sub_hashes(keys[0], F))
    rec.append(pm.poll_finished_jobs())
    # Save on p1, then drain it.
    k3 = [_key(3)]
    rec.append(pm.prepare_store(k3, _ctx("c")))
    pm.submit_store_job(8, k3, [BPR + 5])
    ctl[1].debug_call("_store.complete_save", sub_hashes(k3[0], F))
    rec.append(pm.drain_jobs({8}))
    # Housekeeping and request-free calls.
    rec.append(pm.managers[0].count_resident_prefix(keys))
    rec.append(pm.managers[1].count_resident_prefix(keys))
    rec.append(pm.managers[0].keys_to_store(keys + k3))
    rec.append(pm.managers[1].refresh_resident(k3))
    rec.append(pm.managers[1].explain_missing(_key(4))[0])
    ctl[0].debug_call("_store.simulate_evict", sub_hashes(keys[1], F))
    rec.append(pm.take_events())
    stats = pm._stats
    rec.append(dict(stats))
    stats.clear()
    rec.append(dict(pm._stats))
    rec.append(pm.managers[0]._inflight_store_keys | set())
    pm.on_schedule_end(ScheduleEndContext(["a"], []))
    for rid in ("a", "b", "c"):
        pm.on_request_finished(_ctx(rid))
    rec.append(pm.has_pending_work())
    # Every store call each store saw, in order.
    rec.append([ctl[p].debug_call(CALLS) for p in range(PARTS)])
    return rec


@pytest.fixture
def remote():
    proxies, ctl = _remote()
    yield proxies, ctl
    for p in proxies:
        with contextlib.suppress(StoreServerError):
            p.shutdown()


def test_two_store_servers_match_in_process_byte_for_byte(remote):
    local_managers, local_ctl = _in_process()
    pm_l, pool_l = _pm(local_managers)
    ref = _script(pm_l, pool_l, local_ctl)
    proxies, ctl = remote
    assert all(p.is_alive() for p in proxies) and len({p.pid for p in proxies}) == 2
    pm_r, pool_r = _pm(proxies)
    got = _script(pm_r, pool_r, ctl)
    assert _canon(got) == _canon(ref)
    # The script exercised what it claims: a save, a local and a remote load.
    calls = got[-1]
    assert [c[0] for c in calls[0]].count("save") == 1
    assert "load" in [c[0] for c in calls[0]]
    assert "read_remote" in [c[0] for c in calls[1]]
    finished = [
        f for r in got if isinstance(r, list) for f in r if isinstance(f, FinishedJob)
    ]
    assert {(f.job_id, f.success) for f in finished} == {
        (5, True),
        (6, True),
        (7, True),
        (8, True),
    }


def test_staged_pipelined_step_matches_in_process(remote):
    """D's config: the partitioned staged scheduler starts every partition's
    poll before collecting any (store servers), with the same outputs."""

    def run(pm, pool, ctl):
        rec = []
        pool.owner["s"] = 1
        pool.requests[1] += 1
        pool.owner["L"] = 0
        pool.requests[0] += 1
        keys = [_key(1), _key(2)]
        pm.managers[1].prepare_store(keys, _ctx("s"))
        staged = PartitionedStagedScheduler(
            pm, lambda m: rs.StagedTransferScheduler(m, 4, PARTS)
        )
        staged.add_store_job(21, keys, [BPR + 1, BPR + 2])
        out = rs.StagedStepOutput()
        staged.flush(set(), out)
        staged.step(out)
        ((pid, (blocks, rows)),) = out.packs.items()
        rec.append((blocks, rows, dict(out.partitions)))
        staged.on_fenced({pid: PARTS})
        ctl[1].debug_call(
            "_store.complete_save", [h for k in keys for h in sub_hashes(k, F)]
        )
        out2 = rs.StagedStepOutput()
        staged.step(out2)
        rec.append(list(out2.finished_store_job_ids))
        # A load on partition 0 at the same time as nothing on 1.
        k = _key(3)
        ctl[0].debug_call(FAKES + "seed_host", sub_hashes(k, F))
        spec = pm.prepare_load([k], _ctx("L"))
        staged.add_load_job(22, [k], [4], "L", pinned=spec.pinned)
        out3 = rs.StagedStepOutput()
        staged.step(out3)
        ctl[0].debug_call("_store.complete_load", sub_hashes(k, F))
        out4 = rs.StagedStepOutput()
        staged.step(out4)
        rec.append(
            (
                {p: v for p, v in out4.unpacks.items()},
                dict(out4.partitions),
                dict(out4.finished_load_jobs),
            )
        )
        rec.append([ctl[p].debug_call(CALLS) for p in range(PARTS)])
        return rec

    local_managers, local_ctl = _in_process()
    ref = run(*_pm(local_managers), local_ctl)
    proxies, ctl = remote
    got = run(*_pm(proxies), ctl)
    assert _canon(got) == _canon(ref)
    assert got[1] == [21] and got[2][2] == {22: "L"}


def test_killed_server_is_an_engine_error(remote):
    proxies, ctl = remote
    pm, pool = _pm(proxies)
    pool.owner["a"] = 1
    pool.requests[1] += 1
    keys = [_key(1)]
    pm.prepare_store(keys, _ctx("a"))
    pm.submit_store_job(5, keys, [BPR + 1])
    assert pm.poll_finished_jobs() == []
    proxies[1].kill()
    with pytest.raises(StoreServerError, match=r"'p1'.*(died|closed|refused)"):
        pm.poll_finished_jobs()
    # The dead server stays an error (no silent fallback), also for one-way calls.
    with pytest.raises(StoreServerError):
        proxies[1].touch(keys, _ctx("a"))
    # The other server is unaffected.
    assert proxies[0].ping() == proxies[0].pid


def test_killed_idle_server_raises_without_waiting_for_the_sweep(remote):
    proxies, ctl = remote
    for p in proxies:
        p.sweep_polls = 0  # never sweep: only the liveness check can catch it
    pm, pool = _pm(proxies)
    # Both servers are idle: no job was ever sent, so a poll is skipped.
    assert pm.poll_finished_jobs() == []
    assert proxies[1].poll_rpcs == 0
    proxies[1].kill()
    with pytest.raises(StoreServerError, match=r"'p1'.*died"):
        pm.poll_finished_jobs()
    # No round trip happened: the liveness check is local (no RPC).
    assert proxies[1].poll_rpcs == 0
    assert proxies[0].ping() == proxies[0].pid


def test_server_errors_reach_the_engine(remote):
    proxies, _ = remote
    # A call that raises in the server raises the same type in the engine.
    with pytest.raises(NotImplementedError, match="not supported"):
        proxies[0].reset_cache()
    # A failed one-way call breaks the server: the next call fails.
    proxies[0]._send("no_such_call", ())
    with pytest.raises(StoreServerError, match="one-way no_such_call failed"):
        proxies[0].ping()
    # debug_call needs the debug flag (production servers refuse it).
    assert proxies[1].ping() == proxies[1].pid


def test_server_that_fails_to_start_fails_the_engine():
    with pytest.raises(StoreServerError, match="failed to start.*refused to start"):
        start_store_servers(_configs(fail=True), timeout_s=300)


def test_debug_call_refused_without_debug():
    (proxy,) = start_store_servers(_configs(debug=False)[:1], timeout_s=300)
    try:
        with pytest.raises(PermissionError):
            proxy.debug_call(CALLS)
    finally:
        proxy.shutdown()
    assert not proxy.is_alive()


def test_spec_starts_one_server_per_store_with_in_process_kwargs():
    """The store-server path builds the same managers as in-process: the
    same kwargs (ports, job names, worlds, namespaces, registry) and attrs."""
    spec = tp._partitioned_spec(draft=True)
    _, local_calls, _ = tp._manager_calls_and_worker(spec, tp_rank=0)
    spec2 = tp._partitioned_spec(draft=True)
    started = []

    def fake_start(configs, **_):
        started.extend(configs)
        return [object.__new__(RemoteRaidenManager) for _ in configs]

    with patch("vllm_torchtpu.offload.store_server.start_store_servers", fake_start):
        manager, calls, _ = tp._manager_calls_and_worker(spec2, tp_rank=0, servers=True)
    assert calls == []  # no in-process store
    assert [c.kwargs for c in started] == local_calls
    assert [c.name for c in started] == [c["raiden_job_name"] for c in local_calls]
    assert {tuple(c.attrs.items()) for c in started} == {
        (("_poll_loads_with_remote", True),)
    }
    assert len(manager.managers) == tp.P


def test_proxy_round_trip(remote):
    """Round-trip cost on CPU: one poll, all polls of a step started
    together, and a 256-key prefix walk prefetched vs per key."""
    proxies, _ = remote

    def pct(xs, q):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(q * len(xs)))]

    for _ in range(200):
        proxies[0].poll_finished_jobs()
    one = []
    for _ in range(3000):
        t = time.perf_counter()
        proxies[0].poll_finished_jobs()
        one.append((time.perf_counter() - t) * 1e6)
    pm, pool = _pm(proxies)
    both = []
    for _ in range(3000):
        t = time.perf_counter()
        pm.poll_finished_jobs()
        both.append((time.perf_counter() - t) * 1e6)
    pool.owner["w"] = 0
    keys = [_key(1000 + i) for i in range(256)]
    seed = [h for k in keys for h in sub_hashes(k, F)]
    proxies[0].debug_call(FAKES + "seed_host", seed)
    walk_per_key, walk_prefetch = [], []
    for _ in range(20):
        t = time.perf_counter()
        assert all(proxies[0].lookup(k, _ctx("w")) == LookupResult.HIT for k in keys)
        walk_per_key.append((time.perf_counter() - t) * 1e3)
        t = time.perf_counter()
        pm.prefetch_lookups("w", keys)
        assert all(pm.lookup(k, _ctx("w")) == LookupResult.HIT for k in keys)
        walk_prefetch.append((time.perf_counter() - t) * 1e3)
    result = {
        "poll_1_server_us": {"p50": pct(one, 0.5), "p99": pct(one, 0.99)},
        "poll_2_servers_begun_us": {"p50": pct(both, 0.5), "p99": pct(both, 0.99)},
        "walk_256_keys_per_key_ms": {"p50": pct(walk_per_key, 0.5)},
        "walk_256_keys_prefetched_ms": {"p50": pct(walk_prefetch, 0.5)},
    }
    print("O1 RTT", json.dumps(result))
    out = os.environ.get("O1_RTT_OUT")
    if out:
        with open(out, "w") as f:
            json.dump(result, f, indent=1)
    assert pct(one, 0.5) < 5000


MANY = 16


def _many_configs():
    return [
        StoreServerConfig(
            name=f"p{p}",
            kwargs={**_kwargs(f"p{p}")},
            attrs={"_poll_loads_with_remote": True},
            factory=fakes.FACTORY,
            debug=True,
        )
        for p in range(MANY)
    ]


def _many_pm(managers):
    pm = PartitionedRaidenManager(managers, BPR)
    pool = PartitionedBlockPool(MANY * BPR, True, 16, partitions=MANY)
    pm.bind_pool(pool)
    return pm, pool


def _busy_script(pm, pool, ctl, polls):
    """Save on owners 3 and 11 only; every step polls the whole manager.
    ``polls()`` returns the poll round trips so far (None in-process)."""
    rec, sent = [], []
    busy = (3, 11)
    for p in busy:
        rid = f"r{p}"
        pool.owner[rid] = p
        pool.requests[p] += 1
        pm.on_new_request(_ctx(rid))
        keys = [_key(100 + p), _key(200 + p)]
        rec.append(pm.prepare_store(keys, _ctx(rid)))
        pm.submit_store_job(p, keys, [p * BPR + 1, p * BPR + 2])
    for step in range(4):
        before = polls()
        rec.append(pm.poll_finished_jobs())
        after = polls()
        sent.append(None if before is None else after - before)
        if step == 1:
            for p in busy:
                hs = [
                    h for k in (_key(100 + p), _key(200 + p)) for h in sub_hashes(k, F)
                ]
                ctl[p].debug_call("_store.complete_save", hs)
    rec.append(pm.has_pending_work())
    rec.append([ctl[p].debug_call(CALLS) for p in busy])
    return rec, sent


@pytest.fixture
def many():
    with patch.dict(os.environ, {"PYTHONHASHSEED": "0"}):
        proxies = start_store_servers(_many_configs(), timeout_s=600)
    yield proxies
    for p in proxies:
        try:
            p.shutdown()
        except StoreServerError:
            pass


def test_idle_servers_are_not_polled_and_results_match(many):
    proxies = many
    for p in proxies:
        p.sweep_polls = 0
    managers = []
    for p in range(MANY):
        with patch.dict(os.environ, {"PYTHONHASHSEED": "0"}):
            m = fakes.fake_manager(**_kwargs(f"p{p}"))
        m._poll_loads_with_remote = True
        managers.append(m)
    ref, _ = _busy_script(
        *_many_pm(managers), [_Local(m) for m in managers], lambda: None
    )
    pm, pool = _many_pm(proxies)
    got, sent = _busy_script(
        pm, pool, proxies, lambda: sum(p.poll_rpcs for p in proxies)
    )
    assert _canon(got) == _canon(ref)
    # Steps 0-2: only the 2 busy servers are polled (the jobs land at step 2).
    # Step 3: nothing in flight anywhere, so no server is polled.
    assert sent == [2, 2, 2, 0]
    assert {p.name for p in proxies if p.poll_rpcs} == {"p3", "p11"}
    finished = [
        f for r in got if isinstance(r, list) for f in r if isinstance(f, FinishedJob)
    ]
    assert sorted((f.job_id, f.success) for f in finished) == [(3, True), (11, True)]


def test_idle_sweep_polls_every_k(many):
    proxies = many
    for p in proxies:
        p.sweep_polls = 4
        p._skipped_polls = 0  # aligned (servers are staggered by default)
    pm, _ = _many_pm(proxies)
    counts = []
    for _ in range(8):
        n = sum(p.poll_rpcs for p in proxies)
        assert pm.poll_finished_jobs() == []
        counts.append(sum(p.poll_rpcs for p in proxies) - n)
    # Every 4th poll of an idle server goes through (a full sweep).
    assert counts == [0, 0, 0, MANY, 0, 0, 0, MANY]


def test_step_poll_cost_16_servers(many):
    """Step poll with 16 servers: all polled (sweep every poll, as before)
    vs idle skip; idle and with 2 servers holding a job in flight."""
    proxies = many
    pm, pool = _many_pm(proxies)

    def pct(xs, q):
        xs = sorted(xs)
        return round(xs[min(len(xs) - 1, int(q * len(xs)))], 1)

    def measure(sweep):
        for p in proxies:
            p.sweep_polls = sweep
        for _ in range(100):
            pm.poll_finished_jobs()
        xs = []
        for _ in range(2000):
            t = time.perf_counter()
            pm.poll_finished_jobs()
            xs.append((time.perf_counter() - t) * 1e6)
        return {"p50": pct(xs, 0.5), "p99": pct(xs, 0.99)}

    result = {"idle_all_polled_us": measure(1), "idle_skip_us": measure(64)}
    for p in (3, 11):  # a save that never lands: in flight for the rest
        rid = f"r{p}"
        pool.owner[rid] = p
        pool.requests[p] += 1
        pm.prepare_store([_key(p)], _ctx(rid))
        pm.submit_store_job(p, [_key(p)], [p * BPR + 1])
    result["busy2_all_polled_us"] = measure(1)
    result["busy2_skip_us"] = measure(64)
    print("O1 16-server step poll", json.dumps(result))
    out = os.environ.get("O1_RTT16_OUT")
    if out:
        with open(out, "w") as f:
            json.dump(result, f, indent=1)
    assert result["idle_skip_us"]["p50"] < result["idle_all_polled_us"]["p50"]
