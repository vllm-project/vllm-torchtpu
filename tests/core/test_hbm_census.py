# SPDX-License-Identifier: Apache-2.0
"""Block-pool census and host memory census (b1 form; logging only).

The block census puts every ID of a real vLLM BlockPool in exactly one class (held by a running, loading,
finished-awaiting-transfer or waiting request, a pinned checkpoint, an arrival pin, unknown reference, parked,
free, cached attention / checkpoint / superseded checkpoint). The eviction record counts evictions by cause.
The control allocates on two identical pools, one with the census installed, and gets the same IDs and the
same cached set. The host census parses smaps text and runs once against this process.
"""

from __future__ import annotations

import os
import re
from types import SimpleNamespace

import pytest

if os.environ.get("Q38_FORM", "") != "b1":
    pytest.skip("b1 form test: run with Q38_FORM=b1", allow_module_level=True)

from vllm.v1.core.block_pool import BlockPool  # noqa: E402
from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue, make_block_hash_with_group_id  # noqa: E402
from vllm.v1.core.sched.scheduler import Scheduler  # noqa: E402
from vllm.v1.core.single_type_kv_cache_manager import MambaManager  # noqa: E402
from vllm.v1.request import RequestStatus  # noqa: E402

from vllm_torchtpu.core import hbm_census  # noqa: E402
from vllm_torchtpu.core import mamba_checkpoint_retention as mcr  # noqa: E402
from vllm_torchtpu.offload import raiden_connector, victim  # noqa: E402
from vllm_torchtpu.runner import host_census  # noqa: E402

ATTN, STATE = 0, 1


def _pool(n: int = 24) -> BlockPool:
    return BlockPool(n, enable_caching=True, hash_block_size=3200)


def _hash(tag: str, group: int):
    return make_block_hash_with_group_id(tag.encode().ljust(32, b"\0"), group)


def _cache(pool: BlockPool, block, tag: str, group: int) -> None:
    h = _hash(tag, group)
    block._block_hash = h
    pool.cached_block_hash_to_block.insert(h, block)


def _hold(pool: BlockPool, block) -> None:
    pool.free_block_queue.remove(block)
    block.ref_cnt = 1


def _managers(pool: BlockPool):
    attn = SimpleNamespace(req_to_blocks={}, block_pool=pool, kv_cache_spec=SimpleNamespace(block_size=3200))
    state = object.__new__(MambaManager)
    state.req_to_blocks = {}
    state.block_pool = pool
    state.kv_cache_spec = SimpleNamespace(block_size=3200)
    return attn, state


@pytest.fixture(autouse=True)
def _clean():
    mcr._superseded.clear()
    yield
    mcr._superseded.clear()
    raiden_connector._VASYNC = None


def _counts(line: str) -> dict[str, int]:
    pool_part = "pool=" + line.split(" pool=", 1)[1].split(" held_hashed[", 1)[0] + " "
    return {k: int(v) for k, v in re.findall(r"(?<![\w.])([a-z_]+(?:\.[a-z_]+)?)=(\d+)(?= )", pool_part)}


def test_every_id_is_in_exactly_one_class():
    pool = _pool()
    b = pool.blocks
    attn, state = _managers(pool)
    run = SimpleNamespace(request_id="run", status=RequestStatus.RUNNING)
    fin = SimpleNamespace(request_id="fin", status=RequestStatus.FINISHED_LENGTH_CAPPED)
    load = SimpleNamespace(request_id="load", status=RequestStatus.WAITING_FOR_REMOTE_KVS)
    for i in (1, 2, 3, 4, 5, 6, 7, 8):
        _hold(pool, b[i])
    attn.req_to_blocks["run"] = [b[1], b[2]]
    state.req_to_blocks["run"] = [pool.null_block, b[3]]
    attn.req_to_blocks["fin"] = [b[4]]
    attn.req_to_blocks["load"] = [b[5]]
    state.__dict__["_tpu_pinned_checkpoints"] = {"run": [b[6]]}
    sched = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=[attn, state])),
        running=[run],
        requests={"run": run, "fin": fin, "load": load},
    )
    sched.__dict__["_tpu_arrival_touch"] = SimpleNamespace(pins={"w": SimpleNamespace(groups=[[b[7]], []])})
    # b[8]: referenced, no holder.
    _cache(pool, b[9], "a9", ATTN)
    _cache(pool, b[10], "c10", STATE)
    _cache(pool, b[11], "c11", STATE)
    mcr._superseded[b[11].block_hash] = None
    pool.free_block_queue.remove(b[12])
    raiden_connector._VASYNC = SimpleNamespace(parked={7: SimpleNamespace(blocks=[b[12]])})

    census = hbm_census.Census(1.0)
    for blk in (b[9], b[10], b[11]):
        census.freed_at[blk.block_id] = 100.0
    line = hbm_census.census_line(sched, census, now=130.0)
    c = _counts(line)
    assert c["running.attn"] == 2 and c["running.state"] == 1
    assert c["pd_held.attn"] == 1 and c["loading.attn"] == 1
    assert c["ckpt_pinned.state"] == 1 and c["touch_pin.attn"] == 1 and c["ref_other.other"] == 1
    assert c["cached.attn"] == 1 and c["cached.ckpt"] == 1 and c["cached.ckpt_super"] == 1
    assert c["parked"] == 1
    ids = c["ids"]
    classes = sum(v for k, v in c.items() if k not in ("pool", "ids", "free_queue", "head_age_s"))
    assert ids == pool.num_gpu_blocks - 1 == classes
    assert c["free"] == ids - 12
    assert "reqs[loading=1 pd_held=1 running=1 touch_pins=1]" in line
    assert "age.attn[p10=30 p50=30 p90=30 max=30" in line


def test_evictions_by_cause_and_age_and_allocation_unchanged(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_HBM_CENSUS_S", "5")
    saved = {
        (BlockPool, "_maybe_evict_cached_block"): BlockPool.__dict__["_maybe_evict_cached_block"],
        (BlockPool, "get_new_blocks"): BlockPool.__dict__["get_new_blocks"],
        (Scheduler, "schedule"): Scheduler.__dict__["schedule"],
    }
    for name in ("append", "append_n", "prepend_n"):
        if name in FreeKVCacheBlockQueue.__dict__:
            saved[(FreeKVCacheBlockQueue, name)] = FreeKVCacheBlockQueue.__dict__[name]

    def scenario(pool):
        # Cache and free all 6 blocks (3 attention, 2 checkpoints, 1 superseded), then allocate 6:
        # every one is evicted.
        got = pool.get_new_blocks(6)
        for i, blk in enumerate(got):
            group = ATTN if i < 3 else STATE
            _cache(pool, blk, f"t{i}", group)
        mcr._superseded[got[5].block_hash] = None
        pool.free_blocks(got)
        return [blk.block_id for blk in pool.get_new_blocks(6)]

    control = scenario(_pool(7))
    tap = victim.VictimTap()
    try:
        victim.patch_block_pool_victims()
        victim.activate(tap)
        hbm_census._CENSUS = None
        hbm_census.patch_hbm_census()
        census = hbm_census.active()
        assert census is not None
        census.group_kind = {ATTN: "attn", STATE: "state"}
        mcr._superseded.clear()
        pool = _pool(7)
        assert scenario(pool) == control
        evicted = census.take_evictions()
        assert "alloc.attn=3(" in evicted and "alloc.ckpt=2(" in evicted and "alloc.ckpt_super=1(" in evicted
        assert len(tap.take()) == 6
    finally:
        victim.deactivate(tap)
        hbm_census._CENSUS = None
        for (cls, name), fn in saved.items():
            setattr(cls, name, fn)
        for name in ("_q38_victim_patch",):
            if name in BlockPool.__dict__:
                delattr(BlockPool, name)
        if "_q38_victim_stamp" in FreeKVCacheBlockQueue.__dict__:
            delattr(FreeKVCacheBlockQueue, "_q38_victim_stamp")


def test_census_knob_off_installs_nothing(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_HBM_CENSUS_S", raising=False)
    before = Scheduler.__dict__["schedule"]
    hbm_census._CENSUS = None
    hbm_census.patch_hbm_census()
    assert Scheduler.__dict__["schedule"] is before and hbm_census.active() is None


SMAPS = """\
55d0c0000000-55d0c4000000 rw-p 00000000 00:00 0                          [heap]
Rss:               65536 kB
Pss:               65536 kB
Anonymous:         65536 kB
7f0000000000-7f0000100000 rw-p 00000000 00:00 0
Rss:                1024 kB
Pss:                1024 kB
Anonymous:          1024 kB
7f1000000000-7f1040000000 rw-s 00000000 00:05 1234                       /dev/shm/raiden_tier.42
Rss:              524288 kB
Pss:              262144 kB
Anonymous:             0 kB
7f2000000000-7f2000200000 r-xp 00000000 08:01 99                         /usr/lib/libtpu.so
Rss:                2048 kB
Pss:                1024 kB
Anonymous:             0 kB
VmFlags: rd ex mr mw me
"""


def test_smaps_groups():
    groups = host_census.parse_smaps(SMAPS.splitlines(keepends=True))
    assert groups["[heap]"][:4] == [65536, 65536, 65536, 1]
    assert groups["[anon1M]"][0] == 1024
    assert groups["/dev/shm/raiden_tier"][:2] == [524288, 262144]
    assert groups["lib:libtpu.so"][0] == 2048
    assert host_census.map_group("", 2 << 20) == "[anon>=1G]"


def test_host_census_once_reads_this_process(monkeypatch):
    lines = []
    monkeypatch.setattr(host_census, "logger", SimpleNamespace(info=lambda fmt, *a: lines.append(fmt % a)))
    host_census.census_once(6, 3, True)
    text = "\n".join(lines)
    assert "HOST census n=6" in text and "Rss_mb=" in text and "gc_frozen=" in text
    assert "HOST census maps n=6" in text and "HOST census node (MiB)" in text and "MemTotal=" in text


def _summary(*storages):
    return {"storages": [dict(bounded=b, num_slots=n, free_slots=f) for b, n, f in storages]}


def test_staging_window_takes_the_tightest_storage():
    w = host_census.StagingWindow()
    assert not w.add(_summary((False, 0, 0)))
    for free in (2688, 1500, 0, 900):
        assert w.add(_summary((True, 2688, free), (True, 5376, 5000), (False, 0, 0)))
    line = w.line(3)
    assert "slots=2688 storages=2 samples=4" in line
    assert "used_max=2688" in line and "min_free=0 zero_free=1" in line and "used_p50=1788" in line


def test_staging_loop_logs_per_period_and_stops_without_staging(monkeypatch):
    lines = []
    monkeypatch.setattr(host_census, "logger", SimpleNamespace(info=lambda fmt, *a: lines.append(fmt % a)))
    frees = iter([100, 50, 0, 70])

    class Impl:
        def pool_staging_summary_native(self):
            free = next(frees, None)
            return _summary((True, 200, free)) if free is not None else _summary((False, 0, 0))

    monkeypatch.setattr(host_census, "_staging_impl", lambda: Impl())
    host_census._staging_loop(0.0, 0.0)
    staged = [line for line in lines if line.startswith("HOST census staging n=")]
    assert len(staged) == 4 and "used_max=200" in staged[2] and "zero_free=1" in staged[2]
    assert "no bounded staging storage" in lines[-1]


def test_staging_sampler_off_without_its_knob(monkeypatch):
    started = []
    monkeypatch.setenv("VLLM_TPU_HOST_CENSUS_S", "60")
    monkeypatch.delenv("VLLM_TPU_HOST_CENSUS_STAGING_S", raising=False)
    monkeypatch.setattr(host_census, "_STARTED_PID", None)
    monkeypatch.setattr(host_census, "logger", SimpleNamespace(info=lambda *a: None))
    monkeypatch.setattr(
        host_census.threading, "Thread", lambda target, args, name, daemon: SimpleNamespace(start=lambda: started.append(name))
    )
    host_census.start_host_census()
    assert started == ["host-census"]
    monkeypatch.setenv("VLLM_TPU_HOST_CENSUS_STAGING_S", "0.5")
    monkeypatch.setattr(host_census, "_STARTED_PID", None)
    host_census.start_host_census()
    assert started == ["host-census", "host-census", "host-census-staging"]
