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
"""Per-request prefix lookup line (VLLM_TPU_PREFIX_LOOKUP_LOG): the block fields from
per-level presence, the HBM
presence read from a real BlockPool, one line per request from the connector scheduler's
lookup, one tier-restore
line per load job with the store calls unchanged, and one request-arrival line per
request a real scheduler adds."""

import json
from types import SimpleNamespace as NS

import pytest

from vllm_torchtpu.offload import lookup_log

BS = 16


def test_split_chain_shows_a_union_hit_that_neither_level_has_alone():
    # Head in HBM with no checkpoint there; tail and the newest checkpoint in the tier.
    T, F = True, False
    out = lookup_log.summarize(
        hbm_attn=[T, T, T, T, F, F],
        hbm_ckpt=[F] * 6,
        tier_attn=[F, F, F, F, T, T],
        tier_ckpt=[F, F, F, F, F, T],
        local_blocks=0,
        cap=6,
    )
    assert out == {
        "tier_attn": 0,
        "tier_attn_any": 2,
        "tier_ckpts": [6],
        "hbm_attn": 4,
        "hbm_ckpts": [],
        "union_attn": 6,
        "union_ckpt": 6,
    }


def test_lost_tail_leaves_no_checkpoint_inside_the_rest():
    T, F = True, False
    out = lookup_log.summarize(
        hbm_attn=[F] * 6,
        hbm_ckpt=[F] * 6,
        tier_attn=[T, T, T, F, F, F],
        tier_ckpt=[F, F, F, F, F, T],
        local_blocks=0,
        cap=6,
    )
    assert (
        out["tier_attn"],
        out["union_attn"],
        out["union_ckpt"],
        out["tier_ckpts"],
    ) == (3, 3, 0, [6])


def test_tier_run_starts_at_the_hbm_hit_and_fields_stop_at_cap():
    T, F = True, False
    out = lookup_log.summarize(
        hbm_attn=[T, T, F, F, F],
        hbm_ckpt=[F, T, F, F, F],
        tier_attn=[F, F, T, T, T],
        tier_ckpt=[F, F, F, T, T],
        local_blocks=2,
        cap=4,
    )
    assert (
        out["tier_attn"],
        out["tier_ckpts"],
        out["hbm_ckpts"],
        out["union_attn"],
        out["union_ckpt"],
    ) == (4, [4], [2], 4, 4)
    assert lookup_log.summarize(None, None, [T], [T], 0, 1)["hbm_attn"] is None


def test_hbm_presence_reads_the_block_pool_per_group():
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    init_none_hash(sha256)
    req = Request(
        "r",
        prompt_token_ids=list(range(4 * BS)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(BS, sha256),
    )
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=BS)
    pool.cache_full_blocks(
        req, pool.get_new_blocks(3), 0, 3, BS, 0
    )  # attention group 0: blocks 0-2
    pool.cache_full_blocks(
        req, pool.get_new_blocks(3), 0, 3, BS, 1
    )  # attention group 1: blocks 0-2
    state = pool.get_new_blocks(3)
    pool.cache_full_blocks(
        req, state, 0, 3, BS, 2
    )  # state group: then drop all but block 1
    for b in (state[0], state[2]):
        pool._maybe_evict_cached_block(b)
    attn, ckpt = lookup_log.hbm_presence(pool, req.block_hashes, [0, 1], [2], cap=3)
    assert attn == [True, True, True] and ckpt == [False, True, False]


def test_log_lookup_writes_one_line_per_request(monkeypatch):
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

    lines = []
    monkeypatch.setattr(
        lookup_log, "logger", NS(info=lambda fmt, *a: lines.append(fmt % a))
    )
    attn_spec, state_spec = object.__new__(FullAttentionSpec), object.__new__(MambaSpec)
    configs = [
        NS(tokens_per_chunk=BS, kv_cache_spec=state_spec),
        NS(tokens_per_chunk=BS, kv_cache_spec=attn_spec),
    ]
    keys = {"s": [f"s{k}" for k in range(6)], "a": [f"a{k}" for k in range(6)]}
    in_tier = {"a4", "a5", "s5"}  # split chain: tail and newest checkpoint in the tier
    manager = NS(
        _sub_hashes=lambda k: [k],
        _block_status=NS(HOST="H", HOST_AND_HBM="HH", SHARED_STORAGE="SS", REMOTE="R"),
        _enable_global=False,
        _probe=lambda hs: [(h, NS(status="H")) for h in hs if h in in_tier],
    )
    sched = NS(
        config=NS(kv_group_configs=configs),
        _raiden_manager=manager,
        _req_status={
            "r": NS(
                group_states=(NS(offload_keys=keys["s"]), NS(offload_keys=keys["a"]))
            )
        },
    )
    T, F = True, False
    req = NS(
        request_id="r",
        num_tokens=6 * BS + 1,
        shared_prefix_boundary=4 * BS,
        _tpu_hbm_lookup=([T, T, T, T, F, F], [F] * 6),
    )
    lookup_log.log_lookup(sched, req, 0, 0)
    lookup_log.log_lookup(sched, req, 0, 0)
    assert len(lines) == 1 and lines[0].startswith("prefix-lookup ")
    line = json.loads(lines[0].split(" ", 1)[1])
    assert line["cap"] == 6 and line["junction_tokens"] == 4 * BS
    assert (
        line["hbm_attn"],
        line["tier_attn"],
        line["tier_ckpts"],
        line["union_attn"],
        line["union_ckpt"],
    ) == (4, 0, [6], 6, 6)


def test_flag_is_off_by_default_and_host_only(monkeypatch):
    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation import tpu_compiler

    monkeypatch.delenv("VLLM_TPU_PREFIX_LOOKUP_LOG", raising=False)
    assert envs.VLLM_TPU_PREFIX_LOOKUP_LOG is False
    assert "VLLM_TPU_PREFIX_LOOKUP_LOG" in tpu_compiler._TPU_COMPILE_ENV_IGNORED


def _restore_run(monkeypatch, flag: bool):
    """Two load jobs through the connector scheduler (one lands, one fails); returns the
    store calls, what the
    scheduler echoed each step, and the tier-restore lines."""
    from tests.offload.test_raiden_store_offload import (
        FakeKVCacheStore,
        TestSchedulerFenceFlow,
        _ctx,
        _key,
        make_manager,
        seed_host_entries,
        sub_hashes,
    )

    if flag:
        monkeypatch.setenv("VLLM_TPU_PREFIX_LOOKUP_LOG", "1")
    else:
        monkeypatch.delenv("VLLM_TPU_PREFIX_LOOKUP_LOG", raising=False)
    ticks = iter(range(1, 100))
    monkeypatch.setattr(lookup_log, "_clock", lambda: float(next(ticks)))
    lines = []
    monkeypatch.setattr(
        lookup_log, "logger", NS(info=lambda fmt, *a: lines.append(fmt % a))
    )
    store = FakeKVCacheStore()
    manager = make_manager(store)
    for k in range(3):
        seed_host_entries(store, _key(k))
    log = lookup_log.install_restore_log(manager, 1000)
    wrapped = {
        "prepare_load",
        "submit_load_job",
        "poll_finished_jobs",
        "drain_jobs",
    } & set(vars(manager))
    assert (log is not None, bool(wrapped)) == (flag, flag)

    h = TestSchedulerFenceFlow()
    sched = h._make_scheduler(manager)
    manager.prepare_load([_key(0), _key(1)], _ctx("r1"))
    manager.prepare_load([_key(2)], _ctx("r2"))
    jobs = {
        3: h._load_job([_key(0), _key(1)], [10, 11], "r1"),
        4: h._load_job([_key(2)], [12], "r2"),
    }
    echoes = []
    for land in (
        None,
        (sub_hashes(_key(0)) + sub_hashes(_key(1)), True),
        (sub_hashes(_key(2)), False),
    ):
        if land:
            store.complete_load(land[0], success=land[1])
        meta = h._build_meta(
            sched, h._stock_meta(load_jobs=jobs if land is None else None)
        )
        echoes.append((meta.finished_load_jobs, set(meta.failed_load_req_ids)))
    calls = [(c.name, c.args) for c in store.calls if c.name != "set_eviction_callback"]
    return (
        calls,
        echoes,
        [
            json.loads(x.split(" ", 1)[1])
            for x in lines
            if x.startswith("tier-restore ")
        ],
    )


def test_tier_restore_line_per_load_job_and_same_store_calls(monkeypatch):
    calls_off, echoes_off, lines_off = _restore_run(monkeypatch, flag=False)
    calls_on, echoes_on, lines_on = _restore_run(monkeypatch, flag=True)
    assert calls_on == calls_off and any(name == "load" for name, _ in calls_on)
    assert (
        echoes_on
        == echoes_off
        == [({}, set()), ({3: "r1"}, set()), ({4: "r2"}, {"r2"})]
    )
    assert lines_off == []
    # Clock: prepare r1 = 1, prepare r2 = 2, launches 3 and 4, polls 5, 6, 7.
    assert lines_on == [
        {
            "req_id": "r1",
            "job": 3,
            "keys": 2,
            "bytes": 2000,
            "submit": 1.0,
            "start": 3.0,
            "end_lo": 5.0,
            "end": 6.0,
            "ok": True,
        },
        {
            "req_id": "r2",
            "job": 4,
            "keys": 1,
            "bytes": 1000,
            "submit": 2.0,
            "start": 4.0,
            "end_lo": 6.0,
            "end": 7.0,
            "ok": False,
        },
    ]


def _scheduler(monkeypatch):
    """A real vLLM scheduler on CPU with prefix caching and no connector."""
    import torch
    from vllm.config import (
        CacheConfig,
        DeviceConfig,
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        VllmConfig,
    )
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import init_none_hash
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )
    from vllm.v1.structured_output import StructuredOutputManager

    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=2048,
            max_model_len=2048,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
        ),
        model_config=ModelConfig(
            model="facebook/opt-125m", dtype="float16", seed=42, max_model_len=2048
        ),
        cache_config=CacheConfig(
            block_size=BS,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=True,
        ),
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
    )
    config.cache_config.num_gpu_blocks = 64
    kv_cache_config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=BS, num_kv_heads=1, head_size=64, dtype=torch.float16
                ),
            )
        ],
    )
    init_none_hash(sha256)
    return Scheduler(
        vllm_config=config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(config),
        block_size=BS,
        hash_block_size=BS,
        log_stats=False,
    )


def _arrival_run(monkeypatch, flag: bool):
    """Three requests through a real scheduler (two added, a schedule pass, a third
    added, then a duplicate id);
    returns what the scheduler did and the request-arrival lines."""
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher
    from vllm.v1.request import Request

    if flag:
        monkeypatch.setenv("VLLM_TPU_PREFIX_LOOKUP_LOG", "1")
    else:
        monkeypatch.delenv("VLLM_TPU_PREFIX_LOOKUP_LOG", raising=False)
    walls, monos = iter(range(100, 200)), iter(range(5, 100))
    monkeypatch.setattr(lookup_log, "_clock", lambda: float(next(walls)))
    monkeypatch.setattr(lookup_log, "_monotonic", lambda: float(next(monos)))
    lines = []
    monkeypatch.setattr(
        lookup_log, "logger", NS(info=lambda fmt, *a: lines.append(fmt % a))
    )
    lookup_log.patch_prefix_lookup_log()
    sched = _scheduler(monkeypatch)

    def request(i, n):
        return Request(
            f"r{i}",
            [1000 * (i + 1) + t for t in range(n)],
            SamplingParams(max_tokens=4),
            None,
            arrival_time=50.0 + i,
            block_hasher=get_request_block_hasher(BS, sha256),
        )

    sched.add_request(request(0, 40))
    sched.add_request(request(1, 24))
    admitted = [r.req_id for r in sched.schedule().scheduled_new_reqs]
    sched.add_request(request(2, 33))
    with pytest.raises(
        AssertionError
    ):  # a second request with a held id: no line, the error passes through
        sched.add_request(request(2, 33))
    state = (
        admitted,
        [r.request_id for r in sched.waiting],
        [r.request_id for r in sched.running],
    )
    return state, [
        json.loads(x.split(" ", 1)[1])
        for x in lines
        if x.startswith("request-arrival ")
    ]


def test_request_arrival_line_per_added_request(monkeypatch):
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler

    for cls, name in (
        (Scheduler, "add_request"),
        (KVCacheManager, "get_computed_blocks"),
    ):
        monkeypatch.setattr(cls, name, getattr(cls, name))
    state_off, lines_off = _arrival_run(monkeypatch, flag=False)
    assert lines_off == [] and not getattr(
        Scheduler.add_request, lookup_log._PATCH_FLAG, False
    )
    state_on, lines_on = _arrival_run(monkeypatch, flag=True)
    assert getattr(Scheduler.add_request, lookup_log._PATCH_FLAG, False)
    assert state_on == state_off == (["r0", "r1"], ["r2"], ["r0", "r1"])
    # Clocks: one wall and one monotonic read per new request.
    assert lines_on == [
        {
            "req_id": "r0",
            "wall": 100.0,
            "mono": 5.0,
            "api_arrival": 50.0,
            "prompt_tokens": 40,
            "waiting": 0,
            "running": 0,
        },
        {
            "req_id": "r1",
            "wall": 101.0,
            "mono": 6.0,
            "api_arrival": 51.0,
            "prompt_tokens": 24,
            "waiting": 1,
            "running": 0,
        },
        {
            "req_id": "r2",
            "wall": 102.0,
            "mono": 7.0,
            "api_arrival": 52.0,
            "prompt_tokens": 33,
            "waiting": 0,
            "running": 2,
        },
    ]


def test_patch_prefix_lookup_log_runs_via_patch_registry(monkeypatch):
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler

    from vllm_torchtpu import patch_registry

    monkeypatch.setenv("VLLM_TPU_PREFIX_LOOKUP_LOG", "1")
    for cls, name in (
        (Scheduler, "add_request"),
        (KVCacheManager, "get_computed_blocks"),
    ):
        monkeypatch.setattr(cls, name, getattr(cls, name))
    monkeypatch.setattr(
        patch_registry,
        "PATCHES",
        (
            patch_registry.Patch(
                "vllm_torchtpu.offload.lookup_log:patch_prefix_lookup_log",
                ("engine_core",),
            ),
        ),
    )
    monkeypatch.setattr(patch_registry, "_applied", set())
    patch_registry.apply("engine_core")
    assert getattr(Scheduler.add_request, lookup_log._PATCH_FLAG, False)


def test_restore_log_forwards_drain_deadline(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_PREFIX_LOOKUP_LOG", "1")
    seen = []

    class _Mgr:
        def prepare_load(self, keys, ctx):
            return None

        def submit_load_job(self, job_id, keys, blocks, req_id, pinned=True):
            return None

        def poll_finished_jobs(self):
            return []

        def drain_jobs(self, job_ids, deadline=None):
            seen.append((set(job_ids), deadline))
            return []

    mgr = _Mgr()
    assert lookup_log.install_restore_log(mgr, 1024) is not None
    mgr.drain_jobs({7}, deadline=123.5)
    assert seen == [({7}, 123.5)]


def test_is_key_host_resident_delegates_to_host_resident_prefix():
    main_held: set[bytes] = set()
    mirror_held: set[bytes] = set()
    mirrored = NS(
        host_resident_prefix=lambda ks: (
            1 if ks and ks[0] in main_held and ks[0] in mirror_held else 0
        )
    )
    main_held.add(b"k1")
    assert not lookup_log.is_key_host_resident(mirrored, b"k1")
    mirror_held.add(b"k1")
    assert lookup_log.is_key_host_resident(mirrored, b"k1")


def test_lookup_log_factor2_partial_subhash_is_miss():
    mgr = NS(
        _sub_hashes=lambda k: [k + b"0", k + b"1"],
        _block_status=NS(HOST="H", HOST_AND_HBM="HH", SHARED_STORAGE="SS", REMOTE="R"),
        _enable_global=False,
        _probe=lambda hs: [(h, NS(status="H")) for h in hs if h == b"k0"],
    )
    assert not lookup_log.is_key_host_resident(mgr, b"k")


def test_per_key_probe_survives_gaps_and_zero_pins(monkeypatch):
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

    class _PrefixStoppingStore:
        def __init__(self, resident: set[str]):
            self.resident = resident

        def probe(self, hs):
            out = []
            for h in hs:
                if h not in self.resident:
                    break
                out.append((h, NS(status="H")))
            return out

    store = _PrefixStoppingStore({"a4", "a5", "s5"})
    lines: list[str] = []
    monkeypatch.setattr(
        lookup_log, "logger", NS(info=lambda fmt, *a: lines.append(fmt % a))
    )
    mgr = NS(
        _sub_hashes=lambda k: [k],
        _block_status=NS(HOST="H", HOST_AND_HBM="HH", SHARED_STORAGE="SS", REMOTE="R"),
        _enable_global=False,
        _probe=store.probe,
    )
    attn_spec, state_spec = object.__new__(FullAttentionSpec), object.__new__(MambaSpec)
    configs = [
        NS(tokens_per_chunk=BS, kv_cache_spec=state_spec),
        NS(tokens_per_chunk=BS, kv_cache_spec=attn_spec),
    ]
    sched = NS(
        config=NS(kv_group_configs=configs),
        _raiden_manager=mgr,
        _req_status={
            "r": NS(
                group_states=(
                    NS(offload_keys=[f"s{i}" for i in range(6)]),
                    NS(offload_keys=[f"a{i}" for i in range(6)]),
                )
            )
        },
    )
    req = NS(
        request_id="r",
        num_tokens=6 * BS + 1,
        shared_prefix_boundary=4 * BS,
        _tpu_hbm_lookup=([True, True, True, True, False, False], [False] * 6),
    )
    lookup_log.log_lookup(sched, req, local_tokens=4 * BS, tier_tokens=2 * BS)
    assert len(lines) == 1
    data = json.loads(lines[0].split(" ", 1)[1])
    assert data["tier_attn"] == 6
    assert data["tier_attn_any"] == 2
    assert data["tier_ckpts"] == [6]
    assert data["union_attn"] == 6
    assert data["union_ckpt"] == 6


def test_real_scheduler_get_num_new_matched_tokens_logs_prefix_lookup(monkeypatch):
    from tests.offload.test_raiden_store_offload import (
        FakeKVCacheStore,
        _make_hashed_request,
        _make_real_scheduler,
        make_manager,
        make_offload_key,
        seed_host_entries,
        seed_storage_entries,
    )

    monkeypatch.setenv("VLLM_TPU_PREFIX_LOOKUP_LOG", "1")
    lines: list[str] = []
    monkeypatch.setattr(
        lookup_log, "logger", NS(info=lambda fmt, *a: lines.append(fmt % a))
    )
    store = FakeKVCacheStore()
    manager = make_manager(store)
    sched = _make_real_scheduler(manager, block_size=BS, hybrid=True)
    req = _make_hashed_request("real-req", 4 * BS + 1, block_size=BS)
    sched.on_new_request(req)
    # Seed block 1 in host DRAM, block 2 in shared storage (both attention + state).
    seed_host_entries(store, make_offload_key(req.block_hashes[1], 0))
    seed_host_entries(store, make_offload_key(req.block_hashes[1], 1))
    seed_storage_entries(store, make_offload_key(req.block_hashes[2], 0))
    seed_storage_entries(store, make_offload_key(req.block_hashes[2], 1))

    matched, _ = sched.get_num_new_matched_tokens(req, BS)
    assert matched == 2 * BS
    prefix_lines = [
        json.loads(x.split(" ", 1)[1]) for x in lines if x.startswith("prefix-lookup ")
    ]
    assert len(prefix_lines) == 1
    data = prefix_lines[0]
    assert data["req_id"] == "real-req"
    assert data["local_tokens"] == BS
    assert data["tier_tokens"] == 2 * BS
    assert data["tier_attn"] == 3
    assert data["tier_ckpts"] == [2, 3]


def test_real_scheduler_logs_peer_remote_tier_hits(monkeypatch):
    from tests.offload.test_raiden_store_offload import (
        FakeBlockStatus,
        FakeKVCacheStore,
        FakeRaidenBlockId,
        _make_hashed_request,
        _make_real_scheduler,
        make_global_manager,
        make_offload_key,
        sub_hashes,
    )

    monkeypatch.setenv("VLLM_TPU_PREFIX_LOOKUP_LOG", "1")
    lines: list[str] = []
    monkeypatch.setattr(
        lookup_log, "logger", NS(info=lambda fmt, *a: lines.append(fmt % a))
    )
    store = FakeKVCacheStore()
    manager = make_global_manager(store)
    sched = _make_real_scheduler(manager, block_size=BS, hybrid=True)
    req = _make_hashed_request("peer-req", 3 * BS + 1, block_size=BS)
    sched.on_new_request(req)
    for g in (0, 1):
        for i, sh in enumerate(sub_hashes(make_offload_key(req.block_hashes[1], g))):
            store.global_entries[sh] = FakeRaidenBlockId(
                raiden_id=object(),
                host_block_id=100 + g * 10 + i,
                status=FakeBlockStatus.REMOTE,
            )

    matched, _ = sched.get_num_new_matched_tokens(req, BS)
    assert matched == BS
    prefix_lines = [
        json.loads(x.split(" ", 1)[1]) for x in lines if x.startswith("prefix-lookup ")
    ]
    assert len(prefix_lines) == 1
    data = prefix_lines[0]
    assert data["req_id"] == "peer-req"
    assert data["tier_tokens"] == BS
    assert data["tier_attn"] == 2
    assert data["tier_ckpts"] == [2]


def test_record_hbm_stores_per_group_presence_and_handles_mismatched_block_size(
    monkeypatch,
):
    import torch
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
    )
    from vllm.v1.request import Request

    monkeypatch.setenv("VLLM_TPU_PREFIX_LOOKUP_LOG", "1")
    for cls, name in (
        (Scheduler, "add_request"),
        (KVCacheManager, "get_computed_blocks"),
    ):
        monkeypatch.setattr(cls, name, getattr(cls, name))
    lookup_log.patch_prefix_lookup_log()
    init_none_hash(sha256)

    kv_cache_config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["attn"],
                FullAttentionSpec(
                    block_size=BS, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
                ),
            ),
            KVCacheGroupSpec(
                ["gdn"],
                MambaSpec(
                    block_size=BS,
                    shapes=((2, 8),),
                    dtypes=(torch.bfloat16,),
                    mamba_cache_mode="align",
                ),
            ),
        ],
    )
    mgr = KVCacheManager(
        kv_cache_config=kv_cache_config,
        max_model_len=2048,
        scheduler_block_size=BS,
        hash_block_size=BS,
        enable_caching=True,
    )
    tokens = list(range(3 * BS + 1))

    def _req(rid: str):
        return Request(
            rid,
            list(tokens),
            SamplingParams(max_tokens=4),
            None,
            block_hasher=get_request_block_hasher(BS, sha256),
        )

    r1 = _req("hbm-1")
    pool = mgr.block_pool
    attn_blocks = pool.get_new_blocks(2)
    pool.cache_full_blocks(r1, attn_blocks, 0, 2, BS, 0)
    pool.free_blocks(attn_blocks)
    state_blocks = pool.get_new_blocks(2)
    pool.cache_full_blocks(r1, state_blocks, 0, 2, BS, 1)
    pool._maybe_evict_cached_block(state_blocks[0])
    pool.free_blocks(state_blocks)
    mgr.new_step_starts()

    r2 = _req("hbm-2")
    mgr.get_computed_blocks(r2)
    attn, ckpt = getattr(r2, lookup_log._HBM_ATTR)
    assert attn == [True, True, False]
    assert ckpt == [False, True, False]

    # When a group's block_size differs from hash_block_size, record_hbm
    # stores (None, None).
    r3 = _req("hbm-mismatch")
    monkeypatch.setattr(
        mgr.coordinator.single_type_managers[0],
        "block_size",
        BS * 2,
    )
    mgr.get_computed_blocks(r3)
    assert getattr(r3, lookup_log._HBM_ATTR) == (None, None)


def test_log_lookup_tier_classes_presence_runs_and_class_of(monkeypatch):
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

    lines: list[str] = []
    monkeypatch.setattr(
        lookup_log, "logger", NS(info=lambda fmt, *a: lines.append(fmt % a))
    )
    attn_spec, state_spec = object.__new__(FullAttentionSpec), object.__new__(MambaSpec)
    configs = [
        NS(group_idx=0, tokens_per_chunk=BS, kv_cache_spec=attn_spec),
        NS(group_idx=1, tokens_per_chunk=BS, kv_cache_spec=state_spec),
    ]
    # Attention class holds blocks {1, 2, 4, 5} (gap at 3); state class holds {2, 5}.
    attn_held = {"a1", "a2", "a4", "a5"}
    state_held = {"s2", "s5"}

    def _class_mgr(held):
        def _hrp(ks):
            n = 0
            for k in ks:
                if k in held:
                    n += 1
                else:
                    break
            return n

        return NS(host_resident_prefix=_hrp)

    attn_mgr = _class_mgr(attn_held)
    state_mgr = _class_mgr(state_held)
    tiered_mgr = NS(
        classes=[
            NS(name="attn", groups=(0,), per_checkpoint=False),
            NS(name="state", groups=(1,), per_checkpoint=True),
        ],
        managers=[attn_mgr, state_mgr],
        class_of=lambda k: 0 if k.startswith("a") else 1,
    )
    # Verify is_key_host_resident dispatches via class_of / managers.
    assert lookup_log.is_key_host_resident(tiered_mgr, "a1")
    assert not lookup_log.is_key_host_resident(tiered_mgr, "a3")
    assert lookup_log.is_key_host_resident(tiered_mgr, "s5")
    assert not lookup_log.is_key_host_resident(tiered_mgr, "s4")

    sched = NS(
        config=NS(kv_group_configs=configs),
        _raiden_manager=tiered_mgr,
        _req_status={
            "r": NS(
                group_states=(
                    NS(offload_keys=[f"a{i}" for i in range(6)]),
                    NS(offload_keys=[f"s{i}" for i in range(6)]),
                )
            )
        },
    )
    req = NS(
        request_id="r",
        num_tokens=6 * BS + 1,
        shared_prefix_boundary=0,
        _tpu_hbm_lookup=([True, False, False, False, False, False], [False] * 6),
    )
    lookup_log.log_lookup(sched, req, local_tokens=BS, tier_tokens=2 * BS)
    assert len(lines) == 1
    data = json.loads(lines[0].split(" ", 1)[1])
    assert data["tier_class"] == {"attn": 3, "state": [3, 6]}
    assert data["tier_runs"] == {"attn": [[1, 3], [4, 6]]}
