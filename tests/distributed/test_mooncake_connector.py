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
"""Unit tests for TPUMooncakeConnector direct P2P disaggregated P/D transfers."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from vllm.config.kv_transfer import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.kv_offload.base import CanonicalKVCaches
from vllm.v1.request import RequestStatus

from vllm_torchtpu.distributed.kv_transfer import mooncake_tpu_utils as mc_utils
from vllm_torchtpu.distributed.kv_transfer.mooncake_connector import (
    MooncakeP2PConfig,
    MooncakeP2PLoadMeta,
    MooncakeP2PMetadata,
    MooncakeP2PSendMeta,
    TPUMooncakeConnectorScheduler,
    TPUMooncakeConnectorWorker,
    parse_mooncake_p2p_config,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import TPUMultiConnector
from vllm_torchtpu.offload import mooncake_store as mc_store_mod
from vllm_torchtpu.offload.mooncake_connector import TPUMooncakeOffloadingConnector
from vllm_torchtpu.offload.mooncake_store import (
    MooncakeOffloadConfig,
    MooncakeStoreOffloadingWorker,
)

# Exact regex parsed by downstream benchmark stat extractors.
_CONSUMER_STATS_RE = re.compile(
    r"\[TPUMooncakeConnector\]\s+rank=(\d+)\s+role=consumer\s+stats:\s+"
    r"pulls_attempted=(\d+)\s+pulls_ok=(\d+)\s+pulls_fail=(\d+)\s+"
    r".*?pull_mib=([0-9.]+)\s+.*?avg_pull_ms=([0-9.]+)(?:.*?\bdp=(\d+))?"
)


@dataclass(frozen=True)
class _FakeShard:
    fake_addr: int
    size: int
    device: int = 0


class _FakeMooncakeTpu:
    def __init__(self, base_addr: int = 0x1000_0000, expected_shape=None):
        self._next_addr = base_addr
        self._expected_shape = expected_shape
        self.prepare_calls = 0
        self.prepared_shapes: list[tuple[int, ...]] = []
        self.unregistered: list[_FakeShard] = []

    def prepare(self, tensors, *, provider):
        del provider
        self.prepare_calls += 1
        out = []
        for t in tensors:
            if self._expected_shape is not None:
                assert tuple(t.shape) == self._expected_shape
            self.prepared_shapes.append(tuple(t.shape))
            out.append([_FakeShard(self._next_addr, t.numel() * t.element_size())])
            self._next_addr += 0x1000_0000
        return out

    def register_with_engine(self, engine, shards):
        flat = [s for g in shards for s in g]
        engine.batch_register_memory(
            [s.fake_addr for s in flat], [s.size for s in flat]
        )

    def unregister(self, shards):
        self.unregistered.extend(shards)


class _FakeTransferEngine:
    def __init__(self, rpc_port: int, fail_read: bool = False):
        self.rpc_port, self.fail_read = rpc_port, fail_read
        self.registered_addrs: list[int] = []
        self.unregistered_addrs: list[int] = []
        self.read_calls: list[tuple[str, list[int], list[int], list[int]]] = []

    def initialize(self, *args) -> int:
        del args
        return 0

    def get_rpc_port(self) -> int:
        return self.rpc_port

    def batch_register_memory(self, addrs: list[int], sizes: list[int]) -> int:
        del sizes
        self.registered_addrs.extend(addrs)
        return 0

    def batch_unregister_memory(self, addrs: list[int]) -> int:
        self.unregistered_addrs.extend(addrs)
        return 0

    def batch_transfer_sync_read(self, sid, lp, rp, lengths) -> int:
        self.read_calls.append((sid, list(lp), list(rp), list(lengths)))
        return -1 if self.fail_read else 0


class _FakeFenceEvent:
    def __init__(self, retired: bool = False):
        self.retired = retired

    def query(self) -> bool:
        return self.retired

    def synchronize(self) -> None:
        self.retired = True


class _MinimalStore:
    def __init__(self):
        self.registered: dict[int, int] = {}

    def register_buffer(self, addr: int, size: int) -> int:
        self.registered[addr] = size
        return 0

    def unregister_buffer(self, addr: int) -> int:
        del addr
        return 0

    def close(self) -> None:
        pass


def _patch_fences(monkeypatch, *, retired: bool = True) -> list[_FakeFenceEvent]:
    events: list[_FakeFenceEvent] = []
    monkeypatch.setattr(mc_utils, "enqueue_pool_writes", lambda ts: None)
    monkeypatch.setattr(
        mc_utils,
        "record_fence_event",
        lambda: (events.append(_FakeFenceEvent(retired)) or events[-1]),
    )
    monkeypatch.setattr(mc_utils, "event_is_retired", lambda ev: ev.query())
    return events


def _vllm_cfg(
    *,
    is_producer: bool,
    tp=1,
    dcp=1,
    cpi=1,
    dp=1,
    dp_local=1,
    dp_rank=0,
    dp_rank_local: int | None = 0,
    bs=64,
):
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            is_kv_producer=is_producer, kv_connector_extra_config={}
        ),
        cache_config=SimpleNamespace(block_size=bs),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=dcp,
            cp_kv_cache_interleave_size=cpi,
            data_parallel_size=dp,
            data_parallel_size_local=dp_local,
            data_parallel_rank=dp_rank,
            data_parallel_rank_local=dp_rank_local,
            nnodes_within_dp=1,
        ),
    )


def _p2p_cfg(*, ctrl_port_base: int = 0, wait_s: float = 30.0):
    return MooncakeP2PConfig(
        protocol="hp_tcp",
        metadata_server="P2PHANDSHAKE",
        device_name="",
        host_ip="127.0.0.1",
        ctrl_port_base=ctrl_port_base,
        ctrl_bind_host="127.0.0.1",
        wait_pull_timeout_s=wait_s,
        ready_timeout_s=5.0,
        tent_connections=4,
        transfer_threads=2,
        remote_hosts=("127.0.0.1",),
    )


def _p2p_worker(vcfg, kv_cfg, engine, mc_tpu, *, provider=None, wait_s=30.0):
    return TPUMooncakeConnectorWorker(
        vcfg,
        kv_cfg,
        _p2p_cfg(wait_s=wait_s),
        tp_rank=0,
        tp_size=1,
        engine_factory=lambda: engine,
        provider=provider if provider is not None else object(),
        mc_tpu_module=mc_tpu,
    )


def _blocks(*groups: list[int]):
    return SimpleNamespace(get_block_ids=lambda: tuple(list(g) for g in groups))


def _req(req_id: str, n: int, *, computed: int | None = None, params=None):
    return SimpleNamespace(
        request_id=req_id,
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        num_prompt_tokens=n,
        num_tokens=n,
        num_computed_tokens=n if computed is None else computed,
        num_in_flight_tokens=0,
        prompt_token_ids=list(range(n)),
        _all_token_ids=list(range(n)),
        kv_transfer_params=params,
    )


def _hybrid_kv_cfg(num_blocks: int = 8, bs: int = 16, n_spec: int = 0):
    fa = FullAttentionSpec(
        block_size=bs, num_kv_heads=1, head_size=32, dtype=torch.float16
    )
    mamba = MambaSpec(
        shapes=((3, 32), (2, 16, 16)),
        dtypes=(torch.float32, torch.float32),
        block_size=bs,
        mamba_cache_mode="align",
        num_speculative_blocks=n_spec,
    )
    return SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_groups=[
            KVCacheGroupSpec(["attn.0"], fa),
            KVCacheGroupSpec(["mamba.0", "mamba.1", "mamba.2"], mamba),
        ],
        prefix_cacheable_group_ids=(0, 1),
        hisparse_host_num_blocks=None,
    )


def _run_exchange(p_w, d_w, p_meta, d_meta, req_id: str):
    hs = p_w.get_handshake_metadata()
    assert hs is not None
    p_w.process_send_load(p_meta)
    d_meta.reqs_to_load[req_id].remote_ctrl_endpoints = [hs.ctrl_endpoint]
    d_w.process_send_load(d_meta, wait_for_completion=True)
    assert d_w.get_transfer_results(set()).finished_recving == {req_id}
    assert p_w.get_transfer_results(set()).finished_sending == {req_id}


_SINGLE_GROUP_CASES = [
    # (tp, dcp, cpi, bs, prompt_len, p_blks, hit, d_blks, exp_local, exp_remote)
    (
        2,
        1,
        1,
        64,
        260,
        [10, 11, 12, 13, 14],
        128,
        [1, 2, 20, 21, 22],
        [20, 21, 22],
        [12, 13, 14],
    ),
    (8, 8, 4, 256, 4352, [10, 11, 12], 0, [20, 21, 22], [20, 21, 22], [10, 11, 12]),
    (8, 8, 4, 256, 4352, [10, 11, 12], 2048, [30, 31, 32], [31, 32], [11, 12]),
    (8, 8, 8, 256, 3825, [10, 11], 0, [20, 21], [20, 21], [10, 11]),
    (8, 8, 8, 256, 3825, [10, 11], 2048, [30, 31], [31], [11]),
    (8, 8, 8, 256, 20, [40], 0, [50], [50], [40]),
    (8, 8, 8, 256, 2048, [60], 0, [70], [70], [60]),
    (8, 8, 8, 256, 2049, [61, 62], 0, [71, 72], [71], [61]),
]


@pytest.mark.parametrize("case", _SINGLE_GROUP_CASES)
def test_scheduler_single_group_partial_tail_and_boundaries(case):
    tp, dcp, cpi, bs, plen, p_blks, hit, d_blks, exp_l, exp_r = case
    p_v = _vllm_cfg(is_producer=True, tp=tp, dcp=dcp, cpi=cpi, bs=bs)
    d_v = _vllm_cfg(is_producer=False, tp=tp, dcp=dcp, cpi=cpi, bs=bs)
    p_s = TPUMooncakeConnectorScheduler(
        p_v, parse_mooncake_p2p_config(p_v, {"local_hostname": "10.0.0.1"})
    )
    d_s = TPUMooncakeConnectorScheduler(
        d_v, parse_mooncake_p2p_config(d_v, {"local_hostname": "10.0.0.2"})
    )
    assert p_s.logical_block_size == bs * dcp

    delay, params = p_s.request_finished(_req("r1", plen), p_blks)
    assert delay and params is not None and params["num_tokens"] == plen - 1
    assert params["remote_tp_size"] == tp and len(params["remote_ctrl_endpoints"]) == tp
    if dcp > 1:
        assert params["remote_dcp_size"] == dcp
        assert params["remote_cp_interleave_size"] == cpi

    d_req = _req("r1", plen, params=dict(params))
    d_s.on_new_request(d_req)
    exp_ext = (plen - 1) - hit
    assert d_s.get_num_new_matched_tokens(d_req, hit) == (exp_ext, True)
    d_s.update_state_after_alloc(d_req, _blocks(d_blks), exp_ext)
    load = d_s.build_connector_meta().reqs_to_load["r1"]
    assert not load.release_only
    assert load.local_block_ids == exp_l and load.remote_block_ids == exp_r


def test_scheduler_single_group_edge_cases_and_rejections():
    p_v = _vllm_cfg(is_producer=True, tp=8, dcp=8, cpi=8, bs=256)
    with pytest.raises(ValueError, match="ctrl_port must be in"):
        parse_mooncake_p2p_config(p_v, {"local_hostname": "10.0.0.1", "ctrl_port": 0})
    p_s = TPUMooncakeConnectorScheduler(
        p_v, parse_mooncake_p2p_config(p_v, {"local_hostname": "10.0.0.1"})
    )
    assert p_s.request_finished(_req("r-one", 1), [41]) == (False, {})

    _, p_2049 = p_s.request_finished(_req("r-2049", 2049), [61, 62])
    assert p_2049 is not None
    d_v = _vllm_cfg(is_producer=False, tp=8, dcp=8, cpi=8, bs=256)
    d_s = TPUMooncakeConnectorScheduler(
        d_v, parse_mooncake_p2p_config(d_v, {"local_hostname": "10.0.0.2"})
    )
    hit_req = _req("r-hit", 2049, params=dict(p_2049))
    assert d_s.get_num_new_matched_tokens(hit_req, 2048) == (0, False)
    d_s.update_state_after_alloc(hit_req, _blocks([71]), 0)
    hm = d_s.build_connector_meta().reqs_to_load["r-hit"]
    assert hm.release_only and not hm.report_completion

    _, p_3825 = p_s.request_finished(_req("r-3825", 3825), [10, 11])
    assert p_3825 is not None
    for bad_v in (
        _vllm_cfg(is_producer=False, tp=4, dcp=8, cpi=8, bs=256),
        _vllm_cfg(is_producer=False, tp=8, dcp=1, cpi=1, bs=256),
        _vllm_cfg(is_producer=False, tp=8, dcp=8, cpi=4, bs=256),
        _vllm_cfg(is_producer=False, tp=8, dcp=8, cpi=8, bs=128),
    ):
        bs_s = TPUMooncakeConnectorScheduler(
            bad_v, parse_mooncake_p2p_config(bad_v, {"local_hostname": "10.0.0.2"})
        )
        assert bs_s.get_num_new_matched_tokens(
            _req("bad", 3825, params=dict(p_3825)), 0
        ) == (0, False)

    no_nt = {k: v for k, v in p_3825.items() if k != "num_tokens"}
    assert d_s.get_num_new_matched_tokens(_req("nont", 3825, params=no_nt), 0) == (
        0,
        False,
    )
    with pytest.raises(ValueError, match="align to logical block size"):
        d_s.update_state_after_alloc(
            _req("unalign", 3825, params=dict(p_3825)), _blocks([80, 81]), 3000
        )


def test_worker_p2p_fenced_pull_coalescing_and_release(monkeypatch):
    fences = _patch_fences(monkeypatch, retired=False)
    p_eng, d_eng = _FakeTransferEngine(15001), _FakeTransferEngine(15002)
    p_tpu, d_tpu = _FakeMooncakeTpu(0x1000_0000), _FakeMooncakeTpu(0x5000_0000)
    kv_cfg = SimpleNamespace(num_blocks=8, kv_cache_groups=[])
    p_w = _p2p_worker(_vllm_cfg(is_producer=True), kv_cfg, p_eng, p_tpu)
    d_w = _p2p_worker(_vllm_cfg(is_producer=False), kv_cfg, d_eng, d_tpu)
    try:
        p_w.register_kv_caches({"l0": torch.zeros(8, 128, dtype=torch.int8)})
        d_w.register_kv_caches({"l0": torch.zeros(8, 128, dtype=torch.int8)})
        hs = p_w.get_handshake_metadata()
        assert hs is not None and hs.session_id == "127.0.0.1:15001"

        d_w.process_send_load(
            MooncakeP2PMetadata(
                reqs_to_load={
                    "race": MooncakeP2PLoadMeta(
                        999, [2, 3, 4, 7], [0, 1, 2, 5], [hs.ctrl_endpoint]
                    )
                }
            )
        )
        p_w.process_send_load(
            MooncakeP2PMetadata(
                reqs_to_send={
                    "race": MooncakeP2PSendMeta(999, [0, 1, 2, 5], time.time() + 30.0)
                }
            )
        )
        time.sleep(0.05)
        assert d_eng.read_calls == []

        fences[0].retired = True
        deadline = time.monotonic() + 5.0
        p_done, d_done = set(), set()
        while (not p_done or not d_done) and time.monotonic() < deadline:
            p_done.update(p_w.get_transfer_results(set()).finished_sending)
            d_res = d_w.get_transfer_results(set())
            d_done.update(d_res.finished_recving)
            assert not d_res.failed_recving
            time.sleep(0.01)
        assert p_done == d_done == {"race"}

        sid, lp, rp, ln = d_eng.read_calls[0]
        assert sid == "127.0.0.1:15001" and ln == [384, 128]
        assert lp == [0x5000_0000 + 256, 0x5000_0000 + 896]
        assert rp == [0x1000_0000, 0x1000_0000 + 640]
        ds, ps = d_w.get_transfer_stats(), p_w.get_transfer_stats()
        assert (ds["pulls_succeeded"], ds["pull_blocks"], ds["pull_spans"]) == (1, 4, 2)
        assert (ps["sends_registered"], ps["sends_completed"], ps["sends_expired"]) == (
            1,
            1,
            0,
        )
    finally:
        d_w.shutdown()
        p_w.shutdown()
    assert len(p_eng.unregistered_addrs) == len(d_eng.unregistered_addrs) == 1
    assert len(p_tpu.unregistered) == len(d_tpu.unregistered) == 1


def test_worker_p2p_transfer_failure_and_producer_ttl_expiry(monkeypatch):
    _patch_fences(monkeypatch, retired=True)
    p_eng, d_eng = (
        _FakeTransferEngine(15011),
        _FakeTransferEngine(15012, fail_read=True),
    )
    kv_cfg = SimpleNamespace(num_blocks=4, kv_cache_groups=[])
    p_w = _p2p_worker(
        _vllm_cfg(is_producer=True),
        kv_cfg,
        p_eng,
        _FakeMooncakeTpu(0x1000_0000),
        wait_s=0.05,
    )
    d_w = _p2p_worker(
        _vllm_cfg(is_producer=False), kv_cfg, d_eng, _FakeMooncakeTpu(0x5000_0000)
    )
    try:
        p_w.register_kv_caches({"l0": torch.zeros(4, 64, dtype=torch.int8)})
        d_w.register_kv_caches({"l0": torch.zeros(4, 64, dtype=torch.int8)})
        hs = p_w.get_handshake_metadata()
        assert hs is not None
        p_w.process_send_load(
            MooncakeP2PMetadata(
                reqs_to_send={
                    "err": MooncakeP2PSendMeta(101, [0, 1], time.time() + 30.0)
                }
            )
        )
        d_w.process_send_load(
            MooncakeP2PMetadata(
                reqs_to_load={
                    "err": MooncakeP2PLoadMeta(101, [0, 1], [0, 1], [hs.ctrl_endpoint])
                }
            ),
            wait_for_completion=True,
        )
        d_res = d_w.get_transfer_results(set())
        assert d_res.finished_recving == d_res.failed_recving == {"err"}
        assert p_w.get_transfer_results(set()).finished_sending == {"err"}

        p_w.process_send_load(
            MooncakeP2PMetadata(
                reqs_to_send={"exp": MooncakeP2PSendMeta(202, [2], time.time() - 1.0)}
            )
        )
        assert p_w.get_transfer_results(set()).finished_sending == {"exp"}
        assert d_w.get_transfer_stats()["pulls_failed"] == 1
        assert p_w.get_transfer_stats()["sends_expired"] == 1
    finally:
        d_w.shutdown()
        p_w.shutdown()


def test_hybrid_scheduler_truncation_partial_tail_and_mamba_handoff():
    kv_cfg = _hybrid_kv_cfg(num_blocks=16, bs=16, n_spec=1)
    p_v = _vllm_cfg(is_producer=True, tp=2, bs=16)
    d_v = _vllm_cfg(is_producer=False, tp=2, bs=16)
    p_s = TPUMooncakeConnectorScheduler(
        p_v, parse_mooncake_p2p_config(p_v, {"local_hostname": "10.0.0.1"}), kv_cfg
    )
    d_s = TPUMooncakeConnectorScheduler(
        d_v, parse_mooncake_p2p_config(d_v, {"local_hostname": "10.0.0.2"}), kv_cfg
    )

    p_req = _req("h1", 35, computed=34)
    p_s.on_new_request(p_req)
    assert (
        p_req.num_prompt_tokens == 34 and p_req.kv_transfer_params["_p_side_truncated"]
    )
    delay, params = p_s.request_finished_all_groups(
        p_req, ([10, 11, 12, 13], [20, 21, 22])
    )
    assert delay and params is not None and params["num_tokens"] == 34
    assert params["remote_group_block_ids"] == {"0": [10, 11, 12], "1": [21]}
    assert d_s.get_loaded_kv_cache_group_ids(p_req) == (0, 1)

    for rid, hit, d_blks, exp in (
        (
            "h1",
            0,
            ([0, 1, 2], [4, 5, 6]),
            [(0, [0, 1, 2], [10, 11, 12]), (1, [5], [21])],
        ),
        ("h2", 16, ([99, 1, 2], [7, 8, 9]), [(0, [1, 2], [11, 12]), (1, [8], [21])]),
    ):
        d_req = _req(rid, 35, params=dict(params))
        assert d_s.get_num_new_matched_tokens(d_req, hit) == (34 - hit, True)
        d_s.update_state_after_alloc(d_req, _blocks(*d_blks), 34 - hit)
        assert d_s.build_connector_meta().reqs_to_load[rid].group_transfers == exp

    no_grp = {k: v for k, v in params.items() if k != "remote_group_block_ids"}
    assert d_s.get_num_new_matched_tokens(_req("bad", 35, params=no_grp), 0) == (
        0,
        False,
    )


def test_tpu_multi_connector_composes_mooncake_p2p_and_offload(monkeypatch):
    class _FakeMgrStore:
        def setup(self, *args) -> int:
            return 0

        def batch_is_exist(self, keys: list[str]) -> list[int]:
            return [0] * len(keys)

        def close(self) -> None:
            pass

    monkeypatch.setattr(mc_store_mod, "_create_default_store", _FakeMgrStore)
    kv_cfg = KVCacheConfig(8, [], _hybrid_kv_cfg(8, 16).kv_cache_groups)
    base_pkg = "vllm_torchtpu.distributed.kv_transfer"
    offload_mod = "vllm_torchtpu.offload.mooncake_connector"
    multi_ktc = KVTransferConfig(
        kv_connector="TPUMultiConnector",
        kv_connector_module_path=f"{base_pkg}.tpu_multi_connector",
        kv_role="kv_producer",
        engine_id="mc-multi-test",
        kv_connector_extra_config={
            "connectors": [
                {
                    "kv_connector": "TPUMooncakeConnector",
                    "kv_connector_module_path": f"{base_pkg}.mooncake_connector",
                    "kv_role": "kv_producer",
                    "kv_connector_extra_config": {
                        "local_hostname": "127.0.0.1",
                        "ctrl_port": 27600,
                    },
                },
                {
                    "kv_connector": "TPUMooncakeOffloadingConnector",
                    "kv_connector_module_path": offload_mod,
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                        "master_server_address": "127.0.0.1:50051",
                        "metadata_server": "http://127.0.0.1:8080/metadata",
                        "local_hostname": "127.0.0.1",
                    },
                },
            ]
        },
    )
    vcfg = _vllm_cfg(is_producer=True, bs=16)
    vcfg.kv_transfer_config = multi_ktc
    vcfg.kv_events_config = SimpleNamespace(enable_kv_cache_events=False)
    vcfg.cache_config = SimpleNamespace(
        block_size=16,
        cache_dtype="fp8",
        enable_prefix_caching=True,
        prefix_match_unit=None,
        prefix_cache_retention_interval=0,
        mamba_cache_mode="align",
        kv_cache_layout="HND",
    )
    vcfg.model_config = SimpleNamespace(
        model="Qwen/Qwen3.5-35B-A3B-FP8",
        dtype="bfloat16",
        max_model_len=4096,
        use_mla=False,
        get_total_num_kv_heads=lambda: 2,
    )
    vcfg.parallel_config.data_parallel_index = 0
    vcfg.parallel_config.world_size = 1
    vcfg.parallel_config.rank = 0
    vcfg.parallel_config.distributed_executor_backend = "mp"
    vcfg.scheduler_config = SimpleNamespace(disable_hybrid_kv_cache_manager=False)
    vcfg.speculative_config = None
    vcfg.num_hash_lookahead_tokens = 0
    vcfg.use_v2_model_runner = False

    assert TPUMultiConnector.all_children_support_hma(multi_ktc) is True
    assert TPUMultiConnector.get_required_kvcache_layout(vcfg) is None
    multi = TPUMultiConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
    try:
        assert multi.get_finished_count() is None and not multi.has_pending_push_work()
        req = _req("m1", 35, computed=34)
        req.block_hashes = [b"\x01" * 32, b"\x02" * 32]
        req.kv_hints = req.lora_request = None
        req.skip_reading_prefix_cache = False
        multi.on_new_request(req)
        assert req.num_prompt_tokens == 34
        delay, params = multi.request_finished_all_groups(req, ([1, 2, 3], [4, 5]))
        assert delay and params is not None and params["num_tokens"] == 34
        assert params["remote_group_block_ids"] == {"0": [1, 2, 3], "1": [5]}
        assert multi.has_pending_push_work()
    finally:
        multi.shutdown()


def test_qwen35_four_group_ubp_base_shape_p2p_and_offload_coexistence(monkeypatch):
    """4-group UBP (3 Mamba + 1 FA) preserves 5D base shape, shares refcounted
    exports across P2P + Offload without double-prepare, and pulls 40 spans."""
    _patch_fences(monkeypatch, retired=True)
    nb, bs = 16, 16
    raw_shape, page_bytes = (nb * 4, 2, 4, 4, 8), 4 * 2 * 4 * 4 * 8
    fa = FullAttentionSpec(
        block_size=bs, num_kv_heads=1, head_size=32, dtype=torch.float16
    )
    mamba = MambaSpec(
        shapes=((3, 32), (2, 16, 16)),
        dtypes=(torch.float32, torch.float32),
        block_size=bs,
        mamba_cache_mode="align",
        num_speculative_blocks=0,
    )
    kv_cfg = SimpleNamespace(
        num_blocks=nb,
        kv_cache_groups=[
            KVCacheGroupSpec([f"m{g}.{i}" for i in range(10)], mamba) for g in range(3)
        ]
        + [KVCacheGroupSpec([f"a.{i}" for i in range(10)], fa)],
        prefix_cacheable_group_ids=(0, 1, 2, 3),
        hisparse_host_num_blocks=None,
    )

    p_v, d_v = _vllm_cfg(is_producer=True, bs=bs), _vllm_cfg(is_producer=False, bs=bs)
    p_s = TPUMooncakeConnectorScheduler(p_v, _p2p_cfg(), kv_cfg)
    d_s = TPUMooncakeConnectorScheduler(d_v, _p2p_cfg(), kv_cfg)
    p_req = _req("q35", 35, computed=34)
    p_s.on_new_request(p_req)
    _, params = p_s.request_finished_all_groups(p_req, ([1], [2], [3], [4, 5, 6]))
    assert params is not None
    d_req = _req("q35", 35, params=dict(params))
    assert d_s.get_num_new_matched_tokens(d_req, 0) == (34, True)
    d_s.update_state_after_alloc(d_req, _blocks([10], [11], [12], [7, 8, 9]), 34)
    d_meta = d_s.build_connector_meta()
    assert d_meta.reqs_to_load["q35"].group_transfers == [
        (3, [7, 8, 9], [4, 5, 6]),
        (0, [10], [1]),
        (1, [11], [2]),
        (2, [12], [3]),
    ]

    p_tpu = _FakeMooncakeTpu(0x1000_0000, expected_shape=raw_shape)
    d_tpu = _FakeMooncakeTpu(0x5000_0000, expected_shape=raw_shape)
    p_eng, d_eng, p_prov = (
        _FakeTransferEngine(15201),
        _FakeTransferEngine(15202),
        object(),
    )
    p_w = _p2p_worker(p_v, kv_cfg, p_eng, p_tpu, provider=p_prov)
    d_w = _p2p_worker(d_v, kv_cfg, d_eng, d_tpu)

    def _ubp_kv():
        raws = [torch.zeros(raw_shape, dtype=torch.int8) for _ in range(10)]
        return {
            **{f"m{g}.{i}": raws[i] for g in range(3) for i in range(10)},
            **{f"a.{i}": raws[i] for i in range(10)},
        }

    p_kv, offload_w = _ubp_kv(), None
    try:
        p_w.register_kv_caches(p_kv)
        d_w.register_kv_caches(_ubp_kv())
        assert p_tpu.prepare_calls == 1 and len(p_tpu.prepared_shapes) == 10

        captured: list[CanonicalKVCaches] = []
        offload_store = _MinimalStore()

        def _init_offload(canonical: CanonicalKVCaches) -> None:
            nonlocal offload_w
            captured.append(canonical)
            offload_w = MooncakeStoreOffloadingWorker(
                canonical,
                config=MooncakeOffloadConfig(
                    master_server_address="127.0.0.1:50051",
                    metadata_server="http://127.0.0.1:8080/metadata",
                    protocol="hp_tcp",
                    device_name="",
                    global_segment_size=64 * 1024 * 1024,
                    local_buffer_size=16 * 1024 * 1024,
                    tent_connections=0,
                    transfer_threads=1,
                    namespace="",
                    host_ip="127.0.0.1",
                ),
                key_prefix="mc_q35",
                rank=0,
                group_ids=(0, 1, 2, 3),
                store=offload_store,
                provider=p_prov,
                mc_tpu_module=p_tpu,
            )

        oc = object.__new__(TPUMooncakeOffloadingConnector)
        oc.connector_worker = SimpleNamespace(  # type: ignore[assignment]
            kv_cache_config=kv_cfg, _init_worker=_init_offload
        )
        oc.register_kv_caches(p_kv)
        assert p_tpu.prepare_calls == 1
        assert list(offload_store.registered) == p_w._shard_addrs
        assert all(t.tensor.shape == raw_shape for t in captured[0].tensors)
        assert all(t.page_size_bytes == page_bytes for t in captured[0].tensors)

        _run_exchange(p_w, d_w, p_s.build_connector_meta(), d_meta, "q35")
        _, lp, _, ln = d_eng.read_calls[0]
        assert len(lp) == 40 and sum(ln) == 6 * 10 * page_bytes
    finally:
        d_w.shutdown()
        p_w.shutdown()
        if offload_w is not None:
            assert p_tpu.unregistered == []
            offload_w.shutdown()
    assert len(p_tpu.unregistered) == len(d_tpu.unregistered) == 10


def test_dp8_tp1_port_isolation_and_cross_dp_mla_p2p_transfer(monkeypatch):
    _patch_fences(monkeypatch, retired=True)
    ports = [
        TPUMooncakeConnectorScheduler(
            v := _vllm_cfg(
                is_producer=True, dp=8, dp_local=8, dp_rank=r, dp_rank_local=r
            ),
            parse_mooncake_p2p_config(
                v, {"local_hostname": "10.0.0.1", "ctrl_port": 27600}
            ),
        ).ctrl_endpoints[0]
        for r in range(8)
    ]
    assert ports == [f"tcp://10.0.0.1:{27600 + r}" for r in range(8)]

    mh_v = _vllm_cfg(
        is_producer=True, dp=16, dp_local=8, dp_rank=10, dp_rank_local=None
    )
    assert TPUMooncakeConnectorScheduler(
        mh_v,
        parse_mooncake_p2p_config(
            mh_v, {"local_hostname": "10.0.0.2", "ctrl_port": 27600}
        ),
    ).ctrl_endpoints == ["tcp://10.0.0.2:27602"]

    nb = 8
    kv_cfg = SimpleNamespace(
        num_blocks=nb,
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_spec=SimpleNamespace(
                    block_size=128,
                    kv_cache_specs={
                        "l0.attn": SimpleNamespace(block_size=128, sliding_window=None),
                        "l0.idx": SimpleNamespace(block_size=128, sliding_window=None),
                    },
                ),
                layer_names=["l0.attn", "l0.idx"],
            )
        ],
    )
    p_v = _vllm_cfg(
        is_producer=True, dp=8, dp_local=8, dp_rank=2, dp_rank_local=2, bs=128
    )
    d_v = _vllm_cfg(
        is_producer=False, dp=8, dp_local=8, dp_rank=5, dp_rank_local=5, bs=128
    )
    p_s = TPUMooncakeConnectorScheduler(p_v, _p2p_cfg(), kv_cfg)
    d_s = TPUMooncakeConnectorScheduler(d_v, _p2p_cfg(), kv_cfg)
    assert not p_s._has_sliding_window and not p_s._truncates_prompt

    p_eng, d_eng = _FakeTransferEngine(15302), _FakeTransferEngine(15305)
    p_w = _p2p_worker(p_v, kv_cfg, p_eng, _FakeMooncakeTpu(0x1000_0000))
    d_w = _p2p_worker(d_v, kv_cfg, d_eng, _FakeMooncakeTpu(0x5000_0000))
    try:
        for w in (p_w, d_w):
            w.register_kv_caches(
                {
                    "l0.attn": (
                        torch.zeros((nb, 4, 32), dtype=torch.int32),  # 512 B
                        torch.zeros((nb, 1, 32), dtype=torch.int32),  # 128 B
                    ),
                    "l0.idx": torch.zeros((nb, 2, 4, 32), dtype=torch.uint8),  # 256 B
                }
            )
        _, params = p_s.request_finished_all_groups(_req("dp2-5", 256), ([2, 3],))
        assert params is not None
        req_d = _req("dp2-5", 256, params=dict(params))
        assert d_s.get_num_new_matched_tokens(req_d, 0) == (255, True)
        d_s.update_state_after_alloc(req_d, _blocks([5, 6]), 255)
        _run_exchange(
            p_w, d_w, p_s.build_connector_meta(), d_s.build_connector_meta(), "dp2-5"
        )

        assert d_eng.read_calls[0][3] == [1024, 256, 512]
        m = _CONSUMER_STATS_RE.search(d_w._format_stats_line(d_w.get_transfer_stats()))
        assert m is not None and (m.group(1), m.group(3), m.group(7)) == ("0", "1", "5")
    finally:
        d_w.shutdown()
        p_w.shutdown()


def test_dsv4_six_group_overlaid_p2p_window_trim_prefix_hit_and_recycled_guard(
    monkeypatch,
):
    _patch_fences(monkeypatch, retired=True)
    nb = 200
    groups_meta = [
        (1024, None, ["l0.attn", "l0.idx", "l1.attn"], True),
        (128, 128, ["l0.swa", "l1.swa"], True),
        (128, 128, ["l2.swa"], True),
        (
            32,
            8,
            ["l0.attn.compressor.state_cache", "l0.idx.compressor.state_cache"],
            False,
        ),
        (16, 8, ["l1.attn.compressor.state_cache"], False),
        (32, 128, ["l2.idx.compressor.state_cache"], False),
    ]
    kv_cfg = SimpleNamespace(
        num_blocks=nb,
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_spec=SimpleNamespace(
                    block_size=bs,
                    prefix_cacheable=c,
                    kv_cache_specs={
                        n: SimpleNamespace(
                            block_size=bs, sliding_window=win, prefix_cacheable=c
                        )
                        for n in names
                    },
                ),
                layer_names=names,
            )
            for bs, win, names, c in groups_meta
        ],
    )
    p_v, d_v = (
        _vllm_cfg(is_producer=True, bs=1024),
        _vllm_cfg(is_producer=False, bs=1024),
    )
    p_s = TPUMooncakeConnectorScheduler(p_v, _p2p_cfg(), kv_cfg)
    d_s = TPUMooncakeConnectorScheduler(d_v, _p2p_cfg(), kv_cfg)
    assert p_s._has_sliding_window and p_s._truncates_prompt

    p_req = _req("dsv4-1", 1101, computed=1100)
    p_s.on_new_request(p_req)
    assert p_req.num_prompt_tokens == 1100
    p_tables = (
        [10, 11],
        [0] * 7 + [20, 21],
        [0] * 7 + [30, 31],
        [0] * 34 + [40],
        [0] * 68 + [50],
        [0] * 30 + [60, 61, 62, 63, 64],
    )
    delay, params = p_s.request_finished_all_groups(p_req, p_tables)
    assert delay and params is not None and params["num_tokens"] == 1100
    assert params["remote_group_block_ids"] == {
        "0": [10, 11],
        "1": [20, 21],
        "2": [30, 31],
        "3": [40],
        "4": [50],
        "5": [60, 61, 62, 63, 64],
    }

    # 1024-token prefix hit skips cached g0..g2 pages while keeping all g3..g5 state.
    d_req = _req("dsv4-1", 1101, params=dict(params))
    assert d_s.get_num_new_matched_tokens(d_req, 1024) == (76, True)
    d_tables = (
        [110, 111],
        [0] * 7 + [120, 121],
        [0] * 7 + [130, 131],
        [0] * 34 + [140],
        [0] * 68 + [150],
        [0] * 30 + [160, 161, 162, 163, 164],
    )
    d_s.update_state_after_alloc(d_req, _blocks(*d_tables), 76)
    d_meta = d_s.build_connector_meta()
    assert d_meta.reqs_to_load["dsv4-1"].group_transfers == [
        (0, [111], [11]),
        (1, [121], [21]),
        (2, [131], [31]),
        (3, [140], [40]),
        (4, [150], [50]),
        (5, [160, 161, 162, 163, 164], [60, 61, 62, 63, 64]),
    ]

    p_eng, d_eng = _FakeTransferEngine(15401), _FakeTransferEngine(15402)
    p_w = _p2p_worker(p_v, kv_cfg, p_eng, _FakeMooncakeTpu(0x1000_0000))
    d_w = _p2p_worker(d_v, kv_cfg, d_eng, _FakeMooncakeTpu(0x5000_0000))
    try:
        for w in (p_w, d_w):
            nope = torch.zeros((nb, 4, 32), dtype=torch.int32)
            rope = torch.zeros((nb, 1, 32), dtype=torch.int32)
            idx = torch.zeros((nb, 4, 4, 16), dtype=torch.uint8)
            hca = torch.zeros((nb, 4, 4, 32), dtype=torch.uint8)
            ovf = torch.zeros((nb, 4, 32), dtype=torch.int32)
            w.register_kv_caches(
                {
                    "l0.attn": (nope, rope),
                    "l0.idx": idx,
                    "l1.attn": hca,
                    "l0.swa": nope,
                    "l1.swa": ovf,
                    "l2.swa": nope,
                    "l0.attn.compressor.state_cache": (nope, rope),
                    "l0.idx.compressor.state_cache": idx,
                    "l1.attn.compressor.state_cache": nope,
                    "l2.idx.compressor.state_cache": idx,
                }
            )
        _run_exchange(p_w, d_w, p_s.build_connector_meta(), d_meta, "dsv4-1")
        _, lp, rp, ln = d_eng.read_calls[0]
        # Group 3 skips 128B rope; group 5 coalesces 5x256B=1280B; no block 0 reads.
        assert ln == [512, 128, 256, 512, 512, 512, 512, 512, 256, 512, 1280]
        assert not (set(rp) & set(p_w._shard_addrs))
        assert not (set(lp) & set(d_w._shard_addrs))
    finally:
        d_w.shutdown()
        p_w.shutdown()

    # Recycled-page guard: non-truncated request whose g4 page 127 was recycled.
    recycled = (
        [10, 11, 12],
        [0] * 15 + [20, 21],
        [0] * 15 + [30, 31],
        [0] * 63 + [40, 41],
        [0] * 128 + [50],
        [0] * 60 + [60, 61, 62, 63, 64],
    )
    assert p_s.request_finished_all_groups(_req("dsv4-rec", 2055), recycled) == (
        False,
        {},
    )
