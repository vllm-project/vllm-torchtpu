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
"""Unit tests for TPUMooncakeConnector direct P2P disaggregated P/D transfers.

Tests scheduler handshake, partial local prefix-hit slicing, contiguous
block-run coalescing, TPU write fence gating, ZMQ control protocol (ready/done),
expiration safety, and error reporting using a FakeTransferEngine over loopback.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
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


@dataclass(frozen=True)
class _FakeShard:
    fake_addr: int
    size: int
    device: int = 0


class _FakeMooncakeTpu:
    def __init__(self, base_addr: int = 0x1000_0000):
        self._next_addr = base_addr
        self.registered_with_engine: list[tuple[object, list[list[_FakeShard]]]] = []
        self.unregistered: list[_FakeShard] = []

    def prepare(self, tensors, *, provider):
        del provider
        out = []
        for t in tensors:
            shard = _FakeShard(
                fake_addr=self._next_addr,
                size=t.numel() * t.element_size(),
                device=0,
            )
            self._next_addr += 0x1000_0000
            out.append([shard])
        return out

    def register_with_engine(self, engine, shards):
        self.registered_with_engine.append((engine, shards))
        flat = [s for group in shards for s in group]
        engine.batch_register_memory(
            [s.fake_addr for s in flat], [s.size for s in flat]
        )

    def unregister(self, shards):
        self.unregistered.extend(shards)


class _FakeTransferEngine:
    def __init__(self, rpc_port: int, fail_read: bool = False):
        self.rpc_port = rpc_port
        self.fail_read = fail_read
        self.init_args: tuple | None = None
        self.registered_addrs: list[int] = []
        self.unregistered_addrs: list[int] = []
        self.read_calls: list[tuple[str, list[int], list[int], list[int]]] = []

    def initialize(self, host, metadata_server, protocol, device_name) -> int:
        self.init_args = (host, metadata_server, protocol, device_name)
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

    def batch_transfer_sync_read(
        self,
        remote_session_id: str,
        local_addrs: list[int],
        remote_addrs: list[int],
        lengths: list[int],
    ) -> int:
        self.read_calls.append(
            (remote_session_id, list(local_addrs), list(remote_addrs), list(lengths))
        )
        return -1 if self.fail_read else 0


class _FakeFenceEvent:
    def __init__(self, retired: bool = False):
        self.retired = retired

    def query(self) -> bool:
        return self.retired

    def synchronize(self) -> None:
        self.retired = True


def _make_vllm_config(*, is_producer: bool, tp_size: int = 1, block_size: int = 64):
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            is_kv_producer=is_producer,
            kv_connector_extra_config={},
        ),
        cache_config=SimpleNamespace(block_size=block_size),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            data_parallel_rank=0,
        ),
    )


def _make_p2p_config(*, ctrl_port_base: int = 0, wait_pull_timeout_s: float = 30.0):
    return MooncakeP2PConfig(
        protocol="hp_tcp",
        metadata_server="P2PHANDSHAKE",
        device_name="",
        host_ip="127.0.0.1",
        ctrl_port_base=ctrl_port_base,
        ctrl_bind_host="127.0.0.1",
        wait_pull_timeout_s=wait_pull_timeout_s,
        ready_timeout_s=5.0,
        tent_connections=4,
        transfer_threads=2,
        remote_hosts=("127.0.0.1",),
    )


def _fake_blocks(block_ids: list[int]):
    return SimpleNamespace(get_block_ids=lambda: (list(block_ids),))


def test_scheduler_p2p_handshake_and_partial_prefix_hit():
    p_vllm_cfg = _make_vllm_config(is_producer=True, tp_size=2, block_size=64)
    with pytest.raises(ValueError, match="ctrl_port must be in"):
        parse_mooncake_p2p_config(
            p_vllm_cfg, {"local_hostname": "10.0.0.1", "ctrl_port": 0}
        )
    p_cfg = parse_mooncake_p2p_config(
        p_vllm_cfg,
        {"local_hostname": "10.0.0.1", "ctrl_port": 27600},
    )
    p_sched = TPUMooncakeConnectorScheduler(p_vllm_cfg, p_cfg)

    # 260 tokens -> num_tokens=259 across all 5 blocks (incl. partial tail).
    req_p = SimpleNamespace(
        request_id="req-1",
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        num_computed_tokens=260,
        prompt_token_ids=list(range(260)),
        kv_transfer_params=None,
    )
    delay_free, params = p_sched.request_finished(req_p, [10, 11, 12, 13, 14])
    assert delay_free is True
    assert params is not None
    assert params["num_tokens"] == 259
    assert params["remote_block_ids"] == [10, 11, 12, 13, 14]
    assert params["remote_tp_size"] == 2
    assert params["remote_ctrl_endpoints"] == [
        "tcp://10.0.0.1:27600",
        "tcp://10.0.0.1:27601",
    ]
    p_meta = p_sched.build_connector_meta()
    assert "req-1" in p_meta.reqs_to_send
    assert p_meta.reqs_to_send["req-1"].local_block_ids == [10, 11, 12, 13, 14]

    # Decode side with 128 locally cached tokens (2 blocks hit -> load 3 suffix blocks
    # covering 259 - 128 = 131 tokens, never overwriting cached blocks [1, 2]).
    d_vllm_cfg = _make_vllm_config(is_producer=False, tp_size=2, block_size=64)
    d_cfg = parse_mooncake_p2p_config(d_vllm_cfg, {"local_hostname": "10.0.0.2"})
    d_sched = TPUMooncakeConnectorScheduler(d_vllm_cfg, d_cfg)
    req_d = SimpleNamespace(
        request_id="req-1",
        prompt_token_ids=list(range(260)),
        kv_transfer_params=dict(params),
    )
    d_sched.on_new_request(req_d)
    matched, is_async = d_sched.get_num_new_matched_tokens(req_d, 128)
    assert (matched, is_async) == (131, True)

    d_sched.update_state_after_alloc(
        req_d, _fake_blocks([1, 2, 20, 21, 22]), num_external_tokens=131
    )
    d_meta = d_sched.build_connector_meta()
    load = d_meta.reqs_to_load["req-1"]
    assert load.release_only is False
    assert load.local_block_ids == [20, 21, 22]
    assert load.remote_block_ids == [12, 13, 14]

    # Backwards compatibility: legacy params omitting num_tokens still slice
    # full-block suffixes cleanly.
    legacy_params = {
        "uuid": 777,
        "remote_block_ids": [10, 11, 12, 13],
        "remote_ctrl_endpoints": [
            "tcp://10.0.0.1:27600",
            "tcp://10.0.0.1:27601",
        ],
        "remote_tp_size": 2,
    }
    req_legacy = SimpleNamespace(
        request_id="req-legacy",
        prompt_token_ids=list(range(260)),
        kv_transfer_params=legacy_params,
    )
    assert d_sched.get_num_new_matched_tokens(req_legacy, 128) == (128, True)
    d_sched.update_state_after_alloc(
        req_legacy, _fake_blocks([1, 2, 20, 21]), num_external_tokens=128
    )
    legacy_load = d_sched.build_connector_meta().reqs_to_load["req-legacy"]
    assert legacy_load.local_block_ids == [20, 21]
    assert legacy_load.remote_block_ids == [12, 13]


def test_scheduler_rejects_mismatched_tp_size_and_handles_full_local_hit():
    d_vllm_cfg = _make_vllm_config(is_producer=False, tp_size=2, block_size=64)
    d_cfg = parse_mooncake_p2p_config(d_vllm_cfg, {"local_hostname": "10.0.0.2"})
    d_sched = TPUMooncakeConnectorScheduler(d_vllm_cfg, d_cfg)

    bad_req = SimpleNamespace(
        request_id="req-bad",
        prompt_token_ids=list(range(128)),
        kv_transfer_params={
            "uuid": 123,
            "remote_block_ids": [0, 1],
            "remote_ctrl_endpoints": ["tcp://10.0.0.1:27600"],
            "remote_tp_size": 1,
        },
    )
    assert d_sched.get_num_new_matched_tokens(bad_req, 0) == (0, False)

    # Full local prefix hit -> release_only notify with report_completion=False.
    hit_req = SimpleNamespace(
        request_id="req-hit",
        prompt_token_ids=list(range(128)),
        kv_transfer_params={
            "uuid": 456,
            "remote_block_ids": [0, 1],
            "remote_ctrl_endpoints": [
                "tcp://10.0.0.1:27600",
                "tcp://10.0.0.1:27601",
            ],
            "remote_tp_size": 2,
        },
    )
    assert d_sched.get_num_new_matched_tokens(hit_req, 128) == (0, False)
    d_sched.update_state_after_alloc(hit_req, _fake_blocks([4, 5]), 0)
    meta = d_sched.build_connector_meta()
    assert meta.reqs_to_load["req-hit"].release_only is True
    assert meta.reqs_to_load["req-hit"].report_completion is False


def test_worker_p2p_fenced_pull_coalescing_and_release(monkeypatch):
    fence_events: list[_FakeFenceEvent] = []
    monkeypatch.setattr(mc_utils, "enqueue_pool_writes", lambda tensors: None)
    monkeypatch.setattr(
        mc_utils,
        "record_fence_event",
        lambda: (
            fence_events.append(_FakeFenceEvent(retired=False)) or fence_events[-1]
        ),
    )
    monkeypatch.setattr(mc_utils, "event_is_retired", lambda ev: ev.query())

    p_engine = _FakeTransferEngine(rpc_port=15001)
    d_engine = _FakeTransferEngine(rpc_port=15002)
    p_tpu = _FakeMooncakeTpu(base_addr=0x1000_0000)
    d_tpu = _FakeMooncakeTpu(base_addr=0x5000_0000)

    kv_cfg = SimpleNamespace(num_blocks=8)
    p_worker = TPUMooncakeConnectorWorker(
        _make_vllm_config(is_producer=True, tp_size=1),
        kv_cfg,
        _make_p2p_config(ctrl_port_base=0),
        tp_rank=0,
        tp_size=1,
        engine_factory=lambda: p_engine,
        provider=object(),
        mc_tpu_module=p_tpu,
    )
    d_worker = TPUMooncakeConnectorWorker(
        _make_vllm_config(is_producer=False, tp_size=1),
        kv_cfg,
        _make_p2p_config(ctrl_port_base=0),
        tp_rank=0,
        tp_size=1,
        engine_factory=lambda: d_engine,
        provider=object(),
        mc_tpu_module=d_tpu,
    )

    try:
        p_pool = torch.zeros(8, 128, dtype=torch.int8)
        d_pool = torch.zeros(8, 128, dtype=torch.int8)
        p_worker.register_kv_caches({"layer.0": p_pool})
        d_worker.register_kv_caches({"layer.0": d_pool})

        hs = p_worker.get_handshake_metadata()
        assert hs is not None
        assert hs.session_id == "127.0.0.1:15001"
        assert hs.ctrl_endpoint.startswith("tcp://127.0.0.1:")

        # Start Decode pull FIRST (testing out-of-band registration race + fence wait).
        d_worker.process_send_load(
            MooncakeP2PMetadata(
                reqs_to_load={
                    "req-race": MooncakeP2PLoadMeta(
                        uuid=999,
                        local_block_ids=[2, 3, 4, 7],
                        remote_block_ids=[0, 1, 2, 5],
                        remote_ctrl_endpoints=[hs.ctrl_endpoint],
                    )
                }
            )
        )

        # Register send on Producer with fence unretired: pull must wait.
        p_worker.process_send_load(
            MooncakeP2PMetadata(
                reqs_to_send={
                    "req-race": MooncakeP2PSendMeta(
                        uuid=999,
                        local_block_ids=[0, 1, 2, 5],
                        expiration_time=time.time() + 30.0,
                    )
                }
            )
        )
        time.sleep(0.05)
        assert d_engine.read_calls == []

        # Retire TPU fence -> Producer releases ready -> Decode pulls and sends done.
        fence_events[0].retired = True
        deadline = time.monotonic() + 5.0
        d_done: set[str] = set()
        p_done: set[str] = set()
        while (not d_done or not p_done) and time.monotonic() < deadline:
            p_res = p_worker.get_transfer_results(set())
            d_res = d_worker.get_transfer_results(set())
            p_done.update(p_res.finished_sending)
            d_done.update(d_res.finished_recving)
            assert not d_res.failed_recving
            time.sleep(0.01)

        assert d_done == {"req-race"}
        assert p_done == {"req-race"}

        # Verify coalescing: 4 blocks [(0->2, 1->3, 2->4), (5->7)] -> 2 TENT spans.
        assert len(d_engine.read_calls) == 1
        session, local_ptrs, remote_ptrs, lengths = d_engine.read_calls[0]
        assert session == "127.0.0.1:15001"
        assert local_ptrs == [0x5000_0000 + 2 * 128, 0x5000_0000 + 7 * 128]
        assert remote_ptrs == [0x1000_0000 + 0 * 128, 0x1000_0000 + 5 * 128]
        assert lengths == [3 * 128, 128]

        d_stats = d_worker.get_transfer_stats()
        assert d_stats["pulls_attempted"] == 1
        assert d_stats["pulls_succeeded"] == 1
        assert d_stats["pulls_failed"] == 0
        assert d_stats["pull_blocks"] == 4
        assert d_stats["pull_bytes"] == 4 * 128
        assert d_stats["pull_spans"] == 2
        p_stats = p_worker.get_transfer_stats()
        assert p_stats["sends_registered"] == 1
        assert p_stats["sends_completed"] == 1
        assert p_stats["sends_expired"] == 0
    finally:
        d_worker.shutdown()
        p_worker.shutdown()

    assert len(p_engine.unregistered_addrs) == 1
    assert len(d_engine.unregistered_addrs) == 1
    assert len(p_tpu.unregistered) == 1
    assert len(d_tpu.unregistered) == 1


def test_worker_p2p_transfer_failure_and_producer_ttl_expiry(monkeypatch):
    monkeypatch.setattr(mc_utils, "enqueue_pool_writes", lambda tensors: None)
    monkeypatch.setattr(
        mc_utils, "record_fence_event", lambda: _FakeFenceEvent(retired=True)
    )
    monkeypatch.setattr(mc_utils, "event_is_retired", lambda ev: True)

    p_engine = _FakeTransferEngine(rpc_port=15011)
    d_engine = _FakeTransferEngine(rpc_port=15012, fail_read=True)
    kv_cfg = SimpleNamespace(num_blocks=4)

    p_worker = TPUMooncakeConnectorWorker(
        _make_vllm_config(is_producer=True),
        kv_cfg,
        _make_p2p_config(ctrl_port_base=0, wait_pull_timeout_s=0.05),
        tp_rank=0,
        tp_size=1,
        engine_factory=lambda: p_engine,
        provider=object(),
        mc_tpu_module=_FakeMooncakeTpu(0x1000_0000),
    )
    d_worker = TPUMooncakeConnectorWorker(
        _make_vllm_config(is_producer=False),
        kv_cfg,
        _make_p2p_config(ctrl_port_base=0),
        tp_rank=0,
        tp_size=1,
        engine_factory=lambda: d_engine,
        provider=object(),
        mc_tpu_module=_FakeMooncakeTpu(0x5000_0000),
    )

    try:
        pool = torch.zeros(4, 64, dtype=torch.int8)
        p_worker.register_kv_caches({"layer.0": pool})
        d_worker.register_kv_caches({"layer.0": torch.zeros(4, 64, dtype=torch.int8)})
        hs = p_worker.get_handshake_metadata()
        assert hs is not None

        # Failed read still notifies producer to free blocks and reports failed_recving.
        p_worker.process_send_load(
            MooncakeP2PMetadata(
                reqs_to_send={
                    "req-err": MooncakeP2PSendMeta(
                        uuid=101,
                        local_block_ids=[0, 1],
                        expiration_time=time.time() + 30.0,
                    )
                }
            )
        )
        d_worker.process_send_load(
            MooncakeP2PMetadata(
                reqs_to_load={
                    "req-err": MooncakeP2PLoadMeta(
                        uuid=101,
                        local_block_ids=[0, 1],
                        remote_block_ids=[0, 1],
                        remote_ctrl_endpoints=[hs.ctrl_endpoint],
                    )
                }
            ),
            wait_for_completion=True,
        )
        d_res = d_worker.get_transfer_results(set())
        assert d_res.finished_recving == {"req-err"}
        assert d_res.failed_recving == {"req-err"}

        p_res = p_worker.get_transfer_results(set())
        assert p_res.finished_sending == {"req-err"}

        # Abandoned send expires past TTL so Producer never leaks HBM blocks.
        p_worker.process_send_load(
            MooncakeP2PMetadata(
                reqs_to_send={
                    "req-expire": MooncakeP2PSendMeta(
                        uuid=202,
                        local_block_ids=[2],
                        expiration_time=time.time() - 1.0,
                    )
                }
            )
        )
        exp_res = p_worker.get_transfer_results(set())
        assert exp_res.finished_sending == {"req-expire"}
        assert d_worker.get_transfer_stats()["pulls_failed"] == 1
        assert p_worker.get_transfer_stats()["sends_expired"] == 1
    finally:
        d_worker.shutdown()
        p_worker.shutdown()


def _make_hybrid_kv_cache_config(
    num_blocks: int = 8,
    block_size: int = 16,
    num_speculative_blocks: int = 0,
):
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheGroupSpec,
        MambaSpec,
    )

    fa_spec = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=32,
        dtype=torch.float16,
    )
    mamba_spec = MambaSpec(
        shapes=((3, 32), (2, 16, 16)),
        dtypes=(torch.float32, torch.float32),
        block_size=block_size,
        mamba_cache_mode="align",
        num_speculative_blocks=num_speculative_blocks,
    )
    return SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=["attn.0"], kv_cache_spec=fa_spec),
            KVCacheGroupSpec(
                layer_names=["mamba.0", "mamba.1", "mamba.2"],
                kv_cache_spec=mamba_spec,
            ),
        ],
        prefix_cacheable_group_ids=(0, 1),
        hisparse_host_num_blocks=None,
    )


def test_hybrid_scheduler_truncation_partial_tail_and_mamba_handoff():
    kv_cfg = _make_hybrid_kv_cache_config(
        num_blocks=16, block_size=16, num_speculative_blocks=1
    )
    p_vllm_cfg = _make_vllm_config(is_producer=True, tp_size=2, block_size=16)
    d_vllm_cfg = _make_vllm_config(is_producer=False, tp_size=2, block_size=16)
    p_cfg = parse_mooncake_p2p_config(
        p_vllm_cfg, {"local_hostname": "10.0.0.1", "ctrl_port": 27600}
    )
    d_cfg = parse_mooncake_p2p_config(d_vllm_cfg, {"local_hostname": "10.0.0.2"})
    p_sched = TPUMooncakeConnectorScheduler(p_vllm_cfg, p_cfg, kv_cache_config=kv_cfg)
    d_sched = TPUMooncakeConnectorScheduler(d_vllm_cfg, d_cfg, kv_cache_config=kv_cfg)

    def _fake_grouped_blocks(groups: tuple[list[int], ...]):
        return SimpleNamespace(get_block_ids=lambda: groups)

    # 1. Producer on_new_request truncates the final prompt token (35 -> 34).
    p_req = SimpleNamespace(
        request_id="req-hyb-1",
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        prompt_token_ids=list(range(35)),
        _all_token_ids=list(range(35)),
        num_prompt_tokens=35,
        num_computed_tokens=34,
        kv_transfer_params=None,
    )
    p_sched.on_new_request(p_req)
    assert p_req.num_prompt_tokens == 34
    assert len(p_req.prompt_token_ids) == 34
    assert p_req.kv_transfer_params is not None
    assert p_req.kv_transfer_params["_p_side_truncated"] is True
    assert p_req.kv_transfer_params["_p_side_next_prompt_token_id"] == 34

    # 2. Producer publishes all ceil(34/16)=3 FA blocks (incl. partial tail)
    # and committed Mamba block at -(num_spec_blocks + 1) = -2 (block 21).
    delay_free, params = p_sched.request_finished_all_groups(
        p_req, ([10, 11, 12, 13], [20, 21, 22])
    )
    assert delay_free is True
    assert params is not None
    assert params["num_tokens"] == 34
    assert params["remote_block_ids"] == [10, 11, 12]
    assert params["remote_group_block_ids"] == {"0": [10, 11, 12], "1": [21]}
    assert d_sched.get_loaded_kv_cache_group_ids(p_req) == (0, 1)

    # 3. Cold decode pulls all 3 FA blocks + committed Mamba slot (-2 -> block 5).
    d_req = SimpleNamespace(
        request_id="req-hyb-1",
        prompt_token_ids=list(range(35)),
        num_prompt_tokens=35,
        kv_transfer_params=dict(params),
    )
    d_sched.on_new_request(d_req)
    matched, load_async = d_sched.get_num_new_matched_tokens(d_req, 0)
    assert (matched, load_async) == (34, True)
    d_sched.update_state_after_alloc(
        d_req, _fake_grouped_blocks(([0, 1, 2], [4, 5, 6])), 34
    )
    meta = d_sched.build_connector_meta()
    load_meta = meta.reqs_to_load["req-hyb-1"]
    assert load_meta.release_only is False
    assert load_meta.group_transfers == [
        (0, [0, 1, 2], [10, 11, 12]),
        (1, [5], [21]),
    ]

    # 4. Partial decode local prefix hit (16 tokens): skips FA block 0, pulls
    # suffix FA blocks [1, 2] + committed Mamba slot [8].
    d_req_hit = SimpleNamespace(
        request_id="req-hyb-2",
        prompt_token_ids=list(range(35)),
        num_prompt_tokens=35,
        kv_transfer_params=dict(params),
    )
    matched_hit, load_async_hit = d_sched.get_num_new_matched_tokens(d_req_hit, 16)
    assert (matched_hit, load_async_hit) == (18, True)
    d_sched.update_state_after_alloc(
        d_req_hit, _fake_grouped_blocks(([99, 1, 2], [7, 8, 9])), 18
    )
    meta_hit = d_sched.build_connector_meta()
    assert meta_hit.reqs_to_load["req-hyb-2"].group_transfers == [
        (0, [1, 2], [11, 12]),
        (1, [8], [21]),
    ]

    # 5. Missing remote_group_block_ids is rejected on hybrid consumer.
    bad_params = dict(params)
    bad_params.pop("remote_group_block_ids")
    d_req_bad = SimpleNamespace(
        request_id="req-hyb-bad",
        prompt_token_ids=list(range(35)),
        num_prompt_tokens=35,
        kv_transfer_params=bad_params,
    )
    assert d_sched.get_num_new_matched_tokens(d_req_bad, 0) == (0, False)


def test_hybrid_worker_group_scoped_p2p_and_offload_coexistence(monkeypatch):
    from vllm.v1.kv_offload.base import (
        CanonicalKVCacheRef,
        CanonicalKVCaches,
        CanonicalKVCacheTensor,
    )

    from vllm_torchtpu.offload.mooncake_store import (
        MooncakeOffloadConfig,
        MooncakeStoreOffloadingWorker,
    )

    monkeypatch.setattr(mc_utils, "enqueue_pool_writes", lambda tensors: None)
    monkeypatch.setattr(
        mc_utils, "record_fence_event", lambda: _FakeFenceEvent(retired=True)
    )
    monkeypatch.setattr(mc_utils, "event_is_retired", lambda ev: True)

    class _CountingMooncakeTpu(_FakeMooncakeTpu):
        def __init__(self, base_addr: int):
            super().__init__(base_addr=base_addr)
            self.prepare_calls = 0

        def prepare(self, tensors, *, provider):
            self.prepare_calls += 1
            return super().prepare(tensors, provider=provider)

    class _MinimalStore:
        def __init__(self):
            self.registered: dict[int, int] = {}
            self.unregistered: list[int] = []
            self.closed = False

        def register_buffer(self, addr: int, size: int) -> int:
            self.registered[addr] = size
            return 0

        def unregister_buffer(self, addr: int) -> int:
            self.unregistered.append(addr)
            return 0

        def close(self) -> None:
            self.closed = True

    kv_cfg = _make_hybrid_kv_cache_config(num_blocks=8, block_size=16)
    p_tpu = _CountingMooncakeTpu(0x1000_0000)
    d_tpu = _CountingMooncakeTpu(0x5000_0000)
    p_provider = object()
    d_provider = object()
    p_engine = _FakeTransferEngine(rpc_port=15101)
    d_engine = _FakeTransferEngine(rpc_port=15102)
    offload_store = _MinimalStore()

    p_worker = TPUMooncakeConnectorWorker(
        _make_vllm_config(is_producer=True, block_size=16),
        kv_cfg,
        _make_p2p_config(ctrl_port_base=0),
        tp_rank=0,
        tp_size=1,
        engine_factory=lambda: p_engine,
        provider=p_provider,
        mc_tpu_module=p_tpu,
    )
    d_worker = TPUMooncakeConnectorWorker(
        _make_vllm_config(is_producer=False, block_size=16),
        kv_cfg,
        _make_p2p_config(ctrl_port_base=0),
        tp_rank=0,
        tp_size=1,
        engine_factory=lambda: d_engine,
        provider=d_provider,
        mc_tpu_module=d_tpu,
    )

    p_pools = [torch.zeros(8, 64, dtype=torch.int8) for _ in range(3)]
    d_pools = [torch.zeros(8, 64, dtype=torch.int8) for _ in range(3)]
    p_kv = {
        "attn.0": p_pools[0].view(8, 2, 32),
        "mamba.0": [p_pools[0]],
        "mamba.1": [p_pools[1]],
        "mamba.2": [p_pools[2]],
    }
    d_kv = {
        "attn.0": d_pools[0].view(8, 2, 32),
        "mamba.0": [d_pools[0]],
        "mamba.1": [d_pools[1]],
        "mamba.2": [d_pools[2]],
    }

    offload_worker = None
    try:
        p_worker.register_kv_caches(p_kv)
        d_worker.register_kv_caches(d_kv)

        # Coexisting MooncakeStoreOffloadingWorker on the exact same Producer UBP
        # storages shares the TPU shard export without double-calling prepare().
        canonical_p = CanonicalKVCaches(
            tensors=[CanonicalKVCacheTensor(t, 64) for t in p_pools],
            group_data_refs=[
                [CanonicalKVCacheRef(0, 64)],
                [CanonicalKVCacheRef(i, 64) for i in range(3)],
            ],
        )
        offload_worker = MooncakeStoreOffloadingWorker(
            canonical_p,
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
            key_prefix="mc_coexist",
            rank=0,
            group_ids=(0, 1),
            store=offload_store,
            provider=p_provider,
            mc_tpu_module=p_tpu,
        )
        assert p_tpu.prepare_calls == 1
        assert list(offload_store.registered.keys()) == p_worker._shard_addrs

        hs = p_worker.get_handshake_metadata()
        assert hs is not None
        p_worker.process_send_load(
            MooncakeP2PMetadata(
                reqs_to_send={
                    "req-hyb-w": MooncakeP2PSendMeta(
                        uuid=777,
                        local_block_ids=[0, 1, 5],
                        expiration_time=time.time() + 30.0,
                    )
                }
            )
        )
        d_worker.process_send_load(
            MooncakeP2PMetadata(
                reqs_to_load={
                    "req-hyb-w": MooncakeP2PLoadMeta(
                        uuid=777,
                        local_block_ids=[2, 3],
                        remote_block_ids=[0, 1],
                        remote_ctrl_endpoints=[hs.ctrl_endpoint],
                        group_transfers=[(0, [2, 3], [0, 1]), (1, [6], [5])],
                    )
                }
            ),
            wait_for_completion=True,
        )

        assert d_worker.get_transfer_results(set()).finished_recving == {"req-hyb-w"}
        assert p_worker.get_transfer_results(set()).finished_sending == {"req-hyb-w"}

        # Single batched read: 1 coalesced span for FA (pool 0 only, 2*64B) +
        # 3 spans for Mamba (pools 0..2, 64B each) = 4 spans, 320B total.
        assert len(d_engine.read_calls) == 1
        _, local_ptrs, remote_ptrs, lengths = d_engine.read_calls[0]
        assert len(local_ptrs) == 4
        assert lengths == [128, 64, 64, 64]
        assert sum(lengths) == 320
        assert local_ptrs[0] == d_worker._shard_addrs[0] + 2 * 64
        assert remote_ptrs[0] == p_worker._shard_addrs[0] + 0 * 64
        for pool_idx in range(3):
            assert local_ptrs[1 + pool_idx] == d_worker._shard_addrs[pool_idx] + 6 * 64
            assert remote_ptrs[1 + pool_idx] == p_worker._shard_addrs[pool_idx] + 5 * 64
    finally:
        d_worker.shutdown()
        p_worker.shutdown()
        # Offload worker still holds a ref to p_tpu shards until it shuts down.
        if offload_worker is not None:
            assert p_tpu.unregistered == []
            offload_worker.shutdown()
    assert len(p_tpu.unregistered) == 3
    assert len(d_tpu.unregistered) == 3


def test_tpu_multi_connector_composes_mooncake_p2p_and_offload(monkeypatch):
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
        TPUMultiConnector,
    )
    from vllm_torchtpu.offload import mooncake_store as mc_store_mod

    class _FakeManagerStore:
        def setup(self, *args) -> int:
            return 0

        def batch_is_exist(self, keys: list[str]) -> list[int]:
            return [0] * len(keys)

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        mc_store_mod, "_create_default_store", lambda: _FakeManagerStore()
    )

    hybrid_ns = _make_hybrid_kv_cache_config(num_blocks=8, block_size=16)
    kv_cfg = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=hybrid_ns.kv_cache_groups,
    )
    multi_mod = "vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector"
    p2p_mod = "vllm_torchtpu.distributed.kv_transfer.mooncake_connector"
    offload_mod = "vllm_torchtpu.offload.mooncake_connector"
    multi_ktc = KVTransferConfig(
        kv_connector="TPUMultiConnector",
        kv_connector_module_path=multi_mod,
        kv_role="kv_producer",
        engine_id="mc-multi-test",
        kv_connector_extra_config={
            "connectors": [
                {
                    "kv_connector": "TPUMooncakeConnector",
                    "kv_connector_module_path": p2p_mod,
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
    vllm_cfg = SimpleNamespace(
        kv_transfer_config=multi_ktc,
        kv_events_config=SimpleNamespace(enable_kv_cache_events=False),
        cache_config=SimpleNamespace(
            block_size=16,
            cache_dtype="fp8",
            enable_prefix_caching=True,
            prefix_match_unit=None,
            prefix_cache_retention_interval=0,
            mamba_cache_mode="align",
            kv_cache_layout="HND",
        ),
        model_config=SimpleNamespace(
            model="Qwen/Qwen3.5-35B-A3B-FP8",
            dtype="bfloat16",
            max_model_len=4096,
            use_mla=False,
            get_total_num_kv_heads=lambda: 2,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_size=1,
            data_parallel_rank=0,
            data_parallel_index=0,
            data_parallel_rank_local=0,
            world_size=1,
            rank=0,
            distributed_executor_backend="mp",
            nnodes_within_dp=1,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        speculative_config=None,
        use_v2_model_runner=False,
    )

    assert TPUMultiConnector.all_children_support_hma(multi_ktc) is True
    assert TPUMultiConnector.get_required_kvcache_layout(vllm_cfg) is None

    multi = TPUMultiConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    try:
        assert multi.get_finished_count() is None
        assert multi.has_pending_push_work() is False

        req = SimpleNamespace(
            request_id="req-multi-1",
            status=RequestStatus.FINISHED_LENGTH_CAPPED,
            prompt_token_ids=list(range(35)),
            _all_token_ids=list(range(35)),
            num_prompt_tokens=35,
            num_computed_tokens=34,
            block_hashes=[b"\x01" * 32, b"\x02" * 32],
            kv_transfer_params=None,
            kv_hints=None,
            skip_reading_prefix_cache=False,
            lora_request=None,
        )
        multi.on_new_request(req)
        assert req.num_prompt_tokens == 34

        delay_free, params = multi.request_finished_all_groups(req, ([1, 2, 3], [4, 5]))
        assert delay_free is True
        assert params is not None
        assert params["num_tokens"] == 34
        assert params["remote_group_block_ids"] == {"0": [1, 2, 3], "1": [5]}
        assert multi.has_pending_push_work() is True
    finally:
        multi.shutdown()


def test_qwen35_four_group_ubp_base_shape_p2p_and_offload(monkeypatch):
    """Exact live Qwen3.5 UBP layout: 3 MambaSpec groups (0..2) + 1 FullAttention
    group (3) sharing 10 raw pools of shape (4*num_blocks, 2, 4, 4, 8)."""
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheGroupSpec,
        MambaSpec,
    )
    from vllm.v1.kv_offload.base import CanonicalKVCaches

    from vllm_torchtpu.offload.mooncake_connector import TPUMooncakeOffloadingConnector
    from vllm_torchtpu.offload.mooncake_store import (
        MooncakeOffloadConfig,
        MooncakeStoreOffloadingWorker,
    )

    monkeypatch.setattr(mc_utils, "enqueue_pool_writes", lambda tensors: None)
    monkeypatch.setattr(
        mc_utils, "record_fence_event", lambda: _FakeFenceEvent(retired=True)
    )
    monkeypatch.setattr(mc_utils, "event_is_retired", lambda ev: True)

    num_blocks = 16
    block_size = 16
    raw_shape = (num_blocks * 4, 2, 4, 4, 8)  # 4 physical sub-blocks/logical block
    page_size_bytes = 4 * 2 * 4 * 4 * 8  # 1024 B/logical block

    fa_spec = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=32,
        dtype=torch.float16,
    )
    mamba_spec = MambaSpec(
        shapes=((3, 32), (2, 16, 16)),
        dtypes=(torch.float32, torch.float32),
        block_size=block_size,
        mamba_cache_mode="align",
        num_speculative_blocks=0,
    )
    kv_cfg = SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=[f"mamba.g0.{i}" for i in range(10)],
                kv_cache_spec=mamba_spec,
            ),
            KVCacheGroupSpec(
                layer_names=[f"mamba.g1.{i}" for i in range(10)],
                kv_cache_spec=mamba_spec,
            ),
            KVCacheGroupSpec(
                layer_names=[f"mamba.g2.{i}" for i in range(10)],
                kv_cache_spec=mamba_spec,
            ),
            KVCacheGroupSpec(
                layer_names=[f"attn.{i}" for i in range(10)],
                kv_cache_spec=fa_spec,
            ),
        ],
        prefix_cacheable_group_ids=(0, 1, 2, 3),
        hisparse_host_num_blocks=None,
    )

    def _make_ubp_kv_caches():
        raws = [torch.zeros(raw_shape, dtype=torch.int8) for _ in range(10)]
        kv: dict[str, torch.Tensor] = {}
        for g in range(3):
            for i in range(10):
                kv[f"mamba.g{g}.{i}"] = raws[i]
        for i in range(10):
            kv[f"attn.{i}"] = raws[i]
        return raws, kv

    class _ShapeCheckingMooncakeTpu(_FakeMooncakeTpu):
        def __init__(self, base_addr: int):
            super().__init__(base_addr=base_addr)
            self.prepared_shapes: list[tuple[int, ...]] = []
            self.prepare_calls = 0

        def prepare(self, tensors, *, provider):
            self.prepare_calls += 1
            for t in tensors:
                assert t.shape == raw_shape, (
                    f"Expected layout-preserving base shape {raw_shape}, got {t.shape}"
                )
                self.prepared_shapes.append(tuple(t.shape))
            return super().prepare(tensors, provider=provider)

    class _MinimalStore:
        def __init__(self):
            self.registered: dict[int, int] = {}

        def register_buffer(self, addr: int, size: int) -> int:
            self.registered[addr] = size
            return 0

        def unregister_buffer(self, addr: int) -> int:
            return 0

        def close(self) -> None:
            pass

    p_vllm_cfg = _make_vllm_config(is_producer=True, tp_size=1, block_size=block_size)
    d_vllm_cfg = _make_vllm_config(is_producer=False, tp_size=1, block_size=block_size)
    p_sched = TPUMooncakeConnectorScheduler(
        p_vllm_cfg,
        parse_mooncake_p2p_config(
            p_vllm_cfg, {"local_hostname": "127.0.0.1", "ctrl_port": 27600}
        ),
        kv_cache_config=kv_cfg,
    )
    d_sched = TPUMooncakeConnectorScheduler(
        d_vllm_cfg,
        parse_mooncake_p2p_config(d_vllm_cfg, {"local_hostname": "127.0.0.1"}),
        kv_cache_config=kv_cfg,
    )

    p_req = SimpleNamespace(
        request_id="req-qwen35",
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        prompt_token_ids=list(range(35)),
        _all_token_ids=list(range(35)),
        num_prompt_tokens=35,
        num_computed_tokens=34,
        kv_transfer_params=None,
    )
    p_sched.on_new_request(p_req)
    assert p_req.num_prompt_tokens == 34

    # Block tables ordered as (mamba0, mamba1, mamba2, full_attn).
    delay_free, params = p_sched.request_finished_all_groups(
        p_req, ([1], [2], [3], [4, 5, 6])
    )
    assert delay_free is True
    assert params is not None
    assert params["num_tokens"] == 34
    assert params["remote_block_ids"] == [4, 5, 6]
    assert params["remote_group_block_ids"] == {
        "0": [1],
        "1": [2],
        "2": [3],
        "3": [4, 5, 6],
    }

    d_req = SimpleNamespace(
        request_id="req-qwen35",
        prompt_token_ids=list(range(35)),
        num_prompt_tokens=35,
        kv_transfer_params=dict(params),
    )
    assert d_sched.get_num_new_matched_tokens(d_req, 0) == (34, True)
    d_sched.update_state_after_alloc(
        d_req,
        SimpleNamespace(get_block_ids=lambda: ([10], [11], [12], [7, 8, 9])),
        34,
    )
    d_meta = d_sched.build_connector_meta()
    assert d_meta.reqs_to_load["req-qwen35"].group_transfers == [
        (3, [7, 8, 9], [4, 5, 6]),
        (0, [10], [1]),
        (1, [11], [2]),
        (2, [12], [3]),
    ]

    p_tpu = _ShapeCheckingMooncakeTpu(0x1000_0000)
    d_tpu = _ShapeCheckingMooncakeTpu(0x5000_0000)
    p_provider = object()
    p_engine = _FakeTransferEngine(rpc_port=15201)
    d_engine = _FakeTransferEngine(rpc_port=15202)
    p_worker = TPUMooncakeConnectorWorker(
        p_vllm_cfg,
        kv_cfg,
        _make_p2p_config(ctrl_port_base=0),
        tp_rank=0,
        tp_size=1,
        engine_factory=lambda: p_engine,
        provider=p_provider,
        mc_tpu_module=p_tpu,
    )
    d_worker = TPUMooncakeConnectorWorker(
        d_vllm_cfg,
        kv_cfg,
        _make_p2p_config(ctrl_port_base=0),
        tp_rank=0,
        tp_size=1,
        engine_factory=lambda: d_engine,
        provider=object(),
        mc_tpu_module=d_tpu,
    )

    _, p_kv = _make_ubp_kv_caches()
    _, d_kv = _make_ubp_kv_caches()
    offload_worker = None
    try:
        p_worker.register_kv_caches(p_kv)
        d_worker.register_kv_caches(d_kv)
        assert p_tpu.prepare_calls == 1
        assert len(p_tpu.prepared_shapes) == 10
        assert len(d_tpu.prepared_shapes) == 10

        # Coexisting TPUMooncakeOffloadingConnector exports the exact same
        # base-shaped tensors and shares p_tpu's export without re-preparing.
        captured: list[CanonicalKVCaches] = []
        offload_store = _MinimalStore()

        def _init_offload(canonical: CanonicalKVCaches) -> None:
            nonlocal offload_worker
            captured.append(canonical)
            offload_worker = MooncakeStoreOffloadingWorker(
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
                key_prefix="mc_qwen35",
                rank=0,
                group_ids=(0, 1, 2, 3),
                store=offload_store,
                provider=p_provider,
                mc_tpu_module=p_tpu,
            )

        offload_conn = object.__new__(TPUMooncakeOffloadingConnector)
        offload_conn.connector_worker = SimpleNamespace(  # type: ignore[assignment]
            kv_cache_config=kv_cfg,
            _init_worker=_init_offload,
        )
        offload_conn.register_kv_caches(p_kv)
        assert p_tpu.prepare_calls == 1
        assert all(t.tensor.shape == raw_shape for t in captured[0].tensors)
        assert all(t.page_size_bytes == page_size_bytes for t in captured[0].tensors)

        # Execute end-to-end 4-group P2P pull using scheduler-built load meta.
        hs = p_worker.get_handshake_metadata()
        assert hs is not None
        p_meta = p_sched.build_connector_meta()
        p_worker.process_send_load(p_meta)
        load_meta = d_meta.reqs_to_load["req-qwen35"]
        load_meta.remote_ctrl_endpoints = [hs.ctrl_endpoint]
        d_worker.process_send_load(d_meta, wait_for_completion=True)
        assert d_worker.get_transfer_results(set()).finished_recving == {"req-qwen35"}
        assert p_worker.get_transfer_results(set()).finished_sending == {"req-qwen35"}

        # 1 batched read across 10 pools x (1 coalesced FA span of 3 blocks +
        # 3 Mamba 1-block spans) = 40 spans, 6 blocks x 10 pools x 1024 B = 61,440 B.
        assert len(d_engine.read_calls) == 1
        _, local_ptrs, remote_ptrs, lengths = d_engine.read_calls[0]
        assert len(local_ptrs) == 40
        assert sum(lengths) == 6 * 10 * page_size_bytes
    finally:
        d_worker.shutdown()
        p_worker.shutdown()
        if offload_worker is not None:
            offload_worker.shutdown()


def test_dp8_tp1_port_isolation_and_cross_dp_mla_p2p_transfer(monkeypatch):
    monkeypatch.setattr(mc_utils, "enqueue_pool_writes", lambda tensors: None)
    monkeypatch.setattr(
        mc_utils, "record_fence_event", lambda: _FakeFenceEvent(retired=True)
    )
    monkeypatch.setattr(mc_utils, "event_is_retired", lambda ev: True)

    def _make_dp_cfg(
        *,
        is_producer: bool,
        dp_rank: int,
        dp_size: int = 8,
        dp_size_local: int = 8,
        dp_rank_local: int | None = None,
        block_size: int = 128,
    ):
        return SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                is_kv_producer=is_producer,
                kv_connector_extra_config={},
            ),
            cache_config=SimpleNamespace(block_size=block_size),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                data_parallel_size=dp_size,
                data_parallel_size_local=dp_size_local,
                data_parallel_rank=dp_rank,
                data_parallel_rank_local=dp_rank_local,
            ),
        )

    # Single-host DP=8, TP=1: all 8 local DP ranks get distinct ZMQ ctrl ports.
    single_host_ports = []
    for dp_r in range(8):
        vcfg = _make_dp_cfg(is_producer=True, dp_rank=dp_r, dp_rank_local=dp_r)
        p2p_cfg = parse_mooncake_p2p_config(
            vcfg, {"local_hostname": "10.0.0.1", "ctrl_port": 27600}
        )
        sched = TPUMooncakeConnectorScheduler(vcfg, p2p_cfg)
        assert len(sched.ctrl_endpoints) == 1
        single_host_ports.append(sched.ctrl_endpoints[0])
    assert single_host_ports == [f"tcp://10.0.0.1:{27600 + r}" for r in range(8)]

    # Multi-host DP=16, DP_local=8, TP=1: host 1 dp_rank=10 wraps to local offset 2.
    multihost_cfg = _make_dp_cfg(
        is_producer=True, dp_rank=10, dp_size=16, dp_size_local=8, dp_rank_local=None
    )
    mh_p2p_cfg = parse_mooncake_p2p_config(
        multihost_cfg, {"local_hostname": "10.0.0.2", "ctrl_port": 27600}
    )
    mh_sched = TPUMooncakeConnectorScheduler(multihost_cfg, mh_p2p_cfg)
    assert mh_sched.ctrl_endpoints == ["tcp://10.0.0.2:27602"]

    # Cross-DP P2P: Prefill DP rank 2 -> Decode DP rank 5 with GLM-5.2 MLA
    # (nope, rope) + DSA indexer caches wrapped in UniformTypeKVCacheSpecs.
    num_blocks = 8
    mla_group_spec = SimpleNamespace(
        block_size=128,
        kv_cache_specs={
            "layers.0.attn": SimpleNamespace(block_size=128, sliding_window=None),
            "layers.0.indexer.k_cache": SimpleNamespace(
                block_size=128, sliding_window=None
            ),
        },
    )
    kv_cfg = SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_spec=mla_group_spec,
                layer_names=["layers.0.attn", "layers.0.indexer.k_cache"],
            )
        ],
    )
    p_vcfg = _make_dp_cfg(is_producer=True, dp_rank=2, dp_rank_local=2)
    d_vcfg = _make_dp_cfg(is_producer=False, dp_rank=5, dp_rank_local=5)
    p_sched = TPUMooncakeConnectorScheduler(
        p_vcfg, _make_p2p_config(ctrl_port_base=0), kv_cache_config=kv_cfg
    )
    d_sched = TPUMooncakeConnectorScheduler(
        d_vcfg, _make_p2p_config(ctrl_port_base=0), kv_cache_config=kv_cfg
    )
    assert p_sched._has_sliding_window is False
    assert p_sched._truncates_prompt is False

    p_engine = _FakeTransferEngine(rpc_port=15302)
    d_engine = _FakeTransferEngine(rpc_port=15305)
    p_worker = TPUMooncakeConnectorWorker(
        p_vcfg,
        kv_cfg,
        _make_p2p_config(ctrl_port_base=0),
        tp_rank=0,
        tp_size=1,
        engine_factory=lambda: p_engine,
        provider=object(),
        mc_tpu_module=_FakeMooncakeTpu(0x1000_0000),
    )
    d_worker = TPUMooncakeConnectorWorker(
        d_vcfg,
        kv_cfg,
        _make_p2p_config(ctrl_port_base=0),
        tp_rank=0,
        tp_size=1,
        engine_factory=lambda: d_engine,
        provider=object(),
        mc_tpu_module=_FakeMooncakeTpu(0x5000_0000),
    )

    try:
        p_kv = {
            "layers.0.attn": (
                torch.zeros((num_blocks, 4, 32), dtype=torch.int32),  # 512 B/blk
                torch.zeros((num_blocks, 1, 32), dtype=torch.int32),  # 128 B/blk
            ),
            "layers.0.indexer.k_cache": torch.zeros(
                (num_blocks, 2, 4, 32), dtype=torch.uint8
            ),  # 256 B/blk
        }
        d_kv = {
            "layers.0.attn": (
                torch.zeros((num_blocks, 4, 32), dtype=torch.int32),
                torch.zeros((num_blocks, 1, 32), dtype=torch.int32),
            ),
            "layers.0.indexer.k_cache": torch.zeros(
                (num_blocks, 2, 4, 32), dtype=torch.uint8
            ),
        }
        p_worker.register_kv_caches(p_kv)
        d_worker.register_kv_caches(d_kv)

        req_p = SimpleNamespace(
            request_id="req-glm-dp2-to-dp5",
            status=RequestStatus.FINISHED_LENGTH_CAPPED,
            num_computed_tokens=256,
            num_prompt_tokens=256,
            prompt_token_ids=list(range(256)),
            kv_transfer_params=None,
        )
        delay_free, params = p_sched.request_finished_all_groups(req_p, ([2, 3],))
        assert delay_free is True
        assert params is not None
        hs = p_worker.get_handshake_metadata()
        assert hs is not None
        params["remote_ctrl_endpoints"] = [hs.ctrl_endpoint]

        p_worker.process_send_load(p_sched.build_connector_meta())

        req_d = SimpleNamespace(
            request_id="req-glm-dp2-to-dp5",
            prompt_token_ids=list(range(256)),
            num_prompt_tokens=256,
            kv_transfer_params=dict(params),
        )
        assert d_sched.get_num_new_matched_tokens(req_d, 0) == (255, True)
        d_sched.update_state_after_alloc(req_d, _fake_blocks([5, 6]), 255)
        d_worker.process_send_load(
            d_sched.build_connector_meta(), wait_for_completion=True
        )

        assert d_worker.get_transfer_results(set()).finished_recving == {
            "req-glm-dp2-to-dp5"
        }
        assert p_worker.get_transfer_results(set()).finished_sending == {
            "req-glm-dp2-to-dp5"
        }
        assert len(d_engine.read_calls) == 1
        _, _, _, lengths = d_engine.read_calls[0]
        # 2 coalesced blocks across nope (512B), rope (128B), indexer (256B).
        assert lengths == [2 * 512, 2 * 128, 2 * 256]
        stats_line = d_worker._format_stats_line(d_worker.get_transfer_stats())
        assert "[TPUMooncakeConnector] rank=0 role=consumer stats:" in stats_line
        assert stats_line.endswith(" dp=5")
    finally:
        d_worker.shutdown()
        p_worker.shutdown()


def test_dsv4_six_group_overlaid_p2p_window_trim_prefix_hit_and_recycled_guard(
    monkeypatch,
):
    monkeypatch.setattr(mc_utils, "enqueue_pool_writes", lambda tensors: None)
    monkeypatch.setattr(
        mc_utils, "record_fence_event", lambda: _FakeFenceEvent(retired=True)
    )
    monkeypatch.setattr(mc_utils, "event_is_retired", lambda ev: True)

    def _uniform_spec(
        block_size: int,
        window: int | None,
        layer_names: list[str],
        *,
        prefix_cacheable: bool = True,
    ):
        inner = {
            name: SimpleNamespace(
                block_size=block_size,
                sliding_window=window,
                prefix_cacheable=prefix_cacheable,
            )
            for name in layer_names
        }
        # Mirrors UniformTypeKVCacheSpecs: wrapper has block_size & kv_cache_specs,
        # NOT a top-level sliding_window attribute.
        return SimpleNamespace(
            block_size=block_size,
            kv_cache_specs=inner,
            prefix_cacheable=prefix_cacheable,
        )

    num_blocks = 200
    groups_meta = [
        # g0: full attn (CSA + idx + HCA), bs=1024, no window, prefix_cacheable=True
        (
            1024,
            None,
            ["layers.0.attn", "layers.0.attn.indexer.k_cache", "layers.1.attn"],
            True,
        ),
        # g1: SWA, bs=128, window=128, prefix_cacheable=True
        (128, 128, ["layers.0.swa_cache", "layers.1.swa_cache"], True),
        # g2: SWA, bs=128, window=128, prefix_cacheable=True
        (128, 128, ["layers.2.swa_cache"], True),
        # g3: CSA+idx state, bs=32, window=8, RunLocalStateSpec (prefix_cacheable=False)
        (
            32,
            8,
            [
                "layers.0.attn.compressor.state_cache",
                "layers.0.attn.indexer.compressor.state_cache",
            ],
            False,
        ),
        # g4: HCA state, bs=16, window=8, RunLocalStateSpec (prefix_cacheable=False)
        (16, 8, ["layers.1.attn.compressor.state_cache"], False),
        # g5: idx state, bs=32, window=128, RunLocalStateSpec (prefix_cacheable=False)
        (32, 128, ["layers.2.attn.indexer.compressor.state_cache"], False),
    ]
    kv_cfg = SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_spec=_uniform_spec(bs, win, names, prefix_cacheable=cacheable),
                layer_names=names,
            )
            for bs, win, names, cacheable in groups_meta
        ],
    )

    p_vcfg = _make_vllm_config(is_producer=True, tp_size=1, block_size=1024)
    d_vcfg = _make_vllm_config(is_producer=False, tp_size=1, block_size=1024)
    p_sched = TPUMooncakeConnectorScheduler(
        p_vcfg, _make_p2p_config(ctrl_port_base=0), kv_cache_config=kv_cfg
    )
    d_sched = TPUMooncakeConnectorScheduler(
        d_vcfg, _make_p2p_config(ctrl_port_base=0), kv_cache_config=kv_cfg
    )
    # UniformTypeKVCacheSpecs must unwrap sliding_window and enable P truncation.
    assert p_sched._has_sliding_window is True
    assert p_sched._truncates_prompt is True

    # Prompt of 1101 tokens -> P truncates to 1100 tokens.
    p_req = SimpleNamespace(
        request_id="req-dsv4-1",
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        num_computed_tokens=1100,
        num_prompt_tokens=1101,
        prompt_token_ids=list(range(1101)),
        _all_token_ids=list(range(1101)),
        kv_transfer_params=None,
    )
    p_sched.on_new_request(p_req)
    assert p_req.num_prompt_tokens == 1100

    # Expected pages & leading null blocks (0) at num_tokens = 1100:
    # g0 (bs=1024, win=None): 2 pages -> [10, 11]
    # g1 (bs=128, win=128): 9 pages, skipped=(1100-128+1)//128=7 -> [0]*7 + [20, 21]
    # g2 (bs=128, win=128): 9 pages, skipped=7 -> [0]*7 + [30, 31]
    # g3 (bs=32, win=8): 35 pages, skipped=(1100-8+1)//32=34 -> [0]*34 + [40]
    # g4 (bs=16, win=8): 69 pages, skipped=(1100-8+1)//16=68 -> [0]*68 + [50]
    # g5 (bs=32, win=128): 35 pages, skipped=(1100-128+1)//32=30 -> [0]*30 + [60..64]
    p_block_tables = (
        [10, 11],
        [0] * 7 + [20, 21],
        [0] * 7 + [30, 31],
        [0] * 34 + [40],
        [0] * 68 + [50],
        [0] * 30 + [60, 61, 62, 63, 64],
    )
    delay_free, params = p_sched.request_finished_all_groups(p_req, p_block_tables)
    assert delay_free is True
    assert params is not None
    assert params["num_tokens"] == 1100
    # Null block 0 must be stripped from every windowed group's published table.
    assert params["remote_group_block_ids"] == {
        "0": [10, 11],
        "1": [20, 21],
        "2": [30, 31],
        "3": [40],
        "4": [50],
        "5": [60, 61, 62, 63, 64],
    }

    # Decode has a 1024-token local prefix hit (skip_tokens=1024, external=76):
    # - g0 (prefix_cacheable): skip page 0 -> pull only page 1 (local 111 <- remote 11)
    # - g1 (prefix_cacheable, skipped=7, prefix=8): kept_skip=1 -> skip cached page 7,
    #   pull only page 8 (local 121 <- remote 21)!
    # - g2 (prefix_cacheable, skipped=7, prefix=8): pull only page 8 (local 131 <- 31)
    # - g3 (RunLocalStateSpec, prefix_cacheable=False): pull live pages ([140] <- [40])
    # - g4 (RunLocalStateSpec, prefix_cacheable=False): pull live pages ([150] <- [50])
    # - g5 (RunLocalStateSpec, prefix_cacheable=False, skipped=30, prefix=32):
    #   MUST pull ALL 5 live pages ([160..164] <- [60..64]), NOT skip 30..31!
    d_req = SimpleNamespace(
        request_id="req-dsv4-1",
        prompt_token_ids=list(range(1101)),
        num_prompt_tokens=1101,
        kv_transfer_params=dict(params),
    )
    assert d_sched.get_num_new_matched_tokens(d_req, 1024) == (76, True)
    d_block_tables = (
        [110, 111],
        [0] * 7 + [120, 121],
        [0] * 7 + [130, 131],
        [0] * 34 + [140],
        [0] * 68 + [150],
        [0] * 30 + [160, 161, 162, 163, 164],
    )
    d_sched.update_state_after_alloc(
        d_req,
        SimpleNamespace(get_block_ids=lambda: d_block_tables),
        num_external_tokens=76,
    )
    d_meta = d_sched.build_connector_meta()
    load_meta = d_meta.reqs_to_load["req-dsv4-1"]
    assert load_meta.group_transfers == [
        (0, [111], [11]),
        (1, [121], [21]),
        (2, [131], [31]),
        (3, [140], [40]),
        (4, [150], [50]),
        (5, [160, 161, 162, 163, 164], [60, 61, 62, 63, 64]),
    ]

    # End-to-end worker pull over overlaid physical storages.
    def _make_dsv4_kv():
        csa_nope = torch.zeros((num_blocks, 4, 32), dtype=torch.int32)  # 512 B
        csa_rope = torch.zeros((num_blocks, 1, 32), dtype=torch.int32)  # 128 B
        idx_k = torch.zeros((num_blocks, 4, 4, 16), dtype=torch.uint8)  # 256 B
        hca_kv = torch.zeros((num_blocks, 4, 4, 32), dtype=torch.uint8)  # 512 B
        swa_ovf = torch.zeros((num_blocks, 4, 32), dtype=torch.int32)  # 512 B
        return {
            "layers.0.attn": (csa_nope, csa_rope),
            "layers.0.attn.indexer.k_cache": idx_k,
            "layers.1.attn": hca_kv,
            "layers.0.swa_cache": csa_nope,
            "layers.1.swa_cache": swa_ovf,
            "layers.2.swa_cache": csa_nope,
            "layers.0.attn.compressor.state_cache": (csa_nope, csa_rope),
            "layers.0.attn.indexer.compressor.state_cache": idx_k,
            "layers.1.attn.compressor.state_cache": csa_nope,
            "layers.2.attn.indexer.compressor.state_cache": idx_k,
        }

    p_engine = _FakeTransferEngine(rpc_port=15401)
    d_engine = _FakeTransferEngine(rpc_port=15402)
    p_worker = TPUMooncakeConnectorWorker(
        p_vcfg,
        kv_cfg,
        _make_p2p_config(ctrl_port_base=0),
        tp_rank=0,
        tp_size=1,
        engine_factory=lambda: p_engine,
        provider=object(),
        mc_tpu_module=_FakeMooncakeTpu(0x1000_0000),
    )
    d_worker = TPUMooncakeConnectorWorker(
        d_vcfg,
        kv_cfg,
        _make_p2p_config(ctrl_port_base=0),
        tp_rank=0,
        tp_size=1,
        engine_factory=lambda: d_engine,
        provider=object(),
        mc_tpu_module=_FakeMooncakeTpu(0x5000_0000),
    )
    try:
        p_worker.register_kv_caches(_make_dsv4_kv())
        d_worker.register_kv_caches(_make_dsv4_kv())
        hs = p_worker.get_handshake_metadata()
        assert hs is not None
        p_worker.process_send_load(p_sched.build_connector_meta())
        load_meta.remote_ctrl_endpoints = [hs.ctrl_endpoint]
        d_worker.process_send_load(d_meta, wait_for_completion=True)
        assert d_worker.get_transfer_results(set()).finished_recving == {"req-dsv4-1"}
        assert p_worker.get_transfer_results(set()).finished_sending == {"req-dsv4-1"}

        assert len(d_engine.read_calls) == 1
        _, local_ptrs, remote_ptrs, lengths = d_engine.read_calls[0]
        # Verify exact span bytes per group (Group 3 skips RoPE; Group 5 coalesces):
        # g0: 1 blk x (512, 128, 256, 512)
        # g1: 1 blk x (512, 512)
        # g2: 1 blk x (512,)
        # g3: 1 blk x (512, 256)  <-- no 128B rope!
        # g4: 1 blk x (512,)
        # g5: 5 coalesced blks x (256,) -> 1280
        assert lengths == [512, 128, 256, 512, 512, 512, 512, 512, 256, 512, 1280]
        # No transfer may ever touch null block 0 (pool base address).
        p_bases = set(p_worker._shard_addrs)
        d_bases = set(d_worker._shard_addrs)
        assert not (set(remote_ptrs) & p_bases)
        assert not (set(local_ptrs) & d_bases)
    finally:
        d_worker.shutdown()
        p_worker.shutdown()

    # Recycled-page guard (DESIGN_DSV4_PD.md Section 4d):
    # Direct non-truncated request of 2055 tokens runs to computed=2055 so g4
    # (bs=16, window=8) already freed page 127 (skipped(2055)=128), while handoff
    # num_tokens=2054 still expects page 127 live (skipped(2054)=127). Producer
    # must detect the recycled null block and decline transfer cleanly.
    untruncated_req = SimpleNamespace(
        request_id="req-dsv4-recycled",
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        num_computed_tokens=2055,
        num_prompt_tokens=2055,
        prompt_token_ids=list(range(2055)),
        kv_transfer_params=None,  # NOT truncated!
    )
    recycled_tables = (
        [10, 11, 12],  # g0: 3 pages for 2054 tokens
        [0] * 15 + [20, 21],  # g1: 17 pages, skipped(2054)=15
        [0] * 15 + [30, 31],  # g2: 17 pages, skipped(2054)=15
        [0] * 63 + [40, 41],  # g3: 65 pages, skipped(2054)=63
        [0] * 128 + [50],  # g4: 129 pages, page 127 ALREADY recycled to 0!
        [0] * 60 + [60, 61, 62, 63, 64],  # g5: 65 pages, skipped(2054)=60
    )
    delay_free_bad, params_bad = p_sched.request_finished_all_groups(
        untruncated_req, recycled_tables
    )
    assert delay_free_bad is False
    assert params_bad == {}


def test_scheduler_dcp8_tp8_logical_block_sizing_and_mismatch_rejection():
    """GLM-5.2 symmetric TP=8, DCP=8, DP=1: rank-local block_size=256 maps to
    logical scheduler block_size=2048 (`256 * 8`) with interleave=4."""

    def _dcp_vcfg(*, is_producer: bool, dcp_size: int = 8, interleave: int = 4):
        return SimpleNamespace(
            kv_transfer_config=SimpleNamespace(is_kv_producer=is_producer),
            cache_config=SimpleNamespace(block_size=256),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=8,
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=dcp_size,
                cp_kv_cache_interleave_size=interleave,
                data_parallel_size=1,
                data_parallel_rank=0,
                data_parallel_rank_local=0,
            ),
        )

    p_vcfg = _dcp_vcfg(is_producer=True, dcp_size=8, interleave=4)
    d_vcfg = _dcp_vcfg(is_producer=False, dcp_size=8, interleave=4)
    p_cfg = parse_mooncake_p2p_config(
        p_vcfg, {"local_hostname": "10.0.0.1", "ctrl_port": 27600}
    )
    d_cfg = parse_mooncake_p2p_config(
        d_vcfg, {"local_hostname": "10.0.0.2", "ctrl_port": 27600}
    )
    p_sched = TPUMooncakeConnectorScheduler(p_vcfg, p_cfg)
    d_sched = TPUMooncakeConnectorScheduler(d_vcfg, d_cfg)
    assert p_sched.logical_block_size == 2048
    assert d_sched.logical_block_size == 2048

    # 4352 tokens = 2 full logical blocks (4096) + 1 partial tail (255 tokens
    # after reserving the final prompt token for decode logits). Must publish
    # all 3 blocks (num_tokens=4351) so Decode never re-prefills the partial tail.
    req_p = SimpleNamespace(
        request_id="req-glm-dcp-1",
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        num_computed_tokens=4352,
        prompt_token_ids=list(range(4352)),
        kv_transfer_params=None,
    )
    delay_free, params = p_sched.request_finished(req_p, [10, 11, 12])
    assert delay_free is True
    assert params is not None
    assert params["num_tokens"] == 4351
    assert params["remote_block_ids"] == [10, 11, 12]
    assert params["remote_tp_size"] == 8
    assert params["remote_dcp_size"] == 8
    assert params["remote_pcp_size"] == 1
    assert params["remote_cp_interleave_size"] == 4
    assert len(params["remote_ctrl_endpoints"]) == 8

    # Consumer with 0 local prefix hit matches all 4351 tokens (3 logical blocks).
    req_d = SimpleNamespace(
        request_id="req-glm-dcp-1",
        prompt_token_ids=list(range(4352)),
        kv_transfer_params=dict(params),
    )
    matched, is_async = d_sched.get_num_new_matched_tokens(req_d, 0)
    assert (matched, is_async) == (4351, True)
    d_sched.update_state_after_alloc(req_d, _fake_blocks([20, 21, 22]), 4351)
    load_meta = d_sched.build_connector_meta().reqs_to_load["req-glm-dcp-1"]
    assert load_meta.local_block_ids == [20, 21, 22]
    assert load_meta.remote_block_ids == [10, 11, 12]

    # Consumer with 1 logical block (2048 tokens) already in local HBM skips block 0
    # and pulls blocks [1, 2] ([11, 12] -> [31, 32]) without touching cached block 30.
    req_d_hit = SimpleNamespace(
        request_id="req-glm-dcp-hit",
        prompt_token_ids=list(range(4352)),
        kv_transfer_params=dict(params),
    )
    matched_hit, is_async_hit = d_sched.get_num_new_matched_tokens(req_d_hit, 2048)
    assert (matched_hit, is_async_hit) == (2303, True)
    d_sched.update_state_after_alloc(req_d_hit, _fake_blocks([30, 31, 32]), 2303)
    hit_meta = d_sched.build_connector_meta().reqs_to_load["req-glm-dcp-hit"]
    assert hit_meta.local_block_ids == [31, 32]
    assert hit_meta.remote_block_ids == [11, 12]

    # Mismatched interleave or DCP degree must fail closed (matched=0).
    d_bad_il = TPUMooncakeConnectorScheduler(
        _dcp_vcfg(is_producer=False, dcp_size=8, interleave=8), d_cfg
    )
    req_bad_il = SimpleNamespace(
        request_id="req-bad-il",
        prompt_token_ids=list(range(4352)),
        kv_transfer_params=dict(params),
    )
    assert d_bad_il.get_num_new_matched_tokens(req_bad_il, 0) == (0, False)

    d_bad_dcp = TPUMooncakeConnectorScheduler(
        _dcp_vcfg(is_producer=False, dcp_size=1, interleave=1), d_cfg
    )
    req_bad_dcp = SimpleNamespace(
        request_id="req-bad-dcp",
        prompt_token_ids=list(range(4352)),
        kv_transfer_params=dict(params),
    )
    assert d_bad_dcp.get_num_new_matched_tokens(req_bad_dcp, 0) == (0, False)


def test_scheduler_dcp8_tp8_partial_tail_glm52_and_boundaries():
    """Regression test for GLM-5.2 TP=8/DCP=8/IL=8/BS=256 (logical_block_size=2048):
    single-group P2P must transfer partial tail blocks up to `prompt_tokens - 1`,
    preserve local HBM prefix hits, handle short/boundary prompts, and reject
    block-size or alignment mismatches cleanly.
    """

    def _glm_vcfg(*, is_producer: bool, block_size: int = 256):
        return SimpleNamespace(
            kv_transfer_config=SimpleNamespace(is_kv_producer=is_producer),
            cache_config=SimpleNamespace(block_size=block_size),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=8,
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=8,
                cp_kv_cache_interleave_size=8,
                data_parallel_size=1,
                data_parallel_rank=0,
                data_parallel_rank_local=0,
            ),
        )

    p_vcfg = _glm_vcfg(is_producer=True, block_size=256)
    d_vcfg = _glm_vcfg(is_producer=False, block_size=256)
    p_cfg = parse_mooncake_p2p_config(
        p_vcfg, {"local_hostname": "10.0.0.1", "ctrl_port": 27600}
    )
    d_cfg = parse_mooncake_p2p_config(
        d_vcfg, {"local_hostname": "10.0.0.2", "ctrl_port": 27600}
    )
    p_sched = TPUMooncakeConnectorScheduler(p_vcfg, p_cfg)
    d_sched = TPUMooncakeConnectorScheduler(d_vcfg, d_cfg)
    assert p_sched.logical_block_size == 2048

    # 1. Exact Wave 2 GLM-5.2 prompt length (~3825 tokens): transfers 3824 tokens
    # across 2 logical blocks (not 1 block / 2048 tokens).
    req_3825 = SimpleNamespace(
        request_id="req-glm-3825",
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        num_computed_tokens=3825,
        num_prompt_tokens=3825,
        prompt_token_ids=list(range(3825)),
        kv_transfer_params=None,
    )
    delay_free, params_3825 = p_sched.request_finished(req_3825, [10, 11])
    assert delay_free is True
    assert params_3825 is not None
    assert params_3825["num_tokens"] == 3824
    assert params_3825["remote_block_ids"] == [10, 11]

    # Cold decode pulls both blocks (3824 / 3825 = 99.97% P2P).
    d_cold = SimpleNamespace(
        request_id="req-glm-3825-cold",
        num_prompt_tokens=3825,
        prompt_token_ids=list(range(3825)),
        kv_transfer_params=dict(params_3825),
    )
    assert d_sched.get_num_new_matched_tokens(d_cold, 0) == (3824, True)
    d_sched.update_state_after_alloc(d_cold, _fake_blocks([20, 21]), 3824)
    cold_load = d_sched.build_connector_meta().reqs_to_load["req-glm-3825-cold"]
    assert cold_load.local_block_ids == [20, 21]
    assert cold_load.remote_block_ids == [10, 11]

    # Warm decode with 2048-token local HBM hit pulls ONLY the partial tail block
    # (1776 tokens, [11] -> [31]) and leaves shared cached block 30 untouched.
    d_warm = SimpleNamespace(
        request_id="req-glm-3825-warm",
        num_prompt_tokens=3825,
        prompt_token_ids=list(range(3825)),
        kv_transfer_params=dict(params_3825),
    )
    assert d_sched.get_num_new_matched_tokens(d_warm, 2048) == (1776, True)
    d_sched.update_state_after_alloc(d_warm, _fake_blocks([30, 31]), 1776)
    warm_load = d_sched.build_connector_meta().reqs_to_load["req-glm-3825-warm"]
    assert warm_load.local_block_ids == [31]
    assert warm_load.remote_block_ids == [11]

    # 2. Short prompt (20 tokens < logical_block_size): still transfers 19 tokens
    # via 1 partial block instead of skipping transfer.
    req_short = SimpleNamespace(
        request_id="req-short-20",
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        num_computed_tokens=20,
        num_prompt_tokens=20,
        prompt_token_ids=list(range(20)),
        kv_transfer_params=None,
    )
    delay_short, params_short = p_sched.request_finished(req_short, [40])
    assert delay_short is True
    assert params_short is not None
    assert params_short["num_tokens"] == 19
    assert params_short["remote_block_ids"] == [40]
    d_short = SimpleNamespace(
        request_id="req-short-20",
        num_prompt_tokens=20,
        prompt_token_ids=list(range(20)),
        kv_transfer_params=dict(params_short),
    )
    assert d_sched.get_num_new_matched_tokens(d_short, 0) == (19, True)
    d_sched.update_state_after_alloc(d_short, _fake_blocks([50]), 19)
    short_load = d_sched.build_connector_meta().reqs_to_load["req-short-20"]
    assert short_load.local_block_ids == [50]
    assert short_load.remote_block_ids == [40]

    # 3. 1-token prompt has num_tokens=0 -> skip transfer cleanly.
    req_one = SimpleNamespace(
        request_id="req-one",
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        num_computed_tokens=1,
        num_prompt_tokens=1,
        prompt_token_ids=[42],
        kv_transfer_params=None,
    )
    assert p_sched.request_finished(req_one, [41]) == (False, {})

    # 4. Exact block boundary: 2048 -> 2047 (1 block); 2049 -> 2048 (1 block,
    # trimming the unused 2nd producer block holding only the final token).
    req_2048 = SimpleNamespace(
        request_id="req-2048",
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        num_computed_tokens=2048,
        num_prompt_tokens=2048,
        prompt_token_ids=list(range(2048)),
        kv_transfer_params=None,
    )
    delay_2048, params_2048 = p_sched.request_finished(req_2048, [60])
    assert delay_2048 is True
    assert params_2048 is not None
    assert params_2048["num_tokens"] == 2047
    assert params_2048["remote_block_ids"] == [60]

    req_2049 = SimpleNamespace(
        request_id="req-2049",
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        num_computed_tokens=2049,
        num_prompt_tokens=2049,
        prompt_token_ids=list(range(2049)),
        kv_transfer_params=None,
    )
    delay_2049, params_2049 = p_sched.request_finished(req_2049, [61, 62])
    assert delay_2049 is True
    assert params_2049 is not None
    assert params_2049["num_tokens"] == 2048
    assert params_2049["remote_block_ids"] == [61]

    # Full local HBM hit (2048) on 2049-token prompt releases producer block.
    d_2049_hit = SimpleNamespace(
        request_id="req-2049-hit",
        num_prompt_tokens=2049,
        prompt_token_ids=list(range(2049)),
        kv_transfer_params=dict(params_2049),
    )
    assert d_sched.get_num_new_matched_tokens(d_2049_hit, 2048) == (0, False)
    d_sched.update_state_after_alloc(d_2049_hit, _fake_blocks([71]), 0)
    hit_2049 = d_sched.build_connector_meta().reqs_to_load["req-2049-hit"]
    assert hit_2049.release_only is True
    assert hit_2049.report_completion is False

    # 5. Mismatched logical block size between P (2048) and D (1024) fails closed.
    d_bad_bs = TPUMooncakeConnectorScheduler(
        _glm_vcfg(is_producer=False, block_size=128), d_cfg
    )
    req_bad_bs = SimpleNamespace(
        request_id="req-bad-bs",
        num_prompt_tokens=3825,
        prompt_token_ids=list(range(3825)),
        kv_transfer_params=dict(params_3825),
    )
    assert d_bad_bs.get_num_new_matched_tokens(req_bad_bs, 0) == (0, False)

    # 6. Safety guard: unaligned skip_tokens in update_state_after_alloc raises
    # instead of overwriting a shared HBM prefix block.
    d_unaligned = SimpleNamespace(
        request_id="req-unaligned",
        num_prompt_tokens=3825,
        prompt_token_ids=list(range(3825)),
        kv_transfer_params=dict(params_3825),
    )
    with pytest.raises(ValueError, match="align to logical block size"):
        d_sched.update_state_after_alloc(d_unaligned, _fake_blocks([80, 81]), 3000)
