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
"""additional_config prefill_async: async scheduling of a prefill-only engine.

- the key and its guards (a DSpark PD producer refuses async without it; the
  key refuses sync scheduling; it stays out of the compile-cache key);
- the async PrefillSpacingScheduler's lookahead admission gate and its KV
  block reserve;
- the runner's non-blocking DSpark handoff under the sampled-token fence;
- the MiniMax (TP Stage-3 source) producer's register-ahead gate and the
  packed staging of ahead-published sends after the step's forward.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm import SamplingParams
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from tests.distributed.raiden_test_utils import minimax_m3_vllm_config
from vllm_torchtpu.core import prefill_async
from vllm_torchtpu.core.prefill_spacing_scheduler import (
    PrefillSpacingScheduler,
    SyncPrefillSpacingScheduler,
)
from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.connector_metadata import SendMeta
from vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging import (
    PackedStage3StagingController,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (
    TAG_MM3_PACKED,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
    TPUConnectorMetadata,
    TPURaidenConnectorWorker,
)
from vllm_torchtpu.offload.raiden_staging import StagingRows
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.utils import (
    HASH_IGNORED_ADDITIONAL_CONFIG_KEYS,
    PREFILL_ASYNC_KEY,
)

BLOCK_SIZE = 16
MODEL = "facebook/opt-125m"


# ---------------------------------------------------------------- the key
def _cfg(value=None, *, async_scheduling=True, budget=8192):
    additional = {} if value is None else {prefill_async.KEY: value}
    return SimpleNamespace(
        additional_config=additional,
        scheduler_config=SimpleNamespace(
            async_scheduling=async_scheduling, max_num_batched_tokens=budget
        ),
    )


def test_key_default_off_and_parse():
    assert prefill_async.config(_cfg()) is None
    assert prefill_async.config(_cfg(False)) is None
    assert prefill_async.config(SimpleNamespace(additional_config=None)) is None
    on = prefill_async.config(_cfg(True))
    assert on == prefill_async.PrefillAsyncConfig()
    assert on.register_ahead and on.lookahead and on.reserve_tokens is None
    part = prefill_async.parse(
        {"register_ahead": False, "lookahead": True, "reserve_tokens": 0}
    )
    assert part == prefill_async.PrefillAsyncConfig(False, True, 0)


@pytest.mark.parametrize(
    "bad",
    [
        1,
        "on",
        {"x": 1},
        {"lookahead": 1},
        {"reserve_tokens": -1},
        {"reserve_tokens": True},
    ],
)
def test_key_rejects_invalid(bad):
    with pytest.raises(ValueError, match="prefill_async"):
        prefill_async.parse(bad)


def test_reserve_tokens_defaults_to_the_step_budget():
    assert prefill_async.reserve_tokens(_cfg()) == 0
    assert prefill_async.reserve_tokens(_cfg(True, budget=8192)) == 8192
    assert prefill_async.reserve_tokens(_cfg({"reserve_tokens": 512})) == 512
    assert prefill_async.register_ahead(_cfg(True))
    assert not prefill_async.register_ahead(_cfg({"register_ahead": False}))
    assert not prefill_async.register_ahead(_cfg())


def test_key_is_out_of_the_compile_cache_key():
    assert PREFILL_ASYNC_KEY == prefill_async.KEY
    assert PREFILL_ASYNC_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS


def test_guard_dspark_producer_async_needs_the_key():
    """The runner's DSpark PD producer guard: sync always passes, async only
    with prefill_async."""
    prefill_async.check_dspark_producer_scheduling(_cfg(async_scheduling=False))
    with pytest.raises(ValueError, match="requires sync scheduling"):
        prefill_async.check_dspark_producer_scheduling(_cfg())
    prefill_async.check_dspark_producer_scheduling(_cfg(True))


def test_guard_key_refuses_sync_scheduling():
    prefill_async.check_async_scheduling(_cfg(async_scheduling=False))
    prefill_async.check_async_scheduling(_cfg(True))
    with pytest.raises(ValueError, match="requires --async-scheduling"):
        prefill_async.check_async_scheduling(_cfg(True, async_scheduling=False))


# ---------------------------------------------------------- the scheduler
@pytest.fixture(scope="module")
def model_config():
    return ModelConfig(model=MODEL, dtype="float16", seed=42, max_model_len=2048)


def _build(model_config, *, key=None, sync=False, num_blocks=64, budget=64):
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=budget,
            max_model_len=2048,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            watermark=0.0,
            async_scheduling=not sync,
        ),
        model_config=model_config,
        cache_config=CacheConfig(
            block_size=BLOCK_SIZE,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=True,
        ),
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
        additional_config={} if key is None else {prefill_async.KEY: key},
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer0"],
                FullAttentionSpec(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=64,
                    dtype=torch.float16,
                ),
            )
        ],
    )
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    register_all_kvcache_specs(vllm_config)
    cls = SyncPrefillSpacingScheduler if sync else PrefillSpacingScheduler
    scheduler = cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK_SIZE,
    )
    init_none_hash(sha256)
    return scheduler, get_request_block_hasher(BLOCK_SIZE, sha256)


def _req(rid, num_tokens, hasher, seed):
    params = SamplingParams(max_tokens=1, ignore_eos=True)
    params.update_from_generation_config({}, 2)
    prompt = [seed * 100_000 + i for i in range(num_tokens)]
    return Request(rid, prompt, params, None, block_hasher=hasher)


def _fake_loads(scheduler, external_tokens: dict[str, int]):
    """Requests named in ``external_tokens`` would start a host KV load of
    that many tokens (the CPU scheduler has no connector)."""
    scheduler._would_start_external_load = lambda r: r.request_id in external_tokens
    scheduler._prefix_warmth_parts = lambda r: (0, external_tokens.get(r.request_id, 0))


def test_scheduler_gate_off_by_default(model_config):
    s, _ = _build(model_config)
    assert not s._pasync_gate and s._pasync_reserve_blocks == 0


def test_scheduler_reserve_is_one_chunk_of_blocks(model_config):
    s, _ = _build(model_config, key=True, budget=64)
    assert s._pasync_gate
    assert s._pasync_reserve_blocks == 64 // BLOCK_SIZE
    s2, _ = _build(model_config, key={"reserve_tokens": 17})
    assert s2._pasync_reserve_blocks == 2
    s3, _ = _build(model_config, key={"lookahead": False})
    assert not s3._pasync_gate


def test_sync_scheduler_ignores_the_key(model_config):
    s, _ = _build(model_config, key=True, sync=True)
    assert not s._pasync_gate and s._pasync_reserve_blocks == 0


def test_lookahead_admission_skips_a_load_that_eats_the_reserve(model_config):
    """64 free blocks, reserve 4: a load of 61 blocks is skipped for the step
    (not a failed allocation that ends the waiting pass), and the
    compute-ready request behind it is admitted in the same step."""
    s, h = _build(model_config, key=True, num_blocks=65)  # 1 null block
    free = s.kv_cache_manager.block_pool.get_num_free_blocks()
    assert free == 64
    _fake_loads(s, {"load": 61 * BLOCK_SIZE})
    s.add_request(_req("load", 61 * BLOCK_SIZE + 8, h, 1))
    s.add_request(_req("ready", 32, h, 2))
    out = s.schedule()
    assert "load" not in out.num_scheduled_tokens
    assert out.num_scheduled_tokens.get("ready") == 32
    assert s._pasync_load_skips >= 1


def test_lookahead_admission_admits_a_load_that_fits(model_config):
    s, h = _build(model_config, key=True, num_blocks=65)
    _fake_loads(s, {"load": 59 * BLOCK_SIZE})  # 59 + reserve 4 <= 64
    load = _req("load", 48, h, 1)
    assert s._load_fits_reserve(load)
    assert s._handle_blocked_waiting_request(load)
    assert s._pasync_load_skips == 0


def test_lookahead_admission_never_gates_compute_ready_requests(model_config):
    s, h = _build(model_config, key=True, num_blocks=5)  # tiny pool
    _fake_loads(s, {})
    assert s._handle_blocked_waiting_request(_req("ready", 32, h, 2))
    assert s._pasync_load_skips == 0


def test_without_the_key_a_load_is_not_gated(model_config):
    s, h = _build(model_config, num_blocks=65)
    _fake_loads(s, {"load": 61 * BLOCK_SIZE})
    assert s._handle_blocked_waiting_request(_req("load", 48, h, 1))


def test_reserve_counts_in_flight_prefill_blocks(model_config):
    s, h = _build(model_config, key=True, num_blocks=65)
    _fake_loads(s, {"load": 50 * BLOCK_SIZE})
    load = _req("load", 48, h, 1)
    assert s._load_fits_reserve(load)
    s._inflight_prefill_reserved_blocks = lambda: 20  # 50 + 20 + 4 > 64
    assert not s._load_fits_reserve(load)


# ---------------------------------------------------------- the runner
class _Copy:
    def __init__(self, log):
        self.log = log

    def fence_pending_device_work(self):
        self.log.append(("fence",))


def _runner_stub(nonblocking, log):
    stub = SimpleNamespace(_dspark_handoff_nonblocking=nonblocking)
    stub._drain_ahead_sends_after_forward = lambda *, fenced: log.append(
        ("drain", fenced)
    )
    return stub


def _record_sync(monkeypatch, log):
    monkeypatch.setattr(
        tpu_runner,
        "synchronize_tensors",
        lambda tensors=None, wait=True: log.append(("sync", wait)),
    )


def test_handoff_nonblocking_orders_enqueue_drain_fence(monkeypatch):
    """Drafter writes enqueued without a host wait, then the ahead sends'
    packs, then the token-copy fence behind both."""
    log = []
    _record_sync(monkeypatch, log)
    fenced = TPUModelRunner._materialize_dspark_handoff(
        _runner_stub(True, log), _Copy(log)
    )
    assert fenced is True
    assert log == [("sync", False), ("drain", True), ("fence",)]


def test_handoff_blocks_without_the_key(monkeypatch):
    log = []
    _record_sync(monkeypatch, log)
    fenced = TPUModelRunner._materialize_dspark_handoff(
        _runner_stub(False, log), _Copy(log)
    )
    assert fenced is False
    assert log == [("sync", True)]


def test_handoff_without_a_token_copy_waits_and_packs_with_a_host_wait(monkeypatch):
    log = []
    _record_sync(monkeypatch, log)
    fenced = TPUModelRunner._materialize_dspark_handoff(_runner_stub(True, log), None)
    assert fenced is False
    assert log == [("sync", True), ("drain", False)]


def test_handoff_nonblocking_needs_producer_async_and_key():
    def stub(producer, async_scheduling, key):
        return SimpleNamespace(
            _is_dspark_pd_producer=producer,
            scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
            vllm_config=_cfg(True if key else None),
        )

    prop = TPUModelRunner._dspark_handoff_nonblocking.fget
    assert prop(stub(True, True, True))
    assert not prop(stub(False, True, True))
    assert not prop(stub(True, False, True))
    assert not prop(stub(True, True, False))


def test_drain_hook_reaches_every_child_connector(monkeypatch):
    calls = []
    child = SimpleNamespace(
        drain_ahead_sends_after_forward=lambda *, fenced: calls.append(fenced)
    )
    multi = SimpleNamespace(_connectors=[child, SimpleNamespace()])
    monkeypatch.setattr(tpu_runner, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(tpu_runner, "get_kv_transfer_group", lambda: multi)
    TPUModelRunner._drain_ahead_sends_after_forward(None, fenced=True)
    assert calls == [True]
    monkeypatch.setattr(tpu_runner, "has_kv_transfer_group", lambda: False)
    TPUModelRunner._drain_ahead_sends_after_forward(None, fenced=False)
    assert calls == [True]


# ------------------------------------------------- connector: scheduler side
def test_minimax_register_ahead_gate_follows_the_key():
    from tests.distributed.test_tpu_connector import (
        _make_raiden_scheduler,
        _stage3_producer_env,
    )

    producer = _make_raiden_scheduler(is_producer=True, tp_size=8)
    with (
        _stage3_producer_env(),
        patch(f"{tc.__name__}._uses_tp_stage3_source", return_value=True),
        patch(f"{tc.__name__}._use_raiden_minimax_admission", return_value=True),
    ):
        assert not producer._stage3_register_ahead_enabled()
        producer.vllm_config.additional_config = {prefill_async.KEY: True}
        assert producer._stage3_register_ahead_enabled()
        producer.vllm_config.additional_config = {
            prefill_async.KEY: {"register_ahead": False}
        }
        assert not producer._stage3_register_ahead_enabled()
        # Only the MiniMax TP source: another TP source keeps finish-time.
        producer.vllm_config.additional_config = {prefill_async.KEY: True}
        with patch(f"{tc.__name__}._use_raiden_minimax_admission", return_value=False):
            assert not producer._stage3_register_ahead_enabled()


# --------------------------------------------------- connector: worker side
@pytest.fixture
def packed_worker(monkeypatch):
    monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
    monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
    monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
    monkeypatch.setenv("TPU_RAIDEN_PREFIX_AWARE_LOAD", "1")
    monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "8")
    monkeypatch.setenv("TPU_RAIDEN_DST_SHARDS", "8")
    monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: 8)
    cfg = minimax_m3_vllm_config(is_producer=True, packed_staging_rows=8)
    cfg.additional_config = {prefill_async.KEY: True}
    worker = TPURaidenConnectorWorker(cfg)
    worker.tp_rank = 0
    worker.tp_size = 8
    row_bytes = 4096 * 16
    worker._stage3_row_geometry = {TAG_MM3_PACKED: (row_bytes, row_bytes)}
    worker._raiden_work_unit = "unit-0"
    worker._raiden_controller_address = "10.0.0.1:47700"
    facade = MagicMock()
    worker._raiden_controller_facade = facade
    worker._raiden_transfer_engine = MagicMock()
    worker._raiden_transfer_engine.poll_stats.return_value = ([], [], [])
    events = []
    staging = MagicMock()
    staging.pack.side_effect = lambda blocks, rows: events.append(
        ("pack", list(blocks))
    )
    packed = PackedStage3StagingController(
        tag=TAG_MM3_PACKED, staging=staging, rows=StagingRows(8)
    )
    worker._stage3_packed = packed
    monkeypatch.setattr(
        packed, "sync_staging", lambda wait=True: events.append(("sync", wait))
    )
    facade.register_request_blocks.side_effect = lambda **kw: events.append(
        ("register", kw["req_id"])
    )
    facade.release_request_blocks.side_effect = lambda **kw: events.append(
        ("release", kw["req_id"])
    )
    return worker, packed, events


def _send(uuid, blocks, *, ahead):
    return SendMeta(
        uuid=uuid,
        local_block_ids=list(blocks),
        num_tokens=512 * len(blocks),
        expiration_time=9e9,
        registered_ahead=ahead,
    )


def test_ahead_send_is_packed_after_the_forward_without_a_host_wait(packed_worker):
    worker, packed, events = packed_worker
    meta = TPUConnectorMetadata()
    meta.reqs_to_send["r1"] = _send(11, [10, 11], ahead=True)
    worker._register_stage3_request_row_spans(meta)
    # Registration time precedes the step's KV writes: nothing packed yet.
    assert events == []
    assert "r1" in worker._stage3_ahead_deferred
    worker.drain_ahead_sends_after_forward(fenced=True)
    assert events == [("pack", [10, 11]), ("sync", False), ("register", "r1")]
    assert worker._stage3_ahead_deferred == {}
    assert "r1" in packed.send_rows


def test_finish_time_send_still_packs_at_registration_with_a_wait(packed_worker):
    worker, _, events = packed_worker
    meta = TPUConnectorMetadata()
    meta.reqs_to_send["r0"] = _send(10, [1, 2], ahead=False)
    worker._register_stage3_request_row_spans(meta)
    assert events == [("pack", [1, 2]), ("sync", True), ("register", "r0")]


def test_unfenced_or_older_pending_sends_keep_the_host_wait(packed_worker):
    worker, packed, events = packed_worker
    # An older send still queued (no rows at its step) lacks this step's fence.
    packed.rows.take(7)
    meta = TPUConnectorMetadata()
    meta.reqs_to_send["old"] = _send(9, [5, 6], ahead=False)
    worker._register_stage3_request_row_spans(meta)
    assert list(packed.pending_send_ids) == ["old"]
    events.clear()
    meta = TPUConnectorMetadata()
    meta.reqs_to_send["r1"] = _send(11, [10], ahead=True)
    worker._register_stage3_request_row_spans(meta)
    assert events == []  # "old" still lacks rows; "r1" deferred
    packed.rows.give(list(range(7)))
    worker.drain_ahead_sends_after_forward(fenced=True)
    assert ("sync", True) in events and ("sync", False) not in events
    assert {e[1] for e in events if e[0] == "register"} == {"old", "r1"}
    events.clear()
    meta = TPUConnectorMetadata()
    meta.reqs_to_send["r2"] = _send(12, [20], ahead=True)
    worker._register_stage3_request_row_spans(meta)
    worker.drain_ahead_sends_after_forward(fenced=False)
    assert events == [("pack", [20]), ("sync", True), ("register", "r2")]


def test_release_drops_a_deferred_or_queued_send_and_retires_a_registered_one(
    packed_worker,
):
    worker, packed, events = packed_worker
    meta = TPUConnectorMetadata()
    meta.reqs_to_send["d"] = _send(21, [1], ahead=True)
    worker._register_stage3_request_row_spans(meta)
    rel = TPUConnectorMetadata()
    rel.reqs_to_release["d"] = 21
    worker._register_stage3_request_row_spans(rel)
    assert worker._stage3_ahead_deferred == {}
    worker.drain_ahead_sends_after_forward(fenced=True)
    assert events == []

    meta = TPUConnectorMetadata()
    meta.reqs_to_send["r"] = _send(22, [2, 3], ahead=True)
    worker._register_stage3_request_row_spans(meta)
    worker.drain_ahead_sends_after_forward(fenced=True)
    assert "r" in worker._stage3_registered_sends
    free_before = packed.rows.num_free
    rel = TPUConnectorMetadata()
    rel.reqs_to_release["r"] = 22
    worker._register_stage3_request_row_spans(rel)
    assert ("release", "r") in events
    assert "r" not in worker._stage3_registered_sends
    assert packed.rows.num_free == free_before + 2
    # A stale uuid releases nothing.
    rel = TPUConnectorMetadata()
    rel.reqs_to_release["r"] = 999
    worker._register_stage3_request_row_spans(rel)
    assert events.count(("release", "r")) == 1


def test_without_the_key_ahead_sends_are_not_deferred(packed_worker):
    worker, _, events = packed_worker
    worker.vllm_config.additional_config = None
    meta = TPUConnectorMetadata()
    meta.reqs_to_send["r1"] = _send(11, [10], ahead=True)
    worker._register_stage3_request_row_spans(meta)
    assert events == [("pack", [10]), ("sync", True), ("register", "r1")]
