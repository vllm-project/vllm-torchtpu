# SPDX-License-Identifier: Apache-2.0
"""A failed host-tier load on a hybrid (multi-group) model, b1 form (CPU).

vLLM refuses ``invalid_block_ids`` for a model with more than one KV cache
group (``Scheduler._handle_invalid_blocks`` raises), so the offload connector
reports a failed load per request (``KVConnectorTransferResults.failed_recving``)
where vLLM carries that. Pinned here:

- the store: a failed peer read and a failed host-pool load finish their job as
  failed, give back every pin, leave the exclusive-restore eviction alone, log
  one warning with the failed sub-blocks by source, and a key whose peer read
  failed is a remembered miss (not offered again while the miss lasts);
- the connector: the scheduler side names the failed job's request in the
  metadata, every worker reports it in ``failed_recving`` beside
  ``finished_recving`` and reports no block ids;
- end to end on vLLM's own scheduler (two KV cache groups, full attention and
  sliding window, ``kv_load_failure_policy="recompute"``): two workers' outputs
  through ``TPUMultiConnector``, the runner's output builder and
  ``KVOutputAggregator`` into ``Scheduler.update_from_output``. The failed
  request (local prefix blocks plus a failed async load) is recomputed from its
  local prefix on the next schedule and does not stay in
  WAITING_FOR_REMOTE_KVS; the healthy request beside it keeps its loaded
  tokens. Planted control: the same failure reported as block ids (the
  connector's behavior without request-level failures) raises vLLM's
  RuntimeError.
"""

import copy
import logging
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("Q38_FORM", "").strip() != "b1",
    reason="needs Q38_FORM=b1",
)

from tests.offload.test_raiden_store_offload import (  # noqa: E402
    FakeKVCacheStore,
    _ctx,
    _key,
    make_global_manager,
    seed_global_entries,
    seed_host_entries,
    sub_hashes,
)

STORE_LOGGER = "vllm.vllm_torchtpu.offload.raiden_store"


@pytest.fixture
def fresh_fail_count(monkeypatch):
    from vllm_torchtpu.offload import raiden_store

    monkeypatch.setattr(raiden_store, "_load_fail_count", 0)
    return raiden_store


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if "failed on" in r.getMessage()]


# -- store -------------------------------------------------------------------


def _x2_manager(store):
    return make_global_manager(
        store, tier_x2=True, x2_miss_ttl_s=60.0, kv_pool_group="q38x2-main.r1"
    )


def test_failed_peer_read_gives_back_pins_and_is_not_offered_again(
    fresh_fail_count, caplog
):
    store = FakeKVCacheStore()
    store.evict = MagicMock()
    m = _x2_manager(store)
    m.set_exclusive_restore(True)
    local, peer, healthy = _key(1), _key(2), _key(3)
    seed_host_entries(store, local)
    seed_host_entries(store, healthy)
    seed_global_entries(store, peer)
    store.simulate_evict(sub_hashes(peer))
    assert m.lookup(peer, _ctx("fail")).name == "HIT"

    m.prepare_load([local, peer], _ctx("fail"))
    m.submit_load_job(7, [local, peer], [5, 6], "fail")
    m.prepare_load([healthy], _ctx("ok"))
    m.submit_load_job(8, [healthy], [9], "ok")
    assert store.calls_named("read_remote")[0].args[0] == sub_hashes(peer)

    with (
        patch.object(m, "_excl_evict") as excl_evict,
        caplog.at_level(logging.WARNING, logger=STORE_LOGGER),
    ):
        store.complete_load(sub_hashes(local) + sub_hashes(healthy))
        store.complete_remote_read(sub_hashes(peer), success=False)
        finished = {f.job_id: f for f in m.poll_finished_jobs()}

    assert not finished[7].success
    assert finished[7].req_id == "fail"
    assert finished[7].failed_device_block_ids == [5, 6]
    assert finished[8].success and finished[8].failed_device_block_ids == []
    # Every pin back: the local load spent its pins, the peer read took none.
    assert store.pinned_hashes() == {}
    # Exclusive restore evicts only the healthy job's host copy.
    excl_evict.assert_called_once_with(sub_hashes(healthy))
    (line,) = _warnings(caplog)
    assert "load job 7 (req fail) failed on q38x2-main.r1" in line
    assert "local=0 remote=4 storage=0 of 8" in line
    assert "pinned=True pins_released=0 room_short=False" in line
    # The registry still names the peer's block, but it is not offered again
    # while the miss lasts.
    assert m.lookup(peer, _ctx("fail")).name == "MISS"
    assert m.x2_stats()["miss_cached"] == 1


def test_failed_host_pool_load_gives_back_its_pins(fresh_fail_count, caplog):
    store = FakeKVCacheStore()
    m = _x2_manager(store)
    key = _key(1)
    seed_host_entries(store, key)
    m.prepare_load([key], _ctx("fail"))
    m.submit_load_job(3, [key], [4], "fail")
    assert store.pinned_hashes() == dict.fromkeys(sub_hashes(key), 1)
    with caplog.at_level(logging.WARNING, logger=STORE_LOGGER):
        store.complete_load(sub_hashes(key), success=False)
        (job,) = m.poll_finished_jobs()
    assert not job.success and job.failed_device_block_ids == [4]
    assert store.pinned_hashes() == {}
    (line,) = _warnings(caplog)
    assert "local=4 remote=0 storage=0 of 4" in line
    assert "pins_released=4" in line
    # A host-pool entry stays: it is offered again.
    assert m.lookup(key, _ctx("fail")).name == "HIT"


def test_unpinned_load_logs_and_fails(fresh_fail_count, caplog):
    store = FakeKVCacheStore()
    m = _x2_manager(store)
    with caplog.at_level(logging.WARNING, logger=STORE_LOGGER):
        m.submit_load_job(5, [_key(1)], [2], "lost", pinned=False)
        (job,) = m.poll_finished_jobs()
    assert not job.success and job.req_id == "lost"
    (line,) = _warnings(caplog)
    assert "load job 5 (req lost)" in line and "pinned=False" in line


def test_failed_load_warnings_thin_out_after_twenty(fresh_fail_count, caplog):
    rs = fresh_fail_count
    with caplog.at_level(logging.WARNING, logger=STORE_LOGGER):
        for job_id in range(1, 201):
            rs.log_failed_load(job_id, f"r{job_id}", "s", sub_blocks=4, local=4)
    lines = _warnings(caplog)
    assert len(lines) == 22
    assert lines[19].startswith("TPURaidenOffloadingConnector: load job 20 ")
    assert lines[19].endswith("failed load jobs 20")
    assert "load job 100 " in lines[20] and "(one in 100 logged)" in lines[20]
    assert "load job 200 " in lines[21]


# -- connector ------------------------------------------------------------------


def _worker_connector(meta):
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingConnector

    conn = object.__new__(TPURaidenOffloadingConnector)
    conn.connector_worker = MagicMock()
    conn._fenced_jobs = {}
    conn._completed_jobs = {}
    conn._load_error_block_ids = set()
    conn._failed_recving = set()
    conn._pool_sync_tensors = []
    conn._pending_fences = []
    conn._connector_metadata = meta
    return conn


def _meta(**kwargs):
    from vllm_torchtpu.offload.raiden_connector import (
        RaidenOffloadingConnectorMetadata,
    )

    return RaidenOffloadingConnectorMetadata(load_jobs={}, store_jobs={}, **kwargs)


def test_scheduler_side_names_the_failed_jobs_request():
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler
    from vllm_torchtpu.offload.raiden_store import AdmissionOp, FinishedJob

    manager = MagicMock()
    manager.poll_finished_jobs.return_value = [
        FinishedJob(1, AdmissionOp.LOAD, False, "fail", [5, 6]),
        FinishedJob(2, AdmissionOp.LOAD, True, "ok"),
    ]
    sched = object.__new__(TPURaidenOffloadingScheduler)
    sched.config = SimpleNamespace(num_workers=2)
    sched._raiden_manager = manager
    sched._fence_pending = {}
    sched._parked_loads = {}
    stock = OffloadingConnectorMetadata(
        load_jobs={}, store_jobs={}, jobs_to_flush=set()
    )
    with patch.object(
        OffloadingConnectorScheduler, "build_connector_meta", return_value=stock
    ):
        meta = sched.build_connector_meta(MagicMock())
    assert meta.finished_load_jobs == {1: "fail", 2: "ok"}
    assert meta.failed_load_req_ids == ["fail"]
    assert meta.failed_load_device_block_ids == [5, 6]
    assert sched._parked_loads == {} and sched._fence_pending == {}


def test_worker_reports_the_request_not_the_blocks():
    from vllm_torchtpu.offload import raiden_connector as rc

    assert rc._REQUEST_LEVEL_LOAD_FAILURES
    conn = _worker_connector(
        _meta(
            finished_load_jobs={1: "fail", 2: "ok"},
            failed_load_req_ids=["fail"],
            failed_load_device_block_ids=[5, 6],
        )
    )
    res = conn.get_transfer_results(set())
    assert res.finished_recving == {"fail", "ok"}
    assert res.failed_recving == {"fail"}
    assert res.finished_sending == set()
    assert conn.get_block_ids_with_load_errors() == set()
    assert conn._completed_jobs == {1: 1, 2: 1}


def test_without_request_level_failures_the_blocks_are_reported(monkeypatch):
    from vllm_torchtpu.offload import raiden_connector as rc

    monkeypatch.setattr(rc, "_REQUEST_LEVEL_LOAD_FAILURES", False)
    conn = _worker_connector(
        _meta(
            finished_load_jobs={1: "fail"},
            failed_load_req_ids=["fail"],
            failed_load_device_block_ids=[5, 6],
        )
    )
    assert conn.get_finished(set()) == (set(), {"fail"})
    assert conn.get_block_ids_with_load_errors() == {5, 6}
    assert conn.get_block_ids_with_load_errors() == set()


# -- vLLM scheduler ------------------------------------------------------------

BLOCK = 16
PREFIX_BLOCKS = 8
TAIL_BLOCKS = 8
EXTERNAL_BLOCKS = 4


class _HMAConnector(MagicMock):
    """A scheduler-side connector stand-in that supports the hybrid allocator
    (the served TPUMultiConnector does)."""


def _hybrid_scheduler():
    from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA

    SupportsHMA.register(_HMAConnector)
    import torch
    from vllm.config import (
        CacheConfig,
        DeviceConfig,
        KVTransferConfig,
        ModelConfig,
        SchedulerConfig,
        VllmConfig,
    )
    from vllm.v1.core.sched import scheduler as sched_mod
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        SlidingWindowSpec,
    )
    from vllm.v1.structured_output import StructuredOutputManager

    model = ModelConfig(model="facebook/opt-125m", dtype="float16", seed=42)
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=16,
            max_num_batched_tokens=4096,
            max_model_len=4096,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
        ),
        model_config=model,
        cache_config=CacheConfig(
            block_size=BLOCK, gpu_memory_utilization=0.9, enable_prefix_caching=True
        ),
        # The served prefill's connector config: TPUMultiConnector, producer.
        kv_transfer_config=KVTransferConfig(
            kv_connector="TPUMultiConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={"connectors": []},
            kv_load_failure_policy="recompute",
        ),
        device_config=DeviceConfig("cpu"),
    )
    spec = dict(block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32)
    kv_cache_config = KVCacheConfig(
        num_blocks=1000,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["full"], FullAttentionSpec(**spec)),
            KVCacheGroupSpec(
                ["swa"], SlidingWindowSpec(**spec, sliding_window=4 * BLOCK)
            ),
        ],
    )
    vllm_config.cache_config.num_gpu_blocks = 1000
    connector = _HMAConnector()
    connector.request_finished_all_groups.return_value = (False, None)
    connector.take_events.return_value = ()
    connector.get_kv_connector_stats.return_value = None
    with patch.object(
        sched_mod.KVConnectorFactory, "create_connector", return_value=connector
    ):
        scheduler = sched_mod.Scheduler(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            log_stats=True,
            structured_output_manager=StructuredOutputManager(vllm_config),
            block_size=BLOCK,
        )
    assert len(scheduler.kv_cache_config.kv_cache_groups) == 2
    assert scheduler.recompute_kv_load_failures
    return scheduler, connector


def _request(req_id, tokens):
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    init_none_hash(sha256)
    params = SamplingParams(max_tokens=8)
    params.update_from_generation_config({}, 2)
    return Request(
        request_id=req_id,
        prompt_token_ids=list(tokens),
        sampling_params=params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK, sha256),
    )


def _model_output(scheduled_req_ids, kv_connector_output=None):
    from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT

    out = copy.copy(EMPTY_MODEL_RUNNER_OUTPUT)
    out.req_ids = list(scheduled_req_ids)
    out.req_id_to_index = {r: i for i, r in enumerate(scheduled_req_ids)}
    out.sampled_token_ids = [[7] for _ in scheduled_req_ids]
    out.kv_connector_output = kv_connector_output
    return out


def _two_waiting_for_loads():
    """A scheduler whose 'fail' and 'ok' requests each hold a local prefix hit
    and an async external load (WAITING_FOR_REMOTE_KVS)."""
    from vllm.v1.request import RequestStatus

    scheduler, connector = _hybrid_scheduler()
    prefix = list(range(1000, 1000 + PREFIX_BLOCKS * BLOCK))
    external = {}
    connector.get_num_new_matched_tokens.side_effect = lambda req, n: (
        external.get(req.request_id, 0),
        external.get(req.request_id, 0) > 0,
    )
    # The prefix computed once and cached in HBM.
    scheduler.add_request(_request("prime", prefix))
    out = scheduler.schedule()
    scheduler.update_from_output(out, _model_output(["prime"]))
    scheduler.finish_requests("prime", RequestStatus.FINISHED_ABORTED)

    external.update(fail=EXTERNAL_BLOCKS * BLOCK, ok=EXTERNAL_BLOCKS * BLOCK)
    for i, req_id in enumerate(("fail", "ok")):
        tail = range(5000 + 1000 * i, 5000 + 1000 * i + TAIL_BLOCKS * BLOCK)
        scheduler.add_request(_request(req_id, prefix + list(tail)))
    out = scheduler.schedule()
    loaded = (PREFIX_BLOCKS + EXTERNAL_BLOCKS) * BLOCK
    for req_id in ("fail", "ok"):
        req = scheduler.requests[req_id]
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == loaded
    # The local prefix came from HBM, not from the connector.
    blocks = scheduler.kv_cache_manager.get_block_ids
    assert blocks("fail")[0][:PREFIX_BLOCKS] == blocks("ok")[0][:PREFIX_BLOCKS]
    return scheduler, connector, external, out


def _worker_outputs(scheduler, request_level: bool):
    """Each of two workers' KVConnectorOutput for a step that finished both
    loads, 'fail' failed: TPUMultiConnector over a PD child and the offload
    connector, built as the TPU runner builds it."""
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorBase_V1,
        KVConnectorTransferResults,
    )

    from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
        TPUMultiConnector,
    )
    from vllm_torchtpu.offload import raiden_connector as rc
    from vllm_torchtpu.runner.tpu_runner import _build_kv_connector_output

    failed_blocks = [
        b for group in scheduler.kv_cache_manager.get_block_ids("fail") for b in group
    ][-EXTERNAL_BLOCKS:]
    outputs = []
    for _ in range(2):
        offload = _worker_connector(
            _meta(
                finished_load_jobs={11: "fail", 12: "ok"},
                failed_load_req_ids=["fail"],
                failed_load_device_block_ids=failed_blocks,
            )
        )
        if not request_level:
            # The connector without request-level failures: vLLM's default
            # results (failed_recving empty) and the failed blocks as ids.
            offload.get_transfer_results = (
                lambda ids, c=offload: KVConnectorBase_V1.get_transfer_results(c, ids)
            )
        pd_child = MagicMock()
        pd_child.get_transfer_results.return_value = KVConnectorTransferResults()
        pd_child.get_block_ids_with_load_errors.return_value = set()
        multi = object.__new__(TPUMultiConnector)
        multi._connectors = [pd_child, offload]
        multi._extra_async_saves = {}
        # tpu_runner.get_finished_kv_transfers, the KV part of it.
        with patch.object(rc, "_REQUEST_LEVEL_LOAD_FAILURES", request_level):
            res = multi.get_transfer_results(set())
            invalid = multi.get_block_ids_with_load_errors()
        outputs.append(
            _build_kv_connector_output(
                finished_sending=res.finished_sending or None,
                finished_recving=res.finished_recving or None,
                kv_connector_worker_meta=None,
                invalid_block_ids=invalid,
                invalid_block_group_index=None,
                kv_connector_stats=None,
                failed_recving=set(res.failed_recving or ()),
            )
        )
    return outputs


def _aggregate(kv_outputs):
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator

    aggregator = KVOutputAggregator(expected_finished_count=2)
    return aggregator.aggregate([_model_output([], kv) for kv in kv_outputs])


def test_failed_load_recomputes_from_the_local_prefix():
    from vllm.v1.request import RequestStatus

    scheduler, connector, external, out = _two_waiting_for_loads()
    model_output = _aggregate(_worker_outputs(scheduler, request_level=True))
    kv = model_output.kv_connector_output
    assert kv.failed_recving == {"fail"}
    assert kv.finished_recving == {"fail", "ok"}
    assert not kv.invalid_block_ids

    # (a) no RuntimeError.
    scheduler.update_from_output(out, model_output)
    assert scheduler.failed_recving_kv_req_ids == {"fail"}
    assert scheduler.requests["fail"].num_computed_tokens == 0
    assert scheduler.requests["ok"].num_computed_tokens == (
        (PREFIX_BLOCKS + EXTERNAL_BLOCKS) * BLOCK
    )

    # The store offers the failed request nothing more (its peer keys are
    # remembered misses); the next schedule recomputes it from HBM.
    external.pop("fail")
    out2 = scheduler.schedule()
    fail, ok = scheduler.requests["fail"], scheduler.requests["ok"]
    # (c) not left waiting: scheduled, from the local prefix.
    assert fail.status == RequestStatus.RUNNING
    assert out2.num_scheduled_tokens["fail"] == (
        fail.num_tokens - PREFIX_BLOCKS * BLOCK
    )
    assert scheduler.failed_recving_kv_req_ids == set()
    # (d) the healthy request keeps the tokens it loaded.
    assert ok.status == RequestStatus.RUNNING
    assert out2.num_scheduled_tokens["ok"] == (
        ok.num_tokens - (PREFIX_BLOCKS + EXTERNAL_BLOCKS) * BLOCK
    )


def test_planted_control_block_ids_raise_on_two_groups():
    scheduler, _, _, out = _two_waiting_for_loads()
    model_output = _aggregate(_worker_outputs(scheduler, request_level=False))
    kv = model_output.kv_connector_output
    assert not kv.failed_recving
    assert kv.invalid_block_ids
    # (e) vLLM's own refusal, word for word.
    with pytest.raises(
        RuntimeError,
        match=(
            r"^A KV connector reported block-level load failures "
            r"\(invalid_block_ids\) which is not supported for models with "
            r"multiple KV cache groups\. Connectors must report failed requests "
            r"via KVConnectorTransferResults\.failed_recving instead\.$"
        ),
    ):
        scheduler.update_from_output(out, model_output)


def test_end_to_end_under_the_engine_core_patches():
    """The two scheduler checks above, with the TPU patches the served engine
    core applies to vLLM's scheduler (patch_registry "engine_core"), in a fresh
    process since the patches are global."""
    code = (
        "from vllm_torchtpu import patch_registry\n"
        "patch_registry.apply('engine_core')\n"
        "from vllm.v1.core.sched.scheduler import Scheduler\n"
        "assert Scheduler.__dict__.get('_tpu_hybrid_kv_load_failure_patch')\n"
        "import tests.offload.test_offload_load_failure_hybrid_b1 as t\n"
        "t.test_failed_load_recomputes_from_the_local_prefix()\n"
        "t.test_planted_control_block_ids_raise_on_two_groups()\n"
        "print('engine-core patched: ok')\n"
    )
    plugins = [m for m in sys.modules if m == "x2_stub_plugin"]
    prelude = "".join(f"import {m}\n" for m in plugins)
    res = subprocess.run(
        [sys.executable, "-c", prelude + code],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert res.returncode == 0, res.stderr[-4000:]
    assert "engine-core patched: ok" in res.stdout
