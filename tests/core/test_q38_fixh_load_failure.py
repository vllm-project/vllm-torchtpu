# SPDX-License-Identifier: Apache-2.0
"""q38 FIX-H (DKVE-FIXH-1, 2026-12-01): a failed host-tier load never kills a multi-group engine; with fix E on, a
draft window that loses its pins drops only the draft window. CPU, Q38_FORM=<form> (b1, b3, b3fe, q38f, q38fxe).

The defect (T38l eon prefill, 2026-12-01 09:46:35Z): the offload connector (offload/raiden_connector.py) reported a
failed load as block ids (KVConnectorOutput.invalid_block_ids); vLLM v0.31.0's Scheduler._handle_invalid_blocks raises
"A KV connector reported block-level load failures (invalid_block_ids) which is not supported for models with multiple
KV cache groups ..." for a hybrid model, so the engine core died (EngineDeadError).

Every row prints 'FIXH ROW <name> ...'. Real code on the path, stubs only around it:
- KA        vLLM's own Scheduler._handle_invalid_blocks (the function of the T38l traceback) raises that error for two
            KV cache groups and returns nothing for one group (the image's contract; no form code).
- SCHED     the form's TPURaidenOffloadingScheduler.build_connector_meta with one failed load job (FinishedJob
            success=False): the metadata carries the job's blocks AND its request (failed_load_req_ids), the failure is
            counted (_q38_fixh_tel) and logged (WARNING 'q38 FIX-H: offload-tier load job').
- CHAIN-F   scheduler meta -> two workers' real TPURaidenOffloadingConnector inside a real TPUMultiConnector (vLLM's
            MultiConnector.get_transfer_results) -> the form runner's real TPUModelRunner.kv_connector_no_forward
            (get_finished_kv_transfers + _build_kv_connector_output) -> vLLM's real KVOutputAggregator -> vLLM's real
            Scheduler.update_from_output with two KV cache groups, kv_load_failure_policy "fail" (vLLM's default):
            no exception, invalid_block_ids empty, failed_recving == {r1}, r1 ends FINISHED_ERROR and is freed.
            On the unfixed tree this row raises the T38l RuntimeError (the known-answer reproduction).
- CHAIN-R   the same chain under "recompute": r1 has num_computed_tokens 0, is in failed_recving_kv_req_ids and
            finished_recving_kv_req_ids, and vLLM's _update_waiting_for_remote_kv frees its blocks for the retry.
- CHAIN-1G  control: one KV cache group keeps today's block-level report (invalid_block_ids == the job's blocks).
- DROP      fix E stage 2 (core.producer_draft_cache.update_state_after_alloc_e) with a manager whose draft keys lose
            their pins: the job loads the target only (keys, blocks, group sizes), the draft group loads nothing at
            the index an empty window has, Dp falls to d_start (request attr), the window is (d_start, d_start), the
            draft managers' cache_blocks clip stops at d_start, and the target keys are the in-flight set.
- TPIN      a target that loses its pins fails the whole job as before (unpinned spec over every key, Dp untouched).
- BOTH      both parts pinned: one pinned spec over every key in the job's order, nothing dropped (today's job).
- DEDUP     draft_tier_lookup (vLLM's real _maximal_prefix_lookup underneath): a draft chunk another request's load
            has in flight (_chunks_being_loaded) ends the draft run; without one the run is the whole window.
- PUB       the PD producer publishes min(recorded Dp, the request's Dp) (Qwen4ExpRaidenConnector
            .request_finished_all_groups with its parent's call stubbed).
- POST      (v2, H2 after launch) a launched fix-E load whose only failed child is the draft tier class (the form's real
            TieredOffloadingManager._child_finished) drops the draft window in the form's real build_connector_meta
            (fix E's hook): nothing reported, Dp 64 -> 16, counted. Forms without host-tier classes (q38f, q38fxe)
            cannot name the failed groups: the failure is reported for the request.
- POSTT     a target-class child failure after launch is always reported for the request (never diverted).
"""

import functools
import hashlib
import inspect
import os
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

FORM = os.environ.get("Q38_FORM", "")
T38L_ERR = "block-level load failures (invalid_block_ids)"


def out(msg):
    print(f"FIXH ROW {msg}", flush=True)


class _Log:
    """Stands in for a module logger: records (level, rendered message)."""

    def __init__(self):
        self.lines = []

    def _rec(self, level, msg, *args, **kwargs):
        try:
            text = msg % args if args else str(msg)
        except Exception:  # never fail the code under test on a format slip
            text = f"{msg} {args}"
        self.lines.append((level, text))

    def warning(self, msg, *a, **k):
        self._rec("WARNING", msg, *a, **k)

    def info(self, msg, *a, **k):
        self._rec("INFO", msg, *a, **k)

    def debug(self, msg, *a, **k):
        self._rec("DEBUG", msg, *a, **k)

    def error(self, msg, *a, **k):
        self._rec("ERROR", msg, *a, **k)

    def exception(self, msg, *a, **k):
        self._rec("ERROR", msg, *a, **k)

    def warning_once(self, msg, *a, **k):
        self._rec("WARNING", msg, *a, **k)

    def info_once(self, msg, *a, **k):
        self._rec("INFO", msg, *a, **k)

    def debug_once(self, msg, *a, **k):
        self._rec("DEBUG", msg, *a, **k)


def test_fixh_info_pins():
    """INFO (never fails): the image's vLLM files this proof leans on, by sha256, and the form's gate."""
    import vllm
    from vllm.distributed.kv_transfer.kv_connector import utils as kvu
    from vllm.distributed.kv_transfer.kv_connector.v1 import base, multi_connector
    from vllm.v1.core.sched import scheduler as vsched

    def sha(mod):
        return hashlib.sha256(open(inspect.getsourcefile(mod), "rb").read()).hexdigest()[:16]

    from vllm_torchtpu.offload import raiden_connector as rc

    out(
        f"INFO form={FORM or '-'} vllm={getattr(vllm, '__version__', '?')} scheduler.py={sha(vsched)} "
        f"multi_connector.py={sha(multi_connector)} base.py={sha(base)} kv_connector/utils.py={sha(kvu)} "
        f"request_level_gate={getattr(rc, '_REQUEST_LEVEL_LOAD_FAILURES', 'absent')} "
        f"raiden_connector={inspect.getsourcefile(rc)}"
    )


# ---------------------------------------------------------------- scheduler-side stubs (vLLM v0.31.0 Scheduler)


class _Queue(list):
    def remove_requests(self, reqs):
        for r in list(reqs):
            if r in self:
                self.remove(r)


class _Req:
    def __init__(self, rid, status, num_computed_tokens=64, num_tokens=100):
        self.request_id = rid
        self.status = status
        self.num_computed_tokens = num_computed_tokens
        self.num_tokens = num_tokens
        self.num_preemptions = 0
        self.client_index = 0
        self.trace_headers = None

    def is_finished(self):
        from vllm.v1.request import RequestStatus

        return RequestStatus.is_finished(self.status)

    def get_finished_reason(self):
        from vllm.v1.request import RequestStatus

        return RequestStatus.get_finished_reason(self.status)

    def take_events(self):
        return None


class _KVM:
    def __init__(self):
        self.freed = []

    def free(self, request):
        self.freed.append(request.request_id)

    def get_block_ids(self, req_id):
        return ([11, 12, 13, 14],)  # one group (CHAIN-1G: vLLM's single-group recovery reads it)

    def take_events(self):
        return None


class _SchedConnector:
    def __init__(self):
        self.outputs = []

    def update_connector_output(self, output):
        self.outputs.append(output)

    def get_kv_connector_stats(self):
        return None

    def take_events(self):
        return []


def make_vllm_scheduler(n_groups: int, recompute: bool):
    """vLLM v0.31.0's Scheduler without __init__: exactly the attributes update_from_output reads outside its
    per-request loop on an empty batch (read from the pinned source), plus _free_request / make_stats /
    _mark_prefix_replay stubbed on the instance (they sit after the failure handling and need a full engine)."""
    from vllm.v1.core.sched.scheduler import Scheduler

    s = Scheduler.__new__(Scheduler)
    s.kv_cache_config = NS(kv_cache_groups=[NS(name=f"g{i}") for i in range(n_groups)])
    s.block_size = 16
    s.recompute_kv_load_failures = recompute
    s.requests = {}
    s.failed_recving_kv_req_ids = set()
    s.finished_recving_kv_req_ids = set()
    s.defer_block_free = False
    s.perf_metrics = None
    s.kv_holding_waiting = _Queue()
    s.waiting = _Queue()
    s.deferred_waiting = set()
    s.running = []
    s.num_waiting_for_streaming_input = 0
    s.grammar_compile_error_reqs = set()
    s.encoder_cache_mismatch_reqs = set()
    s.ec_connector = None
    s.connector = _SchedConnector()
    s.kv_cache_manager = _KVM()
    s.kv_event_publisher = None
    s.finished_req_ids_dict = None
    freed = []
    s._free_request = lambda request, delay_free_blocks=False: freed.append((request.request_id, delay_free_blocks))
    s.make_stats = lambda *a, **k: None
    s._mark_prefix_replay = lambda request, n: 0
    return s, freed


def test_fixh_ka_vllm_rejects_block_level():
    from vllm.v1.core.sched.scheduler import Scheduler

    s2, _ = make_vllm_scheduler(2, recompute=False)
    with pytest.raises(RuntimeError) as err:
        Scheduler._handle_invalid_blocks(s2, {11, 12}, {})
    assert T38L_ERR in str(err.value)
    s1, _ = make_vllm_scheduler(1, recompute=False)
    assert Scheduler._handle_invalid_blocks(s1, {11, 12}, {}) == set()
    out(f"KA PASS 2 groups -> RuntimeError '{str(err.value)[:90]}...'; 1 group -> set()")


# ---------------------------------------------------------------- connector side


def _failed_job(rid="r1", job_id=7, blocks=(11, 12)):
    from vllm_torchtpu.offload.raiden_store import AdmissionOp, FinishedJob

    return FinishedJob(job_id=job_id, op=AdmissionOp.LOAD, success=False, req_id=rid,
                       failed_device_block_ids=list(blocks))


class _FakeManager:
    def __init__(self, finished):
        self._finished = list(finished)

    def poll_finished_jobs(self):
        f, self._finished = self._finished, []
        return f


def build_failed_meta():
    """The form's scheduler-side build_connector_meta (vLLM's stock half patched to an empty meta, as
    tests/offload/test_raiden_store_offload.py does) with one failed load job. Returns (meta, sched, log)."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import OffloadingConnectorMetadata
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import OffloadingConnectorScheduler

    from vllm_torchtpu.offload import raiden_connector as rc

    sched = object.__new__(rc.TPURaidenOffloadingScheduler)
    sched.config = NS(num_workers=2)
    sched._raiden_manager = _FakeManager([_failed_job()])
    sched._fence_pending = {}
    log = _Log()
    stock = OffloadingConnectorMetadata(load_jobs={}, store_jobs={}, jobs_to_flush=set())
    with patch.object(OffloadingConnectorScheduler, "build_connector_meta", return_value=stock), \
            patch.object(rc, "logger", log):
        meta = sched.build_connector_meta(NS())
    return meta, sched, log


def test_fixh_sched_meta():
    meta, sched, log = build_failed_meta()
    assert meta.finished_load_jobs == {7: "r1"}
    assert meta.failed_load_device_block_ids == [11, 12]
    assert getattr(meta, "failed_load_req_ids", None) == ["r1"], "the failed load's request is not in the metadata"
    tel = sched.__dict__.get("_q38_fixh_tel")
    assert tel is not None and tel.get("failed_load_jobs") == 1, f"failure not counted: {tel}"
    warn = [t for lv, t in log.lines if lv == "WARNING" and "q38 FIX-H: offload-tier load job 7 (req r1) failed" in t]
    assert warn, f"failure not logged at WARNING: {log.lines}"
    assert sched.telemetry["failed_load_blocks"] == 2 and sched.telemetry["loads_done"] == 1
    out(f"SCHED PASS meta req ids {meta.failed_load_req_ids} blocks {meta.failed_load_device_block_ids} tel {tel} "
        f"log '{warn[0][:100]}'")


class _PDChild:
    """The PD (Raiden) child of the prefill's TPUMultiConnector, idle this step."""

    def get_transfer_results(self, finished_req_ids):
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults

        return KVConnectorTransferResults()

    def get_block_ids_with_load_errors(self):
        return set()

    def get_block_ids_with_load_errors_group_index(self):
        return None

    def build_connector_worker_meta(self):
        return None

    def get_kv_connector_stats(self):
        return None

    def clear_connector_metadata(self):
        pass


def worker_output(meta, n_groups):
    """One worker: the form's real offload connector in a real TPUMultiConnector, read by the form runner's real
    kv_connector_no_forward. Returns the ModelRunnerOutput."""
    from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import TPUMultiConnector
    from vllm_torchtpu.offload import raiden_connector as rc
    from vllm_torchtpu.runner import tpu_runner

    conn = object.__new__(rc.TPURaidenOffloadingConnector)
    conn.connector_worker = NS()
    conn.connector_scheduler = None
    conn._fenced_jobs = {}
    conn._completed_jobs = {}
    conn._load_error_block_ids = set()
    conn._pool_sync_tensors = []
    conn._pending_fences = []
    conn._kv_cache_config = NS(kv_cache_groups=[NS(name=f"g{i}") for i in range(n_groups)])
    conn._connector_metadata = meta
    multi = object.__new__(TPUMultiConnector)
    multi._connectors = [_PDChild(), conn]
    multi._extra_async_saves = {}
    multi._connector_metadata = None
    runner = NS(
        maybe_setup_kv_connector=lambda *a, **k: None,
        _stage_timing=NS(take_samples=lambda: ([], [])),
        _submit_deferred_kv_loads=lambda: None,
    )
    runner.get_finished_kv_transfers = functools.partial(tpu_runner.TPUModelRunner.get_finished_kv_transfers, runner)
    with patch.object(tpu_runner, "has_kv_transfer_group", return_value=True), \
            patch.object(tpu_runner, "get_kv_transfer_group", return_value=multi), \
            patch.object(tpu_runner.dist_utils, "get_raiden_inline_load", return_value=False):
        return tpu_runner.TPUModelRunner.kv_connector_no_forward(runner, NS(finished_req_ids=set()), None)


def run_chain(n_groups: int, recompute: bool):
    """Scheduler meta -> 2 workers -> vLLM's KVOutputAggregator -> vLLM's Scheduler.update_from_output."""
    import copy

    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus

    meta, _, _ = build_failed_meta()
    outs = [copy.copy(worker_output(meta, n_groups)) for _ in range(2)]
    agg = KVOutputAggregator(2).aggregate(outs, 0)
    kvo = agg.kv_connector_output
    s, freed = make_vllm_scheduler(n_groups, recompute)
    r1 = _Req("r1", RequestStatus.WAITING_FOR_REMOTE_KVS)
    s.requests["r1"] = r1
    s.waiting.append(r1)
    s.kv_holding_waiting.append(r1)
    engine_out = Scheduler.update_from_output(s, NS(num_scheduled_tokens={}, total_num_scheduled_tokens=0), agg)
    return kvo, s, freed, r1, engine_out


def test_fixh_chain_fail_policy():
    from vllm.v1.request import RequestStatus

    kvo, s, freed, r1, engine_out = run_chain(2, recompute=False)
    assert not kvo.invalid_block_ids, f"block ids reached vLLM: {kvo.invalid_block_ids}"
    assert set(kvo.failed_recving or ()) == {"r1"}, f"failed_recving {kvo.failed_recving}"
    assert set(kvo.finished_recving or ()) == {"r1"}
    assert r1.status == RequestStatus.FINISHED_ERROR, f"r1 status {r1.status}"
    assert freed == [("r1", True)] and "r1" not in s.requests and s.kv_cache_manager.freed == ["r1"]
    from vllm.v1.engine import FinishReason

    reasons = [o.finish_reason for eco in engine_out.values() for o in eco.outputs if o.request_id == "r1"]
    assert reasons == [FinishReason.ERROR], f"engine outputs for r1: {reasons}"
    out(f"CHAIN-F PASS invalid_block_ids {set(kvo.invalid_block_ids)} failed_recving {set(kvo.failed_recving)} "
        f"r1 {r1.status.name} finish_reason {reasons[0]} freed {s.kv_cache_manager.freed}")


def test_fixh_chain_recompute_policy():
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus

    kvo, s, freed, r1, _ = run_chain(2, recompute=True)
    assert not kvo.invalid_block_ids and set(kvo.failed_recving or ()) == {"r1"}
    assert r1.status == RequestStatus.WAITING_FOR_REMOTE_KVS and r1.num_computed_tokens == 0
    assert "r1" in s.failed_recving_kv_req_ids and "r1" in s.finished_recving_kv_req_ids
    Scheduler._update_waiting_for_remote_kv(s, r1)
    assert s.kv_cache_manager.freed == ["r1"] and "r1" not in s.failed_recving_kv_req_ids
    out(f"CHAIN-R PASS r1 num_computed_tokens {r1.num_computed_tokens} -> retry frees {s.kv_cache_manager.freed}")


def test_fixh_chain_single_group_unchanged():
    kvo, s, freed, r1, _ = run_chain(1, recompute=True)
    assert set(kvo.invalid_block_ids) == {11, 12} and not kvo.failed_recving
    assert r1.num_computed_tokens == 0 and "r1" in s.failed_recving_kv_req_ids  # vLLM's block-level recovery
    out(f"CHAIN-1G PASS one group keeps block ids {sorted(kvo.invalid_block_ids)} (failed_recving empty)")


# ---------------------------------------------------------------- fix E stage 2 (producer_draft_cache)

TPC = 16


class _Spec:
    """Offloading config of one group (the fields update_state_after_alloc_e / draft_tier_lookup read)."""

    def __init__(self, group_idx):
        self.group_idx = group_idx
        self.tokens_per_block = TPC
        self.tokens_per_chunk = TPC
        self.sliding_window_size_in_chunks = None
        self.is_eagle_group = False


class _Prep:
    """prepare_load: a call that includes any key of `lose` loses its pin race (unpinned, as raiden_store /
    tier_classes return then); records every call."""

    def __init__(self, lose=()):
        self.lose = set(lose)
        self.calls = []

    def prepare_load(self, keys, ctx):
        from vllm_torchtpu.offload.raiden_store import RaidenLoadStoreSpec

        keys = list(keys)
        self.calls.append(keys)
        return RaidenLoadStoreSpec(keys, pinned=not (self.lose & set(keys)))

    def lookup(self, key, ctx):
        from vllm.v1.kv_offload.base import LookupResult

        return LookupResult.HIT


class _Sched:
    pass


def e_sched(lose=()):
    """Two offloading groups: config 0 = target group 0, config 1 = the draft group 1 (fix E's tier window)."""
    from vllm.v1.kv_offload.base import OffloadPolicy

    from vllm_torchtpu.core import producer_draft_cache as pdc

    s = _Sched()
    s.config = NS(kv_group_configs=[_Spec(0), _Spec(1)], blocks_per_chunk=1, num_workers=2)
    s.manager = _Prep(lose)
    s._current_batch_allocated_block_ids = set()
    s._current_batch_load_jobs = {}
    s._jobs = {}
    s._chunks_being_loaded = set()
    s._generate_job_id = lambda: 5
    s._events_tracker = NS(record_lookup=lambda *a, **k: None)
    s.__dict__[pdc._TIER] = (1,)
    s.__dict__[pdc._TIER_TEL] = dict(lookups=0, deferred=0, windows=0, window_tokens=0, loads=0, load_tokens=0)
    tkeys = [b"t%d" % i for i in range(4)]
    dkeys = [b"d%d" % i for i in range(4)]
    req = NS(request_id="r1")
    rs = NS(num_locally_computed_tokens=32, partial_tail_boundary=None, req=req, req_context=NS(req_id="r1"),
            group_states=[NS(offload_keys=tkeys, next_stored_chunk_idx=0), NS(offload_keys=dkeys,
                                                                              next_stored_chunk_idx=0)],
            offloading_context=NS(policy=OffloadPolicy.CHUNK_LEVEL), transfer_jobs=set())
    s._req_status = {"r1": rs}
    return s, req, rs, tkeys, dkeys


def e_blocks():
    """Target blocks 100..103 (0-1 cached), draft blocks 200..203 (0 cached), 4 blocks of 16 tokens each."""
    def blk(i, cached):
        return NS(block_id=i, is_null=False, block_hash=(b"h" if cached else None))

    return NS(blocks=[[blk(100, 1), blk(101, 1), blk(102, 0), blk(103, 0)],
                      [blk(200, 1), blk(201, 0), blk(202, 0), blk(203, 0)]])


def run_alloc_e(lose):
    """Hl 32, external 32 (Hp 64), draft window [16, 64) measured by the first allocation (Dp 64)."""
    from vllm_torchtpu.core import producer_draft_cache as pdc

    s, req, rs, tkeys, dkeys = e_sched(lose)
    setattr(req, pdc.TIER_ATTR, (16, 64))
    setattr(req, pdc.REQUEST_ATTR, 64)
    log = _Log()
    with patch.object(pdc, "logger", log):
        pdc.update_state_after_alloc_e(s, req, e_blocks(), 32)
    (job,) = s._current_batch_load_jobs.values()
    return s, req, job, tkeys, dkeys, log


def test_fixh_drop_draft_pin():
    from vllm_torchtpu.core import producer_draft_cache as pdc

    s, req, job, tkeys, dkeys, log = run_alloc_e(lose={b"d2"})
    src, dst = job.src_spec, job.dst_spec
    assert src.pinned, "the target load was failed with the draft window"
    assert list(src.keys) == tkeys[2:4], f"job keys {src.keys}"
    assert dst.block_ids.tolist() == [102, 103], f"job blocks {dst.block_ids.tolist()}"
    assert list(dst.group_sizes) == [2, 0] and list(dst.block_indices) == [2, 1]
    assert getattr(req, pdc.REQUEST_ATTR) == 16, f"Dp {getattr(req, pdc.REQUEST_ATTR)}"
    assert tuple(getattr(req, pdc.TIER_ATTR)) == (16, 16)
    assert s._chunks_being_loaded == set(tkeys[2:4]) and s._jobs[5].keys == set(tkeys[2:4])
    seen = []
    single = NS(cache_blocks=lambda request, n, *a, **k: seen.append(n))
    pdc._clip_cache_blocks(single, {})
    single.cache_blocks(req, 64)
    assert seen == [16], f"draft cache_blocks hashed up to {seen}, not the dropped window's start"
    assert s.manager.calls == [tkeys[2:4], dkeys[1:4]], f"prepare calls {s.manager.calls}"
    warn = [t for lv, t in log.lines if lv == "WARNING" and "q38 FIX-H: draft window [16, 64)" in t]
    assert warn, f"drop not logged: {log.lines}"
    out(f"DROP PASS job keys {list(src.keys)} blocks {dst.block_ids.tolist()} sizes {list(dst.group_sizes)} "
        f"Dp 64 -> {getattr(req, pdc.REQUEST_ATTR)} cache clip {seen} log '{warn[0][:80]}'")


def test_fixh_target_pin_fails_job():
    from vllm_torchtpu.core import producer_draft_cache as pdc

    s, req, job, tkeys, dkeys, _ = run_alloc_e(lose={b"t3"})
    assert not job.src_spec.pinned and list(job.src_spec.keys) == tkeys[2:4] + dkeys[1:4]
    assert job.dst_spec.block_ids.tolist() == [102, 103, 201, 202, 203]
    assert getattr(req, pdc.REQUEST_ATTR) == 64 and tuple(getattr(req, pdc.TIER_ATTR)) == (16, 64)
    out("TPIN PASS target pin lost -> one unpinned job over every key (fails, reported per request); Dp untouched")


def test_fixh_both_pinned_unchanged():
    from vllm_torchtpu.core import producer_draft_cache as pdc

    s, req, job, tkeys, dkeys, _ = run_alloc_e(lose=())
    assert job.src_spec.pinned and list(job.src_spec.keys) == tkeys[2:4] + dkeys[1:4]
    assert job.dst_spec.block_ids.tolist() == [102, 103, 201, 202, 203]
    assert list(job.dst_spec.group_sizes) == [2, 3] and list(job.dst_spec.block_indices) == [2, 1]
    assert getattr(req, pdc.REQUEST_ATTR) == 64
    out("BOTH PASS both pinned -> one pinned job over every key in order, Dp 64 (today's job)")


def test_fixh_dedup_inflight_draft_chunk():
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import OffloadingConnectorScheduler

    from vllm_torchtpu.core import producer_draft_cache as pdc

    got = {}
    for name, loading in (("free", set()), ("inflight", {b"d2"})):
        s, req, rs, tkeys, dkeys = e_sched()
        s._maximal_prefix_lookup = functools.partial(OffloadingConnectorScheduler._maximal_prefix_lookup, s)
        s._chunks_being_loaded = set(loading)
        setattr(req, pdc.LOCAL_ATTR, 16)
        got[name] = pdc.draft_tier_lookup(s, rs, 32)
    assert got["free"] == (16, 64), got
    assert got["inflight"] == (16, 32), f"a draft chunk in flight did not end the draft run: {got}"
    out(f"DEDUP PASS window without an in-flight chunk {got['free']}, with d2 in flight {got['inflight']}")


def test_fixh_publish_capped():
    from vllm_torchtpu.core import producer_draft_cache as pdc
    from vllm_torchtpu.models.vllm.qwen4_exp import pd_connector as pdm
    from vllm_torchtpu.models.vllm.qwen4_exp.pd_staging import PRODUCER_DRAFT_HIT_PARAM

    cls = pdm.Qwen4ExpRaidenConnector
    conn = object.__new__(cls)
    conn._producer_hits = {"r1": 64}
    conn._producer_draft_hits = {"r1": 48}
    conn._held_draft_skip = lambda block_ids: None
    req = NS(request_id="r1", num_cached_tokens=64)
    setattr(req, pdc.REQUEST_ATTR, 32)
    with patch.object(cls.__mro__[1], "request_finished_all_groups", return_value=(False, {"num_tokens": 100})):
        _, params = cls.request_finished_all_groups(conn, req, [])
    assert params[PRODUCER_DRAFT_HIT_PARAM] == 32, f"published Dp {params.get(PRODUCER_DRAFT_HIT_PARAM)}"
    out(f"PUB PASS recorded Dp 48, request Dp 32 -> published {params[PRODUCER_DRAFT_HIT_PARAM]}")


# ---------------------------------------------------------------- H2 after launch (draft-class-only failure)


def _has_tier_classes():
    import importlib.util

    return importlib.util.find_spec("vllm_torchtpu.offload.tier_classes") is not None


def post_launch(failed_class: int):
    """A fix-E load job 9 (target class 0 = group 0, draft class 1 = group 1) whose class `failed_class` child fails.
    The forms with host-tier classes run it through the form's real TieredOffloadingManager._child_finished; the
    others (q38f, q38fxe) through a manager that cannot name failed groups. Then the form's real
    build_connector_meta with fix E's hook installed (as _install_tier installs it). Returns (meta, sched, req)."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import OffloadingConnectorMetadata
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import OffloadingConnectorScheduler

    from vllm_torchtpu.core import producer_draft_cache as pdc
    from vllm_torchtpu.offload import raiden_connector as rc
    from vllm_torchtpu.offload.raiden_store import AdmissionOp, FinishedJob

    if _has_tier_classes():
        from vllm_torchtpu.offload import tier_classes as tcm

        manager = object.__new__(tcm.TieredOffloadingManager)
        manager._classes = (NS(name="main-a", groups=(0,)), NS(name="main-b", groups=(1,)))
        manager._managers = []
        manager._finished = []
        manager._check = None
        manager._parents = {9: tcm._Parent(AdmissionOp.LOAD, "r1", [b"t2", b"d1"], [102, 201], {0, 1})}
        for c in (0, 1):
            ok = c != failed_class
            manager._child_finished(c, FinishedJob(9, AdmissionOp.LOAD, ok, "r1", [] if ok else [102 if c == 0 else 201]))
    else:
        manager = _FakeManager([FinishedJob(9, AdmissionOp.LOAD, False, "r1", [102, 201])])
    sched = object.__new__(rc.TPURaidenOffloadingScheduler)
    sched.config = NS(num_workers=2, kv_group_configs=[_Spec(0), _Spec(1)])
    sched._raiden_manager = manager
    sched._fence_pending = {}
    sched.__dict__[pdc._TIER] = (1,)
    sched.__dict__[pdc._TIER_TEL] = dict(lookups=0, deferred=0, windows=0, window_tokens=0, loads=0, load_tokens=0)
    sched.__dict__["_q38_draft_failure_hook"] = pdc.divert_draft_load_failure
    req = NS(request_id="r1")
    setattr(req, pdc.REQUEST_ATTR, 64)
    setattr(req, pdc.TIER_ATTR, (16, 64))
    sched.__dict__[pdc._DRAFT_JOBS] = {9: (req, 16, 64)}
    stock = OffloadingConnectorMetadata(load_jobs={}, store_jobs={}, jobs_to_flush=set())
    with patch.object(OffloadingConnectorScheduler, "build_connector_meta", return_value=stock), \
            patch.object(rc, "logger", _Log()), patch.object(pdc, "logger", _Log()):
        meta = sched.build_connector_meta(NS())
    return meta, sched, req


def test_fixh_post_launch_draft_failure():
    from vllm_torchtpu.core import producer_draft_cache as pdc

    meta, sched, req = post_launch(failed_class=1)
    assert meta.finished_load_jobs == {9: "r1"}
    if _has_tier_classes():
        assert meta.failed_load_device_block_ids == [] and meta.failed_load_req_ids == [], \
            f"a draft-class-only failure was reported: {meta.failed_load_device_block_ids} {meta.failed_load_req_ids}"
        assert getattr(req, pdc.REQUEST_ATTR) == 16 and getattr(req, pdc.CAP_ATTR) == 16
        assert sched._q38_fixh_tel.get("draft_only_failures") == 1
        assert sched._raiden_manager.take_failed_load_groups(9) is None  # drained once
        out(f"POST PASS draft class failed after launch -> window dropped, Dp 64 -> 16, nothing reported "
            f"(tel {sched._q38_fixh_tel})")
    else:
        assert meta.failed_load_req_ids == ["r1"] and meta.failed_load_device_block_ids == [102, 201]
        assert getattr(req, pdc.REQUEST_ATTR) == 64
        out("POST PASS (no host-tier classes in this form: the failed groups are unknown -> reported for the request)")


def test_fixh_post_launch_target_failure_reported():
    from vllm_torchtpu.core import producer_draft_cache as pdc

    meta, sched, req = post_launch(failed_class=0)
    assert meta.failed_load_req_ids == ["r1"], f"a target-class failure was not reported: {meta.failed_load_req_ids}"
    assert sorted(meta.failed_load_device_block_ids) == [102, 201]
    assert getattr(req, pdc.REQUEST_ATTR) == 64 and getattr(req, pdc.CAP_ATTR, None) is None
    out(f"POSTT PASS target class failed after launch -> reported for the request (blocks "
        f"{sorted(meta.failed_load_device_block_ids)}), Dp untouched")
