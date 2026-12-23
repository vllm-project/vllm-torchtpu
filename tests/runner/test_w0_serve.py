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
"""q38 W0 serve mode (design w0servedesign2 section 5; Flash Rulings 211 and
215): the engine core's decision and fault handling (core/w0_core.py) over a
real vLLM AsyncScheduler, and the ranks' side (runner/w0_step.py: the served
step, the summary, rank 0's report, the end-of-shadow agreement, the marker).

Eight ranks run in threads, each with its own gloo groups over shared stores:
the TP CPU group (the agreements), a group whose all-reduce stands for the
program's collective (3 s timeout: the hang detector) and a group whose
all-gather stands for the in-step summary gather, its ranks in mesh order.
Each gate carries a planted control that must fail."""

import dataclasses
import datetime
import functools
import json
import os
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist

from vllm_torchtpu.core import defer_fin, w0_core
from vllm_torchtpu.runner import w0_check, w0_step
from vllm_torchtpu.runner.w0_check import CapRefusal, FinLive, Schedule

WORLD = 8
K = 3
LIVE = 40
BS = 16
MESH_ORDER = (0, 1, 6, 7, 2, 3, 4, 5)
KEY = "6c92e31fdb6cb5baee2eea1e"
MARKER = (5, 1447833687)
FILL_OVER = (6, {"requests": 1, "kv_entries": 2, "gcap": 4, "key_width": 8})
PROGRAM_TIMEOUT_S = 3
SPLIT = "split: the ranks that entered timed out in the program's collective"
SNAP = os.path.expanduser("~/workspace/tmp/v2-compare/cmp-w0host/snap/a8a5fcdce")
VECTORS = os.path.expanduser("~/workspace/tmp/v2-compare/cmp-w0host/vectors")
STORE = os.path.expanduser(
    f"~/workspace/tmp/v2-compare/cmp-w0host/data/store/{KEY}.json"
)


# The ranks ---------------------------------------------------------------------


def _ranks(body, world=WORLD, cpu_timeout=60):
    """``body(rank, cpu, program, gather)`` on every rank in its own thread;
    returns ("ok", value) or ("raised", exception) by rank."""
    stores = [dist.HashStore() for _ in range(3)]
    out: list = [None] * world

    def run(r):
        try:
            cpu, program, gather = (
                dist.ProcessGroupGloo(
                    dist.PrefixStore(name, store),
                    at,
                    world,
                    datetime.timedelta(seconds=s),
                )
                for name, store, at, s in (
                    ("cpu", stores[0], r, cpu_timeout),
                    ("program", stores[1], r, PROGRAM_TIMEOUT_S),
                    ("gather", stores[2], MESH_ORDER.index(r), PROGRAM_TIMEOUT_S),
                )
            )
            out[r] = ("ok", body(r, cpu, program, gather))
        except BaseException as e:  # noqa: BLE001 - the test reads it
            out[r] = ("raised", e)

    threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=180)
    assert not any(t.is_alive() for t in threads), "a rank never returned"
    return out


def _w0(rank, strict=0, world=WORLD):
    w = object.__new__(w0_step.W0)
    w.mode = "serve"
    w.schedule = Schedule(first=0, every=0, readback=0, strict=strict)
    w.k = K
    w.active = True
    w.pending = None
    w.counts = {"warmup": {}, "serving": {}}
    w.eligible = {"warmup": 0, "serving": 0}
    w.served = 0
    w.shadows = 0
    w.host_pack = None
    w.watch = w0_check.StepWatch(
        refusal=CapRefusal(dropped_lane=3),
        fin_live=FinLive(1, "live_mask"),
        timeout_lane=4,
        marker=MARKER,
    )
    w.other_roles = []
    w.program_steps = 0
    w.verdicts = []
    w.hash_state = "one"
    w.tp = SimpleNamespace(rank_in_group=rank, world_size=world, cpu_group=None)
    w.readbacks = {True: 0, False: 0}
    w.refusals = {}
    w.strict_error = None
    w.not_loaded = None
    w.entry_ns = []
    w.sink = "sink"
    w.plant_off = torch.zeros(4, dtype=torch.int32)
    w.fill_over = FILL_OVER
    w.summary_order = MESH_ORDER
    w.program = SimpleNamespace(spec=SimpleNamespace(export_key=KEY))
    return w


def _plant(cls, w):
    lane, value = w.fault_lane(cls)
    code = w0_step.PLANT_FAULT + w0_step.FAULT_CLASSES.index(cls) + 1
    return torch.tensor([code, lane, value, 0], dtype=torch.int32)


def _row(rank, live_rows, plant, meta_set=(), fin=None, x=None):
    """A rank's summary from ``serve_summary`` over live words: lanes 0-1 in
    their bounds, the marker set, ex.fin's live mask."""
    meta = torch.zeros(1, 128, dtype=torch.int32)
    meta[0, 0], meta[0, 1], meta[0, MARKER[0]] = 10 + rank, 100, MARKER[1]
    for lane, value in meta_set:
        meta[0, lane] = value
    if fin is None:
        fin = torch.zeros(256, 128, dtype=torch.int32)
        fin[:live_rows, 1] = 1
    x = torch.ones(256, 8) if x is None else x
    lr = torch.tensor([live_rows], dtype=torch.int32)
    return w0_step.serve_summary(
        meta, fin, x, lr, plant, FinLive(1, "live_mask"), window=K + 1
    )


def _step_fn(w, rank, program, gather, entered, sticky):
    """The step model: the program's collective, then the summary gather.
    ``sticky`` {rank: (first served step, lane, value)}: a meta lane that
    stays set from that served step on (the timeout lane)."""

    def step(input_ids, positions, kw, plant, sink, host_pack=None):
        entered.add(rank)
        try:
            dist.all_reduce(torch.ones(1), group=program)
        except RuntimeError as e:
            raise RuntimeError(f"{SPLIT}: {e}") from e
        at, lane, value = sticky.get(rank, (10**9, 0, 0))
        meta_set = [(lane, value)] if w.served + 1 >= at else []
        row = _row(rank, int(kw["live_rows"][0]), plant, meta_set)
        rows = [
            torch.zeros(w0_step.SUMMARY_LANES, dtype=torch.int32) for _ in range(WORLD)
        ]
        dist.all_gather(rows, row, group=gather)
        return ("mixed", "streams", "x", "sel", torch.stack(rows))

    return step


def _contexts(so):
    ctx = dict(
        zip(
            so.scheduled_cached_reqs.req_ids,
            so.scheduled_cached_reqs.num_computed_tokens,
        )
    )
    ctx.update((r.req_id, r.num_computed_tokens) for r in so.scheduled_new_reqs)
    return ctx


def _runner(so):
    ids = list(so.num_scheduled_tokens)
    ctx = _contexts(so)
    return SimpleNamespace(
        input_batch=SimpleNamespace(
            num_reqs=len(ids),
            req_ids=ids,
            num_computed_tokens_cpu=np.asarray([ctx[r] for r in ids]),
        ),
        supports_mm_inputs=False,
        max_num_tokens=256,
        _dp_target_bucket=None,
        _w0_e_step=False,
        warmup_done=True,
    )


def _run_step(ws, so, entered=None, sticky=None, before=None, rows=None):
    """One step on every rank: decide, try_forward, rank 0's report. Returns
    by rank ("ok", (hit, report)) or ("raised", e)."""
    entered = set() if entered is None else entered

    def body(r, cpu, program, gather):
        w = ws[r]
        w.tp.cpu_group = cpu
        w._step = _step_fn(w, r, program, gather, entered, sticky or {})
        runner = _runner(so)
        w.decide(runner, so, 1)
        if before is not None:
            before(r, w)
        n = rows or (256 if runner._w0_e_step else so.total_num_scheduled_tokens)
        live = torch.tensor([len(so.num_scheduled_tokens) * (K + 1)], dtype=torch.int32)
        hit, _ = w.try_forward(
            runner,
            torch.zeros(n, dtype=torch.int32),
            torch.zeros(n),
            None,
            None,
            {"live_rows": live},
        )
        rep = w.take_report(runner)
        return hit, None if rep is None else rep.finish()

    return _ranks(body)


# The core ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def vllm_config(tmp_path_factory):
    from transformers import LlamaConfig
    from vllm.config import (
        CacheConfig,
        DeviceConfig,
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        SpeculativeConfig,
        VllmConfig,
    )
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import init_none_hash

    model = tmp_path_factory.mktemp("tiny-llama")
    LlamaConfig(
        vocab_size=128,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        max_position_embeddings=4096,
    ).save_pretrained(model)
    import vllm.model_executor.models.registry as registry

    with pytest.MonkeyPatch.context() as mp:
        # The architecture is inspected in this process: the registry's
        # subprocess loads the installed plugins, not this tree's.
        mp.setattr(registry, "_run_in_subprocess", lambda fn: fn())
        model_config = ModelConfig(
            model=str(model),
            tokenizer=str(model),
            dtype="float16",
            skip_tokenizer_init=True,
            max_model_len=4096,
        )
    config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=64,
            max_num_batched_tokens=8192,
            max_model_len=4096,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            # The AsyncScheduler class is built directly (_sched_cls).
            async_scheduling=False,
        ),
        model_config=model_config,
        cache_config=CacheConfig(
            block_size=BS,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=True,
        ),
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
        speculative_config=SpeculativeConfig(model="ngram", num_speculative_tokens=K),
    )
    config.cache_config.num_gpu_blocks = 4096
    init_none_hash(sha256)
    return config


def _sched_cls(defer=None, base=None):
    """AsyncScheduler (or ``base``) with W0's wrappers, and DEFER_FIN's
    inside them ("inner") or around them ("outer")."""
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    A = base or AsyncScheduler

    upd, sch = A.update_from_output, A.schedule
    if defer == "inner":
        upd, sch = defer_fin.make_update_from_output(upd), defer_fin.make_schedule(sch)
    upd, sch = w0_core.make_update_from_output(upd), w0_core.make_schedule(sch)
    if defer == "outer":
        upd, sch = defer_fin.make_update_from_output(upd), defer_fin.make_schedule(sch)
    body = {"update_from_output": upd, "schedule": sch}
    if defer:
        body["_free_request_blocks"] = defer_fin.make_free_request_blocks(
            A._free_request_blocks
        )
    return type("W0Sched", (A,), body)


def _scheduler(config, cls, n=LIVE, prompt=100):
    import torch as t
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )
    from vllm.v1.request import Request
    from vllm.v1.structured_output import StructuredOutputManager

    kvc = KVCacheConfig(
        num_blocks=4096,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=BS, num_kv_heads=1, head_size=64, dtype=t.float16
                ),
            )
        ],
    )
    s = cls(
        vllm_config=config,
        kv_cache_config=kvc,
        structured_output_manager=StructuredOutputManager(config),
        block_size=BS,
        hash_block_size=BS,
        log_stats=False,
    )
    reqs = {}
    for i in range(n):
        q = Request(
            f"r{i}",
            [1000 * i + j for j in range(prompt)],
            SamplingParams(max_tokens=256, ignore_eos=True),
            None,
            arrival_time=float(i),
            block_hasher=get_request_block_hasher(BS, sha256),
        )
        s.add_request(q)
        reqs[q.request_id] = q
    return s, reqs


def _mro(so, report=None, accept=None):
    """The step's ModelRunnerOutput: a prefill's one token, a decode step's
    accepted drafts (``accept(i)``, all by default) plus the bonus."""
    from vllm.v1.outputs import ModelRunnerOutput

    ids = list(so.num_scheduled_tokens)
    decode = any(so.scheduled_spec_decode_tokens.get(r) for r in ids)
    toks = [
        [7] * ((1 + (K if accept is None else accept(i))) if decode else 1)
        for i in range(len(ids))
    ]
    kw = {}
    if "req_id_to_index" in {f.name for f in dataclasses.fields(ModelRunnerOutput)}:
        kw["req_id_to_index"] = {r: i for i, r in enumerate(ids)}
    out = ModelRunnerOutput(
        req_ids=ids,
        sampled_token_ids=toks,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
        **kw,
    )
    out.w0 = report
    return out


def _report(results):
    """Rank 0's report from a step's results; every rank returned."""
    assert all(k == "ok" for k, _ in results), [v for k, v in results if k != "ok"]
    return results[0][1][1]


@pytest.fixture
def core(monkeypatch, tmp_path):
    c = w0_core.Core(Schedule(first=0, every=0, readback=0))
    c.capacity = {64: lambda ctx: ""}
    monkeypatch.setattr(w0_core, "CORE", c)
    monkeypatch.setenv("VLLM_TPU_W0_MARKER_DIR", str(tmp_path / "markers"))
    monkeypatch.setattr(defer_fin, "_ORIG", {})
    monkeypatch.setattr(defer_fin, "PENDING", type(defer_fin.PENDING)())
    return c


def _arm(s, ws, core):
    """The prefill step: no flag; rank 0's report arms the core."""
    so = s.schedule()
    assert so.w0 is None
    s.update_from_output(so, _mro(so, _report(_run_step(ws, so))))
    assert core.armed


def _errors(out):
    from vllm.v1.engine import FinishReason

    got = {}
    for outs in out.values():
        for o in outs.outputs:
            got.setdefault(o.request_id, []).append(
                (o.finish_reason == FinishReason.ERROR, list(o.new_token_ids))
            )
    return got


# T1, T9: a planted fault on one rank fails its step's requests --------------------


@pytest.mark.parametrize(
    "fault,defer",
    [("dropped", None), ("timeout", None), ("dropped", "inner"), ("dropped", "outer")],
)
def test_t1_planted_fault_on_one_rank_fails_the_step(
    vllm_config, core, monkeypatch, fault, defer
):
    from vllm.v1.request import RequestStatus

    if defer:
        from vllm.v1.core.sched.async_scheduler import AsyncScheduler

        defer_fin._ORIG["free"] = AsyncScheduler._free_request_blocks
    s, reqs = _scheduler(vllm_config, _sched_cls(defer))
    ws = [_w0(r) for r in range(WORLD)]
    sticky = {}
    if fault == "timeout":
        sticky = {3: (2, 4, 1)}
    else:
        ws[3].fault, ws[3].fault_step = _plant(fault, ws[3]), 2
    _arm(s, ws, core)
    entered = [set() for _ in range(4)]
    so1 = s.schedule()
    r1 = _run_step(ws, so1, entered[0], sticky)
    so2 = s.schedule()
    r2 = _run_step(ws, so2, entered[1], sticky)
    s.update_from_output(so1, _mro(so1, _report(r1)))
    so3 = s.schedule()
    r3 = _run_step(ws, so3, entered[2], sticky)
    assert [so.w0 for so in (so1, so2, so3)] == [
        ("serve", 1, 64),
        ("serve", 2, 64),
        ("serve", 3, 64),
    ]
    assert entered[:3] == [set(range(WORLD))] * 3
    rep2 = _report(r2)
    assert rep2.faults == {3: fault}, rep2
    assert MESH_ORDER.index(3) != 3  # the row rank 3's summary lands on is not 3
    first = {
        r: q.num_computed_tokens - q.num_in_flight_tokens for r, q in s.requests.items()
    }
    want = {
        b
        for r in so2.num_scheduled_tokens
        for b in s.kv_cache_manager.get_block_ids(r)[0][first[r] // BS :]
        if b
    }
    written = {
        s.kv_cache_manager.get_block_ids(r)[0][(first[r] + j) // BS]
        for r in so2.num_scheduled_tokens
        for j in range(K + 1)
    }
    evicted = []
    orig = s.kv_cache_manager.evict_blocks
    monkeypatch.setattr(
        s.kv_cache_manager, "evict_blocks", lambda b: (evicted.append(set(b)), orig(b))
    )
    pool = s.kv_cache_manager.block_pool
    out2 = s.update_from_output(so2, _mro(so2, rep2))
    assert evicted == [want] and written <= want
    assert all(pool.blocks[b].block_hash is None for b in want)
    errs = _errors(out2)
    assert set(errs) == set(so2.num_scheduled_tokens)
    assert all(v == [(True, [])] for v in errs.values()), errs
    assert all(q.status == RequestStatus.FINISHED_ERROR for q in reqs.values())
    so4 = s.schedule()
    assert so4.w0 is None and core.off is not None
    rep3 = _report(r3)
    assert rep3.faults == ({3: "timeout"} if fault == "timeout" else {})
    out3 = s.update_from_output(so3, _mro(so3, rep3))
    assert not _errors(out3)
    assert core.failed == LIVE and core.faults == (2 if fault == "timeout" else 1)
    if defer:
        defer_fin.flush_all()


def test_t1_control_rank_deciding_alone_splits_the_ranks(vllm_config, core):
    s, _ = _scheduler(vllm_config, _sched_cls())
    ws = [_w0(r) for r in range(WORLD)]
    _arm(s, ws, core)
    so = s.schedule()

    def alone(r, w):
        if r == 3:
            w.entry_off = "rank 3 alone"

    got = _run_step(ws, so, before=alone)
    assert got[3][0] == "ok" and got[3][1][0] is False
    peers = [got[r] for r in range(WORLD) if r != 3]
    assert all(k == "raised" and SPLIT in str(e) for k, e in peers), peers
    print(f"T1 control: rank 0 raised: {str(peers[0][1])[:160]}")


# T2: each class, named; lane 10 alone is a line ------------------------------------


@pytest.mark.parametrize(
    "cls", ["dropped", "timeout", "meta", "fill_over", "fin", "nonfinite"]
)
def test_t2_each_class_is_named(cls):
    w = _w0(0)
    rows = [
        _row(MESH_ORDER[m], 160, _plant(cls, w) if MESH_ORDER[m] == 5 else w.plant_off)
        for m in range(WORLD)
    ]
    faults, lines = w.summary_faults(7, torch.stack(rows).numpy())
    assert faults == {5: cls} and any(
        f"rank 5 {cls}" in line and "planted" in line for line in lines
    )


def test_t2_classes_from_the_words_and_rows():
    w = _w0(0)
    off = w.plant_off
    fin = torch.zeros(256, 128, dtype=torch.int32)
    fin[:160, 1] = 1
    fin[:160, 0] = 1
    nonfinite = _row(0, 160, off, fin=fin)
    bad_mask = fin.clone()
    bad_mask[:, 0] = 0
    bad_mask[200, 1] = 1
    x = torch.full((256, 8), float("nan"))
    cases = {
        "nonfinite": nonfinite,
        "fin": _row(0, 160, off, fin=bad_mask),
        "meta": _row(0, 160, off, meta_set=[(MARKER[0], 0)]),
        "timeout": _row(0, 160, off, meta_set=[(4, 2)]),
        "fill_over": _row(0, 160, off, meta_set=[(6, 4)]),
    }
    for cls, row in cases.items():
        assert w.summary_faults(1, row[None].numpy())[0] == {0: cls}, cls
    # No live row with a finite entry stream: inputs invalid; all-rows,
    # ex.fin and the bounds are not read, the marker still is.
    over = _row(0, 160, off, meta_set=[(0, 999)])
    assert w.summary_faults(1, over[None].numpy())[0] == {0: "meta"}
    invalid = _row(0, 160, off, fin=fin, x=x, meta_set=[(0, 999)])
    assert int(invalid[w0_step.S_INVALID]) == 1
    assert w.summary_faults(1, invalid[None].numpy())[0] == {}
    dead = _row(0, 160, off, fin=fin, x=x, meta_set=[(MARKER[0], 0)])
    assert w.summary_faults(1, dead[None].numpy())[0] == {0: "meta"}


def test_t2_lane_10_alone_is_a_line_not_a_fault():
    w = _w0(0)
    row = _row(0, 160, _plant("rowfinite", w))
    faults, lines = w.summary_faults(3, row[None].numpy())
    assert faults == {} and any(line.startswith("ROWFINITE") for line in lines)


# T3: the marker rule ----------------------------------------------------------------


def _gather_strings(value, group, world):
    """``w0_check.gather_strings`` over a gloo group made outside
    torch.distributed's registry."""
    t = torch.zeros(256, dtype=torch.uint8)
    raw = value.encode()[:256]
    t[: len(raw)] = torch.tensor(list(raw), dtype=torch.uint8)
    got = [torch.zeros(256, dtype=torch.uint8) for _ in range(world)]
    dist.all_gather(got, t, group=group)
    return [bytes(g.tolist()).rstrip(b"\0").decode() for g in got]


def _load(ws, tmp_path, strict=0):
    """A fresh W0 a rank over the same marker folder (the restarted process):
    the bind's marker check through the load agreement."""

    def body(r, cpu, program, gather):
        w = w0_step.W0.__new__(w0_step.W0)
        w.__dict__.update(_w0(r, strict=strict).__dict__)
        w.not_loaded = None
        w.tp = SimpleNamespace(
            rank_in_group=r, world_size=WORLD, cpu_group=cpu, ranks=list(range(WORLD))
        )

        def bind(runner, w=w):
            w.tp = w.tp
            w._load_phase = "marker"
            w.check_markers(KEY)

        w._bind_and_warmup = bind
        w.bind_and_warmup(SimpleNamespace(device="cpu"))
        return w.not_loaded

    return _ranks(body)


def test_t3_marker_keeps_the_restarted_process_on_stock(
    vllm_config, core, tmp_path, monkeypatch
):
    monkeypatch.setattr(w0_check, "gather_strings", _gather_strings)
    s, _ = _scheduler(vllm_config, _sched_cls())
    ws = [_w0(r) for r in range(WORLD)]
    _arm(s, ws, core)
    so = s.schedule()

    def planted(r, w):
        if r == 3:
            w._serve_inputs = lambda d, kw: (_ for _ in ()).throw(
                RuntimeError("planted pre-entry")
            )

    got = _run_step(ws, so, before=planted)
    assert got[3][0] == "raised" and "planted pre-entry" in str(got[3][1])
    assert all(
        k == "raised" and SPLIT in str(e)
        for k, e in (got[r] for r in range(WORLD) if r != 3)
    )
    path = tmp_path / "markers" / f"w0-marker-{KEY}-r3.json"
    body = json.loads(path.read_text())
    assert body["class"] == "serve_error" and body["rank"] == 3 and body["step"] == 1
    assert not list((tmp_path / "markers").glob("*.tmp*"))
    loaded = _load(ws, tmp_path)
    assert all(k == "ok" and v and v[0] == "marker" for k, v in loaded), loaded
    assert "rank 3" in loaded[0][1][1]
    strict = _load(ws, tmp_path, strict=1)
    assert all(k == "ok" and v is None for k, v in strict), strict
    # Control: without the marker the restarted process loads W0 again.
    for p in (tmp_path / "markers").glob("w0-marker-*"):
        p.rename(tmp_path / p.name)
    control = _load(ws, tmp_path)
    assert all(k == "ok" and v is None for k, v in control)
    print(
        f"T3: marker -> not_loaded {loaded[0][1]}; control without it: "
        f"not_loaded {[v for _, v in control]} (W0 loads)"
    )


# T4: the capacity check is permutation-invariant and sound ------------------------


def _compare():
    import importlib

    if SNAP not in sys.path:
        sys.path.insert(0, SNAP)
    qf = importlib.import_module("bottomup.compose.qsa_fill")
    from bottomup.templates.qsa_cfg import QSACfg

    init = {f.name for f in dataclasses.fields(QSACfg) if f.init}
    cfgs = {}
    for name in ("base-77e2eb3e4", "serve262k-77e2eb3e4"):
        with open(os.path.join(VECTORS, name, "index.json")) as fh:
            kd = json.load(fh)
        cfgs[name] = QSACfg(**{k: v for k, v in kd["cfg"].items() if k in init}).check()
    return qf, cfgs


def _builder_refusal(qf, cfg, ctx, trig):
    live = len(ctx)
    cover = (ctx + cfg.T) // cfg.ratio + 1
    nck = int(-(-cover.max() // cfg.cpage)) + 1
    ne = int(-(-(ctx.max() + cfg.pT) // (cfg.page * cfg.page_world))) + 1
    st = qf.EngineState(
        ctx=[int(c) for c in ctx],
        kv=np.zeros((cfg.kv_blocks, live, ne), np.int32),
        ckey=np.zeros((cfg.ck_blocks, live, nck), np.int32),
        ring=np.zeros((cfg.ring_tabs, live), np.int32),
        k_scale=1.0,
        v_scale=1.0,
        trig=trig,
    )
    for rank in range(WORLD):
        try:
            qf.fill(cfg, rank, WORLD, st, ptab=False)
        except ValueError as e:
            return f"rank {rank}: {e}"
    return None


def _so(ctx, rows=None, drafts=None, new=()):
    ids = [f"q{i}" for i in range(len(ctx))]
    cached = [r for r in ids if r not in new]
    return SimpleNamespace(
        num_scheduled_tokens={r: (rows or {}).get(r, 4) for r in ids},
        scheduled_spec_decode_tokens={r: [-1] * (drafts or {}).get(r, 3) for r in ids},
        scheduled_encoder_inputs={},
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=cached,
            num_computed_tokens=[int(c) for r, c in zip(ids, ctx) if r not in new],
        ),
        scheduled_new_reqs=[
            SimpleNamespace(req_id=r, num_computed_tokens=int(c))
            for r, c in zip(ids, ctx)
            if r in new
        ],
    )


def _order_dependent(qf, consts):
    """The control: per-shard sums of the requests in the slot order given
    (shard 0 the first 32 slots), as the first design laid them."""

    def check(ctx):
        k = consts
        c = np.asarray(ctx, np.int64)
        cover = qf.owned_counts(
            (c + k["T"]) // k["ratio"] + 1, 0, k["world"], k["unit"]
        )
        npg, nit = -(-cover // k["cpage"]), -(-cover // k["kg"])
        for sl in (slice(0, k["ireq"]), slice(k["ireq"], None)):
            tiles = -(-int(nit[sl].sum()) // k["iperiod"]) * k["iperiod"]
            if (
                int(npg[sl].sum()) > min(k["ct_size"], k["wct_size"])
                or tiles > k["itiles_cap"]
            ):
                return "shard"
        return ""

    return check


@pytest.mark.skipif(
    not (os.path.isdir(SNAP) and os.path.isdir(VECTORS)),
    reason="Compare snapshot and vectors not present",
)
def test_t4_capacity_sound_in_every_slot_order():
    qf, cfgs = _compare()
    rng = np.random.default_rng(11)
    unsound, tight, served = [], 0, 0
    control_unsound = 0
    for name, cfg in cfgs.items():
        consts = qf.capacity_consts(cfg, False, 128, 128)
        c = w0_core.Core(Schedule(first=0, every=0, readback=0))
        c.armed, c.capacity = (
            True,
            {64: w0_core.capacity_check(("compare", SNAP, {"t3": consts}))},
        )
        dep = _order_dependent(qf, consts)
        trig = np.zeros((262144 + 64, 2, cfg.rot // 2), np.float32)
        cases = [
            rng.integers(16, hi, live)
            for live in (33, 48, 64)
            for hi in (32768, 98304, 196608, 262000)
            for _ in range(8)
        ]
        for long_ctx in (120000, 131072, 200000, 262000):
            for live in (33, 64):
                cases.append(
                    np.concatenate([np.full(32, long_ctx), np.full(live - 32, 2048)])
                )
        for edge in (16, 511, 512, 513, 2047, 2048, 2049, 262139, 262140):
            for live in (33, 64):
                cases.append(np.full(live, edge))
        cases.append(np.full(64, 131072))
        for ctx in cases:
            ctx = np.asarray(ctx, np.int64)
            orders = [
                np.arange(ctx.size),
                np.argsort(-ctx, kind="stable"),
                np.argsort(ctx, kind="stable"),
                rng.permutation(ctx.size),
            ]
            # Longest and shortest alternating: each row shard gets half the long ones.
            by_len, half = np.argsort(-ctx, kind="stable"), (ctx.size + 1) // 2
            inter = np.empty_like(by_len)
            inter[0::2], inter[1::2] = by_len[:half], by_len[half:]
            orders.append(inter)
            verdicts = {c.decide(_so(ctx[o])) is not None for o in orders}
            assert len(verdicts) == 1, (name, ctx.size)
            refusals = [_builder_refusal(qf, cfg, ctx[o], trig) for o in orders]
            if verdicts == {True}:
                served += 1
                if any(refusals):
                    unsound.append((name, ctx.size, int(ctx.max()), refusals))
            elif not any(refusals):
                tight += 1
            if any(refusals) and any(not dep(ctx[o]) for o in orders):
                control_unsound += 1
    print(
        f"T4: {served} cases served, unsound {len(unsound)}, refused where every "
        f"order fit {tight}; control (order-dependent) unsound on {control_unsound}"
    )
    assert not unsound, unsound[:3]
    assert served > 100
    assert control_unsound > 0


# T5: the core's decision on scheduler outputs ---------------------------------------


def test_t5_decision():
    c = w0_core.Core(Schedule(first=2, every=4, readback=0))
    seen = []
    c.capacity = {
        64: lambda ctx: seen.append(list(ctx)) or ("gcap" if max(ctx) >= 262140 else "")
    }
    assert c.decide(_so([100] * 40)) is None  # not armed
    c.armed = True
    assert c.decide(_so([100] * 32)) is None
    assert c.decide(_so([100] * 65)) is None
    flags = [c.decide(_so([100] * n)) for n in (33, 64, 40, 40, 40, 40, 40)]
    assert flags == [
        ("shadow", 1, 64),
        ("shadow", 2, 64),
        ("serve", 3, 64),
        ("serve", 4, 64),
        ("shadow", 5, 64),
        ("serve", 6, 64),
        ("serve", 7, 64),
    ]
    ids = [f"q{i}" for i in range(40)]
    assert c.decide(_so([100] * 40, rows={ids[3]: 1})) is None
    assert c.decide(_so([100] * 40, drafts={ids[5]: 2})) is None
    assert c.decide(_so([100] * 39 + [0])) is None
    # The scheduler output's contexts, cached and new, are the ones read: the
    # requests' own counts already hold the step's 4 (262,136 + 4 refuses).
    seen.clear()
    so = _so([262136] * 39 + [1000], new=(ids[39],))
    assert (
        c.decide(so) == ("serve", 8, 64)
        and sorted(seen[0])[-1] == 262136
        and 1000 in seen[0]
    )
    so.scheduled_encoder_inputs = {ids[0]: [0]}
    assert c.decide(so) is None


def test_min_live_knob_core_and_ranks(monkeypatch):
    """``VLLM_TPU_W0_MIN_LIVE``: at 20 a 24-live step is W0's on the core and on
    the ranks, a 19-live step stock's; unset (33), a 24-live step is stock's."""
    monkeypatch.delenv("VLLM_TPU_W0_MIN_LIVE", raising=False)
    assert w0_core.min_live_of() == 33
    monkeypatch.setenv("VLLM_TPU_W0_MIN_LIVE", "0")
    with pytest.raises(ValueError):
        w0_core.min_live_of()
    monkeypatch.setenv("VLLM_TPU_W0_MIN_LIVE", "20")
    assert w0_core.min_live_of() == 20
    flags = {}
    for knob in (20, 33):
        c = w0_core.Core(Schedule(first=0, every=0, readback=0), min_live=knob)
        c.armed, c.capacity = True, {64: lambda ctx: ""}
        flags[knob] = [c.decide(_so([100] * n)) for n in (24, 19)]
    assert flags == {20: [("serve", 1, 64), None], 33: [None, None]}
    got = {}
    for knob in (20, 33):
        w = _w0(0, world=1)
        w.tp, w.summary_order, w.min_live = None, (0,), knob
        w._step = lambda *a, **k: ("m", "s", "x", "sel", torch.zeros(1, 16))
        so = _so([100] * 24)
        so.w0 = ("serve", 1, 64)
        so.total_num_scheduled_tokens = 96
        runner = _runner(so)
        w.decide(runner, so, 1)
        rows = 256 if runner._w0_e_step else 96
        got[knob] = (
            w.try_forward(runner, torch.zeros(rows), torch.zeros(rows), None, None, {})[
                0
            ],
            dict(w.counts["serving"]),
        )
    assert got == {20: (True, {"served": 1}), 33: (False, {"stock:low_rows": 1})}


def test_t5b_plant_is_data_and_a_branch_is_not():
    from torch.fx.experimental.proxy_tensor import make_fx

    w = _w0(0)
    meta = torch.zeros(1, 128, dtype=torch.int32)
    fin = torch.zeros(256, 128, dtype=torch.int32)
    x, lr = torch.ones(256, 8), torch.tensor([160], dtype=torch.int32)

    def summary(plant):
        return w0_step.serve_summary(
            meta, fin, x, lr, plant, FinLive(1, "live_mask"), window=K + 1
        )

    def branching(host, plant):
        # The plant as a branch: the host's value picks what is traced.
        out = summary(w.plant_off)
        if host[0] >= w0_step.PLANT_FAULT:
            out = torch.where(torch.arange(16) == host[1], plant[2:3], out)
        return out

    plants = [w.plant_off] + [_plant(c, w) for c in w0_step.FAULT_CLASSES]
    texts = {make_fx(summary, tracing_mode="real")(p).code for p in plants}
    assert len(texts) == 1
    assert (
        int(summary(_plant("dropped", w))[3]) == 1 and int(summary(w.plant_off)[3]) == 0
    )
    # Control: a branch on the plant traces another graph for a planted class.
    texts = {
        make_fx(functools.partial(branching, p.tolist()), tracing_mode="real")(p).code
        for p in plants[:2]
    }
    assert len(texts) == 2
    print(f"T5b: {len(plants)} plant values, 1 graph; control (a branch): 2 graphs")


# T6: a missing or mismatched report faults; "did not run" serves stock ------------


@pytest.mark.parametrize("report", ["missing", "mismatched"])
def test_t6_report_missing_or_mismatched_fails_the_step(vllm_config, core, report):
    s, _ = _scheduler(vllm_config, _sched_cls())
    ws = [_w0(r) for r in range(WORLD)]
    _arm(s, ws, core)
    so = s.schedule()
    assert so.w0 == ("serve", 1, 64)
    rep = None if report == "missing" else w0_core.W0Report(seq=7, ran=True, armed=True)
    errs = _errors(s.update_from_output(so, _mro(so, rep)))
    assert len(errs) == LIVE and all(v == [(True, [])] for v in errs.values())
    assert core.off is not None
    print(f"T6 ({report}): {len(errs)} requests FINISHED_ERROR; core off: {core.off}")


def test_t6_step_every_rank_left_to_stock_serves_its_tokens(vllm_config, core):
    s, reqs = _scheduler(vllm_config, _sched_cls())
    ws = [_w0(r) for r in range(WORLD)]
    _arm(s, ws, core)
    so = s.schedule()
    got = _run_step(ws, so, rows=255)
    rep = _report(got)
    assert rep.seq == 1 and rep.ran is False and rep.faults == {}
    assert all(w.counts["serving"].get("stock:bucket") == 1 for w in ws)
    out = s.update_from_output(so, _mro(so, rep))
    errs = _errors(out)
    assert len(errs) == LIVE and all(
        v == [(False, [7] * (K + 1))] for v in errs.values()
    )
    assert core.off and "did not run" in core.off and core.failed == 0
    assert s.schedule().w0 is None


# T7: eviction from the true context, aborts and preemptions -----------------------


def test_t7_eviction_after_rejections_and_the_abort_guard(
    vllm_config, core, monkeypatch
):
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher
    from vllm.v1.request import Request, RequestStatus

    s, reqs = _scheduler(vllm_config, _sched_cls(), n=48)
    so = s.schedule()
    s.update_from_output(so, _mro(so, w0_core.W0Report(None, False, True)))
    clean = lambda seq: w0_core.W0Report(seq, True, True)  # noqa: E731
    so1 = s.schedule()
    so2 = s.schedule()
    # Step 1 rejects 0, 1, 2 or 3 drafts by request: step 2's true contexts.
    s.update_from_output(so1, _mro(so1, clean(1), accept=lambda i: i % 4))
    so3 = s.schedule()
    aborted, preempted = "r5", reqs["r6"]
    s.finish_requests(aborted, RequestStatus.FINISHED_ABORTED)
    s.running.remove(preempted)
    s._preempt_request(preempted, time.time())
    s.add_request(
        Request(
            "late",
            [1] * 50,
            SamplingParams(max_tokens=4),
            None,
            arrival_time=99.0,
            block_hasher=get_request_block_hasher(BS, sha256),
        )
    )
    first = {
        r: q.num_computed_tokens - q.num_in_flight_tokens
        for r, q in s.requests.items()
        if q.status == RequestStatus.RUNNING
    }
    assert len({c % 4 for c in first.values()}) == 4
    want = {
        b
        for r in so2.num_scheduled_tokens
        if r in first
        for b in s.kv_cache_manager.get_block_ids(r)[0][first[r] // BS :]
        if b
    }
    evicted = []
    orig = s.kv_cache_manager.evict_blocks
    monkeypatch.setattr(
        s.kv_cache_manager, "evict_blocks", lambda b: (evicted.append(set(b)), orig(b))
    )
    out = s.update_from_output(
        so2, _mro(so2, w0_core.W0Report(2, True, True, {2: "dropped"}))
    )
    assert evicted == [want]
    errs = _errors(out)
    assert aborted not in errs and errs[preempted.request_id] == [(True, [])]
    assert len(errs) == 47 and preempted.status == RequestStatus.FINISHED_ERROR
    assert s.requests["late"].status == RequestStatus.WAITING
    assert not _errors(s.update_from_output(so3, _mro(so3, clean(3))))


# T9: the guard reads the unwrapped methods ------------------------------------------


@pytest.mark.parametrize("defer", [None, "inner", "outer"])
def test_t9_guard_reads_the_unwrapped_method(defer):
    from vllm.v1.core.sched.scheduler import Scheduler

    cls = _sched_cls(defer, base=Scheduler)
    assert w0_core.version_check(cls) == ""
    # Control: the wrapped method's own source is not vLLM's.
    got = w0_core.source_sha256(cls.update_from_output)
    assert got != w0_core.METHOD_SHA256["update_from_output"]
    want = w0_core.METHOD_SHA256["update_from_output"]
    print(
        f"T9 ({defer}): unwrapped guard passes; control: the wrapped method "
        f"hashes {got[:12]}, not {want[:12]}"
    )


# T10: the shadow lifecycle under a batch queue of 2 --------------------------------


def _shadow_fn(w, rank, program, plan):
    """The shadow step: the real entry agreement and its refusals, the
    program's collective, then what ``plan`` plants on this rank: a refusal
    the watch's drain reads, a failed verdict, an exception after entry."""

    def shadow(runner, input_ids, positions, kw, d):
        w.shadows += 1
        spans = plan.get("spans") == rank
        entered, _ = w._entered(d, lambda: (None, "spans") if spans else ("prep", None))
        if not entered:
            return None
        if w.mode == "serve" and d.phase == "serving":
            w.late = []
        try:
            dist.all_reduce(torch.ones(1), group=program)
        except RuntimeError as e:
            raise RuntimeError(f"{SPLIT}: {e}") from e
        if plan.get("watch") == rank:
            w.watch.hold("page 0 changed", w0_check.PAGE0_CHANGED, "PAGE0 planted")
        w._drain()
        if plan.get("raise") == rank:
            raise RuntimeError("planted post-entry")
        live = d.num_reqs * (K + 1)
        inputs = w0_check.step_inputs(np.zeros(0, np.int64), live, K + 1)
        sink = {
            "rows_equal": 1.0,
            "exact_rows": 0,
            "exact_unequal": 0,
            "overlap_rows": 0,
            "mean_overlap": 1.0,
            "lowest": None,
            "mean_by_ctx": {},
        }
        verdict = SimpleNamespace(
            passed=plan.get("verdict") != rank,
            reasons=["planted"],
            metrics={"sink": sink},
        )
        w._log_shadow(d, verdict, None, inputs)
        return ("mixed_s", "streams_s")

    return shadow


def _shadow_run(ws, plan, cpu_timeout=60):
    """Shadow step 1 (flag "shadow") then step 2 (flag "serve", already
    flagged), every rank; returns both steps' results by rank."""
    ids = [f"q{i}" for i in range(LIVE)]
    sos = [_so([100] * LIVE) for _ in range(2)]
    for so, flag in zip(sos, (("shadow", 1, 64), ("serve", 2, 64))):
        so.w0 = flag
        so.total_num_scheduled_tokens = 4 * LIVE
    out = []
    for so in sos:

        def body(r, cpu, program, gather, so=so):
            w = ws[r]
            w.tp.cpu_group = cpu
            w._shadow_step = _shadow_fn(w, r, program, plan)
            w._step = _step_fn(w, r, program, gather, set(), {})
            runner = _runner(so)
            runner.input_batch.req_ids = ids
            w.decide(runner, so, 1)
            live = torch.tensor([LIVE * (K + 1)], dtype=torch.int32)
            hit, _ = w.try_forward(
                runner,
                torch.zeros(256, dtype=torch.int32),
                torch.zeros(256),
                None,
                None,
                {"live_rows": live},
            )
            rep = w.take_report(runner)
            return hit, None if rep is None else rep.finish()

        out.append(_ranks(body, cpu_timeout=cpu_timeout))
        if any(k != "ok" for k, _ in out[-1]):
            break
    return out


@pytest.mark.parametrize("plan", [{"spans": 2}, {"verdict": 6}, {"watch": 1}])
def test_t10_shadow_refusal_keeps_every_rank_out_of_the_next_step(plan, lines):
    ws = [_w0(r) for r in range(WORLD)]
    shadow, nxt = _shadow_run(ws, plan)
    assert all(k == "ok" for k, _ in shadow + nxt), shadow + nxt
    rep1, rep2 = shadow[0][1][1], nxt[0][1][1]
    assert rep1.armed is False and rep2.ran is False and rep2.faults == {}
    assert all(w.entry_off is not None for w in ws)
    assert all(
        w.counts["serving"].get("stock:disarmed", 0) >= 1 and w.served == 0 for w in ws
    )
    if "spans" not in plan:
        assert any("SHADOW REFUSED" in line for _, line in lines)


def test_t10_control_rank_deciding_alone_splits_the_next_step(monkeypatch, tmp_path):
    def alone(self, late):
        if late:
            self.entry_off = "decided alone"

    monkeypatch.setenv("VLLM_TPU_W0_MARKER_DIR", str(tmp_path))
    monkeypatch.setattr(w0_step.W0, "_agree_shadow", alone)
    ws = [_w0(r) for r in range(WORLD)]
    shadow, nxt = _shadow_run(ws, {"verdict": 6})
    assert all(k == "ok" for k, _ in shadow)
    assert nxt[6][0] == "ok" and nxt[6][1][0] is False
    assert all(
        k == "raised" and SPLIT in str(e)
        for k, e in (nxt[r] for r in range(WORLD) if r != 6)
    )
    print(f"T10 control: rank 0 raised: {str(nxt[0][1])[:160]}")


def test_t10_post_entry_exception_raises_with_a_marker(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_TPU_W0_MARKER_DIR", str(tmp_path))
    ws = [_w0(r) for r in range(WORLD)]
    (shadow,) = _shadow_run(ws, {"raise": 4}, cpu_timeout=8)
    assert shadow[4][0] == "raised" and "planted post-entry" in str(shadow[4][1])
    body = json.loads((tmp_path / f"w0-marker-{KEY}-r4.json").read_text())
    assert body["class"] == "shadow_error" and body["step"] == 1


@pytest.fixture
def lines(monkeypatch):
    got = []
    for name in ("warning", "error", "info"):
        monkeypatch.setattr(
            w0_step.logger,
            name,
            lambda fmt, *a, name=name: got.append((name, fmt % a)),
            raising=False,
        )
    return got


# T11: no watch push on served steps -----------------------------------------------


def test_t11_served_steps_push_nothing_and_count_from_the_summary():
    w = _w0(0, world=1)
    w.tp = None
    w.summary_order = (0,)
    runner = SimpleNamespace(warmup_done=True, max_num_tokens=256)

    def step(input_ids, positions, kw, plant, sink, host_pack=None):
        n = w.served + 1
        return (
            "m",
            "s",
            "x",
            "sel",
            _row(n % 100, 160, plant, meta_set=[(2, n % 3 == 0)])[None],
        )

    w._step = step
    for n in range(600):
        d = w0_step.Pending(
            "E", None, LIVE, "serving", [100] * LIVE, flag=("serve", n + 1)
        )
        hit, _ = w._serve_route(runner, torch.zeros(256), None, None, None, {}, d)
        rep = w.take_report(runner).finish()
        assert hit and rep.seq == n + 1 and rep.faults == {}
        assert not w.watch.pending
    assert w.program_steps == 600 and w.served == 600
    assert w.watch.meta_steps == 600 and w.watch.overflow_steps == 200
    assert w.watch.max_entries == 10 + 99 and w.watch.max_sorted == 100


# T12: a served step's invalid inputs (Flash Ruling 210 L968) ----------------------

WARM_LIVE = 33


def _warm_meta() -> torch.Tensor:
    """ex.meta as a TPU run's warm-up steps read it with every row non-finite
    (rank 0: 40, 1280, 1) and the marker live."""
    meta = torch.zeros(8, 128, dtype=torch.int32)
    meta[0, :3] = torch.tensor([40, 1280, 1])
    meta[0, MARKER[0]] = MARKER[1]
    return meta


def _warm_fin(flagged) -> torch.Tensor:
    """ex.fin [256, 128]: lane 1 the live mask of ``WARM_LIVE`` requests, lane 0
    set on the ``flagged`` rows."""
    fin = torch.zeros(256, 128, dtype=torch.int32)
    fin[: WARM_LIVE * (K + 1), 1] = 1
    fin[list(flagged), 0] = 1
    return fin


def _warm_served(monkeypatch, x, fin):
    """One served warm-up program step (an odd eligible warm-up step under
    serve mode) whose step model returns entry streams ``x`` and ex.fin
    ``fin``, then the drain that reads its words at the warm-up's end;
    returns the W0 and the lines it logged."""
    logged = []
    for level in ("info", "warning", "error"):
        monkeypatch.setattr(
            w0_step.logger,
            level,
            lambda fmt, *a: logged.append(fmt % a),
            raising=False,
        )
    w = _w0(0, world=1)
    w.tp = None
    w.other_roles = ["meta", "rowfinite"]
    w.eligible["warmup"] = 1
    w._readback_before = lambda kw: ("pages", "before")
    w._readback_after = lambda pages, before, d: None

    def step(input_ids, positions, kw, plant, sink, host_pack=None):
        return ("mixed", "streams", x, "sel", _warm_meta(), fin, torch.zeros(1, 16))

    w._step = step
    ids = [f"__spec_warmup_b33_{i}__" for i in range(WARM_LIVE)]
    w.pending = w0_step.Pending(
        "E", None, WARM_LIVE, "warmup", [16] * WARM_LIVE, tuple(ids)
    )
    runner = SimpleNamespace(max_num_tokens=256)
    hit, _ = w.try_forward(
        runner, torch.zeros(256, dtype=torch.int32), torch.zeros(256), None, None, {}
    )
    assert hit and w.counts["warmup"] == {"served": 1}
    w._drain()
    return w, logged


ROWS_33 = WARM_LIVE * (K + 1)


def test_t12_served_warmup_step_with_invalid_inputs_is_not_judged(monkeypatch):
    """a TPU run warm-up step 2: every live row's entry stream non-finite and
    ex.fin flagging all 132 live rows. The served step has no stock side, so
    the entry streams say the inputs are invalid: the step is not judged, the
    all-rows-non-finite class is not read and W0 stays armed; the marker is
    still read. Control: the same ex.fin over finite entry streams refuses
    all_rows_nonfinite, as the rule stands for a served step with valid
    inputs."""
    x = torch.ones(256, 8)
    x[:ROWS_33] = float("nan")
    w, lines = _warm_served(monkeypatch, x, _warm_fin(range(ROWS_33)))
    assert w.refusals == {} and w.watch.disarmed is None
    assert w.watch.nonfinite_steps == 0 and w.watch.fin_dead_steps == 0
    (inv,) = [x for x in lines if "INPUTS INVALID" in x]
    assert inv.startswith(
        "q38 W0 INPUTS INVALID (warmup, served step, program step 1, rank -1, "
        "live 33): 132 live rows hold a non-finite entry stream"
    )
    assert "the step is not judged" in inv
    assert w.watch.served_inputs["warmup"] == [1, 0, 132]
    assert "served warmup: 1 steps not judged" in w.watch.inputs_line()
    assert any("liveness read from the marker alone" in x for x in lines)
    # The marker is read on a step that is not judged.
    meta_dead = _warm_meta()
    meta_dead[0, MARKER[0]] = 0
    w2 = _w0(0, world=1)
    w2.watch.push(1, "warmup", ("r",) * WARM_LIVE, K + 1, meta_dead, None)
    w2.watch.judge(1, "warmup", ("r",) * WARM_LIVE, K + 1, np.zeros(0, np.int64))
    w2.tp = None
    w2._drain()
    assert w2.watch.disarmed.startswith("meta not live at warmup step 1")
    # Control: finite entry streams, every live row flagged.
    w, lines = _warm_served(monkeypatch, torch.ones(256, 8), _warm_fin(range(ROWS_33)))
    assert w.refusals == {"all_rows_nonfinite": 1}
    assert w.watch.disarmed == (
        "all rows non-finite at warmup step 1: ex.fin flags all 132 live rows "
        "non-finite"
    )
    assert not any("INPUTS INVALID" in x for x in lines)


def test_t12_served_warmup_step_reads_the_judged_requests_alone(monkeypatch):
    """Requests 0-31 hold a row with a non-finite entry stream (row 1 of
    each), request 32's are finite: the watch reads request 32's four rows.
    Flagged with the rest, they refuse all_rows_nonfinite as every judged
    row; unflagged, nothing refuses."""
    x = torch.ones(256, 8)
    x[1 : ROWS_33 - (K + 1) : K + 1] = float("inf")
    w, lines = _warm_served(monkeypatch, x, _warm_fin(range(ROWS_33)))
    (inv,) = [x for x in lines if "INPUTS INVALID" in x]
    assert "32 live rows hold a non-finite entry stream" in inv
    assert "the watch reads the other 4 live rows" in inv
    assert w.refusals == {"all_rows_nonfinite": 1}
    assert w.watch.disarmed == (
        "all rows non-finite at warmup step 1: ex.fin flags all 4 judged rows of "
        "132 live non-finite"
    )
    assert w.watch.served_inputs["warmup"] == [0, 1, 32]
    w, _ = _warm_served(monkeypatch, x, _warm_fin(range(ROWS_33 - (K + 1))))
    assert w.refusals == {} and w.watch.disarmed is None


def test_t12_summary_leaves_out_a_request_holding_an_invalid_row():
    """The served step's summary judges by request (Flash Ruling 210 L968): a
    request with one non-finite entry-stream row is left out whole, since
    its later rows read the earlier rows' keys and values. Every request
    holding one, with every live row flagged: inputs invalid, no fault (a
    row-by-row reading would judge the finite rows and refuse). Controls:
    finite entry streams with every row flagged fault "nonfinite"; one
    request with finite entry streams, its rows flagged, faults too."""
    w = _w0(0)
    off = w.plant_off
    live = 160
    fin = torch.zeros(256, 128, dtype=torch.int32)
    fin[:live, 1] = 1
    fin[:live, 0] = 1
    x = torch.ones(256, 8)
    x[1:live:4] = float("nan")
    row = _row(0, live, off, fin=fin, x=x)
    assert int(row[w0_step.S_INVALID]) == 1 and int(row[w0_step.S_NONFINITE]) == 0
    assert w.summary_faults(1, row[None].numpy())[0] == {}
    assert w.summary_faults(1, _row(0, live, off, fin=fin)[None].numpy())[0] == {
        0: "nonfinite"
    }
    x[1] = 1.0
    row = _row(0, live, off, fin=fin, x=x)
    assert int(row[w0_step.S_INVALID]) == 0
    assert w.summary_faults(1, row[None].numpy())[0] == {0: "nonfinite"}
    fin[:4, 0] = 0
    assert w.summary_faults(1, _row(0, live, off, fin=fin, x=x)[None].numpy())[0] == {}
    # A row count that is not a whole number of requests pads the last one.
    lr = torch.tensor([8], dtype=torch.int32)
    x6 = torch.ones(10, 8)
    x6[5] = float("nan")
    got = w0_step.serve_summary(None, None, x6, lr, off, window=4)
    assert int(got[w0_step.S_INVALID]) == 0
    x6[1] = float("nan")
    got = w0_step.serve_summary(None, None, x6, lr, off, window=4)
    assert int(got[w0_step.S_INVALID]) == 1
