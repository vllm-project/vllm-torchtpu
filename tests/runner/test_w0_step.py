# SPDX-License-Identifier: Apache-2.0
"""q38 W0: the switch, the guard, the bucket override, the table fill, the
shadow and read-back schedule and the step routing (runner/w0_step.py,
runner/w0_tables.py, runner/w0_check.py)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm_torchtpu.runner.w0_check import Schedule

from vllm_torchtpu.runner import w0_check, w0_interface, w0_step, w0_tables

K = 3
W = K + 1


def _classify(rows, spec=None, ctx=None, hooks=(), **kw):
    spec = [K] * len(rows) if spec is None else spec
    ctx = [100] * len(rows) if ctx is None else ctx
    args = {"num_chunks": 1, "embeds": False}
    args.update(kw)
    return w0_step.classify(rows, spec, K, context_lens=ctx, hooks=list(hooks), **args)


# The switch -----------------------------------------------------------------


@pytest.mark.parametrize("raw", ["", "0", "off", "  "])
def test_switch_off(raw):
    assert w0_check.parse_options(raw)[0] == "off"


def test_switch_modes_and_options():
    mode, s = w0_check.parse_options("shadow")
    assert mode == "shadow" and s == Schedule()
    mode, s = w0_check.parse_options(
        "serve,shadow_first=8,shadow_every=128,readback_every=64,plant=3"
    )
    assert mode == "serve"
    assert (s.first, s.every, s.readback, s.plant) == (8, 128, 64, 3)


@pytest.mark.parametrize(
    "raw", ["on", "shadow,every=4", "shadow,plant=-1", "serve,plant"]
)
def test_switch_refuses_unknown_values(raw):
    with pytest.raises(ValueError):
        w0_check.parse_options(raw)


def test_switch_unset_creates_nothing(monkeypatch):
    monkeypatch.setattr(w0_step.envs, "VLLM_TPU_W0", "", raising=False)
    assert w0_step.maybe_create(SimpleNamespace()) is None


def test_switch_set_that_cannot_arm_raises(monkeypatch):
    monkeypatch.setattr(w0_step.envs, "VLLM_TPU_W0", "shadow", raising=False)
    monkeypatch.setattr(w0_step.envs, "VLLM_TPU_W0_STANDIN", 0.0, raising=False)
    runner = SimpleNamespace(
        speculative_config=None,
        max_num_reqs=64,
        max_num_tokens=256,
        _dp_lockstep_enabled=lambda: False,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
    )
    with pytest.raises(RuntimeError, match="cannot arm"):
        w0_step.maybe_create(runner)


def test_switch_is_ignored_by_the_compile_key():
    from vllm_torchtpu.compilation.tpu_compiler import (
        _TPU_COMPILE_ENV_IGNORED,
        _tpu_compile_env_factors,
    )

    assert "VLLM_TPU_W0" in _TPU_COMPILE_ENV_IGNORED
    assert "VLLM_TPU_W0" not in _tpu_compile_env_factors()


# The guard ------------------------------------------------------------------


@pytest.mark.parametrize("reqs", [64, 63, 57, 40, 33])
def test_guard_takes_uniform_steps_of_33_to_64(reqs):
    assert _classify([W] * reqs) == ("E", None)


@pytest.mark.parametrize("reqs", [32, 16, 1])
def test_guard_leaves_128_rows_or_fewer_to_stock(reqs):
    assert _classify([W] * reqs) == ("stock", "low_rows")


def test_guard_ignores_the_verification_mode():
    # w0_standin.classify refuses real verification; W0's guard never asks.
    assert _classify([W] * 40) == ("E", None)


def test_guard_declines_debug_hooks_and_requests_without_state():
    assert _classify([W] * 40, hooks=["VLLM_TPU_LAYER_DIGEST"]) == (
        "stock",
        "debug_hook",
    )
    ctx = [100] * 39 + [0]
    assert _classify([W] * 40, ctx=ctx) == ("stock", "no_state")


def test_guard_declines_mixed_short_chunked_and_embeds():
    assert _classify([W] * 39 + [9]) == ("stock", "mixed")
    assert _classify([W] * 39 + [1])[0] == "stock"
    assert _classify([W] * 40, spec=[K] * 39 + [2]) == ("stock", "other")
    assert _classify([W] * 40, num_chunks=2) == ("stock", "other")
    assert _classify([W] * 40, embeds=True) == ("stock", "embeds")


def test_debug_hooks_on_reads_the_four_switches(monkeypatch):
    for name in w0_step.DEBUG_HOOKS:
        monkeypatch.setattr(w0_step.envs, name, 0, raising=False)
    assert w0_step.debug_hooks_on() == []
    monkeypatch.setattr(
        w0_step.envs, "VLLM_TPU_QSA_DCP_MERGE_CHECK", True, raising=False
    )
    assert w0_step.debug_hooks_on() == ["VLLM_TPU_QSA_DCP_MERGE_CHECK"]


# The bucket override ----------------------------------------------------------


def _runner(reqs, rows=W, ctx=100, warm=True):
    ids = [f"r{i}" for i in range(reqs)]
    r = SimpleNamespace(
        input_batch=SimpleNamespace(
            num_reqs=reqs, req_ids=ids, num_computed_tokens_cpu=np.full(64, ctx)
        ),
        supports_mm_inputs=False,
        max_num_tokens=256,
        _dp_target_bucket=None,
        _w0_e_step=False,
    )
    if warm:
        r.warmup_done = True
    sched = SimpleNamespace(
        num_scheduled_tokens={i: rows for i in ids},
        scheduled_spec_decode_tokens={i: [0] * K for i in ids},
    )
    return r, sched


def _w0(mode="serve", schedule=None):
    w = object.__new__(w0_step.W0)
    w.mode = mode
    w.schedule = schedule or Schedule()
    w.k = K
    w.active = True
    w.pending = None
    w.counts = {"warmup": {}, "serving": {}}
    w.eligible = {"warmup": 0, "serving": 0}
    w.served = 0
    w.shadows = 0
    w.verdicts = []
    w.hash_state = "one"
    w.tp = None
    return w


def test_override_on_eligible_steps_only(monkeypatch):
    monkeypatch.setattr(w0_step, "debug_hooks_on", lambda: [])
    w = _w0()
    r, s = _runner(40)
    w.decide(r, s, 1)
    assert r._dp_target_bucket == 256 and r._w0_e_step is True
    assert w.pending.kind == "E" and w.pending.phase == "serving"
    r, s = _runner(20)
    w.decide(r, s, 1)
    assert r._dp_target_bucket is None and r._w0_e_step is False
    assert w.pending.kind == "stock" and w.pending.reason == "low_rows"


def test_override_needs_the_object_active(monkeypatch):
    monkeypatch.setattr(w0_step, "debug_hooks_on", lambda: [])
    w = _w0()
    w.active = False
    r, s = _runner(40)
    w.decide(r, s, 1)
    assert w.pending is None and r._w0_e_step is False


# Routing ---------------------------------------------------------------------------


def _route(w, reqs=40, rows=256, phase="serving"):
    w.pending = w0_step.Pending("E", None, reqs, phase, [100] * reqs)
    runner = SimpleNamespace(max_num_tokens=256)
    return w.try_forward(
        runner, torch.zeros(rows, dtype=torch.int32), torch.zeros(rows), None, None, {}
    )


def test_shadow_mode_runs_the_program_only_on_shadow_steps(monkeypatch):
    w = _w0("shadow", Schedule(first=2, every=4))
    calls = []
    monkeypatch.setattr(
        w,
        "_shadow_step",
        lambda *a: calls.append("shadow") or ("m", "s"),
        raising=False,
    )
    monkeypatch.setattr(w, "_step", lambda *a: calls.append("step"), raising=False)
    got = [_route(w)[0] for _ in range(9)]
    # k = 0, 1 (first two), then 4 and 8.
    assert got == [True, True, False, False, True, False, False, False, True]
    assert calls == ["shadow"] * 4
    assert w.counts["serving"]["stock:not_shadow"] == 5


def test_serve_mode_serves_the_returned_rows_and_reads_back(monkeypatch):
    w = _w0("serve", Schedule(first=1, every=0, readback=2))
    w.sink = "sink"
    w.plant_off = "off"
    seen, rb = [], []
    monkeypatch.setattr(w, "_shadow_step", lambda *a: ("m", "s"), raising=False)

    def step(i, p, kw, plant, sk):
        seen.append((plant, sk))
        n = len(seen)
        return (f"mixed{n}", f"streams{n}", "x", "sel")

    monkeypatch.setattr(w, "_step", step, raising=False)
    monkeypatch.setattr(
        w, "_readback_before", lambda kw: rb.append("b") or ("p", "c"), raising=False
    )
    monkeypatch.setattr(
        w, "_readback_after", lambda p, c, d: rb.append("a"), raising=False
    )
    outs = [_route(w) for _ in range(5)]
    assert outs[0] == (True, ("m", "s"))  # the shadow step
    # Each served step hands the tail the program's own returned rows.
    assert [o[1] for o in outs[1:]] == [
        (f"mixed{n}", f"streams{n}") for n in (1, 2, 3, 4)
    ]
    # Served steps write the engine's sink, never with a plant.
    assert seen == [("off", "sink")] * 4
    # Read-back on served steps 2 and 4.
    assert rb == ["b", "a", "b", "a"] and w.served == 4


def test_routing_declines_other_buckets_and_differing_hashes(monkeypatch):
    w = _w0("serve")
    assert _route(w, rows=192) == (False, None)
    assert w.counts["serving"]["stock:bucket"] == 1
    w.hash_state = "differ"
    w.schedule = Schedule(first=0, every=0)
    assert _route(w) == (False, None)
    assert w.counts["serving"]["stock:hash_differ"] == 1


def test_stock_steps_are_counted_by_reason():
    w = _w0()
    w.pending = w0_step.Pending("stock", "low_rows", 20, "serving", [])
    assert w.try_forward(None, None, None, None, None, {}) == (False, None)
    assert w.counts["serving"] == {"stock:low_rows": 1}


# Operands and outputs by role ---------------------------------------------------


def test_binding_takes_the_engine_sink_rows_and_pool_pages():
    w = _w0()
    w.sink_owner = SimpleNamespace(compress_ratio=4, token_topk=2048)
    w.sink = torch.full((257, 2051), -1, dtype=torch.int32)
    w.pool = torch.empty((10, 512, 1, 4, 256), dtype=torch.float8_e4m3fn)
    w.tp = SimpleNamespace(world_size=8)
    types = ["linear_attention"] * 3 + ["full_attention"]
    runner = SimpleNamespace(
        max_num_tokens=256,
        max_num_reqs=64,
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                hidden_size=2560,
                hc_count=4,
                num_hidden_layers=4,
                layer_types=types + ["mtp"],
            )
        ),
    )
    b = w._binding(runner)
    assert (b.rows, b.requests, b.window, b.tp) == (256, 64, W, 8)
    assert (b.sink_rows, b.sink_width) == (257, 2051)
    assert b.pool_pages == 10 and b.pool_shape == (10, 512, 1, 4, 256)
    assert b.layer_types == tuple(types)


def test_program_args_bind_each_role_and_the_one_pool():
    slot = w0_interface.OperandSlot
    spec = SimpleNamespace(
        operands=(
            slot("in.streams", "streams", (), None),
            slot("gdn_pool", "pool", (), None),
            slot("qsa_pool", "pool", (), None),
            slot("qsai_cpool", "pool", (), None),
            slot("live", "table", (), None),
            slot("statics", "static", (), None),
            slot("norm", "weight", (), None),
            slot("w13:t0#0", "expert", (), None),
            slot("res.hcA", "scratch", (), None),
            slot("gdn_page", "table", (), None),
        )
    )
    pool = torch.zeros(2)
    ops = SimpleNamespace(
        pools={"gdn_pool": pool, "qsa_pool": pool, "qsai_cpool": pool},
        static={"statics": "S"},
        experts={"w13:t0#0": "E"},
        scratch={"res.hcA": "R"},
    )
    args = w0_step.program_args(
        spec,
        streams="X",
        tables={"live": "L", "gdn_page": "P"},
        weights={"norm": "N"},
        ops=ops,
    )
    assert args[0] == "X" and args[4:] == ["L", "S", "N", "E", "R", "P"]
    assert all(a is pool for a in args[1:4])
    with pytest.raises(KeyError, match="not filled"):
        w0_step.program_args(
            spec, streams="X", tables={"live": "L"}, weights={"norm": "N"}, ops=ops
        )


def test_outputs_by_role_in_the_declared_order():
    out = w0_interface.OutputSlot
    spec = SimpleNamespace(
        outputs=(
            out("out.streams", (), None, "out_streams"),
            out("done", (), None),
            out("out.mixed", (), None, "out_mixed"),
            out("qsa.sink", (), None, "sink"),
            out("digest", (), None),
        )
    )
    got = w0_step.outputs_by_role(spec, ["s", "d", "m", "k", "g"])
    assert got == {
        "out_streams": "s",
        "out_mixed": "m",
        "sink": "k",
        "word": ["d", "g"],
    }
    with pytest.raises(RuntimeError, match="returned 4 outputs"):
        w0_step.outputs_by_role(spec, ["s", "d", "m", "k"])


# Schedule ---------------------------------------------------------------------------


def test_schedule_first_64_then_every_512_and_the_plant():
    s = Schedule()
    shadow = [k for k in range(2000) if s.shadow(k)]
    assert shadow[:64] == list(range(64))
    assert shadow[64:] == [512, 1024, 1536]
    assert Schedule().planted(1) is None
    p = Schedule(plant=3)
    assert [p.planted(i) for i in range(1, 9)] == [
        None,
        None,
        "operand",
        "table",
        "address",
        "stale",
        None,
        None,
    ]
    assert [n for n in range(1, 1100) if s.readback_due(n)] == [512, 1024]


# Table fill ---------------------------------------------------------------------------


def test_fill_masks_pads_by_the_live_count_only():
    req, lg = 8, 3
    live = 5
    valid = torch.zeros(req * W, dtype=torch.bool)
    valid[: live * W] = True
    # Pad entries hold stale ids and -1: never handed to the program.
    idx = [
        torch.tensor(
            [
                10 + 8 * layer + s if s < live else (-1 if s % 2 else 99)
                for s in range(req)
            ]
        )
        for layer in range(lg)
    ]
    read = torch.arange(200, dtype=torch.int32) % 3
    ctx = torch.tensor([7, 8, 9, 10, 11, 500, 600, 700])
    pos = torch.arange(req * W)
    t = w0_tables.fill_tables(
        gdn_state_indices=idx,
        read_offsets=read,
        context_lens=ctx,
        positions=pos,
        valid_tokens=valid,
        window=W,
        requests=req,
    )
    assert t["live"].tolist() == [live]
    pages = t["gdn_page"].numpy()
    assert pages.shape == (lg, req)
    assert (pages[:, live:] == 0).all()
    assert pages[1, 2] == 10 + 8 + 2
    want_read = read.numpy()[pages] * (np.arange(req) < live)
    assert np.array_equal(t["gdn_read"].numpy(), want_read)
    assert np.array_equal(t["gdn_unf"].numpy(), want_read[0])
    assert t["ctx"].tolist() == [7, 8, 9, 10, 11, 0, 0, 0]
    assert t["positions"].dtype == torch.int32
    with pytest.raises(KeyError, match="gdn_nreq"):
        w0_tables.ordered(t, ("gdn_page", "gdn_nreq"))


def _plant(kind, req=0, layer=0, other=0):
    return torch.tensor([kind, req, layer, other], dtype=torch.int32)


def test_entry_rows_zero_pads_and_plant_one_row():
    x = torch.arange(1, 8 * 3 + 1, dtype=torch.float32).reshape(8, 3)
    live = torch.tensor([1], dtype=torch.int32)
    out = w0_tables.entry_rows(x, live, 4, _plant(w0_tables.PLANT_NONE))
    assert torch.equal(out[:4], x[:4]) and not out[4:].any()
    live2 = torch.tensor([2], dtype=torch.int32)
    planted = w0_tables.entry_rows(x, live2, 4, _plant(w0_tables.PLANT_OPERAND, req=1))
    assert torch.equal(planted[4], -x[4])
    assert torch.equal(planted[:4], x[:4]) and torch.equal(planted[5:], x[5:])
    # Another kind leaves the rows alone.
    other = w0_tables.entry_rows(x, live2, 4, _plant(w0_tables.PLANT_TABLE, req=1))
    assert torch.equal(other, x)


def _tables():
    page = torch.tensor([[10, 11, 12, 0], [20, 21, 22, 0]], dtype=torch.int32)
    read = torch.tensor([[1, 3, 0, 0], [1, 3, 0, 0]], dtype=torch.int32)
    return {
        "gdn_page": page,
        "gdn_read": read,
        "gdn_unf": read[0],
        "live": torch.tensor([3]),
    }


def test_plant_tables_changes_one_entry_per_kind():
    t = _tables()
    same = w0_tables.plant_tables(t, _plant(w0_tables.PLANT_NONE), 4)
    for k in ("gdn_page", "gdn_read", "gdn_unf"):
        assert torch.equal(same[k], t[k])
    tab = w0_tables.plant_tables(t, _plant(w0_tables.PLANT_TABLE, req=1), 4)
    assert tab["gdn_unf"].tolist() == [1, 0, 0, 0]  # (3 + 1) % 4
    assert tab["gdn_read"][:, 1].tolist() == [0, 0]
    assert torch.equal(tab["gdn_page"], t["gdn_page"])
    adr = w0_tables.plant_tables(
        t, _plant(w0_tables.PLANT_ADDRESS, req=0, layer=1, other=2), 4
    )
    want = t["gdn_page"].clone()
    want[1, 0] = 22
    assert torch.equal(adr["gdn_page"], want)
    assert torch.equal(adr["gdn_unf"], t["gdn_unf"])
    op = w0_tables.plant_tables(t, _plant(w0_tables.PLANT_OPERAND), 4)
    assert torch.equal(op["gdn_page"], t["gdn_page"]) and torch.equal(
        op["gdn_unf"], t["gdn_unf"]
    )


def test_gdn_spans_and_untouched_sample():
    pages = torch.tensor([[5, 6, 7], [8, 9, 10]], dtype=torch.int32)
    assert w0_step.gdn_spans(pages, torch.tensor([2])).tolist() == [5, 6, -1, 8, 9, -1]
    table = torch.arange(100, 100 + 3 * 6, dtype=torch.int32)  # [3 requests, 6 entries]
    ctx = torch.tensor([2048 * 3 + 5, 100, 2048 * 2], dtype=torch.int32)
    got = w0_step.untouched_sample(
        table, ctx, torch.tensor([2]), requests=3, entry_tokens=2048, k=5
    ).tolist()
    assert got[0] == 0
    # Only request 0's entries 0-2 are wholly past (request 1 has none, 2 is a pad).
    assert sorted(p for p in got[1:] if p >= 0) == [100, 101, 102]
    assert got[1:].count(-1) == 2
