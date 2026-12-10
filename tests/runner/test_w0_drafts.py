# SPDX-License-Identifier: Apache-2.0
"""q38 W0: the cut key's drafts part (Flash lever (a), runner/w0_drafts.py):
its call form bound by role, its pairing with part 0, its static packs and
experts, the drafts call's step inputs and seeds, and the served step's
drafts in place of the stock drafter (the stock drafter on every other
step)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from vllm_torchtpu.runner import w0_drafts as wd
from vllm_torchtpu.runner import w0_interface as wi
from vllm_torchtpu.runner import w0_program
from vllm_torchtpu.runner import w0_step

R, ROWS, W = 4, 16, 6


def _call_form():
    c = [
        ("out.streams", "carried", [ROWS, 8], "bfloat16"),
        ("qsa.sink", "carried", [ROWS, W], "int32"),
        ("dr.tokens", "seed", [ROWS], "int32"),
        ("dr.last", "seed", [R], "int32"),
        ("dr.rejected", "seed", [R], "int32"),
        ("pool", "pool", [3, 512, 1, 4, 256], "float8_e4m3fn"),
        ("serve:static#p1", "table", [128], "int32"),
        ("serve:static#p2", "table", [128], "int32"),
        ("live_rows", "step", [2], "int32"),
        ("qsa_fill_ctx", "step", [R], "int32"),
        ("dqsa_fill_pairs", "step", [1, R, 5], "int32"),
        ("dr.embed", "bind", [16, 8], "bfloat16"),
        ("dr.fill_scales", "bind", [2], "float32"),
        ("win:draft", "weight", [8, 8], "bfloat16"),
        ("w13:draft#0", "expert", [2, 3], "float32"),
        ("blk.after#p1", "scratch", [4], "int32"),
        ("plant:draft", "plant", [2], "int32"),
        ("check:zero", "zero", [1], "uint32"),
    ]
    return [
        {"arg": a, "role": r, "operands": [a], "shape": s, "dtype": d}
        for a, r, s, d in c
    ]


def _side(**inputs):
    base = {
        "call_form": _call_form(),
        "rev": "abc",
        "jax": "0.11",
        "jaxlib": "0.11",
        "libtpu": "0.0.50",
        "fori_patch": True,
        "cmp_target_hardware": "v7x",
        "part0_key": "K0",
    }
    base.update(inputs)
    return {
        "key": "K1",
        "inputs": base,
        "outputs": ["dr.drafts", "ex.meta"],
        # Global avals: the 8 ranks' blocks on dim 0.
        "out_avals": [[[8 * R, 3], "int32"], [[64, 128], "int32"]],
        "roles": {"w13:draft#0": ["expert", [6, "w13"]]},
    }


def test_call_form_binds_each_argument_by_role():
    ops, outs = wd.slots_of(_side(), 8)
    by = {o.name: o for o in ops}
    assert by["out.streams"].role == "carried" and by["dr.last"].role == "seed"
    assert by["dqsa_fill_pairs"].what == "draft_kv"
    assert by["qsa_fill_ctx"].what == "ctx" and by["live_rows"].what == "live_rows"
    assert by["dr.embed"].what == "embed" and by["dr.fill_scales"].what == "scales"
    assert by["w13:draft#0"].what == "6:w13"
    assert by["check:zero"].dtype == torch.int32  # uint32 held as int32
    assert [(o.name, o.role, o.shape) for o in outs] == [
        ("dr.drafts", "drafts", (R, 3)),
        ("ex.meta", "meta", (8, 128)),
    ]


@pytest.mark.parametrize(
    "arg, role, why",
    [
        ("out.other", "carried", "carried rows other"),
        ("dr.other", "seed", "a seed other"),
        ("qsa_fill_pairs", "step", "a step input the engine does not lay"),
        ("dr.other", "bind", "a bind input the engine does not make"),
        ("other", "table", "a table other"),
        ("x", "mystery", "role 'mystery'"),
    ],
)
def test_call_form_refuses_what_the_engine_cannot_bind(arg, role, why):
    side = _side()
    side["inputs"]["call_form"].append(
        {"arg": arg, "role": role, "operands": [arg], "shape": [1], "dtype": "int32"}
    )
    with pytest.raises(wd.W0DraftsError, match=why):
        wd.slots_of(side, 8)


def test_call_form_refuses_an_expert_without_its_layer():
    side = _side()
    side["roles"] = {}
    with pytest.raises(wd.W0DraftsError, match="without its model layer"):
        wd.slots_of(side, 8)


def test_pairing_with_part_0_at_the_laid_rev():
    assert wd.check_pairing(_side(), "K0", "abc") == []
    assert wd.check_pairing(_side(), "K0", None) == []
    assert (
        "pairs with part 0 'K0', not 'K9'" in wd.check_pairing(_side(), "K9", "abc")[0]
    )
    assert wd.check_pairing(_side(rev="def"), "K0", "abc") == [
        "stored at rev 'def', the program file lays 'abc'"
    ]


def test_outputs_a_rank_from_the_global_avals():
    side = _side()
    side["out_avals"][0] = [[8 * R + 1, 3], "int32"]
    with pytest.raises(wd.W0DraftsError, match="not 8 blocks"):
        wd.slots_of(side, 8)


def test_snapshot_imports_the_parts_package_and_puts_part_0s_back(tmp_path):
    import sys

    for rev in ("p0", "p1"):
        pkg = tmp_path / rev / "bottomup"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text(f"REV = {rev!r}\n")
    sys.path.insert(0, str(tmp_path / "p0"))
    held = {n: m for n, m in sys.modules.items() if n.split(".")[0] == "bottomup"}
    for n in held:
        del sys.modules[n]
    try:
        import bottomup

        assert bottomup.REV == "p0"
        with wd.snapshot(str(tmp_path / "p1")):
            import bottomup as b1

            assert b1.REV == "p1"
        import bottomup as b0

        assert b0.REV == "p0" and b0 is bottomup
        assert str(tmp_path / "p1") not in sys.path
    finally:
        sys.path.remove(str(tmp_path / "p0"))
        for n in [n for n in sys.modules if n.split(".")[0] == "bottomup"]:
            del sys.modules[n]
        sys.modules.update(held)


def _program(tmp_path, packs=True):
    side = _side()
    module = tmp_path / "K1.mlirbc"
    module.write_bytes(b"")
    if packs:
        for k in (1, 2):
            np.save(
                tmp_path / f"K1.static#p{k}.npy", np.arange(8 * 128).reshape(8, 128) + k
            )
    return wd.DraftsProgram(
        side, str(module), SimpleNamespace(ranks=list(range(8))), None
    )


def test_static_packs_one_row_a_rank(tmp_path):
    p = _program(tmp_path)
    got = p.static(3)
    assert got["serve:static#p1"].tolist() == list(range(3 * 128 + 1, 4 * 128 + 1))
    assert got["serve:static#p2"][0].item() == 3 * 128 + 2
    with pytest.raises(wd.W0DraftsError, match="is missing"):
        _program(_empty(tmp_path), packs=False).static(0)


def _empty(tmp_path):
    d = tmp_path / "empty"
    d.mkdir(exist_ok=True)
    return d


class _Routed(nn.Module):
    def __init__(self, shape=(2, 3)):
        super().__init__()
        for attr, _ in wi.EXPERT_TENSORS:
            setattr(self, attr, nn.Parameter(torch.zeros(shape), requires_grad=False))


def _layer(shape=(2, 3)):
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.experts = nn.Module()
    layer.mlp.experts.routed_experts = _Routed(shape)
    return layer


def test_experts_of_the_mtp_layer_read_in_place(tmp_path):
    p = _program(tmp_path)
    target = nn.ModuleList([_layer() for _ in range(6)])
    draft = nn.ModuleList([_layer()])
    got = p.experts(target, 6, draft)
    assert got["w13:draft#0"] is draft[0].mlp.experts.routed_experts.w13_weight
    # A split dimension is reshaped inside the entry; another shape refuses.
    draft = nn.ModuleList([_layer((2, 1, 3))])
    p.experts(target, 6, draft)
    assert p.reshapes == {"w13:draft#0": (2, 3)}
    draft = nn.ModuleList([_layer((3, 2))])
    with pytest.raises(wd.W0DraftsError, match="not readable in place"):
        p.experts(target, 6, draft)


def test_bind_arrays_scales_and_a_short_rotary_table(tmp_path):
    p = _program(tmp_path)
    assert p.bind_arrays(np.zeros((4, 2)), (0.5, 2.0))["dr.fill_scales"].tolist() == [
        0.5,
        2.0,
    ]
    side = _side()
    side["inputs"]["call_form"].append(
        {
            "arg": "dr.fill_rope",
            "role": "bind",
            "operands": [],
            "shape": [8, 4],
            "dtype": "float32",
        }
    )
    p = wd.DraftsProgram(side, p.module, p.part0, None)
    with pytest.raises(wd.W0DraftsError, match="reads 16 positions of rotary dim 2"):
        p.bind_arrays(np.zeros((10, 2), np.float32), (1.0, 1.0))


def test_fit_slots_pads_with_the_last_or_zeros():
    t = torch.tensor([5, 6, 7], dtype=torch.int64)
    assert wd.fit_slots(t, 5, True).tolist() == [5, 6, 7, 7, 7]
    assert wd.fit_slots(t, 5, False).tolist() == [5, 6, 7, 0, 0]
    assert wd.fit_slots(t, 2, True).tolist() == [5, 6]
    assert wd.fit_slots(t, 5, True).dtype == torch.int32


def _w0_with_drafts(tmp_path, calls):
    w = object.__new__(w0_step.W0)
    p = _program(tmp_path)
    w.drafts = p
    w.k = 3
    w.program = SimpleNamespace(
        spec=SimpleNamespace(binding=SimpleNamespace(requests=R))
    )
    fixed = {
        o.name: o.name for o in p.operands if o.role not in ("carried", "seed", "step")
    }
    w.drafts_ops = wd.DraftOps(fixed=fixed, uploaded=0)
    w.drafts_pool_pages, w.drafts_vocab = 100, 1000

    def op(args):
        calls.append(args)
        return [torch.full((R, 3), 9, dtype=torch.int32), torch.zeros(8, 128)]

    w.drafts_op = op
    return w, p


def test_drafts_body_lays_the_step_inputs_and_seeds(tmp_path):
    calls = []
    w, p = _w0_with_drafts(tmp_path, calls)
    body = w._drafts_body()
    ctx = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    valid = torch.zeros(ROWS, dtype=torch.int32)
    valid[: 2 * 4] = 1
    # The MTP group's flat block table, 4 rows of 3 entries.
    table = torch.arange(1, 13, dtype=torch.int32)
    seq_lens = torch.zeros(4, dtype=torch.int32)
    drafts, _, audit = body(
        "S",
        "K",
        torch.arange(ROWS, dtype=torch.int64),
        torch.tensor([3, 7], dtype=torch.int64),
        torch.tensor([1, 0, 0, 0, 0, 0], dtype=torch.int32),
        ctx,
        valid,
        table,
        seq_lens,
    )
    assert drafts.shape == (R, 3)
    assert audit.tolist() == [1, 0, 0, 0, 0, 0, 0, 0, 0]
    (args,) = calls
    a = dict(zip([o.name for o in p.operands], args))
    assert a["out.streams"] == "S" and a["qsa.sink"] == "K"
    assert a["dr.tokens"].dtype == torch.int32
    assert a["dr.last"].tolist() == [3, 7, 7, 7]
    assert a["dr.rejected"].tolist() == [1, 0, 0, 0]
    assert a["live_rows"].tolist() == [8, 0]
    assert a["qsa_fill_ctx"].tolist() == [10, 20, 0, 0]
    # Rows past the live count are the null block; entries padded to 5.
    assert a["dqsa_fill_pairs"].tolist() == [
        [[1, 2, 3, 0, 0], [4, 5, 6, 0, 0], [0] * 5, [0] * 5]
    ]
    assert a["pool"] == "pool" and a["win:draft"] == "win:draft"


def _served_step(live, table=None, ctx=(10, 20, 30, 40)):
    """A served step's drafts inputs (``served_step``): ``live`` slots of R
    with window 4, the MTP group's flat block table (R rows of 3 entries)."""
    valid = torch.zeros(ROWS, dtype=torch.int32)
    valid[: live * 4] = 1
    if table is None:
        table = torch.arange(1, 3 * R + 1, dtype=torch.int32)
    ctx = torch.tensor(ctx, dtype=torch.int32)
    return ("S", "K", ctx, valid, table, torch.zeros(R, dtype=torch.int32))


def test_served_step_drafts_from_the_part_and_every_other_from_stock(tmp_path):
    calls = []
    w, _ = _w0_with_drafts(tmp_path, calls)
    seen = {}

    def prepare(chunk, sampled, discard, nr, so, next_tokens_device, device_seed):
        seen["args"] = (chunk, discard, next_tokens_device)
        return "T", "P", "L", "J"

    drafter = SimpleNamespace(draft_chunks=["C"], _prepare_draft_inputs=prepare)
    runner = SimpleNamespace(
        _async_drafter=drafter, input_batch=SimpleNamespace(num_reqs=3)
    )
    w.tp = None
    w.drafts_step = lambda *a: (
        seen.setdefault("step", a) and torch.arange(12).reshape(R, 3),
        torch.zeros(8, 128),
        torch.tensor([1, 0, 0, 0, 0, 2, 0, 0, 1], dtype=torch.int32),
    )
    w.drafts_page, w.drafts_guarded = 512, {}
    step = _served_step(live=3)
    # A step it did not serve: the stock drafter drafts.
    w.served_step = None
    assert w.propose_drafts(runner, None, ["N"], [], True) is None
    w.served_step = step
    got = w.propose_drafts(runner, "SO", ["N"], [2], True)
    assert got.tolist() == [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    assert seen["args"] == ("C", [2], "N")
    assert seen["step"][:5] == ("S", "K", "T", "L", "J")
    assert seen["step"][5:] == step[2:]
    assert w.served_step is None and w.drafts_calls == 1
    w.served_step = step
    w.propose_drafts(runner, "SO", ["N"], [2], True)
    assert w.drafts_audit_counts() == dict(zip(wd.AUDIT, [2, 0, 0, 0, 0, 4, 0, 0, 2]))


def test_inputs_out_of_range_reach_no_call_and_are_counted():
    # Two live slots of four, window 4 (rows 0-7 live), K 3, 100 pages,
    # vocabulary 1000.
    rows = torch.tensor([[5, 100], [-1, 7], [200, 0], [3, 4]], dtype=torch.int32)
    tokens = torch.tensor(
        [1, 2, 1000, 4, 5, -3, 7, 8, 5000, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32
    )
    last = torch.tensor([3, 16, 99, 7], dtype=torch.int32)
    rejected = torch.tensor([4, -1, 9, 0], dtype=torch.int32)
    live = torch.tensor(2, dtype=torch.int32)
    r, t, la, rj, counts = wd.clean_inputs(
        rows, tokens, last, rejected, live, pool_pages=100, vocab=1000, window=4, k=3
    )
    # Every bad entry is replaced; the counts are the live slots' alone.
    assert r.tolist() == [[5, 0], [0, 7], [0, 0], [3, 4]]
    assert t.tolist() == [1, 2, 0, 4, 5, 0, 7, 8] + [0] * 8
    assert la.tolist() == [3, 0, 0, 7]
    assert rj.tolist() == [0, 0, 0, 0]
    assert counts.tolist() == [2, 2, 1, 2]


def test_drafts_out_of_range_or_unmarked_never_reach_the_verify():
    live = torch.tensor(2, dtype=torch.int32)
    drafts = torch.tensor([[1, 1000, 3], [-2, 5, 6], [7000, 8, 9]], dtype=torch.int32)
    meta = torch.zeros(8, 128, dtype=torch.int32)
    meta[0, 5] = 1447833687
    marker, fill_over = (5, 1447833687), (6, {"requests": 1, "kv_entries": 2})
    d, counts = wd.clean_outputs(
        drafts, meta, live, vocab=1000, marker=marker, fill_over=fill_over
    )
    assert d.tolist() == [[1, 0, 3], [0, 5, 6], [0, 8, 9]]
    assert counts.tolist() == [2, 0, 0, 0]
    # A call that misses its marker, or raises a fill-over bit, drafts nothing.
    for lane, value, want in ((5, 7, [2, 1, 0, 0]), (6, 2, [2, 0, 1, 0])):
        m = meta.clone()
        m[0, lane] = value
        d, counts = wd.clean_outputs(
            drafts, m, live, vocab=1000, marker=marker, fill_over=fill_over
        )
        assert d.abs().sum() == 0 and counts.tolist() == want


def test_span_clamps_are_counted_and_the_drafts_kept():
    live = torch.tensor(2, dtype=torch.int32)
    drafts = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
    meta = torch.zeros(8, 128, dtype=torch.int32)
    meta[0, 5], meta[0, 7] = 1447833687, 3
    caps = [
        {"form": "marker_lane", "lane": 5, "value": 1447833687},
        {"form": "fill_over_lane", "lane": 6, "bits": {"requests": 1}},
        {"form": "span_clamp_lane", "lane": 7, "v": 1},
    ]
    assert w0_program.span_clamp_of(caps) == 7
    assert w0_program.cap_refusal_of(caps) is None
    d, counts = wd.clean_outputs(
        drafts,
        meta,
        live,
        vocab=1000,
        marker=w0_program.marker_of(caps),
        fill_over=w0_program.fill_over_of(caps),
        span_clamp=w0_program.span_clamp_of(caps),
    )
    assert d.tolist() == drafts.tolist() and counts.tolist() == [0, 0, 0, 3]
    assert wd.REPLACED == (
        "pages",
        "tokens",
        "last",
        "rejected",
        "drafts",
        "marker",
        "fill_over",
    )


def test_drafts_body_audits_a_planted_bad_page_and_draft(tmp_path):
    calls = []
    w, p = _w0_with_drafts(tmp_path, calls)

    def op(args):
        calls.append(args)
        out = torch.full((R, 3), 9, dtype=torch.int32)
        out[1, 2] = 4000
        return [out, torch.zeros(8, 128)]

    w.drafts_op = op
    body = w._drafts_body()
    valid = torch.zeros(ROWS, dtype=torch.int32)
    valid[: 2 * 4] = 1
    table = torch.tensor([1, 2, 3, 4, 500, 6, 7, 8, 9, 10, 11, 12], dtype=torch.int32)
    drafts, _, audit = body(
        "S",
        "K",
        torch.arange(ROWS, dtype=torch.int64),
        torch.tensor([3, 7], dtype=torch.int64),
        torch.tensor([1, 0, 0, 0, 0, 0], dtype=torch.int32),
        torch.tensor([10, 20, 30, 40], dtype=torch.int32),
        valid,
        table,
        torch.zeros(4, dtype=torch.int32),
    )
    (args,) = calls
    a = dict(zip([o.name for o in p.operands], args))
    assert a["dqsa_fill_pairs"].tolist()[0][1] == [4, 0, 6, 0, 0]
    assert drafts[1].tolist() == [9, 9, 0]
    assert audit.tolist() == [1, 1, 0, 0, 0, 1, 0, 0, 0]


def test_served_step_drafts_refuse_without_one_chunk(tmp_path, monkeypatch):
    calls = []
    w, _ = _w0_with_drafts(tmp_path, calls)
    marked = []
    monkeypatch.setattr(
        w, "write_marker", lambda cls, e: marked.append(cls), raising=False
    )
    drafter = SimpleNamespace(draft_chunks=["C", "D"])
    runner = SimpleNamespace(
        _async_drafter=drafter, input_batch=SimpleNamespace(num_reqs=3)
    )
    w.served_step = ("S", "K", "C", "V", "B", "Q")
    with pytest.raises(RuntimeError, match="one chunk"):
        w.propose_drafts(runner, None, ["N"], [], True)
    assert marked == ["drafts_error"]


def test_load_refuses_a_part_not_paired_or_keyed(tmp_path, monkeypatch):
    side = _side()
    path = tmp_path / "K1.json"
    path.write_text(json.dumps(side))
    (tmp_path / "K1.mlirbc").write_bytes(b"")
    ss = SimpleNamespace(export_key=lambda inputs: "K1")
    monkeypatch.setattr(wd.importlib, "import_module", lambda name: ss)
    from vllm_torchtpu.runner import w0_program as wp

    monkeypatch.setattr(wp, "libtpu_flags", lambda: [])
    part0 = SimpleNamespace(
        spec=SimpleNamespace(export_key="K0"), ranks=list(range(8)), rank_order=()
    )
    assert wd.DraftsProgram.load(str(path), part0).key == "K1"
    with pytest.raises(wd.W0DraftsError, match="lays 'zzz'"):
        wd.DraftsProgram.load(str(path), part0, rev="zzz")
    part0.spec = SimpleNamespace(export_key="K2")
    with pytest.raises(wd.W0DraftsError, match="pairs with part 0"):
        wd.DraftsProgram.load(str(path), part0)
    ss.export_key = lambda inputs: "other"
    with pytest.raises(wd.W0DraftsError, match="not export_key"):
        wd.DraftsProgram.load(str(path), part0)


def test_load_refuses_a_config_naming_an_absolute_path(tmp_path, monkeypatch):
    """A pod resolves the part's inputs under the workspace root alone, so a
    stored config with a VM path (Compare's l3_spec / side_spec) refuses at
    load, on the VM too, where the path exists."""
    spec = tmp_path / "spec.json.pack"
    spec.write_text("{}")
    config = {"l3_spec": str(spec), "experts": {"dir": "tmp/x"}}
    path = tmp_path / "K1.json"
    path.write_text(json.dumps(_side(config=config)))
    (tmp_path / "K1.mlirbc").write_bytes(b"")
    ss = SimpleNamespace(export_key=lambda inputs: "K1")
    monkeypatch.setattr(wd.importlib, "import_module", lambda name: ss)
    monkeypatch.setattr(w0_program, "libtpu_flags", lambda: [])
    part0 = SimpleNamespace(
        spec=SimpleNamespace(export_key="K0"), ranks=list(range(8)), rank_order=()
    )
    with pytest.raises(wd.W0DraftsError, match=r"absolute paths at \['l3_spec'\]"):
        wd.DraftsProgram.load(str(path), part0)
    config["l3_spec"] = "tmp/v2-compare/x/spec.json.pack"
    path.write_text(json.dumps(_side(config=config)))
    assert wd.DraftsProgram.load(str(path), part0).key == "K1"


def test_bind_lays_every_argument_bf16_weights_included(tmp_path):
    """The part's bind on CPU: the pool, the static packs, the embedding share
    in place, the scale pair, a bf16 weight from the packer as an ml_dtypes
    array, the MTP layer's experts in place and the allocated rest; a weight
    of another dtype refuses."""
    import ml_dtypes

    from vllm_torchtpu.runner import w0_operands as wo

    p = _program(tmp_path)
    packed = {"win:draft": np.ones((8, 8), ml_dtypes.bfloat16)}
    p.weights = lambda rank, get: packed
    target = nn.Module()
    target.model = nn.Module()
    target.model.layers = nn.ModuleList([_layer() for _ in range(6)])
    draft = nn.Module()
    draft.model = nn.Module()
    draft.model.layers = nn.ModuleList([_layer()])
    runner = SimpleNamespace(
        model=target,
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_hidden_layers=6)
        ),
        _async_drafter=SimpleNamespace(draft_model=draft),
    )
    pool = torch.zeros((3, 512, 1, 4, 256), dtype=torch.float8_e4m3fn)
    embed = torch.zeros((16, 8), dtype=torch.bfloat16)
    kw = dict(
        runner=runner,
        tp=None,
        device=torch.device("cpu"),
        pool=pool,
        embed=embed,
        rope=np.zeros((4, 2), np.float32),
        scales=(0.5, 2.0),
    )
    ops = wd.bind(p, **kw)
    f = ops.fixed
    assert f["pool"] is pool and f["dr.embed"] is embed
    assert f["win:draft"].dtype == torch.bfloat16 and float(f["win:draft"][0, 0]) == 1.0
    assert f["dr.fill_scales"].tolist() == [0.5, 2.0]
    assert (
        f["w13:draft#0"] is draft.model.layers[0].mlp.experts.routed_experts.w13_weight
    )
    assert f["serve:static#p1"].shape == (128,)
    assert f["blk.after#p1"].shape == (4,) and f["check:zero"].dtype == torch.int32
    assert set(f) == {
        o.name for o in p.operands if o.role not in ("carried", "seed", "step")
    }
    packed["win:draft"] = np.ones((8, 8), np.float32)
    with pytest.raises(wo.W0BindError, match="win:draft"):
        wd.bind(p, **kw)


def test_warmup_steps_draft_from_the_part_too(tmp_path, monkeypatch):
    """A warm-up served step stashes the drafts part's inputs as a serving one
    does, so the part's call compiles before serving traffic; the MTP group
    is found by its cache name."""
    import vllm.forward_context as fc

    calls = []
    w, _ = _w0_with_drafts(tmp_path, calls)
    w.drafts_main, w.drafts_prefix = "mtp.main", "mtp.layers.48.self_attn"
    md = SimpleNamespace(block_tables="B", seq_lens="Q")
    monkeypatch.setattr(
        fc,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"mtp.main": md}),
    )
    outs = ("X", "S", "M", "K")
    kw = {"context_lens": "C", "valid_tokens": "V"}
    for phase in ("warmup", "serving"):
        w.served_step = None
        w._stash_served(outs, kw, SimpleNamespace(phase=phase))
        assert w.served_step == ("S", "K", "C", "V", "B", "Q")


def test_page_check_names_ids_past_the_pool_or_table_and_target_pages():
    # Three live slots, 512-token pages, writes over [ctx, ctx + 6), a
    # 3-entry table, a pool of 100 pages.
    rows = np.array([[5, 6, 7], [8, 9, 10], [11, 12, 13], [0, 0, 0]])
    ctx = np.array([10, 1020, 500, 0])
    clean = wd.page_check(
        ctx, rows, 3, pool_pages=100, page=512, span=6, target_ids=np.array([1, 2])
    )
    # slot 0: entry 0; slot 1: entries 1-2 (1020..1025); slot 2: entry 0.
    assert (clean.entries, clean.max_id, clean.max_slot) == (4, 11, 2)
    assert clean.refusal is None and clean.max_ctx == 1020
    # An entry past the table, an id past the pool, a target layer's page.
    far = wd.page_check(
        np.array([10, 1600, 500, 0]),
        rows,
        3,
        pool_pages=100,
        page=512,
        span=6,
        target_ids=np.array([1, 2]),
    )
    assert far.beyond == 1 and "past the table" in far.refusal
    bad = rows.copy()
    bad[0, 0] = 100
    over = wd.page_check(
        ctx, bad, 3, pool_pages=100, page=512, span=6, target_ids=np.array([1, 2])
    )
    assert over.over == 1 and "past the pool" in over.refusal
    shared = wd.page_check(
        ctx, rows, 3, pool_pages=100, page=512, span=6, target_ids=np.array([9, 40])
    )
    assert shared.shared == 1 and "target table" in shared.refusal
    # Null entries are counted, not refused.
    nulls = wd.page_check(
        ctx,
        np.zeros_like(rows),
        3,
        pool_pages=100,
        page=512,
        span=6,
        target_ids=np.array([0, 1]),
    )
    assert nulls.zero == 4 and nulls.refusal is None


def test_a_call_writing_past_the_pool_falls_back_to_the_stock_drafter(tmp_path):
    """With the page guard on (VLLM_TPU_W0_DRAFTS_PAGE_GUARD), a planted
    block id past the pool keeps the part's call from running: propose_drafts
    returns None (the stock drafter drafts) and counts it."""
    calls = []
    w, _ = _w0_with_drafts(tmp_path, calls)
    w.tp = None
    w.drafts_page, w.drafts_guarded = 512, {}
    w.drafts_page_guard = True
    ran = []
    w.drafts_step = lambda *a: ran.append(a)
    drafter = SimpleNamespace(draft_chunks=["C"], _prepare_draft_inputs=None)
    runner = SimpleNamespace(
        _async_drafter=drafter, input_batch=SimpleNamespace(num_reqs=3)
    )
    table = torch.arange(1, 3 * R + 1, dtype=torch.int32)
    table[3] = w.drafts_pool_pages
    w.served_step = _served_step(live=3, table=table)
    assert w.propose_drafts(runner, "SO", ["N"], [], True) is None
    assert ran == [] and w.drafts_guarded == {"pool": 1, "steps": 1}
    assert w.drafts_calls == 0 and w.served_step is None


def test_entry_span_from_the_write_set(tmp_path):
    """The page check's entry span: entry_tokens when the write set states it,
    else page_tokens x dcp_world (the MTP_KV_DCP block), else page_tokens; two
    spans refuse."""
    module = tmp_path / "K1.mlirbc"
    module.write_bytes(b"")
    part0 = SimpleNamespace(ranks=list(range(8)))

    def span(*writes):
        side = _side()
        side["write_set"] = list(writes)
        return wd.DraftsProgram(side, str(module), part0, None).page_tokens

    assert span({"page_tokens": 512, "dcp_world": 4}) == 2048
    assert span({"page_tokens": 512, "dcp_world": 4, "entry_tokens": 2048}) == 2048
    assert span({"page_tokens": 512}) == 512
    assert span() is None
    with pytest.raises(wd.W0DraftsError, match="entry spans"):
        span({"page_tokens": 512, "dcp_world": 4}, {"page_tokens": 512})


def test_page_guard_is_off_by_default(tmp_path):
    """VLLM_TPU_W0_DRAFTS_PAGE_GUARD unset: no host page check runs before a
    drafts call (the planted id past the pool reaches the part's input
    preparation). Control: the knob on checks and keeps the call."""
    calls = []
    w, _ = _w0_with_drafts(tmp_path, calls)
    w.tp = None
    w.drafts_page, w.drafts_guarded = 512, {}
    assert w.drafts_page_guard is False
    checked = []
    real = w._drafts_page_check
    w._drafts_page_check = lambda *a: checked.append(a) or real(*a)
    prepared = []

    def prepare(*a, **k):
        prepared.append(a)
        raise RuntimeError("prepared")

    drafter = SimpleNamespace(draft_chunks=["C"], _prepare_draft_inputs=prepare)
    runner = SimpleNamespace(
        _async_drafter=drafter, input_batch=SimpleNamespace(num_reqs=3)
    )
    table = torch.arange(1, 3 * R + 1, dtype=torch.int32)
    table[3] = w.drafts_pool_pages
    w.served_step = _served_step(live=3, table=table)
    # The test double's input preparation raises once reached.
    with pytest.raises(Exception):
        w.propose_drafts(runner, "SO", ["N"], [], True)
    assert checked == [] and prepared and w.drafts_guarded == {}
    w.drafts_page_guard = True
    w.served_step = _served_step(live=3, table=table)
    assert w.propose_drafts(runner, "SO", ["N"], [], True) is None
    assert len(checked) == 1 and w.drafts_guarded == {"pool": 1, "steps": 1}
