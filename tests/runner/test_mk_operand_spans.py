# SPDX-License-Identifier: Apache-2.0
"""The cut op's operand span records (TPU_MK_CUT_ADDR_LOG)."""

import json
import types

import torch

from vllm_torchtpu.runner import mk_program as MP


def _roles(*pairs):
    return [(n, role, None, None, None) for n, role in pairs]


def test_own_buffers_and_views_are_told_apart():
    big = torch.zeros(4 << 20, dtype=torch.uint8)
    own = torch.zeros(1024, dtype=torch.bfloat16)
    view = big[4096 : 4096 + 8192]
    recs, by_role = MP.operand_spans(
        _roles(("w", "weight"), ("e", "expert"), ("p", "pool")), [own, view, big]
    )
    assert [r["view"] for r in recs] == [False, True, False]
    assert recs[1]["ptr"] - recs[1]["storage_ptr"] == 4096
    assert recs[1]["bytes"] == 8192 and recs[1]["storage_bytes"] == 4 << 20
    for r in recs:
        assert r["mod_4096"] == r["ptr"] % 4096
        assert r["mod_2097152"] == r["ptr"] % (2 << 20)
    assert by_role["expert"]["views"] == 1 and by_role["weight"]["views"] == 0
    assert by_role["pool"]["bytes"] == 4 << 20
    assert recs[1]["shape"] == [8192] and recs[1]["stride"] == [1]
    assert recs[0]["dtype"] == "torch.bfloat16" and "layout" not in recs[0]
    assert by_role["expert"]["not_default_layout"] == 0


def test_counts_off_each_boundary():
    base = torch.zeros(8 << 20, dtype=torch.uint8)
    p0 = base.data_ptr()
    lead = (-p0) % (2 << 20)
    at_2m = base[lead : lead + 64]
    at_4k_only = base[lead + 4096 : lead + 4096 + 64]
    off_both = base[lead + 100 : lead + 164]
    _, by_role = MP.operand_spans(
        _roles(("a", "expert"), ("b", "expert"), ("c", "expert")),
        [at_2m, at_4k_only, off_both],
    )
    assert by_role["expert"]["off_4096"] == 1
    assert by_role["expert"]["off_2097152"] == 2


def test_log_spans_writes_the_records(tmp_path, monkeypatch):
    monkeypatch.setenv("CDK_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("RANK", "3")
    me = types.SimpleNamespace(roles=_roles(("w", "weight")))
    MP.CutOp._log_spans(me, [torch.zeros(16, dtype=torch.float32)])
    doc = json.loads((tmp_path / "mk-operand-spans-r3.json").read_text())
    assert doc["rank"] == "3" and doc["by_role"]["weight"]["n"] == 1
    assert doc["operands"][0]["bytes"] == 64


def test_fresh_experts_take_the_named_layers_only(tmp_path, monkeypatch):
    monkeypatch.setenv("CDK_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("RANK", "0")
    roles = [
        ("e31", "expert", "(31, 'w13')", None, None),
        ("e35", "expert", "(35, 'w13')", None, None),
        ("w31", "weight", "(31, 'q')", None, None),
    ]
    xs = [torch.arange(8.0), torch.arange(4.0), torch.arange(2.0)]
    me = types.SimpleNamespace(roles=roles)
    me._log_spans = types.MethodType(MP.CutOp._log_spans, me)
    out = MP.CutOp._fresh_experts(me, xs, {31, 32})
    assert sorted(out) == [0] and torch.equal(out[0], xs[0])
    doc = json.loads((tmp_path / "mk-operand-spans-fresh-r0.json").read_text())
    assert [r["name"] for r in doc["operands"]] == ["e31"]


def test_meter_runs_its_arms_on_the_layers_tensors(tmp_path, monkeypatch):
    """The meter's host side on CPU tensors: each form's bytes, the three arms on
    rank 0, the records written (the kernel itself is a stand-in here)."""
    import sys

    import torch.distributed as dist

    monkeypatch.setenv("CDK_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(
        torch, "tpu", types.SimpleNamespace(synchronize=lambda: None), raising=False
    )
    monkeypatch.setattr(dist, "barrier", lambda group=None: None)
    ps = types.ModuleType("vllm.distributed.parallel_state")
    ps.get_world_group = lambda: types.SimpleNamespace(cpu_group=None)
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", ps)
    calls = []

    def fake_op(form, copies):
        def run(x):
            calls.append((form, copies))
            return torch.full((1, 128), copies, dtype=torch.int32)

        return run

    monkeypatch.setattr(MP, "_meter_op", fake_op)
    monkeypatch.setattr(MP.envs, "TPU_MK_CUT_METER_LAYER", 40, raising=False)
    roles, xs = [], []
    for li in range(39, 80):
        roles += [(f"w13:{li}", "expert", f"({li}, 'w13')", None, None)]
        roles += [(f"w2:{li}", "expert", f"({li}, 'w2')", None, None)]
        xs += [torch.zeros((2, 6144, 256), dtype=torch.float8_e4m3fn)]
        xs += [torch.zeros((2, 128, 6144), dtype=torch.float8_e4m3fn)]
    me = types.SimpleNamespace(roles=roles)
    recs = MP.CutOp._meter(me, xs, reps=2)
    assert [(r["form"], r["arm"]) for r in recs] == [
        ("whole", "all"),
        ("whole", "chip0"),
        ("whole", "rank0"),
        ("window", "all"),
        ("window", "chip0"),
        ("window", "rank0"),
    ]
    assert recs[0]["copies"] == [8192, 32768] and recs[3]["copies"] == [65536, 262144]
    assert recs[0]["bytes_a_copy"] == 1572864 and recs[3]["bytes_a_copy"] == 32768
    assert recs[0]["layers"] == [[41, 42], [43, 44]] and recs[2]["layers"] == [
        [49, 50],
        [51, 52],
    ]
    assert all(r["GBps_each"][0] > 0 for r in recs)
    assert len(json.loads((tmp_path / "mk-meter-r0.json").read_text())) == 6
