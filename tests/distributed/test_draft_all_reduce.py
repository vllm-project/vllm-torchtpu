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
"""The draft model's all-reduces never take the int8 payload modes (qar, qdq,
RH i8 / i8rs) the target may use, and the target's all-reduce is unchanged:
per-size routing of both op bodies, the scope dispatch, and the DSpark
backbone forward under Dynamo (fullgraph)."""

import numpy as np
import pytest
import torch

par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")

HIDDEN, N = 6144, 8
# c48 / c64 curve env: RH i8 from 64 rows up to 512, qar from 320 rows.
RH_MIN, RH_MAX, QAR_MIN = 64, 512, 320
ROWS = [8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320, 384, 448, 512, 1024, 2048]


def _route(monkeypatch, body, rows):
    calls = []
    monkeypatch.setattr(par.kernel, "all_reduce",
                        lambda x, r, n, d=0: calls.append(("flat",)) or x)
    monkeypatch.setattr(par.hier_ar, "all_reduce",
                        lambda x, r, t, d, m: calls.append(("hier",)) or x)
    monkeypatch.setattr(par.qar, "all_reduce_v2",
                        lambda x, r, t: calls.append(("qar",)) or x)
    monkeypatch.setattr(par.rh_ar, "all_reduce",
                        lambda x, r, t, mode, parts: calls.append(("rh", mode)) or x)
    monkeypatch.setattr(par.lax, "psum", lambda x, a: calls.append(("psum",)) or x)
    monkeypatch.setattr(par, "_qdq", lambda x: calls.append(("qdq",)) or x)
    body(np.zeros((rows, HIDDEN), np.float32), None)
    return calls


def _bodies(rh_mode, qar_min=QAR_MIN, qdq_min=0):
    """(target body, draft body) as `arm` builds them for the curve env."""
    rh_tab, qar_tab = object(), (object() if qar_min else None)
    common = dict(direct_rows=8, rh_tab=rh_tab, rh_min_rows=RH_MIN, rh_max_rows=RH_MAX)
    target = par._body(N, 589824, "x", qdq_min_rows=qdq_min, qar_min_rows=qar_min,
                       qar_tab=qar_tab, rh_mode=rh_mode, **common)
    d_args = par.draft_op_args((None, 589824, 8, qdq_min, qar_min, None, rh_tab))
    assert d_args[3] == 0 and d_args[4] == 0
    draft = par._body(N, 589824, "x", qdq_min_rows=d_args[3], qar_min_rows=d_args[4],
                      qar_tab=None, rh_mode=par.draft_rh_mode(rh_mode), **common)
    return target, draft


@pytest.mark.parametrize("rh_mode", ["i8", "i8rs"])
@pytest.mark.parametrize("rows", ROWS)
def test_draft_never_takes_int8(monkeypatch, rh_mode, rows):
    _, draft = _bodies(rh_mode)
    calls = _route(monkeypatch, draft, rows)
    assert ("qar",) not in calls and ("qdq",) not in calls
    assert all(c[1] == "bf16" for c in calls if c[0] == "rh"), calls


def test_target_takes_int8_where_it_did(monkeypatch):
    """Positive control: the target body still routes the curve env's int8
    sizes (so the draft test above is not vacuous)."""
    target, _ = _bodies("i8")
    seen = {rows: _route(monkeypatch, target, rows) for rows in ROWS}
    assert any(c == ("rh", "i8") for cs in seen.values() for c in cs)
    assert seen[1024] == [("qar",)]
    assert seen[2048] == [("qar",)]


@pytest.mark.parametrize("rows", ROWS)
def test_target_routing_unchanged(monkeypatch, rows):
    """The target body from `_op_body` with no override routes each size as
    the env's RH mode did before the draft op existed."""
    monkeypatch.setattr(par.envs, "TPU_TP_PALLAS_ALL_REDUCE_RH_MODE", "i8", raising=False)
    target, _ = _bodies("i8")
    via_env = par._body(N, 589824, "x", direct_rows=8, qar_min_rows=QAR_MIN,
                        qar_tab=object(), rh_tab=object(), rh_min_rows=RH_MIN,
                        rh_max_rows=RH_MAX,
                        rh_mode=None or par.envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE)
    assert _route(monkeypatch, target, rows) == _route(monkeypatch, via_env, rows)


@pytest.mark.parametrize("rows", ROWS)
def test_f4_target_only(monkeypatch, rows):
    """TPU_TP_PALLAS_ALL_REDUCE_RH_F4_MIN_ROWS=256: the target op ("i8f4")
    takes mode e2m1 on the RH buckets of >= 256 rows that e2m1 tiles, i8 on
    the other RH buckets, the same non-RH routing; the draft op (built from
    the env's i8) never takes e2m1 or i8."""
    monkeypatch.setattr(par.envs, "TPU_TP_PALLAS_ALL_REDUCE_RH_F4_MIN_ROWS", 256,
                        raising=False)
    f4_target, draft = _bodies("i8f4")
    i8_target, _ = _bodies("i8")
    got = _route(monkeypatch, f4_target, rows)
    want = _route(monkeypatch, i8_target, rows)
    if rows >= 256 and par.rh_ar.f4_supported(rows) and ("rh", "i8") in want:
        assert got == [("rh", "e2m1") if c == ("rh", "i8") else c for c in want], got
    else:
        assert got == want, (got, want)
    d = _route(monkeypatch, draft, rows)
    assert all(c[1] == "bf16" for c in d if c[0] == "rh"), d


def test_f4_takes_the_decode_buckets(monkeypatch):
    """Positive control: e2m1 at 256 / 384 / 512 rows (the c48 / c64 decode
    buckets), i8 at 320 / 448 (not multiples of 128)."""
    monkeypatch.setattr(par.envs, "TPU_TP_PALLAS_ALL_REDUCE_RH_F4_MIN_ROWS", 256,
                        raising=False)
    target, _ = _bodies("i8f4")
    for rows, mode in ((256, "e2m1"), (384, "e2m1"), (512, "e2m1"), (320, "i8"),
                       (448, "i8"), (192, "i8")):
        assert ("rh", mode) in _route(monkeypatch, target, rows), rows


@pytest.mark.parametrize("rows", ROWS)
def test_i4_codec_precedence(monkeypatch, rows):
    """The c48 / c64 arm env (RH_F4_MIN_ROWS=256, CODEC=i4): the target op
    sends RH buckets of >= 256 rows that tile (256 / 384 / 512) to i4 and every
    other RH bucket (64..192, 320, 448) to i8; the draft op stays bf16."""
    monkeypatch.setattr(par.envs, "TPU_TP_PALLAS_ALL_REDUCE_RH_F4_MIN_ROWS", 256,
                        raising=False)
    monkeypatch.setattr(par.envs, "TPU_TP_PALLAS_ALL_REDUCE_RH_F4_CODEC", "i4",
                        raising=False)
    target, draft = _bodies("i8f4")
    rh = [c for c in _route(monkeypatch, target, rows) if c[0] == "rh"]
    if RH_MIN <= rows <= RH_MAX:
        want = "i4" if rows in (256, 384, 512) else "i8"
        assert rh == [("rh", want)], (rows, rh)
    else:
        assert rh == [], (rows, rh)
    d = _route(monkeypatch, draft, rows)
    assert all(c[1] == "bf16" for c in d if c[0] == "rh"), d


@pytest.mark.parametrize("rows,ok", [(0, True), (128, False), (255, False), (256, True), (384, True)])
def test_f4_row_floor(monkeypatch, rows, ok):
    """TPU_TP_PALLAS_ALL_REDUCE_RH_F4_MIN_ROWS below 256 is refused (the
    accuracy probe only passed at >= 256 rows)."""
    monkeypatch.setattr(par.envs, "TPU_TP_PALLAS_ALL_REDUCE_RH_F4_MIN_ROWS", rows,
                        raising=False)
    if ok:
        assert par.rh_f4_min_rows() == rows
        _bodies("i8f4")
    else:
        with pytest.raises(ValueError, match=">= 256"):
            _bodies("i8f4")


def test_quantized_detection():
    tab = object()
    assert par.target_ar_quantized((None, 0, 0, 0, 320, None, tab), "bf16")
    assert par.target_ar_quantized((None, 0, 0, 1024, 0, None, None), "bf16")
    assert par.target_ar_quantized((None, 0, 0, 0, 0, None, tab), "i8")
    assert not par.target_ar_quantized((None, 0, 0, 0, 0, None, None), "i8")  # RH off
    assert not par.target_ar_quantized((None, 0, 0, 0, 0, None, tab), "bf16")
    assert par.draft_rh_mode("i8") == "bf16" and par.draft_rh_mode("i8rs") == "bf16"
    assert par.draft_rh_mode("f32") == "f32" and par.draft_rh_mode("bf16") == "bf16"
    assert par.draft_rh_mode("e2m1") == "bf16" and par.draft_rh_mode("i8f4") == "bf16"


@pytest.fixture
def armed(monkeypatch):
    rec = []
    target = lambda x, r: rec.append("target") or x * 2  # noqa: E731
    draft = lambda x, r: rec.append("draft") or x * 3  # noqa: E731
    a = par._Armed(ranks=(0, 1), op=target, rank=torch.zeros(1, 1, dtype=torch.int32),
                   draft_op=draft)
    monkeypatch.setattr(par, "_ARMED", a)
    monkeypatch.setattr(par, "_DRAFT_SCOPE", False)
    return rec


def test_scope_dispatch(armed):
    x = torch.ones(8, 4, dtype=torch.bfloat16)
    assert torch.equal(par.all_reduce((0, 1), x), x * 2)
    prev = par.enter_draft_scope()
    assert torch.equal(par.all_reduce((0, 1), x), x * 3)
    inner = par.enter_draft_scope()
    par.exit_draft_scope(inner)
    assert torch.equal(par.all_reduce((0, 1), x), x * 3)  # nested exit keeps the scope
    par.exit_draft_scope(prev)
    assert torch.equal(par.all_reduce((0, 1), x), x * 2)
    assert armed == ["target", "draft", "draft", "target"]


def test_dspark_forward_scope_under_dynamo(armed, monkeypatch):
    """MiniMaxM3DSparkModel.forward (the real wrapper) compiled fullgraph:
    its all-reduces take the draft op, a target program compiled beside it
    keeps the target op, and the scope is restored after each call."""
    dspark = pytest.importorskip("vllm_torchtpu.models.minimax_m3.dspark")
    base = dspark.MiniMaxM3DSparkModel.__mro__[1]

    def backbone(self, input_ids, positions):
        return par.all_reduce((0, 1), input_ids)

    monkeypatch.setattr(base, "forward", backbone)
    model = dspark.MiniMaxM3DSparkModel.__new__(dspark.MiniMaxM3DSparkModel)
    torch.nn.Module.__init__(model)
    # vLLM's support_torch_compile wrapper state, as __init__ leaves it when
    # the draft runs inside the proposer's own compiled programs.
    model.do_not_compile = True

    @torch.compile(backend="eager", fullgraph=True, dynamic=False)
    def draft_prog(x):
        return model(input_ids=x, positions=None)

    @torch.compile(backend="eager", fullgraph=True, dynamic=False)
    def target_prog(x):
        return par.all_reduce((0, 1), x)

    x = torch.ones(8, 4, dtype=torch.bfloat16)
    for _ in range(2):
        assert torch.equal(draft_prog(x), x * 3)
        assert par._DRAFT_SCOPE is False
        assert torch.equal(target_prog(x), x * 2)
    assert "target" in armed and "draft" in armed


def test_dspark_forward_restores_scope_on_error(armed, monkeypatch):
    dspark = pytest.importorskip("vllm_torchtpu.models.minimax_m3.dspark")
    base = dspark.MiniMaxM3DSparkModel.__mro__[1]

    def boom(self, *a, **k):
        raise RuntimeError("warmup failure")

    monkeypatch.setattr(base, "forward", boom)
    model = dspark.MiniMaxM3DSparkModel.__new__(dspark.MiniMaxM3DSparkModel)
    torch.nn.Module.__init__(model)
    # vLLM's support_torch_compile wrapper state, as __init__ leaves it when
    # the draft runs inside the proposer's own compiled programs.
    model.do_not_compile = True
    with pytest.raises(RuntimeError):
        model(input_ids=None, positions=None)
    assert par._DRAFT_SCOPE is False
