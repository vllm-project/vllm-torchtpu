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
"""TPU_MINIMAX_M3_SP_CMM ("ag"): the SP layer hands attention its
un-gathered e4m3 rows, qkv_proj gathers them inside the fused op, and the
step's output is bit for bit the unfused path's; the op's size routing and
gates."""

import types

import pytest
import torch

pytest.importorskip("torch_tpu")

from tests.models.minimax_m3 import test_sp_mode as base  # noqa: E402
from vllm_torchtpu import envs  # noqa: E402
from vllm_torchtpu.distributed import pallas_all_reduce  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import attention as attn_mod  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import model as mm  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import sp_cmm  # noqa: E402

jnp = pytest.importorskip("jax.numpy")


@pytest.fixture
def tp(monkeypatch):
    return base._install_tp(monkeypatch)


def _cmm_attn(tp, calls):
    """The stand-in attention, with ShardRows gathered the way the fused op
    does (e4m3 rows and scales in rank order) before its usual dequantize."""
    orig = base._Attn.__call__

    def call(self, positions, x, index_reuse=None, project=True):
        if isinstance(x, sp_cmm.ShardRows):
            if tp.rank == 0:
                calls.append(tuple(x.q.shape))
            x = (tp.all_gather(x.q, 0), tp.all_gather(x.scale, 0))
        return orig(self, positions, x, index_reuse, project)

    return call


def test_ag_matches_unfused_bitwise(tp, monkeypatch):
    base._set_env(monkeypatch, **base._TARGET)
    want, _ = base._forward(tp, monkeypatch, "full", aux=(0, 2, 4))
    calls: list = []
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_SP_CMM", "ag", raising=False)
    monkeypatch.setattr(sp_cmm, "ag_applies", lambda attn: True)
    monkeypatch.setattr(base._Attn, "__call__", _cmm_attn(tp, calls))
    got, _ = base._forward(tp, monkeypatch, "full", aux=(0, 2, 4))
    for g, w in zip(got, want):
        torch.testing.assert_close(g[0], w[0], rtol=0, atol=0)
        for ga, wa in zip(g[1], w[1]):
            torch.testing.assert_close(ga, wa, rtol=0, atol=0)
    # Layers 1-3 (layer 0's attention input is the full embedding).
    assert calls == [(base.T // base.TP, base.H)] * 3


def test_ag_applies_gates(monkeypatch):
    lin = types.SimpleNamespace(qkv_proj=types.SimpleNamespace(
        weight=torch.zeros((4, 4), dtype=torch.float8_e4m3fn)))
    monkeypatch.setattr(sp_cmm, "get_tp_group", lambda: types.SimpleNamespace(ranks=[0, 1]))
    monkeypatch.setattr(pallas_all_reduce, "ag_matmul_armed", lambda ranks: True)
    on = dict(TPU_MINIMAX_M3_SP_CMM="ag,rs", TPU_MINIMAX_M3_SP_E4M3_QKV=True,
              TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER=True)
    for key, value in on.items():
        monkeypatch.setattr(envs, key, value, raising=False)
    assert sp_cmm.ag_applies(lin)
    for key, off in (("TPU_MINIMAX_M3_SP_CMM", ""), ("TPU_MINIMAX_M3_SP_CMM", "rs"),
                     ("TPU_MINIMAX_M3_SP_E4M3_QKV", False),
                     ("TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER", False)):
        monkeypatch.setattr(envs, key, off, raising=False)
        assert not sp_cmm.ag_applies(lin), key
        monkeypatch.setattr(envs, key, on[key], raising=False)
    assert not sp_cmm.ag_applies(types.SimpleNamespace(
        qkv_proj=types.SimpleNamespace(weight=torch.zeros((4, 4)))))
    monkeypatch.setattr(pallas_all_reduce, "ag_matmul_armed", lambda ranks: False)
    assert not sp_cmm.ag_applies(lin)


def test_key_off_layer_never_builds_shard_rows(tp, monkeypatch):
    """CMM unset: ag_applies is consulted but false; the attention gets the
    gathered tuple exactly as before."""
    base._set_env(monkeypatch, **base._TARGET)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_SP_CMM", "", raising=False)
    monkeypatch.setattr(base._Attn, "qkv_proj", types.SimpleNamespace(
        weight=torch.zeros((1, 1), dtype=torch.float8_e4m3fn)), raising=False)
    _, models = base._forward(tp, monkeypatch, "full")
    names = [c[0] for m in models for layer in m.layers[1:] for c in layer.self_attn.calls]
    assert names and set(names) == {"tuple"}


def test_attention_qkv_routes_shard_rows(monkeypatch):
    seen = []
    monkeypatch.setattr(sp_cmm, "ag_qkv", lambda proj, rows: seen.append((proj, rows)) or "out")
    attn = object.__new__(attn_mod.MiniMaxM3SparseAttention)
    torch.nn.Module.__init__(attn)
    attn.qkv_proj = torch.nn.Identity()
    rows = sp_cmm.ShardRows(torch.zeros((2, 4)), torch.ones((2, 1)))
    assert attn._qkv(rows) == "out"
    assert seen and seen[0][1] is rows


@pytest.mark.parametrize(
    "rows,min_rows,n,want",
    [(1024, 4096, 1280, "fused"), (512, 4096, 1280, "fused"), (256, 4096, 1280, "ref"),
     (1024, 0, 1280, "fused"), (1000, 0, 1280, "ref"), (1024, 4096, 1000, "ref")],
)
def test_op_size_routing(monkeypatch, rows, min_rows, n, want):
    """The op's body: the fused call from the minimum (shard tiled), else
    XLA's gather + dot; the scales are gathered either way."""
    calls = []
    agm = pallas_all_reduce.agm
    monkeypatch.setattr(agm, "ag_matmul", lambda *a, **k: calls.append("fused") or a[0])
    monkeypatch.setattr(agm, "ag_matmul_ref", lambda *a, **k: calls.append("ref") or a[0])
    monkeypatch.setattr(pallas_all_reduce.lax, "all_gather", lambda x, *a, **k: x)
    body = pallas_all_reduce._agmm_body("x", min_rows, object())
    body(jnp.zeros((rows, 6144), jnp.float8_e4m3fn), jnp.zeros((rows, 1), jnp.float32),
         jnp.zeros((6144, n), jnp.float8_e4m3fn), jnp.zeros((n,), jnp.float32),
         jnp.zeros((1, 1), jnp.int32))
    assert calls == [want]


def test_ag_matmul_gate(monkeypatch):
    rank = torch.zeros((1, 1), dtype=torch.int32)
    q = torch.zeros((4, 8))
    monkeypatch.setattr(pallas_all_reduce, "_ARMED", None)
    assert pallas_all_reduce.ag_matmul([0, 1], q, q, q, q) is None
    armed = pallas_all_reduce._Armed(ranks=(0, 1), op=None, rank=rank, rank_ordered=True)
    monkeypatch.setattr(pallas_all_reduce, "_ARMED", armed)
    assert pallas_all_reduce.ag_matmul([0, 1], q, q, q, q) is None
    armed = pallas_all_reduce._Armed(ranks=(0, 1), op=None, rank=rank, rank_ordered=True,
                                     agmm_op=lambda *a: "y")
    monkeypatch.setattr(pallas_all_reduce, "_ARMED", armed)
    assert pallas_all_reduce.ag_matmul([0, 1], q, q, q, q) == "y"
    assert pallas_all_reduce.ag_matmul([0, 2], q, q, q, q) is None


def test_env_default_off():
    assert envs.TPU_MINIMAX_M3_SP_CMM == ""
    assert envs.TPU_MINIMAX_M3_SP_CMM_MIN_TOKENS == 4096
