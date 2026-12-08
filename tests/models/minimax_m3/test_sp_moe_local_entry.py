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
"""TPU_MINIMAX_M3_SP_MOE_LOCAL_ENTRY (moe_local_entry.py), on CPU.

The TP ranks run as threads (test_sp_mode's harness). Each rank's MoE is the
real MiniMaxM3MoE with its real shared expert (MXFP8 e4m3 linears, per-rank
power-of-two scales) over a stand-in routed-experts quant method that routes
with the real moe_routing.route and returns the rank's partial of a small
top-k expert mixture. The layer's SP FFN (`_ffn_sp`) must give the flag-off
result within e4m3/bf16 rounding, with the local top-k equal to the top-k of
the gathered rows."""

import types

import pytest
import torch
from torch import nn

pytest.importorskip("torch_tpu")

from tests.models.minimax_m3 import test_sp_mode as base  # noqa: E402
from vllm_torchtpu import envs  # noqa: E402
from vllm_torchtpu.layers.adapter import moe_routing  # noqa: E402
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import model as mm  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import moe as moe_mod  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import (  # noqa: E402
    moe_local_entry,
    quant,
    sp_o_proj,
)
from vllm_torchtpu.models.minimax_m3.moe import MiniMaxM3MLP, MiniMaxM3MoE  # noqa: E402

TP, T, H = base.TP, base.T, base.H
I_SH = 32  # shared expert intermediate per rank
E, TOPK, I_EX = 8, 2, 16
E4M3 = torch.float8_e4m3fn
KEY = "TPU_MINIMAX_M3_SP_MOE_LOCAL_ENTRY"


def _pow2_scales(n, seed):
    exps = torch.randint(-7, -3, (n,), generator=base._gen(*seed))
    return (2.0 ** exps.float()).to(torch.bfloat16)


class _Lin(nn.Module):
    """An MXFP8 e4m3 linear after loading: weight [K, N] e4m3 (flipped),
    per-channel power-of-two scale [N]."""

    def __init__(self, k, n, seed):
        super().__init__()
        self.weight = nn.Parameter(
            base._randn((k, n), seed, 1.0).to(E4M3), requires_grad=False
        )
        self.weight_scale = nn.Parameter(_pow2_scales(n, seed), requires_grad=False)
        self.quant_method = quant.MiniMaxM3Mxfp8LinearMethod(True)
        setattr(self, WEIGHT_FLIPPED_ATTR, True)

    def forward(self, x):
        return self.quant_method.apply(self, x), None


def _act(gu):
    i = gu.shape[-1] // 2
    return (torch.nn.functional.silu(gu[..., :i].float()) * gu[..., i:].float()).to(
        gu.dtype
    )


def _shared(rank):
    mlp = object.__new__(MiniMaxM3MLP)
    nn.Module.__init__(mlp)
    mlp.gate_up_proj = _Lin(H, 2 * I_SH, ("sh", rank, "gu"))
    mlp.down_proj = _Lin(I_SH, H, ("sh", rank, "dn"))
    mlp.act_fn = _act
    return mlp


class _QM:
    """Routed experts' quant method stand-in: the rank's partial of
    sum_k w_k tanh(x A_e) B_e over its top-k, routed by moe_routing.route."""

    def __init__(self, rank):
        self.a = base._randn((E, H, I_EX), ("ex", rank, "a"), H**-0.5)
        self.b = base._randn((E, I_EX, H), ("ex", rank, "b"), I_EX**-0.5)
        self.topk_calls: list = []
        self.plain_calls = 0

    def shared_in_combine_supported(self):
        return True

    def _routed(self, x, w, ids):
        xf = x.float()
        out = torch.zeros(x.shape[0], H)
        for k in range(ids.shape[1]):
            a, b = self.a[ids[:, k].long()], self.b[ids[:, k].long()]
            h = torch.tanh(torch.einsum("th,thi->ti", xf, a))
            out += w[:, k : k + 1].float() * torch.einsum("ti,tih->th", h, b)
        return out.to(torch.bfloat16)

    def apply_monolithic(self, layer, x, router_logits):
        self.plain_calls += 1
        w, ids = moe_routing.route(layer, x, router_logits)
        return self._routed(x, w, ids)

    def apply_monolithic_topk(self, layer, x, topk_weights, topk_ids):
        self.topk_calls.append((topk_weights, topk_ids))
        return self._routed(x, topk_weights, topk_ids)


class _Runner:
    """The MoE runner's SP-step result: shared + routed, unreduced."""

    def __init__(self, moe, rank):
        self.moe = moe
        self.moe_config = types.SimpleNamespace(skip_final_all_reduce=True)
        self.routed_scaling_factor = 1.0
        self.routed_experts = types.SimpleNamespace(
            moe_config=types.SimpleNamespace(experts_per_token=TOPK),
            custom_routing_function=None,
            renormalize=True,
            scoring_func="sigmoid",
            use_grouped_topk=False,
            e_score_correction_bias=base._randn((E,), ("bias",), 0.1),
            routed_scaling_factor=1.0,
            quant_method=_QM(rank),
        )

    def __call__(self, hidden_states, router_logits):
        routed = self.routed_experts
        shared = self.moe.shared_experts(hidden_states)
        return shared + routed.quant_method.apply_monolithic(
            routed, hidden_states, router_logits
        )


def _moe(rank):
    moe = object.__new__(MiniMaxM3MoE)
    nn.Module.__init__(moe)
    g = base._randn((H, E), ("router",), H**-0.5)
    moe.gate = lambda x: (x.float() @ g, None)
    moe.shared_experts = _shared(rank)
    moe.experts = _Runner(moe, rank)
    return moe


def _layer(rank, tp):
    layer = object.__new__(mm.MiniMaxM3DecoderLayer)
    nn.Module.__init__(layer)
    layer.is_moe_layer = True
    layer.tp_size = TP
    layer.block_sparse_moe = _moe(rank)
    layer.post_attention_layernorm = base._Norm((1, "post"))
    return layer


def _env(monkeypatch, value, **kw):
    base._set_env(
        monkeypatch,
        TPU_MINIMAX_M3_SP_MODE="full",
        TPU_MINIMAX_M3_SP_MIN_TOKENS=T,
        TPU_MINIMAX_M3_SP_FP8_GATHER=True,
        TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER=True,
        TPU_MINIMAX_M3_SP_E4M3_QKV=True,
    )
    for key, val in {
        KEY: value,
        "TPU_MINIMAX_M3_SP_E4M3_SHARED": True,
        "TPU_MINIMAX_M3_SHARED_IN_COMBINE": False,
        "TPU_MINIMAX_M3_SP_FFN_PIECES": 1,
        "TPU_MINIMAX_M3_FFN_AG_PIECES": 1,
        "TPU_MINIMAX_M3_SP_FFN_GATHER_PIECES": False,
        "TPU_MOE_TP_DENSE_FP4_MAX_TOKENS": 0,
        "TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS": 0,
        **kw,
    }.items():
        monkeypatch.setattr(envs, key, val, raising=False)


@pytest.fixture
def tp(monkeypatch):
    g = base._install_tp(monkeypatch)
    monkeypatch.setattr(moe_mod, "tensor_model_parallel_all_gather", g.all_gather)
    monkeypatch.setattr(
        sp_o_proj, "_all_gather_cpu", lambda t: torch.stack(g._exchange(t))
    )
    monkeypatch.setattr(
        moe_local_entry,
        "_gate_up_op",
        lambda *a: base._jax_call(moe_local_entry._gate_up_all, *a),
    )
    monkeypatch.setattr(
        moe_local_entry,
        "_down_op",
        lambda *a: base._jax_call(moe_local_entry._down_all, *a),
    )
    return g


def _prepare(layer):
    sh = layer.block_sparse_moe.shared_experts
    moe_local_entry.mark(sh)
    for lin in (sh.gate_up_proj, sh.down_proj):
        if getattr(lin, moe_local_entry.PREPARE_ATTR, False):
            moe_local_entry.prepare(lin)


def _run_ffn(tp, monkeypatch, value, **kw):
    """Every rank's (shard, update) of the SP FFN for flag value ``value``,
    and the layers."""
    _env(monkeypatch, value, **kw)
    x = base._input()
    upd = base._randn((T, H), ("upd",), 0.5).to(torch.bfloat16)
    layers = [None] * TP

    def run(r):
        layers[r] = _layer(r, tp)
        _prepare(layers[r])
        rows = T // TP
        shard = x[r * rows : (r + 1) * rows].clone()
        u = upd[r * rows : (r + 1) * rows].clone()
        return mm.MiniMaxM3DecoderLayer._ffn_sp(layers[r], shard, u)

    return tp.run(run), layers


def _cat(outs, i):
    return torch.cat([o[i] for o in outs])


# ------------------------------------------------------------------ (d) parsing
def test_parts_parsing(monkeypatch):
    cases = {
        "off": set(),
        "0": set(),
        "1": {"router", "shared"},
        "all": {"router", "shared"},
        "router": {"router"},
        "shared": {"shared"},
    }
    for value, want in cases.items():
        monkeypatch.setenv(KEY, value)
        parsed = envs.environment_variables[KEY]()
        assert parsed == value
        _env(monkeypatch, parsed)
        assert moe_local_entry.parts() == want
    monkeypatch.delenv(KEY, raising=False)
    assert envs.environment_variables[KEY]() == "off"
    monkeypatch.setenv(KEY, "bogus")
    with pytest.raises(ValueError):
        envs.environment_variables[KEY]()
    # Paths that read the shared expert's vLLM layout keep it TP-sharded.
    _env(monkeypatch, "all", TPU_MOE_TP_DENSE_FP4_MAX_TOKENS=24)
    assert moe_local_entry.parts() == {"router"}
    _env(monkeypatch, "shared", TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS=16)
    assert moe_local_entry.parts() == set()


def test_local_entry_gates(tp, monkeypatch):
    tp.local.rank = 0
    _env(monkeypatch, "all")
    moe = _moe(0)
    # Shared weights not replicated: router only.
    assert moe.local_entry_parts() == {"router"}
    moe.experts.moe_config.skip_final_all_reduce = False
    assert moe.local_entry_parts() == set()
    moe.experts.moe_config.skip_final_all_reduce = True
    moe.experts.routed_scaling_factor = 2.0
    assert moe.local_entry_parts() == set()
    moe.experts.routed_scaling_factor = 1.0
    moe.experts.routed_experts.quant_method = types.SimpleNamespace(
        shared_in_combine_supported=lambda: True
    )
    assert moe.local_entry_parts() == set()
    _env(monkeypatch, "off")
    assert _moe(0).local_entry_parts() == set()


# ------------------------------------------------------------- (a) flag off
def test_flag_off_unchanged(tp, monkeypatch):
    """Flag off: no local work, no replicated weights, and the SP FFN equals
    the plain _norm_gather + MoE forward + reduce-scatter bit for bit."""
    calls = []
    orig = MiniMaxM3MoE.forward_local_entry
    monkeypatch.setattr(
        MiniMaxM3MoE,
        "forward_local_entry",
        lambda *a, **k: calls.append(1) or orig(*a, **k),
    )
    outs, layers = _run_ffn(tp, monkeypatch, "off")
    assert not calls
    for layer in layers:
        sh = layer.block_sparse_moe.shared_experts
        assert sh.gate_up_proj.weight.dim() == 2 and sh.down_proj.weight.dim() == 2
        assert not hasattr(sh.gate_up_proj, moe_local_entry.PREPARE_ATTR)
        assert (
            layer.block_sparse_moe.experts.routed_experts.quant_method.plain_calls == 1
        )
    x = base._input()
    upd = base._randn((T, H), ("upd",), 0.5).to(torch.bfloat16)

    def ref(r):
        layer = _layer(r, tp)
        rows = T // TP
        shard = x[r * rows : (r + 1) * rows] + upd[r * rows : (r + 1) * rows]
        normed = layer.post_attention_layernorm(shard)
        q, s = mm._gather_rows_e4m3(*mm._quantize_rows(normed))
        return shard, tp.reduce_scatter(layer.block_sparse_moe((q, s)))

    want = tp.run(ref)
    for i in (0, 1):
        torch.testing.assert_close(_cat(outs, i), _cat(want, i), rtol=0, atol=0)


def test_prepared_linear_plain_path_bitwise(tp, monkeypatch):
    """A replicated shared linear keeps every non-SP path bit for bit: block 0
    is the rank's own weight and scale."""
    _env(monkeypatch, "all")
    x = base._input()
    q, s = mm._quantize_rows(x)

    def run(r):
        sh = _shared(r)
        before = [lin(x)[0] for lin in (sh.gate_up_proj,)]
        before.append(
            sh.gate_up_proj.quant_method.apply_e4m3_rows(sh.gate_up_proj, q, s)
        )
        act = _act(before[0])
        before.append(sh.down_proj(act)[0])
        w0 = sh.down_proj.weight.clone()
        moe_local_entry.mark(sh)
        for lin in (sh.gate_up_proj, sh.down_proj):
            moe_local_entry.prepare(lin)
        assert moe_local_entry.prepared(sh)
        assert sh.down_proj.weight.shape == (TP, I_SH, H)
        assert torch.equal(
            sh.down_proj.weight[0].view(torch.uint8), w0.view(torch.uint8)
        )
        after = [sh.gate_up_proj(x)[0]]
        after.append(
            sh.gate_up_proj.quant_method.apply_e4m3_rows(sh.gate_up_proj, q, s)
        )
        after.append(sh.down_proj(act)[0])
        for a, b in zip(after, before):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        return sh

    shs = tp.run(run)
    # Block j of rank r is rank (r + j)'s shard.
    for r in range(TP):
        for j in range(TP):
            torch.testing.assert_close(
                shs[r].down_proj.weight_scale[j],
                _shared((r + j) % TP).down_proj.weight_scale,
            )


# --------------------------------------------- (c) replicated shared expert
def test_shared_local_matches_tp_sum(tp, monkeypatch):
    """The shared expert on a rank's own rows from the replicated weights
    equals the sum over ranks of the TP shards' partials (their gate_up on
    the e4m3 rows, act, down) within bf16 rounding of the partials."""
    _env(monkeypatch, "shared")
    x = base._input()
    q, s = mm._quantize_rows(x)

    def partial(r):
        sh = _shared(r)
        act = sh.activation((q, s))
        return sh.down_proj(act)[0].float()

    want = sum(tp.run(partial))

    def run(r):
        sh = _shared(r)
        moe_local_entry.mark(sh)
        for lin in (sh.gate_up_proj, sh.down_proj):
            moe_local_entry.prepare(lin)
        rows = T // TP
        return moe_local_entry.shared_local(
            sh, q[r * rows : (r + 1) * rows], s[r * rows : (r + 1) * rows]
        )

    got = torch.cat(tp.run(run))
    assert got.dtype == torch.float32
    assert base._rel(got, want) < 5e-3, base._rel(got, want)


# ----------------------------------------------- (b) local router / layer
def test_router_local_topk_and_output(tp, monkeypatch):
    """ "router": the gathered local top-k equals the top-k of the gathered
    rows (ids exactly, weights at f32 tolerance), and the SP FFN matches the
    flag-off result."""
    off, _ = _run_ffn(tp, monkeypatch, "off")
    on, layers = _run_ffn(tp, monkeypatch, "router")
    x = base._input()
    upd = base._randn((T, H), ("upd",), 0.5).to(torch.bfloat16)
    routed = layers[0].block_sparse_moe.experts.routed_experts
    qm = routed.quant_method
    assert qm.plain_calls == 0 and len(qm.topk_calls) == 1
    got_w, got_ids = qm.topk_calls[0]
    assert got_ids.shape == (T, TOPK)
    # Reference: route the gathered (dequantized e4m3) rows.
    normed = layers[0].post_attention_layernorm(x + upd)
    q, s = mm._quantize_rows(normed)
    hidden = (q.float() * s).to(torch.bfloat16)
    logits, _ = layers[0].block_sparse_moe.gate(hidden)
    want_w, want_ids = moe_routing.route(routed, hidden, logits)
    torch.testing.assert_close(got_ids, want_ids, rtol=0, atol=0)
    torch.testing.assert_close(got_w, want_w, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(_cat(on, 0), _cat(off, 0), rtol=0, atol=0)
    assert base._rel(_cat(on, 1), _cat(off, 1)) < 1e-2


@pytest.mark.parametrize("value", ["shared", "all", "1"])
def test_local_shared_layer_matches_off(tp, monkeypatch, value):
    """ "shared" / "all": the shared expert runs on the local rows from the
    replicated weights and is added after the reduce-scatter; the update
    matches the flag-off one within bf16 rounding."""
    off, _ = _run_ffn(tp, monkeypatch, "off")
    on, layers = _run_ffn(tp, monkeypatch, value)
    for layer in layers:
        assert moe_local_entry.prepared(layer.block_sparse_moe.shared_experts)
        qm = layer.block_sparse_moe.experts.routed_experts.quant_method
        if value == "shared":
            assert qm.plain_calls == 1 and not qm.topk_calls
        else:
            assert qm.plain_calls == 0 and len(qm.topk_calls) == 1
    torch.testing.assert_close(_cat(on, 0), _cat(off, 0), rtol=0, atol=0)
    rel = base._rel(_cat(on, 1), _cat(off, 1))
    assert 0 < rel < 1e-2, rel


def test_local_entry_dynamo(tp, monkeypatch):
    """The local-entry MoE traces under Dynamo (fullgraph) on one rank."""
    tp.local.rank = 0
    _env(monkeypatch, "all")
    single = base._TP(1)
    single.local.rank = 0
    monkeypatch.setattr(
        moe_mod, "tensor_model_parallel_all_gather", lambda t, dim=0: t.clone()
    )
    monkeypatch.setattr(sp_o_proj, "_all_gather_cpu", lambda t: torch.stack([t] * TP))

    def gate_up(q, rs, w, ws):
        acc = torch.einsum("tk,bkn->tbn", q.float(), w.float())
        return (acc * rs[:, :, None] * ws.float()[None]).to(torch.bfloat16)

    def down(act, w, ws):
        wb = (w.float() * ws.float()[:, None, :]).to(torch.bfloat16)
        return torch.einsum("tbi,bih->th", act.float(), wb.float())

    monkeypatch.setattr(moe_local_entry, "_gate_up_op", gate_up)
    monkeypatch.setattr(moe_local_entry, "_down_op", down)
    monkeypatch.setattr(
        quant,
        "_e4m3_matmul",
        lambda q, rs, w, ws: ((q.float() @ w.float()) * rs * ws.float()).to(
            torch.bfloat16
        ),
    )
    moe = _moe(0)
    sh = moe.shared_experts
    moe_local_entry.mark(sh)
    for lin in (sh.gate_up_proj, sh.down_proj):
        moe_local_entry.prepare(lin)
    q, s = mm._quantize_rows(base._input())
    parts = moe.local_entry_parts()
    assert parts == {"router", "shared"}
    want = moe.forward_local_entry((q, s), (q, s), parts)
    torch._dynamo.reset()
    got = torch.compile(
        lambda a, b: moe.forward_local_entry((a, b), (a, b), parts),
        backend="eager",
        fullgraph=True,
    )(q, s)
    torch.testing.assert_close(got[0], want[0])
    torch.testing.assert_close(got[1], want[1])
