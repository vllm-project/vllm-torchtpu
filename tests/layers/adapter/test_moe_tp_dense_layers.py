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
"""TPU_MOE_TP_DENSE_FP4_LAYERS: the TP-dense copy, and so Kernel A, on a layer range only.

- The knob parses "<start>:<end>" (end exclusive) and rejects anything else.
- prepare() + finalize() over a MiniMax-M3-shaped backbone (dense layers 0..2, MoE 3..59) build the copy for
  exactly the layers in the range; the copy bytes are N x one layer's bytes, and one layer's bytes at the served
  shapes (E=128, H=6144, I=3072, ep=8) are 481,296,384 (the "[moe-tp-dense] bytes/layer" of the c16 twin boot).
- Kernel A (mega_moe.arm) then arms exactly the layers with a copy, qkvn folds the next qkv on all but the range's
  last layer, and the decoder loop sends every layer outside the range down the served path with the same
  inputs and outputs, bitwise, as a run with Kernel A off.
"""

import importlib
import types

import pytest
import torch

jax = pytest.importorskip("jax")

from vllm_torchtpu.layers.adapter import moe_redundant  # noqa: E402
from vllm_torchtpu.layers.adapter import moe_tp_dense  # noqa: E402

N_LAYERS, FIRST_MOE = 60, 3
EP = 8


@pytest.fixture
def tpd(monkeypatch):
    """moe_tp_dense re-read with the env the test sets; restored afterwards."""

    def load(layers: str, max_tokens: int = 24):
        monkeypatch.setenv("TPU_MOE_TP_DENSE_FP4_MAX_TOKENS", str(max_tokens))
        if layers is None:
            monkeypatch.delenv("TPU_MOE_TP_DENSE_FP4_LAYERS", raising=False)
        else:
            monkeypatch.setenv("TPU_MOE_TP_DENSE_FP4_LAYERS", layers)
        return importlib.reload(moe_tp_dense)

    yield load
    monkeypatch.undo()
    importlib.reload(moe_tp_dense)


# --------------------------------------------------------------------------- (a) parse + select


@pytest.mark.parametrize("spec,want", [("", None), ("3:26", (3, 26)), (" 37:60 ", (37, 60)), ("0:1", (0, 1))])
def test_parse_layers(spec, want):
    assert moe_tp_dense.parse_layers(spec) == want


@pytest.mark.parametrize("spec", ["26:3", "5:5", "3-26", "3:", ":26", "a:b", "3:26:2", "-1:4"])
def test_parse_layers_rejects(spec):
    with pytest.raises(ValueError, match="TPU_MOE_TP_DENSE_FP4_LAYERS"):
        moe_tp_dense.parse_layers(spec)


def test_bad_env_fails_at_import(tpd):
    with pytest.raises(ValueError):
        tpd("26:3")


class _Routed(torch.nn.Module):
    """The parts of a backbone FusedMoE layer prepare / finalize read (small shapes)."""

    E, H, I = 4, 256, EP * 128

    def __init__(self, idx: int, prefix: str = "model"):
        super().__init__()
        self.layer_name = f"{prefix}.layers.{idx}.block_sparse_moe.experts"
        self.global_num_experts = self.E
        self.w13_weight = torch.nn.Parameter(torch.zeros(1, dtype=torch.uint8), requires_grad=False)
        self.moe_config = types.SimpleNamespace(experts_per_token=2)


def _per_layer_bytes(E, H, I, ep):
    """Bytes of one layer's packed copy (w, s), from the real requant + pack programs' output shapes."""
    import jax.numpy as jnp

    from vllm_torchtpu.layers.core.fused_moe_gmm import requant_unpack_kmajor

    i_s = I // ep
    sds = jax.ShapeDtypeStruct
    w13, s13 = jax.eval_shape(lambda w, s: requant_unpack_kmajor(w, s, block=128),
                              sds((E, 2 * i_s, H // 2), jnp.uint8), sds((E, 2 * i_s, H // 16), jnp.float32))
    w2, s2 = jax.eval_shape(lambda w, s: requant_unpack_kmajor(w, s, block=128),
                            sds((E, H, i_s // 2), jnp.uint8), sds((E, H, i_s // 16), jnp.float32))
    w, s = jax.eval_shape(moe_tp_dense._pack_jax, w13, s13, w2, s2)

    def nbytes(a):
        bits = 4 if a.dtype.name.startswith("float4") else 8 * a.dtype.itemsize
        n = 1
        for d in a.shape:
            n *= d
        return n * bits // 8

    return nbytes(w) + nbytes(s), (w, s)


def test_per_layer_bytes_at_served_shapes():
    nbytes, _ = _per_layer_bytes(128, 6144, 3072, EP)
    assert nbytes == 481_296_384  # j-2c46c7ba boot log, bytes/layer
    assert 23 * nbytes / 2**30 == pytest.approx(10.31, abs=0.01)


def _build(tpd_mod, monkeypatch, prefix="model"):
    """prepare + finalize over layers 0..59 (MoE from 3) on one rank of EP 8; returns {idx: routed}."""
    monkeypatch.setattr(moe_redundant, "_layer_ep", lambda layer: (True, EP, 0))
    monkeypatch.setattr(moe_redundant, "_model_tag", lambda: "backbone")
    monkeypatch.setattr(moe_redundant, "_widen_ep_weight_filter", lambda: None)
    monkeypatch.setattr(moe_redundant, "_dummy_weights", lambda: True)
    from vllm_torchtpu.layers.adapter import fused_moe

    monkeypatch.setattr(fused_moe, "requant_load_kmajor_fp4", lambda w, s, block: (w, s))
    _, (ws, ss) = _per_layer_bytes(_Routed.E, _Routed.H, _Routed.I, EP)

    def pack(w13, s13, w2, s2):
        def like(a):
            bits = 4 if a.dtype.name.startswith("float4") else 8 * a.dtype.itemsize
            n = 1
            for d in a.shape:
                n *= d
            return torch.zeros(n * bits // 8, dtype=torch.uint8)

        return like(ws), like(ss)

    monkeypatch.setattr(tpd_mod, "_pack_op", lambda: pack)
    layers = {}
    for idx in range(FIRST_MOE, N_LAYERS):
        r = _Routed(idx, prefix)
        tpd_mod.prepare(r, r.H, r.I)
        tpd_mod.finalize(r, torch.zeros(1, r.H // 128), "silu")
        layers[idx] = r
    return layers


@pytest.mark.parametrize("spec,want", [("3:26", range(3, 26)), ("37:60", range(37, 60)), ("10:11", [10]),
                                       ("0:5", range(3, 5)), (None, range(3, 60))])
def test_copy_only_on_listed_layers(tpd, monkeypatch, spec, want):
    mod = tpd(spec)
    layers = _build(mod, monkeypatch)
    built = sorted(i for i, r in layers.items() if mod.active(r))
    assert built == list(want)
    per, _ = _per_layer_bytes(_Routed.E, _Routed.H, _Routed.I, EP)
    assert mod._STATS["layers"] == len(built)
    assert mod._STATS["bytes"] == len(built) * per
    for i, r in layers.items():
        if i not in want:
            assert not hasattr(r, "_tpd_w") and not hasattr(r, "_tpd_s") and r.__dict__.get("_tpd") is None


def test_range_off_copies_every_layer_like_before(tpd, monkeypatch):
    """Unset knob: the default (every EP backbone layer), the pre-knob behaviour."""
    mod = tpd(None)
    assert mod.LAYERS is None
    layers = _build(mod, monkeypatch)
    assert all(mod.active(r) for r in layers.values())


def test_unnamed_layer_outside_any_range(tpd, monkeypatch):
    mod = tpd("3:26")
    r = _Routed(5)
    r.layer_name = "experts"
    assert mod.layer_index(r) is None and not mod.in_layer_range(r)
    assert mod.layer_index(_Routed(17)) == 17


# --------------------------------------------------------------------------- (b) arm + decoder loop

H, NQ = 1024, 384


class _FakeDecoder(torch.nn.Module):
    """Stands in for MiniMaxM3DecoderLayer: the attributes mega_moe._refusal / _qkvn_refusal read, and a forward
    that takes Kernel A exactly when mega_moe.applies says so (qkvn: returns the next layer's qkv)."""

    def __init__(self, idx: int, routed, gemma_norm):
        super().__init__()
        g = torch.Generator().manual_seed(idx)
        self.idx = idx
        self.is_moe_layer = routed is not None
        # A GemmaRMSNorm without its CustomOp init (that needs a vLLM config, which wants a TPU device).
        self.input_layernorm = gemma_norm.__new__(gemma_norm)
        torch.nn.Module.__init__(self.input_layernorm)
        self.input_layernorm.weight = torch.nn.Parameter(torch.zeros(H), requires_grad=False)
        self.input_layernorm.variance_epsilon = 1e-6
        self.self_attn = torch.nn.Module()
        self.self_attn.qkv_proj = torch.nn.Module()
        self.self_attn.qkv_proj.weight = torch.nn.Parameter(
            torch.zeros(H, NQ, dtype=torch.float8_e4m3fn), requires_grad=False)
        self.self_attn.qkv_proj.weight_scale = torch.nn.Parameter(torch.ones(NQ), requires_grad=False)
        self.self_attn.qkv_proj.bias = None
        self.q = torch.randn(H, NQ, generator=g) / 16
        self.m = torch.randn(NQ, H, generator=g) / 16
        self.post_attention_layernorm = torch.nn.Module()
        self.post_attention_layernorm.weight = torch.nn.Parameter(torch.ones(H), requires_grad=False)
        self.post_attention_layernorm.variance_epsilon = 1e-6
        if routed is not None:
            moe = torch.nn.Module()
            moe.gate = torch.nn.Module()
            moe.gate.weight = torch.nn.Parameter(torch.zeros(4, H), requires_grad=False)
            moe.e_score_correction_bias = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
            moe.shared_experts = torch.nn.Module()
            for name in ("gate_up_proj", "down_proj"):
                lin = torch.nn.Module()
                lin.weight = torch.nn.Parameter(torch.zeros(H, H, dtype=torch.float8_e4m3fn), requires_grad=False)
                lin.weight_scale = torch.nn.Parameter(torch.ones(H), requires_grad=False)
                lin.bias = None
                setattr(moe.shared_experts, name, lin)
            routed.top_k = 2
            routed.routed_scaling_factor = 1.0
            routed.scoring_func = "sigmoid"
            routed.renormalize = True
            routed.use_grouped_topk = False
            routed.custom_routing_function = None
            moe.experts = torch.nn.Module()
            moe.experts.routed_experts = routed
            moe.experts.routed_scaling_factor = 1.0
            moe.experts.moe_config = routed.moe_config
            self.block_sparse_moe = moe
        self.calls = []

    def _qkv(self, stream):
        return stream @ self.q

    def forward(self, positions, hidden_states, residual, qkv_in=False, **kw):
        from vllm_torchtpu.models.minimax_m3 import mega_moe

        t = hidden_states.shape[0]
        ka = mega_moe.applies(self, t)
        self.calls.append(("qkv_in" if qkv_in else ("kernel_a" if ka else "served"),
                           hidden_states.clone(), None if residual is None else residual.clone()))
        if qkv_in:
            qkv, stream = hidden_states, residual
        else:
            stream = hidden_states if residual is None else hidden_states + residual
            qkv = self._qkv(stream)
        out = torch.tanh(qkv @ self.m)
        nxt = self.__dict__.get(mega_moe.NEXT_ATTR)
        if ka and nxt is not None:  # qkvn: (next layer's qkv, residual stream after this layer)
            new_stream = out + stream
            return nxt._qkv(new_stream), new_stream
        return out, stream


def _model(tpd_mod, monkeypatch, spec):
    """A 60-layer stand-in model with the copy on `spec` and Kernel A armed through the real mega_moe.arm."""
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed import pallas_all_reduce
    from vllm_torchtpu.layers.adapter import moe_routing
    from vllm_torchtpu.models.minimax_m3 import mega_moe
    from vllm_torchtpu.models.minimax_m3 import model as mm

    routed = _build(tpd_mod, monkeypatch)
    monkeypatch.setattr(mm, "MiniMaxM3DecoderLayer", _FakeDecoder)
    layers = torch.nn.ModuleList(
        [_FakeDecoder(i, routed.get(i), GemmaRMSNorm) for i in range(N_LAYERS)])
    monkeypatch.setattr(mega_moe, "MAX_TOKENS", 32)
    monkeypatch.setattr(mega_moe, "options", lambda: ("gate_bf16", "qkvn"))
    monkeypatch.setattr(mega_moe, "_build_op", lambda mesh, n, statics, hier=None, qkvn=None: ("op", qkvn))
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_SP_E4M3_SHARED", False, raising=False)
    monkeypatch.setattr(envs, "TPU_MOE_TOPK_WEIGHTS_FLOAT32", False, raising=False)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_FP8_W8A8_MAX_ROWS", 0, raising=False)
    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", "rowmax")
    monkeypatch.setattr(moe_routing, "_SIMULATION_STRATEGY", None)
    import vllm.distributed

    group = types.SimpleNamespace(ranks=list(range(EP)), world_size=EP)
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: group)
    monkeypatch.setattr(pallas_all_reduce, "armed_for",
                        lambda ranks: types.SimpleNamespace(mesh=None, rank_ordered=True))
    model = torch.nn.Module()
    model.layers = layers
    model.aux_hidden_state_layers = (4, 18, 32, 46, 60)
    model.sp_mode = "off"
    model.tp_size = EP
    model.residual_ar_armed = False
    model.index_reuse = False
    model.norm = lambda h, r: (h + r, None)
    count = mega_moe.arm(model)
    return model, count


def _run(model, t=8):
    from vllm_torchtpu.models.minimax_m3.model import MiniMaxM3Model

    for ly in model.layers:
        ly.calls.clear()
    x = torch.randn(t, H, generator=torch.Generator().manual_seed(7))
    return MiniMaxM3Model.forward(model, None, torch.zeros(t, dtype=torch.int64), inputs_embeds=x)


def _disarm(model):
    from vllm_torchtpu.models.minimax_m3 import mega_moe

    for ly in model.layers:
        ly.__dict__.pop(mega_moe.OP_ATTR, None)
        ly.__dict__.pop(mega_moe.NEXT_ATTR, None)


@pytest.mark.parametrize("spec", ["3:26", "37:60", "20:23"])
def test_kernel_a_only_in_range_and_rest_served_bitwise(tpd, monkeypatch, spec):
    from vllm_torchtpu.models.minimax_m3 import mega_moe

    lo, hi = moe_tp_dense.parse_layers(spec)
    mod = tpd(spec)
    model, count = _model(mod, monkeypatch, spec)
    armed = [ly.idx for ly in model.layers if mega_moe.OP_ATTR in ly.__dict__]
    folds = [ly.idx for ly in model.layers if mega_moe.NEXT_ATTR in ly.__dict__]
    assert count == hi - lo and armed == list(range(lo, hi))
    assert folds == list(range(lo, hi - 1))  # contiguous: every armed layer but the last folds the next qkv

    out_mk, aux_mk = _run(model)
    paths = {ly.idx: ly.calls[0][0] for ly in model.layers}
    calls_mk = {ly.idx: ly.calls[0] for ly in model.layers}
    assert [i for i, p in paths.items() if p != "served"] == list(range(lo, hi))
    assert paths[lo] == "kernel_a" and all(paths[i] == "qkv_in" for i in range(lo + 1, hi))

    # Kernel A off (the pre-knob served path everywhere): identical layer inputs outside the range, same output.
    _disarm(model)
    out_ref, aux_ref = _run(model)
    assert all(ly.calls[0][0] == "served" for ly in model.layers)
    for ly in model.layers:
        if lo <= ly.idx < hi:
            continue
        _, h_mk, r_mk = calls_mk[ly.idx]
        _, h_ref, r_ref = ly.calls[0]
        assert torch.equal(h_mk, h_ref), ly.idx
        assert (r_mk is None and r_ref is None) or torch.equal(r_mk, r_ref), ly.idx
    assert torch.equal(out_mk, out_ref)
    assert len(aux_mk) == len(aux_ref) and all(torch.equal(a, b) for a, b in zip(aux_mk, aux_ref))


def test_prefill_step_never_takes_kernel_a(tpd, monkeypatch):
    mod = tpd("3:26")
    model, _ = _model(mod, monkeypatch, "3:26")
    _run(model, t=64)
    assert all(ly.calls[0][0] == "served" for ly in model.layers)



@pytest.mark.parametrize("sp_min, refused", [(1024, False), (33, False), (32, True), (16, True)])
def test_sp_e4m3_shared_refuses_only_when_steps_overlap(tpd, monkeypatch, sp_min, refused):
    """TPU_MINIMAX_M3_SP_E4M3_SHARED (SP prefill steps only) keeps Kernel A (decode <= MAX_TOKENS)
    unless an SP step could also be a Kernel A step."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3 import mega_moe

    model, count = _model(tpd("3:26"), monkeypatch, "3:26")
    assert count == 23
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_SP_E4M3_SHARED", True, raising=False)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_SP_MIN_TOKENS", sp_min, raising=False)
    why = mega_moe._refusal(model.layers[3], EP)
    assert (why is not None) == refused, why
