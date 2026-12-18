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
"""TPU_MINIMAX_M3_MK_BACKBONE_C32_EP (mkb_c32_ep) + c32split + NORM_STACK: the C32_EP bucket traces (the EP layers'
MoE block as the MKB EP op), the plain MKB attention buckets and the served buckets give the backbone subgraph the
same inputs (sibling of test_mkb_c32split_norm_stack_placeholders.py).

The model-forward structure (model.py: anchor, applies, begin_step, MiniMaxM3DecoderLayer's mkb branch with the
C32_EP call site) runs the real mkb_backbone anchor / applies / begin_step / attn_forward and the real
mkb_c32_ep.applies / forward (its operand reads: hoisted+stacked post-attention norm, router weight, correction bias,
shared slices, EP weights + scales, the replica-moves buffer, the step's padding mask), with torch.library stand-ins
for the jax_ops and the served attention / MoE, at T = 16, 32 (MKB attention, served MoE), 48, 64, 96 (C32_EP),
128, 224 (MKB attention) and 256, 4096 (served). A negative control drops the routed experts' tensors from the
anchor."""

import types

import pytest
import torch
from torch import nn

from tests.utils.placeholder_signature import assert_same_placeholders
from vllm_torchtpu.models.minimax_m3.moe import ROUTER_BF16

mb = pytest.importorskip("vllm_torchtpu.models.minimax_m3.mkb_backbone")
ep = pytest.importorskip("vllm_torchtpu.models.minimax_m3.mkb_c32_ep")

H, D, L, S, NB, E, G = 256, 16, 4, 32, 8, 16, 3
PREFIX = "model.layers.{}.self_attn.attn"
NUM_TOKENS = (16, 32, 48, 64, 96, 128, 224, 256, 4096)
EP_BUCKETS = (48, 64, 96)
DENSE = (0,)  # layer 0 dense (c32: 0-2), the rest MoE (EP)

_lib = torch.library.Library("mkb_c32_ep_test", "DEF")
_lib.define("anchor(Tensor[] ts) -> Tensor")
_lib.define("prologue(Tensor[] meta) -> Tensor[]")
_lib.define("layer(Tensor[] plan, Tensor qkv, Tensor[] rest) -> Tensor")
_lib.define("served(Tensor qkv, Tensor[] rest) -> Tensor")
_lib.define("served_moe(Tensor x, Tensor[] rest) -> Tensor")
_lib.define("ep(Tensor xa, Tensor res, Tensor[] rest) -> Tensor[]")
_lib.define("epq(Tensor xa, Tensor res, Tensor[] rest) -> Tensor[]")
_lib.define("front(Tensor x, Tensor[] rest) -> Tensor")

_N_OUT = len(mb.C32_PLAN_OUT)


def _register(name, impl, fake):
    torch.library.impl(_lib, name, "CompositeExplicitAutograd")(impl)
    torch.library.register_fake(f"mkb_c32_ep_test::{name}")(fake)


_register("anchor", lambda ts: torch.zeros(1, dtype=torch.int32), lambda ts: torch.empty(1, dtype=torch.int32))
_register("prologue", lambda meta: [torch.zeros(4, dtype=torch.int32) for _ in range(_N_OUT)],
          lambda meta: [torch.empty(4, dtype=torch.int32) for _ in range(_N_OUT)])
_register("layer", lambda plan, qkv, rest: qkv[:, :H].clone(), lambda plan, qkv, rest: qkv.new_empty((qkv.shape[0], H)))
_register("served", lambda qkv, rest: qkv[:, :H].clone(), lambda qkv, rest: qkv.new_empty((qkv.shape[0], H)))
_register("served_moe", lambda x, rest: x.clone(), lambda x, rest: torch.empty_like(x))
_register("ep", lambda xa, res, rest: [xa.clone(), res.clone()],
          lambda xa, res, rest: [torch.empty_like(xa), torch.empty_like(res)])
# qkvn (C32_EP_FORM ":q"): (next qkv [T, Nq], residual); its fake allocates the T rows as the real op's does
_register("epq", lambda xa, res, rest: [xa.new_zeros((xa.shape[0], rest[-2].shape[1])), res.clone()],
          lambda xa, res, rest: [xa.new_empty((xa.shape[0], rest[-2].shape[1])), torch.empty_like(res)])
# the served qkv projection (reads qkv_proj's weight and scale)
_register("front", lambda x, rest: x.new_zeros((x.shape[0], rest[0].shape[1])),
          lambda x, rest: x.new_empty((x.shape[0], rest[0].shape[1])))
OPS = torch.ops.mkb_c32_ep_test
EP_CALLS = []


@pytest.fixture
def env(monkeypatch):
    import vllm.distributed
    import vllm.forward_context
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    import vllm_torchtpu.envs as envs
    import vllm_torchtpu.layers.adapter.ir_ops  # noqa: F401  (TPU rms_norm provider)
    from vllm_torchtpu.layers.adapter import mkb_layout, moe_redundant, token_padding
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_NORM_STACK", True, raising=False)
    monkeypatch.setattr(envs, "TPU_MOE_NVFP4_SKIP_PADDED", True, raising=False)
    monkeypatch.setattr(envs, "TPU_MOE_SKIP_PADDED_TOKENS", True, raising=False)
    monkeypatch.setattr(moe_redundant, "MOVES", True)
    monkeypatch.setattr(norm_hoist, "_STACKS", {})
    monkeypatch.setattr(mkb_layout, "_STACKS", {})
    monkeypatch.setattr(mb, "MAX_TOKENS", 224)
    monkeypatch.setattr(mb, "MIN_TOKENS", 0)
    monkeypatch.setattr(mb, "SKIP_TOKENS", frozenset())
    tp_group = types.SimpleNamespace(ranks=list(range(8)))
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(token_padding, "_padding_state", token_padding.TokenPaddingState.create(4096, "cpu"))
    md = {PREFIX.format(i): types.SimpleNamespace(
        seq_lens=torch.ones(S, dtype=torch.int32), block_tables=torch.zeros(S, 4, dtype=torch.int32),
        query_start_loc=torch.arange(S + 1, dtype=torch.int32), request_distribution=torch.zeros(3, dtype=torch.int32))
        for i in range(L)}
    ctx = types.SimpleNamespace(attn_metadata=md)
    monkeypatch.setattr(vllm.forward_context, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(mb, "_c32_cfg", lambda plan, s: s.idx)
    EP_CALLS.clear()
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yield norm_hoist


def _norm(seed):
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    norm = GemmaRMSNorm(H, eps=1e-6)
    g = torch.Generator().manual_seed(seed)
    norm.weight.data = (torch.randn(H, generator=g) * 0.3).to(torch.bfloat16)
    return norm


def _p(*shape, dtype=torch.float32):
    return nn.Parameter(torch.zeros(*shape, dtype=dtype), requires_grad=False)


class _Cache(nn.Module):
    def __init__(self, shape, prefix=None):
        super().__init__()
        self.kv_cache = torch.zeros(shape)
        self.prefix = prefix


class _Rotary(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("cos_sin_cache", torch.ones(128, D), persistent=False)

    def _match_cos_sin_cache_dtype(self, like):
        return self.cos_sin_cache.to(like.dtype)


class _Attn(nn.Module):
    def __init__(self, i, norm_hoist):
        super().__init__()
        self.layer_id = i
        self.decode_rows = 8
        self.qkv_w = nn.Parameter(torch.randn(H, 3 * H).to(torch.bfloat16), requires_grad=False)
        self.qkv_proj = _Lin(H, 3 * H)
        self.register_buffer("dcp_rank", torch.zeros(1, dtype=torch.int32), persistent=False)
        self.register_buffer("dcp_lane", torch.zeros(1, dtype=torch.int32), persistent=False)
        self.register_buffer("hadamard", torch.ones(D, D, dtype=torch.bfloat16), persistent=False)
        self.register_buffer(norm_hoist.QK_TABLE, torch.full((11, D), float(i)), persistent=False)
        self.rotary_emb = _Rotary()
        self.kv_cache = _Cache((NB, 4, 2), PREFIX.format(i))
        self.index_cache = _Cache((NB, 4, 3))
        self.scale_cache = _Cache((NB, 4, 1))
        self.o_proj = nn.Module()
        self.o_proj.weight = nn.Parameter(torch.ones(H, H), requires_grad=False)
        self.o_proj.weight_scale = nn.Parameter(torch.ones(H), requires_grad=False)
        self.o_proj.reduce_results = False

    def served(self, qkv):
        from vllm.forward_context import get_forward_context

        md = get_forward_context().attn_metadata[self.kv_cache.prefix]
        rest = [md.seq_lens, md.block_tables, md.query_start_loc, md.request_distribution, self.dcp_rank,
                self.dcp_lane, self.hadamard, self._norm_hoist.qk_table(self), self.kv_cache.kv_cache,
                self.index_cache.kv_cache, self.scale_cache.kv_cache, self.o_proj.weight, self.o_proj.weight_scale]
        return OPS.served(qkv, rest)


class _Lin(nn.Module):
    def __init__(self, k, n):
        super().__init__()
        self.weight = _p(k, n, dtype=torch.float8_e4m3fn)
        self.weight_scale = _p(n, dtype=torch.bfloat16)


class _Routed(nn.Module):
    """TpuRoutedExperts' state the EP path reads (moe_redundant: _rx_plan + _rx_moves under MOVES)."""

    def __init__(self):
        super().__init__()
        self.w13_weight = _p(G, H, H, dtype=torch.uint8)
        self.w13_weight_scale = _p(G, H // 128, 1, H // 2, dtype=torch.int32)
        self.w2_weight = _p(G, H // 2, H // 2, dtype=torch.uint8)
        self.w2_weight_scale = _p(G, H // 256, 1, H // 2, dtype=torch.int32)
        self.register_buffer("_rx_moves", torch.zeros(16, dtype=torch.int32), persistent=False)
        self.register_buffer("_experts_start", torch.zeros((), dtype=torch.int32), persistent=False)
        self._rx_plan = object()


class _Moe(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Module()
        self.gate.weight = _p(E, H)
        self.e_score_correction_bias = _p(E)
        self.shared_experts = nn.Module()
        self.shared_experts.gate_up_proj = _Lin(H, 64)
        self.shared_experts.down_proj = _Lin(32, H)
        self.experts = nn.Module()
        self.experts.routed_experts = _Routed()

    def forward(self, x):
        # the served MoE's reads, in its order (router, bias, shared, padding mask, moves, experts, start)
        from vllm_torchtpu.layers.adapter import token_padding

        r, sh = self.experts.routed_experts, self.shared_experts
        rest = [self.gate.weight, self.e_score_correction_bias, sh.gate_up_proj.weight, sh.gate_up_proj.weight_scale,
                sh.down_proj.weight, sh.down_proj.weight_scale, token_padding._padding_state.local_padding_mask,
                r._rx_moves, r.w13_weight, r.w2_weight, r.w13_weight_scale, r.w2_weight_scale, r._experts_start]
        return OPS.served_moe(x, rest)


class _Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = _p(H, H, dtype=torch.bfloat16)

    def forward(self, x):
        return OPS.served_moe(x, [self.w])


class _Layer(nn.Module):
    def __init__(self, i, norm_hoist):
        super().__init__()
        self.input_layernorm = _norm(2 * i)
        self.post_attention_layernorm = _norm(2 * i + 1)
        self.self_attn = _Attn(i, norm_hoist)
        self.self_attn.__dict__["_norm_hoist"] = norm_hoist
        self.is_moe_layer = i not in DENSE
        if self.is_moe_layer:
            self.block_sparse_moe = _Moe()
        else:
            self.mlp = _Mlp()


def _inner(norm_hoist, ep_buckets=EP_BUCKETS):
    inner = nn.Module()
    inner.layers = nn.ModuleList([_Layer(i, norm_hoist) for i in range(L)])
    inner.norm = _norm(99)
    inner.embed_tokens = nn.Embedding(64, H, dtype=torch.bfloat16)
    norm_hoist.hoist(inner)
    sites, norm_keys = [], {}
    for i, ly in enumerate(inner.layers):
        norm_keys.update(mb._norm_rows(ly, ly, i, "attn")[1])
        sites.append(mb.LayerSite(i, ly, "attn", 0, i, ly, ()))

    def prologue_op(*meta):
        assert len(meta) == len(mb.C32_META_IN)
        return OPS.prologue(list(meta))

    plan = mb.Plan(first=0, sites=sites, mesh=None, axis="x", n=8, mode="attn", stack=(), prologue_op=prologue_op,
                   by_layer={s.idx: s for s in sites}, norm_keys=norm_keys, attn_kind="c32split")
    for s in sites:
        plan.ops[("c32split", s.idx)] = lambda *a: OPS.layer(list(a[:_N_OUT]), a[_N_OUT], list(a[_N_OUT + 1:]))

    def ep_op(xa, res, *rest):
        EP_CALLS.append(int(xa.shape[0]) if not isinstance(xa.shape[0], torch.SymInt) else -1)
        assert len(rest) == len(ep.OP_ARGS) - 2
        o, r = OPS.ep(xa, res, list(rest))
        return o, r

    if ep_buckets:
        plan.ops[("c32ep", "cfg")] = ep_op
        plan.ep_buckets = tuple(ep_buckets)
        plan.ep_windows = ep.windows(ep_buckets, NUM_TOKENS)  # arm: the runner's compile buckets
        plan.ep_by_attn = {ly.self_attn.layer_id: ("c32ep", "cfg") for ly in inner.layers if ly.is_moe_layer}
        for ly in inner.layers:  # arm's per-layer step: f32 shared-scale + bf16 router copies (via the anchor list)
            if ly.is_moe_layer:
                ep.persist_f32_scales(ly)
                ep.persist_bf16_router(ly)
    inner.__dict__[mb.PLAN_ATTR] = plan
    return inner, plan


def _prebuild(inner, plan):
    """prebuild_anchor's ops, as torch stand-ins (its C32_EP anchor-coverage check included)."""
    if plan.ep_by_attn:
        assert not ep.unanchored(inner, plan, mb._anchor_operands(inner, plan))
    for chunk in mb._anchor_chunks(mb._anchor_operands(inner, plan)):
        plan.ops[mb._anchor_key(chunk)] = lambda *ts: OPS.anchor(list(ts))


def _model_forward(inner):
    """MiniMaxM3Model.forward + MiniMaxM3DecoderLayer.forward's mode-attn branch (model.py), C32_EP call site
    included."""
    def fn(input_ids, positions):
        embeds = inner.embed_tokens(input_ids)
        positions = mb.anchor(inner, positions)
        step = mb.begin_step(inner, positions, embeds) if mb.applies(inner, embeds.shape[0]) else None
        hidden, residual = embeds, None
        for layer in inner.layers:
            if residual is None:
                residual = hidden
                hidden = layer.input_layernorm(hidden)
            else:
                hidden, residual = layer.input_layernorm(hidden, residual)
            attn = layer.self_attn
            qkv = hidden @ attn.qkv_w
            if step is not None and step.get("c32ep") and ep.applies(layer, step):
                partial = mb.attn_forward(attn, step, qkv)
                hidden, residual = ep.forward(layer, step, partial, residual)
                continue
            hidden = mb.attn_forward(attn, step, qkv) if step is not None else attn.served(qkv)
            hidden, residual = layer.post_attention_layernorm(hidden, residual)
            hidden = (layer.block_sparse_moe if layer.is_moe_layer else layer.mlp)(hidden)
        return inner.norm(hidden, residual)[0]

    return fn


def _make_args(t):
    return (torch.zeros(t, dtype=torch.int64), torch.zeros(t, dtype=torch.int64))


def _check(norm_hoist, num_tokens=NUM_TOKENS):
    inner, plan = _inner(norm_hoist)
    _prebuild(inner, plan)
    assert mb.applies(inner, 16) and mb.applies(inner, 224) and not mb.applies(inner, 256)
    assert_same_placeholders({"c32split+NORM_STACK+C32_EP": _model_forward(inner)}, _make_args,
                             num_tokens=num_tokens)


def test_c32_ep_traces_share_inputs(env):
    _check(env)


def test_c32_ep_op_runs_only_on_its_buckets(env):
    """The EP op is in the trace at T 48 / 64 / 96 (one call per MoE layer), never at 16 / 32 / 128 / 224 / 256."""
    inner, plan = _inner(env)
    _prebuild(inner, plan)
    fn = _model_forward(inner)
    n_moe = sum(ly.is_moe_layer for ly in inner.layers)
    for t in NUM_TOKENS:
        EP_CALLS.clear()
        torch._dynamo.reset()
        args = _make_args(t)
        torch._dynamo.mark_dynamic(args[0], 0)
        torch._dynamo.mark_dynamic(args[1], 0)
        torch.compile(fn, backend="eager", fullgraph=True)(*args)
        assert len(EP_CALLS) == (n_moe if t in EP_BUCKETS else 0), (t, EP_CALLS)


def test_c32_ep_f32_shared_scales(env):
    """arm registers exact f32 copies of the shared bf16 scales; the op and the anchor-coverage list take them."""
    inner, plan = _inner(env)
    n = 0
    for ly in inner.layers:
        if not ly.is_moe_layer:
            continue
        sh = ly.block_sparse_moe.shared_experts
        for lin in (sh.gate_up_proj, sh.down_proj):
            s32 = ep.shared_scale(lin)
            assert s32 is lin._buffers[ep.SCALE_F32] and s32.dtype == torch.float32
            assert torch.equal(s32, lin.weight_scale.float())
            n += 1
        ops = ep.operands_of(ly)
        assert ops[4] is ep.shared_scale(sh.gate_up_proj) and ops[6] is ep.shared_scale(sh.down_proj)
    assert n > 0
    ep.persist_f32_scales(inner.layers[-1])  # idempotent
    for ly in inner.layers:  # arm's bf16 router copy: the op's router operand (the served router reads it too)
        if ly.is_moe_layer:
            g16 = ly.block_sparse_moe.gate._buffers[ROUTER_BF16]
            assert g16.dtype == torch.bfloat16 and torch.equal(g16, ly.block_sparse_moe.gate.weight.bfloat16())
            assert ep.operands_of(ly)[1] is g16
    g16 = inner.layers[-1].block_sparse_moe.gate._buffers[ROUTER_BF16]
    ep.persist_bf16_router(inner.layers[-1])  # idempotent
    assert inner.layers[-1].block_sparse_moe.gate._buffers[ROUTER_BF16] is g16


def test_c32_ep_off_is_unchanged(env):
    """C32_EP off (no buckets): begin_step adds no guard and the step never takes the EP op."""
    inner, plan = _inner(env, ep_buckets=())
    _prebuild(inner, plan)
    step = mb.begin_step(inner, torch.zeros(48, dtype=torch.int64), torch.zeros(48, H, dtype=torch.bfloat16))
    assert step["c32ep"] is False
    assert not ep.applies(inner.layers[1], step)


def test_unanchored_routed_experts_are_caught(env, monkeypatch):
    """Negative control: with the routed experts' tensors left out of the anchor, the coverage check names them and
    the C32_EP bucket trace (EP op read order) differs from the served one (served MoE read order)."""
    fixed = mb._anchor_operands

    def drop_routed(inner, plan):
        out = []
        drop = set()
        for ly in inner.layers:
            if ly.is_moe_layer:
                r = ly.block_sparse_moe.experts.routed_experts
                drop |= {id(r.w13_weight), id(r.w2_weight), id(r.w13_weight_scale), id(r.w2_weight_scale),
                         id(r._rx_moves)}
        for t in fixed(inner, plan):
            if id(t) not in drop:
                out.append(t)
        return out

    monkeypatch.setattr(mb, "_anchor_operands", drop_routed)
    inner, plan = _inner(env)
    miss = ep.unanchored(inner, plan, mb._anchor_operands(inner, plan))
    assert "layer 1 w13" in miss and "layer 1 moves" in miss
    for chunk in mb._anchor_chunks(mb._anchor_operands(inner, plan)):
        plan.ops[mb._anchor_key(chunk)] = lambda *ts: OPS.anchor(list(ts))
    with pytest.raises(AssertionError, match=r"placeholder lists differ"):
        assert_same_placeholders({"c32_ep_unanchored": _model_forward(inner)}, _make_args, num_tokens=(32, 48))


def test_env_refusals():
    base = {"TPU_MINIMAX_M3_MK_BACKBONE": "1", "TPU_MINIMAX_M3_MK_BACKBONE_MODE": "attn",
            "TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND": "c32split", "TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS": "224",
            "TPU_MOE_NVFP4_SKIP_PADDED": "1", "TPU_MOE_SKIP_PADDED_TOKENS": "1", "TPU_MOE_ROUTE_PREP": "1",
            "TPU_GMM_V2_DECODE_STREAM": "1536:3@2048", "VLLM_TPU_MOE_REDUNDANT_EXPERTS": "2",
            "TPU_MOE_REPLICA_ASSIGN_MOVES": "1", "TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS": "64",
            "TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS": "64",
            "TPU_MINIMAX_M3_MK_BACKBONE_C32_EP": "48,64,96",
            "TPU_MINIMAX_M3_MK_BACKBONE_C32_EP_FORM": "48=hier_full:ovl=a+b;64=rh_i8@4:s3:ovl=a+b2+d;"
                                                      "96=rh_bf16@4:s3:ovl=a,b2,d"}
    assert ep.env_refusals(base) == []
    assert ep.env_refusals({**base, "TPU_MINIMAX_M3_MK_BACKBONE_C32_EP": ""}) != []  # FORM without buckets
    assert ep.env_refusals({**base, "TPU_MINIMAX_M3_MK_BACKBONE_C32_EP": "", "TPU_MINIMAX_M3_MK_BACKBONE_C32_EP_FORM":
                            ""}) == []
    for k, v in (("TPU_MINIMAX_M3_MK_BACKBONE_MODE", "full"), ("TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND", "c32ns"),
                 ("TPU_MINIMAX_M3_MK_BACKBONE_C32_EP", "48,64,96,112"), ("TPU_MINIMAX_M3_MK_BACKBONE_C32_EP", "256"),
                 ("TPU_MINIMAX_M3_MK_BACKBONE_C32_EP_FORM", "48=hier_full"),
                 ("TPU_MINIMAX_M3_MK_BACKBONE_C32_EP_FORM", "48=bogus;64=flat;96=flat"),
                 ("TPU_MINIMAX_M3_MK_BACKBONE_C32_EP_FORM", "48=flat:ovl=z;64=flat;96=flat"),
                 ("TPU_MOE_SKIP_PADDED_TOKENS", "0"), ("TPU_MOE_REPLICA_ASSIGN_MOVES", "0"),
                 ("TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS", "32"), ("TPU_MINIMAX_M3_MK_BACKBONE_SKIP_TOKENS", "64")):
        assert ep.env_refusals({**base, k: v}), (k, v)
    # through mkb_backbone.env_refusals (tools/env_gate.py)
    assert any("C32_EP" in r for r in mb.env_refusals({**base, "TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND": "c32ns"}))


def test_windows():
    """Open intervals between the neighbouring compile buckets (none known: -/+ 8); each holds its bucket alone."""
    pads = (16, 32, 48, 64, 80, 96, 112, 128, 224)
    assert ep.windows((48, 64, 96), pads) == ((32, 64), (48, 80), (80, 112))
    assert ep.windows((48, 64, 96)) == ((40, 56), (56, 72), (88, 104))
    for (lo, hi), b in zip(ep.windows((48, 64, 96), pads), (48, 64, 96)):
        assert [p for p in pads if lo < p < hi] == [b]


def test_parse_forms_compat():
    f = ep.parse_forms("48:hier_ag,64:rh_i8@4")  # 62's MKB_C32B_FORM syntax
    assert f[48].ar == "hier_ag" and f[64].ar == "rh_i8@4" and f[64].slots == ep.DEFAULT_SLOTS
    f = ep.parse_forms("48=hier_full:ovl=a+b;64=rh_i8@4:s3:ovl=a,b2,d;96=rh_bf16@4:s2")
    assert f[48].ovl == ("a", "b") and f[64].ovl == ("a", "b2", "d") and f[96].slots == 2
    assert f[48].vmem is None and f[96].vmem is None
    f = ep.parse_forms("64=rh_i8@4:s3:v51:ovl=a+b2+d;96=rh_bf16@4:s3:ovl=a+b2+d")
    assert f[64].vmem == 51.0 and f[64].slots == 3 and f[64].ovl == ("a", "b2", "d") and f[96].vmem is None
    for bad in ("48=flat@2", "x=flat", "48=flat;48=flat", "48=rh_i8@0", "64=rh_i8@4:v8", "64=rh_i8@4:v64"):
        with pytest.raises(ValueError):
            ep.parse_forms(bad)


def _inner_q(norm_hoist):
    """_inner with C32_EP_FORM ':q' on every EP bucket: each EP layer whose next layer is an EP layer runs that layer's
    input norm + qkv projection (mkb_c32_ep.arm_qkvn's plan state, torch stand-in op)."""
    inner, plan = _inner(norm_hoist)

    def epq_op(xa, res, *rest):
        EP_CALLS.append(-2)
        assert len(rest) == len(ep.OP_ARGS) - 2 + len(ep.QKVN_ARGS)
        return OPS.epq(xa, res, list(rest))

    plan.ops[("c32ep_q", "cfg")] = epq_op
    plan.ep_q_buckets, plan.ep_q_windows = plan.ep_buckets, plan.ep_windows
    lys = list(inner.layers)
    for ly, nxt in zip(lys, lys[1:]):
        if ly.is_moe_layer and nxt.is_moe_layer:
            plan.ep_q_by_attn[ly.self_attn.layer_id] = ("c32ep_q", "cfg")
            ly.__dict__[ep.NEXT_ATTR] = nxt
    return inner, plan


def _model_forward_q(inner):
    """model.py's loop with qkv_in (MiniMaxM3DecoderLayer.forward's C32_EP qkv_in branch): a layer whose previous
    layer's op folded its front starts from the qkv."""
    def fn(input_ids, positions):
        embeds = inner.embed_tokens(input_ids)
        positions = mb.anchor(inner, positions)
        step = mb.begin_step(inner, positions, embeds) if mb.applies(inner, embeds.shape[0]) else None
        hidden, residual, qkv_in = embeds, None, False
        for layer in inner.layers:
            attn = layer.self_attn
            if qkv_in:
                qkv = hidden
            else:
                if residual is None:
                    residual = hidden
                    hidden = layer.input_layernorm(hidden)
                else:
                    hidden, residual = layer.input_layernorm(hidden, residual)
                qkv = OPS.front(hidden, [attn.qkv_proj.weight, attn.qkv_proj.weight_scale])
            if step is not None and step.get("c32ep") and ep.applies(layer, step):
                partial = mb.attn_forward(attn, step, qkv[:, :3 * H])
                hidden, residual = ep.forward(layer, step, partial, residual)
                qkv_in = ep.folds_next_qkv(layer, step)
                continue
            qkv_in = False
            hidden = mb.attn_forward(attn, step, qkv) if step is not None else attn.served(qkv)
            hidden, residual = layer.post_attention_layernorm(hidden, residual)
            hidden = (layer.block_sparse_moe if layer.is_moe_layer else layer.mlp)(hidden)
        return inner.norm(hidden, residual)[0]

    return fn


def test_c32_ep_qkvn_traces_share_inputs(env):
    inner, plan = _inner_q(env)
    _prebuild(inner, plan)
    assert_same_placeholders({"c32split+NORM_STACK+C32_EP:q": _model_forward_q(inner)}, _make_args,
                             num_tokens=NUM_TOKENS)


def test_c32_ep_qkvn_folds_on_its_buckets(env):
    """On the ':q' buckets every EP layer but the last runs the qkvn op, the last the plain op; elsewhere neither."""
    inner, plan = _inner_q(env)
    _prebuild(inner, plan)
    fn = _model_forward_q(inner)
    n_moe = sum(ly.is_moe_layer for ly in inner.layers)
    for t in NUM_TOKENS:
        EP_CALLS.clear()
        torch._dynamo.reset()
        args = _make_args(t)
        torch._dynamo.mark_dynamic(args[0], 0)
        torch._dynamo.mark_dynamic(args[1], 0)
        torch.compile(fn, backend="eager", fullgraph=True)(*args)
        if t in EP_BUCKETS:
            assert EP_CALLS.count(-2) == n_moe - 1 and len(EP_CALLS) == n_moe, (t, EP_CALLS)
        else:
            assert not EP_CALLS, (t, EP_CALLS)
