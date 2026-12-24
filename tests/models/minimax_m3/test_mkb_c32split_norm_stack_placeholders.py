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
"""MKB attn mode (ATTN_KIND=c32split) + TPU_MINIMAX_M3_NORM_STACK: the MKB bucket trace and a served bucket trace
give the backbone subgraph the same inputs.

The served "STACK v2" c32 arm died at warmup with "artifact_compile_range_16_16_subgraph_0: this trace cannot compile
the bucket (s72 >= 4096) ... inputs differ at input 1562 of 1567 vs 1567: earlier trace (Tensor int32 (32,)) vs
this trace (Tensor float32 (121, 6144))". The model's forward first reads every MKB layer's module tensors in one
order (mkb_backbone.anchor), so that both traces' input lists line up. With NORM_STACK, the hoisted Gemma norm weights
moved into a norm_hoist stack (121 = 2 x 60 layers + the final norm, [6144] f32) and their per-module buffers were
dropped from the anchor, but the anchor only added the stacks named by plan.norm_keys -- in mode attn just the q/k
table stack. The norm-weight stack was then first read at layer 0's input norm: in the served trace (T > MAX_TOKENS)
right away, in the MKB trace (T <= MAX_TOKENS) only after begin_step's prologue op had read the step's attention
metadata (seq_lens int32 (32,), ...). The fix anchors every stack a stacked module buffer of the MKB layers (or the
final norm) moved into.

This runs the model-forward structure (model.py: anchor, applies, begin_step, the layers) with the real anchor,
applies, begin_step and attn_forward of mkb_backbone, real hoisted+stacked GemmaRMSNorms, and torch.library stand-ins
for the prologue / layer / anchor jax_ops and the served attention, at T = 16 .. 224 (MKB) and 256, 4096 (served),
with tests/utils/placeholder_signature.py. A negative control restores the pre-fix anchor list.
"""

import types

import pytest
import torch
from torch import nn

from tests.utils.placeholder_signature import assert_same_placeholders

mb = pytest.importorskip("vllm_torchtpu.models.minimax_m3.mkb_backbone")

H, D, L, S, NB = 256, 16, 3, 32, 8
PREFIX = "model.layers.{}.self_attn.attn"
# MKB buckets (T <= MAX_TOKENS = 224), then served ones; 16 first (the failing artifact_compile_range_16_16)
NUM_TOKENS = (16, 32, 224, 256, 4096)

_lib = torch.library.Library("mkb_c32split_norm_stack_test", "DEF")
_lib.define("anchor(Tensor[] ts) -> Tensor")
_lib.define("prologue(Tensor[] meta) -> Tensor[]")
_lib.define("layer(Tensor[] plan, Tensor qkv, Tensor[] rest) -> Tensor")
_lib.define("served(Tensor qkv, Tensor[] rest) -> Tensor")

_N_OUT = len(mb.C32_PLAN_OUT)


def _register(name, impl, fake):
    torch.library.impl(_lib, name, "CompositeExplicitAutograd")(impl)
    torch.library.register_fake(f"mkb_c32split_norm_stack_test::{name}")(fake)


_register("anchor", lambda ts: torch.zeros(1, dtype=torch.int32), lambda ts: torch.empty(1, dtype=torch.int32))
# the real c32 prologue op is padded to the T = MAX_TOKENS shapes: no output follows positions' (symbolic) size
_register("prologue", lambda meta: [torch.zeros(4, dtype=torch.int32) for _ in range(_N_OUT)],
          lambda meta: [torch.empty(4, dtype=torch.int32) for _ in range(_N_OUT)])
_register("layer", lambda plan, qkv, rest: qkv[:, :H].clone(), lambda plan, qkv, rest: qkv.new_empty((qkv.shape[0], H)))
_register("served", lambda qkv, rest: qkv[:, :H].clone(), lambda qkv, rest: qkv.new_empty((qkv.shape[0], H)))
OPS = torch.ops.mkb_c32split_norm_stack_test


@pytest.fixture
def env(monkeypatch):
    import vllm.distributed
    import vllm.forward_context
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    import vllm_torchtpu.envs as envs
    import vllm_torchtpu.layers.adapter.ir_ops  # noqa: F401  (TPU rms_norm provider)
    from vllm_torchtpu.layers.adapter import mkb_layout, token_padding
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_NORM_STACK", True, raising=False)
    monkeypatch.setattr(envs, "TPU_MOE_NVFP4_SKIP_PADDED", True, raising=False)
    monkeypatch.setattr(envs, "TPU_MOE_SKIP_PADDED_TOKENS", True, raising=False)
    monkeypatch.setattr(norm_hoist, "_STACKS", {})
    monkeypatch.setattr(mkb_layout, "_STACKS", {})
    monkeypatch.setattr(mb, "MAX_TOKENS", 224)
    monkeypatch.setattr(mb, "MIN_TOKENS", 0)
    monkeypatch.setattr(mb, "SKIP_TOKENS", frozenset())
    tp_group = types.SimpleNamespace(ranks=list(range(8)))
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(token_padding, "_padding_state", token_padding.TokenPaddingState.create(64, "cpu"))
    md = {PREFIX.format(i): types.SimpleNamespace(
        seq_lens=torch.ones(S, dtype=torch.int32), block_tables=torch.zeros(S, 4, dtype=torch.int32),
        query_start_loc=torch.arange(S + 1, dtype=torch.int32), request_distribution=torch.zeros(3, dtype=torch.int32))
        for i in range(L)}
    ctx = types.SimpleNamespace(attn_metadata=md)
    monkeypatch.setattr(vllm.forward_context, "get_forward_context", lambda: ctx)
    # the layer op's statics: one stand-in op per site (the real key is (kind, C32Cfg))
    monkeypatch.setattr(mb, "_c32_cfg", lambda plan, s: s.idx)
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yield norm_hoist


def _norm(seed):
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    norm = GemmaRMSNorm(H, eps=1e-6)
    g = torch.Generator().manual_seed(seed)
    norm.weight.data = (torch.randn(H, generator=g) * 0.3).to(torch.bfloat16)
    return norm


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
    """The parts of MiniMaxM3SparseAttention the c32split step and its served counterpart read."""

    def __init__(self, i, norm_hoist):
        super().__init__()
        self.layer_id = i
        self.decode_rows = 8
        self.qkv_w = nn.Parameter(torch.randn(H, 3 * H).to(torch.bfloat16), requires_grad=False)
        self.register_buffer("dcp_rank", torch.zeros(1, dtype=torch.int32), persistent=False)
        self.register_buffer("dcp_lane", torch.zeros(1, dtype=torch.int32), persistent=False)
        self.register_buffer("hadamard", torch.ones(D, D, dtype=torch.bfloat16), persistent=False)
        # the q/k norm table (norm_hoist.hoist registers it on MiniMaxM3SparseAttention)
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
        # the served decode / prefill attention: the step metadata in the prologue's order (as the c32split boot
        # without NORM_STACK took the hand-over), then the layer's own tensors
        from vllm.forward_context import get_forward_context

        md = get_forward_context().attn_metadata[self.kv_cache.prefix]
        rest = [md.seq_lens, md.block_tables, md.query_start_loc, md.request_distribution, self.dcp_rank,
                self.dcp_lane, self.hadamard, self._norm_hoist.qk_table(self), self.kv_cache.kv_cache,
                self.index_cache.kv_cache, self.scale_cache.kv_cache, self.o_proj.weight, self.o_proj.weight_scale]
        return OPS.served(qkv, rest)


class _Layer(nn.Module):
    def __init__(self, i, norm_hoist):
        super().__init__()
        self.input_layernorm = _norm(2 * i)
        self.post_attention_layernorm = _norm(2 * i + 1)
        self.self_attn = _Attn(i, norm_hoist)
        self.self_attn.__dict__["_norm_hoist"] = norm_hoist


def _inner(norm_hoist):
    """A MiniMaxM3Model stand-in, hoisted + stacked, with a c32split MKB plan on every layer."""
    inner = nn.Module()
    inner.layers = nn.ModuleList([_Layer(i, norm_hoist) for i in range(L)])
    inner.norm = _norm(99)
    inner.embed_tokens = nn.Embedding(64, H, dtype=torch.bfloat16)
    norm_hoist.hoist(inner)
    assert norm_hoist.hoisted_weight(inner.norm).shape == (H,)
    # the norm-weight stack (2 L + 1 rows) and the q/k table stack
    assert sorted(t.shape[0] for t in norm_hoist._STACKS.values()) == [L, 2 * L + 1]
    sites, norm_keys = [], {}
    for i, ly in enumerate(inner.layers):
        norm_keys.update(mb._norm_rows(ly, ly, i, "attn")[1])
        sites.append(mb.LayerSite(i, ly, "attn", 0, i, ly, ()))
    assert set(norm_keys) == {"qk_tab"}

    def prologue_op(*meta):
        assert len(meta) == len(mb.C32_META_IN)
        return OPS.prologue(list(meta))

    plan = mb.Plan(first=0, sites=sites, mesh=None, axis="x", n=8, mode="attn", stack=(), prologue_op=prologue_op,
                   by_layer={s.idx: s for s in sites}, norm_keys=norm_keys, attn_kind="c32split")
    for s in sites:
        plan.ops[("c32split", s.idx)] = lambda *a: OPS.layer(list(a[:_N_OUT]), a[_N_OUT], list(a[_N_OUT + 1:]))
    inner.__dict__[mb.PLAN_ATTR] = plan
    return inner, plan


def _prebuild(inner, plan):
    """prebuild_anchor's ops, as torch stand-ins (one per chunk of anchor operands)."""
    for chunk in mb._anchor_chunks(mb._anchor_operands(inner, plan)):
        plan.ops[mb._anchor_key(chunk)] = lambda *ts: OPS.anchor(list(ts))


def _model_forward(inner):
    """MiniMaxM3Model.forward's structure for mode attn: anchor, applies, begin_step, the layers, the final norm."""
    plan = mb.plan_of(inner)

    def fn(input_ids, positions):
        embeds = inner.embed_tokens(input_ids)  # before the anchor, as model.py; T is one symbol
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
            hidden = mb.attn_forward(attn, step, qkv) if step is not None else attn.served(qkv)
            hidden, residual = layer.post_attention_layernorm(hidden, residual)
        return inner.norm(hidden, residual)[0]

    assert plan.attn_kind == "c32split"
    return fn


def _make_args(t):
    return (torch.zeros(t, dtype=torch.int64), torch.zeros(t, dtype=torch.int64))


def _check(norm_hoist):
    inner, plan = _inner(norm_hoist)
    _prebuild(inner, plan)
    assert mb.applies(inner, 16) and mb.applies(inner, 224) and not mb.applies(inner, 256)
    assert_same_placeholders({"c32split+NORM_STACK": _model_forward(inner)}, _make_args, num_tokens=NUM_TOKENS)


def test_c32split_norm_stack_mkb_and_served_traces_share_inputs(env):
    _check(env)


def test_anchor_takes_every_norm_stack(env):
    norm_hoist = env
    inner, plan = _inner(norm_hoist)
    ops = {id(t) for t in mb._anchor_operands(inner, plan)}
    assert all(id(t) in ops for t in norm_hoist._STACKS.values())
    # the stacked per-module buffers stay out (no forward reads them)
    assert id(inner.layers[0].input_layernorm._buffers[norm_hoist._WEIGHT]) not in ops


def test_unanchored_norm_stack_is_caught(env, monkeypatch):
    """Negative control: the pre-fix anchor (only plan.norm_keys' stacks) leaves the norm-weight stack to its first
    read, which is after the prologue's metadata in the MKB trace and before it in the served one."""
    norm_hoist = env
    fixed = mb._anchor_operands

    def pre_fix(inner, plan):
        keep = {id(norm_hoist._STACKS[k]) for k in plan.norm_keys.values()}
        stacks = {id(t) for t in norm_hoist._STACKS.values()}
        return [t for t in fixed(inner, plan) if id(t) not in stacks or id(t) in keep]

    monkeypatch.setattr(mb, "_anchor_operands", pre_fix)
    with pytest.raises(AssertionError, match=r"placeholder lists differ[\s\S]*float32"):
        _check(norm_hoist)


# ---- MODE=ws TPU_MINIMAX_M3_MK_WS_R3_STACKS: the WS op's [R, 1, N] f32 small-stack copies ------------------------
# The served R3 arms died at warmup the same way ("artifact_compile_range_16_16_subgraph_0: ... (s72 >= 4096) ...
# input 1662 of 1668 vs 1662: earlier trace (Tensor float32 (60, 1, 6144)) vs this trace (<absent>)"): only the MKB
# op reads the R3 copies, so a served trace of the same compile range never takes them. The anchor reads them first.


def _check_r3(norm_hoist, monkeypatch, anchored=True):
    from vllm_torchtpu.models.minimax_m3 import mkb_ws

    inner, plan = _inner(norm_hoist)
    r3 = torch.zeros((2 * L, 1, H), dtype=torch.float32)
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_WS_R3_STACKS", "1")
    monkeypatch.setattr(mkb_ws, "_R3", {12345: r3})
    for s in plan.sites:  # the MKB op reads the R3 copy (the WS op's small-stack operand)
        plan.ops[("c32split", s.idx)] = (
            lambda *a: OPS.layer(list(a[:_N_OUT]), a[_N_OUT], list(a[_N_OUT + 1:]) + [r3]))
    if not anchored:
        monkeypatch.setattr(mkb_ws, "r3_stacks", lambda: [])
    assert any(t is r3 for t in mb._anchor_operands(inner, plan)) == anchored
    _prebuild(inner, plan)
    assert_same_placeholders({"ws+R3": _model_forward(inner)}, _make_args, num_tokens=NUM_TOKENS)


def test_r3_copies_anchored_mkb_and_served_traces_share_inputs(env, monkeypatch):
    _check_r3(env, monkeypatch)


def test_unanchored_r3_copies_are_caught(env, monkeypatch):
    """Negative control: without the anchor read, the R3 copy is an input of the MKB trace only."""
    with pytest.raises(AssertionError, match=r"placeholder lists differ"):
        _check_r3(env, monkeypatch, anchored=False)


def test_r3_stacks_flag_off_empty(monkeypatch):
    from vllm_torchtpu.models.minimax_m3 import mkb_ws

    monkeypatch.setattr(mkb_ws, "_R3", {1: torch.zeros(1)})
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_WS_R3_STACKS", "0")
    assert mkb_ws.r3_stacks() == []
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_WS_R3_STACKS", "1")
    assert len(mkb_ws.r3_stacks()) == 1


# ---- MODE=ws TPU_MINIMAX_M3_MK_WS_ATTN_C4: the c4 program's one new operand, the step's request_distribution ------
# (md.request_distribution, last in the WS op's operand list). begin_step's prologue op reads the step metadata
# first (C32_META_IN), so the extra read by the MKB op must not move it: both traces keep the same inputs.


def test_attn_c4_dist_operand_keeps_inputs(env):
    from vllm.forward_context import get_forward_context

    inner, plan = _inner(env)
    for s in plan.sites:
        def op(*a):
            md = get_forward_context().attn_metadata[PREFIX.format(0)]
            return OPS.layer(list(a[:_N_OUT]), a[_N_OUT], list(a[_N_OUT + 1:]) + [md.request_distribution])
        plan.ops[("c32split", s.idx)] = op
    _prebuild(inner, plan)
    assert_same_placeholders({"ws+ATTN_C4 dist": _model_forward(inner)}, _make_args, num_tokens=NUM_TOKENS)


# ---- TPU_MOE_TP_DENSE_STACK_NATIVE: the ka_tw / ka_ts stacks moe_tp_dense builds row by row (mkb_layout.native_alloc)
# are read by the WS op only (and by Kernel A / the TP-dense op at steps the MKB does not take). They live in the
# mkb_layout registry like a restacked group, so the anchor reads them first in every trace.


def _check_native_ka(norm_hoist, monkeypatch, anchored=True):
    from vllm_torchtpu.layers.adapter import mkb_layout

    inner, plan = _inner(norm_hoist)
    mkb_layout.reset()
    tw = mkb_layout.native_alloc("ka_tw", 2 * L, (4, 8), torch.uint8, torch.device("cpu"))
    ts = mkb_layout.native_alloc("ka_ts", 2 * L, (4, 8), torch.float32, torch.device("cpu"))
    try:
        for s in plan.sites:  # the MKB op (the WS program) reads both native stacks
            plan.ops[("c32split", s.idx)] = (
                lambda *a: OPS.layer(list(a[:_N_OUT]), a[_N_OUT], list(a[_N_OUT + 1:]) + [tw, ts]))
        if not anchored:
            monkeypatch.setattr(mkb_layout, "_STACKS", {})
        ops = mb._anchor_operands(inner, plan)
        assert (any(t is tw for t in ops) and any(t is ts for t in ops)) == anchored
        _prebuild(inner, plan)
        assert_same_placeholders({"ws+native ka": _model_forward(inner)}, _make_args, num_tokens=NUM_TOKENS)
    finally:
        mkb_layout.reset()


def test_native_ka_stacks_anchored_mkb_and_served_traces_share_inputs(env, monkeypatch):
    _check_native_ka(env, monkeypatch)


def test_unanchored_native_ka_stacks_are_caught(env, monkeypatch):
    """Negative control: a native stack outside the mkb_layout registry is an input of the MKB trace only."""
    with pytest.raises(AssertionError, match=r"placeholder lists differ"):
        _check_native_ka(env, monkeypatch, anchored=False)
