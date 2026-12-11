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
"""The MKB attn step (MODE=attn, c16) gives the split subgraph the served path's inputs.

begin_step used to allocate the attn call's residual operand as torch.zeros((T, H)) with T = positions.shape[0].
Under Dynamo with the token dim dynamic, that lifted the symbolic T as an extra SymInt graph input of the MKB
trace only, so the subgraph's input list differed from the served trace of the same compile range and
shape_variants refused the bucket hand-over on TPU ("ShapeSpecializationError ... inputs differ at input 1980 of
1985 vs 1986: Tensor int32 (32,) vs SymInt"). The fix passes an existing [T, H] activation (`like`). This checks
begin_step + an attn-call stand-in against a served stand-in that reads the same operands in the same order, at
the c16/c32 decode buckets, with tests/utils/placeholder_signature.py; a negative control puts the allocation back.
"""

import types

import pytest
import torch

from tests.utils.placeholder_signature import assert_same_placeholders

mkb_backbone = pytest.importorskip("vllm_torchtpu.models.minimax_m3.mkb_backbone")

H = 16
PREFIX = "model.layers.0.self_attn.attn"
NUM_TOKENS = (16, 32, 48, 64)

_lib = torch.library.Library("mkb_attn_placeholder_test", "DEF")
_lib.define("prologue(Tensor[] meta) -> Tensor[]")
_lib.define("attn(Tensor qkv, Tensor res, Tensor[] rest) -> Tensor")
# A splitting op between the step prologue and the attn call: begin_step runs once per forward, ahead of the
# per-layer split points, so its outputs (res0 among them) cross into each layer's piecewise subgraph as inputs.
# split_module gives a subgraph a SymInt input for every symbol in its tensor inputs' shapes; a (T, H) tensor built
# from positions.shape[0] carries positions' symbol, which the served layer subgraph never sees.
_lib.define("split(Tensor x) -> Tensor")

_N_OUT = len(mkb_backbone.PLAN_OUT)


@torch.library.impl(_lib, "prologue", "CompositeExplicitAutograd")
def _prologue(meta):
    return [torch.zeros(4, dtype=torch.int32) for _ in range(_N_OUT)]


@torch.library.register_fake("mkb_attn_placeholder_test::prologue")
def _prologue_fake(meta):
    return [torch.empty(4, dtype=torch.int32) for _ in range(_N_OUT)]


@torch.library.impl(_lib, "attn", "CompositeExplicitAutograd")
def _attn(qkv, res, rest):
    return qkv[:, :H].clone()


@torch.library.register_fake("mkb_attn_placeholder_test::attn")
def _attn_fake(qkv, res, rest):
    return qkv.new_empty((qkv.shape[0], H))


@torch.library.impl(_lib, "split", "CompositeExplicitAutograd")
def _split(x):
    return x.clone()


@torch.library.register_fake("mkb_attn_placeholder_test::split")
def _split_fake(x):
    return torch.empty_like(x)


SPLIT = torch.ops.mkb_attn_placeholder_test.split
SPLITTING_OPS = ("mkb_attn_placeholder_test::split",)
PROLOGUE = torch.ops.mkb_attn_placeholder_test.prologue
ATTN = torch.ops.mkb_attn_placeholder_test.attn


def _prologue_op(*meta):
    return PROLOGUE(list(meta))


class _Rotary(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("cos_sin_cache", torch.ones(128, 8), persistent=False)

    def _match_cos_sin_cache_dtype(self, like):
        return self.cos_sin_cache.to(like.dtype)


def _fake_inner():
    """A model with an attn-mode (c16) MKB plan: the parts begin_step reads."""
    attn = torch.nn.Module()
    attn.dcp_rank = torch.zeros(1, dtype=torch.int32)
    attn.rotary_emb = _Rotary()
    attn.kv_cache = torch.nn.Module()
    attn.kv_cache.kv_cache = torch.zeros(4, 8, 2)
    attn.kv_cache.prefix = PREFIX
    attn.index_cache = torch.nn.Module()
    attn.index_cache.kv_cache = torch.zeros(4, 8, 3)
    layer = torch.nn.Module()
    layer.self_attn = attn
    plan = types.SimpleNamespace(mode="attn", attn_kind="c16", sites=[types.SimpleNamespace(layer=layer)],
                                 prologue_op=_prologue_op)
    inner = torch.nn.Module()
    inner.__dict__[mkb_backbone.PLAN_ATTR] = plan
    return inner, attn


@pytest.fixture
def step_env(monkeypatch):
    import vllm.forward_context

    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.adapter import token_padding

    md = types.SimpleNamespace(
        seq_lens=torch.ones(8, dtype=torch.int32),
        block_tables=torch.zeros(8, 4, dtype=torch.int32),
        query_start_loc=torch.arange(9, dtype=torch.int32),
        request_distribution=torch.zeros(3, dtype=torch.int32),
    )
    ctx = types.SimpleNamespace(attn_metadata={PREFIX: md})
    monkeypatch.setattr(vllm.forward_context, "get_forward_context", lambda: ctx)
    # c16/c32 env (TPU_MOE_SKIP_PADDED on): mega_moe._padding returns the fixed step buffer, never a T-sized one
    monkeypatch.setattr(envs, "TPU_MOE_NVFP4_SKIP_PADDED", True, raising=False)
    monkeypatch.setattr(envs, "TPU_MOE_SKIP_PADDED_TOKENS", True, raising=False)
    monkeypatch.setattr(token_padding, "_padding_state", token_padding.TokenPaddingState.create(64, "cpu"))
    return md


def _check(md, begin_step):
    from vllm_torchtpu.models.minimax_m3 import mega_moe

    inner, attn = _fake_inner()

    def mkb(positions, like, qkv):
        step = begin_step(inner, positions, like)
        p = step["p"]
        qkv = SPLIT(qkv)
        # attn_forward's use: qkv, res0, then the step's plan / shared arrays
        out = ATTN(qkv, step["res0"], [p[nm] for nm in mkb_backbone.PLAN_OUT])
        # the served MoE path then consumes the activation (the residual stream)
        return out + like

    def served(positions, like, qkv):
        # the same operands in the same first-use order, without the MKB step (the residual operand: `like`)
        po = _prologue_op(md.seq_lens, md.block_tables, md.query_start_loc, md.request_distribution, positions,
                          attn.dcp_rank, attn.rotary_emb._match_cos_sin_cache_dtype(like),
                          mega_moe._padding(positions.shape[0], positions.device), attn.kv_cache.kv_cache,
                          attn.index_cache.kv_cache)
        p = dict(zip(mkb_backbone.PLAN_OUT, po))
        qkv = SPLIT(qkv)
        return ATTN(qkv, like, [p[nm] for nm in mkb_backbone.PLAN_OUT]) + like

    def make_args(t):
        return (torch.zeros(t, dtype=torch.int64), torch.ones(t, H), torch.ones(t, 3 * H))

    assert_same_placeholders({"served": served, "mkb": mkb}, make_args, num_tokens=NUM_TOKENS,
                            splitting_ops=SPLITTING_OPS)


def test_mkb_attn_step_subgraph_inputs_match_the_served_path(step_env):
    _check(step_env, mkb_backbone.begin_step)


def test_allocated_residual_is_caught(step_env):
    """Negative control: the pre-fix res0 = torch.zeros((T, H)) lifts the symbolic T as an extra graph input."""

    def pre_fix(inner, positions, like):
        step = mkb_backbone.begin_step(inner, positions, like)
        step["res0"] = torch.zeros((positions.shape[0], like.shape[-1]), dtype=like.dtype, device=like.device)
        return step

    with pytest.raises(AssertionError, match="placeholder lists differ"):
        _check(step_env, pre_fix)


# ---- ATTN_KIND=c32ns: _ns_begin_step (the padded non-split prologue op, NS_META_IN order) ---------------------------

_N_OUT_NS = len(mkb_backbone.NS_PLAN_OUT)
_lib.define("prologue_ns(Tensor[] meta) -> Tensor[]")


@torch.library.impl(_lib, "prologue_ns", "CompositeExplicitAutograd")
def _prologue_ns(meta):
    return [torch.zeros(4, dtype=torch.int32) for _ in range(_N_OUT_NS)]


@torch.library.register_fake("mkb_attn_placeholder_test::prologue_ns")
def _prologue_ns_fake(meta):
    # the real op's fake: static T = MAX_TOKENS sizes, never positions' (symbolic) size
    return [torch.empty(4, dtype=torch.int32) for _ in range(_N_OUT_NS)]


def _prologue_ns_op(*meta):
    return torch.ops.mkb_attn_placeholder_test.prologue_ns(list(meta))


def _fake_inner_ns(prologue_op=_prologue_ns_op):
    inner, attn = _fake_inner()
    attn.register_buffer("hadamard", torch.ones(8, 8), persistent=False)
    attn.scale_cache = torch.nn.Module()
    attn.scale_cache.kv_cache = torch.zeros(4, 8, 4)
    plan = mkb_backbone.plan_of(inner)
    plan.attn_kind = "c32ns"
    plan.prologue_op = prologue_op
    return inner, attn


def _check_ns(md, begin_step, prologue_op=_prologue_ns_op):
    inner, attn = _fake_inner_ns(prologue_op)
    names = mkb_backbone.NS_PLAN_OUT

    def mkb(positions, like, qkv):
        step = begin_step(inner, positions, like)
        p = step["p"]
        qkv = SPLIT(qkv)
        out = ATTN(qkv, attn.kv_cache.kv_cache, [p[nm] for nm in names])
        return out + like

    def served(positions, like, qkv):
        po = _prologue_ns_op(md.seq_lens, md.block_tables, md.query_start_loc, md.request_distribution, positions,
                             attn.dcp_rank, attn.rotary_emb._match_cos_sin_cache_dtype(like), attn.hadamard,
                             attn.kv_cache.kv_cache, attn.index_cache.kv_cache, attn.scale_cache.kv_cache)
        p = dict(zip(names, po))
        qkv = SPLIT(qkv)
        return ATTN(qkv, attn.kv_cache.kv_cache, [p[nm] for nm in names]) + like

    def make_args(t):
        return (torch.zeros(t, dtype=torch.int64), torch.ones(t, H), torch.ones(t, 3 * H))

    assert_same_placeholders({"served": served, "mkb": mkb}, make_args, num_tokens=NUM_TOKENS + (96, 224),
                            splitting_ops=SPLITTING_OPS)


def test_c32ns_step_subgraph_inputs_match_the_served_path(step_env):
    _check_ns(step_env, mkb_backbone.begin_step)


def test_c32ns_t_sized_operand_is_caught(step_env):
    """Negative control: a begin_step that hands the prologue a T-sized allocation lifts the symbolic T."""

    def pre_fix(inner, positions, like):
        plan = mkb_backbone.plan_of(inner)
        step = mkb_backbone.begin_step(inner, positions, like)
        step["p"] = dict(step["p"], small_ok=torch.zeros((positions.shape[0],), dtype=torch.int32))
        assert plan.attn_kind == "c32ns"
        return step

    with pytest.raises(AssertionError, match="placeholder lists differ"):
        _check_ns(step_env, pre_fix)
