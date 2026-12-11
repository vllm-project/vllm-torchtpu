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
"""Kernel A (mega_moe) gives the decoder subgraph the served path's inputs.

shape_variants hands a compile range between the served trace and the Kernel A
trace only when the split subgraph's input lists match, and those follow first
use. j-729a23fd failed warmup on artifact_compile_range_4_4_subgraph_0: the
Kernel A trace sliced the padding mask ahead of the op, so the bool buffer's
first use moved ahead of the post-attention norm weight. This checks the
Kernel A forward against a stand-in for the served path that reads the same
operands in the served order (the mask, sliced, right after the router's
correction bias), at the c16 decode buckets up to Kernel A's 48 rows, with
tests/utils/placeholder_signature.py. It fails on the pre-fix forward
(9b1d8e71b8) and passes on the fix (6895c8c86b).

j-af859c42 and j-4be79e33 (c16 env, TPU_MOE_REPLICA_ASSIGN_MOVES=1) failed the
same way at 57 positions: Kernel A passed the [128, 2] copies table where the
served to_physical reads the [32] move table. The replica table is now checked
in each replica-assign mode, with the pre-fix pick as a negative control.
"""

import pytest
import torch

from tests.utils.placeholder_signature import assert_same_placeholders
from vllm_torchtpu.models.minimax_m3.moe import ROUTER_BF16

mega_moe = pytest.importorskip("vllm_torchtpu.models.minimax_m3.mega_moe")

H, E = 16, 4

_lib = torch.library.Library("mega_moe_placeholder_test", "DEF")
_lib.define("op(Tensor x, Tensor r, Tensor[] rest) -> (Tensor, Tensor)")


@torch.library.impl(_lib, "op", "CompositeExplicitAutograd")
def _fake_mega_op(x, r, rest):
    return x.clone(), r.clone()


OP = torch.ops.mega_moe_placeholder_test.op


def _fake_layer():
    """The parts of a MiniMax-M3 decoder layer that mega_moe.forward reads."""

    class Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.o_proj = torch.nn.Module()
            self.o_proj.reduce_results = True
            self.w = torch.nn.Parameter(torch.ones(H, H), requires_grad=False)

        def forward(self, positions, x):
            return x @ self.w

    def p(*shape, dtype=torch.float32):
        return torch.nn.Parameter(torch.ones(*shape, dtype=dtype), requires_grad=False)

    layer = torch.nn.Module()
    layer.self_attn = Attn()
    layer.post_attention_layernorm = torch.nn.Module()
    layer.post_attention_layernorm.weight = p(H)
    moe = torch.nn.Module()
    moe.gate = torch.nn.Module()
    moe.gate.weight = p(E, H)
    moe.e_score_correction_bias = p(E)
    moe.shared_experts = torch.nn.Module()
    for name in ("gate_up_proj", "down_proj"):
        lin = torch.nn.Module()
        lin.weight, lin.weight_scale = p(H, H), p(H)
        setattr(moe.shared_experts, name, lin)
    routed = torch.nn.Module()
    for name in (
        "w13_weight",
        "w2_weight",
        "w13_weight_scale",
        "w2_weight_scale",
        "_tpd_w",
        "_tpd_s",
    ):
        setattr(routed, name, p(2, 2))
    # The three replica buffers moe_redundant.install registers, each its own
    # shape so a swap shows in the placeholder list (served shapes: _rx_copies
    # [128, 2], _rx_moves [32]).
    routed._rx_plan = object()
    routed._rx_copies = torch.zeros(E, 2, dtype=torch.int32)
    routed._rx_copies_flat = torch.zeros(E * 4, dtype=torch.int32)
    routed._rx_moves = torch.zeros(3, dtype=torch.int32)
    moe.experts = torch.nn.Module()
    moe.experts.routed_experts = routed
    layer.block_sparse_moe = moe
    layer.__dict__[mega_moe.OP_ATTR] = lambda x, r, *rest: OP(x, r, list(rest))
    return layer


@pytest.fixture
def padded_step(monkeypatch):
    import vllm.distributed

    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed import pallas_all_reduce
    from vllm_torchtpu.layers.adapter import token_padding

    rank = torch.zeros(1, 1, dtype=torch.int32)
    group = torch.nn.Module()
    group.ranks = [0]
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: group)
    monkeypatch.setattr(pallas_all_reduce, "armed_rank", lambda ranks: rank)
    monkeypatch.setattr(envs, "TPU_MOE_NVFP4_SKIP_PADDED", True, raising=False)
    monkeypatch.setattr(envs, "TPU_MOE_SKIP_PADDED_TOKENS", True, raising=False)
    state = token_padding.TokenPaddingState.create(64, "cpu")
    monkeypatch.setattr(token_padding, "_padding_state", state)
    return token_padding


# The buffer moe_redundant.to_physical reads on TPU per replica-assign mode.
_SERVED_TABLE = {"plain": "_rx_copies", "fast": "_rx_copies_flat", "moves": "_rx_moves"}


def _set_mode(monkeypatch, mode):
    from vllm_torchtpu.layers.adapter import moe_redundant

    monkeypatch.setattr(moe_redundant, "FAST", mode == "fast")
    monkeypatch.setattr(moe_redundant, "MOVES", mode == "moves")


def _check(token_padding, mode, gate_bf16=False, kernel_reads_f32=False, stacked=False,
           norm_stack=False, served_reads_buffer=False, shared_stacked=False):
    import vllm.distributed

    from vllm_torchtpu.distributed import pallas_all_reduce
    from vllm_torchtpu.layers.adapter import mkb_layout, moe_tp_dense
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    layer = _fake_layer()
    def post_norm_w():
        return layer.post_attention_layernorm.weight

    if norm_stack:
        # TPU_MINIMAX_M3_NORM_STACK: the hoisted post-attention weight is a row
        # of a stack shared with another layer's norm; both paths read the row.
        root = torch.nn.Module()
        root.a, root.b = layer.post_attention_layernorm, torch.nn.Module()
        for m in (root.a, root.b):
            m.register_buffer(norm_hoist._WEIGHT, torch.full((H,), 2.0), persistent=False)
        assert norm_hoist.stack(root) == 2
        def post_norm_w():
            if served_reads_buffer:  # negative control: the pre-stack read
                return getattr(root.a, norm_hoist._WEIGHT)
            return norm_hoist.hoisted_weight(root.a)
    moe = layer.block_sparse_moe
    shared, routed = moe.shared_experts, moe.experts.routed_experts
    if stacked:
        # TPU_MINIMAX_M3_MK_BACKBONE: the EP and TP-dense tensors become rows of [L, ...] stacks; the served path
        # (nvfp4 apply / moe_tp_dense stacked op) reads the stacks, experts_start, the layer row, then tw / ts.
        mkb_layout.restack_ep([routed])
        mkb_layout.restack_ka([routed])
    if shared_stacked:
        # XLA_STACKS=shared: the served shared expert reads the static slice S[row] (a node on the stack); Kernel A
        # takes the whole stacks, so each stack is still first read at the same place.
        mkb_layout.restack_linears("sh_gu", [shared.gate_up_proj])
        mkb_layout.restack_linears("sh_dn", [shared.down_proj])
    if gate_bf16:
        # TPU_MINIMAX_M3_MEGA_MOE_OPTS=gate_bf16 at arm time: the served router
        # (MiniMaxM3MoE._router_logits) reads the registered bf16 copy.
        mega_moe.persist_bf16_router(moe)
    served_gate = moe.gate._buffers[ROUTER_BF16] if gate_bf16 else moe.gate.weight
    if kernel_reads_f32:  # negative control: Kernel A keeps the f32 weight
        moe.gate._buffers.pop(ROUTER_BF16)

    def served(positions, x, residual):
        # The stock decoder: attention, then the norm, the router (gate
        # weight, correction bias), then token_padding slices the mask, then
        # the experts. Each operand's first read is a node, in that order.
        partial = layer.self_attn(positions, x)
        rank = pallas_all_reduce.armed_rank(vllm.distributed.get_tp_group().ranks)
        # The norm row (NORM_STACK: a slice node of the stack) is read up front, as Kernel A's wrapper reads it
        # before the op that first uses the residual; the rest lazily, in order (XLA_STACKS=shared: a property
        # slice of the stack is a node, and Kernel A takes those stacks as op operands after the residual).
        pnw = post_norm_w()
        first_reads = [
            lambda: residual,
            lambda: rank,
            lambda: pnw,
            lambda: served_gate,
            lambda: shared.gate_up_proj.weight,
            lambda: shared.gate_up_proj.weight_scale,
            lambda: shared.down_proj.weight,
            lambda: shared.down_proj.weight_scale,
            lambda: moe.e_score_correction_bias,
        ]
        touched = [read() * 1 for read in first_reads]
        mask = token_padding._padding_state.get_local_padding_mask(partial.shape[0])
        start = torch.zeros((), dtype=torch.int32, device=partial.device)
        out, res = OP(
            partial,
            touched[0],
            [
                *touched[1:],
                mask,
                getattr(routed, _SERVED_TABLE[mode]),
                *(
                    (*mkb_layout.ep_operands(routed), start, mkb_layout.layer_operand(routed))
                    if stacked
                    else (routed.w13_weight, routed.w2_weight, routed.w13_weight_scale, routed.w2_weight_scale,
                          start)
                ),
                *moe_tp_dense.operands(routed),
            ],
        )
        return out, res

    def kernel_a(positions, x, residual):
        return mega_moe.forward(layer, positions, x, residual, None)

    def make_args(t):
        return (torch.zeros(t, dtype=torch.int64), torch.ones(t, H), torch.ones(t, H))

    assert_same_placeholders(
        {"served": served, "kernel_a": kernel_a}, make_args, num_tokens=(4, 8, 24, 40, 48)
    )
    assert layer.self_attn.o_proj.reduce_results is True


@pytest.mark.parametrize("mode", ["plain", "moves"])
def test_stacked_layout_subgraph_inputs_match_the_served_path(padded_step, monkeypatch, mode):
    """TPU_MINIMAX_M3_MK_BACKBONE: with the EP and TP-dense groups restacked, Kernel A still takes the served path's
    inputs in its order (stacks, experts_start, layer row, TP-dense stacks)."""
    from vllm_torchtpu.layers.adapter import mkb_layout

    mkb_layout.reset()
    try:
        _set_mode(monkeypatch, mode)
        _check(padded_step, mode, stacked=True)
    finally:
        mkb_layout.reset()


@pytest.mark.parametrize("mode", ["plain", "moves"])
def test_shared_stacked_subgraph_inputs_match_the_served_path(padded_step, monkeypatch, mode):
    """TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS=shared: the shared-expert weight + scale stacks keep the served
    path's input order (Kernel A takes them whole, the served linears read a static slice)."""
    from vllm_torchtpu.layers.adapter import mkb_layout

    mkb_layout.reset()
    try:
        _set_mode(monkeypatch, mode)
        _check(padded_step, mode, stacked=True, shared_stacked=True)
    finally:
        mkb_layout.reset()


@pytest.mark.parametrize("mode", ["plain", "fast", "moves"])
def test_kernel_a_subgraph_inputs_match_the_served_path(padded_step, monkeypatch, mode):
    _set_mode(monkeypatch, mode)
    _check(padded_step, mode)


def test_flat_table_under_moves_is_caught(padded_step, monkeypatch):
    """Negative control: the pre-fix pick (_rx_copies_flat, else _rx_copies)
    under TPU_MOE_REPLICA_ASSIGN_MOVES, as in the c16 env of j-af859c42 and
    j-4be79e33 ([128, 2] where the served subgraph has the [32] move table)."""
    from vllm_torchtpu.layers.adapter import moe_redundant

    _set_mode(monkeypatch, "moves")

    def pre_fix(layer):
        rx = getattr(layer, "_rx_copies_flat", None)
        return rx if rx is not None else getattr(layer, "_rx_copies", None)

    monkeypatch.setattr(moe_redundant, "served_table", pre_fix)
    with pytest.raises(AssertionError, match="placeholder lists differ"):
        _check(padded_step, "moves")


@pytest.fixture
def stacks(monkeypatch):
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    monkeypatch.setattr(norm_hoist, "_STACKS", {})


def test_norm_stack_subgraph_inputs_match_the_served_path(padded_step, monkeypatch, stacks):
    """TPU_MINIMAX_M3_NORM_STACK: Kernel A and the served path read the same stacked norm row."""
    _set_mode(monkeypatch, "moves")
    _check(padded_step, "moves", gate_bf16=True, norm_stack=True)


def test_norm_stack_served_on_buffer_is_caught(padded_step, monkeypatch, stacks):
    """Negative control: Kernel A on the stack while the served path keeps the per-module buffer."""
    _set_mode(monkeypatch, "moves")
    with pytest.raises(AssertionError, match="placeholder lists differ"):
        _check(padded_step, "moves", gate_bf16=True, norm_stack=True, served_reads_buffer=True)


def test_gate_bf16_subgraph_inputs_match_the_served_path(padded_step, monkeypatch):
    """gate_bf16: both branches read the same bf16 router copy, so the lists stay identical over the buckets."""
    _set_mode(monkeypatch, "moves")
    _check(padded_step, "moves", gate_bf16=True)


def test_gate_bf16_kernel_on_f32_weight_is_caught(padded_step, monkeypatch):
    """Negative control: the served router on the bf16 copy while Kernel A takes the f32 weight."""
    _set_mode(monkeypatch, "moves")
    with pytest.raises(AssertionError, match="placeholder lists differ"):
        _check(padded_step, "moves", gate_bf16=True, kernel_reads_f32=True)


def test_opts_flag_keeps_placeholders(padded_step, monkeypatch):
    """TPU_MINIMAX_M3_MEGA_MOE_OPTS changes only the kernel's statics: the torch subgraph's inputs are the same
    with it off and on."""
    from tests.utils.placeholder_signature import assert_flag_keeps_placeholders

    _set_mode(monkeypatch, "moves")
    layer = _fake_layer()

    def kernel_a(positions, x, residual):
        return mega_moe.forward(layer, positions, x, residual, None)

    def make_args(t):
        return (torch.zeros(t, dtype=torch.int64), torch.ones(t, H), torch.ones(t, H))

    assert_flag_keeps_placeholders(kernel_a, make_args, "TPU_MINIMAX_M3_MEGA_MOE_OPTS", monkeypatch,
                                   num_tokens=(4, 8, 24), values=("", "gate_pre,shot1,shot2", "gate_bf16", "hier24+gate_bf16",
                                                                     "gate_bf16+norank+dsc", "norank+sdb+dsc+dbc",
                                                                     "gate_bf16+wdma_ar1", "gate_bf16+wdma_bar+norank+dsc",
                                                                     "gate_bf16+wdma+norank+dsc"))


def test_opts_parse(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MEGA_MOE_OPTS", "shot2, gate_pre,shot2", raising=False)
    assert mega_moe.options() == ("gate_pre", "shot2")
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MEGA_MOE_OPTS", "hier24+gate_bf16", raising=False)
    assert mega_moe.options() == ("gate_bf16", "hier24")
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MEGA_MOE_OPTS", "hier24,gate_bf16+shot1", raising=False)
    assert mega_moe.options() == ("gate_bf16", "hier24", "shot1")
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MEGA_MOE_OPTS", "gate_bf16+norank+dsc", raising=False)
    assert mega_moe.options() == ("dsc", "gate_bf16", "norank")
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MEGA_MOE_OPTS", "wdma_ar1+gate_bf16", raising=False)
    assert mega_moe.options() == ("gate_bf16", "wdma_ar1")
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MEGA_MOE_OPTS", "gatepre", raising=False)
    with pytest.raises(ValueError, match="unknown"):
        mega_moe.options()
