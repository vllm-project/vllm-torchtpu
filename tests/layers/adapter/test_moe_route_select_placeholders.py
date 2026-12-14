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
"""`moe_route_select` keeps the compiled subgraph's placeholder list aligned
with the non-kernel NVFP4 MoE routing chain (tests/utils/placeholder_signature.py).

Shape-specialized warmup hands compiled buckets between traces (e.g. a small
bucket that takes `moe_route_select` and a large bucket that takes
`moe_routing.route` + `token_padding` + `moe_redundant.to_physical` +
`fused_moe_gmm`) only when every subgraph's inputs appear in the same first-use
order:

    gate -> shared_experts -> e_score_correction_bias -> local_padding_mask ->
    _rx_moves -> w13_weight -> w2_weight -> w13_weight_scale ->
    w2_weight_scale -> _experts_start.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tests.utils.placeholder_signature import compare, trace_placeholders

moe_redundant = pytest.importorskip("vllm_torchtpu.layers.adapter.moe_redundant")
moe_route_select = pytest.importorskip("vllm_torchtpu.layers.adapter.moe_route_select")
nvfp4_mod = pytest.importorskip("vllm_torchtpu.layers.adapter.quantization.nvfp4")
token_padding = pytest.importorskip("vllm_torchtpu.layers.adapter.token_padding")

EP, LOCAL, REDUNDANT, TOPK, H = 8, 16, 2, 4, 64
E = EP * LOCAL
SLOTS = LOCAL + REDUNDANT

_lib = torch.library.Library("moe_route_select_placeholder_test", "DEF")
_lib.define("attn_cut(Tensor x) -> Tensor")
_lib.define("mrs_noplan(Tensor[] args) -> (Tensor, Tensor)")
_lib.define("mrs_plan(Tensor[] args) -> (Tensor, Tensor, Tensor, Tensor)")
_lib.define("gmm(Tensor x, Tensor[] args) -> Tensor")
_lib.define("moves(Tensor ids, Tensor mv) -> Tensor")


@torch.library.impl(_lib, "attn_cut", "Meta")
def _attn_cut(x):
    return torch.empty_like(x)


@torch.library.impl(_lib, "mrs_noplan", "Meta")
def _mrs_noplan(args):
    first = args[0]
    return (
        first.new_empty((first.shape[0], TOPK), dtype=torch.bfloat16),
        first.new_empty((first.shape[0], TOPK), dtype=torch.int32),
    )


@torch.library.impl(_lib, "mrs_plan", "Meta")
def _mrs_plan(args):
    first = args[0]
    t = first.shape[0]
    return (
        first.new_empty((SLOTS,), dtype=torch.int32),
        first.new_empty((TOPK, t), dtype=torch.int32),
        first.new_empty((t, TOPK), dtype=torch.bfloat16),
        first.new_empty((1,), dtype=torch.int32),
    )


@torch.library.impl(_lib, "gmm", "Meta")
def _gmm(x, args):
    return torch.empty_like(x)


@torch.library.impl(_lib, "moves", "Meta")
def _moves(ids, mv):
    return torch.empty_like(ids)


_OPS = torch.ops.moe_route_select_placeholder_test
_SPLITTING_OPS = ("moe_route_select_placeholder_test::attn_cut",)


class _FakeNvfp4Layer(torch.nn.Module):
    """Minimal RoutedExperts + sibling gate/shared weights matching MiniMax-M3."""

    def __init__(self, plan):
        super().__init__()
        self.moe_config = SimpleNamespace(experts_per_token=TOPK)
        self.scoring_func = "sigmoid"
        self.renormalize = True
        self.routed_scaling_factor = 1.0
        self.custom_routing_function = None
        self.use_grouped_topk = False
        self.num_expert_group = 1
        self.topk_group = 1

        def param(*shape, dtype):
            return torch.nn.Parameter(
                torch.empty(*shape, dtype=dtype, device="meta"), requires_grad=False
            )

        self.gate_weight = param(E, H, dtype=torch.bfloat16)
        self.shared_gu_w = param(32, H, dtype=torch.bfloat16)
        self.shared_dn_w = param(H, 32, dtype=torch.bfloat16)
        self.shared_dn_s = param(H, dtype=torch.float32)
        self.e_score_correction_bias = param(E, dtype=torch.float32)
        self.w13_weight = param(SLOTS, H, 128, dtype=torch.float4_e2m1fn_x2)
        self.w2_weight = param(SLOTS, 64, H, dtype=torch.float4_e2m1fn_x2)
        self.w13_weight_scale = param(SLOTS, 1, 128, dtype=torch.float32)
        self.w2_weight_scale = param(SLOTS, 1, H, dtype=torch.float32)
        self.register_buffer(
            "_rx_moves", torch.empty(32, dtype=torch.int32, device="meta")
        )
        self.register_buffer(
            "_experts_start", torch.empty((), dtype=torch.int32, device="meta")
        )
        self._rx_plan = plan
        self.__dict__["_route_gate"] = self.gate_weight


def _make_method():
    method = object.__new__(nvfp4_mod.VllmNvfp4MoEMethod)
    method._tpu_activation_str = "swigluoai_uninterleave"
    method._use_adaptive_fused_moe = False
    return method


def _make_args(t: int):
    return (torch.empty((t, H), dtype=torch.bfloat16, device="meta"),)


@pytest.fixture
def env_setup(monkeypatch):
    from vllm.distributed import parallel_state as ps

    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed import pcp
    from vllm_torchtpu.layers.adapter import (
        dense_fp4_dual,
        fused_moe_ep,
        moe_permute,
        moe_route_trace,
        moe_routing,
        moe_tp_dense,
    )
    from vllm_torchtpu.layers.core import fused_moe_gmm as core_gmm

    plan = moe_redundant.compute_placement(E, EP, REDUNDANT)
    layers = [_FakeNvfp4Layer(plan), _FakeNvfp4Layer(plan)]
    statics = moe_route_select._op_statics(layers[0])
    op_calls: list[tuple[bool, int]] = []

    def make_op(router: bool, groups: int):
        def call(*args):
            op_calls.append((router, groups))
            op = _OPS.mrs_plan if groups else _OPS.mrs_noplan
            return op(list(args))

        return call

    fake_ops = {
        statics + (r, g): make_op(r, g) for r in (False, True) for g in (0, SLOTS)
    }
    monkeypatch.setattr(moe_route_select, "_ops", fake_ops)
    monkeypatch.setattr(moe_route_select, "FOLD", True)
    monkeypatch.setattr(core_gmm, "route_plan_fold_tokens", lambda *a, **kw: True)
    monkeypatch.setattr(dense_fp4_dual, "dual_operands", lambda layer: None)
    monkeypatch.setattr(moe_tp_dense, "active", lambda layer: False)
    monkeypatch.setattr(moe_permute, "ENABLED", False)
    monkeypatch.setattr(moe_route_trace, "ENABLED", False)
    monkeypatch.setattr(moe_redundant, "ENABLED", True)
    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", "torch")
    monkeypatch.setattr(envs, "TPU_MOE_NVFP4_SKIP_PADDED", True, raising=False)
    monkeypatch.setattr(envs, "TPU_MOE_SKIP_PADDED_TOKENS", True, raising=False)
    monkeypatch.setattr(
        nvfp4_mod, "enable_pipelined_collective_and_compute", lambda: False
    )
    monkeypatch.setattr(fused_moe_ep, "fused_moe_ep_supported", lambda self: False)

    def fake_to_physical(layer, topk_ids, topk_weights):
        ids = torch.where(topk_weights != 0, topk_ids, torch.full_like(topk_ids, -1))
        return _OPS.moves(ids.to(torch.int32), layer._rx_moves)

    def fake_gmm(
        *,
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        experts_start,
        fold_plan=None,
        shared_act=None,
        shared_w=None,
        shared_scale=None,
        **kwargs,
    ):
        operands = [w1, w2, w1_scale, w2_scale, topk_weights, topk_ids, experts_start]
        if shared_act is not None:
            operands.extend([shared_act, shared_w, shared_scale])
        if fold_plan is not None:
            operands.extend(fold_plan)
        return _OPS.gmm(hidden_states, operands)

    monkeypatch.setattr(moe_redundant, "to_physical", fake_to_physical)
    monkeypatch.setattr(nvfp4_mod, "fused_moe_gmm", fake_gmm)
    monkeypatch.setattr(nvfp4_mod, "fused_moe_gmm_shared", fake_gmm)
    monkeypatch.setattr(ps, "get_dp_group", lambda: None)
    monkeypatch.setattr(pcp, "get_pcp_group", lambda: None)

    state = token_padding.TokenPaddingState.create(8192, "meta")
    monkeypatch.setattr(token_padding, "_padding_state", state)
    return _make_method(), layers, op_calls


def _trace_variant(
    method,
    layers,
    *,
    label: str,
    use_mrs: bool,
    router: bool,
    want_plan: bool,
    shared_combine: bool,
    splitting_ops: tuple[str, ...],
    monkeypatch,
):
    from vllm_torchtpu.layers.adapter import moe_routing

    monkeypatch.setattr(moe_route_select, "applies", lambda layer, h, r: use_mrs)
    monkeypatch.setattr(moe_route_select, "_router_applies", lambda layer, h, r: router)
    monkeypatch.setattr(moe_route_select, "FOLD", want_plan)

    def forward(x):
        for layer in layers:
            x = _OPS.attn_cut(x)
            router_logits = torch.nn.functional.linear(
                x.float(), layer.gate_weight.float()
            )
            if shared_combine:
                shared_act = x @ layer.shared_gu_w.T
                shared_w = layer.shared_dn_w.view(layer.shared_dn_w.shape)
                shared_s = layer.shared_dn_s.view(layer.shared_dn_s.shape)
                if use_mrs:
                    x = method.apply_monolithic_shared(
                        layer, x, router_logits, shared_act, shared_w, shared_s
                    )
                else:
                    picks = moe_routing.route(layer, x, router_logits)
                    x = method.apply_monolithic_shared(
                        layer, x, None, shared_act, shared_w, shared_s, picks=picks
                    )
            else:
                shared = (
                    (x @ layer.shared_gu_w.T) @ layer.shared_dn_w.T * layer.shared_dn_s
                ).to(x.dtype)
                x = shared + method.apply_monolithic(layer, x, router_logits)
        return x

    return trace_placeholders(
        forward, _make_args, (16, 64), splitting_ops=splitting_ops, label=label
    )


def _assert_traces_match(ref, others):
    problems = [p for p in (compare(ref, t) for t in others) if p]
    assert not problems, "placeholder lists differ:\n" + "\n".join(problems)


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("want_plan", [False, True])
@pytest.mark.parametrize("splitting_ops", [(), _SPLITTING_OPS])
def test_moe_route_select_matches_served_chain_placeholders(
    env_setup, monkeypatch, router, want_plan, splitting_ops
):
    """Every `moe_route_select` mode keeps the exact placeholder list of both
    the non-kernel `apply_monolithic` chain and `route_before_gather` +
    `apply_monolithic_shared` across multiple NVFP4 layers."""
    method, layers, op_calls = env_setup
    chain = _trace_variant(
        method,
        layers,
        label="chain",
        use_mrs=False,
        router=False,
        want_plan=False,
        shared_combine=False,
        splitting_ops=splitting_ops,
        monkeypatch=monkeypatch,
    )
    shared_chain = _trace_variant(
        method,
        layers,
        label="shared_in_combine",
        use_mrs=False,
        router=False,
        want_plan=False,
        shared_combine=True,
        splitting_ops=splitting_ops,
        monkeypatch=monkeypatch,
    )
    assert not op_calls
    mrs_shared = _trace_variant(
        method,
        layers,
        label="shared_in_combine_mrs",
        use_mrs=True,
        router=router,
        want_plan=False,
        shared_combine=True,
        splitting_ops=splitting_ops,
        monkeypatch=monkeypatch,
    )
    assert (router, 0) in op_calls
    op_calls.clear()
    mrs = _trace_variant(
        method,
        layers,
        label="moe_route_select",
        use_mrs=True,
        router=router,
        want_plan=want_plan,
        shared_combine=False,
        splitting_ops=splitting_ops,
        monkeypatch=monkeypatch,
    )
    assert (router, 0) in op_calls
    assert ((router, SLOTS) in op_calls) == want_plan
    _assert_traces_match(chain[0], chain[1:] + shared_chain + mrs_shared + mrs)


def test_moe_route_select_without_padding_state_matches_chain(env_setup, monkeypatch):
    """When no TokenPaddingState is installed, both paths omit the mask buffer."""
    method, layers, op_calls = env_setup
    monkeypatch.setattr(token_padding, "_padding_state", None)
    chain = _trace_variant(
        method,
        layers,
        label="chain",
        use_mrs=False,
        router=False,
        want_plan=False,
        shared_combine=False,
        splitting_ops=_SPLITTING_OPS,
        monkeypatch=monkeypatch,
    )
    mrs = _trace_variant(
        method,
        layers,
        label="moe_route_select",
        use_mrs=True,
        router=True,
        want_plan=True,
        shared_combine=False,
        splitting_ops=_SPLITTING_OPS,
        monkeypatch=monkeypatch,
    )
    assert (True, SLOTS) in op_calls
    _assert_traces_match(chain[0], chain[1:] + mrs)


@pytest.mark.parametrize(
    "defect", ["padding_before_bias", "experts_start_before_weights"]
)
def test_misordered_route_operands_are_caught(env_setup, monkeypatch, defect):
    """Negative controls: slicing `local_padding_mask` ahead of
    `e_score_correction_bias`, or passing `_experts_start` ahead of the routed
    expert weights, is caught on CPU."""
    method, layers, _ = env_setup
    chain = _trace_variant(
        method,
        layers,
        label="chain",
        use_mrs=False,
        router=False,
        want_plan=False,
        shared_combine=False,
        splitting_ops=_SPLITTING_OPS,
        monkeypatch=monkeypatch,
    )

    def buggy_route(layer, x, router_logits, want_plan=True):
        statics = moe_route_select._op_statics(layer)
        if defect == "padding_before_bias":
            padding = token_padding.local_padding_mask(router_logits.shape[0]).to(
                torch.int32
            )
            bias = layer.e_score_correction_bias.float()
            tail = (
                layer._rx_moves,
                layer.w13_weight,
                layer.w2_weight,
                layer.w13_weight_scale,
                layer.w2_weight_scale,
                layer._experts_start,
            )
        else:
            bias = layer.e_score_correction_bias.float()
            padding = token_padding.local_padding_mask(router_logits.shape[0]).to(
                torch.int32
            )
            tail = (layer._rx_moves, layer._experts_start)
        args = (x, layer.__dict__["_route_gate"], bias, padding, *tail)
        plan = tuple(moe_route_select._ops[statics + (True, SLOTS)](*args))
        weights, ids = moe_route_select._ops[statics + (True, 0)](*args)
        return weights, ids, plan

    monkeypatch.setattr(moe_route_select, "route", buggy_route)
    buggy = _trace_variant(
        method,
        layers,
        label=defect,
        use_mrs=True,
        router=True,
        want_plan=True,
        shared_combine=False,
        splitting_ops=_SPLITTING_OPS,
        monkeypatch=monkeypatch,
    )
    with pytest.raises(AssertionError, match="placeholder lists differ"):
        _assert_traces_match(chain[0], buggy)
