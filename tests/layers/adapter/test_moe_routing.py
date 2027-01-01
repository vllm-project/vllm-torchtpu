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
"""Unit tests for vllm_torchtpu.layers.adapter.moe_routing helpers."""

import functools
import sys
import types
from types import SimpleNamespace

import pytest
from model_features_test_utils import turn_on

from vllm_torchtpu.layers.adapter import moe_routing


def _make_layer(*, use_ep, ep_size=1, ep_rank=0, global_num_experts=0):
    return SimpleNamespace(
        moe_config=SimpleNamespace(
            moe_parallel_config=SimpleNamespace(use_ep=use_ep),
            ep_size=ep_size,
            ep_rank=ep_rank,
        ),
        global_num_experts=global_num_experts,
    )


# (ep_size, global_num_experts) -- mix of divisible and non-divisible cases,
# plus the production sizes we actually ship (Qwen3-30B: 128, Qwen3-480B: 160).
@pytest.mark.parametrize(
    "ep_size,global_num_experts",
    [
        (2, 8),
        (2, 9),
        (4, 18),
        (4, 33),
        (8, 128),
        (8, 160),
    ],
)
def test_get_experts_start_matches_determine_expert_map(ep_size, global_num_experts):
    """Parity against vLLM's linear-placement contract for every rank."""
    determine_expert_map = pytest.importorskip(
        "vllm.model_executor.layers.fused_moe.expert_map_manager"
    ).determine_expert_map
    for ep_rank in range(ep_size):
        _, expert_map, _ = determine_expert_map(
            ep_size=ep_size,
            ep_rank=ep_rank,
            global_num_experts=global_num_experts,
            expert_placement_strategy="linear",
        )
        owned = (expert_map >= 0).nonzero(as_tuple=True)[0]
        expected = int(owned[0].item()) if owned.numel() else 0
        actual = moe_routing.get_experts_start(
            _make_layer(
                use_ep=True,
                ep_size=ep_size,
                ep_rank=ep_rank,
                global_num_experts=global_num_experts,
            )
        )
        assert actual == expected, (
            f"ep_size={ep_size} ep_rank={ep_rank} "
            f"global_num_experts={global_num_experts}: "
            f"expected experts_start={expected}, got {actual}"
        )


def test_get_experts_start_returns_none_without_ep():
    assert moe_routing.get_experts_start(_make_layer(use_ep=False)) is None


def test_validate_linear_ep_placement_accepts_linear():
    moe_routing.validate_linear_ep_placement(
        SimpleNamespace(expert_placement_strategy="linear")
    )


def test_validate_linear_ep_placement_requires_declared_strategy():
    # An object that never declares its placement must fail loudly, not be
    # assumed linear.
    with pytest.raises(AttributeError):
        moe_routing.validate_linear_ep_placement(SimpleNamespace())


def test_validate_linear_ep_placement_rejects_round_robin():
    with pytest.raises(NotImplementedError, match="linear EP placement"):
        moe_routing.validate_linear_ep_placement(
            SimpleNamespace(expert_placement_strategy="round_robin")
        )


def _routing_layer(
    topk=10,
    renormalize=True,
    *,
    use_grouped_topk=False,
    num_expert_group=None,
    topk_group=None,
    scoring_func="softmax",
    e_score_correction_bias=None,
    routed_scaling_factor=1.0,
):
    return SimpleNamespace(
        use_grouped_topk=use_grouped_topk,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        renormalize=renormalize,
        scoring_func=scoring_func,
        custom_routing_function=None,
        e_score_correction_bias=e_score_correction_bias,
        routed_scaling_factor=routed_scaling_factor,
        moe_config=SimpleNamespace(experts_per_token=topk),
        capture_fn=None,
        _tpu_routing_counts=None,
    )


def test_router_topk_env_defaults_to_rowmax():
    import vllm_torchtpu.envs as envs

    assert envs.environment_variables["TPU_MOE_ROUTER_TOPK"]() == "rowmax"


def test_router_topk_env_rejects_unknown_value(monkeypatch):
    import vllm_torchtpu.envs as envs

    monkeypatch.setenv("TPU_MOE_ROUTER_TOPK", "approx")
    with pytest.raises(ValueError, match="TPU_MOE_ROUTER_TOPK"):
        envs.environment_variables["TPU_MOE_ROUTER_TOPK"]()


def test_select_experts_rowmax_matches_sort(monkeypatch):
    """The gate is behaviour-preserving on tie-free data, end to end."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    hidden = torch.randn(64, 8, dtype=torch.bfloat16)
    logits = torch.randn(64, 512)
    layer = _routing_layer()

    def run():
        return moe_routing.select_experts(
            hidden_states=hidden,
            router_logits=logits,
            topk=10,
            renormalize=True,
            scoring_fn="softmax",
            layer=layer,
        )

    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", "sort")
    ref_w, ref_i = run()
    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", "rowmax")
    got_w, got_i = run()

    assert got_w.dtype == ref_w.dtype and got_i.dtype == torch.int32
    assert torch.equal(got_w, ref_w)
    assert torch.equal(got_i, ref_i.to(torch.int32))


@pytest.mark.parametrize("impl", ["rowmax", "sort"])
def test_select_experts_bias_weights_match_gather(monkeypatch, impl):
    """With a correction bias, experts are chosen on the biased scores and
    weighted by the unbiased ones: exactly `scores.gather` at the chosen ids."""
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(0)
    hidden = torch.randn(64, 8, dtype=torch.bfloat16, generator=gen)
    logits = torch.randn(64, 512, generator=gen)
    bias = torch.randn(512, generator=gen) / 4
    layer = _routing_layer(
        topk=16, renormalize=False, scoring_func="sigmoid", e_score_correction_bias=bias
    )
    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", impl)
    weights, ids = moe_routing.select_experts(
        hidden_states=hidden,
        router_logits=logits,
        topk=16,
        renormalize=False,
        scoring_fn="sigmoid",
        layer=layer,
        topk_weights_float32=True,
    )

    scores = logits.sigmoid()
    want_ids = torch.topk(scores + bias, k=16, dim=-1).indices
    assert torch.equal(ids, want_ids.to(torch.int32))
    assert torch.equal(weights, scores.gather(-1, want_ids))


def test_rowmax_select_weights_by_values_on_the_host_and_on_a_tpu(monkeypatch):
    """With `values`, `rowmax_select` weights the selected experts by them:
    on the host through `rowmax_topk`, and for a TPU tensor through the
    values op, which is registered at import as the plain op is."""
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    from vllm_torchtpu.layers.adapter import router_topk

    gen = torch.Generator().manual_seed(0)
    values = torch.rand(8, 64, generator=gen)
    scores = values + torch.randn(64, generator=gen) / 4
    weights, ids = router_topk.rowmax_select(scores, 4, values)
    want_ids = torch.topk(scores, k=4, dim=-1).indices
    assert torch.equal(ids, want_ids.to(torch.int32))
    assert torch.equal(weights, values.gather(-1, want_ids))

    # The op a compile traces: its fake gives the kernel's output shapes.
    assert hasattr(torch.ops.pallas, "moe_router_topk_values")
    with FakeTensorMode() as mode:
        fake = router_topk._values_op(
            mode.from_tensor(scores), mode.from_tensor(values), 4
        )
    assert [(t.shape, t.dtype) for t in fake] == [
        ((8, 4), torch.float32),
        ((8, 4), torch.int32),
    ]

    class OnTpu:
        device = SimpleNamespace(type="tpu")

        def __init__(self, name):
            self.name = name

        def dim(self):
            return 2

        def float(self):
            return self.name

    calls = []
    monkeypatch.setattr(
        router_topk, "_values_op", lambda *args: calls.append(("values", *args))
    )
    monkeypatch.setattr(
        router_topk, "_op", lambda *args: calls.append(("plain", *args))
    )
    router_topk.rowmax_select(OnTpu("scores"), 4, OnTpu("values"))
    router_topk.rowmax_select(OnTpu("scores"), 4)
    assert calls == [("values", "scores", "values", 4), ("plain", "scores", 4)]


def test_router_topk_op_is_registered_at_import():
    """The op must exist before the first call: a lazy, lock-guarded
    registration is untraceable by Dynamo and aborts the MoE compile."""
    import torch

    from vllm_torchtpu.layers.adapter import router_topk

    assert router_topk._op is not None
    assert hasattr(torch.ops.pallas, "moe_router_topk")


def test_router_topk_module_is_none_by_default(monkeypatch):
    monkeypatch.setattr(moe_routing, "_softmax_select", object())
    moe_routing.bind_router_topk()
    assert moe_routing._softmax_select is None


def test_binding_a_router_topk_module_without_softmax_select_fails(monkeypatch):
    """A module without `softmax_select` fails when a runner binds it, not in
    the first forward."""
    stub = types.ModuleType("_moe_router_topk_without_select")
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    turn_on(monkeypatch, moe_router_topk_module=stub.__name__)
    with pytest.raises(AttributeError, match="softmax_select"):
        moe_routing.bind_router_topk()


@pytest.mark.parametrize("selects", [True, False])
def test_select_experts_takes_the_router_topk_module_where_it_selects(
    monkeypatch, selects
):
    """A model directory's router top-k module (`moe_router_topk_module`)
    gets the logits and the layer's scoring first; where it returns experts
    they are the routing, a routed scaling factor still applied after it,
    and where it returns None the shared scoring runs."""
    torch = pytest.importorskip("torch")
    stub = types.ModuleType("_moe_router_topk_stub")
    seen = []
    ids = torch.tensor([[3, 1]] * 8, dtype=torch.int32)
    weights = torch.full((8, 2), 0.5)

    def softmax_select(router_logits, topk, **kwargs):
        seen.append((router_logits, topk, kwargs))
        return (weights, ids) if selects else None

    stub.softmax_select = softmax_select
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    turn_on(monkeypatch, moe_router_topk_module=stub.__name__)
    moe_routing.bind_router_topk()
    assert moe_routing._softmax_select is softmax_select
    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", "sort")
    layer = _routing_layer(topk=2, routed_scaling_factor=2.0)
    logits = torch.randn(8, 16)
    got_w, got_i = moe_routing.select_experts(
        hidden_states=torch.ones(8, 4),
        router_logits=logits,
        topk=2,
        renormalize=True,
        scoring_fn="softmax",
        layer=layer,
    )
    ((got_logits, topk, kwargs),) = seen
    assert got_logits is logits and topk == 2
    assert kwargs == dict(
        renormalize=True, scoring_fn="softmax", e_score_correction_bias=None
    )
    if selects:
        assert torch.equal(got_i, ids)
        torch.testing.assert_close(got_w, weights * 2.0)
        return
    ref_w, ref_i = torch.topk(logits.softmax(dim=-1), 2, dim=-1)
    assert torch.equal(got_i, ref_i.to(torch.int32))
    torch.testing.assert_close(got_w, ref_w / ref_w.sum(dim=-1, keepdim=True) * 2.0)


@pytest.mark.tpu_test
@pytest.mark.parametrize("impl", ["sort", "rowmax"])
@pytest.mark.parametrize("bias", [False, True])
def test_routing_path_compiles_fullgraph(monkeypatch, impl, bias):
    """No graph break, no Dynamo error, on the path vLLM compiles. With a
    score-correction bias, rowmax runs the values kernel
    (`moe_router_topk_values`): the weights are the unbiased sigmoid scores
    at the ids the biased scores choose.

    The tensors have to be on device: torch_tpu owns the default compile
    backend, so CPU inputs abort the compile before the router is reached.
    """
    torch = pytest.importorskip("torch")
    torch._dynamo.reset()
    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", impl)
    gen = torch.Generator().manual_seed(0)
    correction = torch.randn(512, generator=gen) / 4 if bias else None
    scoring = "sigmoid" if bias else "softmax"
    layer = _routing_layer(
        scoring_func=scoring,
        e_score_correction_bias=None if correction is None else correction.to("tpu"),
    )
    hidden = torch.randn(16, 8, dtype=torch.bfloat16).to("tpu")
    logits_cpu = torch.randn(16, 512, generator=gen)
    logits = logits_cpu.to("tpu")

    def run(h, r):
        return moe_routing.select_experts(
            hidden_states=h,
            router_logits=r,
            topk=10,
            renormalize=True,
            scoring_fn=scoring,
            layer=layer,
        )

    # backend="eager" on purpose: this test asserts the *Python* path traces
    # without a graph break, which is device-independent. Leaving the backend
    # unset makes _default_backend_selector pick the TPU backend on a TPU host
    # and try to compile these synthetic CPU tensors for device, which fails
    # for both impls and has nothing to do with what the test checks.
    compiled = torch.compile(run, fullgraph=True, backend="eager", dynamic=False)
    got_w, got_i = compiled(hidden, logits)
    ref_w, ref_i = run(hidden, logits)
    assert torch.equal(got_w, ref_w) and torch.equal(got_i, ref_i)
    if correction is not None:
        scores = logits_cpu.sigmoid()
        _, want_i = torch.topk(scores + correction, 10, dim=-1)
        ids = got_i.cpu().long()
        assert torch.equal(ids, want_i)
        want_w = scores.gather(1, ids)
        want_w = want_w / want_w.sum(-1, keepdim=True)
        # Within one step of the weights' dtype (bf16 on a TPU).
        eps = torch.finfo(got_w.dtype).eps
        torch.testing.assert_close(got_w.cpu().float(), want_w, rtol=eps, atol=1e-6)


@pytest.mark.parametrize(
    "field",
    [
        "custom_routing_function",
        "scoring_func",
        "e_score_correction_bias",
        "routed_scaling_factor",
        "capture_fn",
        "_tpu_routing_counts",
    ],
)
def test_route_requires_declared_routing_fields(monkeypatch, field):
    import torch

    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", "sort")
    layer = _routing_layer(topk=1)
    delattr(layer, field)
    with pytest.raises(AttributeError, match=field):
        moe_routing.route(layer, torch.ones(1, 2), torch.tensor([[1.0, 2.0]]))


def test_route_scales_topk_weights_by_the_layer_factor(monkeypatch):
    import torch

    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", "sort")
    hidden = torch.ones(2, 4)
    logits = torch.tensor([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]])
    unit = _routing_layer(topk=2)
    scaled = _routing_layer(topk=2)
    scaled.routed_scaling_factor = 2.5
    unit_weights, unit_ids = moe_routing.route(unit, hidden, logits)
    scaled_weights, scaled_ids = moe_routing.route(scaled, hidden, logits)
    assert torch.equal(unit_ids, scaled_ids)
    torch.testing.assert_close(scaled_weights, unit_weights * 2.5)


# DeepSeek-V3 noaux_tc scores each expert group by the sum of its top 2.
_NOAUX_TC_GROUP_TOPK = 2


def _reference_noaux_tc(logits, bias, *, n_group, topk_group, topk, scale):
    """DeepSeek-V3 ``noaux_tc`` routing, written out independently of vLLM.

    The bias picks the groups and the experts; the weights are the unbiased
    sigmoid scores of the picked experts, renormalized, then scaled.
    """
    import torch

    scores = logits.sigmoid()
    biased = scores + bias
    n_tokens, n_experts = scores.shape
    grouped = biased.view(n_tokens, n_group, n_experts // n_group)
    group_scores = grouped.topk(_NOAUX_TC_GROUP_TOPK, dim=-1).values.sum(dim=-1)
    groups = group_scores.topk(topk_group, dim=-1).indices
    keep = torch.zeros(n_tokens, n_group, dtype=torch.bool)
    keep.scatter_(1, groups, True)
    keep = keep.repeat_interleave(n_experts // n_group, dim=1)
    ids = biased.masked_fill(~keep, float("-inf")).topk(topk, dim=-1).indices
    weights = scores.gather(1, ids)
    return weights / weights.sum(dim=-1, keepdim=True) * scale, ids


# 1.0 leaves the routing weights unscaled; 2.5 folds routed_scaling_factor into them.
@pytest.mark.parametrize("scale", [1.0, 2.5], ids=["unit_scale", "scale_2_5"])
def test_route_grouped_sigmoid_topk_matches_noaux_tc_reference(monkeypatch, scale):
    """Grouped sigmoid top-k with a correction bias matches an independent noaux_tc.

    Sized like DeepSeek-V3's router: 256 experts in 8 groups, top-4 groups, top-8.
    """
    import torch
    from vllm.model_executor.layers.fused_moe.router import grouped_topk_router

    # The TPU backend refuses upstream's @torch.compile(dynamic=True), which
    # platform activation strips (tpu_platform._DYNAMIC_COMPILE_TARGETS) by one
    # layer; strip it the same way, unless an engine started in this process
    # already did.
    grouped_topk = grouped_topk_router.grouped_topk
    monkeypatch.setattr(
        grouped_topk_router,
        "grouped_topk",
        getattr(grouped_topk, "__wrapped__", grouped_topk),
    )
    torch.manual_seed(0)
    n_experts, n_group, topk_group, topk = 256, 8, 4, 8
    logits = torch.randn(128, n_experts)
    bias = torch.randn(n_experts) * 0.5
    reference = functools.partial(
        _reference_noaux_tc, logits, n_group=n_group, topk=topk
    )
    ref_weights, ref_ids = reference(bias, topk_group=topk_group, scale=scale)
    # Preconditions: the bias and the group limit must each change the
    # selection, or a route() that ignored either could still pass.
    without = {
        "bias": reference(torch.zeros_like(bias), topk_group=topk_group, scale=1.0),
        "group limit": reference(bias, topk_group=n_group, scale=1.0),
    }
    for name, (_, other_ids) in without.items():
        assert not torch.equal(
            other_ids.sort(dim=-1).values, ref_ids.sort(dim=-1).values
        ), f"the {name} does not change the selection, so the test cannot cover it"

    layer = _routing_layer(
        topk=topk,
        renormalize=True,
        use_grouped_topk=True,
        num_expert_group=n_group,
        topk_group=topk_group,
        scoring_func="sigmoid",
        e_score_correction_bias=bias,
        routed_scaling_factor=scale,
    )
    hidden = torch.zeros(logits.shape[0], 16)  # route() reads only its shape and dtype.
    weights, ids = moe_routing.route(layer, hidden, logits)

    # Neither side promises an order within a token's top-k: compare by id.
    ids, order = ids.long().sort(dim=-1)
    ref_ids, ref_order = ref_ids.sort(dim=-1)
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(
        weights.gather(1, order), ref_weights.gather(1, ref_order), rtol=1e-6, atol=1e-6
    )


def test_route_hash_table_scales_by_the_layer_factor():
    import torch

    layer = _routing_layer(topk=2, renormalize=False)
    layer.hash_indices_table = torch.tensor([[0, 1], [2, 3]])
    layer.routed_scaling_factor = 2.0
    hidden = torch.ones(2, 4)
    # Uniform logits score every expert 0.25, so the factor is the only
    # thing shaping the weights.
    logits = torch.zeros(2, 4)
    weights, ids = moe_routing.route(
        layer, hidden, logits, input_ids=torch.tensor([1, 0])
    )
    assert ids.tolist() == [[2, 3], [0, 1]]
    torch.testing.assert_close(weights, torch.full((2, 2), 0.5))


def test_get_topk_weights_dtype():
    torch = pytest.importorskip("torch")
    assert moe_routing._get_topk_weights_dtype(torch.bfloat16, False) == torch.bfloat16
    assert moe_routing._get_topk_weights_dtype(torch.float16, False) == torch.float16
    assert moe_routing._get_topk_weights_dtype(torch.bfloat16, True) == torch.float32
    assert moe_routing._get_topk_weights_dtype(torch.float16, True) == torch.float32


def test_select_experts_honours_topk_weights_float32(monkeypatch):
    torch = pytest.importorskip("torch")
    hidden = torch.randn(4, 8, dtype=torch.bfloat16)
    logits = torch.randn(4, 16)
    layer = _routing_layer(topk=2)

    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", "sort")

    weights_bf16, _ = moe_routing.select_experts(
        hidden_states=hidden,
        router_logits=logits,
        topk=2,
        renormalize=True,
        scoring_fn="softmax",
        layer=layer,
        topk_weights_float32=False,
    )
    assert weights_bf16.dtype == torch.bfloat16

    weights_fp32, _ = moe_routing.select_experts(
        hidden_states=hidden,
        router_logits=logits,
        topk=2,
        renormalize=True,
        scoring_fn="softmax",
        layer=layer,
        topk_weights_float32=True,
    )
    assert weights_fp32.dtype == torch.float32
    torch.testing.assert_close(weights_fp32.bfloat16(), weights_bf16)


def test_uniform_random_routing_honours_topk_weights_float32():
    torch = pytest.importorskip("torch")
    hidden = torch.randn(4, 8, dtype=torch.bfloat16)
    logits = torch.randn(4, 16)

    weights_bf16, _ = moe_routing._uniform_random_routing(
        hidden, logits, topk=2, topk_weights_float32=False
    )
    assert weights_bf16.dtype == torch.bfloat16

    weights_fp32, _ = moe_routing._uniform_random_routing(
        hidden, logits, topk=2, topk_weights_float32=True
    )
    assert weights_fp32.dtype == torch.float32


@pytest.mark.parametrize("branch", ["simulated", "custom_routing_function", "default"])
def test_route_captures_the_ids_it_returns(monkeypatch, branch):
    """Every routing branch publishes through the one hook, once.

    `is`, not `equal`: the capturer must record the tensor the kernel consumes,
    so a branch that captures a recomputed copy fails here.
    """
    import torch

    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", "sort")
    layer = _routing_layer(topk=2)
    hidden = torch.ones(3, 4)
    logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]] * 3)
    if branch == "simulated":
        chosen = (torch.ones(3, 2), torch.zeros(3, 2, dtype=torch.int32))
        monkeypatch.setattr(
            moe_routing, "maybe_simulate_routing", lambda *a, **k: chosen
        )
    elif branch == "custom_routing_function":
        chosen = (torch.ones(3, 2), torch.ones(3, 2, dtype=torch.int32))
        layer.custom_routing_function = lambda **k: chosen

    captured = []
    layer.capture_fn = captured.append
    _, topk_ids = moe_routing.route(layer, hidden, logits)

    assert len(captured) == 1
    assert captured[0] is topk_ids


def test_route_with_a_capture_fn_traces_fullgraph(monkeypatch):
    """vLLM traces the MoE forward with fullgraph=True, where a graph break is
    an error and not a fallback, so the hook has to survive dynamo.

    backend="eager" keeps this about the Python path, which is
    device-independent.
    """
    torch = pytest.importorskip("torch")
    torch._dynamo.reset()
    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", "sort")
    layer = _routing_layer(topk=2)
    table = torch.full((8, 2), -1, dtype=torch.int32)
    layer.capture_fn = lambda ids: table[: ids.shape[0]].copy_(ids)
    hidden = torch.ones(4, 4)
    logits = torch.randn(4, 8)

    compiled = torch.compile(
        lambda h, r: moe_routing.route(layer, h, r),
        fullgraph=True,
        backend="eager",
        dynamic=False,
    )
    _, topk_ids = compiled(hidden, logits)

    assert torch.equal(table[:4], topk_ids.to(torch.int32))
    assert torch.equal(table[4:], torch.full((4, 2), -1, dtype=torch.int32))
