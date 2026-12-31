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


def test_router_topk_env_defaults_to_rowmax(monkeypatch):
    import vllm_torchtpu.envs as envs

    assert envs.environment_variables["TPU_MOE_ROUTER_TOPK"]() == "rowmax"
    for choice in (
        "sort",
        "rowmax",
        "rowmax_chunk128",
        "rowmax_argmax",
        "rowmax_argmax_rt32",
    ):
        monkeypatch.setenv("TPU_MOE_ROUTER_TOPK", choice)
        assert envs.environment_variables["TPU_MOE_ROUTER_TOPK"]() == choice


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


def test_biased_rowmax_reads_weights_in_the_kernel(monkeypatch):
    """Biased sigmoid rowmax matches sort + gather and uses the fused weight read."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    rows, experts, topk = 64, 256, 8
    hidden = torch.randn(rows, 8, dtype=torch.bfloat16)
    logits = torch.randn(rows, experts)
    layer = _routing_layer(
        topk=topk,
        scoring_func="sigmoid",
        e_score_correction_bias=torch.randn(experts),
    )
    calls = []
    real = moe_routing.rowmax_select_with_weights

    def spy(choice, weights, k):
        calls.append(choice.shape)
        return real(choice, weights, k)

    def run():
        return moe_routing.select_experts(
            hidden_states=hidden,
            router_logits=logits,
            topk=topk,
            renormalize=True,
            scoring_fn="sigmoid",
            layer=layer,
        )

    monkeypatch.setattr(moe_routing, "rowmax_select_with_weights", spy)
    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", "sort")
    ref_w, ref_i = run()
    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", "rowmax")
    got_w, got_i = run()

    assert calls == [(rows, experts)]
    assert torch.equal(got_w, ref_w)
    assert torch.equal(got_i, ref_i.to(torch.int32))


def test_router_topk_op_is_registered_at_import():
    """The ops must exist before the first call: a lazy, lock-guarded
    registration is untraceable by Dynamo and aborts the MoE compile."""
    import torch

    from vllm_torchtpu.layers.adapter import router_topk

    assert router_topk._op is not None
    assert hasattr(torch.ops.pallas, "moe_router_topk")
    assert router_topk._op_with_weights is not None
    assert hasattr(torch.ops.pallas, "moe_router_topk_with_weights")

    choice = torch.empty((16, 64), dtype=torch.float32)
    weights = torch.empty((16, 64), dtype=torch.float32)
    fake_w, fake_i = router_topk._fake_router_topk_with_weights(choice, weights, 4)
    assert fake_w.shape == (16, 4) and fake_w.dtype == torch.float32
    assert fake_i.shape == (16, 4) and fake_i.dtype == torch.int32
    assert fake_w.device == choice.device and fake_i.device == choice.device

    if router_topk._ROUTER_TOPK != "sort":
        assert isinstance(router_topk._KERNEL_FN, functools.partial)
        assert router_topk._KERNEL_FN.keywords == {"mode": router_topk._ROUTER_TOPK}


@pytest.mark.parametrize(
    "mode, expect_rowmax",
    [
        ("rowmax", True),
        ("rowmax_chunk128", True),
        ("rowmax_argmax", True),
        ("rowmax_argmax_rt32", True),
        ("sort", False),
    ],
)
def test_select_experts_dispatches_rowmax_for_all_v2_modes(
    monkeypatch, mode, expect_rowmax
):
    """Every rowmax* choice uses rowmax_select; only sort uses torch.topk."""
    torch = pytest.importorskip("torch")
    calls = []
    orig = moe_routing.rowmax_select

    def spy(scores, k):
        calls.append(mode)
        return orig(scores, k)

    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", mode)
    monkeypatch.setattr(moe_routing, "rowmax_select", spy)
    hidden = torch.randn(4, 8, dtype=torch.bfloat16)
    logits = torch.randn(4, 16)
    moe_routing.select_experts(
        hidden_states=hidden,
        router_logits=logits,
        topk=2,
        renormalize=True,
        scoring_fn="softmax",
        layer=_routing_layer(topk=2),
    )
    assert calls == ([mode] if expect_rowmax else [])


def test_build_kernel_fn_forwards_v2_mode_and_keeps_sort_fallback(monkeypatch):
    """_build_kernel_fn forwards v2 modes to select and keeps sort raw."""
    from vllm_torchtpu.kernels import router_topk as kernel_mod
    from vllm_torchtpu.layers.adapter import router_topk as adapter_mod

    seen = []

    def spy_select(scores, topk, *, block_rows=None, mode="rowmax"):
        seen.append((scores, topk, block_rows, mode))
        return ("w", "i")

    monkeypatch.setattr(kernel_mod, "select", spy_select)
    for mode in ("rowmax", "rowmax_chunk128", "rowmax_argmax", "rowmax_argmax_rt32"):
        seen.clear()
        fn = adapter_mod._build_kernel_fn(mode)
        assert isinstance(fn, functools.partial)
        assert fn("scores", 10) == ("w", "i")
        assert seen == [("scores", 10, None, mode)]

    assert adapter_mod._build_kernel_fn("sort") is adapter_mod.router_topk


def test_is_tpu_7x_checks_chip_version_propagates_errors_and_compiles(monkeypatch):
    """Real _is_tpu_7x() checks ChipVersion, propagates errors, and traces."""
    torch = pytest.importorskip("torch")
    from jax.experimental.pallas import tpu as pltpu

    for chip, expected in (
        (pltpu.ChipVersion.TPU_7X, True),
        (pltpu.ChipVersion.TPU_V6E, False),
    ):
        monkeypatch.setattr(
            pltpu, "get_tpu_info", lambda c=chip: pltpu.get_tpu_info_for_chip(c, 1)
        )
        assert moe_routing._is_tpu_7x() is expected

    def boom():
        raise RuntimeError("tpu info unavailable")

    monkeypatch.setattr(pltpu, "get_tpu_info", boom)
    with pytest.raises(RuntimeError, match="tpu info unavailable"):
        moe_routing._is_tpu_7x()

    torch._dynamo.reset()
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )

    def fn(x):
        return x + 1.0 if moe_routing._is_tpu_7x() else x - 1.0

    compiled = torch.compile(fn, fullgraph=True, backend="eager", dynamic=False)
    x = torch.zeros(4)
    assert torch.equal(compiled(x), torch.ones(4))


@pytest.mark.tpu_test
def test_rowmax_select_with_weights_on_tpu_and_compile(monkeypatch):
    """Exercises _op_with_weights, input guards, ChipVersion gate, and compile."""
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.layers.adapter import router_topk

    torch.manual_seed(0)
    rows, experts, topk = 64, 256, 8
    raw_cpu = torch.sigmoid(torch.randn(rows, experts))
    bias_cpu = torch.randn(experts) * 0.5
    choice_cpu = raw_cpu + bias_cpu

    got_w, got_i = router_topk.rowmax_select_with_weights(
        choice_cpu.to("tpu"), raw_cpu.to("tpu"), topk
    )
    _, ref_i = torch.topk(choice_cpu, topk, dim=-1)
    ref_w = raw_cpu.gather(-1, ref_i)
    assert got_w.dtype == torch.float32 and got_i.dtype == torch.int32
    assert torch.equal(got_i.cpu(), ref_i.to(torch.int32))
    assert torch.equal(got_w.cpu(), ref_w)

    with pytest.raises(ValueError, match="matching"):
        router_topk.rowmax_select_with_weights(
            torch.zeros((2, 4, 8), device="tpu"),
            torch.zeros((2, 4, 8), device="tpu"),
            2,
        )
    with pytest.raises(ValueError, match="matching"):
        router_topk.rowmax_select_with_weights(
            torch.zeros((4, 8), device="tpu"),
            torch.zeros((4, 16), device="tpu"),
            2,
        )

    torch._dynamo.reset()
    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", "rowmax")
    layer = _routing_layer(
        topk=topk,
        scoring_func="sigmoid",
        e_score_correction_bias=bias_cpu.to("tpu"),
    )
    hidden = torch.randn(rows, 8, dtype=torch.bfloat16).to("tpu")
    logits = torch.randn(rows, experts).to("tpu")

    def run(h, r):
        return moe_routing.select_experts(
            hidden_states=h,
            router_logits=r,
            topk=topk,
            renormalize=True,
            scoring_fn="sigmoid",
            layer=layer,
        )

    # Trace with _is_tpu_7x unpatched so assume_constant_result is exercised.
    compiled = torch.compile(run, fullgraph=True, backend="eager", dynamic=False)
    cw, ci = compiled(hidden, logits)

    monkeypatch.setattr(moe_routing, "_is_tpu_7x", lambda: True)
    assert moe_routing._use_fused_bias_weights(logits)

    calls = []
    real = moe_routing.rowmax_select_with_weights

    def spy(choice, weights, k):
        calls.append(choice.shape)
        return real(choice, weights, k)

    monkeypatch.setattr(moe_routing, "rowmax_select_with_weights", spy)
    rw, ri = run(hidden, logits)
    assert calls == [(rows, experts)]
    assert torch.equal(cw.cpu(), rw.cpu()) and torch.equal(ci.cpu(), ri.cpu())

    calls.clear()
    monkeypatch.setattr(moe_routing, "_is_tpu_7x", lambda: False)
    assert not moe_routing._use_fused_bias_weights(logits)
    off_w, off_i = run(hidden, logits)
    assert calls == []
    assert torch.equal(off_w.cpu(), rw.cpu()) and torch.equal(off_i.cpu(), ri.cpu())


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
def test_routing_path_compiles_fullgraph(monkeypatch, impl):
    """No graph break, no Dynamo error, on the path vLLM compiles.

    The tensors have to be on device: torch_tpu owns the default compile
    backend, so CPU inputs abort the compile before the router is reached.
    """
    torch = pytest.importorskip("torch")
    torch._dynamo.reset()
    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", impl)
    layer = _routing_layer()
    hidden = torch.randn(16, 8, dtype=torch.bfloat16).to("tpu")
    logits = torch.randn(16, 512).to("tpu")

    def run(h, r):
        return moe_routing.select_experts(
            hidden_states=h,
            router_logits=r,
            topk=10,
            renormalize=True,
            scoring_fn="softmax",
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


def test_route_with_replica_table_maps_to_slots(monkeypatch):
    """register_experts_start_buffer registers LUT buffers so route() emits slot IDs."""
    import numpy as np
    import torch

    from vllm_torchtpu.layers.adapter import expert_placement

    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", "sort")

    class _ReplicaLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.moe_config = SimpleNamespace(
                experts_per_token=2,
                ep_size=2,
                ep_rank=1,
                moe_parallel_config=SimpleNamespace(use_ep=True),
            )
            self.global_num_experts = 8
            self.use_grouped_topk = False
            self.num_expert_group = None
            self.topk_group = None
            self.renormalize = True
            self.scoring_func = "softmax"
            self.custom_routing_function = None
            self.e_score_correction_bias = None
            self.routed_scaling_factor = 1.0
            self.capture_fn = None
            self._tpu_routing_counts = None

    layer = _ReplicaLayer()
    # Rank 0: [0, 1, 2, 3, 7] (slots 0..4), Rank 1: [0, 4, 5, 6, 7] (slots 5..9).
    slot_table = np.array(
        [
            [0, 5],
            [1, -1],
            [2, -1],
            [3, -1],
            [6, -1],
            [7, -1],
            [8, -1],
            [4, 9],
        ],
        dtype=np.int32,
    )
    rep_counts = np.array([2, 1, 1, 1, 1, 1, 1, 2], dtype=np.int32)
    setattr(layer, expert_placement._HOST_SLOT_TABLE, slot_table)
    setattr(layer, expert_placement._HOST_REP_COUNTS, rep_counts)
    setattr(layer, expert_placement._HOST_NUM_SLOTS, 10)

    moe_routing.register_experts_start_buffer(layer, device=torch.device("cpu"))
    assert int(layer._experts_start.item()) == 5
    assert layer._expert_slot_table.shape == (8, 2)
    assert layer._expert_rep_counts.tolist() == [2, 1, 1, 1, 1, 1, 1, 2]

    hidden = torch.ones(2, 4)
    # Token 0 picks experts (7, 0); token 1 picks experts (7, 0).
    logits = torch.tensor(
        [
            [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0],
            [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0],
        ]
    )
    _, slot_ids = moe_routing.route(layer, hidden, logits)
    # Expert 7 has slots [4, 9]; expert 0 has slots [0, 5].
    # pick = (t + k) % 2 -> t=0: k=0 -> 4, k=1 -> 5; t=1: k=0 -> 9, k=1 -> 0.
    assert slot_ids.tolist() == [[4, 5], [9, 0]]
