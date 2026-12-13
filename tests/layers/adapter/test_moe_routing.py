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

from types import SimpleNamespace

import pytest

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


def _routing_layer(topk=10, renormalize=True):
    return SimpleNamespace(
        use_grouped_topk=False,
        num_expert_group=None,
        topk_group=None,
        renormalize=renormalize,
        scoring_func="softmax",
        custom_routing_function=None,
        e_score_correction_bias=None,
        routed_scaling_factor=1.0,
        moe_config=SimpleNamespace(experts_per_token=topk),
        capture_fn=None,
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


def test_router_topk_op_is_registered_at_import():
    """The op must exist before the first call: a lazy, lock-guarded
    registration is untraceable by Dynamo and aborts the MoE compile."""
    import torch

    from vllm_torchtpu.layers.adapter import router_topk

    assert router_topk._op is not None
    assert hasattr(torch.ops.pallas, "moe_router_topk")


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


def test_topk_weights_float32_env_defaults_to_false(monkeypatch):
    import vllm_torchtpu.envs as envs

    monkeypatch.delenv("TPU_MOE_TOPK_WEIGHTS_FLOAT32", raising=False)
    assert envs.environment_variables["TPU_MOE_TOPK_WEIGHTS_FLOAT32"]() is False


@pytest.mark.parametrize("value", ["1", "true", "True", "yes", "YES"])
def test_topk_weights_float32_env_accepts_truthy(monkeypatch, value):
    import vllm_torchtpu.envs as envs

    monkeypatch.setenv("TPU_MOE_TOPK_WEIGHTS_FLOAT32", value)
    assert envs.environment_variables["TPU_MOE_TOPK_WEIGHTS_FLOAT32"]() is True


@pytest.mark.parametrize("value", ["0", "false", "False", "no", "NO"])
def test_topk_weights_float32_env_accepts_falsy(monkeypatch, value):
    import vllm_torchtpu.envs as envs

    monkeypatch.setenv("TPU_MOE_TOPK_WEIGHTS_FLOAT32", value)
    assert envs.environment_variables["TPU_MOE_TOPK_WEIGHTS_FLOAT32"]() is False


def test_get_topk_weights_dtype(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(moe_routing.envs, "TPU_MOE_TOPK_WEIGHTS_FLOAT32", False)
    assert moe_routing._get_topk_weights_dtype(torch.bfloat16) == torch.bfloat16
    assert moe_routing._get_topk_weights_dtype(torch.float16) == torch.float16

    monkeypatch.setattr(moe_routing.envs, "TPU_MOE_TOPK_WEIGHTS_FLOAT32", True)
    assert moe_routing._get_topk_weights_dtype(torch.bfloat16) == torch.float32
    assert moe_routing._get_topk_weights_dtype(torch.float16) == torch.float32


def test_select_experts_honours_topk_weights_float32(monkeypatch):
    torch = pytest.importorskip("torch")
    hidden = torch.randn(4, 8, dtype=torch.bfloat16)
    logits = torch.randn(4, 16)
    layer = _routing_layer(topk=2)

    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", "sort")

    monkeypatch.setattr(moe_routing.envs, "TPU_MOE_TOPK_WEIGHTS_FLOAT32", False)
    weights_bf16, _ = moe_routing.select_experts(
        hidden_states=hidden,
        router_logits=logits,
        topk=2,
        renormalize=True,
        scoring_fn="softmax",
        layer=layer,
    )
    assert weights_bf16.dtype == torch.bfloat16

    monkeypatch.setattr(moe_routing.envs, "TPU_MOE_TOPK_WEIGHTS_FLOAT32", True)
    weights_fp32, _ = moe_routing.select_experts(
        hidden_states=hidden,
        router_logits=logits,
        topk=2,
        renormalize=True,
        scoring_fn="softmax",
        layer=layer,
    )
    assert weights_fp32.dtype == torch.float32
    torch.testing.assert_close(weights_fp32.bfloat16(), weights_bf16)


def test_uniform_random_routing_honours_topk_weights_float32(monkeypatch):
    torch = pytest.importorskip("torch")
    hidden = torch.randn(4, 8, dtype=torch.bfloat16)
    logits = torch.randn(4, 16)

    monkeypatch.setattr(moe_routing.envs, "TPU_MOE_TOPK_WEIGHTS_FLOAT32", False)
    weights_bf16, _ = moe_routing._uniform_random_routing(hidden, logits, topk=2)
    assert weights_bf16.dtype == torch.bfloat16

    monkeypatch.setattr(moe_routing.envs, "TPU_MOE_TOPK_WEIGHTS_FLOAT32", True)
    weights_fp32, _ = moe_routing._uniform_random_routing(hidden, logits, topk=2)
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


def _softmax_topk_layer():
    """A layer whose routing is a plain softmax top-k with renormalized
    weights, the Qwen3.5 router."""
    layer = _routing_layer()
    layer.apply_router_weight_on_input = False
    return layer


@pytest.mark.parametrize(
    "option, value, reason",
    [
        ("custom_routing_function", lambda **kw: None, "custom_routing_function"),
        ("scoring_func", "sigmoid", "scoring_func 'sigmoid' is not softmax"),
        ("renormalize", False, "renormalize=False"),
        ("e_score_correction_bias", object(), "e_score_correction_bias"),
        ("use_grouped_topk", True, "grouped top-k"),
        ("hash_indices_table", object(), "hash routing"),
        ("routed_scaling_factor", 2.5, "routed_scaling_factor 2.5"),
        ("apply_router_weight_on_input", True, "apply_router_weight_on_input"),
        ("simulation", "uniform_random", "VLLM_MOE_ROUTING_SIMULATION_STRATEGY"),
    ],
)
def test_plain_softmax_topk_routing_refuses_what_it_does_not_compute(
    monkeypatch, option, value, reason
):
    """The check the few-token kernel's router and fused EP v3's both make:
    anything beyond a plain softmax top-k with renormalized weights is named,
    uniform_random simulation included (neither router can take its draw)."""
    layer = _softmax_topk_layer()
    assert moe_routing.plain_softmax_topk_unsupported(layer, renormalize=True) is None
    renormalize = True
    if option == "simulation":
        monkeypatch.setattr(moe_routing, "_SIMULATION_STRATEGY", object())
        monkeypatch.setattr(moe_routing, "_strategy_name", value)
    elif option == "renormalize":
        renormalize = value
    else:
        setattr(layer, option, value)
        if option == "use_grouped_topk":
            layer.num_expert_group, layer.topk_group = 8, 4
    got = moe_routing.plain_softmax_topk_unsupported(layer, renormalize=renormalize)
    assert got is not None and reason in got


def test_grouped_top_k_over_every_group_is_plain_top_k():
    """With every group kept (or one group), grouped top-k selects what plain
    top-k selects, so it is not refused."""
    layer = _softmax_topk_layer()
    layer.use_grouped_topk = True
    for groups, keep in ((8, 8), (1, 1)):
        layer.num_expert_group, layer.topk_group = groups, keep
        got = moe_routing.plain_softmax_topk_unsupported(layer, renormalize=True)
        assert got is None
