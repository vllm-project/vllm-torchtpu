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
"""Token-cap dispatch of the fused-MoE-decode op's per-rank body: up to
FUSED_MOE_DECODE_KERNEL_MAX_TOKENS the kernel serves it; above, the GMM MoE
fallback. Admission and fallback of GLM-5.2's convention (ungated shared
expert, routed scale) and GLM-5.3's clamped SwiGLU. Which modules
arm_runner_models arms, with and without a draft model. No TPU needed: the
kernels are stubs."""

from types import SimpleNamespace

import jax
import numpy as np
import pytest
import torch
from vllm.model_executor.layers.activation import SiluAndMul

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME
from vllm_torchtpu.layers.adapter import fused_moe_decode as bridge
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU

H = 8


def test_max_tokens_env(monkeypatch):
    monkeypatch.delenv("FUSED_MOE_DECODE_KERNEL", raising=False)
    monkeypatch.delenv("FUSED_MOE_DECODE_KERNEL_MAX_TOKENS", raising=False)
    assert envs.FUSED_MOE_DECODE_KERNEL is False
    assert envs.FUSED_MOE_DECODE_KERNEL_MAX_TOKENS == 256
    monkeypatch.setenv("FUSED_MOE_DECODE_KERNEL_MAX_TOKENS", "64")
    assert envs.FUSED_MOE_DECODE_KERNEL_MAX_TOKENS == 64


@pytest.mark.parametrize("expert_parallel", [False, True])
@pytest.mark.parametrize("tokens", [1, 256, 257, 1024])
def test_token_cap_dispatch(monkeypatch, tokens, expert_parallel):
    calls = []

    def kernel(rank, x, *args, expert_start, **kwargs):
        calls.append(("kernel", expert_start))
        return x

    def gmm(*args, topk, **kwargs):
        calls.append(("gmm", args[12]))
        return args[0]

    monkeypatch.setattr(bridge, "_kernel_body", kernel)
    monkeypatch.setattr(bridge, "_gmm_layer", gmm)
    # The trace-time ring plan reads the TPU's VMEM size; CPU has none.
    monkeypatch.setattr(bridge, "plan_weight_ring", lambda *a, **k: (None, 3))
    rank = np.array([[3, 192]], np.int32)  # [[mesh index, first expert]]
    w = np.zeros((1, 1), np.float32)
    bridge._layer(
        rank,
        np.zeros((tokens, H), np.float32),
        *([w] * 9),
        np.zeros((tokens, 2), np.float32),
        np.zeros((tokens, 2), np.int32),
        n_ranks=8,
        topk=2,
        expert_parallel=expert_parallel,
        max_tokens=256,
    )
    path, start = calls[0]
    assert len(calls) == 1
    assert path == ("kernel" if tokens <= 256 else "gmm")
    assert start == (192 if expert_parallel else None)


@pytest.mark.parametrize("tokens", [1, 128, 129, 256, 257])
@pytest.mark.parametrize("max_tokens", [256, 512])
def test_routed_dispatch(monkeypatch, tokens, max_tokens):
    """With in-kernel routing armed: up to _ROUTE_IN_KERNEL_MAX_ROWS rows the
    routed kernel (scores and bias, never tw/ti), then the kernel on XLA's
    routes up to the cap, then the GMM MoE."""
    calls = []

    def routed(rank, x, *args, topk, renormalize, route_scale, **kwargs):
        calls.append(("routed", args[8], args[9], topk, renormalize, route_scale))
        return x

    monkeypatch.setattr(bridge, "fused_moe_decode_routed", routed)
    monkeypatch.setattr(
        bridge, "_kernel_body", lambda *a, **k: calls.append(("kernel",)) or a[1]
    )
    monkeypatch.setattr(
        bridge, "_gmm_layer", lambda *a, **k: calls.append(("gmm",)) or a[0]
    )
    monkeypatch.setattr(bridge, "plan_weight_ring", lambda *a, **k: (None, 3))
    w = np.zeros((1, 1), np.float32)
    scores, bias = np.ones((tokens, 16), np.float32), np.zeros((16,), np.float32)
    bridge._layer(
        np.array([[3, 192]], np.int32),
        np.zeros((tokens, H), np.float32),
        *([w] * 9),
        np.zeros((tokens, 2), np.float32),
        np.zeros((tokens, 2), np.int32),
        n_ranks=8,
        topk=2,
        expert_parallel=True,
        max_tokens=max_tokens,
        route=(2, True, 1.0),
        scores=scores,
        score_bias=bias,
    )
    assert len(calls) == 1
    if tokens + (-tokens) % 16 <= min(max_tokens, bridge._ROUTE_IN_KERNEL_MAX_ROWS):
        assert calls[0][0] == "routed"
        assert calls[0][1] is scores and calls[0][2] is bias
        assert calls[0][3:] == (2, True, 1.0)
    else:
        assert calls[0] == (("kernel",) if tokens <= max_tokens else ("gmm",))


@pytest.mark.parametrize("tokens", [16, 128, 256, 512])
def test_padding_rows_route_nowhere(monkeypatch, tokens):
    """With the token-padding mask: up to _ROUTE_IN_KERNEL_MAX_ROWS rows the
    routed kernel sees zero scores (zero route weights) on padding rows, up
    to the cap the kernel sees zero route weights there; live rows keep
    theirs. The GMM MoE above the cap is not masked."""
    seen = {}

    def routed(rank, x, *args, **kwargs):
        seen["scores"] = np.asarray(args[8])
        return x

    def kernel(rank, x, *args, **kwargs):
        seen["tw"] = np.asarray(args[9])
        return x

    def gmm(*args, **kwargs):
        seen["tw"] = np.asarray(args[10])
        return args[0]

    monkeypatch.setattr(bridge, "fused_moe_decode_routed", routed)
    monkeypatch.setattr(bridge, "_kernel_body", kernel)
    monkeypatch.setattr(bridge, "_gmm_layer", gmm)
    monkeypatch.setattr(bridge, "plan_weight_ring", lambda *a, **k: (None, 3))
    live = tokens - 5
    padding = np.arange(1024) >= live  # longer than the step, as the runner's
    w = np.zeros((1, 1), np.float32)
    bridge._layer(
        np.array([[3, 192]], np.int32),
        np.zeros((tokens, H), np.float32),
        *([w] * 9),
        np.full((tokens, 2), 0.5, np.float32),
        np.zeros((tokens, 2), np.int32),
        n_ranks=8,
        topk=2,
        expert_parallel=True,
        max_tokens=256,
        route=(2, True, 1.0),
        scores=np.full((tokens, 16), 0.25, np.float32),
        score_bias=np.zeros((16,), np.float32),
        padding=padding,
    )
    if tokens > 256:
        assert (seen["tw"] == 0.5).all()
        return
    routed = tokens <= bridge._ROUTE_IN_KERNEL_MAX_ROWS
    masked = seen["scores"] if routed else seen["tw"]
    assert (masked[:live] != 0).all() and (masked[live:] == 0).all()


def _routing_runner(**overrides):
    layer = SimpleNamespace(
        custom_routing_function=None,
        hash_indices_table=None,
        capture_fn=None,
        use_grouped_topk=False,
        num_expert_group=1,
        topk_group=1,
        scoring_func="sigmoid",
        global_num_experts=16,
        w13_weight=torch.zeros((2, 1, 1)),
        e_score_correction_bias=torch.zeros(16),
        moe_config=SimpleNamespace(experts_per_token=4),
        renormalize=True,
        routed_scaling_factor=1.0,
    )
    for k, v in overrides.items():
        setattr(layer, k, v)
    return SimpleNamespace(routed_experts=layer)


@pytest.mark.parametrize(
    "overrides",
    [
        {"custom_routing_function": object()},
        {"hash_indices_table": torch.zeros((4, 4))},
        {"capture_fn": lambda ids: None},
        {"use_grouped_topk": True, "num_expert_group": 4, "topk_group": 2},
        {"scoring_func": "relu"},
        {"global_num_experts": 32},
        {"e_score_correction_bias": torch.zeros(8)},
    ],
)
def test_in_kernel_route_declines_other_routing(monkeypatch, overrides):
    monkeypatch.delenv("FUSED_MOE_DECODE_ROUTE_IN_KERNEL", raising=False)
    monkeypatch.delenv("TPU_MOE_SKIP_PADDED_TOKENS", raising=False)
    assert bridge._in_kernel_route(_routing_runner(), 8) == ("sigmoid", 4, True, 1.0)
    assert bridge._in_kernel_route(_routing_runner(**overrides), 8) is None


def test_in_kernel_route_opt_out_and_padding_mask(monkeypatch):
    monkeypatch.setenv("FUSED_MOE_DECODE_ROUTE_IN_KERNEL", "0")
    assert bridge._in_kernel_route(_routing_runner(), 8) is None
    monkeypatch.setenv("FUSED_MOE_DECODE_ROUTE_IN_KERNEL", "1")
    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "1")
    assert bridge._in_kernel_route(_routing_runner(), 8) is None
    # No bias is routed with zeros.
    monkeypatch.delenv("TPU_MOE_SKIP_PADDED_TOKENS")
    runner = _routing_runner(e_score_correction_bias=None)
    assert bridge._in_kernel_route(runner, 8) is not None


class DeepseekV2MLP(torch.nn.Module):
    """Same class name and layout as vLLM's (the admission keys on both)."""

    def __init__(self, h, i_s):
        super().__init__()
        f8 = torch.float8_e4m3fn
        self.calls = 0
        self.gate_up_proj = SimpleNamespace(
            weight=torch.zeros((h, 2 * i_s), dtype=f8), weight_scale=torch.ones(2 * i_s)
        )
        self.down_proj = SimpleNamespace(
            weight=torch.zeros((i_s, h), dtype=f8),
            weight_scale=torch.ones(h),
            reduce_results=False,
        )
        self.act_fn = SiluAndMul.__new__(SiluAndMul)
        torch.nn.Module.__init__(self.act_fn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return torch.full_like(x, 10.0)


class GatedSharedMLP(DeepseekV2MLP):
    """A shared expert gated by sigmoid(x . w_g) (Qwen3.5's `expert_gate`)."""

    def __init__(self, h, i_s):
        super().__init__(h, i_s)
        self.expert_gate = SimpleNamespace(weight=torch.zeros((1, h)), bias=None)


def _glm_runner(mlp, *, n=2, h=256, i=128, e=4, dtype=torch.bfloat16):
    """A GLM-5.2-like EP layer: ungated shared expert, routed_scaling_factor 2.5."""
    qm = VllmFp8MoEMethodTPU.__new__(VllmFp8MoEMethodTPU)
    qm._tpu_activation_str = "silu"
    par = SimpleNamespace(use_ep=True, ep_size=n, dp_size=1, tp_size=n)
    return SimpleNamespace(
        moe_config=SimpleNamespace(moe_parallel_config=par, in_dtype=dtype),
        _quant_method=qm,
        routed_experts=SimpleNamespace(
            w13_weight=torch.zeros((e, h, 2 * i), dtype=torch.float8_e4m3fn),
            w2_weight=torch.zeros((e, i, h), dtype=torch.float8_e4m3fn),
            w13_weight_scale_inv=torch.ones((e, 1, 1, 2 * i)),
            w2_weight_scale_inv=torch.ones((e, 1, 1, h)),
        ),
        routed_input_transform=None,
        routed_output_transform=None,
        routed_scaling_factor=2.5,
        shared_expert_gate=None,
        _shared_experts=SimpleNamespace(_layer=mlp),
    )


def test_glm_admission(monkeypatch):
    import vllm.distributed

    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2
    )
    shared, expert_parallel, routed_scale, swiglu_limit = bridge._admit(
        _glm_runner(DeepseekV2MLP(256, 128)), 2
    )
    assert shared[4] is None and expert_parallel and routed_scale == 2.5
    assert swiglu_limit is None
    # FP16 vLLM divides the shared output instead; an ungated MLP of another
    # class is not known to be gate_up -> SiluAndMul -> down.
    fp16 = _glm_runner(DeepseekV2MLP(256, 128), dtype=torch.float16)
    assert bridge._admit(fp16, 2) is None
    other = DeepseekV2MLP(256, 128)
    other.act_fn = torch.nn.GELU()
    assert bridge._admit(_glm_runner(other), 2) is None


class Glm5NextMLP(DeepseekV2MLP):
    """Same class name and attributes as GLM-5.3's shared expert: gate_up ->
    clamped SwiGLU -> down, its limit in `swiglu_limit`, no act_fn."""

    def __init__(self, h, i_s, swiglu_limit):
        super().__init__(h, i_s)
        del self.act_fn
        self.swiglu_limit = swiglu_limit


class OtherClampedMLP(Glm5NextMLP):
    """A `swiglu_limit` on a class not known to apply exactly that activation."""


def test_glm53_clamped_swiglu_admission(monkeypatch):
    """Routed experts on the clamped SwiGLU GMM activation arm with a shared
    expert clamped at the same limit, and only then."""
    import vllm.distributed

    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2
    )

    def runner(mlp, activation):
        r = _glm_runner(mlp)
        r._quant_method._tpu_activation_str = activation
        return r

    clamp = "silu_and_mul_with_clamp"
    admitted = bridge._admit(runner(Glm5NextMLP(256, 128, 10.0), clamp), 2)
    assert admitted is not None
    shared, expert_parallel, routed_scale, swiglu_limit = admitted
    assert shared[4] is None and expert_parallel and routed_scale == 2.5
    assert swiglu_limit == bridge.SILU_AND_MUL_CLAMP_LIMIT == 10.0
    # The shared expert must clamp where the routed experts do.
    assert bridge._admit(runner(Glm5NextMLP(256, 128, 7.0), clamp), 2) is None
    assert bridge._admit(runner(DeepseekV2MLP(256, 128), clamp), 2) is None
    assert bridge._admit(runner(Glm5NextMLP(256, 128, 10.0), "silu"), 2) is None
    assert bridge._admit(runner(OtherClampedMLP(256, 128, 10.0), clamp), 2) is None


def test_admission_declines_silu_bf16(monkeypatch):
    """The kernel fuses float32 SiLU; a "silu_bf16" layer must stay on gmm_v2
    for every token count, or one server would mix two roundings."""
    import vllm.distributed

    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2
    )
    runner = _glm_runner(DeepseekV2MLP(256, 128))
    assert bridge._admit(runner, 2) is not None
    runner._quant_method._tpu_activation_str = "silu_bf16"
    assert bridge._admit(runner, 2) is None


def test_admission_declines_topk_weights_float32(monkeypatch):
    """The kernel rounds the top-k weights to bfloat16; under
    tpu_moe_topk_weights_float32 the layer keeps gmm_v2's float32 combine."""
    import vllm.distributed

    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2
    )
    runner = _glm_runner(DeepseekV2MLP(256, 128))
    runner._quant_method._tpu_topk_weights_float32 = True
    assert bridge._admit(runner, 2) is None


def test_admission_declines_attention_narrower_than_mesh(monkeypatch):
    """PCP2 (or DP2) at TP1: the EP group spans the mesh, attention does not, so
    MoERunner still runs a collective after the op."""
    import vllm.distributed

    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 1
    )
    assert bridge._admit(_glm_runner(DeepseekV2MLP(256, 128)), 2) is None


def test_glm_fallback_scales_routed_only(monkeypatch):
    """Above the cap: routed x routed_scale + ungated shared expert, as vLLM's
    MoERunner computes it; scaling the sum instead must not match."""
    monkeypatch.setattr(bridge, "fused_moe_func", lambda x, *a, **k: x)
    monkeypatch.setattr(bridge, "_quantized_matmul_jax", lambda a, w, s: a @ (w * s))
    monkeypatch.setattr(bridge, "resolve_onehot_permute_threshold", lambda: 0)
    rng = np.random.default_rng(0)
    x, w1s, w2s = (
        rng.normal(size=s).astype(np.float32) for s in ((4, H), (H, 4), (2, H))
    )
    w = np.zeros((1, 1), np.float32)

    def body(x):
        return bridge._layer(
            np.array([[0, 0]], np.int32),
            x,
            *([w] * 4),
            w1s,
            np.ones(4, np.float32),
            w2s,
            np.ones(H, np.float32),
            w,
            np.zeros((4, 2), np.float32),
            np.zeros((4, 2), np.int32),
            n_ranks=1,
            topk=2,
            expert_parallel=False,
            max_tokens=1,
            shared_gated=False,
            routed_scale=2.5,
        )

    with jax.default_matmul_precision("float32"):
        got = np.asarray(jax.vmap(body, axis_name=EP_AXIS_NAME)(x[None])[0])
    gate_up = x @ w1s
    shared = (np.asarray(jax.nn.silu(gate_up[:, :2])) * gate_up[:, 2:]) @ w2s
    np.testing.assert_allclose(got, 2.5 * x + shared, rtol=1e-4, atol=1e-4)
    assert not np.allclose(got, 2.5 * (x + shared), rtol=1e-2, atol=1e-2)


def test_glm53_fallback_clamps_shared_and_routed(monkeypatch):
    """Above the cap with swiglu_limit: the routed GMM takes the clamped SwiGLU
    activation and the shared expert clamps its gate and up at the limit."""
    activations = []

    def routed(x, *a, activation, **k):
        activations.append(activation)
        return x

    monkeypatch.setattr(bridge, "fused_moe_func", routed)
    monkeypatch.setattr(bridge, "_quantized_matmul_jax", lambda a, w, s: a @ (w * s))
    monkeypatch.setattr(bridge, "resolve_onehot_permute_threshold", lambda: 0)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, H)).astype(np.float32) * 20
    w1s, w2s = (rng.normal(size=s).astype(np.float32) for s in ((H, 4), (2, H)))
    w = np.zeros((1, 1), np.float32)

    def body(x, swiglu_limit):
        return bridge._layer(
            np.array([[0, 0]], np.int32),
            x,
            *([w] * 4),
            w1s,
            np.ones(4, np.float32),
            w2s,
            np.ones(H, np.float32),
            w,
            np.zeros((4, 2), np.float32),
            np.zeros((4, 2), np.int32),
            n_ranks=1,
            topk=2,
            expert_parallel=False,
            max_tokens=1,
            shared_gated=False,
            routed_scale=2.5,
            swiglu_limit=swiglu_limit,
        )

    def run(swiglu_limit):
        fn = jax.vmap(lambda v: body(v, swiglu_limit), axis_name=EP_AXIS_NAME)
        with jax.default_matmul_precision("float32"):
            return np.asarray(fn(x[None])[0])

    got = run(10.0)
    assert activations == ["silu_and_mul_with_clamp"]
    gate_up = x @ w1s
    gate, up = np.minimum(gate_up[:, :2], 10.0), np.clip(gate_up[:, 2:], -10.0, 10.0)
    shared = (np.asarray(jax.nn.silu(gate)) * up) @ w2s
    np.testing.assert_allclose(got, 2.5 * x + shared, rtol=1e-4, atol=1e-3)
    # The inputs make the clamp bind: without it the output differs.
    assert not np.allclose(run(None), got, rtol=1e-2, atol=1e-2)
    assert activations == ["silu_and_mul_with_clamp", "silu"]


class _Runner:
    """The parts of the TPU runner arm_runner_models reads."""

    def __init__(self, drafter):
        self.model = torch.nn.Linear(1, 1)
        self.drafter = drafter

    @property
    def _async_drafter(self):
        # TPUModelRunner._async_drafter asserts the drafter is a DFlash/Eagle3
        # proposer, so it raises for no drafter and for an n-gram one alike;
        # arm_runner_models must never touch it.
        raise AssertionError("_async_drafter read")


def _record_arms(monkeypatch):
    armed = []
    monkeypatch.setattr(
        bridge,
        "arm_fused_moe_decode",
        lambda model, what="model", decode_steps_only=False: (
            armed.append((model, what, decode_steps_only)) or 1
        ),
    )
    return armed


@pytest.mark.parametrize(
    "drafter",
    [None, SimpleNamespace()],
    ids=["no-spec-decoding", "ngram-without-draft-model"],
)
def test_arm_runner_models_without_a_draft_model(monkeypatch, drafter):
    """Only the target is armed, and the asserting _async_drafter property is
    never touched."""
    armed = _record_arms(monkeypatch)
    runner = _Runner(drafter)
    assert bridge.arm_runner_models(runner) == 1
    assert armed == [(runner.model, "target model", True)]


def test_arm_runner_models_arms_the_draft_model(monkeypatch):
    armed = _record_arms(monkeypatch)
    drafter = SimpleNamespace(draft_model=torch.nn.Linear(1, 1))
    runner = _Runner(drafter)
    assert bridge.arm_runner_models(runner) == 2
    # The drafter compiles one trace, so its op serves every step.
    assert armed == [
        (runner.model, "target model", True),
        (drafter.draft_model, "draft model", False),
    ]


def test_arm_runner_models_skips_a_draft_that_is_the_target(monkeypatch):
    """A drafter sharing the target module is not armed twice."""
    armed = _record_arms(monkeypatch)
    runner = _Runner(None)
    runner.drafter = SimpleNamespace(draft_model=runner.model)
    assert bridge.arm_runner_models(runner) == 1
    assert armed == [(runner.model, "target model", True)]


@pytest.mark.parametrize(
    "ep_impl", ["default", "adaptive", "none", "fp8_all_gather", "collection_chunks"]
)
def test_stands_down_when_fused_ep_serves_layer(
    monkeypatch, ep_impl, fp8_moe_runner_kit
):
    """An FP8 pure-EP layer armed with a fused EP kernel must not also be armed
    by fused_moe_decode: apply_monolithic returns from the fused EP branch
    before fused_moe_decode, so arming decode would drop the runner's shared
    expert and routed_scaling_factor. The same holds when the MoE takes vLLM's
    collectives (TPU_MOE_FP8_ALL_GATHER, or TPU_MOE_COLLECTION_CHUNK_SIZE > 0):
    apply_monolithic returns the pipelined GMM first. 'none' is the positive
    control: the same layer with neither arms, so a refusal in the other cases
    comes from the stand-down, not from another _admit check."""
    import vllm.config as vllm_config
    import vllm.distributed

    from vllm_torchtpu.kernels.experimental.adaptive_fused_moe import (
        vllm_adapter as adaptive_moe,
    )
    from vllm_torchtpu.layers.adapter import fused_moe_ep
    from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import (
        VllmMoERunner,  # noqa: F401
    )

    n_ranks, h, e, inter, i_s, topk = 8, 1024, 4, 128, 128, 2
    mesh = SimpleNamespace(size=n_ranks, shape={EP_AXIS_NAME: n_ranks})
    ep_calls = 0
    decode_calls = 0

    def fake_ep_op(x, *_args):
        nonlocal ep_calls
        ep_calls += 1
        return torch.full_like(x, 4.0)

    def fake_decode_op(x, *_args):
        nonlocal decode_calls
        decode_calls += 1
        return torch.full_like(x, 99.0)

    # setitem on the module dict: undo deletes the key, so envs.__getattr__
    # reads the real environment again for later tests.
    for name, value in {
        "USE_MOE_FUSED_EP_KERNEL": True,
        "MOE_FUSED_EP_KERNEL_MIN_TOKENS": 1,
        "MOE_FUSED_EP_SORTED_GATHER": False,
        "FUSED_MOE_DECODE_KERNEL": True,
        "FUSED_MOE_DECODE_KERNEL_MAX_TOKENS": 256,
        "TPU_MOE_SKIP_PADDED_TOKENS": False,
        "TPU_MOE_FP8_ALL_GATHER": ep_impl == "fp8_all_gather",
        "TPU_MOE_COLLECTION_CHUNK_SIZE": 1024 if ep_impl == "collection_chunks" else 0,
        "FUSED_MOE_DECODE_REPLICAS": 0,
    }.items():
        monkeypatch.setitem(vars(envs), name, value)
    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: n_ranks
    )
    cfg_stub = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2048)
    )
    monkeypatch.setattr(vllm_config, "get_current_vllm_config", lambda: cfg_stub)
    monkeypatch.setattr(adaptive_moe, "get_current_vllm_config", lambda: cfg_stub)

    for mod in (fused_moe_ep, adaptive_moe, bridge):
        monkeypatch.setattr(mod, "build_ep_mesh", lambda: mesh)
        monkeypatch.setattr(mod, "ep_mesh_index", lambda: 0)
    for mod in (fused_moe_ep, adaptive_moe):
        monkeypatch.setattr(mod, "ep_rank_order", lambda: tuple(range(n_ranks)))
        monkeypatch.setattr(mod, "ep_token_replica_groups", lambda **_k: ())
        monkeypatch.setattr(mod, "_build_op", lambda *_a, **_k: fake_ep_op)
        monkeypatch.setattr(mod, "_RANK_BUFFER", None)
    monkeypatch.setattr(bridge, "_RANK_BUFFER", None)
    monkeypatch.setattr(bridge, "_RANK_BUFFER_START", 0)
    monkeypatch.setattr(bridge, "_RANK_BUFFER_INDEX", None)
    monkeypatch.setattr(bridge, "_check_same_arming_on_every_rank", lambda *_a: None)
    monkeypatch.setattr(bridge, "_build_op", lambda *_a, **_k: fake_decode_op)

    kit = fp8_moe_runner_kit  # tests/conftest.py: MoERunner hooks + builders
    moe_cfg = kit.moe_config(
        use_ep=True, n_ranks=n_ranks, topk=topk, hidden=h, in_dtype=torch.bfloat16
    )
    qm = kit.fp8_method(moe_cfg)
    routed = kit.routed_experts(
        moe_cfg,
        qm,
        local_experts=e,
        global_experts=e * n_ranks,
        hidden=h,
        inter=inter,
        scoring_func="softmax",
        use_grouped_topk=False,
        random_weights=False,
    )
    if ep_impl in ("none", "fp8_all_gather", "collection_chunks"):
        pass  # no fused EP op
    elif ep_impl == "adaptive":
        qm._use_adaptive_fused_moe = True
        qm._adaptive_fused_moe_op = adaptive_moe.prebuild_adaptive_fused_moe(
            routed, topk=topk, renormalize=True, activation="silu"
        )
    else:
        ep_op = fused_moe_ep.prebuild_fused_moe_ep(
            routed, topk=topk, renormalize=True, activation="silu"
        )
        assert ep_op is not None
        setattr(qm, fused_moe_ep.FUSED_MOE_EP_OP_ATTR, ep_op)

    shared_mlp = DeepseekV2MLP(h, i_s)
    runner = kit.runner(
        "model.layers.0.mlp.experts",
        moe_cfg,
        routed,
        shared_experts=shared_mlp,
        routed_scaling_factor=2.5,
    )
    model = torch.nn.Module()
    model.add_module("moe", runner)

    armed = bridge.arm_fused_moe_decode(model)
    if ep_impl == "none":
        # Positive control: nothing serves the layer first, so decode arms it.
        assert armed == 1 and bridge.fused_moe_decode_supported(qm)
        return
    assert armed == 0 and not bridge.fused_moe_decode_supported(qm)
    assert runner.shared_experts is not None and runner.routed_scaling_factor == 2.5
    if ep_impl in ("fp8_all_gather", "collection_chunks"):
        return  # the pipelined GMM path needs real collectives; arming is the check
    x = torch.ones((4, h), dtype=torch.bfloat16)
    logits = torch.zeros((4, e * n_ranks), dtype=torch.float32)
    out = runner(hidden_states=x, router_logits=logits)

    torch.testing.assert_close(out, torch.full_like(x, 20.0))
    assert (ep_calls, shared_mlp.calls, decode_calls) == (1, 1, 0)


@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("replicas", [0, 2])
@pytest.mark.parametrize("tokens", [4, 256, 257])
def test_decode_steps_arming_hands_larger_steps_to_the_runner(
    monkeypatch, tokens, replicas, gated, fp8_moe_runner_kit
):
    """Armed for decode steps (the target model), a GLM-like EP layer keeps its
    runner's shared expert, routed scale and all-reduce. A step of at most the
    token cap (256) is one op call (no shared MLP, no runner all-reduce); a
    larger step runs the runner's own path: shared MLP + routed GMM x 2.5, one
    all-reduce, and the op is not called. With replica slots
    (FUSED_MOE_DECODE_REPLICAS) the layer is armed for every step instead: the
    op serves every token count and takes the slots as four more operands (and,
    ungated, routes in the kernel)."""
    import vllm.distributed

    from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import (
        VllmMoERunner,  # noqa: F401
    )
    from vllm_torchtpu.layers.adapter.quantization import fp8

    n_ranks, h, e, inter, i_s, topk = 8, 1024, 4, 128, 128, 2
    calls = {"decode": 0, "gmm": 0}
    operands = []

    def fake_decode_op(x, *args):
        calls["decode"] += 1
        operands.extend(args)
        return torch.full_like(x, 99.0)

    def fake_gmm(**kwargs):
        calls["gmm"] += 1
        return torch.ones_like(kwargs["hidden_states"])

    for name, value in {
        "FUSED_MOE_DECODE_KERNEL": True,
        "FUSED_MOE_DECODE_KERNEL_MAX_TOKENS": 256,
        "TPU_MOE_SKIP_PADDED_TOKENS": False,
        "TPU_MOE_FP8_ALL_GATHER": False,
        "TPU_MOE_COLLECTION_CHUNK_SIZE": 0,
        "FUSED_MOE_DECODE_REPLICAS": replicas,
    }.items():
        monkeypatch.setitem(vars(envs), name, value)
    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: n_ranks
    )
    slots = [torch.zeros(replicas, 1) for _ in range(4)]
    monkeypatch.setattr(bridge, "_gather_replicas", lambda *_a: slots)
    monkeypatch.setattr(bridge, "_build_op", lambda *_a, **_k: fake_decode_op)
    mesh = SimpleNamespace(size=n_ranks, shape={EP_AXIS_NAME: n_ranks})
    monkeypatch.setattr(bridge, "build_ep_mesh", lambda: mesh)
    monkeypatch.setattr(bridge, "ep_mesh_index", lambda: 0)
    monkeypatch.setattr(bridge, "_RANK_BUFFER", None)
    monkeypatch.setattr(bridge, "_RANK_BUFFER_START", 0)
    monkeypatch.setattr(bridge, "_RANK_BUFFER_INDEX", None)
    monkeypatch.setattr(bridge, "_check_same_arming_on_every_rank", lambda *_a: None)
    monkeypatch.setattr(
        bridge, "_build_decode_steps_op", lambda *_a, **_k: fake_decode_op
    )
    monkeypatch.setattr(
        bridge, "_expert_block_ranks", lambda n, *_a: (tuple(range(n)),) * 2
    )
    monkeypatch.setattr(fp8, "fused_moe_gmm", fake_gmm)
    padding = token_padding.TokenPaddingState.create(512, "cpu")
    monkeypatch.setattr(token_padding, "_padding_state", padding)

    kit = fp8_moe_runner_kit
    moe_cfg = kit.moe_config(
        use_ep=True, n_ranks=n_ranks, topk=topk, hidden=h, in_dtype=torch.bfloat16
    )
    qm = kit.fp8_method(moe_cfg)
    routed = kit.routed_experts(
        moe_cfg,
        qm,
        local_experts=e,
        global_experts=e * n_ranks,
        hidden=h,
        inter=inter,
        scoring_func="softmax",
        use_grouped_topk=False,
        random_weights=False,
    )
    shared_mlp = (GatedSharedMLP if gated else DeepseekV2MLP)(h, i_s)
    runner = kit.runner(
        "model.layers.0.mlp.experts",
        moe_cfg,
        routed,
        shared_experts=shared_mlp,
        routed_scaling_factor=2.5,
    )
    model = torch.nn.Module()
    model.add_module("moe", runner)

    assert bridge.arm_fused_moe_decode(model, decode_steps_only=True) == 1
    if replicas:
        assert bridge.fused_moe_decode_supported(qm)
        assert runner.shared_experts is None and runner.routed_scaling_factor == 1.0
        out = runner(
            hidden_states=torch.ones((tokens, h), dtype=torch.bfloat16),
            router_logits=torch.zeros((tokens, e * n_ranks), dtype=torch.float32),
        )
        torch.testing.assert_close(out, torch.full_like(out, 99.0))
        # An ungated layer routes in the kernel: the router's scores and bias
        # follow the slots, then the runner's token-padding mask.
        routing = 0 if gated else 3
        assert calls["decode"] == 1 and len(operands) == 16 + routing
        assert all(a is b for a, b in zip(operands[12:16], slots))
        assert bridge.reads_padding_mask(model) == bool(routing)
        if routing:
            scores, bias, mask = operands[16:]
            assert scores.shape == (tokens, e * n_ranks)
            assert scores.dtype == bias.dtype == torch.float32
            assert bias.shape == (e * n_ranks,)
            assert mask is padding.local_padding_mask
        return
    # apply_monolithic keeps the GMM path; the runner keeps what it owns.
    assert not bridge.fused_moe_decode_supported(qm)
    assert runner.shared_experts is not None and runner.routed_scaling_factor == 2.5

    x = torch.ones((tokens, h), dtype=torch.bfloat16)
    logits = torch.zeros((tokens, e * n_ranks), dtype=torch.float32)
    out = runner(hidden_states=x, router_logits=logits)
    if tokens <= 256:
        torch.testing.assert_close(out, torch.full_like(x, 99.0))
        assert (calls, shared_mlp.calls, kit.all_reduces) == (
            {"decode": 1, "gmm": 0},
            0,
            0,
        )
        # The op reads the tensors the kernel-off path reads, no others: the
        # routed weights, the shared expert's own linears and experts_start.
        expected = [
            routed.w13_weight,
            routed.w2_weight,
            routed.w13_weight_scale_inv,
            routed.w2_weight_scale_inv,
            shared_mlp.gate_up_proj.weight,
            shared_mlp.gate_up_proj.weight_scale,
            shared_mlp.down_proj.weight,
            shared_mlp.down_proj.weight_scale,
        ]
        if gated:  # read last, as the shared MLP's forward reads it
            expected.append(shared_mlp.expert_gate.weight)
        assert len(operands) == len(expected) + 3
        assert all(a is b for a, b in zip(operands[:4], expected[:4]))
        # The shared tensors arrive aliased (their first use precedes routing).
        assert all(
            a.shape == b.shape and a.data_ptr() == b.data_ptr()
            for a, b in zip(operands[4 : len(expected)], expected[4:])
        )
        assert operands[-1] is routed._experts_start
    else:
        torch.testing.assert_close(out, torch.full_like(x, 2.5 * 1.0 + 10.0))
        assert (calls, shared_mlp.calls, kit.all_reduces) == (
            {"decode": 0, "gmm": 1},
            1,
            1,
        )


def test_expert_block_ranks(monkeypatch):
    """Each EP rank's (mesh index, experts_start), gathered in EP-group-rank
    order, gives every expert block's mesh index and group rank; starts that
    are not whole, distinct blocks raise."""
    from vllm_torchtpu.distributed import ep_mesh

    group = SimpleNamespace(world_size=4, cpu_group=None)
    monkeypatch.setattr(ep_mesh, "get_ep_group", lambda: group)
    monkeypatch.setattr(bridge, "ep_mesh_index", lambda: 2)

    def gather(pairs):
        def all_gather_object(out, mine, group):
            assert mine == (2, 72)
            out[:] = pairs

        monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)

    gather([(2, 72), (0, 0), (3, 108), (1, 36)])
    assert bridge._expert_block_ranks(4, 72, 36) == ((0, 1, 2, 3), (1, 3, 0, 2))
    for bad in (
        [(2, 72), (0, 0), (3, 108), (1, 30)],
        [(2, 72), (0, 0), (3, 72), (1, 36)],
    ):
        gather(bad)
        with pytest.raises(RuntimeError, match="blocks of 36 experts"):
            bridge._expert_block_ranks(4, 72, 36)


def test_gather_replicas(monkeypatch):
    """Replica slot j of a rank holds local expert j of block
    replica_source_block(its block, j, n): each rank sends its expert j to
    that expert's other holder and receives its slots point to point, by the
    blocks' EP group ranks (not block order); FP8 tensors cross gloo as
    bytes."""
    from vllm_torchtpu.distributed import ep_mesh
    from vllm_torchtpu.kernels.experimental.fused_moe_decode import (
        replica_holder_block,
        replica_source_block,
    )

    n, e, r, me = 4, 6, 3, 3
    group_rank_by_block = (1, 3, 0, 2)
    full = torch.randn(n, e, 2, 8)
    layer = SimpleNamespace(
        w13_weight=full[me].to(torch.float8_e4m3fn),
        w2_weight=full[me].clone(),
        w13_weight_scale_inv=full[me] + 1,
        w2_weight_scale_inv=full[me] + 2,
    )
    owned = [
        full.to(torch.float8_e4m3fn).view(torch.uint8),
        full,
        full + 1,
        full + 2,
    ]
    sends, recvs = [], []  # (peer block, tag); tensor k's ops are the k-th r

    def isend(tensor, dst, group, tag):
        block = group_rank_by_block.index(dst - 10)
        assert group == "cpu" and block == replica_holder_block(me, tag, n)
        assert torch.equal(tensor, owned[len(sends) // r][me, tag])
        sends.append((block, tag))
        return SimpleNamespace(wait=lambda: None)

    def irecv(tensor, src, group, tag):
        block = group_rank_by_block.index(src - 10)
        tensor.copy_(owned[len(recvs) // r][block, tag])
        recvs.append((block, tag))
        return SimpleNamespace(wait=lambda: None)

    group = SimpleNamespace(cpu_group="cpu")
    monkeypatch.setattr(ep_mesh, "get_ep_group", lambda: group)
    monkeypatch.setattr(torch.distributed, "get_global_rank", lambda g, rank: 10 + rank)
    monkeypatch.setattr(torch.distributed, "isend", isend)
    monkeypatch.setattr(torch.distributed, "irecv", irecv)

    w13, w2, s13, s2 = bridge._gather_replicas(layer, r, me, group_rank_by_block)
    assert len(sends) == len(recvs) == 4 * r
    assert w13.dtype == torch.float8_e4m3fn and w13.shape == (r, 2, 8)
    for j in range(r):
        block = replica_source_block(me, j, n)
        assert block != me
        assert torch.equal(w13[j].view(torch.uint8), owned[0][block, j])
        assert torch.equal(w2[j], full[block, j])
        assert torch.equal(s13[j], full[block, j] + 1)
        assert torch.equal(s2[j], full[block, j] + 2)
    with pytest.raises(ValueError, match="FUSED_MOE_DECODE_REPLICAS"):
        bridge._gather_replicas(layer, e, me, group_rank_by_block)


@pytest.mark.parametrize("can_branch", [True, False])
def test_deferred_gmm_reduce_outside_warmup(monkeypatch, can_branch):
    """A layer armed with defer_gmm_reduce returns TP-partial GMM steps only in
    traces that branch on the token count; any other trace (vLLM's memory
    profiling run) runs its all-reducing op and reports a reduced output."""
    monkeypatch.setattr(
        bridge.shape_variants, "can_branch_on_token_count", lambda: can_branch
    )
    runner = SimpleNamespace()
    object.__setattr__(runner, bridge._RUNNER_GMM_PARTIAL_ABOVE_ATTR, 32)
    big, small = torch.zeros(64, 8), torch.zeros(16, 8)
    assert bridge.gmm_output_is_partial(runner, big) is can_branch
    assert bridge.gmm_output_is_partial(runner, small) is False

    calls = []
    quant_method = SimpleNamespace(
        **{
            bridge.FUSED_MOE_DECODE_OP_ATTR: lambda *a: calls.append("partial"),
            bridge._REDUCED_OP_ATTR: lambda *a: calls.append("reduced"),
        }
    )
    layer = SimpleNamespace(
        **{name: None for name in bridge._SHARED_BUFFERS},
        w13_weight=None,
        w2_weight=None,
        w13_weight_scale_inv=None,
        w2_weight_scale_inv=None,
    )
    bridge.fused_moe_decode(quant_method, layer, big, None, None, None)
    assert calls == ["partial" if can_branch else "reduced"]
