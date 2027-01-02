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
"""CPU tests for the fused-MoE-decode adapter: per-rank op token-cap dispatch
(above the cap, the GMM MoE fallback with the grouped matmul schedule set when
the op is built) and real `_build_op` wrapper parity, layer admission (GLM-5.2,
activation/dtype/routing/collective/padding guards), `arm_runner_models`, and
trace-time static bucket dispatch with `shape_variants` placeholder parity.
No TPU needed: the kernels are stubs."""

import inspect
from types import SimpleNamespace

import jax
import numpy as np
import pytest
import torch
from jax.sharding import Mesh
from vllm.model_executor.layers.activation import SiluAndMul

import vllm_torchtpu.envs as envs
from tests.layers.adapter.quantization.test_fp8_fused_ep_v3_forward import _setenv
from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME
from vllm_torchtpu.layers.adapter import fused_moe_decode as bridge
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU
from vllm_torchtpu.layers.core import fused_moe_gmm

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
        gmm_schedule=fused_moe_gmm.GmmFp8MoeSchedule(),
    )
    path, start = calls[0]
    assert len(calls) == 1
    assert path == ("kernel" if tokens <= 256 else "gmm")
    assert start == (192 if expert_parallel else None)


class _Bf16Linear(torch.nn.Module):
    """The attributes of a vLLM LinearBase that the shared-expert admission
    and VllmUnquantizedLinearMethod read."""

    def __init__(self, n_out: int, n_in: int):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.zeros((n_out, n_in), dtype=torch.bfloat16), requires_grad=False
        )
        self.bias = None
        self.reduce_results = False


def _loaded_bf16_linear(n_out: int, n_in: int) -> _Bf16Linear:
    """A bf16 linear built through the real load path: an [out, in] weight
    processed by VllmUnquantizedLinearMethod.process_weights_after_loading, as
    vLLM leaves a bf16 shared expert next to QUANTIZE_ON_LOAD_PREFIXES=experts."""
    from vllm_torchtpu.layers.adapter.quantization.unquantized import (
        VllmUnquantizedLinearMethod,
    )

    lin = _Bf16Linear(n_out, n_in)
    lin.quant_method = VllmUnquantizedLinearMethod()
    lin.quant_method.process_weights_after_loading(lin)
    return lin


class DeepseekV2MLP(torch.nn.Module):
    """Same class name and layout as vLLM's (the admission keys on both)."""

    def __init__(self, h, i_s, bf16=False):
        super().__init__()
        f8 = torch.float8_e4m3fn
        self.calls = 0
        if bf16:
            # As loaded from a bf16 checkpoint: vLLM's [out, in] weights, then
            # VllmUnquantizedLinearMethod's own post-load processing.
            self.gate_up_proj = _loaded_bf16_linear(2 * i_s, h)
            self.down_proj = _loaded_bf16_linear(h, i_s)
        else:
            self.gate_up_proj = SimpleNamespace(
                weight=torch.zeros((h, 2 * i_s), dtype=f8),
                weight_scale=torch.ones(2 * i_s),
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


def _glm_runner(
    mlp, *, n=2, h=512, i=128, e=4, dtype=torch.bfloat16, pcp_size=1, use_ep=True
):
    """A GLM-5.2-like layer: ungated shared expert, routed_scaling_factor 2.5."""
    from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner

    qm = VllmFp8MoEMethodTPU.__new__(VllmFp8MoEMethodTPU)
    qm._tpu_activation_str = "silu"
    qm._tpu_topk_weights_float32 = False
    qm._use_adaptive_fused_moe = False
    qm.moe_kernel = None
    ep_size = n if use_ep else 1
    par = SimpleNamespace(
        use_ep=use_ep,
        ep_size=ep_size,
        ep_rank=0,
        dp_size=1,
        tp_size=n,
        pcp_size=pcp_size,
    )
    runner = VllmMoERunner.__new__(VllmMoERunner)
    torch.nn.Module.__init__(runner)
    runner.layer_name = "model.layers.0.mlp.experts"
    runner.moe_config = SimpleNamespace(
        moe_parallel_config=par,
        in_dtype=dtype,
        hidden_dim=h,
        hidden_dim_unpadded=h,
        skip_final_all_reduce=False,
        experts_per_token=8,
        num_experts=e * ep_size,
        ep_size=ep_size,
        ep_rank=0,
    )
    runner.routed_experts = SimpleNamespace(
        quant_method=qm,
        moe_config=runner.moe_config,
        global_num_experts=e * ep_size,
        w13_weight=torch.zeros((e, h, 2 * i), dtype=torch.float8_e4m3fn),
        w2_weight=torch.zeros((e, i, h), dtype=torch.float8_e4m3fn),
        w13_weight_scale_inv=torch.ones((e, 1, 1, 2 * i)),
        w2_weight_scale_inv=torch.ones((e, 1, 1, h)),
        _experts_start=torch.tensor(0, dtype=torch.int32),
    )
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    runner.routed_scaling_factor = 2.5
    runner.shared_expert_gate = None
    runner._shared_experts = SimpleNamespace(_layer=mlp)
    return runner


def test_glm_admission(monkeypatch):
    import vllm.distributed

    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2
    )
    shared, expert_parallel, routed_scale = bridge._admit(
        _glm_runner(DeepseekV2MLP(512, 128)), 2
    )
    assert shared[4] is None and expert_parallel and routed_scale == 2.5
    # FP16 vLLM divides the shared output instead; an ungated MLP of another
    # class is not known to be gate_up -> SiluAndMul -> down.
    fp16 = _glm_runner(DeepseekV2MLP(512, 128), dtype=torch.float16)
    assert bridge._admit(fp16, 2) is None
    other = DeepseekV2MLP(512, 128)
    other.act_fn = torch.nn.GELU()
    assert bridge._admit(_glm_runner(other), 2) is None


def test_admission_declines_silu_bf16(monkeypatch):
    """The kernel fuses float32 SiLU; a "silu_bf16" layer must stay on gmm_v2
    for every token count, or one server would mix two roundings."""
    import vllm.distributed

    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2
    )
    runner = _glm_runner(DeepseekV2MLP(512, 128))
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
    runner = _glm_runner(DeepseekV2MLP(512, 128))
    runner._quant_method._tpu_topk_weights_float32 = True
    assert bridge._admit(runner, 2) is None


def test_admission_declines_a_layer_with_copy_slots(monkeypatch, tmp_path):
    """Under an expert placement with copy slots a placed layer holds its 4
    primaries and a copy; the kernel would serve all 5 slots as primaries, so
    the layer keeps the grouped path, which is bounded to the primaries. A
    layer the table does not place holds no copies and is admitted."""
    import vllm.distributed

    from vllm_torchtpu.layers.adapter import expert_placement

    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2
    )
    table = tmp_path / "copies.json"
    table.write_text(
        '{"experts": 8, "shards": 2, "copies_per_rank": 1, '
        '"layers": {"3": [[7, 0, 5, 2, 1], [1, 6, 3, 4, 7]]}}'
    )
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(table))
    placed = _glm_runner(DeepseekV2MLP(512, 128), e=5)
    # `apply` records the primaries on a placed layer.
    setattr(placed.routed_experts, expert_placement.PRIMARY_EXPERTS_ATTR, 4)
    assert bridge._admit(placed, 2) is None
    assert bridge._admit(_glm_runner(DeepseekV2MLP(512, 128)), 2) is not None


@pytest.mark.parametrize(
    "path",
    [
        "scores",
        "v3",
        "adaptive",
        "v2",
        "tp_decode",
        "collectives",
        "chunk_pipelining",
        "none",
    ],
)
def test_admission_declines_a_layer_another_path_serves(monkeypatch, path):
    """One MoE decision per layer: apply_monolithic serves these layers by
    another path before it reaches the fused decode kernel, so arming one
    would make the runner drop its shared expert and all-reduce while that
    path returns only this rank's routed partial."""
    import vllm.distributed

    from vllm_torchtpu.layers.adapter import fused_moe_ep_v3, moe_tp_decode
    from vllm_torchtpu.layers.adapter.fused_moe_ep import FUSED_MOE_EP_OP_ATTR

    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2
    )
    runner = _glm_runner(DeepseekV2MLP(512, 128))
    qm = runner._quant_method
    if path == "scores":
        qm._moe_lowtok_scores_op = object()
    elif path == "v3":
        _setenv(monkeypatch, "USE_MOE_FUSED_EP_KERNEL", "1")
        monkeypatch.setattr(fused_moe_ep_v3, "_OP", object())
        qm._tpu_fused_ep_eligible = True
    elif path == "adaptive":
        qm._use_adaptive_fused_moe = True
    elif path == "v2":
        setattr(qm, FUSED_MOE_EP_OP_ATTR, object())
    elif path == "tp_decode":
        # The TP decode MoE kernel armed on this layer (moe_tp_decode.arm).
        setattr(qm, moe_tp_decode._OP_ATTR, object())
    elif path == "collectives":
        _setenv(monkeypatch, "TPU_MOE_FP8_ALL_GATHER", "1")
    elif path == "chunk_pipelining":
        _setenv(monkeypatch, "TPU_MOE_FP8_ALL_GATHER", "0")
        _setenv(monkeypatch, "TPU_MOE_COLLECTION_CHUNK_SIZE", "64")
    admitted = bridge._admit(runner, 2)
    assert (admitted is None) is (path != "none")


def test_admission_declines_attention_narrower_than_mesh(monkeypatch):
    """PCP2 (or DP2) at TP1: the EP group spans the mesh, attention does not, so
    MoERunner still runs a collective after the op."""
    import vllm.distributed

    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 1
    )
    assert bridge._admit(_glm_runner(DeepseekV2MLP(512, 128)), 2) is None


@pytest.mark.parametrize("use_ep", [True, False])
@pytest.mark.parametrize("case", ["plain_moe_runner", "dp_gt_1", "pcp_gt_1"])
def test_admission_declines_non_vllm_runner_dp_and_pcp(monkeypatch, use_ep, case):
    """Only VllmMoERunner with dp_size == 1 and pcp_size == 1 is admitted
    (for both EP and TP experts)."""
    import vllm.distributed
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner

    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2
    )
    runner = _glm_runner(DeepseekV2MLP(512, 128), use_ep=use_ep)
    admitted = bridge._admit(runner, 2)
    assert admitted is not None and admitted[1] is use_ep

    if case == "plain_moe_runner":

        class _CustomMoERunner(MoERunner):
            pass

        plain = object.__new__(_CustomMoERunner)
        plain.__dict__.update(runner.__dict__)
        assert isinstance(plain, MoERunner) and not isinstance(plain, VllmMoERunner)
        assert bridge._admit(plain, 2) is None
    elif case == "dp_gt_1":
        # Keep tp_size == n_ranks so use_ep=False is declined specifically by
        # the explicit dp_size == 1 guard rather than tp_size flattening.
        runner.moe_config.moe_parallel_config.dp_size = 2
        assert bridge._admit(runner, 2) is None
    else:
        runner.moe_config.moe_parallel_config.pcp_size = 2
        assert bridge._admit(runner, 2) is None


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
            gmm_schedule=fused_moe_gmm.GmmFp8MoeSchedule(),
            shared_gated=False,
            routed_scale=2.5,
        )

    with jax.default_matmul_precision("float32"):
        got = np.asarray(jax.vmap(body, axis_name=EP_AXIS_NAME)(x[None])[0])
    gate_up = x @ w1s
    shared = (np.asarray(jax.nn.silu(gate_up[:, :2])) * gate_up[:, 2:]) @ w2s
    np.testing.assert_allclose(got, 2.5 * x + shared, rtol=1e-4, atol=1e-4)
    assert not np.allclose(got, 2.5 * (x + shared), rtol=1e-2, atol=1e-2)


def test_bf16_shared_expert_admission(monkeypatch):
    """A bf16 shared expert (VllmUnquantizedLinearMethod, no scales, K-major)
    beside FP8 routed experts is admitted with None scales. Declined, on
    either linear: another quant method, weights left in vLLM's [out, in]
    layout, a non-bf16 unscaled weight; and non-bf16 activations, or a shared
    expert with only one scale."""
    import vllm.distributed

    from vllm_torchtpu.layers.adapter.linear_common import KEEP_VLLM_LAYOUT_ATTR

    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2
    )
    loaded = DeepseekV2MLP(512, 128, bf16=True)
    # The load path left the weights K-major: [in, out].
    assert tuple(loaded.gate_up_proj.weight.shape) == (512, 256)
    assert tuple(loaded.down_proj.weight.shape) == (128, 512)
    shared, expert_parallel, routed_scale = bridge._admit(_glm_runner(loaded), 2)
    assert shared[1] is None and shared[3] is None and shared[4] is None
    assert shared[0].dtype == shared[2].dtype == torch.bfloat16
    assert expert_parallel and routed_scale == 2.5

    for proj in ("gate_up_proj", "down_proj"):
        unflipped = DeepseekV2MLP(512, 128, bf16=True)
        getattr(unflipped, proj)._tpu_weight_flipped = False
        assert bridge._admit(_glm_runner(unflipped), 2) is None, proj
        kept = DeepseekV2MLP(512, 128, bf16=True)
        setattr(getattr(kept, proj), KEEP_VLLM_LAYOUT_ATTR, True)
        assert bridge._admit(_glm_runner(kept), 2) is None, proj
        f32 = DeepseekV2MLP(512, 128, bf16=True)
        lin = getattr(f32, proj)
        lin.weight = torch.nn.Parameter(lin.weight.float(), requires_grad=False)
        assert bridge._admit(_glm_runner(f32), 2) is None, proj
        other_method = DeepseekV2MLP(512, 128, bf16=True)
        getattr(other_method, proj).quant_method = object()
        assert bridge._admit(_glm_runner(other_method), 2) is None, proj
    one_scale = DeepseekV2MLP(512, 128, bf16=True)
    one_scale.down_proj.weight_scale = torch.ones(512)
    assert bridge._admit(_glm_runner(one_scale), 2) is None
    fp32_act = _glm_runner(DeepseekV2MLP(512, 128, bf16=True), dtype=torch.float32)
    assert bridge._admit(fp32_act, 2) is None


@pytest.mark.parametrize("shared_bf16", [False, True])
def test_check_vmem_forwards_shared_dtype(monkeypatch, shared_bf16):
    """_check_vmem sizes a bf16 shared expert as bf16 (shared_dtype forwarded
    to vmem_bytes) and refuses a cap that needs more VMEM than the TPU has."""
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    calls = []

    def fake_vmem_bytes(*args, shared_dtype=None):
        calls.append((args, shared_dtype))
        return 100

    monkeypatch.setattr(bridge, "vmem_bytes", fake_vmem_bytes)
    monkeypatch.setattr(
        pltpu, "get_tpu_info", lambda: SimpleNamespace(vmem_capacity_bytes=100)
    )
    layer = SimpleNamespace(
        w13_weight=torch.zeros((4, 512, 256), dtype=torch.float8_e4m3fn)
    )
    bridge._check_vmem(64, layer, 128, 2, shared_bf16)
    assert calls == [
        (
            (64, 512, 128, 128, 4, 2, jnp.dtype(jnp.float8_e4m3fn)),
            jnp.bfloat16 if shared_bf16 else None,
        )
    ]
    monkeypatch.setattr(
        pltpu, "get_tpu_info", lambda: SimpleNamespace(vmem_capacity_bytes=99)
    )
    with pytest.raises(ValueError, match="FUSED_MOE_DECODE_KERNEL_MAX_TOKENS=64"):
        bridge._check_vmem(64, layer, 128, 2, shared_bf16)


@pytest.mark.parametrize("gated", [False, True])
def test_bf16_shared_fallback(monkeypatch, gated):
    """Above the cap with a bf16 shared expert (None scales): plain matmuls,
    no _quantized_matmul_jax, as VllmUnquantizedLinearMethod computes it."""
    monkeypatch.setattr(bridge, "fused_moe_func", lambda x, *a, **k: x)

    def no_qmm(*_a):
        raise AssertionError("a bf16 shared expert must not be quantized")

    monkeypatch.setattr(bridge, "_quantized_matmul_jax", no_qmm)
    monkeypatch.setattr(bridge, "resolve_onehot_permute_threshold", lambda: 0)
    rng = np.random.default_rng(1)
    x, w1s, w2s, wg = (
        rng.normal(size=s).astype(np.float32) for s in ((4, H), (H, 4), (2, H), (1, H))
    )
    w = np.zeros((1, 1), np.float32)

    def body(x):
        return bridge._layer(
            np.array([[0, 0]], np.int32),
            x,
            *([w] * 4),
            w1s,
            None,
            w2s,
            None,
            wg if gated else None,
            np.zeros((4, 2), np.float32),
            np.zeros((4, 2), np.int32),
            n_ranks=1,
            topk=2,
            expert_parallel=False,
            max_tokens=1,
            shared_gated=gated,
        )

    with jax.default_matmul_precision("float32"):
        got = np.asarray(jax.vmap(body, axis_name=EP_AXIS_NAME)(x[None])[0])
    gate_up = x @ w1s
    shared = (np.asarray(jax.nn.silu(gate_up[:, :2])) * gate_up[:, 2:]) @ w2s
    if gated:
        shared = np.asarray(jax.nn.sigmoid(x @ wg.T)) * shared
    np.testing.assert_allclose(got, x + shared, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("shared_gated", [False, True])
@pytest.mark.parametrize("shared_quantized", [True, False])
@pytest.mark.parametrize("expert_parallel", [False, True])
@pytest.mark.parametrize("tokens", [4, 6])
def test_build_op_matches_layer_below_and_above_cap(
    monkeypatch, tokens, expert_parallel, shared_quantized, shared_gated
):
    """Real `_build_op` builds a sharded `jax_op` for all four operand
    signatures: 12 operands, plus the replicated shared-expert gate when gated
    (13), minus the two shared scales for a bf16 shared expert (10 or 11). It
    forwards every operand, the gate included, and matches `_layer` below and
    above `max_tokens` on a 1-device mesh."""
    from unittest.mock import Mock

    import jax.numpy as jnp
    from jax.sharding import Mesh, PartitionSpec

    monkeypatch.setattr(bridge, "_OPS", {})
    captured: dict = {}

    def fake_jax_op(name, fn, **kwargs):
        captured["name"] = name
        captured["fn"] = fn
        captured["kwargs"] = kwargs
        return Mock()

    def fake_kernel(
        rank_idx,
        x_,
        w1_,
        w2_,
        w1s_,
        w2s_,
        sw1_,
        sw1s_,
        sw2_,
        sw2s_,
        sg_,
        tw_,
        ti_,
        *,
        n_ranks,
        expert_start,
        routed_scale,
    ):
        assert (sg_ is None) is (not shared_gated)
        assert (sw1s_ is None) is (sw2s_ is None) is (not shared_quantized)
        assert ti_.dtype == jnp.int32
        assert n_ranks == 1
        assert routed_scale == 2.5
        es = jnp.zeros((), jnp.int32) if expert_start is None else expert_start
        scalar = (
            1.0 * jnp.sum(rank_idx.astype(jnp.float32))
            + 2.0 * jnp.sum(es.astype(jnp.float32))
            + 3.0 * jnp.sum(w1_)
            + 5.0 * jnp.sum(w2_)
            + 7.0 * jnp.sum(w1s_)
            + 11.0 * jnp.sum(w2s_)
            + 13.0 * jnp.sum(sw1_)
            + 17.0 * (0.0 if sw1s_ is None else jnp.sum(sw1s_))
            + 19.0 * jnp.sum(sw2_)
            + 23.0 * (0.0 if sw2s_ is None else jnp.sum(sw2s_))
            + 29.0 * jnp.sum(tw_)
            + 31.0 * jnp.sum(ti_.astype(jnp.float32))
            + 37.0 * (0.0 if sg_ is None else jnp.sum(sg_))
        )
        return x_ * routed_scale + scalar

    def fake_fused_moe(
        x_, w1_, w2_, w1s_, w2s_, _g1, _g2, tw_, ti_, start_, *, use_ep, **_kwargs
    ):
        assert ti_.dtype == jnp.int32
        assert use_ep is expert_parallel
        scalar = (
            2.0 * jnp.sum(start_.astype(jnp.float32))
            + 3.0 * jnp.sum(w1_)
            + 5.0 * jnp.sum(w2_)
            + 7.0 * jnp.sum(w1s_)
            + 11.0 * jnp.sum(w2s_)
            + 29.0 * jnp.sum(tw_)
            + 31.0 * jnp.sum(ti_.astype(jnp.float32))
        )
        return x_ + scalar

    monkeypatch.setattr(bridge, "jax_op", fake_jax_op)
    monkeypatch.setattr(bridge, "_kernel_body", fake_kernel)
    monkeypatch.setattr(bridge, "fused_moe_func", fake_fused_moe)
    monkeypatch.setattr(bridge, "_quantized_matmul_jax", lambda a, w, s: a @ (w * s))
    monkeypatch.setattr(bridge, "resolve_onehot_permute_threshold", lambda: 0)
    monkeypatch.setattr(bridge, "plan_weight_ring", lambda *a, **k: (None, 3))

    mesh = Mesh(np.array(jax.devices()[:1]), (EP_AXIS_NAME,))
    bridge._build_op(
        mesh,
        n_ranks=1,
        topk=2,
        expert_parallel=expert_parallel,
        max_tokens=4,
        shared_gated=shared_gated,
        routed_scale=2.5,
        shared_quantized=shared_quantized,
    )
    spec = PartitionSpec(EP_AXIS_NAME)
    names = bridge._op_operands(shared_gated, shared_quantized)
    assert len(names) == 10 + 2 * shared_quantized + shared_gated
    # Per-rank operands are sharded; the gate is replicated.
    assert captured["kwargs"]["input_partition_specs"] == tuple(
        PartitionSpec() if n == "shared_gate_weight" else spec for n in names
    )
    assert captured["kwargs"]["output_partition_specs"] == spec

    rng = np.random.default_rng(7)
    x = jnp.asarray(rng.normal(size=(tokens, H)).astype(np.float32))
    w1 = jnp.asarray(rng.normal(size=(2, H, 4)).astype(np.float32))
    w2 = jnp.asarray(rng.normal(size=(2, 2, H)).astype(np.float32))
    w1_scale = jnp.asarray(rng.normal(size=(2, 1, 1, 4)).astype(np.float32))
    w2_scale = jnp.asarray(rng.normal(size=(2, 1, 1, H)).astype(np.float32))
    shared_w1 = jnp.asarray(rng.normal(size=(H, 4)).astype(np.float32))
    shared_w1_scale = jnp.asarray(rng.normal(size=(4,)).astype(np.float32))
    shared_w2 = jnp.asarray(rng.normal(size=(2, H)).astype(np.float32))
    shared_w2_scale = jnp.asarray(rng.normal(size=(H,)).astype(np.float32))
    if not shared_quantized:
        shared_w1_scale = shared_w2_scale = None
    gate = jnp.asarray(rng.normal(size=(1, H)).astype(np.float32))
    shared_gate_weight = gate if shared_gated else None
    tw = jnp.asarray(rng.normal(size=(tokens, 2)).astype(np.float32))
    ti = jnp.asarray(rng.integers(0, 4, size=(tokens, 2), dtype=np.int64))
    rank = jnp.asarray([[3, 192]], dtype=jnp.int32)

    operands = tuple(
        a
        for a in (
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            shared_w1,
            shared_w1_scale,
            shared_w2,
            shared_w2_scale,
            shared_gate_weight,
            tw,
            ti,
            rank,
        )
        if a is not None
    )
    sig = inspect.signature(captured["fn"])
    assert tuple(sig.parameters) == names

    def ref_layer(x_):
        return bridge._layer(
            rank,
            x_,
            w1,
            w2,
            w1_scale,
            w2_scale,
            shared_w1,
            shared_w1_scale,
            shared_w2,
            shared_w2_scale,
            shared_gate_weight,
            tw,
            ti.astype(jnp.int32),
            n_ranks=1,
            topk=2,
            expert_parallel=expert_parallel,
            max_tokens=4,
            shared_gated=shared_gated,
            routed_scale=2.5,
        )

    with jax.default_matmul_precision("float32"):
        got = np.asarray(captured["fn"](*operands))
        expected = np.asarray(jax.vmap(ref_layer, axis_name=EP_AXIS_NAME)(x[None])[0])
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)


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
        lambda model, what="model": armed.append((model, what)) or 1,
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
    assert armed == [(runner.model, "target model")]


def test_arm_runner_models_arms_the_draft_model(monkeypatch):
    armed = _record_arms(monkeypatch)
    drafter = SimpleNamespace(draft_model=torch.nn.Linear(1, 1))
    runner = _Runner(drafter)
    assert bridge.arm_runner_models(runner) == 2
    assert armed == [
        (runner.model, "target model"),
        (drafter.draft_model, "draft model"),
    ]


def test_arm_runner_models_skips_a_draft_that_is_the_target(monkeypatch):
    """A drafter sharing the target module is not armed twice."""
    armed = _record_arms(monkeypatch)
    runner = _Runner(None)
    runner.drafter = SimpleNamespace(draft_model=runner.model)
    assert bridge.arm_runner_models(runner) == 1
    assert armed == [(runner.model, "target model")]


def test_admit_tp1_single_rank(monkeypatch):
    """A TP=1 non-EP FP8 MoE layer is admitted with n_ranks=1 when h % 512 == 0."""
    import vllm.distributed

    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 1
    )
    runner = _glm_runner(DeepseekV2MLP(512, 128), n=1, h=512)
    runner.moe_config.moe_parallel_config.use_ep = False
    admitted = bridge._admit(runner, 1)
    assert admitted is not None
    shared, expert_parallel, routed_scale = admitted
    assert shared[4] is None and not expert_parallel and routed_scale == 2.5


@pytest.mark.parametrize(
    ("n_ranks", "h"),
    [(1, 256), (1, 768), (2, 256)],
)
def test_admission_declines_hidden_not_multiple_of_q_block(monkeypatch, n_ranks, h):
    """The kernel quantizes hidden states in blocks of Q_BLOCK (512) columns;
    _admit must decline hidden sizes that divide n_ranks * 128 but not 512 so
    the layer stays on GMM instead of crashing at trace time."""
    import vllm.distributed

    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: n_ranks
    )
    runner = _glm_runner(DeepseekV2MLP(h, 128), n=n_ranks, h=h)
    runner.moe_config.moe_parallel_config.use_ep = False
    assert bridge._admit(runner, n_ranks) is None


def _make_single_rank_fake_runner():
    """Minimal VllmMoERunner stand-in for single-rank TP=1 arming tests."""
    from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner

    class _FakeMoERunner(VllmMoERunner):
        @property
        def _quant_method(self):
            return self._qm

        def __init__(self):
            torch.nn.Module.__init__(self)
            base = _glm_runner(DeepseekV2MLP(512, 128), n=1, h=512)
            base.moe_config.moe_parallel_config.use_ep = False
            base.moe_config.moe_parallel_config.pcp_size = 1
            base.moe_config.experts_per_token = 2
            self.moe_config = base.moe_config
            self._qm = base._quant_method
            self.routed_experts = torch.nn.Module()
            self.routed_experts.moe_config = base.moe_config
            for attr in (
                "w13_weight",
                "w2_weight",
                "w13_weight_scale_inv",
                "w2_weight_scale_inv",
            ):
                setattr(self.routed_experts, attr, getattr(base.routed_experts, attr))
            self.routed_input_transform = None
            self.routed_output_transform = None
            self.routed_scaling_factor = 1.0
            self.shared_expert_gate = None
            self._shared_experts = base._shared_experts

        def _select_forward(self):
            return lambda *a, **k: None

    return _FakeMoERunner()


def test_arm_fused_moe_decode_single_rank_fallback(monkeypatch):
    """When build_ep_mesh() returns None at TP=1, arm_fused_moe_decode falls
    back to build_single_rank_mesh() and uses mesh index 0."""
    import vllm.distributed
    from jax.sharding import Mesh

    class _Dev:
        id = 1
        process_index = 0
        device_kind = "TPU7x"

    fake_mesh = Mesh(np.array([_Dev()]), axis_names=(EP_AXIS_NAME,))
    model = torch.nn.ModuleList([_make_single_rank_fake_runner()])
    monkeypatch.setenv("FUSED_MOE_DECODE_KERNEL", "1")
    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(bridge, "build_ep_mesh", lambda: None)
    monkeypatch.setattr(bridge, "build_single_rank_mesh", lambda: fake_mesh)
    monkeypatch.setattr(bridge, "_check_vmem", lambda *a, **k: None)
    monkeypatch.setattr(bridge, "_build_op", lambda *a, **k: "fake_op")
    monkeypatch.setattr(bridge, "_RANK_BUFFER", None)
    monkeypatch.setattr(bridge, "_RANK_BUFFER_START", 0)
    monkeypatch.setattr(bridge, "_RANK_BUFFER_INDEX", None)
    monkeypatch.setattr(
        "vllm_torchtpu.layers.adapter.moe_routing.get_experts_start", lambda _: 0
    )

    armed = bridge.arm_fused_moe_decode(model, "target model")
    assert armed == 1
    assert bridge._RANK_BUFFER_INDEX == 0
    assert bridge._RANK_BUFFER.tolist() == [[0, 0]]
    assert getattr(model[0]._quant_method, bridge.FUSED_MOE_DECODE_OP_ATTR) == "fake_op"


def test_arm_fused_moe_decode_skips_when_single_rank_mesh_raises(monkeypatch, caplog):
    """When build_single_rank_mesh() raises (e.g. global_device_id unavailable),
    arm_fused_moe_decode catches it, logs 'not armed: no mesh', declines to arm,
    and leaves ep_device_placement_key empty."""
    import logging
    from unittest.mock import Mock

    from torch_tpu._internal.distributed import tpu_distributed
    from vllm.distributed import parallel_state

    import vllm_torchtpu.distributed.ep_mesh as ep_mesh

    monkeypatch.setattr(ep_mesh, "_SINGLE_RANK_MESH_CACHE", {})
    monkeypatch.setattr(ep_mesh, "_GATHERED_DEVICE_IDS", {})
    monkeypatch.setattr(ep_mesh, "_PLACEMENT_KEY_READ", False)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(
        parallel_state, "get_tensor_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(
        tpu_distributed,
        "global_device_id",
        Mock(side_effect=RuntimeError("PJRT not initialized")),
    )
    monkeypatch.setenv("FUSED_MOE_DECODE_KERNEL", "1")
    monkeypatch.setattr(bridge, "build_ep_mesh", lambda: None)
    monkeypatch.setattr(bridge, "_check_same_arming_on_every_rank", lambda *a: None)

    runner = _make_single_rank_fake_runner()
    model = torch.nn.ModuleList([runner])
    with caplog.at_level(logging.WARNING, logger=bridge.logger.name):
        armed = bridge.arm_fused_moe_decode(model, "target model")

    assert armed == 0
    assert "Fused MoE decode kernel not armed: no mesh" in caplog.text
    assert "PJRT not initialized" in caplog.text
    assert ep_mesh.ep_device_placement_key() == ()
    assert not hasattr(runner._quant_method, bridge.FUSED_MOE_DECODE_OP_ATTR)


def test_shared_slice_declines_bias_and_reduce_results(monkeypatch):
    import vllm.distributed

    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2
    )
    mlp_bias = DeepseekV2MLP(512, 128)
    mlp_bias.down_proj.bias = torch.zeros(512)
    assert bridge._admit(_glm_runner(mlp_bias), 2) is None

    mlp_gate_up_bias = DeepseekV2MLP(512, 128)
    mlp_gate_up_bias.gate_up_proj.bias = torch.zeros(256)
    assert bridge._admit(_glm_runner(mlp_gate_up_bias), 2) is None

    mlp_reduced = DeepseekV2MLP(512, 128)
    mlp_reduced.down_proj.reduce_results = True
    assert bridge._admit(_glm_runner(mlp_reduced), 2) is None


def test_admission_declines_hash_routing(monkeypatch):
    """Layers with a hash-routing table are declined: stock FP8 does not pass
    input_ids to moe_routing.route, so admitting them would risk cross-cap
    routing divergence."""
    import vllm.distributed

    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2
    )
    runner = _glm_runner(DeepseekV2MLP(512, 128))
    assert bridge._admit(runner, 2) is not None
    runner.routed_experts.hash_indices_table = torch.zeros((16, 2), dtype=torch.int32)
    assert bridge._admit(runner, 2) is None


@pytest.mark.parametrize("kernel", ["adaptive", "fused_ep"])
def test_admission_declines_adaptive_and_fused_ep(monkeypatch, kernel):
    """fp8.py apply_monolithic serves adaptive / fused EP ahead of
    fused_moe_decode; _admit must decline so runner-level decode dispatch does
    not mix kernels across the token cap."""
    import vllm.distributed

    from vllm_torchtpu.layers.adapter.fused_moe_ep import FUSED_MOE_EP_OP_ATTR

    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2
    )
    runner = _glm_runner(DeepseekV2MLP(512, 128))
    assert bridge._admit(runner, 2) is not None
    if kernel == "adaptive":
        runner._quant_method._use_adaptive_fused_moe = True
    else:
        setattr(runner._quant_method, FUSED_MOE_EP_OP_ATTR, object())
    assert bridge._admit(runner, 2) is None


@pytest.mark.parametrize(
    "case",
    [
        "hidden_dim_padded",
        "hidden_dim_unpadded_mismatch",
        "has_unpadded_output",
        "routed_input_transform",
        "routed_output_transform",
    ],
)
def test_admission_declines_hidden_dim_padding_and_transforms(monkeypatch, case):
    """Every armed layer requires unpadded hidden_dim == w1.shape[1] and no
    routed input/output transforms, so _admit declines layers that use them."""
    import vllm.distributed

    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2
    )
    runner = _glm_runner(DeepseekV2MLP(512, 128))
    runner.moe_config.hidden_dim = 512
    for unpadded in (None, 0, 512):
        runner.moe_config.hidden_dim_unpadded = unpadded
        assert bridge._admit(runner, 2) is not None

    if case == "hidden_dim_padded":
        runner.moe_config.hidden_dim = 640
    elif case == "hidden_dim_unpadded_mismatch":
        runner.moe_config.hidden_dim_unpadded = 384
    elif case == "has_unpadded_output":
        monkeypatch.setattr(
            VllmFp8MoEMethodTPU, "has_unpadded_output", property(lambda self: True)
        )
    elif case == "routed_input_transform":
        runner.routed_input_transform = object()
    else:
        runner.routed_output_transform = object()
    assert bridge._admit(runner, 2) is None


# ---------------------------------------------------------------------------
# Trace-time static bucket dispatch and shape_variants placeholder parity
# ---------------------------------------------------------------------------

_fmd_test_lib = torch.library.Library("tpu_fmd_static_dispatch_test", "FRAGMENT")
_fmd_test_lib.define(
    "decode_gated("
    "Tensor x, Tensor w1, Tensor w2, Tensor w1s, Tensor w2s, "
    "Tensor sw1, Tensor sw1s, Tensor sw2, Tensor sw2s, Tensor sg, "
    "Tensor tw, Tensor ti, Tensor rk"
    ") -> Tensor"
)
_fmd_test_lib.impl(
    "decode_gated",
    lambda x, w1, w2, w1s, w2s, sw1, sw1s, sw2, sw2s, sg, tw, ti, rk: (
        x + sw1.float().sum() + sw2.float().sum() + sg.float().sum()
    ),
    "CPU",
)
torch.library.register_fake(
    "tpu_fmd_static_dispatch_test::decode_gated",
    lambda x, *_a: torch.empty_like(x),
)
_fmd_test_lib.define(
    "decode_ungated("
    "Tensor x, Tensor w1, Tensor w2, Tensor w1s, Tensor w2s, "
    "Tensor sw1, Tensor sw1s, Tensor sw2, Tensor sw2s, "
    "Tensor tw, Tensor ti, Tensor rk"
    ") -> Tensor"
)
_fmd_test_lib.impl(
    "decode_ungated",
    lambda x, w1, w2, w1s, w2s, sw1, sw1s, sw2, sw2s, tw, ti, rk: (
        x + sw1.float().sum() + sw2.float().sum()
    ),
    "CPU",
)
torch.library.register_fake(
    "tpu_fmd_static_dispatch_test::decode_ungated",
    lambda x, *_a: torch.empty_like(x),
)
# bf16 shared expert: the same ops without the two shared scale operands.
_fmd_test_lib.define(
    "decode_gated_sbf16("
    "Tensor x, Tensor w1, Tensor w2, Tensor w1s, Tensor w2s, "
    "Tensor sw1, Tensor sw2, Tensor sg, Tensor tw, Tensor ti, Tensor rk"
    ") -> Tensor"
)
_fmd_test_lib.impl(
    "decode_gated_sbf16",
    lambda x, w1, w2, w1s, w2s, sw1, sw2, sg, tw, ti, rk: (
        x + sw1.float().sum() + sw2.float().sum() + sg.float().sum()
    ),
    "CPU",
)
torch.library.register_fake(
    "tpu_fmd_static_dispatch_test::decode_gated_sbf16",
    lambda x, *_a: torch.empty_like(x),
)
_fmd_test_lib.define(
    "decode_ungated_sbf16("
    "Tensor x, Tensor w1, Tensor w2, Tensor w1s, Tensor w2s, "
    "Tensor sw1, Tensor sw2, Tensor tw, Tensor ti, Tensor rk"
    ") -> Tensor"
)
_fmd_test_lib.impl(
    "decode_ungated_sbf16",
    lambda x, w1, w2, w1s, w2s, sw1, sw2, tw, ti, rk: (
        x + sw1.float().sum() + sw2.float().sum()
    ),
    "CPU",
)
torch.library.register_fake(
    "tpu_fmd_static_dispatch_test::decode_ungated_sbf16",
    lambda x, *_a: torch.empty_like(x),
)
_fmd_test_lib.define(
    "gmm("
    "Tensor x, Tensor w1, Tensor w2, Tensor w1s, Tensor w2s, "
    "Tensor tw, Tensor ti, Tensor es"
    ") -> Tensor"
)
_fmd_test_lib.impl("gmm", lambda x, *_a: x * 2.0, "CPU")
torch.library.register_fake(
    "tpu_fmd_static_dispatch_test::gmm",
    lambda x, *_a: torch.empty_like(x),
)
_fmd_test_lib.define("split_barrier(Tensor x) -> Tensor")
_fmd_test_lib.impl("split_barrier", lambda x: x, "CPU")
torch.library.register_fake(
    "tpu_fmd_static_dispatch_test::split_barrier",
    lambda x: torch.empty_like(x),
)
_fmd_test_lib.define("qmm(Tensor x, Tensor w, Tensor s) -> Tensor")
_fmd_test_lib.impl("qmm", lambda x, w, s: (x @ w.to(x.dtype)) * s.to(x.dtype), "CPU")
torch.library.register_fake(
    "tpu_fmd_static_dispatch_test::qmm",
    lambda x, w, _s: x.new_empty((*x.shape[:-1], w.shape[-1])),
)
_fmd_test_lib.define("mm(Tensor x, Tensor w) -> Tensor")
_fmd_test_lib.impl("mm", lambda x, w: x @ w.to(x.dtype), "CPU")
torch.library.register_fake(
    "tpu_fmd_static_dispatch_test::mm",
    lambda x, w: x.new_empty((*x.shape[:-1], w.shape[-1])),
)
_ALL_REDUCE_SINK: list[int] | None = None


def _all_reduce_op_impl(x: torch.Tensor) -> torch.Tensor:
    if _ALL_REDUCE_SINK is not None:
        _ALL_REDUCE_SINK.append(x.shape[0])
    return x * 3.0


_fmd_test_lib.define("all_reduce(Tensor x) -> Tensor")
_fmd_test_lib.impl("all_reduce", _all_reduce_op_impl, "CPU")
torch.library.register_fake(
    "tpu_fmd_static_dispatch_test::all_reduce",
    lambda x: torch.empty_like(x),
)
_DECODE_GATED_OP = torch.ops.tpu_fmd_static_dispatch_test.decode_gated
_DECODE_UNGATED_OP = torch.ops.tpu_fmd_static_dispatch_test.decode_ungated
_DECODE_GATED_SBF16_OP = torch.ops.tpu_fmd_static_dispatch_test.decode_gated_sbf16
_DECODE_UNGATED_SBF16_OP = torch.ops.tpu_fmd_static_dispatch_test.decode_ungated_sbf16
_GMM_OP = torch.ops.tpu_fmd_static_dispatch_test.gmm
_SPLIT_BARRIER_OP = torch.ops.tpu_fmd_static_dispatch_test.split_barrier
_STUB_QMM_OP = torch.ops.tpu_fmd_static_dispatch_test.qmm
# VllmUnquantizedLinearMethod.apply: matmul(x, weight), x read first.
_STUB_MM_OP = torch.ops.tpu_fmd_static_dispatch_test.mm
_ALL_REDUCE_OP = torch.ops.tpu_fmd_static_dispatch_test.all_reduce


class _StubLinear(torch.nn.Module):
    def __init__(self, k: int, n: int, *, scaled: bool = True, kmajor: bool = False):
        super().__init__()
        self._scaled = scaled
        self._kmajor = kmajor
        dtype = torch.float8_e4m3fn if scaled else torch.bfloat16
        self.weight = torch.nn.Parameter(
            torch.zeros((k, n), dtype=dtype), requires_grad=False
        )
        self.bias = None
        self.reduce_results = False
        if scaled:
            self.weight_scale = torch.nn.Parameter(
                torch.ones(n, dtype=torch.float32), requires_grad=False
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        if self._scaled:
            return _STUB_QMM_OP(x, self.weight, self.weight_scale), None
        if self._kmajor:
            return _STUB_MM_OP(x, self.weight), None
        return torch.matmul(x, self.weight.to(x.dtype)), None


class _StubSharedMLP(torch.nn.Module):
    def __init__(self, h: int, i_s: int, *, gated: bool, scaled: bool = True):
        super().__init__()
        self.gate_up_proj = _StubLinear(h, 2 * i_s, scaled=scaled, kmajor=True)
        self.down_proj = _StubLinear(i_s, h, scaled=scaled, kmajor=True)
        self.expert_gate = _StubLinear(h, 1, scaled=False) if gated else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu, _ = self.gate_up_proj(x)
        i_s = gu.shape[-1] // 2
        out, _ = self.down_proj(torch.nn.functional.silu(gu[:, :i_s]) * gu[:, i_s:])
        if self.expert_gate is not None:
            out = torch.sigmoid(self.expert_gate(x)[0]) * out
        return out


class _StubSharedExperts(torch.nn.Module):
    def __init__(self, layer: torch.nn.Module):
        super().__init__()
        self._layer = layer
        self.output: torch.Tensor | None = None

    def maybe_forward_async(self, shared_experts_input: torch.Tensor | None) -> bool:
        return False

    def __call__(self, shared_experts_input: torch.Tensor, order: object) -> None:
        self.output = self._layer(shared_experts_input)


class _StubRoutedExperts(torch.nn.Module):
    def __init__(
        self,
        qm: VllmFp8MoEMethodTPU,
        e: int,
        h: int,
        i: int,
        *,
        ep: bool,
        moe_config: SimpleNamespace | None = None,
    ):
        super().__init__()
        self.quant_method = qm
        self.w13_weight = torch.nn.Parameter(
            torch.zeros((e, h, 2 * i), dtype=torch.float8_e4m3fn), requires_grad=False
        )
        self.w2_weight = torch.nn.Parameter(
            torch.zeros((e, i, h), dtype=torch.float8_e4m3fn), requires_grad=False
        )
        self.w13_weight_scale_inv = torch.nn.Parameter(
            torch.ones((e, 1, 1, 2 * i), dtype=torch.float32), requires_grad=False
        )
        self.w2_weight_scale_inv = torch.nn.Parameter(
            torch.ones((e, 1, 1, h), dtype=torch.float32), requires_grad=False
        )
        self.register_buffer(
            "_experts_start",
            torch.tensor(0, dtype=torch.int32) if ep else None,
            persistent=False,
        )
        self.moe_config = (
            moe_config
            if moe_config is not None
            else SimpleNamespace(experts_per_token=2, is_sequence_parallel=False)
        )
        self.capture_fn = None
        self._tpu_routing_counts = None

    def _ensure_moe_quant_config_init(self) -> None:
        return None

    def forward_monolithic(
        self,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        x_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.quant_method.apply_monolithic(
            self, x, router_logits, input_ids=input_ids, x_scale=x_scale
        )


def _build_static_dispatch_runner(
    *,
    gated: bool,
    ep: bool,
    has_gate: bool = False,
    max_tokens: int = 16,
    routed_scale: float = 1.0,
    layer_name: str = "model.layers.0.mlp.experts",
    shared_bf16: bool = False,
):
    from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner

    h, i, i_s, e = 8, 4, 4, 2
    qm = VllmFp8MoEMethodTPU.__new__(VllmFp8MoEMethodTPU)
    qm._tpu_activation_str = "silu"
    qm._tpu_topk_weights_float32 = False
    qm._use_adaptive_fused_moe = False
    qm.moe_kernel = None
    ops = {
        (True, False): _DECODE_GATED_OP,
        (False, False): _DECODE_UNGATED_OP,
        (True, True): _DECODE_GATED_SBF16_OP,
        (False, True): _DECODE_UNGATED_SBF16_OP,
    }
    setattr(qm, bridge.FUSED_MOE_DECODE_OP_ATTR, ops[gated, shared_bf16])
    setattr(qm, bridge._QM_STATIC_DISPATCH_ATTR, True)

    par = SimpleNamespace(
        use_ep=ep, ep_size=2 if ep else 1, dp_size=1, tp_size=2, pcp_size=1
    )
    moe_config = SimpleNamespace(
        moe_parallel_config=par,
        hidden_dim=h,
        hidden_dim_unpadded=0,
        is_sequence_parallel=False,
        skip_final_all_reduce=False,
        experts_per_token=2,
        tp_size=2,
        ep_size=2 if ep else 1,
        dp_size=1,
        pcp_size=1,
        sp_size=1,
        use_ep=ep,
        in_dtype=torch.bfloat16,
    )

    runner = VllmMoERunner.__new__(VllmMoERunner)
    torch.nn.Module.__init__(runner)
    runner.layer_name = layer_name
    runner.moe_config = moe_config
    runner.router = SimpleNamespace(prepare_monolithic_logits=lambda logits: logits)
    runner.routed_experts = _StubRoutedExperts(
        qm, e, h, i, ep=ep, moe_config=moe_config
    )
    runner._shared_experts = _StubSharedExperts(
        _StubSharedMLP(h, i_s, gated=gated, scaled=not shared_bf16)
    )
    runner.gate = _StubLinear(h, 4, scaled=False) if has_gate else None
    runner.shared_expert_gate = None
    runner._fse_fuse_gate = False
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    runner.routed_scaling_factor = routed_scale
    runner._forward_entry = lambda h_, l_, s_, i_, _n, _u: runner._forward_impl(
        h_, l_, s_, i_
    )
    object.__setattr__(runner, bridge.RUNNER_ARMED_ATTR, True)
    object.__setattr__(runner, bridge.RUNNER_MAX_TOKENS_ATTR, max_tokens)
    object.__setattr__(runner, bridge.RUNNER_SHARED_QUANTIZED_ATTR, not shared_bf16)
    return runner


def _patch_cpu_moe_runtime(monkeypatch, *, all_reduce_calls: list | None = None):
    from contextlib import nullcontext

    from vllm.model_executor.layers.fused_moe.runner import moe_runner as vllm_mr

    from vllm_torchtpu.layers.adapter import moe_routing
    from vllm_torchtpu.layers.adapter.quantization import fp8 as fp8_mod

    monkeypatch.setattr(
        bridge, "_RANK_BUFFER", torch.tensor([[0, 0]], dtype=torch.int32)
    )
    monkeypatch.setattr(envs, "TPU_MOE_SKIP_PADDED_TOKENS", False)
    monkeypatch.setattr(envs, "TPU_MOE_FP8_ALL_GATHER", False)
    monkeypatch.setattr(envs, "USE_MOE_FUSED_EP_KERNEL", False)
    monkeypatch.setattr(
        fp8_mod, "enable_pipelined_collective_and_compute", lambda: False
    )
    monkeypatch.setattr(
        moe_routing,
        "route",
        lambda layer, x, logits, topk_weights_float32=False: (
            logits[:, :2],
            torch.zeros((x.shape[0], 2), dtype=torch.int32, device=x.device),
        ),
    )

    def _stub_gmm(**kwargs):
        es = kwargs["experts_start"]
        if es is None:
            es = torch.zeros(
                (), dtype=torch.int32, device=kwargs["hidden_states"].device
            )
        return _GMM_OP(
            kwargs["hidden_states"],
            kwargs["w1"],
            kwargs["w2"],
            kwargs["w1_scale"],
            kwargs["w2_scale"],
            kwargs["topk_weights"],
            kwargs["topk_ids"],
            es,
        )

    monkeypatch.setattr(fp8_mod, "fused_moe_gmm", _stub_gmm)

    import sys

    monkeypatch.setattr(sys.modules[__name__], "_ALL_REDUCE_SINK", all_reduce_calls)
    monkeypatch.setattr(
        vllm_mr, "tensor_model_parallel_all_reduce", lambda x: _ALL_REDUCE_OP(x)
    )
    monkeypatch.setattr(
        vllm_mr.MoERunner, "_sequence_parallel_context", lambda self: nullcontext()
    )


@pytest.mark.parametrize("shared_bf16", [False, True])
def test_arm_preserves_shared_experts_and_scaling(monkeypatch, caplog, shared_bf16):
    """Arming a VllmMoERunner with dp=1, pcp=1 keeps shared experts and
    routed_scaling_factor intact so m > max_tokens runs unmodified MoERunner.
    A bf16 shared expert reaches the cross-rank signature, the VMEM check and
    the op as unquantized."""
    import logging

    import vllm.distributed

    monkeypatch.setattr(envs, "FUSED_MOE_DECODE_KERNEL", True)
    monkeypatch.setattr(envs, "FUSED_MOE_DECODE_KERNEL_MAX_TOKENS", 64)
    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2
    )
    monkeypatch.setattr(
        bridge, "build_ep_mesh", lambda: SimpleNamespace(shape={EP_AXIS_NAME: 2})
    )
    monkeypatch.setattr(bridge, "ep_mesh_index", lambda: 0)
    vmem_calls, signatures = [], []
    monkeypatch.setattr(bridge, "_check_vmem", lambda *a, **k: vmem_calls.append(a))
    monkeypatch.setattr(
        bridge,
        "_check_same_arming_on_every_rank",
        lambda signature, what: signatures.append(signature),
    )
    monkeypatch.setattr(bridge, "_RANK_BUFFER", None)
    built_calls = []
    monkeypatch.setattr(
        bridge,
        "_build_op",
        lambda *a, **k: built_calls.append((a, k)) or _DECODE_UNGATED_OP,
    )

    runner = _glm_runner(DeepseekV2MLP(512, 128, bf16=shared_bf16))
    qm = runner._quant_method
    model = torch.nn.Module()
    model.add_module("runner", runner)

    with caplog.at_level(logging.INFO, logger=bridge.logger.name):
        assert bridge.arm_fused_moe_decode(model) == 1
    assert (
        "stock MoERunner above in warmup/eager, in-op GMM for modules compiled "
        "outside warmup" in caplog.text
    )
    assert runner._shared_experts is not None
    assert runner.routed_scaling_factor == 2.5
    assert getattr(runner, bridge.RUNNER_ARMED_ATTR) is True
    assert getattr(runner, bridge.RUNNER_MAX_TOKENS_ATTR) == 64
    assert getattr(qm, bridge.FUSED_MOE_DECODE_OP_ATTR) is _DECODE_UNGATED_OP
    assert getattr(qm, bridge._QM_STATIC_DISPATCH_ATTR) is True
    assert runner._fused_output_is_reduced is False
    assert runner.picks_experts_in_route is True
    assert built_calls[0][0][5] is False  # shared_gated=False
    # _build_op(mesh, n_ranks, topk, ep, max_tokens, gated, scale, quantized)
    assert built_calls[0][0][7] is (not shared_bf16)
    assert [a[4] for a in vmem_calls] == [shared_bf16]  # _check_vmem shared_bf16
    # (layer, expert parallel, gated, routed scale, shared FP8)
    assert signatures[0][1][0][4] is (not shared_bf16)
    assert getattr(runner, bridge.RUNNER_SHARED_QUANTIZED_ATTR) is (not shared_bf16)
    assert f"shared FP8 [{not shared_bf16}]" in caplog.text


def test_static_dispatch_eager_routing_and_live_weight_update(monkeypatch):
    """m <= max_tokens calls the fused op directly against live shared weights;
    m > max_tokens falls through to stock MoERunner + GMM + all-reduce."""
    ar_calls: list[int] = []
    _patch_cpu_moe_runtime(monkeypatch, all_reduce_calls=ar_calls)
    runner = _build_static_dispatch_runner(
        gated=True, ep=False, max_tokens=16, routed_scale=2.5
    )

    x_small = torch.ones((16, 8), dtype=torch.float32)
    logits_small = torch.ones((16, 4), dtype=torch.float32)
    out_before = runner(x_small, logits_small)
    assert ar_calls == []  # decode op reduces internally
    torch.testing.assert_close(out_before, x_small)

    # In-place parameter mutation (e.g. RL weight sync) takes effect without re-arming.
    runner._shared_experts._layer.gate_up_proj.weight.data.fill_(1.0)
    out_after = runner(x_small, logits_small)
    assert ar_calls == []
    expected_delta = runner._shared_experts._layer.gate_up_proj.weight.numel()
    torch.testing.assert_close(out_after, x_small + expected_delta)

    # Above the token cap: unmodified stock path (shared + 2.5 * gmm, then all-reduce).
    runner._shared_experts._layer.gate_up_proj.weight.data.zero_()
    x_large = torch.ones((24, 8), dtype=torch.float32)
    logits_large = torch.ones((24, 4), dtype=torch.float32)
    out_large = runner(x_large, logits_large)
    assert ar_calls == [24]
    # shared=0, gmm=2*x, routed_scale=2.5, all_reduce=3* -> 15 * x.
    torch.testing.assert_close(out_large, x_large * 15.0)


@pytest.mark.parametrize("shared_bf16", [False, True])
@pytest.mark.parametrize("gated", [True, False])
@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("has_gate", [False, True])
def test_static_dispatch_shape_variants_placeholder_parity(
    monkeypatch, gated, ep, has_gate, shared_bf16
):
    """Both sides of the m <= max_tokens trace-time branch produce identical
    ordered FX placeholders both top-level and per subgraph after split_module
    (with TPU_MOE_SKIP_PADDED_TOKENS=1, FP8 or bf16 shared weights, optional
    runner.gate, and a splitting op)."""
    import vllm.distributed.parallel_state as vllm_ps
    from torch.fx.passes.split_module import split_module

    from vllm_torchtpu.compilation import shape_variants
    from vllm_torchtpu.distributed import pcp as tpu_pcp
    from vllm_torchtpu.layers.adapter import token_padding

    ar_calls: list[int] = []
    _patch_cpu_moe_runtime(monkeypatch, all_reduce_calls=ar_calls)
    monkeypatch.setattr(envs, "TPU_MOE_SKIP_PADDED_TOKENS", True)
    pad_state = token_padding.TokenPaddingState.create(64, torch.device("cpu"))
    pad_state.update(10, 16)
    monkeypatch.setattr(token_padding, "_padding_state", pad_state)
    monkeypatch.setattr(vllm_ps, "get_dp_group", lambda: None)
    monkeypatch.setattr(tpu_pcp, "get_pcp_group", lambda: None)

    r0 = _build_static_dispatch_runner(
        gated=gated,
        ep=ep,
        has_gate=has_gate,
        max_tokens=16,
        layer_name="model.layers.0.mlp.experts",
        shared_bf16=shared_bf16,
    )
    r1 = _build_static_dispatch_runner(
        gated=gated,
        ep=ep,
        has_gate=has_gate,
        max_tokens=16,
        layer_name="model.layers.1.mlp.experts",
        shared_bf16=shared_bf16,
    )
    r2 = _build_static_dispatch_runner(
        gated=gated,
        ep=ep,
        has_gate=has_gate,
        max_tokens=16,
        layer_name="model.layers.2.mlp.experts",
        shared_bf16=shared_bf16,
    )

    class SplitThreeLayerMoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.l0 = r0
            self.l1 = r1
            self.l2 = r2

        def forward(self, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
            x = self.l0(x, logits)
            x = self.l1(x, logits)
            x = _SPLIT_BARRIER_OP(x)
            return self.l2(x, logits)

    model = SplitThreeLayerMoE()
    captured: list[
        tuple[tuple, list[str], list[tuple[tuple, list[str]]], object, int]
    ] = []

    def _split_subgraphs(gm: torch.fx.GraphModule) -> list[tuple[tuple, list[str]]]:
        node_to_part: dict[torch.fx.Node, int] = {}
        part = 0
        for node in gm.graph.nodes:
            if node.op in ("placeholder", "output"):
                continue
            if node.target in (_SPLIT_BARRIER_OP, _SPLIT_BARRIER_OP.default):
                part += 1
                node_to_part[node] = part
                part += 1
            else:
                node_to_part[node] = part
        # Match vLLM's piecewise splitter (vllm/compilation/backends.py).
        split_gm = split_module(
            gm,
            None,
            lambda n: node_to_part[n],
            keep_original_order=True,
            tuple_return=True,
        )
        out = []
        for sub_name in ("submod_0", "submod_2"):
            sub = getattr(split_gm, sub_name)
            out.append(
                (
                    shape_variants.graph_signature(sub),
                    [n.name for n in sub.graph.nodes if n.op == "placeholder"],
                )
            )
        return out

    def capture_backend(gm, _example_inputs):
        ar_nodes = sum(
            1
            for n in gm.graph.nodes
            if n.target in (_ALL_REDUCE_OP, _ALL_REDUCE_OP.default)
        )
        captured.append(
            (
                shape_variants.graph_signature(gm),
                [n.name for n in gm.graph.nodes if n.op == "placeholder"],
                _split_subgraphs(gm),
                shape_variants.trace_shape_env(gm),
                ar_nodes,
            )
        )
        return gm

    assert not shape_variants.in_warmup()
    with shape_variants.warmup():
        assert shape_variants.in_warmup()
        for tokens in (16, 32):
            x = torch.ones((tokens, 8), dtype=torch.float32)
            logits = torch.ones((tokens, 4), dtype=torch.float32)
            ar_calls.clear()
            eager_out = model(x, logits)
            expected_ar = [] if tokens <= 16 else [tokens, tokens, tokens]
            assert ar_calls == expected_ar

            torch._dynamo.reset()
            compiled = torch.compile(model, backend=capture_backend, fullgraph=True)
            torch._dynamo.mark_dynamic(x, 0)
            torch._dynamo.mark_dynamic(logits, 0)
            ar_calls.clear()
            compiled_out = compiled(x, logits)
            assert ar_calls == expected_ar
            torch.testing.assert_close(compiled_out, eager_out)
            # 3 layers: decode op returns x (1.0); stock GMM (2x) * AR (3x) = 6^3.
            expected_val = 1.0 if tokens <= 16 else 216.0
            torch.testing.assert_close(compiled_out, torch.full_like(x, expected_val))
    assert not shape_variants.in_warmup()

    (
        (sig_dec, names_dec, subs_dec, env_dec, ar_nodes_dec),
        (sig_pre, names_pre, subs_pre, env_pre, ar_nodes_pre),
    ) = captured
    assert ar_nodes_dec == 0
    assert ar_nodes_pre == 3
    assert sig_dec == sig_pre
    assert names_dec == names_pre
    for (sub_sig_dec, sub_names_dec), (sub_sig_pre, sub_names_pre) in zip(
        subs_dec, subs_pre, strict=True
    ):
        assert sub_sig_dec == sub_sig_pre
        dec_params = [
            n for n in sub_names_dec if n.startswith(("l_self_", "g_import_"))
        ]
        pre_params = [
            n for n in sub_names_pre if n.startswith(("l_self_", "g_import_"))
        ]
        assert dec_params == pre_params
        assert (
            any("modules_gate_parameters_weight" in n for n in dec_params) is has_gate
        )
        assert ("torch.bool", (64,)) in sub_sig_dec
        assert ("torch.int32", (1, 2)) in sub_sig_dec
        assert (("torch.int32", ()) in sub_sig_dec) is ep
    assert shape_variants.unsupported_reason(env_dec, 16) is None
    assert shape_variants.unsupported_reason(env_dec, 32) is not None
    assert shape_variants.unsupported_reason(env_pre, 16) is not None
    assert shape_variants.unsupported_reason(env_pre, 32) is None


def test_static_dispatch_outside_warmup_emits_no_shape_guard(monkeypatch):
    """Modules compiled outside shape_variants.warmup() (e.g. an MTP drafter)
    must not branch on m <= max_tokens so one graph serves every bucket."""
    from vllm_torchtpu.compilation import shape_variants

    _patch_cpu_moe_runtime(monkeypatch)
    runner = _build_static_dispatch_runner(gated=True, ep=False, max_tokens=16)
    captured = []

    def capture_backend(gm, _example_inputs):
        captured.append(gm)
        return gm

    torch._dynamo.reset()
    compiled = torch.compile(runner, backend=capture_backend, fullgraph=True)
    x = torch.ones((32, 8), dtype=torch.float32)
    logits = torch.ones((32, 4), dtype=torch.float32)
    torch._dynamo.mark_dynamic(x, 0)
    torch._dynamo.mark_dynamic(logits, 0)
    compiled(x, logits)

    env = shape_variants.trace_shape_env(captured[0])
    assert shape_variants.unsupported_reason(env, 16) is None
    assert shape_variants.unsupported_reason(env, 32) is None
    assert any("decode_gated" in str(n.target) for n in captured[0].graph.nodes)


def test_anchor_rank_buffer_for_trace_bitwise_identity(monkeypatch):
    from vllm_torchtpu.compilation import shape_variants

    x = torch.tensor([0.0, -0.0, 1.5, float("nan")], dtype=torch.float32)
    monkeypatch.setattr(bridge, "_RANK_BUFFER", None)
    assert bridge.anchor_rank_buffer_for_trace(x) is x

    monkeypatch.setattr(
        bridge, "_RANK_BUFFER", torch.tensor([[2, 0]], dtype=torch.int32)
    )
    assert bridge.anchor_rank_buffer_for_trace(x) is x

    # Under torch.compile, _RANK_BUFFER must enter the traced FX graph while
    # preserving every bit of `x` (including -0.0 and NaN).
    captured: list[torch.fx.GraphModule] = []

    def capture_backend(gm, _example_inputs):
        captured.append(gm)
        return gm

    torch._dynamo.reset()
    compiled = torch.compile(
        lambda t: bridge.anchor_rank_buffer_for_trace(t),
        backend=capture_backend,
        fullgraph=True,
    )
    anchored = compiled(x)
    assert len(captured) == 1
    assert ("torch.int32", (1, 2)) in shape_variants.graph_signature(captured[0])
    assert any(n.target is torch.where for n in captured[0].graph.nodes)
    torch.testing.assert_close(anchored, x, equal_nan=True)
    assert torch.equal(anchored.view(torch.int32), x.view(torch.int32))


def test_non_armed_runner_passes_extra_kwargs_untouched(monkeypatch):
    """An unarmed VllmMoERunner delegates (*args, **kwargs) straight to
    MoERunner.forward without unpacking or dropping extra args."""
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner

    seen: list[tuple[tuple, dict]] = []
    sentinel_out = torch.tensor([1.0, 2.0])

    def _fake_super_forward(self, *args, **kwargs):
        seen.append((args, kwargs))
        return sentinel_out

    monkeypatch.setattr(MoERunner, "forward", _fake_super_forward)
    runner = VllmMoERunner.__new__(VllmMoERunner)
    torch.nn.Module.__init__(runner)

    x = torch.zeros((4, 8))
    logits = torch.zeros((4, 4))
    out = runner(x, logits, extra_kwarg="sentinel", future_flag=42)
    assert out is sentinel_out
    assert seen == [((x, logits), {"extra_kwarg": "sentinel", "future_flag": 42})]


@pytest.mark.parametrize("has_gate", [False, True])
@pytest.mark.parametrize("skip_padded", [False, True])
def test_static_dispatch_routing_matches_stock_moe_runner(
    monkeypatch, has_gate, skip_padded
):
    """fused_moe_decode_runner_forward mirrors MoERunner.forward +
    VllmFp8MoEMethodTPU.apply_monolithic routing steps (gate, moe_routing.route,
    padding-weight zeroing), producing identical topk_ids and topk_weights."""
    from contextlib import nullcontext

    import vllm.distributed.parallel_state as vllm_ps
    from vllm.model_executor.layers.fused_moe.runner import moe_runner as vllm_mr

    from vllm_torchtpu.distributed import pcp as tpu_pcp
    from vllm_torchtpu.layers.adapter import moe_routing, token_padding
    from vllm_torchtpu.layers.adapter.quantization import fp8 as fp8_mod

    monkeypatch.setattr(
        bridge, "_RANK_BUFFER", torch.tensor([[0, 0]], dtype=torch.int32)
    )
    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", "topk")
    monkeypatch.setattr(envs, "TPU_MOE_SKIP_PADDED_TOKENS", skip_padded)
    monkeypatch.setattr(envs, "TPU_MOE_FP8_ALL_GATHER", False)
    monkeypatch.setattr(envs, "USE_MOE_FUSED_EP_KERNEL", False)
    monkeypatch.setattr(
        fp8_mod, "enable_pipelined_collective_and_compute", lambda: False
    )
    monkeypatch.setattr(vllm_mr, "tensor_model_parallel_all_reduce", lambda x: x)
    monkeypatch.setattr(
        vllm_mr.MoERunner, "_sequence_parallel_context", lambda self: nullcontext()
    )
    if skip_padded:
        state = token_padding.TokenPaddingState.create(32, torch.device("cpu"))
        state.update(10, 16)
        monkeypatch.setattr(token_padding, "_padding_state", state)
        monkeypatch.setattr(vllm_ps, "get_dp_group", lambda: None)
        monkeypatch.setattr(tpu_pcp, "get_pcp_group", lambda: None)

    runner = _build_static_dispatch_runner(gated=True, ep=False, max_tokens=16)
    layer = runner.routed_experts
    layer.custom_routing_function = None
    layer.renormalize = True
    layer.scoring_func = "softmax"
    layer.use_grouped_topk = False
    layer.num_expert_group = 1
    layer.topk_group = 1
    layer.e_score_correction_bias = None
    layer.routed_scaling_factor = 1.0
    layer.hash_indices_table = None
    layer.capture_fn = None

    gen = torch.Generator().manual_seed(0)
    x = torch.randn((16, 8), generator=gen, dtype=torch.float32)
    logits = torch.randn((16, 4), generator=gen, dtype=torch.float32)
    if has_gate:
        gate = _StubLinear(8, 4, scaled=False)
        gate.weight.data.copy_(
            torch.randn((8, 4), generator=gen, dtype=torch.float32).to(torch.bfloat16)
        )
        runner.gate = gate

    decode_routing: list[tuple[torch.Tensor, torch.Tensor]] = []
    stock_routing: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _capture_decode_op(*args):
        # args = (*base_args, shared_gate_weight, topk_weights, topk_ids, rank)
        decode_routing.append((args[-2].clone(), args[-3].clone()))
        return args[0]

    def _capture_gmm(**kwargs):
        stock_routing.append(
            (kwargs["topk_ids"].clone(), kwargs["topk_weights"].clone())
        )
        return kwargs["hidden_states"]

    setattr(runner._quant_method, bridge.FUSED_MOE_DECODE_OP_ATTR, _capture_decode_op)
    monkeypatch.setattr(fp8_mod, "fused_moe_gmm", _capture_gmm)

    real_route = moe_routing.route
    route_calls: list[tuple[tuple, dict]] = []

    def _spy_route(*args, **kwargs):
        route_calls.append((args, dict(kwargs)))
        return real_route(*args, **kwargs)

    monkeypatch.setattr(moe_routing, "route", _spy_route)

    # Same inputs (with non-None input_ids) through m <= max_tokens vs m > max_tokens.
    input_ids = torch.arange(16, dtype=torch.int32)
    prep_calls: list[tuple[int, ...]] = []
    runner.router = SimpleNamespace(
        prepare_monolithic_logits=lambda r: (prep_calls.append(tuple(r.shape)), r)[1]
    )
    object.__setattr__(runner, bridge.RUNNER_MAX_TOKENS_ATTR, 16)
    runner(x, logits, input_ids=input_ids)
    assert prep_calls == [(16, 4)]
    object.__setattr__(runner, bridge.RUNNER_MAX_TOKENS_ATTR, 8)
    runner(x, logits, input_ids=input_ids)

    assert len(route_calls) == 2
    (dec_args, dec_kwargs), (stk_args, stk_kwargs) = route_calls
    assert len(dec_args) == len(stk_args) == 3
    assert "input_ids" not in dec_kwargs and "input_ids" not in stk_kwargs
    assert dec_kwargs == stk_kwargs
    assert dec_args[0] is stk_args[0]
    assert torch.equal(dec_args[1], stk_args[1])
    assert torch.equal(dec_args[2], stk_args[2])

    assert len(decode_routing) == 1 and len(stock_routing) == 1
    decode_ids, decode_weights = decode_routing[0]
    stock_ids, stock_weights = stock_routing[0]
    assert torch.equal(decode_ids, stock_ids)
    assert torch.equal(decode_weights, stock_weights)
    if skip_padded:
        assert torch.all(decode_weights[10:] == 0)
        assert torch.any(decode_weights[:10] != 0)

    # Verify prepare_monolithic_logits transforms logits before routing on decode path.
    runner.router = SimpleNamespace(prepare_monolithic_logits=lambda r: r.flip(-1))
    object.__setattr__(runner, bridge.RUNNER_MAX_TOKENS_ATTR, 16)
    decode_routing.clear()
    runner(x, logits, input_ids=input_ids)
    expected_logits = runner.gate(x)[0].flip(-1) if has_gate else logits.flip(-1)
    exp_weights, exp_ids = real_route(layer, x, expected_logits)
    if skip_padded:
        exp_ids, exp_weights = token_padding.zero_routing_weights_for_padding(
            exp_ids, exp_weights, is_local_tensor=False
        )
    assert torch.equal(decode_routing[0][0], exp_ids)
    assert torch.equal(decode_routing[0][1], exp_weights)


def test_upstream_forward_signature_canary(monkeypatch):
    """The arm-time signature canary passes on pinned MoERunner.forward and
    fails loudly when arming if upstream reorders, renames, or adds parameters,
    while leaving kernel-off and declined layers unaffected."""
    import vllm.distributed
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import (
        check_upstream_forward_signature,
    )

    check_upstream_forward_signature(MoERunner.forward)

    def swapped(
        self, hidden_states, router_logits, shared_experts_input=None, input_ids=None
    ):
        return hidden_states

    def renamed(self, hidden_states, router_logits, input_ids=None, shared_input=None):
        return hidden_states

    def extra(
        self,
        hidden_states,
        router_logits,
        input_ids=None,
        shared_experts_input=None,
        new_arg=None,
    ):
        return hidden_states

    for bad_fn in (swapped, renamed, extra):
        with pytest.raises(RuntimeError, match="MoERunner.forward signature changed"):
            check_upstream_forward_signature(bad_fn)

    # Verify arm_fused_moe_decode invokes the canary only when layers are
    # admitted, leaving kernel-off and declined (e.g. pcp_size > 1) models alone.
    monkeypatch.setattr(MoERunner, "forward", swapped)
    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2
    )
    monkeypatch.setattr(
        bridge, "build_ep_mesh", lambda: SimpleNamespace(shape={EP_AXIS_NAME: 2})
    )
    monkeypatch.setattr(bridge, "ep_mesh_index", lambda: 0)
    monkeypatch.setattr(bridge, "_check_vmem", lambda *a, **k: None)
    monkeypatch.setattr(
        bridge, "_check_same_arming_on_every_rank", lambda *a, **k: None
    )
    monkeypatch.setattr(bridge, "_RANK_BUFFER", None)
    monkeypatch.setattr(bridge, "_build_op", lambda *a, **k: _DECODE_UNGATED_OP)

    def _build_model(*, pcp_size: int) -> torch.nn.Module:
        model = torch.nn.Module()
        model.add_module(
            "runner", _glm_runner(DeepseekV2MLP(512, 128), pcp_size=pcp_size)
        )
        return model

    monkeypatch.setattr(envs, "FUSED_MOE_DECODE_KERNEL", False)
    assert bridge.arm_fused_moe_decode(_build_model(pcp_size=1)) == 0

    monkeypatch.setattr(envs, "FUSED_MOE_DECODE_KERNEL", True)
    monkeypatch.setattr(envs, "FUSED_MOE_DECODE_KERNEL_MAX_TOKENS", 64)
    # pcp_size > 1 is declined by _admit, so arming returns 0 without hitting
    # the canary.
    assert bridge.arm_fused_moe_decode(_build_model(pcp_size=2)) == 0

    # Eligible layers (dp_size == 1, pcp_size == 1) refuse to arm on signature drift.
    with pytest.raises(RuntimeError, match="MoERunner.forward signature changed"):
        bridge.arm_fused_moe_decode(_build_model(pcp_size=1))


@pytest.mark.parametrize("shared_bf16", [False, True])
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("has_gate", [False, True])
def test_static_dispatch_float32_reference_output_matches_stock_moe_runner(
    monkeypatch, gated, ep, has_gate, shared_bf16
):
    """End-to-end float32 CPU reference: m <= max_tokens (static dispatch op)
    produces the same output as m > max_tokens (stock MoERunner + GMM + shared
    expert + routed_scaling_factor + TP all-reduce) on identical non-zero FP8
    routed weights (FP8 or bf16 shared expert), routing, padding mask, and EP
    expert_start."""
    from contextlib import nullcontext

    import vllm.distributed.parallel_state as vllm_ps
    from vllm.model_executor.layers.fused_moe.runner import moe_runner as vllm_mr

    from vllm_torchtpu.distributed import pcp as tpu_pcp
    from vllm_torchtpu.layers.adapter import moe_routing, token_padding
    from vllm_torchtpu.layers.adapter.quantization import fp8 as fp8_mod

    n_ranks = 3
    routed_scale = 2.5
    experts_start_val = 1 if ep else 0

    monkeypatch.setattr(
        bridge,
        "_RANK_BUFFER",
        torch.tensor([[0, experts_start_val]], dtype=torch.int32),
    )
    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", "topk")
    monkeypatch.setattr(envs, "TPU_MOE_SKIP_PADDED_TOKENS", True)
    monkeypatch.setattr(envs, "TPU_MOE_FP8_ALL_GATHER", False)
    monkeypatch.setattr(envs, "USE_MOE_FUSED_EP_KERNEL", False)
    monkeypatch.setattr(
        fp8_mod, "enable_pipelined_collective_and_compute", lambda: False
    )
    monkeypatch.setattr(
        vllm_mr, "tensor_model_parallel_all_reduce", lambda x: x * n_ranks
    )
    monkeypatch.setattr(
        vllm_mr.MoERunner, "_sequence_parallel_context", lambda self: nullcontext()
    )
    state = token_padding.TokenPaddingState.create(32, torch.device("cpu"))
    state.update(10, 16)
    monkeypatch.setattr(token_padding, "_padding_state", state)
    monkeypatch.setattr(vllm_ps, "get_dp_group", lambda: None)
    monkeypatch.setattr(tpu_pcp, "get_pcp_group", lambda: None)

    runner = _build_static_dispatch_runner(
        gated=gated,
        ep=ep,
        has_gate=has_gate,
        max_tokens=16,
        routed_scale=routed_scale,
        shared_bf16=shared_bf16,
    )
    layer = runner.routed_experts
    # 4 global experts when EP (local range [1, 3)), 2 when TP (local [0, 2)).
    num_global_experts = 4 if ep else 2
    if ep:
        layer._experts_start.fill_(experts_start_val)
    layer.custom_routing_function = None
    layer.renormalize = True
    layer.scoring_func = "softmax"
    layer.use_grouped_topk = False
    layer.num_expert_group = 1
    layer.topk_group = 1
    layer.e_score_correction_bias = None
    layer.routed_scaling_factor = 1.0
    layer.hash_indices_table = None
    layer.capture_fn = None

    gen = torch.Generator().manual_seed(42)

    def _fill_fp8(t: torch.Tensor) -> None:
        t.data.copy_(
            (torch.randn(t.shape, generator=gen) * 0.5).to(torch.float8_e4m3fn)
        )

    def _fill_f32(t: torch.Tensor) -> None:
        t.data.copy_(torch.randn(t.shape, generator=gen) * 0.3 + 0.8)

    _fill_fp8(layer.w13_weight)
    _fill_fp8(layer.w2_weight)
    _fill_f32(layer.w13_weight_scale_inv)
    _fill_f32(layer.w2_weight_scale_inv)
    mlp = runner._shared_experts._layer
    if shared_bf16:
        for w in (mlp.gate_up_proj.weight, mlp.down_proj.weight):
            w.data.copy_((torch.randn(w.shape, generator=gen) * 0.5).to(torch.bfloat16))
    else:
        _fill_fp8(mlp.gate_up_proj.weight)
        _fill_f32(mlp.gate_up_proj.weight_scale)
        _fill_fp8(mlp.down_proj.weight)
        _fill_f32(mlp.down_proj.weight_scale)
    if gated:
        mlp.expert_gate.weight.data.copy_(
            (torch.randn(mlp.expert_gate.weight.shape, generator=gen) * 0.5).to(
                torch.bfloat16
            )
        )
    if has_gate:
        runner.gate = _StubLinear(8, num_global_experts, scaled=False)
        runner.gate.weight.data.copy_(
            (torch.randn((8, num_global_experts), generator=gen) * 0.5).to(
                torch.bfloat16
            )
        )

    def _ref_routed_f32(x_, w1_, w2_, w1s_, w2s_, tw_, ti_, start_):
        e_local, _h, two_i = w1_.shape
        i_dim = two_i // 2
        out_ = torch.zeros_like(x_, dtype=torch.float32)
        start_int = 0 if start_ is None else int(start_.item())
        for t in range(x_.shape[0]):
            for k in range(ti_.shape[1]):
                le = int(ti_[t, k].item()) - start_int
                if 0 <= le < e_local:
                    w1_e = w1_[le].float() * w1s_[le, 0, 0].float()
                    w2_e = w2_[le].float() * w2s_[le, 0, 0].float()
                    gu = x_[t].float() @ w1_e
                    act = torch.nn.functional.silu(gu[:i_dim]) * gu[i_dim:]
                    out_[t] += tw_[t, k].float() * (act @ w2_e)
        return out_.to(x_.dtype)

    def _ref_gmm(**kwargs):
        return _ref_routed_f32(
            kwargs["hidden_states"],
            kwargs["w1"],
            kwargs["w2"],
            kwargs["w1_scale"],
            kwargs["w2_scale"],
            kwargs["topk_weights"],
            kwargs["topk_ids"],
            kwargs["experts_start"],
        )

    def _ref_decode_op(*args):
        names = bridge._op_operands(gated, not shared_bf16)
        assert len(args) == len(names) == 13 - (0 if gated else 1) - 2 * shared_bf16
        a = dict(zip(names, args))
        x_, w1_, w2_ = a["x"], a["w1"], a["w2"]
        w1s_, w2s_ = a["w1_scale"], a["w2_scale"]
        sw1_, sw2_, sg_ = a["shared_w1"], a["shared_w2"], a.get("shared_gate_weight")
        sw1s_ = a.get("shared_w1_scale", torch.ones(()))
        sw2s_ = a.get("shared_w2_scale", torch.ones(()))
        tw_, ti_, rk_ = a["tw"], a["ti"], a["rank"]
        start_ = rk_[0, 1] if ep else None
        routed = _ref_routed_f32(x_, w1_, w2_, w1s_, w2s_, tw_, ti_, start_)
        routed = routed * routed_scale
        i_s = sw2_.shape[0]
        gu = (x_.float() @ sw1_.float()) * sw1s_.float()
        shared = (
            (torch.nn.functional.silu(gu[:, :i_s]) * gu[:, i_s:]) @ sw2_.float()
        ) * sw2s_.float()
        if gated:
            assert sg_ is not None
            shared = torch.sigmoid(x_.float() @ sg_.reshape(-1, 1).float()) * shared
        return ((shared + routed) * n_ranks).to(x_.dtype)

    setattr(runner._quant_method, bridge.FUSED_MOE_DECODE_OP_ATTR, _ref_decode_op)
    monkeypatch.setattr(fp8_mod, "fused_moe_gmm", _ref_gmm)

    x = torch.randn((16, 8), generator=gen, dtype=torch.float32)
    logits = torch.randn((16, num_global_experts), generator=gen, dtype=torch.float32)

    object.__setattr__(runner, bridge.RUNNER_MAX_TOKENS_ATTR, 16)
    out_decode = runner(x, logits)
    object.__setattr__(runner, bridge.RUNNER_MAX_TOKENS_ATTR, 8)
    out_stock = runner(x, logits)

    assert out_decode.abs().max().item() > 0.1
    torch.testing.assert_close(out_decode, out_stock, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("pass_as", ["positional", "keyword"])
def test_static_dispatch_shared_experts_input_falls_back_to_stock(monkeypatch, pass_as):
    """Passing non-None shared_experts_input (as positional args[3] or as a
    keyword) bypasses static dispatch and runs stock MoERunner.forward on that
    input even when m <= max_tokens."""
    from vllm_torchtpu.layers.adapter.custom_ops import moe_runner as moe_runner_mod

    ar_calls: list[int] = []
    _patch_cpu_moe_runtime(monkeypatch, all_reduce_calls=ar_calls)
    runner = _build_static_dispatch_runner(
        gated=False, ep=False, max_tokens=16, routed_scale=1.0
    )
    mlp = runner._shared_experts._layer
    mlp.gate_up_proj.weight.data.fill_(1.0)
    mlp.down_proj.weight.data.fill_(1.0)

    x = torch.zeros((16, 8), dtype=torch.float32)
    logits = torch.ones((16, 4), dtype=torch.float32)
    if pass_as == "positional":
        out_none = runner(x, logits, None, None)
    else:
        out_none = runner(x, logits, shared_experts_input=None)
    assert ar_calls == []
    expected_decode = x + mlp.gate_up_proj.weight.numel() + mlp.down_proj.weight.numel()
    torch.testing.assert_close(out_none, expected_decode)

    monkeypatch.setattr(
        moe_runner_mod,
        "fused_moe_decode_runner_forward",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("decode path called")),
    )
    shared_in = torch.ones((16, 8), dtype=torch.float32)
    if pass_as == "positional":
        out = runner(x, logits, None, shared_in)
    else:
        out = runner(x, logits, shared_experts_input=shared_in)

    assert ar_calls == [16]
    expected_shared = mlp(shared_in)
    assert expected_shared.abs().max().item() > 0.1
    # Stock path: x=0 so gmm=0, shared=mlp(shared_in), external all-reduce scales by 3.
    torch.testing.assert_close(out, expected_shared * 3.0)


@pytest.mark.parametrize("gated", [True, False])
@pytest.mark.parametrize("ep", [False, True])
def test_static_dispatch_routed_experts_capture_parity(monkeypatch, gated, ep):
    """With TPU routed-experts capture bound, static-dispatch layers pass
    admission, record identical topk_ids on m <= max_tokens and m > max_tokens
    for the same input/logits, and keep top-level and per-subgraph FX
    placeholder parity across split_module under torch.compile."""
    from typing import cast

    import vllm.distributed.parallel_state as vllm_ps
    from torch.fx.passes.split_module import split_module
    from vllm.config import VllmConfig
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
        bind_routed_experts_capturer,
    )
    from vllm.platforms import current_platform

    from vllm_torchtpu.compilation import shape_variants
    from vllm_torchtpu.distributed import pcp as tpu_pcp
    from vllm_torchtpu.layers.adapter import moe_routing, token_padding
    from vllm_torchtpu.layers.adapter.routed_experts_capturer import (
        TPURoutedExpertsCapturer,
    )
    from vllm_torchtpu.runner import routed_experts as routed_experts_mod

    ar_calls: list[int] = []
    real_route = moe_routing.route
    _patch_cpu_moe_runtime(monkeypatch, all_reduce_calls=ar_calls)
    # Restore real moe_routing.route so layer.capture_fn fires on both paths.
    monkeypatch.setattr(moe_routing, "route", real_route)
    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", "topk")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    monkeypatch.setattr(envs, "TPU_MOE_SKIP_PADDED_TOKENS", True)
    pad_state = token_padding.TokenPaddingState.create(64, torch.device("cpu"))
    pad_state.update(10, 16)
    monkeypatch.setattr(token_padding, "_padding_state", pad_state)
    monkeypatch.setattr(vllm_ps, "get_dp_group", lambda: None)
    monkeypatch.setattr(tpu_pcp, "get_pcp_group", lambda: None)

    vllm_config = cast(
        VllmConfig,
        SimpleNamespace(
            model_config=SimpleNamespace(
                get_total_num_hidden_layers=lambda: 3,
                get_num_experts=lambda: 4,
                get_num_experts_per_tok=lambda: 2,
                hf_text_config=SimpleNamespace(model_type="qwen3_moe"),
            ),
            parallel_config=SimpleNamespace(
                data_parallel_rank=0,
                data_parallel_size=1,
                enable_expert_parallel=ep,
                tensor_parallel_size=2,
                decode_context_parallel_size=1,
                use_sequence_parallel_moe=False,
                is_moe_model=True,
            ),
            compilation_config=SimpleNamespace(
                fast_moe_cold_start=False,
                static_forward_context={},
            ),
        ),
    )

    gen = torch.Generator().manual_seed(7)
    runners = []
    for layer_idx in range(3):
        runner = _build_static_dispatch_runner(
            gated=gated,
            ep=ep,
            has_gate=(layer_idx == 0),
            max_tokens=16,
            layer_name=f"model.layers.{layer_idx}.mlp.experts",
        )
        if runner.gate is not None:
            runner.gate.weight.data.copy_(
                torch.randn((8, 4), generator=gen, dtype=torch.float32).to(
                    torch.bfloat16
                )
            )
        layer = runner.routed_experts
        layer.custom_routing_function = None
        layer.renormalize = True
        layer.scoring_func = "softmax"
        layer.use_grouped_topk = False
        layer.num_expert_group = 1
        layer.topk_group = 1
        layer.e_score_correction_bias = None
        layer.routed_scaling_factor = 1.0
        layer.hash_indices_table = None
        layer.capture_fn = None
        runners.append(runner)

    class SplitCapturedThreeLayerMoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.l0, self.l1, self.l2 = runners

        def forward(self, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
            x = self.l0(x, logits[:, 0])
            x = self.l1(x, logits[:, 1])
            x = _SPLIT_BARRIER_OP(x)
            return self.l2(x, logits[:, 2])

    model = SplitCapturedThreeLayerMoE()
    for runner in runners:
        assert runner.picks_experts_in_route is True
    routed_experts_mod._reject_uncapturable_layers(model)

    capturer = TPURoutedExpertsCapturer(
        vllm_config,
        moe_layer_ids=(0, 1, 2),
        copies_to_host=True,
        num_gathered_dp_ranks=1,
        gathered_rows_index=0,
    )
    bind_routed_experts_capturer(model, capturer)

    # Part 1: Same input/logits on m <= cap vs m > cap capture identical topk_ids.
    x_same = torch.randn((16, 8), generator=gen, dtype=torch.float32)
    logits_same = torch.randn((16, 3, 4), generator=gen, dtype=torch.float32)

    for runner in runners:
        object.__setattr__(runner, bridge.RUNNER_MAX_TOKENS_ATTR, 16)
    ar_calls.clear()
    with set_forward_context(None, vllm_config, num_tokens=16):
        model(x_same, logits_same)
    assert ar_calls == []
    table_decode = capturer.check_forward(16).clone()

    for runner in runners:
        object.__setattr__(runner, bridge.RUNNER_MAX_TOKENS_ATTR, 8)
    ar_calls.clear()
    with set_forward_context(None, vllm_config, num_tokens=16):
        model(x_same, logits_same)
    assert ar_calls == [16, 16, 16]
    table_stock = capturer.check_forward(16).clone()

    assert torch.equal(table_decode, table_stock)
    # Must-fail check: captured IDs match independent routing and vary across layers.
    l0_gate_logits = runners[0].gate(x_same)[0]
    _, expected_l0 = moe_routing.select_experts(
        x_same,
        l0_gate_logits,
        topk=2,
        renormalize=True,
        scoring_fn="softmax",
        layer=runners[0].routed_experts,
    )
    _, expected_l2 = moe_routing.select_experts(
        x_same,
        logits_same[:, 2],
        topk=2,
        renormalize=True,
        scoring_fn="softmax",
        layer=runners[2].routed_experts,
    )
    assert torch.equal(table_decode[:, 0].to(torch.int32), expected_l0)
    assert torch.equal(table_decode[:, 2].to(torch.int32), expected_l2)
    assert not torch.equal(table_decode[:, 0], table_decode[:, 2])

    # Part 2: torch.compile + split_module placeholder & graph_signature parity
    # across m <= cap (16) and m > cap (32) with routed-experts capture bound.
    for runner in runners:
        object.__setattr__(runner, bridge.RUNNER_MAX_TOKENS_ATTR, 16)
    captured: list[
        tuple[tuple, list[str], list[tuple[tuple, list[str]]], object, int]
    ] = []

    def _split_subgraphs(gm: torch.fx.GraphModule) -> list[tuple[tuple, list[str]]]:
        node_to_part: dict[torch.fx.Node, int] = {}
        part = 0
        for node in gm.graph.nodes:
            if node.op in ("placeholder", "output"):
                continue
            if node.target in (_SPLIT_BARRIER_OP, _SPLIT_BARRIER_OP.default):
                part += 1
                node_to_part[node] = part
                part += 1
            else:
                node_to_part[node] = part
        split_gm = split_module(
            gm,
            None,
            lambda n: node_to_part[n],
            keep_original_order=True,
            tuple_return=True,
        )
        out = []
        for sub_name in ("submod_0", "submod_2"):
            sub = getattr(split_gm, sub_name)
            out.append(
                (
                    shape_variants.graph_signature(sub),
                    [n.name for n in sub.graph.nodes if n.op == "placeholder"],
                )
            )
        return out

    def capture_backend(gm, _example_inputs):
        ar_nodes = sum(
            1
            for n in gm.graph.nodes
            if n.target in (_ALL_REDUCE_OP, _ALL_REDUCE_OP.default)
        )
        captured.append(
            (
                shape_variants.graph_signature(gm),
                [n.name for n in gm.graph.nodes if n.op == "placeholder"],
                _split_subgraphs(gm),
                shape_variants.trace_shape_env(gm),
                ar_nodes,
            )
        )
        return gm

    with shape_variants.warmup():
        for tokens in (16, 32):
            x = torch.randn((tokens, 8), generator=gen, dtype=torch.float32)
            logits = torch.randn((tokens, 3, 4), generator=gen, dtype=torch.float32)
            ar_calls.clear()
            with set_forward_context(None, vllm_config, num_tokens=0):
                eager_out = model(x, logits)
            eager_table = capturer.check_forward(tokens).clone()
            expected_ar = [] if tokens <= 16 else [tokens, tokens, tokens]
            assert ar_calls == expected_ar

            torch._dynamo.reset()
            compiled = torch.compile(model, backend=capture_backend, fullgraph=True)
            torch._dynamo.mark_dynamic(x, 0)
            torch._dynamo.mark_dynamic(logits, 0)
            ar_calls.clear()
            with set_forward_context(None, vllm_config, num_tokens=0):
                compiled_out = compiled(x, logits)
            compiled_table = capturer.check_forward(tokens).clone()
            assert ar_calls == expected_ar
            torch.testing.assert_close(compiled_out, eager_out)
            assert torch.equal(compiled_table, eager_table)

    (
        (sig_dec, names_dec, subs_dec, env_dec, ar_nodes_dec),
        (sig_pre, names_pre, subs_pre, env_pre, ar_nodes_pre),
    ) = captured
    assert ar_nodes_dec == 0
    assert ar_nodes_pre == 3
    assert sig_dec == sig_pre
    assert names_dec == names_pre
    for (sub_sig_dec, sub_names_dec), (sub_sig_pre, sub_names_pre) in zip(
        subs_dec, subs_pre, strict=True
    ):
        assert sub_sig_dec == sub_sig_pre
        dec_params = [
            n for n in sub_names_dec if n.startswith(("l_self_", "g_import_"))
        ]
        pre_params = [
            n for n in sub_names_pre if n.startswith(("l_self_", "g_import_"))
        ]
        assert dec_params == pre_params
    assert shape_variants.unsupported_reason(env_dec, 16) is None
    assert shape_variants.unsupported_reason(env_dec, 32) is not None
    assert shape_variants.unsupported_reason(env_pre, 16) is not None
    assert shape_variants.unsupported_reason(env_pre, 32) is None


@pytest.mark.parametrize(
    "ep_impl",
    ["default", "adaptive", "routing", "none", "fp8_all_gather", "collection_chunks"],
)
def test_stands_down_when_fused_ep_serves_layer(
    monkeypatch, ep_impl, fp8_moe_runner_kit
):
    """An FP8 pure-EP layer armed with a fused EP kernel must not also be armed
    by fused_moe_decode, so runner-level decode dispatch does not run ahead of
    apply_monolithic's fused EP path. Likewise for the routing MoE kernel. The
    same holds when the MoE takes vLLM's collectives (TPU_MOE_FP8_ALL_GATHER,
    or TPU_MOE_COLLECTION_CHUNK_SIZE > 0): those layers keep
    pipelined_fused_moe_gmm for every token count. 'none' is the positive
    control: the same layer with neither arms, so a refusal in the other cases
    comes from the stand-down, not from another _admit check."""
    import vllm.config as vllm_config
    import vllm.distributed

    from vllm_torchtpu.kernels.experimental.adaptive_fused_moe import (
        vllm_adapter as adaptive_moe,
    )
    from vllm_torchtpu.layers.adapter import fused_moe_ep, routing_moe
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
        "USE_MOE_FUSED_EP_KERNEL": ep_impl != "routing",
        "TPU_USE_ROUTING_MOE": ep_impl == "routing",
        "MOE_FUSED_EP_KERNEL_MIN_TOKENS": 1,
        "MOE_FUSED_EP_SORTED_GATHER": False,
        "FUSED_MOE_DECODE_KERNEL": True,
        "FUSED_MOE_DECODE_KERNEL_MAX_TOKENS": 256,
        "TPU_MOE_SKIP_PADDED_TOKENS": False,
        "TPU_MOE_FP8_ALL_GATHER": ep_impl == "fp8_all_gather",
        "TPU_MOE_COLLECTION_CHUNK_SIZE": 1024 if ep_impl == "collection_chunks" else 0,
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

    for mod in (fused_moe_ep, adaptive_moe, routing_moe, bridge):
        monkeypatch.setattr(mod, "build_ep_mesh", lambda: mesh)
        monkeypatch.setattr(mod, "ep_mesh_index", lambda: 0)
    for mod in (fused_moe_ep, adaptive_moe):
        monkeypatch.setattr(mod, "ep_rank_order", lambda: tuple(range(n_ranks)))
        monkeypatch.setattr(mod, "ep_token_replica_groups", lambda **_k: ())
        monkeypatch.setattr(mod, "_build_op", lambda *_a, **_k: fake_ep_op)
        monkeypatch.setattr(mod, "_RANK_BUFFER", None)
    monkeypatch.setattr(routing_moe, "ep_rank_order", lambda: tuple(range(n_ranks)))
    monkeypatch.setattr(routing_moe, "_build_op", lambda *_a, **_k: fake_ep_op)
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
    elif ep_impl == "routing":
        routing_op = routing_moe.prebuild_routing_moe(routed, activation="silu")
        assert routing_op is not None
        setattr(qm, routing_moe.ROUTING_MOE_OP_ATTR, routing_op)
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
        assert (
            armed == 1
            and getattr(qm, bridge.FUSED_MOE_DECODE_OP_ATTR, None) is not None
            and getattr(qm, bridge._QM_STATIC_DISPATCH_ATTR, False)
            and getattr(runner, bridge.RUNNER_ARMED_ATTR, False)
        )
        return
    assert (
        armed == 0
        and getattr(qm, bridge.FUSED_MOE_DECODE_OP_ATTR, None) is None
        and not getattr(qm, bridge._QM_STATIC_DISPATCH_ATTR, False)
        and not getattr(runner, bridge.RUNNER_ARMED_ATTR, False)
    )
    assert runner.shared_experts is not None and runner.routed_scaling_factor == 2.5
    if ep_impl in ("fp8_all_gather", "collection_chunks"):
        # The pipelined GMM path needs real collectives; verify forward delegates
        # straight to stock MoERunner.forward without entering decode dispatch.
        from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

        from vllm_torchtpu.layers.adapter.custom_ops import (
            moe_runner as moe_runner_mod,
        )

        stock_calls: list[int] = []
        sentinel = torch.ones((4, h), dtype=torch.bfloat16)
        monkeypatch.setattr(
            MoERunner,
            "forward",
            lambda self, hidden_states, router_logits, *a, **k: (
                stock_calls.append(hidden_states.shape[0]),
                sentinel,
            )[1],
        )
        monkeypatch.setattr(
            moe_runner_mod,
            "fused_moe_decode_runner_forward",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("decode path called")),
        )
        out = runner(
            torch.zeros((4, h), dtype=torch.bfloat16),
            torch.zeros((4, e * n_ranks), dtype=torch.float32),
        )
        assert out is sentinel
        assert stock_calls == [4]
        return
    x = torch.ones((4, h), dtype=torch.bfloat16)
    logits = torch.zeros((4, e * n_ranks), dtype=torch.float32)
    out = runner(hidden_states=x, router_logits=logits)

    torch.testing.assert_close(out, torch.full_like(x, 20.0))
    assert (ep_calls, shared_mlp.calls, decode_calls) == (1, 1, 0)


@pytest.mark.parametrize("stream,tuned", [(True, False), (False, True), (True, True)])
def test_the_fallback_runs_the_gmm_schedule_set_when_the_op_is_built(
    monkeypatch, stream, tuned
):
    """Above the cap the op's program runs the GMM MoE as the GMM custom op
    does, with the grouped matmul schedule set when the op is built, each part
    in its own keyword. The op cache is keyed on it: a schedule set later
    builds another op, and the op built before keeps the default schedule."""
    monkeypatch.setattr(bridge, "_OPS", {})
    monkeypatch.setattr(
        fused_moe_gmm, "_GMM_FP8_MOE_SCHEDULE", fused_moe_gmm.GmmFp8MoeSchedule()
    )
    registered = {}

    def register(name, fn, **kwargs):
        registered[name] = fn
        return SimpleNamespace(name=name, register_fake=lambda fake: None)

    seen = []

    def gmm(x, *args, gmm_rhs_stream, gmm_tuned_fp8_moe, **kwargs):
        seen.append((gmm_rhs_stream, gmm_tuned_fp8_moe))
        return x

    monkeypatch.setattr(bridge, "jax_op", register)
    monkeypatch.setattr(bridge, "fused_moe_func", gmm)
    monkeypatch.setattr(bridge, "_quantized_matmul_jax", lambda a, w, s: a @ (w * s))
    monkeypatch.setattr(bridge, "resolve_onehot_permute_threshold", lambda: 0)
    mesh = Mesh(np.asarray(jax.devices()[:1]), (EP_AXIS_NAME,))

    def build():
        return bridge._build_op(mesh, 1, 2, False, 1)

    before = build()
    fused_moe_gmm.set_gmm_fp8_moe_schedule(rhs_stream=stream, tuned_fp8_moe=tuned)
    after = build()
    assert after is not before and build() is after
    # Four tokens, above the cap of one: each op's program takes the GMM MoE.
    w = np.zeros((1, 1), np.float32)
    operands = (
        np.ones((4, H), np.float32),
        *([w] * 4),
        np.ones((H, 4), np.float32),
        np.ones(4, np.float32),
        np.ones((2, H), np.float32),
        np.ones(H, np.float32),
        np.ones((1, H), np.float32),
        np.zeros((4, 2), np.float32),
        np.zeros((4, 2), np.int32),
        np.array([[0, 0]], np.int32),
    )
    for op in (before, after):
        registered[op.name](*operands)
    assert seen == [(False, False), (stream, tuned)]
