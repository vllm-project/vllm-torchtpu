# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Arming of moe_tp_decode on real MoE runners with tiny TP16 slices.

The op and the start-up self-test need the 16-device mesh, so a stub op stands
in for the first and the second is stubbed; the topology and the TP-group
gather are stand-ins too. Everything else is the real runner forward: the
gate, SharedExperts, VllmFp8MoEMethodTPU.apply_monolithic and the runner's
scale, add and all-reduce decisions.
"""

import math
from types import SimpleNamespace

import pytest
import torch
import vllm.distributed.parallel_state as parallel_state
from jax.experimental.pallas import tpu as pltpu
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.runner import moe_runner as moe_runner_mod
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter import moe_routing, moe_tp_decode, token_padding
from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.layers.adapter.quantization import fp8 as fp8_mod

# One rank's slice: the smallest hidden size the kernel admits at 16 ranks.
H, E, INTER, FS, TOPK = 2048, 16, 128, 128, 8
ROUTED_SCALE = 2.5
FP8 = torch.float8_e4m3fn


class _Fp8Linear(torch.nn.Module):
    """A K-major per-channel FP8 linear as VllmFp8LinearMethodTPU leaves it."""

    def __init__(self, k, n, *, reduce_results=None):
        super().__init__()
        self.weight = torch.nn.Parameter(
            (torch.randn(k, n) / math.sqrt(k)).to(FP8), requires_grad=False
        )
        self.weight_scale = torch.nn.Parameter(torch.rand(n) + 0.5, requires_grad=False)
        self.bias = None
        if reduce_results is not None:
            self.reduce_results = reduce_results
        setattr(self, WEIGHT_FLIPPED_ATTR, True)
        self.quant_method = fp8_mod.VllmFp8LinearMethodTPU.__new__(
            fp8_mod.VllmFp8LinearMethodTPU
        )


class _SharedMLP(torch.nn.Module):
    """DeepseekV2MLP's structure (reduce_results=False); forward counts calls."""

    def __init__(self):
        super().__init__()
        self.gate_up_proj = _Fp8Linear(H, 2 * FS)
        self.down_proj = _Fp8Linear(FS, H, reduce_results=False)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return x * 0.5


class _Gate(torch.nn.Module):
    def __init__(self, experts=E):
        super().__init__()
        self.weight = torch.nn.Parameter(
            (torch.randn(experts, H) / math.sqrt(H)).to(torch.bfloat16),
            requires_grad=False,
        )

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight).float(), None


class _RoutedExperts(torch.nn.Module):
    forward_monolithic = RoutedExperts.forward_monolithic

    def __init__(self, moe_config, quant_method, scoring_func):
        super().__init__()
        self.moe_config = moe_config
        self.quant_method = quant_method
        # E local experts; under EP, ep_size blocks of them.
        par = moe_config.moe_parallel_config
        self.global_num_experts = E * (par.ep_size if par.use_ep else 1)
        self.scoring_func = scoring_func
        self.renormalize = True
        self.use_grouped_topk = True
        self.num_expert_group = 1
        self.topk_group = 1
        self.custom_routing_function = None
        self.routed_scaling_factor = 1.0
        self.expert_placement_strategy = "linear"

        def param(t):
            return torch.nn.Parameter(t, requires_grad=False)

        self.w13_weight = param(torch.randn(E, H, 2 * INTER).to(FP8))
        self.w2_weight = param(torch.randn(E, INTER, H).to(FP8))
        self.w13_weight_scale_inv = param(torch.rand(E, 1, 1, 2 * INTER))
        self.w2_weight_scale_inv = param(torch.rand(E, 1, 1, H))
        self.e_score_correction_bias = param(torch.rand(self.global_num_experts) * 0.1)
        moe_routing.register_experts_start_buffer(self, device=torch.device("cpu"))

    def _ensure_moe_quant_config_init(self):
        pass


def _moe_config(
    *, use_ep=False, skip_final_all_reduce=False, ep_size=None, tp_size=None, ep_rank=0
):
    if ep_size is None:
        ep_size = 16 if use_ep else 1
    if tp_size is None:
        tp_size = 1 if use_ep else 16
    par = SimpleNamespace(
        use_ep=use_ep,
        ep_size=ep_size,
        ep_rank=ep_rank,
        tp_size=tp_size,
        dp_size=1,
        pcp_size=1,
        enable_eplb=False,
        all2all_backend="allgather_reducescatter",
        use_fi_nvl_two_sided_kernels=False,
        use_all2all_kernels=False,
    )
    return SimpleNamespace(
        moe_parallel_config=par,
        experts_per_token=TOPK,
        is_sequence_parallel=False,
        skip_final_all_reduce=skip_final_all_reduce,
        tp_size=par.tp_size,
        ep_size=par.ep_size,
        ep_rank=ep_rank,
        dp_size=1,
        pcp_size=1,
        sp_size=1,
        hidden_dim=H,
        hidden_dim_unpadded=H,
    )


class _Harness:
    def __init__(self):
        self.layers = {}
        self.all_reduces = 0
        self.op_calls = []
        self.statics = []
        self.selftest_calls = 0
        self.selftest_failures = []
        self.logs = []

    def runner(self, name, *, scoring_func="sigmoid", shared=True, **config):
        mcfg = _moe_config(**config)
        qm = fp8_mod.VllmFp8MoEMethodTPU.__new__(fp8_mod.VllmFp8MoEMethodTPU)
        FusedMoEMethodBase.__init__(qm, mcfg)
        qm._tpu_activation_str = "silu"
        runner = MoERunner(
            layer_name=name,
            moe_config=mcfg,
            router=SimpleNamespace(),
            routed_experts=(routed := _RoutedExperts(mcfg, qm, scoring_func)),
            gate=_Gate(routed.global_num_experts),
            shared_experts=_SharedMLP() if shared else None,
            routed_scaling_factor=ROUTED_SCALE,
        )
        self.layers[name] = runner
        return runner

    def model(self, *specs, prefix="model.layers"):
        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList(
            self.runner(f"{prefix}.{i}.mlp.experts", **spec)
            for i, spec in enumerate(specs)
        )
        return model

    def op(self, x, *operands):
        self.op_calls.append((x, *operands))
        return (x.float() * 3).to(x.dtype)


class _Log:
    def __init__(self, sink):
        self.info = self.warning = lambda fmt, *args: sink.append(fmt % args)


@pytest.fixture
def harness(monkeypatch):
    torch.manual_seed(0)
    h = _Harness()
    # Set the attribute, not the environment: a test that monkeypatched this
    # attribute earlier in the session leaves it set on the module, where it
    # shadows envs.__getattr__ and with it any environment value.
    monkeypatch.setattr(envs, "TPU_MOE_SKIP_PADDED_TOKENS", True)
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    monkeypatch.setattr(moe_runner_mod, "get_current_vllm_config", lambda: None)
    monkeypatch.setattr(
        moe_runner_mod, "register_layer_for_moe_forward_op", lambda config, layer: None
    )
    monkeypatch.setattr(moe_runner_mod, "get_layer_from_name", h.layers.__getitem__)
    monkeypatch.setattr(
        moe_runner_mod,
        "get_forward_context",
        lambda: SimpleNamespace(dp_metadata=None, all_moe_layers=None),
    )
    monkeypatch.setattr(moe_runner_mod, "is_forward_context_available", lambda: False)

    def all_reduce(t):
        h.all_reduces += 1
        return t

    monkeypatch.setattr(moe_runner_mod, "tensor_model_parallel_all_reduce", all_reduce)
    monkeypatch.setattr(
        parallel_state, "get_dp_group", lambda: SimpleNamespace(world_size=1)
    )
    # The unarmed path's grouped matmul (a TPU kernel): a stand-in.
    monkeypatch.setattr(
        fp8_mod, "fused_moe_gmm", lambda hidden_states, **kw: hidden_states * 0.25
    )
    padding = token_padding.TokenPaddingState.create(64, torch.device("cpu"))
    padding.update(11, 16)
    monkeypatch.setattr(token_padding, "_padding_state", padding)

    monkeypatch.setattr(
        moe_tp_decode,
        "_topology",
        lambda: moe_tp_decode._Topology(mesh=SimpleNamespace(size=16), mesh_index=0),
    )
    monkeypatch.setattr(moe_tp_decode, "_gather", lambda obj: [obj])

    def get_op(mesh, statics):
        h.statics.append(statics)
        return h.op

    monkeypatch.setattr(moe_tp_decode, "_get_op", get_op)

    def selftest(topo, buckets, device, ag_pairs=0, pieces=0):
        h.selftest_calls += 1
        return h.selftest_failures

    monkeypatch.setattr(moe_tp_decode, "_selftest", selftest)
    monkeypatch.setattr(moe_tp_decode, "_RANK_BUFFER", None)
    monkeypatch.setattr(moe_tp_decode, "_SELFTEST_DONE", False)
    monkeypatch.setattr(moe_tp_decode, "logger", _Log(h.logs))
    return h


def _x():
    return torch.randn(16, H).to(torch.bfloat16)


def _armed(runner):
    return moe_tp_decode.moe_tp_decode_supported(runner._quant_method)


def test_unarmed_layer_keeps_the_production_forward(harness):
    runner = harness.runner("model.layers.0.mlp.experts")
    shared = runner.shared_experts._layer
    x = _x()

    out = runner(hidden_states=x, router_logits=x)

    assert not _armed(runner) and not runner._fused_output_is_reduced
    assert harness.all_reduces == 1 and shared.calls == 1 and not harness.op_calls
    want = x * 0.5 + (x * 0.25) * ROUTED_SCALE
    assert torch.equal(out, want)


def test_arming_moves_shared_expert_scale_and_all_reduce_into_the_op(harness):
    model = harness.model({}, {}, {"scoring_func": "softmax"})
    draft = harness.model({}, prefix="draft.layers")
    target = list(model.layers)
    sibling = target[2]
    shared0 = target[0].shared_experts._layer
    x = _x()
    sibling_before = sibling(hidden_states=x, router_logits=x)

    assert moe_tp_decode.arm(model, draft) == 3

    assert harness.selftest_calls == 1
    for runner in (target[0], target[1], draft.layers[0]):
        layer = runner.routed_experts
        assert _armed(runner) and runner._fused_output_is_reduced
        assert runner.shared_experts is None
        assert runner._forward_entry is moe_runner_mod._moe_forward
        assert runner.routed_scaling_factor == 1.0
        for name in moe_tp_decode._BUFFERS:
            assert name in layer._non_persistent_buffers_set
        assert (
            layer._moe_tp_decode_bias.data_ptr()
            == layer.e_score_correction_bias.data_ptr()
        )
        assert layer._moe_tp_decode_rank.tolist() == [[0]]
    mlp = target[0].routed_experts
    assert (
        mlp._moe_tp_decode_sw13.dtype == FP8 and not mlp._moe_tp_decode_sw13._is_view()
    )

    out = target[0](hidden_states=x, router_logits=x)
    # One op call; no shared-expert call, routed scale, add or all-reduce (the
    # one all-reduce so far is the sibling's, before arming).
    assert len(harness.op_calls) == 1 and shared0.calls == 0
    assert harness.all_reduces == 1
    assert torch.equal(out, (x.float() * 3).to(x.dtype))
    _, scores, bias, pad_mask, w13, *_, rank, e0 = harness.op_calls[0]
    logits = target[0].gate(x)[0]
    assert torch.equal(scores, logits.sigmoid())
    assert torch.equal(bias, target[0].routed_experts.e_score_correction_bias)
    assert pad_mask is token_padding._padding_state.local_padding_mask
    assert 16 - int(pad_mask[:16].sum()) == 11
    assert w13 is target[0].routed_experts.w13_weight
    assert rank.tolist() == [[0]]
    assert e0.tolist() == [[0]]  # plain TP: every expert, from 0
    assert not harness.statics[0].use_ep

    assert not _armed(sibling) and sibling.routed_scaling_factor == ROUTED_SCALE
    sibling_shared = sibling.shared_experts._layer
    calls = sibling_shared.calls
    assert torch.equal(sibling(hidden_states=x, router_logits=x), sibling_before)
    assert sibling_shared.calls == calls + 1 and harness.all_reduces == 2
    assert "armed 2/3 target and 1/1 drafter" in harness.logs[-1]
    assert (
        "kernel token counts [16, 32, 64, 80, 96, 112, 128, 160, 192]"
        in harness.logs[-1]
    )
    assert "routing is not sigmoid" in harness.logs[-1]


def test_armed_runner_with_skip_final_all_reduce_is_not_reduced(harness):
    model = harness.model({})
    assert moe_tp_decode.arm(model) == 1
    runner = model.layers[0]
    runner.moe_config.skip_final_all_reduce = True
    assert not runner._fused_output_is_reduced


@pytest.mark.parametrize(
    ("armed", "skip_final_all_reduce", "expected"),
    [(False, False, False), (True, False, True), (True, True, False)],
)
def test_fused_output_is_reduced_under_torch_compile(
    armed, skip_final_all_reduce, expected
):
    quant_method = SimpleNamespace(moe_kernel=None)
    if armed:
        setattr(quant_method, moe_tp_decode._OP_ATTR, "op")
    runner = VllmMoERunner.__new__(VllmMoERunner)
    torch.nn.Module.__init__(runner)
    runner.routed_experts = SimpleNamespace(quant_method=quant_method)
    runner.moe_config = SimpleNamespace(skip_final_all_reduce=skip_final_all_reduce)

    def reduce_unless_reduced(x):
        return x if runner._fused_output_is_reduced else x * 2

    x = torch.ones(2)
    torch._dynamo.reset()
    compiled = torch.compile(reduce_unless_reduced, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(x), x if expected else x * 2)


@pytest.mark.parametrize(
    ("spec", "reason"),
    [
        ({"tp_size": 8}, "needs TP MoE over 16 ranks"),
        (
            {"use_ep": True, "ep_size": 4, "tp_size": 2},
            "needs EP x TP MoE over 16 ranks",
        ),
        ({"skip_final_all_reduce": True}, "skip_final_all_reduce is set"),
        ({"shared": False}, "no shared expert"),
        ({"scoring_func": "softmax"}, "routing is not sigmoid"),
    ],
)
def test_refused_layer_keeps_its_path(harness, spec, reason):
    model = harness.model(spec)
    assert moe_tp_decode.arm(model) == 0
    runner = model.layers[0]
    assert not _armed(runner) and runner.routed_scaling_factor == ROUTED_SCALE
    assert harness.selftest_calls == 0
    assert "armed 0/1 target" in harness.logs[-1] and reason in harness.logs[-1]


def test_refuses_without_the_padding_mask(harness, monkeypatch):
    monkeypatch.setattr(envs, "TPU_MOE_SKIP_PADDED_TOKENS", False)
    model = harness.model({})
    assert moe_tp_decode.arm(model) == 0
    assert "TPU_MOE_SKIP_PADDED_TOKENS" in harness.logs[-1]


def test_refuses_when_the_moe_path_owns_its_collectives(harness, monkeypatch):
    monkeypatch.setattr(envs, "TPU_MOE_FP8_ALL_GATHER", True)
    model = harness.model({})
    assert moe_tp_decode.arm(model) == 0
    assert "owns its collectives" in harness.logs[-1]


def test_stands_down_when_fused_moe_decode_is_on(harness, monkeypatch):
    monkeypatch.setattr(envs, "FUSED_MOE_DECODE_KERNEL", True)
    model = harness.model({})
    assert moe_tp_decode.arm(model) == 0
    assert not _armed(model.layers[0]) and harness.selftest_calls == 0
    assert "FUSED_MOE_DECODE_KERNEL is set" in harness.logs[-1]


def test_refuses_a_topology_it_cannot_serve(harness, monkeypatch):
    monkeypatch.setattr(moe_tp_decode, "_topology", lambda: "no EP group")
    model = harness.model({})
    assert moe_tp_decode.arm(model) == 0
    assert "no EP group" in harness.logs[-1] and "mesh index -1" in harness.logs[-1]


@pytest.mark.parametrize(
    ("other", "raises"),
    [
        ({"mesh_index": 1}, False),  # mesh index need not equal the TP rank
        ({"mesh_index": 1, "sig": "0" * 16}, True),
        ({"mesh_index": 0}, True),
    ],
)
def test_ranks_must_agree(harness, monkeypatch, other, raises):
    monkeypatch.setattr(moe_tp_decode, "_gather", lambda obj: [obj, {**obj, **other}])
    model = harness.model({})
    if raises:
        with pytest.raises(RuntimeError, match="TP ranks disagree"):
            moe_tp_decode.arm(model)
        assert not _armed(model.layers[0])
    else:
        assert moe_tp_decode.arm(model) == 1


def test_ranks_that_all_refused_agree(harness, monkeypatch):
    monkeypatch.setattr(moe_tp_decode, "_topology", lambda: "no EP group")
    monkeypatch.setattr(moe_tp_decode, "_gather", lambda obj: [obj, dict(obj)])
    assert moe_tp_decode.arm(harness.model({})) == 0


def test_failed_selftest_raises_and_arms_nothing(harness):
    harness.selftest_failures = [(16, H, 5)]
    model = harness.model({})
    with pytest.raises(RuntimeError, match="self-test failed"):
        moe_tp_decode.arm(model)
    runner = model.layers[0]
    assert not _armed(runner) and runner.shared_experts is not None


@pytest.mark.parametrize(("ep_size", "tp_size", "ep_rank"), [(4, 4, 2), (16, 1, 5)])
def test_arms_an_expert_range_on_ep_by_tp_weights(harness, ep_size, tp_size, ep_rank):
    # TPU_MOE_EP_TP_SIZE=4 on 16 ranks is EP 4 x TP 4; flat EP is EP 16 x TP 1.
    model = harness.model(
        {"use_ep": True, "ep_size": ep_size, "tp_size": tp_size, "ep_rank": ep_rank}
    )
    runner = model.layers[0]
    layer = runner.routed_experts
    assert layer.global_num_experts == E * ep_size
    assert moe_tp_decode.arm(model) == 1
    assert _armed(runner) and runner._fused_output_is_reduced
    # The shared expert moves into the op, so it is counted once (there).
    assert runner.shared_experts is None and runner.routed_scaling_factor == 1.0
    assert harness.statics[0].use_ep
    assert layer._moe_tp_decode_e0.tolist() == [[ep_rank * E]]
    assert layer._moe_tp_decode_e0.dtype == torch.int32
    assert (
        "kernel token counts [16, 32, 64, 80, 96, 112, 128, 160, 192]"
        in harness.logs[-1]
    )

    x = _x()
    out = runner(hidden_states=x, router_logits=x)
    assert len(harness.op_calls) == 1 and harness.all_reduces == 0
    assert torch.equal(out, (x.float() * 3).to(x.dtype))
    _, scores, bias, _, w13, *_, e0 = harness.op_calls[0]
    # Routing covers every expert; the weights are this rank's block.
    assert scores.shape == (16, E * ep_size) and bias.shape == (E * ep_size,)
    assert w13 is layer.w13_weight and w13.shape[0] == E
    assert e0.tolist() == [[ep_rank * E]]


@pytest.mark.parametrize(
    ("prefill", "spec", "want"),
    [
        (True, {}, 256),  # TP experts: steps above the cap take the prefill kernel
        (False, {}, None),
        (True, {"use_ep": True, "ep_size": 4, "tp_size": 4, "ep_rank": 1}, None),
    ],
)
def test_prefill_kernel_arms_on_tp_experts_only(
    harness, monkeypatch, prefill, spec, want
):
    monkeypatch.setattr(envs, "FUSED_MOE_PREFILL_KERNEL", prefill)
    monkeypatch.setattr(envs, "FUSED_MOE_DECODE_KERNEL_MAX_TOKENS", 256)
    assert moe_tp_decode.arm(harness.model(spec)) == 1
    assert harness.statics[0].prefill_above == want


@pytest.mark.parametrize(
    ("tokens", "prefill"), [(512, True), (256, False), (128, False)]
)
def test_op_body_runs_the_prefill_kernel_above_the_cap(monkeypatch, tokens, prefill):
    import jax
    import jax.numpy as jnp

    calls = []

    def fake_prefill(x, *args):
        calls.append(("prefill", x.shape[0], args[-1]))
        return jnp.full_like(x, 7)

    def fake_chain(x, *args):
        calls.append(("chain", x.shape[0]))
        return jnp.ones_like(x)

    monkeypatch.setattr(moe_tp_decode, "_prefill_chain", fake_prefill)
    monkeypatch.setattr(moe_tp_decode, "_tp_chain", fake_chain)
    monkeypatch.setattr(
        moe_tp_decode.kernel, "can_use_moe_tp_decode", lambda *a, **k: False
    )
    statics = moe_tp_decode._OpStatics(
        topk=TOPK,
        routed_scale=ROUTED_SCALE,
        activation="silu",
        use_sparse_core=False,
        onehot_threshold=0,
        prefill_above=256,
    )
    body = moe_tp_decode._op_body(statics, n_ranks=2, axis="d")
    f32, f8 = jnp.float32, jnp.float8_e4m3fn
    operands = (
        jnp.zeros((tokens, H), jnp.bfloat16),
        jnp.zeros((tokens, E), f32),
        jnp.zeros((E,), f32),
        jnp.zeros((tokens,), jnp.bool_),
        jnp.zeros((E, H, 2 * INTER), f8),
        jnp.zeros((E, INTER, H), f8),
        jnp.zeros((E, 1, 1, 2 * INTER), f32),
        jnp.zeros((E, 1, 1, H), f32),
        jnp.zeros((H, 2 * FS), f8),
        jnp.zeros((2 * FS,), f32),
        jnp.zeros((FS, H), f8),
        jnp.zeros((H,), f32),
        jnp.zeros((1, 1), jnp.int32),
        jnp.zeros((1, 1), jnp.int32),
    )
    # Two "ranks" under vmap give the psum its named axis.
    stacked = [jnp.stack([a, a]) for a in operands]
    out = jax.vmap(body, axis_name="d")(*stacked)
    if prefill:
        # The prefill kernel's output is already summed: no psum on top.
        assert calls == [("prefill", tokens, "d")]
        assert bool(jnp.all(out == 7))
    else:
        assert calls == [("chain", tokens)]
        assert bool(jnp.all(out == 2))  # the chain's partial, psummed over 2


@pytest.mark.parametrize("pad_rows", [False, True])
def test_pad_rows_arms_from_its_switch(harness, monkeypatch, pad_rows):
    monkeypatch.setattr(envs, "TPU_MOE_TP_DECODE_PAD_ROWS", pad_rows)
    assert moe_tp_decode.arm(harness.model({})) == 1
    assert harness.statics[0].pad_rows is pad_rows


@pytest.mark.parametrize(
    ("n", "pad_rows", "want"),
    [
        (4, False, 16),  # below the smallest size: always padded, as on main
        (8, True, 16),
        (16, True, 16),
        (24, False, 24),  # between sizes: the usual path unless switched on
        (24, True, 32),
        (32, True, 32),
        (48, False, 48),
        (48, True, 64),
        (64, True, 64),
        (128, True, 128),  # above the largest size: the usual path
    ],
)
def test_kernel_rows(n, pad_rows, want):
    assert moe_tp_decode._kernel_rows(n, pad_rows) == want


@pytest.mark.parametrize(
    ("tokens", "n_valid", "pad_rows", "incumbent_max_rows", "rg_min_rows", "want"),
    [
        (48, 36, True, 0, 0, ("kernel", 64, 36)),
        (48, 36, False, 0, 0, ("chain", 48)),
        (8, 5, False, 0, 0, ("kernel", 16, 5)),
        (32, 30, True, 0, 0, ("kernel", 32, 30)),
        # TPU_MOE_TP_DECODE_INCUMBENT_MAX_ROWS caps the padded size too.
        (48, 36, True, 64, 0, ("kernel", 64, 36)),
        (48, 36, True, 32, 0, ("chain", 48)),
        (8, 5, False, 16, 0, ("kernel", 16, 5)),
        # Padded bucket above rg_min_rows uses the row-gathered kernel.
        (88, 84, True, 80, 96, ("rg", 96, 84)),
    ],
)
def test_op_body_pads_a_call_between_kernel_sizes(
    monkeypatch, tokens, n_valid, pad_rows, incumbent_max_rows, rg_min_rows, want
):
    import jax
    import jax.numpy as jnp

    calls = []

    def fake_kernel(x, scores, bias, n_valid, *args, **kwargs):
        calls.append(("kernel", x.shape[0]))
        valid = jnp.arange(x.shape[0])[:, None] < n_valid
        return jnp.where(valid, x * 3 + jnp.arange(x.shape[0])[:, None], 0).astype(
            x.dtype
        )

    def fake_rg(x, scores, bias, n_valid, *args, **kwargs):
        calls.append(("rg", x.shape[0]))
        valid = jnp.arange(x.shape[0])[:, None] < n_valid
        return jnp.where(valid, x * 3 + jnp.arange(x.shape[0])[:, None], 0).astype(
            x.dtype
        )

    def fake_chain(x, scores, bias, is_pad, *args):
        calls.append(("chain", x.shape[0]))
        return jnp.where(is_pad[:, None], 0, 1).astype(x.dtype) * jnp.ones_like(x)

    monkeypatch.setattr(moe_tp_decode, "_tp_chain", fake_chain)
    monkeypatch.setattr(
        moe_tp_decode.kernel,
        "can_use_moe_tp_decode",
        lambda x, *a, **k: x.shape[0] in moe_tp_decode.kernel.row_buckets(),
    )
    monkeypatch.setattr(moe_tp_decode.kernel, "moe_tp_decode", fake_kernel)
    monkeypatch.setattr(
        moe_tp_decode.kernel_rg,
        "can_use_moe_tp_decode_rg",
        lambda x, *a, **k: x.shape[0] in moe_tp_decode.kernel.row_buckets(),
    )
    monkeypatch.setattr(moe_tp_decode.kernel_rg, "moe_tp_decode_rg", fake_rg)
    statics = moe_tp_decode._OpStatics(
        topk=TOPK,
        routed_scale=ROUTED_SCALE,
        activation="silu",
        use_sparse_core=False,
        onehot_threshold=0,
        fast=True,
        pad_rows=pad_rows,
        incumbent_max_rows=incumbent_max_rows,
        rg_min_rows=rg_min_rows,
    )
    body = moe_tp_decode._op_body(statics, n_ranks=2, axis="d")
    f32, f8 = jnp.float32, jnp.float8_e4m3fn
    x = jnp.arange(tokens * H, dtype=f32).reshape(tokens, H).astype(jnp.bfloat16)
    operands = (
        x,
        jnp.zeros((tokens, E), f32),
        jnp.zeros((E,), f32),
        # The runner's padding mask is longer than any bucket.
        jnp.arange(128) >= n_valid,
        jnp.zeros((E, H, 2 * INTER), f8),
        jnp.zeros((E, INTER, H), f8),
        jnp.zeros((E, 1, 1, 2 * INTER), f32),
        jnp.zeros((E, 1, 1, H), f32),
        jnp.zeros((H, 2 * FS), f8),
        jnp.zeros((2 * FS,), f32),
        jnp.zeros((FS, H), f8),
        jnp.zeros((H,), f32),
        jnp.zeros((1, 1), jnp.int32),
        jnp.zeros((1, 1), jnp.int32),
    )
    stacked = [jnp.stack([a, a]) for a in operands]
    out = jax.vmap(body, axis_name="d")(*stacked)
    assert out.shape == (2, tokens, H)
    rows = jnp.arange(tokens)[:, None]
    if want[0] in ("kernel", "rg"):
        assert calls == [want[:2]]
        expected = jnp.where(rows < n_valid, x * 3 + rows, 0).astype(x.dtype)
    else:
        assert calls == [want]
        expected = jnp.where(rows < n_valid, 2.0, 0.0).astype(x.dtype)
    assert bool(jnp.all(out == expected[None]))


@pytest.mark.parametrize(
    ("tokens", "rg_min_rows", "incumbent_max_rows", "want"),
    [
        (128, 96, 64, "rg"),
        (64, 96, 64, "kernel"),
        (128, 0, 64, "chain"),
        (128, 0, 0, "kernel"),
    ],
)
def test_op_body_picks_the_row_gathered_kernel(
    monkeypatch, tokens, rg_min_rows, incumbent_max_rows, want
):
    import jax
    import jax.numpy as jnp

    calls = []

    def fake(name, value):
        def run(x, *args, **kwargs):
            calls.append(name)
            return jnp.full_like(x, value)

        return run

    monkeypatch.setattr(moe_tp_decode, "_tp_chain", fake("chain", 1))
    monkeypatch.setattr(
        moe_tp_decode.kernel, "can_use_moe_tp_decode", lambda *a, **k: True
    )
    monkeypatch.setattr(moe_tp_decode.kernel, "moe_tp_decode", fake("kernel", 3))
    monkeypatch.setattr(
        moe_tp_decode.kernel_rg, "can_use_moe_tp_decode_rg", lambda *a, **k: True
    )
    monkeypatch.setattr(moe_tp_decode.kernel_rg, "moe_tp_decode_rg", fake("rg", 5))
    statics = moe_tp_decode._OpStatics(
        topk=TOPK,
        routed_scale=ROUTED_SCALE,
        activation="silu",
        use_sparse_core=False,
        onehot_threshold=0,
        fast=True,
        rg_min_rows=rg_min_rows,
        incumbent_max_rows=incumbent_max_rows,
    )
    body = moe_tp_decode._op_body(statics, n_ranks=2, axis="d")
    f32, f8 = jnp.float32, jnp.float8_e4m3fn
    operands = (
        jnp.zeros((tokens, H), jnp.bfloat16),
        jnp.zeros((tokens, E), f32),
        jnp.zeros((E,), f32),
        jnp.zeros((tokens,), jnp.bool_),
        jnp.zeros((E, H, 2 * INTER), f8),
        jnp.zeros((E, INTER, H), f8),
        jnp.zeros((E, 1, 1, 2 * INTER), f32),
        jnp.zeros((E, 1, 1, H), f32),
        jnp.zeros((H, 2 * FS), f8),
        jnp.zeros((2 * FS,), f32),
        jnp.zeros((FS, H), f8),
        jnp.zeros((H,), f32),
        jnp.zeros((1, 1), jnp.int32),
        jnp.zeros((1, 1), jnp.int32),
    )
    stacked = [jnp.stack([a, a]) for a in operands]
    jax.vmap(body, axis_name="d")(*stacked)
    assert calls == [want]


@pytest.mark.parametrize(("ag_pairs", "pieces"), [(0, 0), (96, 96), (16, 0)])
def test_op_body_passes_the_all_reduce_options_to_the_row_gathered_kernel(
    monkeypatch, ag_pairs, pieces
):
    import jax
    import jax.numpy as jnp

    calls = []
    admit_calls = []

    def fake_can_use(x, *args, **kwargs):
        admit_calls.append((x.shape[0], kwargs["ag_pairs"], kwargs["exchange_pieces"]))
        return True

    def fake_rg(x, *args, **kwargs):
        calls.append((x.shape[0], kwargs["ag_pairs"], kwargs["exchange_pieces"]))
        return jnp.ones_like(x)

    monkeypatch.setattr(
        moe_tp_decode.kernel_rg, "can_use_moe_tp_decode_rg", fake_can_use
    )
    monkeypatch.setattr(moe_tp_decode.kernel_rg, "moe_tp_decode_rg", fake_rg)
    statics = moe_tp_decode._OpStatics(
        topk=TOPK,
        routed_scale=ROUTED_SCALE,
        activation="silu",
        use_sparse_core=False,
        onehot_threshold=0,
        fast=True,
        rg_min_rows=96,
        ag_pairs=ag_pairs,
        exchange_pieces=pieces,
    )
    body = moe_tp_decode._op_body(statics, n_ranks=2, axis="d")
    f32, f8 = jnp.float32, jnp.float8_e4m3fn
    tokens = 96
    operands = (
        jnp.zeros((tokens, H), jnp.bfloat16),
        jnp.zeros((tokens, E), f32),
        jnp.zeros((E,), f32),
        jnp.zeros((tokens,), jnp.bool_),
        jnp.zeros((E, H, 2 * INTER), f8),
        jnp.zeros((E, INTER, H), f8),
        jnp.zeros((E, 1, 1, 2 * INTER), f32),
        jnp.zeros((E, 1, 1, H), f32),
        jnp.zeros((H, 2 * FS), f8),
        jnp.zeros((2 * FS,), f32),
        jnp.zeros((FS, H), f8),
        jnp.zeros((H,), f32),
        jnp.zeros((1, 1), jnp.int32),
        jnp.zeros((1, 1), jnp.int32),
    )
    stacked = [jnp.stack([a, a]) for a in operands]
    out = jax.vmap(body, axis_name="d")(*stacked)
    # The kernel's output is already all-reduced: no psum on top.
    assert bool(jnp.all(out == 1))
    assert admit_calls == [(tokens, ag_pairs, pieces)]
    assert calls == [(tokens, ag_pairs, pieces)]


@pytest.mark.parametrize(
    ("tokens", "max_rows", "want"),
    [
        (112, 0, ("kernel", 112)),  # default: every ROW_BUCKETS size
        (112, 96, ("chain", 112)),  # capped: the usual path above 96
        (96, 96, ("kernel", 96)),
        (8, 96, ("kernel", 16)),  # padded to the smallest size, under the cap
        (192, 128, ("chain", 192)),
    ],
)
def test_max_rows_caps_the_kernel_row_counts(monkeypatch, tokens, max_rows, want):
    """TPU_MOE_TP_DECODE_MAX_ROWS: the fused kernel runs only at row counts up
    to the cap; a larger call takes `_tp_chain` and the psum."""
    import jax
    import jax.numpy as jnp

    calls = []

    def fake_kernel(x, *args, **kwargs):
        calls.append(("kernel", x.shape[0]))
        return x

    def fake_chain(x, *args):
        calls.append(("chain", x.shape[0]))
        return jnp.ones_like(x)

    monkeypatch.setattr(envs, "TPU_MOE_TP_DECODE_MAX_ROWS", max_rows)
    monkeypatch.setattr(moe_tp_decode, "_tp_chain", fake_chain)
    monkeypatch.setattr(
        moe_tp_decode.kernel,
        "can_use_moe_tp_decode",
        lambda x, *a, **k: x.shape[0] in moe_tp_decode.kernel.ROW_BUCKETS,
    )
    monkeypatch.setattr(moe_tp_decode.kernel, "moe_tp_decode", fake_kernel)
    statics = moe_tp_decode._OpStatics(
        topk=TOPK,
        routed_scale=ROUTED_SCALE,
        activation="silu",
        use_sparse_core=False,
        onehot_threshold=0,
    )
    body = moe_tp_decode._op_body(statics, n_ranks=2, axis="d")
    f32, f8 = jnp.float32, jnp.float8_e4m3fn
    operands = (
        jnp.zeros((tokens, H), jnp.bfloat16),
        jnp.zeros((tokens, E), f32),
        jnp.zeros((E,), f32),
        jnp.zeros((256,), jnp.bool_),
        jnp.zeros((E, H, 2 * INTER), f8),
        jnp.zeros((E, INTER, H), f8),
        jnp.zeros((E, 1, 1, 2 * INTER), f32),
        jnp.zeros((E, 1, 1, H), f32),
        jnp.zeros((H, 2 * FS), f8),
        jnp.zeros((2 * FS,), f32),
        jnp.zeros((FS, H), f8),
        jnp.zeros((H,), f32),
        jnp.zeros((1, 1), jnp.int32),
        jnp.zeros((1, 1), jnp.int32),
    )
    stacked = [jnp.stack([a, a]) for a in operands]
    out = jax.vmap(body, axis_name="d")(*stacked)
    assert out.shape == (2, tokens, H)
    assert calls == [want]
    assert moe_tp_decode._kernel_row_ok(want[1]) is (want[0] == "kernel")


def _reference_ep_moe(
    x, w1, w2, w1_scale, w2_scale, w1_bias, w2_bias, topk_weights, topk_ids, e0, **kw
):
    """fused_moe_func's EP result in plain JAX: each row's weighted sum over
    the routes that land on this rank's experts, [experts_start, + local)."""
    import jax
    import jax.numpy as jnp

    local_ids = topk_ids - e0
    inter = w2.shape[1]
    out = jnp.zeros(x.shape, jnp.float32)
    for e in range(w1.shape[0]):
        weight = jnp.where(local_ids == e, topk_weights.astype(jnp.float32), 0.0)
        gate_up = x.astype(jnp.float32) @ w1[e].astype(jnp.float32)
        act = jax.nn.silu(gate_up[:, :inter]) * gate_up[:, inter:]
        out += jnp.sum(weight, 1)[:, None] * (act @ w2[e].astype(jnp.float32))
    return out.astype(x.dtype)


@pytest.mark.parametrize(
    ("tokens", "rotated_table"), [(512, False), (4096, False), (512, True)]
)
def test_ep_split_body_gives_each_core_its_rows_of_the_psum_path(
    monkeypatch, tokens, rotated_table
):
    """TPU_PREFILL_SEQ_PARALLEL_EP: four "ranks" under vmap, each holding its
    own rows (`own_rows`; 4096 tokens take 2 combine chunks), route them,
    gather rows and routes, run their experts and shared slice on every row
    and reduce-scatter. Each rank's output equals its rows of what the psum
    path gives every rank from all rows."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl

    from vllm_torchtpu.kernels.experimental.fused_moe_prefill import (
        fused_moe_prefill_kernel_v2 as v2,
    )

    pallas_call = pl.pallas_call
    monkeypatch.setattr(
        pl,
        "pallas_call",
        lambda *a, **k: pallas_call(*a, **{**k, "interpret": pltpu.InterpretParams()}),
    )
    monkeypatch.setattr(moe_tp_decode, "fused_moe_func", _reference_ep_moe)
    monkeypatch.setattr(
        moe_tp_decode.kernel, "can_use_moe_tp_decode", lambda *a, **k: False
    )
    ranks, hidden, experts, inter, shared = 4, 256, 8, 128, 64
    local = experts // ranks
    statics = moe_tp_decode._OpStatics(
        topk=4,
        routed_scale=ROUTED_SCALE,
        activation="silu",
        use_sparse_core=False,
        onehot_threshold=0,
        use_ep=True,
    )
    rng = np.random.default_rng(0)

    def array(shape, dtype, scale=1.0):
        return jnp.asarray(rng.standard_normal(shape) * scale, dtype)

    x = array((tokens, hidden), jnp.bfloat16)
    scores = jax.nn.sigmoid(array((tokens, experts), jnp.float32))
    bias = array((experts,), jnp.float32, 0.1)
    pad_mask = jnp.arange(tokens) >= tokens - 37
    per_rank = (
        array((ranks, local, hidden, 2 * inter), jnp.bfloat16, 0.05),
        array((ranks, local, inter, hidden), jnp.bfloat16, 0.05),
        jnp.ones((ranks, local, 1, 2 * inter), jnp.float32),
        jnp.ones((ranks, local, 1, hidden), jnp.float32),
        array((ranks, hidden, 2 * shared), jnp.float8_e4m3fn, 0.3),
        jnp.asarray(rng.uniform(0.01, 0.02, (ranks, 2 * shared)), jnp.float32),
        array((ranks, shared, hidden), jnp.float8_e4m3fn, 0.3),
        jnp.asarray(rng.uniform(0.01, 0.02, (ranks, hidden)), jnp.float32),
        jnp.arange(ranks, dtype=jnp.int32).reshape(ranks, 1, 1),
        (jnp.arange(ranks, dtype=jnp.int32) * local).reshape(ranks, 1, 1),
    )

    def run(body, rows, row_scores):
        in_axes = (0, 0, None, None) + (0,) * len(per_rank)
        return jax.jit(jax.vmap(body, in_axes=in_axes, axis_name="ep"))(
            rows, row_scores, bias, pad_mask, *per_rank
        )

    every_row = moe_tp_decode._op_body(statics, ranks, "ep")
    full = run(every_row, jnp.stack([x] * ranks), jnp.stack([scores] * ranks))
    own = [
        jnp.stack([v2.own_rows(a, r, ranks) for r in range(ranks)]) for a in (x, scores)
    ]
    if rotated_table:
        # A chunk shape the rotated kernel does not take keeps XLA's scatter.
        monkeypatch.setattr(
            moe_tp_decode.rotated_collectives,
            "reduce_scatter_supports",
            lambda rows, hidden: False,
        )
    table = np.zeros(16, np.int32) if rotated_table else None
    split = run(moe_tp_decode._ep_split_body(statics, ranks, "ep", table), *own)

    assert split.shape == (ranks, tokens // ranks, hidden)
    for r in range(ranks):
        want = np.asarray(v2.own_rows(full[0], r, ranks), np.float32)
        got = np.asarray(split[r], np.float32)
        np.testing.assert_allclose(got, want, atol=2e-2 * np.abs(want).max())


@pytest.mark.parametrize("enabled", [False, True])
def test_token_split_arms_an_expert_parallel_layer_only_when_asked(
    monkeypatch, enabled
):
    """TPU_PREFILL_SEQ_PARALLEL_EP: an armed EP layer gets the split op and
    the slot, with the decode kernel's largest token count as its cut-over;
    without the switch it keeps its path."""
    statics = moe_tp_decode._OpStatics(
        topk=TOPK,
        routed_scale=ROUTED_SCALE,
        activation="silu",
        use_sparse_core=False,
        onehot_threshold=0,
        use_ep=True,
    )
    mesh, op, split_op, rank, slot = (object() for _ in range(5))
    monkeypatch.setattr(moe_tp_decode, "_OPS", {(mesh, statics, False, False): op})
    monkeypatch.setattr(
        moe_tp_decode,
        "_get_op",
        lambda m, st, prequant=False, split=False: split_op
        if (m, st, prequant, split) == (mesh, statics, False, True)
        else None,
    )
    monkeypatch.setattr(envs, "TPU_PREFILL_SEQ_PARALLEL_EP", enabled)
    method = SimpleNamespace(**{moe_tp_decode._OP_ATTR: op})
    layer = SimpleNamespace(quant_method=method, _moe_tp_decode_rank=rank)

    armed = moe_tp_decode.arm_token_split_op(layer, slot)

    if not enabled:
        assert armed is None
        assert not hasattr(layer, moe_tp_decode.TOKEN_SPLIT_MOE_ATTR)
        return
    assert armed == (mesh, max(moe_tp_decode.kernel.ROW_BUCKETS), rank)
    assert getattr(method, moe_tp_decode._OP_SPLIT_ATTR) is split_op
    assert getattr(layer, moe_tp_decode.TOKEN_SPLIT_MOE_ATTR) is slot


class _OpMesh:
    """A hashable stand-in for the op's 16-core mesh."""

    axis_names = ("ep",)
    size = 16


def _ep_statics(use_ep):
    return moe_tp_decode._OpStatics(
        topk=TOPK,
        routed_scale=ROUTED_SCALE,
        activation="silu",
        use_sparse_core=False,
        onehot_threshold=0,
        use_ep=use_ep,
    )


@pytest.fixture
def built_bodies(monkeypatch):
    """The real _get_op with shard_map and jax_op passed through: the bodies
    it builds, as (kind, arguments)."""
    import jax

    bodies = []
    monkeypatch.setattr(moe_tp_decode, "_OPS", {})
    monkeypatch.setattr(jax, "shard_map", lambda body, **kwargs: body)
    monkeypatch.setattr(
        moe_tp_decode.pallas,
        "jax_op",
        lambda name, fn, **kwargs: SimpleNamespace(register_fake=lambda fake: None),
    )
    for kind in ("_ep_split_body", "_split_body"):
        monkeypatch.setattr(
            moe_tp_decode,
            kind,
            lambda *args, kind=kind: bodies.append((kind, args)),
        )
    return bodies


@pytest.mark.parametrize("sliced", [False, True])
def test_get_op_builds_the_ep_split_body_for_an_ep_layer(
    built_bodies, monkeypatch, sliced
):
    """TPU_PREFILL_SEQ_PARALLEL_EP: the split op of an EP layer runs
    _ep_split_body over the op's 16 ranks, with the rotated reduce-scatter's
    peer table when arming found the mesh's chip places."""
    import numpy as np

    statics, mesh = _ep_statics(True), _OpMesh()
    monkeypatch.setattr(envs, "TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_SCATTER", True)
    monkeypatch.setattr(
        moe_tp_decode, "_EP_SCATTER_PLACES", {mesh: _PLACES} if sliced else {}
    )
    moe_tp_decode._get_op(mesh, statics, split=True)
    [(kind, (*args, rs_table, ag_table, gather_fp8))] = built_bodies
    assert (kind, args) == ("_ep_split_body", [statics, 16, "ep"])
    assert ag_table is None and gather_fp8 is False
    if sliced:
        want = moe_tp_decode.rotated_collectives.peer_table(_PLACES, "reduce_scatter")
        np.testing.assert_array_equal(rs_table, want)
    else:
        assert rs_table is None


def test_get_op_keeps_the_tp_split_body_for_a_tp_layer(built_bodies):
    statics, mesh = _ep_statics(False), _OpMesh()
    moe_tp_decode._get_op(mesh, statics, split=True)
    assert built_bodies == [("_split_body", (statics, 16, "ep", None))]


def test_get_op_refuses_the_prequant_ep_split(built_bodies):
    """The EP split body takes no pre-quantized rows."""
    with pytest.raises(AssertionError):
        moe_tp_decode._get_op(_OpMesh(), _ep_statics(True), prequant=True, split=True)
    assert built_bodies == []


_PLACES = [
    ((x, y, z), c) for x in (0, 1) for y in (0, 1) for z in (0, 1) for c in (0, 1)
]
_PLACES_8 = [((x, y, 0), c) for x in (0, 1) for y in (0, 1) for c in (0, 1)]


@pytest.mark.parametrize(
    ("gather_once", "size", "places", "log"),
    [
        (False, 16, _PLACES, None),
        (
            True,
            16,
            _PLACES,
            "TPU_MOE_PREFILL_ROTATED_COLLECTIVES: the split MoE op's fp8 row "
            f"all-gather and last reduce-scatter run rotated over {_PLACES}",
        ),
        (
            True,
            8,
            _PLACES_8,
            "TPU_MOE_PREFILL_ROTATED_COLLECTIVES: the split MoE op's fp8 row "
            f"all-gather and last reduce-scatter run rotated over {_PLACES_8}",
        ),
        (
            True,
            4,
            _PLACES_8,
            "TPU_MOE_PREFILL_ROTATED_COLLECTIVES: the mesh has 4 cores, not 8 or 16; "
            "XLA's collectives",
        ),
        (
            True,
            16,
            ValueError("not a 2x2x2 slice"),
            "TPU_MOE_PREFILL_ROTATED_COLLECTIVES: not a 2x2x2 slice; XLA's collectives",
        ),
    ],
)
def test_rotated_places_logs_the_collectives_it_takes(
    monkeypatch, gather_once, size, places, log
):
    """TPU_MOE_PREFILL_ROTATED_COLLECTIVES: the op mesh's chip places when it
    is a 2x2x2 or 2x2x1 slice of 2-core chips, else None and XLA's collectives,
    with the reason logged (small_all_reduce_op.rotated_places); without
    TPU_MOE_PREFILL_GATHER_ONCE it raises."""
    from vllm_torchtpu.layers.adapter import small_all_reduce_op

    def chip_places(mesh, mesh_index, gather=None, who=None):
        if isinstance(places, Exception):
            raise places
        return places

    logs = []
    monkeypatch.setattr(small_all_reduce_op, "logger", _Log(logs))
    monkeypatch.setattr(small_all_reduce_op, "_chip_places", chip_places)
    monkeypatch.setattr(moe_tp_decode.rotated_collectives, "Layout", lambda p: p)
    monkeypatch.setattr(envs, "TPU_MOE_PREFILL_GATHER_ONCE", gather_once)
    topo = moe_tp_decode._Topology(mesh=SimpleNamespace(size=size), mesh_index=0)

    if not gather_once:
        with pytest.raises(ValueError, match="needs TPU_MOE_PREFILL_GATHER_ONCE=1"):
            moe_tp_decode._rotated_places(topo)
        return
    found = moe_tp_decode._rotated_places(topo)

    assert found == (places if log.endswith(f"over {places}") else None)
    assert logs == [log]


def test_rotated_scatter_finds_each_ep_mesh_places_once(monkeypatch):
    """TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_SCATTER: the first EP layer of a
    mesh finds its chip places (a collective); later layers reuse them."""
    statics = _ep_statics(True)
    mesh, op = object(), object()
    found = []
    monkeypatch.setattr(moe_tp_decode, "_OPS", {(mesh, statics, False, False): op})
    monkeypatch.setattr(moe_tp_decode, "_EP_SCATTER_PLACES", {})
    monkeypatch.setattr(moe_tp_decode, "_get_op", lambda *a, **k: object())
    monkeypatch.setattr(
        moe_tp_decode, "_ep_scatter_places", lambda m: found.append(m) or ["places"]
    )
    monkeypatch.setattr(envs, "TPU_PREFILL_SEQ_PARALLEL_EP", True)
    monkeypatch.setattr(envs, "TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_SCATTER", True)
    for _ in range(2):
        layer = SimpleNamespace(
            quant_method=SimpleNamespace(**{moe_tp_decode._OP_ATTR: op}),
            _moe_tp_decode_rank=None,
        )
        assert moe_tp_decode.arm_token_split_op(layer, object()) is not None
    assert found == [mesh]
    places = moe_tp_decode._EP_SCATTER_PLACES
    assert places == {mesh: ["places"]}


def test_rotated_scatter_needs_the_ep_split(monkeypatch):
    monkeypatch.setattr(envs, "TPU_PREFILL_SEQ_PARALLEL_EP", False)
    monkeypatch.setattr(envs, "TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_SCATTER", True)
    layer = SimpleNamespace(quant_method=SimpleNamespace())
    with pytest.raises(ValueError, match="needs TPU_PREFILL_SEQ_PARALLEL_EP=1"):
        moe_tp_decode.arm_token_split_op(layer, object())


@pytest.mark.parametrize(
    ("size", "index", "places", "reason"),
    [
        (4, 0, None, "the mesh has 4 cores, not 8 or 16"),
        (8, 0, _PLACES_8, None),
        (16, None, None, "there is no EP group"),
        (16, 0, ValueError("not a 2x2x2 slice"), "not a 2x2x2 slice"),
        (16, 0, _PLACES, None),
    ],
)
def test_rotated_scatter_places_fall_back_to_xla_with_the_reason(
    monkeypatch, size, index, places, reason
):
    """TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_SCATTER: the EP group's chip places
    of a 2x2x2 or 2x2x1 slice; a mesh the rotated kernel cannot run over keeps
    XLA's reduce-scatter and logs why."""
    from vllm_torchtpu.layers.adapter import small_all_reduce_op

    def chip_places(mesh, mesh_index, gather=None, who=None):
        if isinstance(places, Exception):
            raise places
        return places

    logs = []
    monkeypatch.setattr(moe_tp_decode, "logger", _Log(logs))
    monkeypatch.setattr(small_all_reduce_op, "logger", _Log(logs))
    monkeypatch.setattr(moe_tp_decode, "ep_mesh_index", lambda: index)
    monkeypatch.setattr(small_all_reduce_op, "_chip_places", chip_places)
    monkeypatch.setattr(moe_tp_decode.rotated_collectives, "Layout", lambda p: p)

    found = moe_tp_decode._ep_scatter_places(SimpleNamespace(size=size))

    if reason is None:
        assert found == places
        assert logs == [
            "TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_SCATTER: the split EP MoE's "
            f"reduce-scatters run rotated over {places}"
        ]
    else:
        assert found is None
        assert logs == [
            f"TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_SCATTER: {reason}; XLA's collectives"
        ]


@pytest.fixture
def mesh16():
    """The 16-core mesh of the rotated kernel; CPU virtual devices suffice
    (XLA_FLAGS=--xla_force_host_platform_device_count=16). A fixture, not a
    module-level skipif: collection must not claim a backend."""
    import jax
    import numpy as np
    from jax.sharding import Mesh

    cores = moe_tp_decode.rotated_collectives.CORES
    if jax.device_count() < cores:
        pytest.skip("requires 16 devices; CPU virtual devices are sufficient")
    return Mesh(np.asarray(jax.devices()[:cores]), ("ep",))


def _ep_split_op(mesh, monkeypatch, tokens):
    """(rs_table -> every core's output rows, in core order) of the split EP
    body on `mesh`, every pallas_call interpreted (the rotated kernel's remote
    copies and semaphores run on the host) and _reference_ep_moe for the
    routed experts. Hidden 768: the rotated kernel takes rows of whole 128-lane
    tiles in 3 parts."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.kernels.experimental.fused_moe_prefill import (
        fused_moe_prefill_kernel_v2 as v2,
    )

    pallas_call = pl.pallas_call
    monkeypatch.setattr(
        pl,
        "pallas_call",
        lambda *a, **k: pallas_call(*a, **{**k, "interpret": pltpu.InterpretParams()}),
    )
    monkeypatch.setattr(moe_tp_decode, "fused_moe_func", _reference_ep_moe)
    monkeypatch.setattr(
        moe_tp_decode.kernel, "can_use_moe_tp_decode", lambda *a, **k: False
    )
    hidden, experts, shared, topk = 768, 32, 256, 4
    ranks = int(mesh.size)
    local, shard = experts // ranks, shared // ranks
    statics = moe_tp_decode._OpStatics(
        topk=topk,
        routed_scale=ROUTED_SCALE,
        activation="silu",
        use_sparse_core=False,
        onehot_threshold=0,
        use_ep=True,
    )
    rng = np.random.default_rng(0)

    def array(shape, dtype, scale=1.0):
        return jnp.asarray(rng.standard_normal(shape) * scale, dtype)

    x = array((tokens, hidden), jnp.bfloat16)
    scores = jax.nn.sigmoid(array((tokens, experts), jnp.float32))
    args = (
        jnp.concatenate([v2.own_rows(x, r, ranks) for r in range(ranks)]),
        jnp.concatenate([v2.own_rows(scores, r, ranks) for r in range(ranks)]),
        array((experts,), jnp.float32, 0.1),
        jnp.arange(tokens) >= tokens - 37,
        array((experts, hidden, 2 * INTER), jnp.bfloat16, 0.05),
        array((experts, INTER, hidden), jnp.bfloat16, 0.05),
        jnp.ones((experts, 1, 2 * INTER), jnp.float32),
        jnp.ones((experts, 1, hidden), jnp.float32),
        array((ranks * hidden, 2 * shard), jnp.float8_e4m3fn, 0.3),
        jnp.asarray(rng.uniform(0.01, 0.02, ranks * 2 * shard), jnp.float32),
        array((ranks * shard, hidden), jnp.float8_e4m3fn, 0.3),
        jnp.asarray(rng.uniform(0.01, 0.02, ranks * hidden), jnp.float32),
        jnp.arange(ranks, dtype=jnp.int32).reshape(ranks, 1),
        (jnp.arange(ranks, dtype=jnp.int32) * local).reshape(ranks, 1),
    )
    specs = (P("ep"), P("ep"), P(), P()) + (P("ep"),) * 10
    placed = [jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs)]

    def run(rs_table):
        body = moe_tp_decode._ep_split_body(statics, ranks, "ep", rs_table)
        sharded = jax.shard_map(
            body, mesh=mesh, in_specs=specs, out_specs=P("ep"), check_vma=False
        )
        return np.asarray(jax.jit(sharded)(*placed), np.float32)

    return run


def _shuffled_places(seed):
    """_PLACES in a shuffled mesh order, so the peer table is no identity."""
    import numpy as np

    order = np.random.default_rng(seed).permutation(len(_PLACES))
    return [_PLACES[i] for i in order]


@pytest.mark.multichip
@pytest.mark.parametrize("tokens", [2048, 4096])
def test_rotated_scatter_gives_each_core_the_rows_of_xla_scatter(
    mesh16, monkeypatch, tokens
):
    """TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_SCATTER on 16 host devices: each
    core's rows equal XLA's reduce-scatter's. At 4,096 tokens the op runs 2
    combine chunks, one kernel each; a table from any valid layout is a
    correct halving-doubling over the mesh."""
    import numpy as np

    from vllm_torchtpu.kernels.experimental.fused_moe_prefill import (
        fused_moe_prefill_kernel_v2 as v2,
    )

    rc = moe_tp_decode.rotated_collectives
    assert rc.reduce_scatter_supports(tokens // v2.token_chunks(tokens), 768)
    run = _ep_split_op(mesh16, monkeypatch, tokens)
    want = run(None)
    for seed in (1, 2):
        got = run(rc.peer_table(_shuffled_places(seed), "reduce_scatter"))
        np.testing.assert_allclose(got, want, atol=2e-2 * np.abs(want).max())


@pytest.mark.multichip
def test_a_wrong_peer_table_moves_the_wrong_rows(mesh16, monkeypatch):
    import numpy as np

    run = _ep_split_op(mesh16, monkeypatch, 2048)
    want = run(None)
    rc = moe_tp_decode.rotated_collectives
    got = run(rc.peer_table(_shuffled_places(1), "all_gather"))
    assert np.abs(got - want).max() > 0.1 * np.abs(want).max()


def test_packed_fp4_ep_admitted_under_ep_only(harness, monkeypatch):
    import jax.numpy as jnp

    tp_model = harness.model(dict(use_ep=False))
    tp_layer = tp_model.layers[0].routed_experts
    tp_layer.w13_weight = torch.nn.Parameter(
        torch.zeros((1, H // 2, 2 * INTER), dtype=torch.uint8), requires_grad=False
    )
    tp_layer.w2_weight = torch.nn.Parameter(
        torch.zeros((1, INTER // 2, H), dtype=torch.uint8), requires_grad=False
    )
    tp_layer.quant_method._rhs_quant_dtype = jnp.float4_e2m1fn
    assert moe_tp_decode.arm(tp_model) == 0

    model = harness.model(dict(use_ep=True))
    runner = model.layers[0]
    shared = runner.shared_experts._layer
    layer = runner.routed_experts
    layer.w13_weight = torch.nn.Parameter(
        torch.zeros((E, H // 2, 2 * INTER), dtype=torch.uint8), requires_grad=False
    )
    layer.w2_weight = torch.nn.Parameter(
        torch.zeros((E, INTER // 2, H), dtype=torch.uint8), requires_grad=False
    )
    layer.quant_method._rhs_quant_dtype = jnp.float4_e2m1fn

    monkeypatch.setattr(envs, "TPU_PREFILL_SEQ_PARALLEL_EP", False)
    assert moe_tp_decode.arm(model) == 1
    assert harness.statics[-1].rhs_quant_dtype == jnp.float4_e2m1fn
    assert harness.statics[-1].use_ep is True

    x = torch.randn(8, H, dtype=torch.bfloat16)
    out = runner(hidden_states=x, router_logits=x)
    assert out.shape == (8, H)
    assert len(harness.op_calls) == 1
    assert harness.all_reduces == 0
    assert shared.calls == 0


def test_packed_fp4_ep_op_body_skips_fp8_kernel_at_small_and_bucket_rows(monkeypatch):
    import jax.numpy as jnp

    def fail_kernel(*args, **kwargs):
        raise AssertionError("FP8 kernel must not be queried or called for packed FP4")

    seen_dtypes = []

    def fake_fused_moe(x, *args, rhs_quant_dtype=None, **kwargs):
        seen_dtypes.append((x.shape[0], rhs_quant_dtype))
        return jnp.ones_like(x)

    monkeypatch.setattr(moe_tp_decode.kernel, "can_use_moe_tp_decode", fail_kernel)
    monkeypatch.setattr(moe_tp_decode.kernel, "moe_tp_decode", fail_kernel)
    monkeypatch.setattr(moe_tp_decode, "fused_moe_func", fake_fused_moe)
    monkeypatch.setattr(
        moe_tp_decode,
        "_route",
        lambda x, scores, bias, is_pad, st: (
            jnp.ones((x.shape[0], st.topk), x.dtype),
            jnp.zeros((x.shape[0], st.topk), jnp.int32),
        ),
    )
    monkeypatch.setattr(
        moe_tp_decode,
        "xla_quantized_matmul",
        lambda a, b, s: jnp.zeros((a.shape[0], b.shape[1]), dtype=a.dtype),
    )
    monkeypatch.setattr(moe_tp_decode.lax, "psum", lambda v, _axis: v)

    st = moe_tp_decode._OpStatics(
        topk=TOPK,
        routed_scale=ROUTED_SCALE,
        activation="silu",
        use_sparse_core=True,
        onehot_threshold=2048,
        use_ep=True,
        rhs_quant_dtype=jnp.float4_e2m1fn,
    )
    body = moe_tp_decode._op_body(st, 16, "tp")
    for n in (4, 8, 64):
        out = body(
            jnp.ones((n, H), jnp.bfloat16),
            jnp.ones((n, 16 * E), jnp.float32) * 0.5,
            jnp.zeros((16 * E,), jnp.float32),
            jnp.zeros((256,), jnp.bool_),
            jnp.zeros((E, H // 2, 2 * INTER), jnp.uint8),
            jnp.zeros((E, INTER // 2, H), jnp.uint8),
            jnp.ones((E, 4, 1, 2 * INTER), jnp.float32),
            jnp.ones((E, 1, 1, H), jnp.float32),
            jnp.zeros((H, 2 * FS), jnp.float8_e4m3fn),
            jnp.ones((2 * FS,), jnp.float32),
            jnp.zeros((FS, H), jnp.float8_e4m3fn),
            jnp.ones((H,), jnp.float32),
            jnp.zeros((1, 1), jnp.int32),
            jnp.zeros((1, 1), jnp.int32),
        )
        assert out.shape == (n, H)
    assert seen_dtypes == [
        (4, jnp.float4_e2m1fn),
        (8, jnp.float4_e2m1fn),
        (64, jnp.float4_e2m1fn),
    ]


def test_packed_fp4_tp_arms_and_dispatches_to_fused_kernel(harness, monkeypatch):
    import jax.numpy as jnp

    monkeypatch.setattr(envs, "FUSED_MOE_PREFILL_KERNEL", True)
    tp_model = harness.model(dict(use_ep=False))
    runner = tp_model.layers[0]
    layer = runner.routed_experts
    layer.w13_weight = torch.nn.Parameter(
        torch.zeros((E, H // 2, 2 * INTER), dtype=torch.uint8), requires_grad=False
    )
    layer.w2_weight = torch.nn.Parameter(
        torch.zeros((E, INTER // 2, H), dtype=torch.uint8), requires_grad=False
    )
    layer.w13_weight_scale_inv = torch.nn.Parameter(
        torch.ones((E, H // 512, 1, 2 * INTER), dtype=torch.float32),
        requires_grad=False,
    )
    layer.w2_weight_scale_inv = torch.nn.Parameter(
        torch.ones((E, 1, 1, H), dtype=torch.float32), requires_grad=False
    )
    layer.quant_method._rhs_quant_dtype = jnp.float4_e2m1fn

    assert moe_tp_decode.arm(tp_model) == 1
    st = harness.statics[-1]
    assert st.use_ep is False
    assert st.rhs_quant_dtype == jnp.float4_e2m1fn
    assert st.prefill_above is None
    assert harness.selftest_calls == 1

    kernel_calls = []
    fallback_calls = []

    def fake_kernel(x, *args, **kwargs):
        kernel_calls.append(x.shape[0])
        return jnp.zeros_like(x)

    def fake_fused_moe(x, *args, rhs_quant_dtype=None, **kwargs):
        fallback_calls.append((x.shape[0], rhs_quant_dtype))
        return jnp.ones_like(x)

    monkeypatch.setattr(moe_tp_decode.kernel, "moe_tp_decode", fake_kernel)
    monkeypatch.setattr(moe_tp_decode, "fused_moe_func", fake_fused_moe)
    monkeypatch.setattr(
        moe_tp_decode,
        "_route",
        lambda x, scores, bias, is_pad, s: (
            jnp.ones((x.shape[0], s.topk), x.dtype),
            jnp.zeros((x.shape[0], s.topk), jnp.int32),
        ),
    )
    monkeypatch.setattr(
        moe_tp_decode,
        "xla_quantized_matmul",
        lambda a, b, s: jnp.zeros((a.shape[0], b.shape[1]), dtype=a.dtype),
    )
    monkeypatch.setattr(moe_tp_decode.lax, "psum", lambda v, _axis: v)

    body = moe_tp_decode._op_body(st, 16, "tp")
    for n in (4, 16, 64, 256):
        out = body(
            jnp.ones((n, H), jnp.bfloat16),
            jnp.ones((n, E), jnp.float32) * 0.5,
            jnp.zeros((E,), jnp.float32),
            jnp.zeros((256,), jnp.bool_),
            jnp.zeros((E, H // 2, 2 * INTER), jnp.uint8),
            jnp.zeros((E, INTER // 2, H), jnp.uint8),
            jnp.ones((E, H // 512, 1, 2 * INTER), jnp.float32),
            jnp.ones((E, 1, 1, H), jnp.float32),
            jnp.zeros((H, 2 * FS), jnp.float8_e4m3fn),
            jnp.ones((2 * FS,), jnp.float32),
            jnp.zeros((FS, H), jnp.float8_e4m3fn),
            jnp.ones((H,), jnp.float32),
            jnp.zeros((1, 1), jnp.int32),
            jnp.zeros((1, 1), jnp.int32),
        )
        assert out.shape == (n, H)
    assert kernel_calls == [16, 16, 64]
    assert fallback_calls == [(256, jnp.float4_e2m1fn)]


def test_ep_rotated_gather_matches_gather_rows_on_16_devices():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.kernels.experimental import rotated_collectives as rc
    from vllm_torchtpu.kernels.experimental.fused_moe_prefill.fused_moe_prefill_kernel_v2 import (  # noqa: E501
        _as_words,
        gather_rows,
    )

    devices = sorted(jax.devices("cpu"), key=lambda d: d.id)
    if len(devices) < 16:
        pytest.skip("needs 16 CPU devices")
    devices = devices[:16]
    mesh = Mesh(np.asarray(devices), ("d",))
    sharding = NamedSharding(mesh, P("d"))

    rng = np.random.default_rng(17)
    perm = rng.permutation(16)
    places = [
        (((int(c) >> 1) & 1, (int(c) >> 2) & 1, (int(c) >> 3) & 1), int(c) & 1)
        for c in perm
    ]
    ag_table = rc.peer_table(places, "all_gather")
    r, h = 256, 1024
    x_np = rng.standard_normal((16, r, h)).astype(jnp.bfloat16)
    ids_np = rng.integers(0, 256, (16, r, TOPK), dtype=np.int32)
    w_np = np.abs(rng.standard_normal((16, r, TOPK))).astype(jnp.bfloat16)

    for gather_fp8 in (False, True):

        def per_core(rank, xb, idsb, wb, fp8=gather_fp8):
            x = xb[0]
            raw = jnp.concatenate([idsb[0].astype(jnp.int32), _as_words(wb[0])], 1)
            gx, gr = moe_tp_decode._ep_rotated_gather(
                x, raw, rank, ag_table, "d", 16, fp8
            )
            return (
                gx[None],
                gr[None],
                gather_rows(x, "d")[None],
                gather_rows(raw, "d")[None],
            )

        args = [
            jax.device_put(jnp.asarray(a), sharding)
            for a in (np.arange(16, dtype=np.int32).reshape(16, 1), x_np, ids_np, w_np)
        ]
        fn = jax.jit(
            jax.shard_map(
                per_core,
                mesh=mesh,
                in_specs=(P("d"),) * 4,
                out_specs=P("d"),
                check_vma=False,
            )
        )
        pltpu.reset_tpu_interpret_mode_state()
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
            gx, gr, rx, rr = jax.tree.map(np.asarray, jax.block_until_ready(fn(*args)))
        assert not interpret_pallas_call.races.races_found
        assert np.array_equal(gr, rr)
        if not gather_fp8:
            assert np.array_equal(gx.view(np.uint16), rx.view(np.uint16))
        else:
            a, b = gx.astype(np.float32).reshape(-1), rx.astype(np.float32).reshape(-1)
            cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            assert cos > 0.999


@pytest.mark.multichip
def test_ep_rotated_gather_and_scatter_match_xla_on_8_devices():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.kernels.experimental import rotated_collectives as rc
    from vllm_torchtpu.kernels.experimental.fused_moe_prefill.fused_moe_prefill_kernel_v2 import (  # noqa: E501
        _as_words,
        gather_rows,
        rotated_scatter_rows,
        scatter_rows,
    )

    devices = sorted(jax.devices("cpu"), key=lambda d: d.id)
    if len(devices) != 8:
        pytest.skip("needs exactly 8 CPU devices")
    mesh = Mesh(np.asarray(devices), ("d",))
    sharding = NamedSharding(mesh, P("d"))

    rng = np.random.default_rng(23)
    perm = rng.permutation(8)
    places = [(((int(c) >> 1) & 1, (int(c) >> 2) & 1, 0), int(c) & 1) for c in perm]
    ag_table = rc.peer_table(places, "all_gather")
    rs_table = rc.peer_table(places, "reduce_scatter")
    # r = 512 -> 8 * 512 = 4096 tokens (2 combine chunks of 2048).
    r, h = 512, 1024
    x_np = rng.integers(-8, 9, (8, r, h)).astype(jnp.bfloat16)
    p_np = rng.integers(-8, 9, (8, 8 * r, h)).astype(jnp.bfloat16)
    ids_np = rng.integers(0, 256, (8, r, TOPK), dtype=np.int32)
    w_np = np.abs(rng.standard_normal((8, r, TOPK))).astype(jnp.bfloat16)

    for gather_fp8 in (False, True):

        def per_core(rank, xb, pb, idsb, wb, fp8=gather_fp8):
            x = xb[0]
            p = pb[0]
            raw = jnp.concatenate([idsb[0].astype(jnp.int32), _as_words(wb[0])], 1)
            gx, gr = moe_tp_decode._ep_rotated_gather(
                x, raw, rank, ag_table, "d", 8, fp8
            )
            sy = rotated_scatter_rows(p, rank, rs_table, "d")
            return (
                gx[None],
                gr[None],
                gather_rows(x, "d")[None],
                gather_rows(raw, "d")[None],
                sy[None],
                scatter_rows(p, "d")[None],
            )

        args = [
            jax.device_put(jnp.asarray(a), sharding)
            for a in (
                np.arange(8, dtype=np.int32).reshape(8, 1),
                x_np,
                p_np,
                ids_np,
                w_np,
            )
        ]
        fn = jax.jit(
            jax.shard_map(
                per_core,
                mesh=mesh,
                in_specs=(P("d"),) * 5,
                out_specs=P("d"),
                check_vma=False,
            )
        )
        pltpu.reset_tpu_interpret_mode_state()
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
            gx, gr, rx, rr, sy, ry = jax.tree.map(
                np.asarray, jax.block_until_ready(fn(*args))
            )
        assert not interpret_pallas_call.races.races_found
        assert np.array_equal(gr, rr)
        assert np.array_equal(sy.view(np.uint16), ry.view(np.uint16))
        if not gather_fp8:
            assert np.array_equal(gx.view(np.uint16), rx.view(np.uint16))
        else:
            a, b = gx.astype(np.float32).reshape(-1), rx.astype(np.float32).reshape(-1)
            cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            assert cos > 0.999
