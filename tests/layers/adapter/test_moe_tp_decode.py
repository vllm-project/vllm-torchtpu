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
"""Arming of moe_tp_decode on real MoE runners with tiny TP16 slices.

The op and the start-up self-test need the 16-device mesh, so a stub op stands
in for the first and the second is stubbed; the topology and the TP-group
gather are stand-ins too. Everything else is the real runner forward: the
gate, SharedExperts, VllmFp8MoEMethodTPU.apply_monolithic and the runner's
scale, add and all-reduce decisions.
"""

import math
from types import SimpleNamespace

import jax.numpy as jnp
import pytest
import torch
from vllm.model_executor.layers.fused_moe.runner import moe_runner as moe_runner_mod

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter import moe_tp_decode, token_padding
from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.layers.adapter.quantization import fp8 as fp8_mod
from vllm_torchtpu.layers.core import fused_moe_gmm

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
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(
            (torch.randn(E, H) / math.sqrt(H)).to(torch.bfloat16), requires_grad=False
        )

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight).float(), None


class _Harness:
    def __init__(self, kit):
        self.kit = kit  # tests/conftest.py fp8_moe_runner_kit: runner hooks + builders
        self.op_calls = []
        self.selftest_calls = 0
        self.selftest_failures = []
        self.logs = []

    @property
    def all_reduces(self):
        return self.kit.all_reduces

    def runner(
        self,
        name,
        *,
        scoring_func="sigmoid",
        shared=True,
        use_ep=False,
        skip_final_all_reduce=False,
    ):
        kit = self.kit
        mcfg = kit.moe_config(
            use_ep=use_ep,
            n_ranks=16,
            topk=TOPK,
            hidden=H,
            skip_final_all_reduce=skip_final_all_reduce,
        )
        qm = kit.fp8_method(mcfg)
        routed = kit.routed_experts(
            mcfg,
            qm,
            local_experts=E,
            global_experts=E,
            hidden=H,
            inter=INTER,
            scoring_func=scoring_func,
            use_grouped_topk=True,
            random_weights=True,
        )
        return kit.runner(
            name,
            mcfg,
            routed,
            gate=_Gate(),
            shared_experts=_SharedMLP() if shared else None,
            routed_scaling_factor=ROUTED_SCALE,
        )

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
def harness(monkeypatch, fp8_moe_runner_kit):
    torch.manual_seed(0)
    h = _Harness(fp8_moe_runner_kit)
    # Set the module dict entry, not the environment: undo then deletes it (or
    # restores an earlier test's leftover), so envs.__getattr__ is not shadowed.
    monkeypatch.setitem(vars(envs), "TPU_MOE_SKIP_PADDED_TOKENS", True)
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
    monkeypatch.setattr(moe_tp_decode, "_get_op", lambda mesh, statics: h.op)

    def selftest(topo, buckets, device):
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
    _, scores, bias, pad_mask, w13, *_, rank = harness.op_calls[0]
    logits = target[0].gate(x)[0]
    assert torch.equal(scores, logits.sigmoid())
    assert torch.equal(bias, target[0].routed_experts.e_score_correction_bias)
    assert pad_mask is token_padding._padding_state.local_padding_mask
    assert 16 - int(pad_mask[:16].sum()) == 11
    assert w13 is target[0].routed_experts.w13_weight
    assert rank.tolist() == [[0]]

    assert not _armed(sibling) and sibling.routed_scaling_factor == ROUTED_SCALE
    sibling_shared = sibling.shared_experts._layer
    calls = sibling_shared.calls
    assert torch.equal(sibling(hidden_states=x, router_logits=x), sibling_before)
    assert sibling_shared.calls == calls + 1 and harness.all_reduces == 2
    assert "armed 2/3 target and 1/1 drafter" in harness.logs[-1]
    assert "kernel token counts [16, 32, 64]" in harness.logs[-1]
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
        ({"use_ep": True}, "needs TP MoE over 16 ranks"),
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


@pytest.mark.parametrize("activation", ["silu_bf16", "swiglustep:4.0"])
def test_refuses_unsupported_activation(harness, activation):
    """The kernel fuses float32 SiLU, so a "silu_bf16" layer keeps gmm_v2."""
    model = harness.model({})
    model.layers[0].routed_experts.quant_method._tpu_activation_str = activation
    assert moe_tp_decode.arm(model) == 0
    assert not _armed(model.layers[0])
    assert f"activation {activation!r} is not silu" in harness.logs[-1]


@pytest.mark.parametrize("dtype", [torch.float4_e2m1fn_x2, torch.int8])
def test_refuses_non_fp8_routed_experts(harness, dtype):
    """MOE_REQUANTIZE_WEIGHT_DTYPE=fp4 or int8 leaves the FP8 method holding
    fp4 or int8 experts, which the FP8-only kernel cannot read."""
    model = harness.model({})
    routed = model.layers[0].routed_experts
    e, h, two_i = routed.w13_weight.shape
    # float4_e2m1fn_x2 packs two values per element along the last axis.
    n = two_i // 2 if dtype == torch.float4_e2m1fn_x2 else two_i
    routed.w13_weight = torch.nn.Parameter(
        torch.empty((e, h, n), dtype=dtype), requires_grad=False
    )
    assert moe_tp_decode.arm(model) == 0
    assert not _armed(model.layers[0])
    assert "not FP8" in harness.logs[-1]


def test_refuses_topk_weights_float32(harness):
    """The kernel's routing rounds the top-k weights to bfloat16, so a layer
    under tpu_moe_topk_weights_float32 keeps gmm_v2's float32 combine."""
    model = harness.model({})
    model.layers[0].routed_experts.quant_method._tpu_topk_weights_float32 = True
    assert moe_tp_decode.arm(model) == 0
    assert not _armed(model.layers[0])
    assert "tpu_moe_topk_weights_float32 is set" in harness.logs[-1]


def test_refuses_without_the_padding_mask(harness, monkeypatch):
    monkeypatch.setitem(vars(envs), "TPU_MOE_SKIP_PADDED_TOKENS", False)
    model = harness.model({})
    assert moe_tp_decode.arm(model) == 0
    assert "TPU_MOE_SKIP_PADDED_TOKENS" in harness.logs[-1]


def test_refuses_when_the_moe_path_owns_its_collectives(harness, monkeypatch):
    monkeypatch.setitem(vars(envs), "TPU_MOE_FP8_ALL_GATHER", True)
    model = harness.model({})
    assert moe_tp_decode.arm(model) == 0
    assert "owns its collectives" in harness.logs[-1]


def test_stands_down_when_fused_moe_decode_is_on(harness, monkeypatch):
    monkeypatch.setitem(vars(envs), "FUSED_MOE_DECODE_KERNEL", True)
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


@pytest.mark.parametrize("stream,tuned", [(True, False), (False, True), (True, True)])
def test_arming_reads_the_gmm_schedule_into_the_op_statics(
    harness, monkeypatch, stream, tuned
):
    """The op's usual TP path runs the grouped matmul schedule the GMM custom
    op takes, so arming reads the schedule set at load into the op's statics,
    which key the op and enter the ranks' arming signature: the same model
    armed twice under the default schedule gives one signature, and armed
    under another schedule a different one, so ranks that disagree on the
    schedule refuse to arm (test_ranks_must_agree)."""
    monkeypatch.setattr(
        fused_moe_gmm, "_GMM_FP8_MOE_SCHEDULE", fused_moe_gmm.GmmFp8MoeSchedule()
    )
    statics, sigs = [], []
    monkeypatch.setattr(
        moe_tp_decode, "_get_op", lambda mesh, st: statics.append(st) or harness.op
    )

    def gather(obj):
        if "sig" in obj:
            sigs.append(obj["sig"])
        return [obj]

    monkeypatch.setattr(moe_tp_decode, "_gather", gather)
    assert moe_tp_decode.arm(harness.model({})) == 1
    assert moe_tp_decode.arm(harness.model({})) == 1
    fused_moe_gmm.set_gmm_fp8_moe_schedule(rhs_stream=stream, tuned_fp8_moe=tuned)
    assert moe_tp_decode.arm(harness.model({})) == 1
    assert [st.gmm_schedule for st in statics] == [
        (False, False),
        (False, False),
        (stream, tuned),
    ]
    assert len(sigs) == 3 and sigs[0] == sigs[1] != sigs[2]


@pytest.mark.parametrize("stream,tuned", [(True, False), (False, True), (True, True)])
def test_the_usual_tp_path_runs_the_gmm_schedule_of_its_statics(
    monkeypatch, stream, tuned
):
    """At the token counts the kernel does not take, the op's partial runs
    fused_moe_func with its statics' grouped matmul schedule, each part in its
    own keyword."""
    seen = []

    def gmm(x, *args, gmm_rhs_stream, gmm_tuned_fp8_moe, **kwargs):
        seen.append((gmm_rhs_stream, gmm_tuned_fp8_moe))
        return x

    monkeypatch.setattr(moe_tp_decode, "fused_moe_func", gmm)
    monkeypatch.setattr(moe_tp_decode, "xla_quantized_matmul", lambda a, w, s: a @ w)
    monkeypatch.setattr(
        moe_tp_decode,
        "router_select",
        lambda scores, k: (None, jnp.argsort(-scores, axis=-1)[:, :k]),
    )
    statics = moe_tp_decode._OpStatics(
        topk=2,
        routed_scale=1.0,
        activation="silu",
        use_sparse_core=False,
        onehot_threshold=0,
        gmm_schedule=fused_moe_gmm.GmmFp8MoeSchedule(stream, tuned),
    )
    w = jnp.zeros((1, 1), jnp.float32)
    moe_tp_decode._tp_chain(
        jnp.ones((4, 8), jnp.bfloat16),
        jnp.ones((4, 4), jnp.float32),
        jnp.zeros(4, jnp.float32),
        jnp.zeros(4, bool),
        w,
        w,
        w,
        w,
        jnp.ones((8, 4), jnp.bfloat16),
        None,
        jnp.ones((2, 8), jnp.bfloat16),
        None,
        statics,
    )
    assert seen == [(stream, tuned)]
