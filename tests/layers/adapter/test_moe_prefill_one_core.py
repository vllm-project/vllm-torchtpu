# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the one-core MoE prefill bridge (FUSED_MOE_PREFILL_NVFP4_ONE_CORE).

The kernel itself is tested in tests/kernels/test_fused_moe_prefill_nvfp4_one_core.py
(its body is replayed eagerly there; Pallas interpret mode cannot run it, and the
GMM path's kernels do not run on CPU). Here the two branches of the op's body are
stubbed, which is enough to pin what the bridge decides:

  - admission: a layer holding every routed expert as unpacked FP4 (TP1, or TP2
    under EP size 1 as TPU_MOE_EP_TP_SIZE leaves it) is armed, and each condition
    alone refuses it, by name;
  - the body's branch by static token count, at the default and other
    FUSED_MOE_PREFILL_NVFP4_ONE_CORE_MIN_TOKENS, and the exact arguments each
    branch gets (the kernel with its defaults, so ``routed_scale`` 1.0; the GMM
    path with ``fused_moe_gmm``'s own statics);
  - the op-shape trace record;
  - ``apply_monolithic``: the flag off leaves the GMM call as it is; the flag on
    sends an armed layer to the op.
"""

import collections
import functools
import gc
import inspect
import re
import weakref
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from torch import nn

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter import fused_moe as fused_moe_mod
from vllm_torchtpu.layers.adapter import moe_prefill_one_core as mod
from vllm_torchtpu.layers.adapter.quantization import fp8 as fp8_mod

FP4_X2 = getattr(torch, "float4_e2m1fn_x2", None)
needs_fp4 = pytest.mark.skipif(FP4_X2 is None, reason="torch has no float4_e2m1fn_x2")

# GLM-5.2-like routed experts at TP1, small enough to allocate: 4 experts.
E, H, INTER, TOPK = 4, 6144, 2048, 8


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    """Each test starts with no ops, no admission tally and no traced shapes."""
    monkeypatch.setattr(mod, "_OPS", {})
    monkeypatch.setattr(
        mod,
        "_admission",
        {"armed": 0, "seen": 0, "refused": collections.Counter(), "logged": None},
    )
    monkeypatch.setattr(mod, "_traced_tokens", set())
    monkeypatch.setattr(mod, "_trace_count", 0)
    for name in (
        "FUSED_MOE_PREFILL_NVFP4_ONE_CORE",
        "FUSED_MOE_PREFILL_NVFP4_ONE_CORE_MIN_TOKENS",
        "TPU_MOE_COLLECTION_CHUNK_SIZE",
        "TPU_MOE_FP8_ALL_GATHER",
        "TPU_MOE_SKIP_PADDED_TOKENS",
        "USE_MOE_TP_DECODE_NVFP4_KERNEL",
    ):
        monkeypatch.delenv(name, raising=False)


def _layer(**over):
    """A routed-experts layer as J6p's load leaves it at TP1: unpacked K-major
    FP4 experts ([E, H, 2I] / [E, I, H] as float4_e2m1fn_x2 pairs) and 4D float32
    block-512 scales."""
    pc = SimpleNamespace(use_ep=False, ep_size=1, tp_size=1, pcp_size=1, sp_size=1)
    layer = SimpleNamespace(
        moe_config=SimpleNamespace(moe_parallel_config=pc, experts_per_token=TOPK),
        w13_weight=torch.empty((E, H, INTER), dtype=FP4_X2),
        w2_weight=torch.empty((E, INTER, H // 2), dtype=FP4_X2),
        w13_weight_scale_inv=torch.empty(
            (E, H // 512, 1, 2 * INTER), dtype=torch.float32
        ),
        w2_weight_scale_inv=torch.empty((E, INTER // 512, 1, H), dtype=torch.float32),
        _experts_start=None,
    )
    for k, v in over.items():
        if k in ("use_ep", "ep_size", "tp_size", "pcp_size", "sp_size"):
            setattr(pc, k, v)
        else:
            setattr(layer, k, v)
    return layer


class _KernelStub:
    """The kernel package as the bridge sees it: records calls, returns tags."""

    def __init__(self, reason=None, raises=None):
        self.reason, self.raises = reason, raises
        self.admission_args = None
        self.calls = []

    def fused_moe_prefill_nvfp4_one_core_unsupported_reason(self, *args, **kwargs):
        self.admission_args = (args, kwargs)
        if self.raises is not None:
            raise self.raises
        return self.reason

    def fused_moe_prefill_nvfp4_one_core(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return ("one_core", args[0].shape[0])


@pytest.fixture
def kernel(monkeypatch):
    stub = _KernelStub()
    monkeypatch.setattr(mod, "_prefill_kernel", lambda: stub)
    return stub


@pytest.fixture
def gmm(monkeypatch):
    calls = []

    def fake_fused_moe_func(*args, **kwargs):
        calls.append((args, kwargs))
        return ("gmm", args[0].shape[0])

    monkeypatch.setattr(mod, "fused_moe_func", fake_fused_moe_func)
    return calls


@pytest.fixture
def captured_jax_op(monkeypatch):
    """pallas.jax_op as a recorder, so the op's body can be called on CPU."""
    built = []

    class _Op:
        def __init__(self, name, fn):
            self.name, self.fn, self.fake = name, fn, None
            built.append(self)

        def register_fake(self, fake):
            self.fake = fake

        def __call__(self, *args):
            return self.fn(*args)

    monkeypatch.setattr(mod.pallas, "jax_op", _Op)
    monkeypatch.setattr(fused_moe_mod.pallas, "jax_op", _Op)
    return built


# ==============================================================================
# Admission
# ==============================================================================


@needs_fp4
def test_admits_tp1_unpacked_fp4_layer_and_probes_the_kernel(kernel, captured_jax_op):
    qm = SimpleNamespace(_use_adaptive_fused_moe=False)
    layer = _layer()
    assert mod.arm_moe_prefill_one_core(qm, layer, activation="silu")
    assert mod.moe_prefill_one_core_supported(qm)
    assert mod._admission["armed"] == 1 and mod._admission["seen"] == 1
    args, kwargs = kernel.admission_args
    assert kwargs == {}
    shapes = [(tuple(a.shape), a.dtype) for a in args]
    assert shapes == [
        ((mod._ADMISSION_PROBE_TOKENS, H), jnp.bfloat16),
        ((E, H, 2 * INTER), jnp.float4_e2m1fn),
        ((E, INTER, H), jnp.float4_e2m1fn),
        ((E, H // 512, 1, 2 * INTER), jnp.float32),
        ((E, INTER // 512, 1, H), jnp.float32),
        ((mod._ADMISSION_PROBE_TOKENS, TOPK), jnp.bfloat16),
        ((mod._ADMISSION_PROBE_TOKENS, TOPK), jnp.int32),
    ]
    # One op per distinct statics, shared by the stage's layers.
    qm2 = SimpleNamespace(_use_adaptive_fused_moe=False)
    assert mod.arm_moe_prefill_one_core(qm2, _layer(), activation="silu")
    assert getattr(qm, mod._OP_ATTR) is getattr(qm2, mod._OP_ATTR)
    assert len(captured_jax_op) == 1
    assert captured_jax_op[0].name.startswith("pallas::fused_moe_prefill_one_core_")
    hidden = torch.empty((3, 16), dtype=torch.bfloat16)
    assert captured_jax_op[0].fake(hidden).shape == hidden.shape


@needs_fp4
@pytest.mark.parametrize(
    "over,use_ep",
    [({"tp_size": 2}, False), ({"tp_size": 2, "use_ep": True, "ep_size": 1}, True)],
    ids=["tp2", "ep1xtp2"],
)
def test_admits_a_tp_slice_of_every_expert(kernel, captured_jax_op, over, use_ep):
    """Under TP each rank holds an I-slice of all experts (flat TP, or EP size 1
    from TPU_MOE_EP_TP_SIZE over the whole TP group): the op returns the rank's
    partial, which the runner all-reduces as it does fused_moe_gmm's, and the
    GMM buckets keep fused_moe_gmm's use_ep."""
    qm = SimpleNamespace(_use_adaptive_fused_moe=False)
    assert mod.arm_moe_prefill_one_core(qm, _layer(**over), activation="silu")
    _, statics = getattr(qm, mod._STATICS_ATTR)
    assert statics == mod._gmm_statics(topk=TOPK, activation="silu", use_ep=use_ep)


def _refusal_cases():
    fp8 = torch.float8_e4m3fn
    return [
        ("adaptive", {}, {"_use_adaptive_fused_moe": True}, "adaptive fused MoE"),
        ("ep2", {"use_ep": True, "ep_size": 2}, {}, "needs every routed expert"),
        ("pcp", {"pcp_size": 2}, {}, "needs no PCP / SP"),
        ("sp", {"sp_size": 2}, {}, "needs no PCP / SP"),
        ("bias", {"w13_bias": torch.zeros(1)}, {}, "routed expert biases"),
        (
            "fp8_experts",
            {"w13_weight": torch.empty((E, H, 2 * INTER), dtype=fp8)},
            {},
            "not unpacked K-major FP4",
        ),
        (
            "packed_uint8",
            {"w2_weight": torch.empty((E, INTER, H // 2), dtype=torch.uint8)},
            {},
            "not unpacked K-major FP4",
        ),
        ("no_scale", {"w2_weight_scale_inv": None}, {}, "missing w13_weight_scale_inv"),
        (
            "bf16_scale",
            {
                "w13_weight_scale_inv": torch.empty(
                    (E, 12, 1, 2 * INTER), dtype=torch.bfloat16
                )
            },
            {},
            "not float32",
        ),
        (
            "3d_scale",
            {"w2_weight_scale_inv": torch.empty((E, 4, H), dtype=torch.float32)},
            {},
            "not 4D",
        ),
    ]


@needs_fp4
@pytest.mark.parametrize("case", _refusal_cases(), ids=lambda c: c[0])
def test_each_condition_alone_refuses_by_name(kernel, captured_jax_op, case):
    _, layer_over, qm_over, reason = case
    qm = SimpleNamespace(**{"_use_adaptive_fused_moe": False, **qm_over})
    assert not mod.arm_moe_prefill_one_core(qm, _layer(**layer_over), activation="silu")
    assert not mod.moe_prefill_one_core_supported(qm)
    (got,) = mod._admission["refused"]
    assert reason in got
    assert mod._admission["armed"] == 0 and not captured_jax_op


@needs_fp4
@pytest.mark.parametrize(
    "env", [{"TPU_MOE_COLLECTION_CHUNK_SIZE": "256"}, {"TPU_MOE_FP8_ALL_GATHER": "1"}]
)
def test_refuses_when_the_moe_path_owns_its_collectives(
    kernel, captured_jax_op, monkeypatch, env
):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    qm = SimpleNamespace(_use_adaptive_fused_moe=False)
    assert mod.admission_refusal(qm, _layer(), activation="silu") == (
        "the MoE path owns its collectives"
    )


@needs_fp4
def test_refuses_other_activations_and_kernel_refusals(kernel):
    qm = SimpleNamespace(_use_adaptive_fused_moe=False)
    assert "activation 'swigluoai'" in mod.admission_refusal(
        qm, _layer(), activation="swigluoai"
    )
    kernel.reason = "needs a single-core TPU with native FP8 x FP8 matmul (TPU v7x+)"
    assert mod.admission_refusal(qm, _layer(), activation="silu") == kernel.reason
    kernel.reason, kernel.raises = None, ValueError("no TPU here")
    assert mod.admission_refusal(qm, _layer(), activation="silu") == (
        "kernel admission raised ValueError: no TPU here"
    )


# ==============================================================================
# The op's body: branch by static token count
# ==============================================================================


def _operands(tokens: int):
    x = jnp.zeros((tokens, 8), jnp.bfloat16)
    tw = jnp.zeros((tokens, TOPK), jnp.bfloat16)
    ids = jnp.zeros((tokens, TOPK), jnp.int32)
    w1, w2, s1, s2 = (jnp.zeros((1,), jnp.float32) for _ in range(4))
    es = jnp.zeros((), jnp.int32)
    return x, w1, w2, s1, s2, tw, ids, es


@pytest.mark.parametrize(
    "min_tokens,one_core_buckets",
    [
        (None, {2048, 4096}),  # default 2048: T > 1024
        ("1024", {1024, 2048, 4096}),
        ("4096", {4096}),
        ("0", {512, 1024, 2048, 4096}),
        ("8192", set()),
    ],
)
def test_body_branches_on_the_bucket(
    kernel, gmm, monkeypatch, min_tokens, one_core_buckets
):
    if min_tokens is not None:
        monkeypatch.setenv("FUSED_MOE_PREFILL_NVFP4_ONE_CORE_MIN_TOKENS", min_tokens)
    edge = envs.bucket_gate_edge(envs.FUSED_MOE_PREFILL_NVFP4_ONE_CORE_MIN_TOKENS)
    statics = mod._gmm_statics(topk=TOPK, activation="silu")
    body = functools.partial(mod._op_body, gate_edge=edge, **statics)
    for tokens in (512, 1024, 2048, 4096):
        ops = _operands(tokens)
        out = body(*ops)
        if tokens in one_core_buckets:
            assert out == ("one_core", tokens)
            args, kwargs = kernel.calls[-1]
            # The kernel's defaults (ONE_CORE_NVFP4, routed_scale 1.0): the
            # runner applies the routed scaling factor to the output.
            assert kwargs == {}
            assert len(args) == 7
            assert all(a is b for a, b in zip(args, ops[:7]))
        else:
            assert out == ("gmm", tokens)
            args, kwargs = gmm[-1]
            x, w1, w2, s1, s2, tw, ids, es = ops
            assert args[5] is None and args[6] is None
            assert all(a is b for a, b in zip(args, (x, w1, w2, s1, s2)))
            assert args[7] is tw and args[8] is ids and args[9] is es
            assert kwargs == statics
    assert len(kernel.calls) == len(one_core_buckets)
    assert len(gmm) == 4 - len(one_core_buckets)


def test_gmm_branch_uses_fused_moe_gmms_own_statics(captured_jax_op, monkeypatch):
    """Buckets at or below the gate run what fused_moe_gmm runs: the same
    function with the same statics, for the settings J6p serves and others."""
    for skip, sortfree, sparse, use_ep in (
        (True, "1", False, False),
        (False, "0", True, False),
        (True, "1", True, True),
    ):
        monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "1" if skip else "0")
        monkeypatch.setenv("TPU_MOE_ONEHOT_SORTFREE", sortfree)
        monkeypatch.setenv("USE_MOE_SPARSE_CORE", "1" if sparse else "0")
        monkeypatch.setattr(fused_moe_mod, "_fused_moe_kernel_cache", {})
        fused_moe_mod._get_fused_moe_custom_op(
            topk=TOPK, activation="silu", use_ep=use_ep, rhs_quant_dtype=None
        )
        served = captured_jax_op[-1].fn
        assert isinstance(served, functools.partial)
        assert served.func is mod.fused_moe_func
        assert served.keywords == mod._gmm_statics(
            topk=TOPK, activation="silu", use_ep=use_ep
        )


def test_trace_record_counts_new_op_shapes(kernel, gmm):
    statics = mod._gmm_statics(topk=TOPK, activation="silu")
    body = functools.partial(mod._op_body, gate_edge=1024, **statics)
    for tokens in (512, 1024, 2048, 4096):
        body(*_operands(tokens))
    assert mod._traced_tokens == {512, 1024, 2048, 4096}
    assert mod._trace_count == 4
    # Same shapes again (new values): no new op shape.
    for tokens in (512, 1024, 2048, 4096):
        body(*_operands(tokens))
    assert mod._traced_tokens == {512, 1024, 2048, 4096}
    assert mod._trace_count == 8


@needs_fp4
def test_forward_calls_the_op_with_the_gmm_operands(kernel, captured_jax_op):
    qm = SimpleNamespace(_use_adaptive_fused_moe=False)
    layer = _layer()
    assert mod.arm_moe_prefill_one_core(qm, layer, activation="silu")
    seen = []
    op = getattr(qm, mod._OP_ATTR)
    op.fn = lambda *args: seen.append(args) or "out"
    x = torch.zeros((4, H), dtype=torch.bfloat16)
    tw = torch.zeros((4, TOPK), dtype=torch.bfloat16)
    ids = torch.zeros((4, TOPK), dtype=torch.int32)
    assert mod.moe_prefill_one_core(qm, layer, x, tw, ids) == "out"
    (args,) = seen
    assert args[0] is x and args[5] is tw and args[6] is ids
    assert args[1] is layer.w13_weight and args[2] is layer.w2_weight
    assert (
        args[3] is layer.w13_weight_scale_inv and args[4] is layer.w2_weight_scale_inv
    )
    assert args[7].dtype == torch.int32 and args[7].dim() == 0


# ==============================================================================
# TPU_FUSED_ADD_RMSNORM_QUANT_MOE: rows quantized by the paired norm
# ==============================================================================


def test_prequant_body_gives_the_kernel_the_norms_rows(kernel, gmm):
    """Above the gate the kernel gets the norm's (x_q, x_scale) and quantizes
    nothing itself; at or below it the GMM path runs on x, as the plain op."""
    statics = mod._gmm_statics(topk=TOPK, activation="silu")
    body = functools.partial(mod._op_body_prequant, gate_edge=1024, **statics)
    for tokens in (512, 1024, 2048, 4096):
        x, w1, w2, s1, s2, tw, ids, es = _operands(tokens)
        x_q = jnp.zeros((tokens, 8), jnp.float8_e4m3fn)
        x_scale = jnp.zeros((tokens,), jnp.float32)
        out = body(x, x_q, x_scale, w1, w2, s1, s2, tw, ids, es)
        if tokens > 1024:
            assert out == ("one_core", tokens)
            args, kwargs = kernel.calls[-1]
            assert all(a is b for a, b in zip(args, (x, w1, w2, s1, s2, tw, ids)))
            assert kwargs.keys() == {"x_q", "x_scale"}
            assert kwargs["x_q"] is x_q and kwargs["x_scale"] is x_scale
        else:
            assert out == ("gmm", tokens)
            args, kwargs = gmm[-1]
            assert args[0] is x and args[9] is es and kwargs == statics
    assert len(kernel.calls) == 2 and len(gmm) == 2


@needs_fp4
@pytest.mark.parametrize(
    "attr", ["_moe_tp_decode_nvfp4_op", "_moe_tp_decode_op"], ids=["nvfp4", "fp8"]
)
def test_no_norm_pairing_when_a_tp_decode_op_takes_the_layer(
    kernel, captured_jax_op, attr
):
    """A TP layer the one-core op admits may also be armed by moe_tp_decode(_nvfp4),
    which apply_monolithic dispatches first: the norm must not hand the one-core
    op rows that the other op would receive."""
    qm = SimpleNamespace(_use_adaptive_fused_moe=False)
    layer = _layer(quant_method=qm, tp_size=2)
    assert mod.arm_moe_prefill_one_core(qm, layer, activation="silu")
    setattr(qm, attr, object())
    assert mod.arm_prequant_op(layer) is None
    assert getattr(qm, mod._OP_PREQUANT_ATTR, None) is None


@needs_fp4
def test_forward_takes_and_clears_the_norms_slot(kernel, captured_jax_op):
    from vllm_torchtpu.layers.adapter.linear_common import PrequantSlot
    from vllm_torchtpu.layers.adapter.moe_tp_decode import PREQUANT_MOE_ATTR

    qm = SimpleNamespace(_use_adaptive_fused_moe=False)
    layer = _layer(quant_method=qm)
    assert mod.arm_prequant_op(layer) is None  # not armed: nothing to pair
    assert mod.arm_moe_prefill_one_core(qm, layer, activation="silu")
    assert mod.arm_prequant_op(layer) == envs.bucket_gate_edge(
        envs.FUSED_MOE_PREFILL_NVFP4_ONE_CORE_MIN_TOKENS
    )
    seen = []
    getattr(qm, mod._OP_ATTR).fn = lambda *args: seen.append(("plain", args)) or "a"
    getattr(qm, mod._OP_PREQUANT_ATTR).fn = lambda *args: (
        seen.append(("prequant", args)) or "b"
    )
    slot = PrequantSlot()
    setattr(layer, PREQUANT_MOE_ATTR, slot)
    x = torch.zeros((4, H), dtype=torch.bfloat16)
    tw = torch.zeros((4, TOPK), dtype=torch.bfloat16)
    ids = torch.zeros((4, TOPK), dtype=torch.int32)
    rows = (torch.zeros((4, H // 128, 128)), torch.zeros((4,)))
    slot.value = rows
    assert mod.moe_prefill_one_core(qm, layer, x, tw, ids) == "b"
    assert slot.value is None
    kind, args = seen[-1]
    assert kind == "prequant" and args[0] is x
    assert args[1] is rows[0] and args[2] is rows[1]
    assert args[3] is layer.w13_weight and args[8] is ids
    # An empty slot (a bucket the norm did not fill) takes the plain op.
    assert mod.moe_prefill_one_core(qm, layer, x, tw, ids) == "a"
    assert seen[-1][0] == "plain"


# ==============================================================================
# apply_monolithic
# ==============================================================================


@pytest.fixture
def monolithic(monkeypatch):
    """apply_monolithic on a stub method and layer, routing and both exits
    stubbed: returns (run, calls)."""
    calls = []
    tw = torch.full((4, TOPK), 0.125, dtype=torch.bfloat16)
    ids = torch.zeros((4, TOPK), dtype=torch.int32)
    monkeypatch.setattr(
        fp8_mod.moe_routing, "route", lambda layer, x, logits: (tw, ids)
    )
    monkeypatch.setattr(
        fp8_mod, "fused_moe_gmm", lambda **kw: calls.append(("gmm", kw)) or "gmm"
    )
    monkeypatch.setattr(
        mod,
        "moe_prefill_one_core",
        lambda qm, layer, x, w, i: calls.append(("one_core", (qm, layer, x, w, i)))
        or "one_core",
    )

    def run(armed: bool):
        qm = SimpleNamespace(
            _tpu_activation_str="silu",
            _use_adaptive_fused_moe=False,
            _rhs_quant_dtype=None,  # the class default
        )
        setattr(qm, mod._OP_ATTR, object() if armed else None)
        layer = SimpleNamespace(
            w13_weight="w13",
            w2_weight="w2",
            w13_weight_scale_inv="s13",
            w2_weight_scale_inv="s2",
            _experts_start=None,
            moe_config=SimpleNamespace(experts_per_token=TOPK),
        )
        x = torch.zeros((4, 16), dtype=torch.bfloat16)
        out = fp8_mod.VllmFp8MoEMethodTPU.apply_monolithic(qm, layer, x, None)
        return out, qm, layer, x, tw, ids

    return run, calls


@pytest.mark.parametrize("armed", [False, True])
def test_flag_off_keeps_the_gmm_call(monolithic, armed):
    run, calls = monolithic
    out, *_ = run(armed)
    assert out == "gmm" and [c[0] for c in calls] == ["gmm"]
    kw = calls[0][1]
    assert kw["w1"] == "w13" and kw["w1_scale"] == "s13" and kw["topk"] == TOPK


def test_flag_on_sends_an_armed_layer_to_the_op(monolithic, monkeypatch):
    monkeypatch.setenv("FUSED_MOE_PREFILL_NVFP4_ONE_CORE", "1")
    run, calls = monolithic
    out, qm, layer, x, tw, ids = run(True)
    assert out == "one_core" and [c[0] for c in calls] == ["one_core"]
    got = calls[0][1]
    assert got[0] is qm and got[1] is layer and got[2] is x
    assert got[3] is tw and got[4] is ids
    calls.clear()
    out, *_ = run(False)
    assert out == "gmm" and [c[0] for c in calls] == ["gmm"]


def _fake_logger(monkeypatch):
    lines = []
    monkeypatch.setattr(
        mod,
        "logger",
        SimpleNamespace(
            info=lambda *a: lines.append(("info", a)),
            warning=lambda *a: lines.append(("warning", a)),
        ),
    )
    return lines


def test_admission_tally_is_logged_from_the_op_body_once_per_change(monkeypatch):
    """The tally is logged where the op's body is traced (by JAX, when the op
    is lowered), not on the forward path that Dynamo traces."""
    lines = _fake_logger(monkeypatch)
    mod._admission.update(armed=10, seen=10)
    assert mod.moe_prefill_one_core_supported(SimpleNamespace()) is False
    assert lines == []  # the forward-path check logs nothing
    mod._note_trace(2048, 1024)
    mod._note_trace(2048, 1024)
    tally = [a for _, a in lines if "armed" in a[0]]
    assert [lvl for lvl, a in lines if "armed" in a[0]] == ["info"]
    assert tally[0][1:4] == (10, 10, 1024) and tally[0][4] == "none"
    assert sum("new op shape" in a[0] for _, a in lines) == 1
    mod._admission.update(armed=11, seen=11)  # a drafter loaded later
    mod._note_trace(2048, 1024)
    tally = [a for _, a in lines if "armed" in a[0]]
    assert len(tally) == 2 and tally[-1][1:3] == (11, 11)


@needs_fp4
def test_a_refusal_is_logged_at_load(kernel, monkeypatch):
    lines = _fake_logger(monkeypatch)
    assert not mod.arm_moe_prefill_one_core(
        SimpleNamespace(_use_adaptive_fused_moe=False),
        _layer(use_ep=True, ep_size=2),
        activation="silu",
    )
    ((level, args),) = lines
    assert level == "warning" and args[1:3] == (1, 0)
    assert args[3].startswith("needs every routed expert")


def test_body_runs_under_jit_with_a_static_branch(kernel, gmm):
    """The branch is on the static shape, so it holds when the body is traced."""
    kernel.fused_moe_prefill_nvfp4_one_core = lambda x, *a: x + 1
    statics = mod._gmm_statics(topk=TOPK, activation="silu")
    body = functools.partial(mod._op_body, gate_edge=1024, **statics)
    out = jax.jit(body)(*_operands(2048))
    assert np.asarray(out, np.float32).min() == 1.0
    assert 2048 in mod._traced_tokens


# ==============================================================================
# The changed call site under Dynamo: fullgraph, dynamic token count
# ==============================================================================


class _GraphCaptured(Exception):
    """Raised by the recording backend once Dynamo has handed it the graph, so
    nothing is executed on CPU."""


@needs_fp4
@pytest.mark.parametrize("flag", ["1", "0"])
def test_flag_on_call_site_traces_in_one_graph_with_a_dynamic_token_count(
    kernel, monkeypatch, flag
):
    """``apply_monolithic`` compiled as vLLM compiles the model
    (``fullgraph=True``, token count marked dynamic), with the layer as J6p's
    load leaves it at TP1 (``_experts_start`` None).

    - Flag on, armed layer, its op the real ``pallas.jax_op`` with its fake:
      Dynamo must trace the call site in one graph that calls the one-core op,
      with nothing pinning the token count. The first trace of a stage is the
      case that matters, so the admission tally starts unlogged.
    - Flag off, nothing armed (as load leaves it): the same, through the GMM
      op that load prebuilds.

    Routing is stubbed with a traceable stand-in; the backend stops before
    anything runs."""
    monkeypatch.setenv("FUSED_MOE_PREFILL_NVFP4_ONE_CORE", flag)
    monkeypatch.setenv("USE_MOE_TP_DECODE_NVFP4_KERNEL", "1")  # J6p's value
    monkeypatch.setattr(fused_moe_mod, "_fused_moe_kernel_cache", {})
    monkeypatch.setattr(
        fp8_mod.moe_routing,
        "route",
        lambda layer, x, logits: (
            torch.softmax(logits.float(), dim=-1)[:, :TOPK].to(torch.bfloat16),
            torch.topk(logits.float(), TOPK, dim=-1).indices.to(torch.int32),
        ),
    )
    qm = SimpleNamespace(
        _tpu_activation_str="silu",
        _use_adaptive_fused_moe=False,
        _rhs_quant_dtype=None,  # the class default
    )
    layer = _layer()
    fused_moe_mod.prebuild_fused_moe_kernel(
        topk=TOPK, activation="silu", use_ep=False, rhs_quant_dtype=None
    )
    if flag == "1":
        assert mod.arm_moe_prefill_one_core(qm, layer, activation="silu")
        assert mod._admission["logged"] is None

    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        raise _GraphCaptured

    def forward(x, logits):
        return fp8_mod.VllmFp8MoEMethodTPU.apply_monolithic(qm, layer, x, logits)

    torch._dynamo.reset()
    compiled = torch.compile(forward, backend=backend, fullgraph=True, dynamic=True)
    x = torch.zeros((2048, H), dtype=torch.bfloat16)
    logits = torch.zeros((2048, 16), dtype=torch.float32)
    torch._dynamo.mark_dynamic(x, 0)
    torch._dynamo.mark_dynamic(logits, 0)
    with pytest.raises(Exception) as excinfo:
        compiled(x, logits)
    assert len(graphs) == 1, f"not one graph: {excinfo.value!r}"
    targets = {
        name: [
            node
            for node in graphs[0].graph.nodes
            if node.op == "call_function" and name in str(node.target)
        ]
        for name in ("fused_moe_prefill_one_core", "fused_moe_kernel_")
    }
    used = "fused_moe_prefill_one_core" if flag == "1" else "fused_moe_kernel_"
    other = "fused_moe_kernel_" if flag == "1" else "fused_moe_prefill_one_core"
    assert len(targets[used]) == 1 and not targets[other]
    out = targets[used][0].meta["example_value"]
    assert isinstance(out.shape[0], torch.SymInt)
    assert tuple(out.shape[1:]) == (H,) and out.dtype == torch.bfloat16


# ==============================================================================
# The armed op's export, the step torch_tpu runs on the device
# ==============================================================================


def _served_meta_operands(tokens: int):
    """The op's operands at GLM-5.2's TP1 shapes (256 routed experts), as meta
    tensors: the export reads only shapes and dtypes."""
    experts = 256

    def meta(shape, dtype):
        return torch.empty(shape, dtype=dtype, device="meta")

    return (
        meta((tokens, H), torch.bfloat16),
        meta((experts, H, INTER), FP4_X2),
        meta((experts, INTER, H // 2), FP4_X2),
        meta((experts, H // 512, 1, 2 * INTER), torch.float32),
        meta((experts, INTER // 512, 1, H), torch.float32),
        meta((tokens, TOPK), torch.bfloat16),
        meta((tokens, TOPK), torch.int32),
        meta((), torch.int32),
    )


def _skip_without_pallas_call_internals(*, cpu_placeholders: bool = False):
    """The two tests below take the steps of torch_tpu's pallas call by hand,
    through its private helpers. Not every torch_tpu build has them; skip
    where one is missing, so the tests still run where they exist."""
    from torch_tpu._internal.pallas import pallas as tt

    missing = [
        f"JaxCallable.{name}"
        for name in ("_normalize_invocation_args", "_get_jax_placeholders")
        if not hasattr(tt.JaxCallable, name)
    ]
    if cpu_placeholders:
        missing += [
            name
            for name in ("_normalize_mlir_module", "_fingerprint_normalized_mlir")
            if not hasattr(tt, name)
        ]
        if "device" not in inspect.signature(tt.torch_placeholder).parameters:
            missing.append("torch_placeholder(device=...)")
    if missing:
        pytest.skip(f"torch_tpu has no {', '.join(missing)}")


@needs_fp4
@pytest.mark.parametrize(
    "tokens,kernels,absent,combines",
    [
        (512, ("gmm_v2-",), "fused_moe_prefill_nvfp4-", []),
        (1024, ("gmm_v2-",), "fused_moe_prefill_nvfp4-", []),
        (
            2048,
            ("fused_moe_prefill_nvfp4-t_2048-",),
            "gmm_v2-",
            ["moe_v2_combine_t2048_"],
        ),
        (
            4096,
            ("fused_moe_prefill_nvfp4-t_4096-",),
            "gmm_v2-",
            ["moe_v2_combine_t4096_"],
        ),
    ],
)
def test_the_armed_op_exports_as_torch_tpu_does_on_the_device(
    monkeypatch, tokens, kernels, absent, combines
):
    """On a TPU, torch_tpu's pallas call (``JaxCallable.__call__``) takes three
    steps before it registers the kernel: it normalizes the op's arguments,
    makes JAX placeholders for them, and calls ``exported``, the jax.export of
    the bound op body for the "tpu" platform, which hashes each static of the
    body and traces it. The tests above replace the op's fake, so none of them
    reaches that step; a flag-on boot failed there (a dict static is not
    hashable). This takes the same three steps on the op that arming builds,
    at the served shapes and MoE settings, for each bucket, and checks which
    kernels each bucket's program calls. The one-core build sums all of a
    bucket's tokens in one combine call: two chunk calls joined by a
    concatenate let XLA fold the join into the shared-expert fusion that
    follows, which then overflows its scoped VMEM at 4096 and compiles in a
    smaller fallback window. There is no TPU: an abstract mesh names the chip,
    as JAX asks for an export without one."""
    _skip_without_pallas_call_internals()
    from torch_tpu._internal.pallas.pallas import JaxCallable

    for name, value in (
        ("USE_MOE_SPARSE_CORE", "1"),
        ("TPU_MOE_SKIP_PADDED_TOKENS", "1"),
        ("TPU_MOE_ONEHOT_SORTFREE", "1"),
        ("ONEHOT_MOE_PERMUTE_THRESHOLD", "2048"),
    ):
        monkeypatch.setenv(name, value)
    edge = envs.bucket_gate_edge(envs.FUSED_MOE_PREFILL_NVFP4_ONE_CORE_MIN_TOKENS)
    op = mod._get_op(edge, mod._gmm_statics(topk=TOPK, activation="silu"))
    call = op._init_fn  # the JaxCallable torch.library.custom_op wraps
    assert isinstance(call, JaxCallable)
    norm_args, norm_kwargs = call._normalize_invocation_args(
        _served_meta_operands(tokens), {}
    )
    jax_args, jax_kwargs = call._get_jax_placeholders(norm_args, norm_kwargs)
    chip = jax.sharding.AbstractDevice(device_kind="TPU7x", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh((1,), ("x",), abstract_device=chip)
    with (
        jax.sharding.use_abstract_mesh(mesh),
        jax._src.config.export_ignore_forward_compatibility(True),
    ):
        exported = call.exported(*jax_args, **jax_kwargs)
    assert exported.platforms == ("tpu",)
    assert [(a.shape, a.dtype) for a in exported.out_avals] == [
        ((tokens, H), jnp.bfloat16)
    ]
    names = re.findall(r'kernel_name = "([^"]+)"', exported.mlir_module())
    for prefix in kernels:
        assert any(n.startswith(prefix) for n in names), names
    assert not any(n.startswith(absent) for n in names), names
    combine_calls = [n for n in names if n.startswith("moe_v2_combine_")]
    assert len(combine_calls) == len(combines), combine_calls
    for call_name, prefix in zip(combine_calls, combines):
        assert call_name.startswith(prefix), combine_calls


def _served_cpu_operands(tokens: int):
    """The op's operands at GLM-5.2's TP1 shapes as CPU tensors. Each 256-expert
    weight and scale is one expert broadcast over the expert dim (stride 0), so
    nothing that large is allocated: the pallas call reads shapes, dtypes and
    the last dim's stride, and the kernel call below is recorded, not run."""
    experts = 256
    return (
        torch.zeros((tokens, H), dtype=torch.bfloat16),
        torch.empty((1, H, INTER), dtype=FP4_X2).expand(experts, -1, -1),
        torch.empty((1, INTER, H // 2), dtype=FP4_X2).expand(experts, -1, -1),
        torch.zeros((1, H // 512, 1, 2 * INTER), dtype=torch.float32).expand(
            experts, -1, -1, -1
        ),
        torch.zeros((1, INTER // 512, 1, H), dtype=torch.float32).expand(
            experts, -1, -1, -1
        ),
        torch.zeros((tokens, TOPK), dtype=torch.bfloat16),
        torch.zeros((tokens, TOPK), dtype=torch.int32),
        torch.zeros((), dtype=torch.int32),
    )


@needs_fp4
@pytest.mark.parametrize("tokens", [512, 1024, 2048, 4096])
def test_the_armed_op_runs_torch_tpus_pallas_call_on_cpu(monkeypatch, tokens):
    """On a TPU, the compiled graph calls the op through torch's dispatcher into
    torch_tpu's pallas call. For a new bucket it exports the body, registers the
    module in torch_tpu's kernel registry under the op's name and the module's
    fingerprint, makes the output placeholders and calls the kernel; the next
    MoE layer with the same shapes finds the kernel registered and only calls
    it. This calls the op that arming builds twice per bucket on CPU tensors,
    through all of that and the real registry. Only the TPU parts are replaced:
    the output placeholders are made on CPU and the kernel call is recorded."""
    _skip_without_pallas_call_internals(cpu_placeholders=True)
    from torch_tpu._internal.pallas import pallas as tt

    for name, value in (
        ("USE_MOE_SPARSE_CORE", "1"),
        ("TPU_MOE_SKIP_PADDED_TOKENS", "1"),
        ("TPU_MOE_ONEHOT_SORTFREE", "1"),
        ("ONEHOT_MOE_PERMUTE_THRESHOLD", "2048"),
    ):
        monkeypatch.setenv(name, value)
    edge = envs.bucket_gate_edge(envs.FUSED_MOE_PREFILL_NVFP4_ONE_CORE_MIN_TOKENS)
    op = mod._get_op(edge, mod._gmm_statics(topk=TOPK, activation="silu"))
    call = op._init_fn
    export = call.exported
    exports = []

    def counted_export(*args, **kwargs):
        exports.append(1)
        return export(*args, **kwargs)

    kernel_calls = []

    def record_kernel_call(
        name, fingerprint, inputs, output_shapes, donate_argnums, device_assignment
    ):
        kernel_calls.append(
            {
                "kernel": (name, fingerprint),
                "inputs": [(t.dtype, tuple(t.shape)) for t in inputs],
                "outputs": [(o.dtype, tuple(o.shape)) for o in output_shapes],
                "donate": list(donate_argnums),
                "devices": list(device_assignment),
            }
        )
        return [torch.empty(o.shape, dtype=o.dtype) for o in output_shapes]

    registry = tt.tpu_torch_pallas
    monkeypatch.setattr(call, "exported", counted_export)
    monkeypatch.setattr(
        tt,
        "tpu_torch_pallas",
        SimpleNamespace(
            register_custom_kernel=registry.register_custom_kernel,
            lookup_custom_kernel=registry.lookup_custom_kernel,
            call_custom_kernel=record_kernel_call,
        ),
    )
    monkeypatch.setattr(
        tt, "torch_placeholder", functools.partial(tt.torch_placeholder, device="cpu")
    )
    operands = _served_cpu_operands(tokens)
    chip = jax.sharding.AbstractDevice(device_kind="TPU7x", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh((1,), ("x",), abstract_device=chip)
    with jax.sharding.use_abstract_mesh(mesh):
        outs = [op(*operands), op(*operands)]

    assert [(o.dtype, tuple(o.shape)) for o in outs] == [
        (torch.bfloat16, (tokens, H))
    ] * 2
    assert len(exports) == 1  # the second call found the kernel registered
    name, fingerprint = kernel_calls[0]["kernel"]
    assert name == call.name
    assert name.startswith("pallas::fused_moe_prefill_one_core_")
    assert re.fullmatch(r"[0-9a-f]{32}", fingerprint)
    assert registry.lookup_custom_kernel(name, fingerprint)
    # Both calls pass the 8 operands in schema order (the 0-d experts_start
    # last), donate nothing and name no devices.
    assert kernel_calls == 2 * [
        {
            "kernel": (name, fingerprint),
            "inputs": [(t.dtype, tuple(t.shape)) for t in operands],
            "outputs": [(torch.bfloat16, (tokens, H))],
            "donate": [],
            "devices": [],
        }
    ]

    # The registered module keeps all 8 parameters, so the 8 tensors match it,
    # although neither branch reads experts_start; a second export gives the
    # same fingerprint.
    norm_args, norm_kwargs = call._normalize_invocation_args(operands, {})
    jax_args, jax_kwargs = call._get_jax_placeholders(norm_args, norm_kwargs)
    with (
        jax.sharding.use_abstract_mesh(mesh),
        jax._src.config.export_ignore_forward_compatibility(True),
    ):
        exported = export(*jax_args, **jax_kwargs)
    assert exported.module_kept_var_idx == tuple(range(8))
    assert len(exported.in_avals) == 8
    normalized = tt._normalize_mlir_module(exported.mlir_module())
    assert tt._fingerprint_normalized_mlir(normalized) == fingerprint


# ==============================================================================
# Arming keeps nothing of the layer: the released MTP MLP is still freed
# ==============================================================================


def _armed_mtp(qm, leak: bool):
    """A one-layer MTP draft shaped as the release expects (the decoder layer
    at ``model.layers[78].mtp_block``, its MLP's MoE runner registered in the
    static forward context), whose routed experts are armed here with the real
    ``pallas.jax_op``. Returns the draft, the compilation configs and weak
    references to the routed experts' tensors, and nothing that holds them."""
    routed = nn.Module()
    for name, shape, dtype in (
        ("w13_weight", (E, H, INTER), FP4_X2),
        ("w2_weight", (E, INTER, H // 2), FP4_X2),
        ("w13_weight_scale_inv", (E, H // 512, 1, 2 * INTER), torch.float32),
        ("w2_weight_scale_inv", (E, INTER // 512, 1, H), torch.float32),
    ):
        routed.register_buffer(name, torch.empty(shape, dtype=dtype))
    routed.moe_config = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(
            use_ep=False, tp_size=1, pcp_size=1, sp_size=1
        ),
        experts_per_token=TOPK,
    )
    routed._experts_start = None
    routed.quant_method = qm
    if leak:
        qm.leaked = routed.w13_weight  # the positive control
    assert mod.arm_moe_prefill_one_core(qm, routed, activation="silu")
    refs = [weakref.ref(t) for t in routed.buffers()]

    runner = nn.Module()
    runner.layer_name = "model.layers.78.mlp.experts"
    runner.routed_experts = routed
    mlp = nn.Module()
    mlp.experts = runner
    block = nn.Module()
    block.mlp = mlp
    layer = nn.Module()
    layer.mtp_block = block
    predictor = nn.Module()
    predictor.layers = nn.ModuleDict({"78": layer})
    predictor.mtp_start_layer_idx = 78
    mtp = nn.Module()
    mtp.model = predictor
    mtp.moe_layers = [runner]
    config = SimpleNamespace(
        static_forward_context={runner.layer_name: runner},
        static_all_moe_layers=[runner.layer_name],
    )
    return mtp, [config], refs


@needs_fp4
@pytest.mark.parametrize("leak", [False, True])
def test_arming_keeps_no_reference_to_a_released_layers_tensors(kernel, leak):
    """On a pipeline's last stage the drafter's MoE layer is armed at load and
    its MLP is then released (``release_pass1_only_mtp_mlp``, the last step of
    load). The release frees the MLP only if nothing else holds its tensors, so
    arming must keep none: the quant method keeps the op, and the op, its
    cache and the admission record hold no tensor. The leak case is the
    control: a quant method that keeps one weight leaves one survivor."""
    from vllm_torchtpu.spec_decode import mtp_mlp_release as release

    qm = SimpleNamespace(_use_adaptive_fused_moe=False)
    mtp, configs, refs = _armed_mtp(qm, leak)
    survivors = release.release_mtp_mlp(mtp, configs)
    gc.collect()
    alive = sum(ref() is not None for ref in refs)
    assert (survivors, alive) == ((1, 1) if leak else (0, 0))
    assert getattr(qm, mod._OP_ATTR) is not None and mod._OPS


# ==============================================================================
# FUSED_MOE_PREFILL_NVFP4_ONE_CORE_SHARED_DOWN: the op owns the shared down
# projection and the runner's shared + routed_scaling_factor * routed
# ==============================================================================

SCALE = 2.5
INTER_S = 256


def _shared_operands(tokens: int, hidden: int = 256):
    rng = np.random.default_rng(tokens)
    x = jnp.zeros((tokens, hidden), jnp.bfloat16)
    mid = jnp.asarray(rng.standard_normal((tokens, INTER_S)), jnp.bfloat16)
    w2s = jnp.asarray(
        np.clip(rng.standard_normal((INTER_S, hidden)) * 30, -448, 448),
        jnp.float8_e4m3fn,
    )
    w2s_scale = jnp.asarray(rng.uniform(1e-4, 1e-3, (hidden,)), jnp.float32)
    routed = jnp.asarray(rng.standard_normal((tokens, hidden)), jnp.bfloat16)
    _, w1, w2, s1, s2, tw, ids, es = _operands(tokens)
    return x, mid, w2s, w2s_scale, (w1, w2, s1, s2, tw, ids, es), routed


class _SlabKernelStub(_KernelStub):
    """The one-core build with ``return_slab``: (slab, slab_row, coeff) tags."""

    def __init__(self, routed):
        super().__init__()
        self.routed = routed

    def fused_moe_prefill_nvfp4_one_core(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if kwargs.get("return_slab"):
            return "slab", "slab_row", "coeff"
        return self.routed


def _shared_body(prequant: bool, edge: int = 1024):
    statics = mod._gmm_statics(topk=TOPK, activation="silu")
    body = mod._op_body_shared_prequant if prequant else mod._op_body_shared
    return functools.partial(body, gate_edge=edge, routed_scale=SCALE, **statics)


@pytest.mark.parametrize("prequant", [False, True])
def test_shared_body_runs_the_one_kernel_tail_above_the_gate(monkeypatch, prequant):
    """A one-core bucket the tail kernel takes: the build's slab, its rows and
    weights, and the shared intermediate quantized as down_proj quantizes it,
    go to combine_shared_down at the runner's routed scale."""
    from vllm_torchtpu.kernels.experimental.fused_moe_prefill_nvfp4 import (
        combine_shared_down,
    )
    from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor

    tokens = 2048
    x, mid, w2s, w2s_scale, routed_args, routed = _shared_operands(tokens)
    stub = _SlabKernelStub(routed)
    monkeypatch.setattr(mod, "_prefill_kernel", lambda: stub)
    monkeypatch.setattr(mod, "_one_kernel_tail", lambda *shape: True)
    built = []

    def fake_build(**kwargs):
        built.append(kwargs)
        return lambda *args: ("tail", args)

    monkeypatch.setattr(combine_shared_down, "build", fake_build)
    rows = (jnp.zeros((tokens, 2, 128), jnp.float8_e4m3fn), jnp.ones((tokens,)))
    head = (x, *rows) if prequant else (x,)
    tag, args = _shared_body(prequant)(*head, mid, w2s, w2s_scale, *routed_args)
    assert tag == "tail"
    ((kernel_args, kernel_kwargs),) = stub.calls
    assert kernel_args[0] is x and kernel_args[5] is routed_args[4]
    assert kernel_kwargs.pop("return_slab") is True
    if prequant:
        assert kernel_kwargs["x_q"] is rows[0] and kernel_kwargs["x_scale"] is rows[1]
    else:
        assert kernel_kwargs == {}
    assert built == [
        dict(tokens=tokens, topk=TOPK, hidden=256, inter=INTER_S, routed_scale=SCALE)
    ]
    assert args[:3] == ("slab", "coeff", "slab_row")
    mid_q, mid_scale = quantize_tensor(mid, w2s.dtype)
    assert np.array_equal(
        np.asarray(args[3], np.float32), np.asarray(mid_q, np.float32)
    )
    assert np.array_equal(np.asarray(args[4]), np.asarray(mid_scale))
    assert args[5] is w2s and args[6] is w2s_scale


@pytest.mark.parametrize("tokens,tail", [(1024, True), (2048, False)])
def test_shared_body_adds_the_runners_sum_elsewhere(monkeypatch, tokens, tail):
    """At or below the gate (GMM), or where the tail kernel does not take the
    bucket (one-core with its combine), the op returns the runner's sum:
    down_proj's xla_quantized_matmul + routed * routed_scale, in bf16."""
    from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul

    x, mid, w2s, w2s_scale, routed_args, routed = _shared_operands(tokens)
    stub = _SlabKernelStub(routed)
    monkeypatch.setattr(mod, "_prefill_kernel", lambda: stub)
    monkeypatch.setattr(mod, "_one_kernel_tail", lambda *shape: tail)
    monkeypatch.setattr(mod, "fused_moe_func", lambda *a, **k: routed)
    out = _shared_body(False)(x, mid, w2s, w2s_scale, *routed_args)
    want = xla_quantized_matmul(mid, w2s, w2s_scale) + routed * jnp.asarray(
        SCALE, jnp.bfloat16
    )
    assert out.dtype == jnp.bfloat16
    assert np.array_equal(np.asarray(out, np.float32), np.asarray(want, np.float32))
    assert [c[1].get("return_slab") for c in stub.calls] == (
        [None] if tokens > 1024 else []
    )


@pytest.fixture
def v7x_vmem(monkeypatch):
    """combine_shared_down's admission reads the VMEM budget: v7x's, on any host."""
    from vllm_torchtpu.kernels.fused_moe.v2 import host as v2_host

    monkeypatch.setattr(v2_host, "vmem_limit", lambda info=None: int((64 << 20) * 0.98))


def _shared_runner(qm, layer, scale=SCALE, **down_over):
    """A runner as vLLM's MoERunner holds GLM-5.2's ungated shared expert, the
    down projection a per-channel fp8 XLA linear ([in, out] weight)."""
    from vllm.model_executor.layers.activation import SiluAndMul

    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

    class DeepseekV2MLP(nn.Module):
        pass

    class Act(SiluAndMul):
        def __init__(self):  # no vLLM config here: a plain module
            nn.Module.__init__(self)

        def forward(self, gate_up):
            return gate_up * 2

    mlp = DeepseekV2MLP()
    mlp.act_fn = Act()
    mlp.expert_gate = None
    down = SimpleNamespace(
        quant_method=object.__new__(VllmFp8LinearMethodTPU),
        weight=torch.zeros((2048, H), dtype=torch.float8_e4m3fn),
        weight_scale=torch.zeros((H,), dtype=torch.float32),
        bias=None,
        tp_size=1,
    )
    for k, v in down_over.items():
        setattr(down, k, v)
    mlp.down_proj = down
    mlp.gate_up_proj = lambda x: (x + 1, None)
    layer.quant_method = qm
    return SimpleNamespace(
        routed_experts=layer,
        _shared_experts=SimpleNamespace(_layer=mlp),
        routed_scaling_factor=scale,
        routed_input_transform=None,
        routed_output_transform=None,
        shared_expert_gate=None,
        moe_config=SimpleNamespace(is_sequence_parallel=False, dp_size=1),
        _select_forward=lambda: "forward without a shared expert",
    )


@needs_fp4
def test_shared_down_arms_a_one_core_layer_and_forwards_its_intermediate(
    kernel, captured_jax_op, v7x_vmem
):
    """Arming takes the shared expert and the routed scale from the runner
    (the op returns the layer's output); the forward runs the shared expert's
    gate_up_proj and act_fn as DeepseekV2MLP does and gives the op their
    output and the down projection's weight and scale, before the routed
    operands."""
    qm = SimpleNamespace(_use_adaptive_fused_moe=False)
    layer = _layer()
    assert mod.arm_moe_prefill_one_core(qm, layer, activation="silu")
    runner = _shared_runner(qm, layer)
    mlp = runner._shared_experts._layer
    assert mod.shared_down_refusal(runner) is None
    mod._take_shared_expert(runner)
    assert runner._shared_experts is None and runner.routed_scaling_factor == 1.0
    assert runner._forward_entry == "forward without a shared expert"
    op = getattr(qm, mod._OP_SHARED_ATTR)
    assert op.fn.keywords["routed_scale"] == SCALE
    assert getattr(qm, mod._OP_SHARED_PREQUANT_ATTR, None) is None  # not paired
    seen = []
    op.fn = lambda *args: seen.append(args) or "layer output"
    x = torch.ones((4, H), dtype=torch.bfloat16)
    tw = torch.zeros((4, TOPK), dtype=torch.bfloat16)
    ids = torch.zeros((4, TOPK), dtype=torch.int32)
    assert mod.moe_prefill_one_core(qm, layer, x, tw, ids) == "layer output"
    (args,) = seen
    assert args[0] is x
    assert torch.equal(args[1], (x + 1) * 2)
    assert args[2] is mlp.down_proj.weight and args[3] is mlp.down_proj.weight_scale
    assert args[4] is layer.w13_weight and args[9] is ids


@needs_fp4
@pytest.mark.parametrize(
    "over, reason",
    [
        ({"scale": 2.51}, "not exact in bf16"),
        ({"_tpu_fp8_pallas_n_out": 6144}, "plain per-channel fp8"),
        ({"bias": torch.zeros((H,))}, "plain per-channel fp8"),
        ({"tp_size": 2, "reduce_results": True}, "reduces its own output"),
    ],
)
def test_shared_down_refusals(kernel, captured_jax_op, v7x_vmem, over, reason):
    qm = SimpleNamespace(_use_adaptive_fused_moe=False)
    layer = _layer()
    assert mod.arm_moe_prefill_one_core(qm, layer, activation="silu")
    over = dict(over)
    runner = _shared_runner(qm, layer, scale=over.pop("scale", SCALE), **over)
    got = mod.shared_down_refusal(runner)
    assert got is not None and reason in got, got


@needs_fp4
def test_shared_down_admits_a_tp_slice_the_runner_reduces(
    kernel, captured_jax_op, v7x_vmem
):
    """Under TP the shared down projection is a row-parallel slice whose
    partial the runner all-reduces with the routed partial: the op owns it."""
    qm = SimpleNamespace(_use_adaptive_fused_moe=False)
    layer = _layer(tp_size=2)
    assert mod.arm_moe_prefill_one_core(qm, layer, activation="silu")
    runner = _shared_runner(qm, layer, tp_size=2, reduce_results=False)
    assert mod.shared_down_refusal(runner) is None


@needs_fp4
def test_shared_down_refuses_data_parallel(kernel, captured_jax_op, v7x_vmem):
    """Under DP the runner gathers the op's rows and sums its output over the DP
    group, which would add the shared expert's output dp_size times."""
    qm = SimpleNamespace(_use_adaptive_fused_moe=False)
    layer = _layer()
    assert mod.arm_moe_prefill_one_core(qm, layer, activation="silu")
    runner = _shared_runner(qm, layer)
    runner.moe_config.dp_size = 2
    assert "data parallel" in mod.shared_down_refusal(runner)


@needs_fp4
def test_shared_down_refuses_a_layer_the_one_core_op_did_not_arm():
    layer = _layer()
    runner = _shared_runner(SimpleNamespace(), layer)
    assert "not armed" in mod.shared_down_refusal(runner)


def _gate_up_rows(tokens: int, hidden: int = 256, seed: int = 1):
    """The norm's shared fp8 rows and scales and a per-channel fp8 gate/up
    weight whose width is twice the shared down projection's rows."""
    rng = np.random.default_rng(seed)
    x_q = jnp.asarray(
        np.clip(rng.standard_normal((tokens, hidden)) * 30, -448, 448),
        jnp.float8_e4m3fn,
    )
    x_scale = jnp.asarray(rng.uniform(1e-3, 1e-2, (tokens, 1)), jnp.float32)
    w13 = jnp.asarray(
        np.clip(rng.standard_normal((hidden, 2 * INTER_S)) * 30, -448, 448),
        jnp.float8_e4m3fn,
    )
    w13_scale = jnp.asarray(rng.uniform(1e-5, 1e-4, (2 * INTER_S,)), jnp.float32)
    return x_q, x_scale, w13, w13_scale


def _gate_up_body(edge: int = 1024):
    statics = mod._gmm_statics(topk=TOPK, activation="silu")
    return functools.partial(
        mod._op_body_shared_gate_up, gate_edge=edge, routed_scale=SCALE, **statics
    )


def test_shared_gate_up_body_runs_its_kernel_on_the_tail(monkeypatch):
    """On a bucket the tail kernel takes, the shared expert's rows and gate/up
    weight go to shared_gate_up and its fp8 intermediate to combine_shared_down."""
    from vllm_torchtpu.kernels.experimental.fused_moe_prefill_nvfp4 import (
        combine_shared_down,
        shared_gate_up,
    )

    tokens = 2048
    x, _, w2s, w2s_scale, routed_args, routed = _shared_operands(tokens)
    stub = _SlabKernelStub(routed)
    monkeypatch.setattr(mod, "_prefill_kernel", lambda: stub)
    monkeypatch.setattr(mod, "_one_kernel_tail", lambda *shape: True)
    monkeypatch.setattr(combine_shared_down, "build", lambda **kw: lambda *a: a)
    seen = []
    monkeypatch.setattr(
        shared_gate_up,
        "shared_gate_up_quant",
        lambda *a: seen.append(a) or ("mid_q", "mid_scale"),
    )
    monkeypatch.setattr(shared_gate_up, "unsupported_reason", lambda *a, **k: None)
    rows = (jnp.zeros((tokens, 2, 128), jnp.float8_e4m3fn), jnp.ones((tokens,)))
    gate_up = _gate_up_rows(tokens)
    args = _gate_up_body()(x, *rows, *gate_up, w2s, w2s_scale, *routed_args)
    assert seen == [gate_up]
    assert args[3:] == ("mid_q", "mid_scale", w2s, w2s_scale)


def test_shared_gate_up_body_falls_back_where_its_tiles_do_not_divide(monkeypatch):
    """A tail bucket that is not whole 512-row tiles (2304 = 4.5) feeds
    combine_shared_down the XLA chain's fp8 intermediate instead of tracing
    shared_gate_up on rows it does not take."""
    from vllm_torchtpu.kernels.experimental.fused_moe_prefill_nvfp4 import (
        combine_shared_down,
        shared_gate_up,
    )

    tokens = 2304
    x, _, w2s, w2s_scale, routed_args, routed = _shared_operands(tokens)
    monkeypatch.setattr(mod, "_prefill_kernel", lambda: _SlabKernelStub(routed))
    monkeypatch.setattr(mod, "_one_kernel_tail", lambda *shape: True)
    monkeypatch.setattr(combine_shared_down, "build", lambda **kw: lambda *a: a)

    def refuse(*a):
        raise AssertionError("shared_gate_up traced on a bucket it refuses")

    monkeypatch.setattr(shared_gate_up, "shared_gate_up_quant", refuse)
    rows = (jnp.zeros((tokens, 2, 128), jnp.float8_e4m3fn), jnp.ones((tokens,)))
    gate_up = _gate_up_rows(tokens)
    args = _gate_up_body()(x, *rows, *gate_up, w2s, w2s_scale, *routed_args)
    from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor

    want_q, want_scale = quantize_tensor(mod._shared_mid(*gate_up), w2s.dtype)
    assert np.array_equal(
        np.asarray(args[3], np.float32), np.asarray(want_q, np.float32)
    )
    assert np.array_equal(np.asarray(args[4]), np.asarray(want_scale))


def test_shared_gate_up_body_elsewhere_is_the_runners_shared_expert(monkeypatch):
    """Off the tail, the op runs the shared expert as the runner would: its
    gate_up_proj on the rows (xla_prequantized_matmul), SiluAndMul, down_proj."""
    from vllm_torchtpu.kernels.experimental.fused_moe_prefill_nvfp4 import (
        shared_gate_up,
    )
    from vllm_torchtpu.kernels.quantized_matmul.util import (
        xla_prequantized_matmul,
        xla_quantized_matmul,
    )

    tokens = 1024
    x, _, w2s, w2s_scale, routed_args, routed = _shared_operands(tokens)
    monkeypatch.setattr(mod, "_prefill_kernel", lambda: _SlabKernelStub(routed))
    monkeypatch.setattr(mod, "fused_moe_func", lambda *a, **k: routed)
    rows = (jnp.zeros((tokens, 2, 128), jnp.float8_e4m3fn), jnp.ones((tokens,)))
    gate_up = _gate_up_rows(tokens)
    out = _gate_up_body()(x, *rows, *gate_up, w2s, w2s_scale, *routed_args)
    h = xla_prequantized_matmul(*gate_up, jnp.bfloat16)
    mid = shared_gate_up.silu_and_mul(h[:, :INTER_S], h[:, INTER_S:])
    want = xla_quantized_matmul(mid, w2s, w2s_scale) + routed * jnp.asarray(
        SCALE, jnp.bfloat16
    )
    assert np.array_equal(np.asarray(out, np.float32), np.asarray(want, np.float32))


@needs_fp4
def test_shared_gate_up_arms_with_the_norms_shared_rows(
    kernel, captured_jax_op, v7x_vmem, monkeypatch
):
    """With the flag on and the norm pairing the shared gate_up_proj, the op
    takes the norm's shared rows from that slot (and clears it) with the
    gate/up and down weights, in place of the runner's intermediate."""
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.layers.adapter.linear_common import PREQUANT_ATTR, PrequantSlot
    from vllm_torchtpu.layers.adapter.moe_tp_decode import PREQUANT_MOE_ATTR
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

    monkeypatch.setenv("FUSED_MOE_PREFILL_NVFP4_ONE_CORE_SHARED_GATE_UP", "1")
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    qm = SimpleNamespace(_use_adaptive_fused_moe=False)
    layer = _layer(quant_method=qm)
    assert mod.arm_moe_prefill_one_core(qm, layer, activation="silu")
    assert mod.arm_prequant_op(layer) is not None
    setattr(layer, PREQUANT_MOE_ATTR, PrequantSlot())  # rmsnorm's pairing
    runner = _shared_runner(qm, layer)
    mlp = runner._shared_experts._layer
    gate_up = SimpleNamespace(
        quant_method=object.__new__(VllmFp8LinearMethodTPU),
        weight=torch.zeros((H, 2 * 2048), dtype=torch.float8_e4m3fn),
        weight_scale=torch.zeros((2 * 2048,), dtype=torch.float32),
        bias=None,
        tp_size=1,
    )
    slot = PrequantSlot()
    setattr(gate_up, PREQUANT_ATTR, slot)
    mlp.gate_up_proj = gate_up
    assert mod.gate_up_refusal(mlp, qm) is None
    assert mod._take_shared_expert(runner) is None
    op = getattr(qm, mod._OP_SHARED_GATE_UP_ATTR)
    seen = []
    op.fn = lambda *args: seen.append(args) or "layer output"
    x = torch.ones((4, H), dtype=torch.bfloat16)
    moe_rows = (torch.zeros((4, H), dtype=torch.float8_e4m3fn), torch.ones((4, 1)))
    shared_rows = (torch.ones((4, H), dtype=torch.float8_e4m3fn), torch.ones((4, 1)))
    getattr(layer, PREQUANT_MOE_ATTR).value = moe_rows
    slot.value = shared_rows
    tw = torch.zeros((4, TOPK), dtype=torch.bfloat16)
    ids = torch.zeros((4, TOPK), dtype=torch.int32)
    assert mod.moe_prefill_one_core(qm, layer, x, tw, ids) == "layer output"
    assert slot.value is None
    (args,) = seen
    assert args[0] is x and args[1:3] == moe_rows and args[3:5] == shared_rows
    assert args[5] is gate_up.weight and args[6] is gate_up.weight_scale
    assert args[7] is mlp.down_proj.weight and args[8] is mlp.down_proj.weight_scale
    assert args[9] is layer.w13_weight and args[14] is ids


@needs_fp4
def test_shared_gate_up_stays_off_without_its_flag(kernel, captured_jax_op, v7x_vmem):
    qm = SimpleNamespace(_use_adaptive_fused_moe=False)
    layer = _layer()
    assert mod.arm_moe_prefill_one_core(qm, layer, activation="silu")
    runner = _shared_runner(qm, layer)
    assert "is off" in mod._take_shared_expert(runner)
    assert getattr(qm, mod._OP_SHARED_GATE_UP_ATTR, None) is None


@pytest.mark.parametrize(
    "body",
    [
        mod._op_body_shared,
        mod._op_body_shared_prequant,
        mod._op_body_shared_gate_up,
    ],
)
def test_op_bodies_name_every_argument(body):
    """pallas.jax_op takes named jax.Array / POD parameters only: no *args or
    **kwargs (it refuses the op at load otherwise)."""
    import inspect

    kinds = {p.kind for p in inspect.signature(body).parameters.values()}
    assert inspect.Parameter.VAR_KEYWORD not in kinds
    assert inspect.Parameter.VAR_POSITIONAL not in kinds
