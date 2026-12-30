# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""TPU_FUSED_ADD_RMSNORM_QUANT torch plumbing: a TpuRMSNorm paired with a
per-channel FP8 linear hands it (y_q, scale), and the linear's output and the
residual are bit-identical to the unpaired path, eager and under
``torch.compile(fullgraph=True)``. Decode-sized rows keep the old path.
"""

import pytest

torch = pytest.importorskip("torch")

from vllm_torchtpu.layers.adapter import rmsnorm as tpu_rmsnorm  # noqa: E402
from vllm_torchtpu.layers.adapter.linear_common import PREQUANT_ATTR  # noqa: E402
from vllm_torchtpu.layers.adapter.quantization.fp8 import (  # noqa: E402
    VllmFp8LinearMethodTPU,
)

pytestmark = pytest.mark.tpu_test

H = 6144
N = 2624


def _norm():
    from vllm.model_executor.layers.layernorm import RMSNorm

    n = RMSNorm(H, eps=1e-5)
    assert isinstance(n, tpu_rmsnorm.TpuRMSNorm)
    with torch.no_grad():
        n.weight.copy_(1 + 0.2 * torch.randn(H))
    return n.to(torch.bfloat16).to("tpu")


class _Linear(torch.nn.Module):
    """The attributes VllmFp8LinearMethodTPU.apply reads: (k, n) fp8 weight,
    1-D f32 per-channel scale, no bias."""

    def __init__(self):
        super().__init__()
        w = (64 * torch.randn(H, N)).to(torch.float8_e4m3fn)
        self.weight = torch.nn.Parameter(w.to("tpu"), requires_grad=False)
        self.weight_scale = torch.nn.Parameter(
            (1e-4 + 9e-4 * torch.rand(N)).to("tpu"), requires_grad=False
        )
        self.bias = None
        self.quant_method = object.__new__(VllmFp8LinearMethodTPU)

    def forward(self, x):
        return self.quant_method.apply(self, x)


def _layer(n, lin, x, r):
    y, res = n(x, r)
    return lin(y), res


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("rows", [1024, 4096])
def test_paired_matches_unpaired(vllm_config_context, rows, compiled):
    torch.manual_seed(rows)
    torch._dynamo.reset()
    n, lin = _norm(), _Linear()
    x = (0.7 * torch.randn(rows, H)).to(torch.bfloat16).to("tpu")
    r = (4 * torch.randn(rows, H)).to(torch.bfloat16).to("tpu")
    fn = torch.compile(_layer, fullgraph=True, dynamic=False) if compiled else _layer
    ref_out, ref_res = fn(n, lin, x.clone(), r.clone())
    assert tpu_rmsnorm._pair(n, lin, False)
    torch._dynamo.reset()
    fn = torch.compile(_layer, fullgraph=True, dynamic=False) if compiled else _layer
    got_out, got_res = fn(n, lin, x.clone(), r.clone())
    assert getattr(lin, PREQUANT_ATTR).value is None, (
        "the linear must consume the stash"
    )
    assert torch.equal(got_res.cpu(), ref_res.cpu())
    d = (got_out.cpu().view(torch.int16) != ref_out.cpu().view(torch.int16)).sum()
    print(f"PAIRED rows={rows} compiled={compiled} out_mismatch={int(d)}")
    assert int(d) == 0


def test_paired_fault_control(vllm_config_context):
    """A stash from a different input must change the output (the linear really
    reads the stash, not x)."""
    torch.manual_seed(5)
    n, lin = _norm(), _Linear()
    assert tpu_rmsnorm._pair(n, lin, False)
    x = (0.7 * torch.randn(1024, H)).to(torch.bfloat16).to("tpu")
    r = (4 * torch.randn(1024, H)).to(torch.bfloat16).to("tpu")
    good, _ = _layer(n, lin, x.clone(), r.clone())
    y, _ = n(x.clone(), r.clone())  # sets the stash ...
    other = (0.7 * torch.randn(1024, H)).to(torch.bfloat16).to("tpu")
    bad = lin(other)  # ... which the linear reads instead of `other`
    assert torch.equal(bad.cpu(), good.cpu())
    unpaired = lin(other)  # stash consumed: now it really is `other`
    assert not torch.equal(unpaired.cpu(), good.cpu())


def test_decode_rows_keep_old_path(vllm_config_context):
    n, lin = _norm(), _Linear()
    assert tpu_rmsnorm._pair(n, lin, True)
    x = torch.randn(16, H).to(torch.bfloat16).to("tpu")
    n(x, x.clone())
    assert getattr(lin, PREQUANT_ATTR).value is None


def test_compiled_first_uses_op_built_at_arming(vllm_config_context):
    """Regression (twin j-367e571f): the consumer op must be built by arming,
    not lazily under Dynamo (a Lock in the compiled region fails the capture).
    Start with no op built and run the compiled forward first."""
    from vllm_torchtpu.layers.adapter import linear_common

    torch.manual_seed(9)
    torch._dynamo.reset()
    linear_common._prequantized_matmul_op = None
    n, lin = _norm(), _Linear()
    x = (0.7 * torch.randn(1024, H)).to(torch.bfloat16).to("tpu")
    r = (4 * torch.randn(1024, H)).to(torch.bfloat16).to("tpu")
    ref_out, ref_res = _layer(n, lin, x.clone(), r.clone())  # unpaired, eager
    linear_common._prequantized_matmul_op = None
    assert tpu_rmsnorm._pair(n, lin, False)
    assert linear_common._prequantized_matmul_op is not None
    fn = torch.compile(_layer, fullgraph=True, dynamic=False)
    got_out, got_res = fn(n, lin, x.clone(), r.clone())
    assert torch.equal(got_res.cpu(), ref_res.cpu())
    assert torch.equal(got_out.cpu(), ref_out.cpu())


class _Layer(torch.nn.Module):
    """The decoder-layer shape: a norm, then an MLP whose gate_up reads it."""

    def __init__(self):
        super().__init__()
        self.post_attention_layernorm = _norm()
        self.mlp = torch.nn.Module()
        self.mlp.gate_up_proj = _Linear()

    def forward(self, x, r):
        y, res = self.post_attention_layernorm(x, r)
        return self.mlp.gate_up_proj(y), res


def test_both_rows_branches_lift_the_same_named_inputs(vllm_config_context):
    """Regression (twin j-31afc1f2, ShapeSpecializationError): the paired
    (>= 512 rows) and unpaired (decode) traces must lift the same inputs under
    the same names, or a bucket cannot be handed between the traces. A norm
    holding the linear module made Dynamo name the linear's weights through
    the norm on the paired side only."""
    layer = _Layer()
    assert tpu_rmsnorm._pair(
        layer.post_attention_layernorm, layer.mlp.gate_up_proj, False
    )
    names = {}

    def capture(rows):
        def backend(gm, example_inputs):
            names[rows] = sorted(
                n.name for n in gm.graph.nodes if n.op == "placeholder"
            )
            return gm.forward

        return backend

    for rows in (16, 1024):
        torch._dynamo.reset()
        x = torch.randn(rows, H).to(torch.bfloat16).to("tpu")
        fn = torch.compile(layer, backend=capture(rows), fullgraph=True, dynamic=False)
        fn(x, x.clone())
    strip = lambda ns: [n for n in ns if not n.startswith(("l_x_", "l_r_"))]  # noqa: E731
    print("PLACEHOLDERS 16:", names[16])
    print("PLACEHOLDERS 1024:", names[1024])
    assert strip(names[16]) == strip(names[1024])
    assert not any("prequant" in n for n in names[1024])


class _OneCoreRunner(torch.nn.Module):
    """The MoERunner attributes arm_prequant_moe reads: the routed experts and
    the shared expert it runs (``shared_experts._layer``)."""

    def __init__(self, shared):
        super().__init__()
        self.routed_experts = torch.nn.Module()
        self.shared_experts = type("SharedExperts", (), {"_layer": shared})()
        self.gate = None


class _OneCoreMoELayer(torch.nn.Module):
    """A TP1 MoE decoder layer whose routed experts the one-core op armed."""

    def __init__(self):
        super().__init__()
        self.post_attention_layernorm = _norm()
        self.mlp = torch.nn.Module()
        shared = torch.nn.Module()
        shared.gate_up_proj = _Linear()
        self.mlp.shared_experts = shared
        self.mlp.runner = _OneCoreRunner(shared)


@pytest.fixture
def one_core_armed(monkeypatch):
    """arm_prequant_moe over one _OneCoreMoELayer whose op's gate is T > 1024."""
    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    from vllm_torchtpu.layers.adapter import (
        moe_prefill_one_core,
        moe_tp_decode,
        moe_tp_decode_nvfp4,
    )

    monkeypatch.setenv("TPU_FUSED_ADD_RMSNORM_SLICES", "2")
    monkeypatch.setattr(moe_runner, "MoERunner", _OneCoreRunner)
    monkeypatch.setattr(moe_tp_decode, "arm_prequant_op", lambda experts: None)
    monkeypatch.setattr(moe_tp_decode_nvfp4, "arm_prequant_op", lambda experts: None)
    monkeypatch.setattr(moe_prefill_one_core, "arm_prequant_op", lambda experts: 1024)
    layer = _OneCoreMoELayer()
    assert tpu_rmsnorm.arm_prequant_moe(layer) == 1
    return layer


def test_one_core_layer_pairs_the_moe_op_and_the_shared_expert(
    vllm_config_context, one_core_armed
):
    """Above the op's gate the norm fills both slots and the shared expert's
    output is bit-identical to the linear quantizing y itself; at or below it
    neither slot is filled. (The rows' bits: tests/kernels.)"""
    from vllm_torchtpu.layers.adapter.moe_tp_decode import PREQUANT_MOE_ATTR

    layer = one_core_armed
    ln, lin = layer.post_attention_layernorm, layer.mlp.shared_experts.gate_up_proj
    assert ln._prequant_moe_cut_over == 1024
    assert ln._router_slot is None, "the one-core layer keeps the XLA gate"
    shared_slot = ln._prequant_shared_slot
    assert getattr(lin, PREQUANT_ATTR) is shared_slot
    moe_slot = getattr(layer.mlp.runner.routed_experts, PREQUANT_MOE_ATTR)
    torch.manual_seed(13)
    for rows in (1024, 4096):
        x = (0.7 * torch.randn(rows, H)).to(torch.bfloat16).to("tpu")
        r = (4 * torch.randn(rows, H)).to(torch.bfloat16).to("tpu")
        y, _ = ln(x, r)
        if rows <= 1024:
            assert moe_slot.value is None and shared_slot.value is None
            continue
        x_q, x_scale = moe_slot.value
        moe_slot.value = None
        assert x_q.shape == (rows, H // 128, 128) and x_scale.shape == (rows,)
        got = lin(y)
        assert shared_slot.value is None, "the shared expert must take its rows"
        ref = lin(y)  # slot empty: the linear quantizes y itself
        d = (got.cpu().view(torch.int16) != ref.cpu().view(torch.int16)).sum()
        print(f"ONE-CORE rows={rows} shared_out_mismatch={int(d)}")
        assert int(d) == 0


def test_unarmed_moe_layer_pairs_only_the_shared_expert(
    vllm_config_context, monkeypatch
):
    """No MoE op takes the routed rows (the generic fused MoE): the norm is
    paired with its shared expert's gate_up_proj alone, its Pallas rows fill
    that slot, and the shared expert's output is bit-identical to the linear
    quantizing y itself."""
    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    from vllm_torchtpu.layers.adapter import (
        moe_prefill_one_core,
        moe_tp_decode,
        moe_tp_decode_nvfp4,
    )

    monkeypatch.setattr(moe_runner, "MoERunner", _OneCoreRunner)
    monkeypatch.setattr(moe_tp_decode, "arm_prequant_op", lambda experts: None)
    monkeypatch.setattr(moe_tp_decode_nvfp4, "arm_prequant_op", lambda experts: None)
    monkeypatch.setattr(moe_prefill_one_core, "arm_prequant_op", lambda experts: None)
    layer = _OneCoreMoELayer()
    assert tpu_rmsnorm.arm_prequant_moe(layer) == 0, "no routed MoE pair"
    ln, lin = layer.post_attention_layernorm, layer.mlp.shared_experts.gate_up_proj
    slot = ln._prequant_slot
    assert slot is not None and getattr(lin, PREQUANT_ATTR) is slot
    assert ln._prequant_moe_slot is None
    torch.manual_seed(17)
    for rows in (1024, 4096):
        x = (0.7 * torch.randn(rows, H)).to(torch.bfloat16).to("tpu")
        r = (4 * torch.randn(rows, H)).to(torch.bfloat16).to("tpu")
        y, _ = ln(x, r)
        assert slot.value is not None
        got = lin(y)
        assert slot.value is None, "the shared expert must take its rows"
        ref = lin(y)
        d = (got.cpu().view(torch.int16) != ref.cpu().view(torch.int16)).sum()
        print(f"SHARED-ONLY rows={rows} shared_out_mismatch={int(d)}")
        assert int(d) == 0


@pytest.mark.parametrize("parts", [4, 8])
def test_norm_reads_oproj_parts(vllm_config_context, one_core_armed, parts):
    """TPU_PREFILL_OPROJ_PARTS_NORM: a norm handed x as o_proj parts (the MLA
    filled its slot, x is a placeholder) returns and hands on the same bits
    as the norm given x assembled, and empties the slot."""
    from vllm_torchtpu.layers.adapter.moe_tp_decode import PREQUANT_MOE_ATTR

    layer = one_core_armed
    ln = layer.post_attention_layernorm
    moe_slot = getattr(layer.mlp.runner.routed_experts, PREQUANT_MOE_ATTR)
    shared_slot = ln._prequant_shared_slot
    ln._op_quant_moe_parts = {
        parts: tpu_rmsnorm._get_quant_moe_shared_parts_op(ln.variance_epsilon, parts)
    }
    slot = tpu_rmsnorm.OprojPartsSlot(ln._prequant_moe_cut_over, H)
    ln._oproj_parts_slot = slot
    rows = 4096
    assert slot.takes(rows, parts)
    assert not slot.takes(1024, parts) and not slot.takes(rows, 2)
    torch.manual_seed(19)
    x = (0.7 * torch.randn(rows, H)).to(torch.bfloat16).to("tpu")
    r = (4 * torch.randn(rows, H)).to(torch.bfloat16).to("tpu")

    def run(x_in):
        y, res = ln(x_in, r)
        out = (y, res, *moe_slot.value, *shared_slot.value)
        moe_slot.value = shared_slot.value = None
        return [t.cpu() for t in out]

    ref = run(x)
    slot.value = tuple(x.chunk(parts))
    got = run(torch.empty_like(x))
    assert slot.value is None
    for a, b in zip(got, ref):
        assert a.shape == b.shape and a.dtype == b.dtype
        n_bad = int((a.view(torch.uint8) != b.view(torch.uint8)).sum())
        assert n_bad == 0
