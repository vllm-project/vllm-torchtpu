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
"""TPU_FUSED_ADD_RMSNORM_QUANT torch plumbing: a TpuRMSNorm paired with a
per-channel FP8 linear hands it (y_q, scale), and the linear's output and the
residual are bit-identical to the unpaired path, eager and under
``torch.compile(fullgraph=True)``. Decode-sized rows keep the old path.

As in ``test_tpu_rmsnorm.py``, the tests set the IR priority of
``fused_add_rms_norm`` to ``native`` and install ``TpuRMSNorm`` with
``monkeypatch``, so the registration does not outlive each test.
"""

import pytest

torch = pytest.importorskip("torch")

from vllm import ir  # noqa: E402
from vllm.model_executor.custom_op import op_registry_oot  # noqa: E402
from vllm.model_executor.layers.layernorm import RMSNorm  # noqa: E402

from vllm_torchtpu.kernels.fused_add_rmsnorm_tuned_rows import (  # noqa: E402
    MIN_ROWS_WITH_RESIDUAL,
    TunedRowsKey,
)
from vllm_torchtpu.layers.adapter import rmsnorm as tpu_rmsnorm  # noqa: E402
from vllm_torchtpu.layers.adapter.linear_common import PREQUANT_ATTR  # noqa: E402
from vllm_torchtpu.layers.adapter.quantization.fp8 import (  # noqa: E402
    VllmFp8LinearMethodTPU,
)

pytestmark = pytest.mark.tpu_test

H = 6144
N = 2624
# Tuned smallest row count of the Pallas RMSNorm at hidden 6144 (bf16, v7x).
MIN_ROWS = MIN_ROWS_WITH_RESIDUAL[TunedRowsKey(7, H, "bfloat16")]


@pytest.fixture
def installed(vllm_config_context, monkeypatch):
    """TpuRMSNorm installed for this test only, with TPU_FUSED_ADD_RMSNORM set
    and ``native`` as the IR provider of ``fused_add_rms_norm``."""
    monkeypatch.setattr(tpu_rmsnorm.envs, "TPU_FUSED_ADD_RMSNORM", True)
    monkeypatch.setitem(op_registry_oot, RMSNorm.__name__, tpu_rmsnorm.TpuRMSNorm)
    with ir.ops.fused_add_rms_norm.set_priority(["native"]):
        yield


def _norm(hidden=H):
    n = RMSNorm(hidden, eps=1e-5, dtype=torch.bfloat16)
    assert isinstance(n, tpu_rmsnorm.TpuRMSNorm)
    with torch.no_grad():
        n.weight.copy_(1 + 0.2 * torch.randn(hidden))
    return n.to("tpu")


class _Linear(torch.nn.Module):
    """The attributes VllmFp8LinearMethodTPU.apply reads: (k, n) fp8 weight,
    1-D f32 per-channel scale, no bias."""

    def __init__(self, hidden=H):
        super().__init__()
        w = (64 * torch.randn(hidden, N)).to(torch.float8_e4m3fn)
        self.weight = torch.nn.Parameter(w.to("tpu"), requires_grad=False)
        self.weight_scale = torch.nn.Parameter(
            (1e-4 + 9e-4 * torch.rand(N)).to("tpu"), requires_grad=False
        )
        self.bias = None
        self.quant_method = object.__new__(VllmFp8LinearMethodTPU)
        self.quant_method.w8a16_max_rows = 0

    def forward(self, x):
        return self.quant_method.apply(self, x)


def _layer(n, lin, x, r):
    y, res = n(x, r)
    return lin(y), res


def _spy_paired_ops(monkeypatch, n):
    """Wraps the two ops of the paired path in call counters.

    Call after ``_pair``, which builds both ops. Returns the list that each
    call of the norm-side op (``fused_add_rms_norm_quant``) and of the
    linear-side op (``prequantized_matmul``) appends its name to. Under
    ``torch.compile`` the wrappers are inlined and Dynamo replays the list
    appends once per compiled call.
    """
    from vllm_torchtpu.layers.adapter import linear_common

    calls = []
    matmul_op = linear_common._prequantized_matmul_op
    norm_op = n._op_quant
    assert matmul_op is not None and norm_op is not None

    def spy_matmul(*args):
        calls.append("prequantized_matmul")
        return matmul_op(*args)

    def spy_norm(*args):
        calls.append("fused_add_rms_norm_quant")
        return norm_op(*args)

    monkeypatch.setattr(linear_common, "_prequantized_matmul_op", spy_matmul)
    n._op_quant = spy_norm
    return calls


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("rows", [MIN_ROWS, 4096])
def test_paired_matches_unpaired(installed, monkeypatch, rows, compiled):
    torch.manual_seed(rows)
    torch._dynamo.reset()
    n, lin = _norm(), _Linear()
    x = (0.7 * torch.randn(rows, H)).to(torch.bfloat16).to("tpu")
    r = (4 * torch.randn(rows, H)).to(torch.bfloat16).to("tpu")
    fn = torch.compile(_layer, fullgraph=True, dynamic=False) if compiled else _layer
    ref_out, ref_res = fn(n, lin, x.clone(), r.clone())
    assert tpu_rmsnorm._pair(n, lin, False)
    calls = _spy_paired_ops(monkeypatch, n)
    torch._dynamo.reset()
    fn = torch.compile(_layer, fullgraph=True, dynamic=False) if compiled else _layer
    got_out, got_res = fn(n, lin, x.clone(), r.clone())
    # Without this, an unpaired run would also pass the compares below.
    assert calls == ["fused_add_rms_norm_quant", "prequantized_matmul"]
    assert getattr(lin, PREQUANT_ATTR).value is None, (
        "the linear must consume the stash"
    )
    assert torch.equal(got_res.cpu(), ref_res.cpu())
    d = (got_out.cpu().view(torch.int16) != ref_out.cpu().view(torch.int16)).sum()
    assert int(d) == 0


def test_decode_rows_keep_old_path(installed):
    n, lin = _norm(), _Linear()
    assert tpu_rmsnorm._pair(n, lin, True)
    x = torch.randn(16, H).to(torch.bfloat16).to("tpu")
    n(x, x.clone())
    assert getattr(lin, PREQUANT_ATTR).value is None


def test_w8a16_buckets_are_not_paired(installed):
    n, lin = _norm(), _Linear()
    lin.quant_method.w8a16_max_rows = n._min_rows
    assert not tpu_rmsnorm._pair(n, lin, False)
    assert getattr(lin, PREQUANT_ATTR, None) is None


def test_compiled_first_uses_op_built_at_arming(installed, monkeypatch):
    """The consumer op is built by arming, not lazily under Dynamo (a Lock in
    the compiled region fails the capture): run the compiled forward first."""
    from vllm_torchtpu.layers.adapter import linear_common

    torch.manual_seed(9)
    torch._dynamo.reset()
    linear_common._prequantized_matmul_op = None
    n, lin = _norm(), _Linear()
    x = (0.7 * torch.randn(MIN_ROWS, H)).to(torch.bfloat16).to("tpu")
    r = (4 * torch.randn(MIN_ROWS, H)).to(torch.bfloat16).to("tpu")
    ref_out, ref_res = _layer(n, lin, x.clone(), r.clone())  # unpaired, eager
    linear_common._prequantized_matmul_op = None
    assert tpu_rmsnorm._pair(n, lin, False)
    assert linear_common._prequantized_matmul_op is not None
    calls = _spy_paired_ops(monkeypatch, n)
    fn = torch.compile(_layer, fullgraph=True, dynamic=False)
    got_out, got_res = fn(n, lin, x.clone(), r.clone())
    assert calls == ["fused_add_rms_norm_quant", "prequantized_matmul"]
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


def test_both_rows_branches_lift_the_same_named_inputs(installed):
    """The paired (rows >= the norm's `_min_rows`) and unpaired (decode) traces
    lift the same inputs under the same names, so a bucket can be handed
    between the traces.
    A norm that held the linear module would make Dynamo name the linear's
    weights through the norm on the paired side only."""
    layer = _Layer()
    assert tpu_rmsnorm._pair(
        layer.post_attention_layernorm, layer.mlp.gate_up_proj, False
    )
    names = {}
    targets = {}

    def capture(rows):
        def backend(gm, example_inputs):
            names[rows] = sorted(
                n.name for n in gm.graph.nodes if n.op == "placeholder"
            )
            targets[rows] = [
                str(n.target) for n in gm.graph.nodes if n.op == "call_function"
            ]
            return gm.forward

        return backend

    for rows in (16, MIN_ROWS):
        torch._dynamo.reset()
        x = torch.randn(rows, H).to(torch.bfloat16).to("tpu")
        fn = torch.compile(layer, backend=capture(rows), fullgraph=True, dynamic=False)
        fn(x, x.clone())
    strip = lambda ns: [n for n in ns if not n.startswith(("l_x_", "l_r_"))]  # noqa: E731
    assert strip(names[16]) == strip(names[MIN_ROWS])
    assert not any("prequant" in n for n in names[MIN_ROWS])
    # The MIN_ROWS trace takes the paired branch; the 16-row trace does not.
    assert any("fused_add_rmsnorm_quant" in t for t in targets[MIN_ROWS])
    assert not any("fused_add_rmsnorm_quant" in t for t in targets[16])


def _mla_wrapper(indexer: bool):
    """An MLA wrapper with only the attributes that ``arm_prequant`` reads.

    Args:
        indexer: Whether the wrapper has a sparse-attention indexer, which also
            reads the norm output ``y``.

    Returns:
        A ``VllmTPUMultiHeadLatentAttentionWrapper`` whose ``__init__`` did not
        run, holding an FP8 ``fused_qkv_a_proj``.
    """
    from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
        VllmTPUMultiHeadLatentAttentionWrapper as Wrapper,
    )

    w = Wrapper.__new__(Wrapper)
    torch.nn.Module.__init__(w)
    w.kimi_preprocess = None
    w.q_lora_rank = 1536
    w.fused_qkv_a_proj = _Linear()
    w.indexer = torch.nn.Module() if indexer else None
    w.g_proj = None
    return w


def _decoder_layer(*, moe=False, attn=True, indexer=False, sp_moe=False):
    """A decoder layer with the module names that ``arm_prequant`` walks.

    Args:
        moe: Whether the MLP has ``experts`` (a MoE layer).
        attn: Whether the layer has ``self_attn``, holding an MLA wrapper.
        indexer: Whether the MLA wrapper has an indexer.
        sp_moe: Value of ``use_sequence_parallel_moe``.

    Returns:
        A module with ``input_layernorm``, ``post_attention_layernorm`` and an
        ``mlp`` with an FP8 ``gate_up_proj``.
    """
    layer = torch.nn.Module()
    layer.input_layernorm = _norm()
    layer.post_attention_layernorm = _norm()
    if attn:
        layer.self_attn = torch.nn.Module()
        layer.self_attn.mla_attn = _mla_wrapper(indexer)
    layer.mlp = torch.nn.Module()
    layer.mlp.gate_up_proj = _Linear()
    if moe:
        layer.mlp.experts = torch.nn.Module()
    layer.use_sequence_parallel_moe = sp_moe
    return layer


def test_arm_prequant_pairs_by_layer_kind(installed):
    """Pairs made per layer kind, out of 3 eligible pairs in 4 layers.

    - Dense layer: input_layernorm -> fused_qkv_a_proj (no indexer, so y is not
      written) and post_attention_layernorm -> gate_up_proj.
    - MoE layer with an indexer: only input_layernorm -> fused_qkv_a_proj, with
      y written. The router reads y, so the post-attention norm is not paired.
    - A layer with use_sequence_parallel_moe set and a layer without
      self_attn: no pair.
    """
    dense = _decoder_layer()
    moe = _decoder_layer(moe=True, indexer=True)
    sp_moe = _decoder_layer(sp_moe=True)
    no_attn = _decoder_layer(attn=False)
    model = torch.nn.ModuleList([dense, moe, sp_moe, no_attn])

    assert tpu_rmsnorm.arm_prequant(model) == 3

    def slot(linear):
        return getattr(linear, PREQUANT_ATTR, None)

    qkv = dense.self_attn.mla_attn.fused_qkv_a_proj
    assert slot(qkv) is not None and dense.input_layernorm._prequant_slot is slot(qkv)
    eps = dense.input_layernorm.variance_epsilon
    assert dense.input_layernorm._op_quant is tpu_rmsnorm._get_quant_op(eps, False)
    gate_up = dense.mlp.gate_up_proj
    assert slot(gate_up) is not None
    assert dense.post_attention_layernorm._prequant_slot is slot(gate_up)

    qkv = moe.self_attn.mla_attn.fused_qkv_a_proj
    assert slot(qkv) is not None and moe.input_layernorm._prequant_slot is slot(qkv)
    assert moe.input_layernorm._op_quant is tpu_rmsnorm._get_quant_op(eps, True)
    assert slot(moe.mlp.gate_up_proj) is None
    assert moe.post_attention_layernorm._prequant_slot is None

    for layer in (sp_moe, no_attn):
        assert layer.input_layernorm._prequant_slot is None
        assert layer.post_attention_layernorm._prequant_slot is None
        assert slot(layer.mlp.gate_up_proj) is None
    assert slot(sp_moe.self_attn.mla_attn.fused_qkv_a_proj) is None


def test_lora_wrapped_linear_is_not_paired(installed):
    """A LoRA wrapper forwards quant_method, weight and weight_scale to its
    base_layer, so the FP8 check alone would pass. apply() receives the
    base_layer, which would never see a slot set on the wrapper, and the LoRA
    delta reads y, so the wrapper is not paired."""
    from vllm.lora.layers import BaseLayerWithLoRA

    n = _norm()
    wrapper = BaseLayerWithLoRA.__new__(BaseLayerWithLoRA)
    torch.nn.Module.__init__(wrapper)
    wrapper.base_layer = _Linear()
    assert isinstance(wrapper.quant_method, VllmFp8LinearMethodTPU)
    assert not tpu_rmsnorm._pair(n, wrapper, False)
    assert getattr(wrapper.base_layer, PREQUANT_ATTR, None) is None
    assert n._prequant_slot is None


def _transformed_layer(n, lin, x, r):
    """A layer that scales the norm output before the linear, like a decoder
    layer with an adaptive norm condition. Returns the linear's input too."""
    y, res = n(x, r)
    z = y * 1.5
    return lin(z), z, res


@pytest.mark.parametrize("compiled", [False, True])
def test_linear_with_transformed_input_quantizes_its_own_input(
    installed, monkeypatch, compiled
):
    """The linear uses the norm's (y_q, scale) only when its input is y itself.
    For another tensor it clears the slot and quantizes that tensor."""
    torch.manual_seed(11)
    torch._dynamo.reset()
    n, lin = _norm(), _Linear()
    x = (0.7 * torch.randn(MIN_ROWS, H)).to(torch.bfloat16).to("tpu")
    r = (4 * torch.randn(MIN_ROWS, H)).to(torch.bfloat16).to("tpu")
    assert tpu_rmsnorm._pair(n, lin, True)
    calls = _spy_paired_ops(monkeypatch, n)
    fn = _transformed_layer
    if compiled:
        fn = torch.compile(_transformed_layer, fullgraph=True, dynamic=False)
    got, z, _ = fn(n, lin, x, r)
    assert calls == ["fused_add_rms_norm_quant"]
    assert getattr(lin, PREQUANT_ATTR).value is None
    # The slot is empty now, so this call quantizes z on the unpaired path.
    ref = lin(z)
    assert torch.equal(got.cpu(), ref.cpu())


@pytest.mark.parametrize("emit_y", [False, True])
def test_pairing_follows_supports_quant(installed, emit_y):
    """At hidden 7168 the quantizing kernel fits VMEM without y and not with
    it (supports_quant), so only the pair that does not write y is made."""
    n, lin = _norm(7168), _Linear(7168)
    assert n._pallas_ok
    assert tpu_rmsnorm._pair(n, lin, emit_y) == (not emit_y)


def test_platform_priority_makes_no_pair(vllm_config_context, monkeypatch):
    """Under the TPU platform's default priority (``tpu`` first) the norm keeps
    vLLM's path, so it is not paired."""
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    monkeypatch.setattr(tpu_rmsnorm.envs, "TPU_FUSED_ADD_RMSNORM", True)
    monkeypatch.setitem(op_registry_oot, RMSNorm.__name__, tpu_rmsnorm.TpuRMSNorm)
    priority = TpuPlatform.get_default_ir_op_priority(vllm_config=None)
    with ir.ops.fused_add_rms_norm.set_priority(priority.fused_add_rms_norm):
        n = _norm()
    lin = _Linear()
    assert not tpu_rmsnorm._pair(n, lin, False)
    assert getattr(lin, PREQUANT_ATTR, None) is None
