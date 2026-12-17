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
"""The fused GDN gated norm + FP8 quantization on a real GDN layer: what
install and install_if_supported accept and refuse, and that the fused gated
norm followed by out_proj matches RMSNormGated followed by the fp8 linear.
The torch<->JAX op bridge runs the JAX functions on the host."""

import functools
import inspect
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from einops import rearrange
from torch._subclasses.fake_tensor import FakeTensorMode
from vllm.model_executor.layers import linear as linear_mod
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTensorSym,
    kFp8DynamicTokenSym,
)
from vllm.model_executor.model_loader import base_loader

from vllm_torchtpu import tpu_info
from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor
from vllm_torchtpu.layers.adapter import linear_common
from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op
from vllm_torchtpu.models.qwen3_5 import hooks
from vllm_torchtpu.models.qwen3_5.kernels import gated_norm_quant as gnq
from vllm_torchtpu.models.qwen3_5.ops import gated_norm_quant_op

pytestmark = pytest.mark.cpu_test

_TO_JAX = {
    torch.bfloat16: jnp.bfloat16,
    torch.float32: jnp.float32,
    torch.float8_e4m3fn: jnp.float8_e4m3fn,
    torch.uint8: jnp.uint8,
}
_TO_TORCH = {jnp.dtype(v): k for k, v in _TO_JAX.items()}


class _HostOp:
    """`pallas.jax_op` stand-in that runs the JAX function on CPU arrays."""

    def __init__(self, name, fn):
        self.fn = fn

    def register_fake(self, fake):
        pass

    def __call__(self, *args):
        # Static arguments (main's quantized matmul takes its W8A16 row cap as
        # an int) pass through unchanged.
        arrays = [
            jnp.asarray(a.detach().float().numpy(), dtype=_TO_JAX[a.dtype])
            if isinstance(a, torch.Tensor)
            else a
            for a in args
        ]
        return jax.tree.map(
            lambda a: torch.from_numpy(np.asarray(a, np.float32)).to(
                _TO_TORCH[a.dtype]
            ),
            self.fn(*arrays),
        )


@pytest.fixture
def host_ops(monkeypatch):
    """Call after constructing the layer, whose own ops stay mocked."""
    monkeypatch.setattr(gated_norm_quant_op, "_norm_quant_ops", {})
    monkeypatch.setattr(linear_common, "_quantized_matmul_kernel_op", None)
    monkeypatch.setattr(fp8_linear_op, "_ops", {})
    monkeypatch.setattr(
        gnq,
        "gated_norm_quant",
        functools.partial(gnq.gated_norm_quant, interpret=True),
    )

    def use_host_ops():
        # Only these modules' bindings: a module first imported during a test
        # (one that builds a pallas op at import) must keep the real jax_op.
        for module in (gated_norm_quant_op, linear_common, fp8_linear_op):
            monkeypatch.setattr(module, "pallas", SimpleNamespace(jax_op=_HostOp))

    with jax.default_device(jax.devices("cpu")[0]):
        yield use_host_ops


def _loaded_gdn(make_gdn_attention, host_ops, quantization="fp8_channel", tp_size=1):
    attention, _ = make_gdn_attention(tp_size, 0, quantization)
    host_ops()
    out_proj = attention.out_proj
    generator = torch.Generator().manual_seed(0)
    weight = torch.randint(-16, 17, out_proj.weight.shape, generator=generator)
    out_proj.weight.data.copy_((weight / 16).to(out_proj.weight.dtype))
    if quantization != "bf16":
        out_proj.weight_scale.data.fill_(0.02)
    out_proj.quant_method.process_weights_after_loading(out_proj)
    attention.norm.weight.data.copy_(
        1 + 0.1 * torch.randn(attention.norm.weight.shape, generator=generator)
    )
    return attention


def _gdn_outputs(attention, tokens=16, seed=1):
    generator = torch.Generator().manual_seed(seed)
    shape = (tokens, attention.num_v_heads // attention.tp_size, attention.head_v_dim)
    core = (3 * torch.randn(shape, generator=generator)).to(torch.bfloat16)
    z = torch.randn(shape, generator=generator).to(torch.bfloat16)
    return core, z


# A block-quantized checkpoint is requantized per channel at load.
@pytest.mark.parametrize("quantization", ["fp8_channel", "fp8_block"])
def test_install_marks_every_gdn_layer(
    make_gdn_attention, host_ops, monkeypatch, quantization
):
    attention = _loaded_gdn(make_gdn_attention, host_ops, quantization)
    assert attention._fused_gdn_gated_rms_norm is None
    logged = []
    monkeypatch.setattr(
        gated_norm_quant_op,
        "logger",
        SimpleNamespace(info=lambda msg, *args: logged.append(msg % args)),
    )
    assert gated_norm_quant_op.install(torch.nn.ModuleList([attention])) == 1
    hook = attention._fused_gdn_gated_rms_norm
    assert hook is gated_norm_quant_op.fused_gdn_gated_rms_norm
    # The line the measured legs' logs are read for.
    assert logged == [
        "[GDN] 1 layers run the gated norm and out_proj fp8 quantization as one kernel"
    ]


def test_the_gdn_layer_loads_no_qwen3_5_module():
    """The GDN layer is shared by Qwen3-Next and every GDN model: importing it
    loads nothing from the Qwen3.5 folder, whose rule sets the layer's fused
    gated norm hook after loading."""
    code = (
        "import sys\n"
        "import vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op\n"
        "print(sorted(m for m in sys.modules "
        "if m.startswith('vllm_torchtpu.models.qwen3_5')))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().splitlines()[-1] == "[]"


def _block_scales(attention):
    out_proj = attention.out_proj
    out_proj.weight_scale = torch.nn.Parameter(
        torch.ones(1, out_proj.weight.shape[0] // 128, 1, out_proj.weight.shape[1]),
        requires_grad=False,
    )


def _sigmoid_gate(attention):
    attention.norm.activation = "sigmoid"


def _w8a16(attention):
    attention.out_proj.quant_method.w8a16_max_rows = 64


class _BF16OnlyMethod:
    """A linear method that cannot take pre-quantized rows."""


def _bf16_only_method(attention):
    attention.out_proj.quant_method = _BF16OnlyMethod()


def _bias(attention):
    attention.out_proj.bias = torch.nn.Parameter(
        torch.zeros(attention.out_proj.weight.shape[1]), requires_grad=False
    )


@pytest.mark.parametrize(
    "quantization, edit, reason",
    [
        ("bf16", None, "not float8_e4m3fn"),
        ("fp8_channel", _block_scales, "not per-channel"),
        ("fp8_channel", _sigmoid_gate, "gates with sigmoid"),
        ("fp8_channel", _bias, "has a bias"),
        ("fp8_channel", _w8a16, "does not serve pre-quantized rows .* W8A16"),
        ("fp8_channel", _bf16_only_method, "_BF16OnlyMethod cannot take"),
    ],
)
def test_install_refuses_an_unsupported_layer(
    make_gdn_attention, host_ops, quantization, edit, reason
):
    attention = _loaded_gdn(make_gdn_attention, host_ops, quantization)
    if edit is not None:
        edit(attention)
    with pytest.raises(NotImplementedError, match=reason):
        gated_norm_quant_op.install(torch.nn.ModuleList([attention]))
    assert attention._fused_gdn_gated_rms_norm is None


@pytest.mark.parametrize(
    "quantization, edit",
    [
        ("bf16", None),
        ("fp8_channel", _block_scales),
        ("fp8_channel", _sigmoid_gate),
        ("fp8_channel", _bias),
        ("fp8_channel", _w8a16),
        ("fp8_channel", _bf16_only_method),
    ],
)
def test_install_if_supported_keeps_an_unsupported_layer_unfused(
    make_gdn_attention, host_ops, quantization, edit
):
    attention = _loaded_gdn(make_gdn_attention, host_ops, quantization)
    if edit is not None:
        edit(attention)
    assert (
        gated_norm_quant_op.install_if_supported(torch.nn.ModuleList([attention])) == 0
    )
    assert attention._fused_gdn_gated_rms_norm is None


def test_install_if_supported_routes_a_supported_model(make_gdn_attention, host_ops):
    attention = _loaded_gdn(make_gdn_attention, host_ops)
    assert (
        gated_norm_quant_op.install_if_supported(torch.nn.ModuleList([attention])) == 1
    )
    assert attention._fused_gdn_gated_rms_norm is not None


def test_install_if_supported_skips_a_model_without_gdn(host_ops):
    assert gated_norm_quant_op.install_if_supported(torch.nn.Linear(2, 2)) == 0


def test_install_refuses_a_model_without_gdn(host_ops):
    with pytest.raises(NotImplementedError, match="no gated-delta-net layer"):
        gated_norm_quant_op.install(torch.nn.Linear(2, 2))


def test_fused_gated_norm_and_out_proj_match_norm_then_linear(
    make_gdn_attention, host_ops, monkeypatch
):
    """The layer flattens z before the hook, so a 3D z (the pooled PCP op's)
    and a 2D z (the input projection's) take the same path. That path runs
    the kernel's op, and out_proj contracts its rows with the pre-quantized
    matmul, never the quantizing one."""
    attention = _loaded_gdn(make_gdn_attention, host_ops)
    core, z = _gdn_outputs(attention)
    want = attention._apply_output_projection(core, z, core.shape[0])
    gated_norm_quant_op.install(torch.nn.ModuleList([attention]))
    eps = float(attention.norm.eps)
    norm_quant_op = gated_norm_quant_op._norm_quant_ops[eps]
    calls = []

    def counted(*args):
        calls.append(args[0].shape)
        return norm_quant_op(*args)

    monkeypatch.setitem(gated_norm_quant_op._norm_quant_ops, eps, counted)
    matmuls = []
    prequant_matmul = fp8_linear_op._ops["matmul"]
    quantizing_matmul = linear_common._get_quantized_matmul_op()

    def counted_prequant(*args):
        matmuls.append("pre-quantized")
        return prequant_matmul(*args)

    def counted_quantizing(*args):
        matmuls.append("quantizing")
        return quantizing_matmul(*args)

    monkeypatch.setitem(fp8_linear_op._ops, "matmul", counted_prequant)
    monkeypatch.setattr(
        linear_common, "_quantized_matmul_kernel_op", counted_quantizing
    )
    got_3d = attention._apply_output_projection(core, z, core.shape[0])
    # With 32 value heads (4096 columns) the default tiles at 16 rows or more
    # never meet the 2D-gate kernel's block rule, so the 2D gate is reshaped
    # and runs the 3D kernel; test_qwen3_5_gated_norm_quant.py tests the 2D
    # kernel itself.
    got_2d = attention._apply_output_projection(
        core, z.reshape(core.shape[0], -1), core.shape[0]
    )
    assert got_3d.dtype == want.dtype
    assert got_2d.dtype == want.dtype
    # The kernel rounds the normed rows to bf16 before quantizing, as
    # RMSNormGated returns them, so the fp8 rows and the result are the same.
    torch.testing.assert_close(got_3d, want, rtol=0, atol=0)
    torch.testing.assert_close(got_2d, want, rtol=0, atol=0)
    # Both calls went through the hook to the kernel's op. A hook set on an
    # attribute the layer does not read would leave RMSNormGated running,
    # with the same output and nothing else failing.
    assert calls == [core.shape, core.shape]
    # out_proj took the kernel's rows as they are. An FP8 linear that
    # dequantized and re-quantized them would give the same output while
    # redoing the quantization the kernel exists to remove.
    assert matmuls == ["pre-quantized", "pre-quantized"]


def test_out_proj_all_reduces_the_fused_rows_under_tp(
    make_gdn_attention, host_ops, monkeypatch
):
    """out_proj (vLLM's RowParallelLinear) all-reduces the contraction of the
    hook's rows, once, as it does for the unfused path; the hook does not."""
    attention = _loaded_gdn(make_gdn_attention, host_ops, tp_size=2)
    reduced = []

    def all_reduce(x):
        reduced.append(x)
        return 2 * x

    monkeypatch.setattr(linear_mod, "tensor_model_parallel_all_reduce", all_reduce)
    core, z = _gdn_outputs(attention)
    want = attention._apply_output_projection(core, z, core.shape[0])
    gated_norm_quant_op.install(torch.nn.ModuleList([attention]))
    out = attention._apply_output_projection(core, z, core.shape[0])
    assert len(reduced) == 2
    torch.testing.assert_close(out, 2 * reduced[1], rtol=0, atol=0)
    torch.testing.assert_close(out, want, rtol=0, atol=0)


def test_the_hook_returns_out_projs_input_pre_quantized(make_gdn_attention, host_ops):
    """Called with upstream's arguments, the hook returns vLLM's
    QuantizedActivation: the rows the fp8 linear would quantize from
    RMSNormGated's output (their bits as uint8) and their scales, keyed as
    per-token dynamic fp8."""
    attention = _loaded_gdn(make_gdn_attention, host_ops)
    gated_norm_quant_op.install(torch.nn.ModuleList([attention]))
    core, z = _gdn_outputs(attention)
    rows = core.shape[0]
    x = core.reshape(rows, -1)
    norm = attention.norm
    got = attention._fused_gdn_gated_rms_norm(
        x=x,
        z=z.reshape(rows, -1),
        weight=norm.weight,
        out=x,
        out_proj=attention.out_proj,
        eps=norm.eps,
        num_v_heads=core.shape[1],
        head_v_dim=core.shape[2],
        norm_before_gate=norm.norm_before_gate,
        activation=norm.activation,
    )
    assert isinstance(got, QuantizedActivation)
    assert got.quant_key == kFp8DynamicTokenSym
    assert (got.orig_dtype, got.orig_shape) == (x.dtype, x.shape)
    assert (got.data.dtype, got.data.shape) == (torch.uint8, x.shape)
    assert (got.scale.dtype, got.scale.shape) == (torch.float32, (rows, 1))
    with torch.no_grad():
        normed = norm(core, z).reshape(rows, -1).float().numpy()
    want_q, want_s = quantize_tensor(
        jnp.asarray(normed, jnp.bfloat16), jnp.float8_e4m3fn
    )
    np.testing.assert_array_equal(
        got.data.numpy(), np.asarray(jax.lax.bitcast_convert_type(want_q, jnp.uint8))
    )
    np.testing.assert_array_equal(got.scale.numpy(), np.asarray(want_s, np.float32))


def test_the_fp8_linear_refuses_a_pre_quantized_activation_of_another_key(
    make_gdn_attention, host_ops
):
    attention = _loaded_gdn(make_gdn_attention, host_ops)
    out_proj = attention.out_proj
    rows, cols = 16, out_proj.weight.shape[0]
    wrong = QuantizedActivation(
        data=torch.zeros(rows, cols, dtype=torch.uint8),
        scale=torch.ones(1, dtype=torch.float32),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((rows, cols)),
        quant_key=kFp8DynamicTensorSym,
    )
    with pytest.raises(AssertionError, match="input_quant_key"):
        out_proj.quant_method.apply(out_proj, wrong)


def test_norm_then_linear_is_unchanged_without_install(make_gdn_attention, host_ops):
    attention = _loaded_gdn(make_gdn_attention, host_ops)
    core, z = _gdn_outputs(attention)
    normed = rearrange(attention.norm(core, z), "... h d -> ... (h d)")
    want, _ = attention.out_proj(normed)
    torch.testing.assert_close(
        attention._apply_output_projection(core, z, core.shape[0]), want
    )


@pytest.mark.parametrize("rows, uses_kernel", [(8, False), (16, True)])
def test_steps_below_16_rows_run_the_reference(
    host_ops, monkeypatch, rows, uses_kernel
):
    """A step of fewer than 16 rows (MIN_ROWS; small decode steps) runs the JAX
    reference inside the gated norm + quantization op, and a 16-row step runs
    the kernel. The op is traced for its shapes only."""
    host_ops()
    paths: list[str] = []
    kernel, reference = gnq.gated_norm_quant, gnq.reference

    def tracked_kernel(*args, **kwargs):
        paths.append("kernel")
        return kernel(*args, **kwargs)

    def tracked_reference(*args, **kwargs):
        paths.append("reference")
        return reference(*args, **kwargs)

    monkeypatch.setattr(gnq, "gated_norm_quant", tracked_kernel)
    monkeypatch.setattr(gnq, "reference", tracked_reference)
    gated_norm_quant_op._build_ops(1e-6)

    heads, dim = 2, 128
    o = jax.ShapeDtypeStruct((rows, heads, dim), jnp.bfloat16)
    z = jax.ShapeDtypeStruct((rows, heads * dim), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((dim,), jnp.float32)
    q, s = jax.eval_shape(gated_norm_quant_op._norm_quant_ops[1e-6].fn, o, z, w)
    assert paths == ["kernel" if uses_kernel else "reference"]
    assert (q.shape, q.dtype) == ((rows, heads * dim), jnp.uint8)
    assert (s.shape, s.dtype) == ((rows, 1), jnp.float32)


def test_prequant_matmul_equals_the_quantizing_matmul():
    """The fp8 linear's contraction of pre-quantized rows (their bits as
    uint8, as the hook returns them) equals its own quantizing matmul."""
    generator = torch.Generator().manual_seed(3)
    x = jnp.asarray(torch.randn(16, 256, generator=generator).numpy(), jnp.bfloat16)
    w_q = jnp.asarray(
        (0.05 * torch.randn(256, 96, generator=generator)).numpy(), jnp.float8_e4m3fn
    )
    w_s = jnp.full((96,), 0.02, jnp.float32)
    x_q, x_s = quantize_tensor(x, jnp.float8_e4m3fn)
    x_bits = jax.lax.bitcast_convert_type(x_q, jnp.uint8)
    np.testing.assert_array_equal(
        np.asarray(
            fp8_linear_op._prequantized_fp8_matmul_jax(x_bits, x_s, w_q, w_s),
            np.float32,
        ),
        np.asarray(linear_common._quantized_matmul_jax(x, w_q, w_s), np.float32),
    )


def test_build_ops_registers_with_the_real_op_bridge(monkeypatch):
    """`pallas.jax_op` validates the JAX function's signature, including its
    return annotation, at registration; the host stand-in above does not."""
    # _build_ops names the op by how many it holds
    # (gdn_gated_norm_quant_{len(_norm_quant_ops)}) and torch's op registry
    # lasts the whole session; the other tests start from an empty dict, so 901
    # placeholders give this one a name they never reach. The fp8 linear's own
    # ops are registered once by their module, not here.
    monkeypatch.setattr(
        gated_norm_quant_op,
        "_norm_quant_ops",
        {("unused", i): None for i in range(901)},
    )
    monkeypatch.setattr(fp8_linear_op, "register_fp8_linear_ops", lambda: None)
    gated_norm_quant_op._build_ops(1e-6)
    op = gated_norm_quant_op._norm_quant_ops[1e-6]
    rows, value_dim, head_dim = 24, 4 * 128, 128
    with FakeTensorMode():
        q, scale = op(
            # x as fused_gdn_gated_rms_norm passes it: [rows, heads, dim].
            torch.empty(rows, value_dim // head_dim, head_dim, dtype=torch.bfloat16),
            torch.empty(rows, value_dim, dtype=torch.bfloat16),
            torch.empty(head_dim, dtype=torch.float32),
        )
    assert (q.shape, q.dtype) == ((rows, value_dim), torch.uint8)
    assert (scale.shape, scale.dtype) == ((rows, 1), torch.float32)


QWEN35 = ["Qwen3_5MoeForConditionalGeneration"]
# Qwen3.5-397B-A17B's text config (the measured checkpoint) and
# Qwen3.5-35B-A3B's (the model main's integration checks serve).
SHAPE_397B = {"num_experts": 512, "hidden_size": 4096, "num_hidden_layers": 60}
SHAPE_35B = {"num_experts": 256, "hidden_size": 2048, "num_hidden_layers": 40}


def _model_config(architectures, shape):
    return SimpleNamespace(
        architecture=architectures[0],
        architectures=architectures,
        hf_text_config=SimpleNamespace(**shape),
    )


@pytest.mark.parametrize("on", [True, False])
def test_a_loaded_model_routes_when_the_engines_rule_holds(monkeypatch, on):
    """The loader's routing reads the rule from the engine config the model is
    loaded under and routes only when it holds (here with the setting unset,
    so a layer the kernel cannot serve would not raise)."""
    engine = _entry_decode_leg(lora=False)
    monkeypatch.setattr(gated_norm_quant_op, "get_current_vllm_config", lambda: engine)
    rule = Mock(return_value=on)
    monkeypatch.setattr(hooks, "fused_gdn_norm_quant", rule)
    install = Mock(return_value=3)
    monkeypatch.setattr(gated_norm_quant_op, "install_if_supported", install)
    model = torch.nn.Linear(2, 2)
    got = gated_norm_quant_op.route_loaded_model(model)
    rule.assert_called_once_with(engine)
    if on:
        install.assert_called_once_with(model, strict=False)
        assert got == 3
    else:
        install.assert_not_called()
        assert got == 0


@pytest.mark.parametrize(
    "architectures, shape, installs",
    [
        (None, None, False),
        (["Qwen3NextForCausalLM"], SHAPE_397B, False),
        (QWEN35, SHAPE_35B, True),
        (QWEN35, SHAPE_397B, True),
    ],
)
def test_the_patch_installs_the_routing_for_qwen3_5_engines_only(
    monkeypatch, architectures, shape, installs
):
    """The registered patch installs the post-load routing in every Qwen3.5
    engine and completes (None); any other config installs nothing and stays
    eligible for the next stage (False)."""
    after_loading = Mock()
    monkeypatch.setattr(gated_norm_quant_op, "install_after_loading", after_loading)
    model_config = (
        None if architectures is None else _model_config(architectures, shape)
    )
    got = hooks.maybe_install_fused_gdn_norm_quant(model_config)
    assert got is (None if installs else False)
    assert after_loading.called is installs


def _entry_decode_leg(lora, setting=None):
    """A validation entry's decode leg (397B on TPU7x, TP8 + DCP4), with or
    without LoRA and with ``fused_gdn_norm_quant`` unset or set, as the rule
    reads it."""
    return SimpleNamespace(
        model_config=_model_config(QWEN35, SHAPE_397B),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=4,
        ),
        kv_transfer_config=SimpleNamespace(kv_role="kv_consumer"),
        lora_config=SimpleNamespace(max_loras=1) if lora else None,
        speculative_config=None,
        additional_config=(
            {} if setting is None else {"qwen3_5": {"fused_gdn_norm_quant": setting}}
        ),
    )


@pytest.mark.parametrize("lora", [False, True])
def test_a_lora_engine_keeps_rmsnormgated_and_out_proj(
    make_gdn_attention, host_ops, monkeypatch, lora
):
    """On an entry's decode leg the loaded GDN layer is routed; with LoRA it
    keeps RMSNormGated + out_proj, because the LoRA layer vLLM wraps around
    out_proj after loading cannot read the fused gated norm's FP8 rows."""
    monkeypatch.setattr(tpu_info, "get_tpu_type", lambda: "tpu7x-8")
    attention = _loaded_gdn(make_gdn_attention, host_ops)
    engine = _entry_decode_leg(lora)
    monkeypatch.setattr(gated_norm_quant_op, "get_current_vllm_config", lambda: engine)
    routed = gated_norm_quant_op.route_loaded_model(torch.nn.ModuleList([attention]))
    assert routed == (0 if lora else 1)
    expected = None if lora else gated_norm_quant_op.fused_gdn_gated_rms_norm
    assert attention._fused_gdn_gated_rms_norm is expected


def test_the_loader_routes_every_model_after_its_weights_are_processed(monkeypatch):
    """install_after_loading wraps vLLM's post-processing once: each model the
    loader finishes is processed first, then routed with the loader's config."""
    calls = []

    def process(model, model_config, target_device):
        calls.append(("process", model, model_config, target_device))

    monkeypatch.setattr(base_loader, "process_weights_after_loading", process)
    monkeypatch.setattr(
        gated_norm_quant_op,
        "route_loaded_model",
        lambda model: calls.append(("route", model)),
    )
    gated_norm_quant_op.install_after_loading()
    wrapped = base_loader.process_weights_after_loading
    gated_norm_quant_op.install_after_loading()
    assert base_loader.process_weights_after_loading is wrapped
    model, model_config, device = object(), object(), torch.device("cpu")
    base_loader.process_weights_after_loading(model, model_config, device)
    assert calls == [("process", model, model_config, device), ("route", model)]


def test_vllms_loader_calls_the_post_processing_by_its_module_name():
    """The routing replaces ``base_loader.process_weights_after_loading``; vLLM's
    loader looks that name up in its module when it loads a model (under its
    tracing decorator)."""
    load_model = inspect.unwrap(base_loader.BaseModelLoader.load_model)
    assert "process_weights_after_loading" in load_model.__code__.co_names


def test_an_explicit_setting_refuses_a_gdn_layer_the_kernel_cannot_serve(
    make_gdn_attention, host_ops, monkeypatch
):
    """With fused_gdn_norm_quant set to true, a GDN layer the kernel cannot
    serve (here a BF16 out_proj) raises at load, naming the layer and the
    reason; with the setting unset (the default turns the kernel on at an
    entry's leg) the same layer keeps RMSNormGated + out_proj."""
    monkeypatch.setattr(tpu_info, "get_tpu_type", lambda: "tpu7x-8")
    attention = _loaded_gdn(make_gdn_attention, host_ops, quantization="bf16")
    model = torch.nn.ModuleList([attention])
    explicit = _entry_decode_leg(lora=False, setting=True)
    monkeypatch.setattr(
        gated_norm_quant_op, "get_current_vllm_config", lambda: explicit
    )
    with pytest.raises(
        NotImplementedError, match="fused_gdn_norm_quant'] is true"
    ) as e:
        gated_norm_quant_op.route_loaded_model(model)
    assert attention.prefix in str(e.value) and "not float8_e4m3fn" in str(e.value)
    assert attention._fused_gdn_gated_rms_norm is None

    default = _entry_decode_leg(lora=False)
    monkeypatch.setattr(gated_norm_quant_op, "get_current_vllm_config", lambda: default)
    assert gated_norm_quant_op.route_loaded_model(model) == 0
    assert attention._fused_gdn_gated_rms_norm is None


def test_an_explicit_setting_leaves_a_model_without_gdn_layers_alone(monkeypatch):
    """A pipeline stage or a draft without GDN layers is not an error under
    fused_gdn_norm_quant: true: nothing is routed."""
    explicit = _entry_decode_leg(lora=False, setting=True)
    monkeypatch.setattr(
        gated_norm_quant_op, "get_current_vllm_config", lambda: explicit
    )
    assert gated_norm_quant_op.route_loaded_model(torch.nn.Linear(2, 2)) == 0


@pytest.mark.parametrize(
    "lora, setting, refused",
    [(True, True, True), (True, None, False), (False, True, False)],
)
def test_the_config_hook_refuses_the_gdn_setting_with_lora_at_engine_start(
    monkeypatch, lora, setting, refused
):
    """fused_gdn_norm_quant: true with LoRA is refused by the Qwen3.5 config
    hook, before any worker starts; unset with LoRA, or true without it,
    passes."""
    from vllm.model_executor.models.config import (
        Qwen3_5ForConditionalGenerationConfig,
    )

    monkeypatch.setattr(
        Qwen3_5ForConditionalGenerationConfig,
        "verify_and_update_config",
        staticmethod(lambda vllm_config: None),
    )
    engine = _entry_decode_leg(lora=lora, setting=setting)
    if refused:
        with pytest.raises(ValueError, match="LoRA"):
            hooks.TPUQwen35MoeConfig.verify_and_update_config(engine)
    else:
        hooks.TPUQwen35MoeConfig.verify_and_update_config(engine)
