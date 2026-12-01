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
install and install_if_supported accept and refuse, and that the fused output
projection matches RMSNormGated followed by the fp8 linear. The torch<->JAX op
bridge runs the JAX functions on the host."""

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
from vllm.model_executor.model_loader import base_loader

from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor
from vllm_torchtpu.layers.adapter import linear_common
from vllm_torchtpu.models.qwen3_5 import hooks
from vllm_torchtpu.models.qwen3_5.kernels import gated_norm_quant as gnq
from vllm_torchtpu.models.qwen3_5.ops import gated_norm_quant_op

pytestmark = pytest.mark.cpu_test

_TO_JAX = {
    torch.bfloat16: jnp.bfloat16,
    torch.float32: jnp.float32,
    torch.float8_e4m3fn: jnp.float8_e4m3fn,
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
    monkeypatch.setattr(gated_norm_quant_op, "_out_proj_ops", {})
    monkeypatch.setattr(linear_common, "_quantized_matmul_kernel_op", None)
    monkeypatch.setattr(
        gnq,
        "gated_norm_quant",
        functools.partial(gnq.gated_norm_quant, interpret=True),
    )

    def use_host_ops():
        # Only these modules' bindings: a module first imported during a test
        # (one that builds a pallas op at import) must keep the real jax_op.
        for module in (gated_norm_quant_op, linear_common):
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
    assert attention.fused_output_projection is None
    logged = []
    monkeypatch.setattr(
        gated_norm_quant_op,
        "logger",
        SimpleNamespace(info=lambda msg, *args: logged.append(msg % args)),
    )
    assert gated_norm_quant_op.install(torch.nn.ModuleList([attention])) == 1
    assert attention.fused_output_projection is gated_norm_quant_op.output_projection
    # The line the measured legs' logs are read for.
    assert logged == [
        "[GDN] 1 layers run the gated norm and out_proj fp8 quantization as one kernel"
    ]


def test_the_gdn_layer_loads_no_qwen3_5_module():
    """The GDN layer is shared by Qwen3-Next and every GDN model: importing it
    loads nothing from the Qwen3.5 folder, whose rule sets the layer's
    fused_output_projection after loading."""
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
        ("fp8_channel", _w8a16, "W8A16"),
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
    assert attention.fused_output_projection is None


@pytest.mark.parametrize(
    "quantization, edit",
    [
        ("bf16", None),
        ("fp8_channel", _block_scales),
        ("fp8_channel", _sigmoid_gate),
        ("fp8_channel", _bias),
        ("fp8_channel", _w8a16),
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
    assert attention.fused_output_projection is None


def test_install_if_supported_routes_a_supported_model(make_gdn_attention, host_ops):
    attention = _loaded_gdn(make_gdn_attention, host_ops)
    assert (
        gated_norm_quant_op.install_if_supported(torch.nn.ModuleList([attention])) == 1
    )
    assert attention.fused_output_projection is not None


@pytest.mark.parametrize("measured", [True, False])
def test_install_if_supported_routes_the_measured_value_heads_only(
    make_gdn_attention, host_ops, measured
):
    """With ``value_heads`` (``route_measured_model`` passes
    ``hooks.GDN_VALUE_HEADS``, the 397B legs' counts), a layer
    whose value heads per device are not listed keeps RMSNormGated + linear,
    whose output is main's, unchanged."""
    attention = _loaded_gdn(make_gdn_attention, host_ops)
    heads = attention.num_v_heads // attention.tp_size
    core, z = _gdn_outputs(attention)
    normed = rearrange(attention.norm(core, z), "... h d -> ... (h d)")
    want, _ = attention.out_proj(normed)
    routed = gated_norm_quant_op.install_if_supported(
        torch.nn.ModuleList([attention]),
        value_heads={heads} if measured else {heads + 1},
    )
    assert routed == int(measured)
    assert (attention.fused_output_projection is not None) is measured
    if not measured:
        got = attention._apply_output_projection(core, z, core.shape[0])
        assert torch.equal(got, want)


def test_install_if_supported_skips_a_model_without_gdn(host_ops):
    assert gated_norm_quant_op.install_if_supported(torch.nn.Linear(2, 2)) == 0


def test_install_refuses_a_model_without_gdn(host_ops):
    with pytest.raises(NotImplementedError, match="no gated-delta-net layer"):
        gated_norm_quant_op.install(torch.nn.Linear(2, 2))


def test_fused_output_projection_matches_norm_then_linear(make_gdn_attention, host_ops):
    attention = _loaded_gdn(make_gdn_attention, host_ops)
    core, z = _gdn_outputs(attention)
    want = attention._apply_output_projection(core, z, core.shape[0])
    gated_norm_quant_op.install(torch.nn.ModuleList([attention]))
    got_3d = attention._apply_output_projection(core, z, core.shape[0])
    got_2d = attention._apply_output_projection(
        core, z.reshape(core.shape[0], -1), core.shape[0]
    )
    assert got_3d.dtype == want.dtype
    assert got_2d.dtype == want.dtype
    # The kernel rounds the normed rows to bf16 before quantizing, as
    # RMSNormGated returns them, so the fp8 rows and the result are the same.
    torch.testing.assert_close(got_3d, want, rtol=0, atol=0)
    torch.testing.assert_close(got_2d, want, rtol=0, atol=0)


def test_fused_output_projection_all_reduces_under_tp(
    make_gdn_attention, host_ops, monkeypatch
):
    attention = _loaded_gdn(make_gdn_attention, host_ops, tp_size=2)
    gated_norm_quant_op.install(torch.nn.ModuleList([attention]))
    reduced = []

    def all_reduce(x):
        reduced.append(x)
        return 2 * x

    monkeypatch.setattr(
        gated_norm_quant_op, "tensor_model_parallel_all_reduce", all_reduce
    )
    core, z = _gdn_outputs(attention)
    out = attention._apply_output_projection(core, z, core.shape[0])
    assert len(reduced) == 1
    torch.testing.assert_close(out, 2 * reduced[0])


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
    reference inside the fused output projection op, and a 16-row step runs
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

    heads, dim, n = 2, 128, 256
    o = jax.ShapeDtypeStruct((rows, heads, dim), jnp.bfloat16)
    z = jax.ShapeDtypeStruct((rows, heads * dim), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((dim,), jnp.float32)
    jax.eval_shape(
        gated_norm_quant_op._out_proj_ops[1e-6].fn,
        o,
        z,
        w,
        jax.ShapeDtypeStruct((heads * dim, n), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((n,), jnp.float32),
    )
    assert paths == ["kernel" if uses_kernel else "reference"]


def test_prequant_matmul_equals_the_quantizing_matmul():
    generator = torch.Generator().manual_seed(3)
    x = jnp.asarray(torch.randn(16, 256, generator=generator).numpy(), jnp.bfloat16)
    w_q = jnp.asarray(
        (0.05 * torch.randn(256, 96, generator=generator)).numpy(), jnp.float8_e4m3fn
    )
    w_s = jnp.full((96,), 0.02, jnp.float32)
    x_q, x_s = quantize_tensor(x, jnp.float8_e4m3fn)
    np.testing.assert_array_equal(
        np.asarray(linear_common._prequant_matmul_jax(x_q, x_s, w_q, w_s), np.float32),
        np.asarray(linear_common._quantized_matmul_jax(x, w_q, w_s), np.float32),
    )


def test_build_ops_registers_with_the_real_op_bridge(monkeypatch):
    """`pallas.jax_op` validates the JAX function's signature, including its
    return annotation, at registration; the host stand-in above does not."""
    # _build_ops names the op by how many it holds
    # (gdn_gated_norm_out_proj_{len(_out_proj_ops)}) and torch's op registry
    # lasts the whole session; the other tests start from an empty dict, so 901
    # placeholders give this one a name they never reach.
    monkeypatch.setattr(
        gated_norm_quant_op, "_out_proj_ops", {("unused", i): None for i in range(901)}
    )
    gated_norm_quant_op._build_ops(1e-6)
    op = gated_norm_quant_op._out_proj_ops[1e-6]
    rows, value_dim, head_dim, hidden = 24, 4 * 128, 128, 256
    with FakeTensorMode():
        out = op(
            # core_attn_out as output_projection passes it: [rows, heads, dim].
            torch.empty(rows, value_dim // head_dim, head_dim, dtype=torch.bfloat16),
            torch.empty(rows, value_dim, dtype=torch.bfloat16),
            torch.empty(head_dim, dtype=torch.float32),
            torch.empty(value_dim, hidden, dtype=torch.float8_e4m3fn),
            torch.empty(hidden, dtype=torch.float32),
        )
    assert out.shape == (rows, hidden)
    assert out.dtype == torch.bfloat16


QWEN35 = ["Qwen3_5MoeForConditionalGeneration"]
# Qwen3.5-397B-A17B's text config (the measured checkpoint) and
# Qwen3.5-35B-A3B's (the model main's integration checks serve).
SHAPE_397B = {"num_experts": 512, "hidden_size": 4096, "num_hidden_layers": 60}
SHAPE_35B = {"num_experts": 256, "hidden_size": 2048, "num_hidden_layers": 40}


def _model_config(architectures, shape):
    return SimpleNamespace(
        architectures=architectures, hf_text_config=SimpleNamespace(**shape)
    )


RULE_CASES = [
    (None, None, "7x", False),
    (["Qwen3NextForCausalLM"], SHAPE_397B, "7x", False),
    (["Qwen3_5ForConditionalGeneration"], SHAPE_397B, "7x", False),
    (QWEN35, SHAPE_35B, "7x", False),
    (QWEN35, {**SHAPE_397B, "num_experts": 256}, "7x", False),
    (QWEN35, SHAPE_397B, "v6e", False),
    (QWEN35, SHAPE_397B, None, False),
    (QWEN35, SHAPE_397B, "7x", True),
]


@pytest.mark.parametrize("architectures, shape, chip, routed", RULE_CASES)
def test_loaded_models_route_where_measured_only(
    monkeypatch, architectures, shape, chip, routed
):
    monkeypatch.setattr(hooks, "_chip_family", lambda: chip)
    install = Mock(return_value=3)
    monkeypatch.setattr(gated_norm_quant_op, "install_if_supported", install)
    model = torch.nn.Linear(2, 2)
    model_config = (
        None if architectures is None else _model_config(architectures, shape)
    )
    got = gated_norm_quant_op.route_measured_model(model, model_config)
    if routed:
        install.assert_called_once_with(model, value_heads=hooks.GDN_VALUE_HEADS)
        assert got == 3
    else:
        install.assert_not_called()
        assert got == 0


@pytest.mark.parametrize("architectures, shape, chip, installs", RULE_CASES)
def test_the_rule_installs_the_routing_where_measured_only(
    monkeypatch, architectures, shape, chip, installs
):
    """The registered patch: the measured engine installs the post-load GDN
    routing and completes (None); any other config installs nothing and stays
    eligible for the next stage (False)."""
    monkeypatch.setattr(hooks, "_chip_family", lambda: chip)
    after_loading = Mock()
    monkeypatch.setattr(gated_norm_quant_op, "install_after_loading", after_loading)
    model_config = (
        None if architectures is None else _model_config(architectures, shape)
    )
    got = hooks.maybe_install_fused_gdn_norm_quant(model_config)
    assert got is (None if installs else False)
    assert after_loading.called is installs


def test_the_loader_routes_every_model_after_its_weights_are_processed(monkeypatch):
    """install_after_loading wraps vLLM's post-processing once: each model the
    loader finishes is processed first, then routed with the loader's config."""
    calls = []

    def process(model, model_config, target_device):
        calls.append(("process", model, model_config, target_device))

    monkeypatch.setattr(base_loader, "process_weights_after_loading", process)
    monkeypatch.setattr(
        gated_norm_quant_op,
        "route_measured_model",
        lambda model, model_config: calls.append(("route", model, model_config)),
    )
    gated_norm_quant_op.install_after_loading()
    wrapped = base_loader.process_weights_after_loading
    gated_norm_quant_op.install_after_loading()
    assert base_loader.process_weights_after_loading is wrapped
    model, model_config, device = object(), object(), torch.device("cpu")
    base_loader.process_weights_after_loading(model, model_config, device)
    assert calls == [
        ("process", model, model_config, device),
        ("route", model, model_config),
    ]


def test_vllms_loader_calls_the_post_processing_by_its_module_name():
    """The routing replaces ``base_loader.process_weights_after_loading``; vLLM's
    loader looks that name up in its module when it loads a model (under its
    tracing decorator)."""
    load_model = inspect.unwrap(base_loader.BaseModelLoader.load_model)
    assert "process_weights_after_loading" in load_model.__code__.co_names


def _gdn_layer(num_v_heads, tp_size):
    layer = Mock(spec=gated_norm_quant_op.QwenGatedDeltaNetAttention)
    layer.num_v_heads, layer.tp_size, layer.prefix = num_v_heads, tp_size, "gdn"
    return layer


@pytest.mark.parametrize(
    "num_v_heads, tp_size, routed",
    [
        (64, 1, True),
        (64, 2, True),
        (64, 8, True),
        # The 397B at TP4: not routed.
        (64, 4, False),
        # Qwen3.5-35B-A3B (32 value heads) at TP1 and TP4: routed by the value
        # heads alone; at TP2: not routed.
        (32, 1, True),
        (32, 4, True),
        (32, 2, False),
    ],
)
def test_install_if_supported_checks_only_the_value_heads(
    monkeypatch, num_v_heads, tp_size, routed
):
    """The value-head check alone (the model rule above keeps the 35B out:
    its TP1 and TP4 layers have the 397B's TP2 and TP8 head counts)."""
    monkeypatch.setattr(gated_norm_quant_op, "unsupported_reason", lambda layer: None)
    install = Mock(return_value=1)
    monkeypatch.setattr(gated_norm_quant_op, "install", install)
    layer = _gdn_layer(num_v_heads, tp_size)
    model = SimpleNamespace(modules=lambda: iter([layer]))
    got = gated_norm_quant_op.install_if_supported(
        model, value_heads=hooks.GDN_VALUE_HEADS
    )
    assert got == int(routed)
    assert install.called is routed
    # Without value_heads (install's other callers) the heads do not matter.
    install.reset_mock()
    assert gated_norm_quant_op.install_if_supported(model) == 1
