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
"""Gating, binding, fallback, and fullgraph tests for the RMSNorm+FP8 adapter."""

import contextlib
import inspect
from types import SimpleNamespace
from unittest import mock

import jax
import jax.experimental.pallas.tpu as pltpu
import pytest
import torch
from vllm import envs as vllm_envs
from vllm import ir
from vllm.compilation.backends import set_model_tag
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.config.lora import LoRAConfig
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.models.gemma4 import Gemma4DecoderLayer, Gemma4MLP

from vllm_torchtpu import tpu_info
from vllm_torchtpu.layers.adapter import rmsnorm_fp8 as adapter
from vllm_torchtpu.layers.adapter.ir_ops import TPU_IR_PROVIDER
from vllm_torchtpu.layers.adapter.linear_common import (
    KEEP_VLLM_LAYOUT_ATTR,
    WEIGHT_FLIPPED_ATTR,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

_GATE_UP_PREFIX = "model.layers.0.mlp.gate_up_proj"


def _v7x_vmem() -> int:
    return int(
        pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1).vmem_capacity_bytes
    )


def _cpu_vllm_config() -> VllmConfig:
    return VllmConfig(device_config=DeviceConfig(device="cpu"))


def _rms_norm(k: int, cls: type = RMSNorm, **kwargs) -> torch.nn.Module:
    with set_current_vllm_config(_cpu_vllm_config()):
        return cls(k, eps=1e-6, **kwargs)


def _rms_norm_priority(first: str):
    return ir.ops.rms_norm.set_priority(
        [first] if first == "native" else [first, "native"]
    )


def _fp8_linear(
    cls: type[torch.nn.Module],
    k: int,
    n_out: int,
    *,
    prefix: str = _GATE_UP_PREFIX,
    device: str = "meta",
) -> torch.nn.Module:
    """An FP8 linear in the post-load `(k, n)` layout, without vLLM's loader.

    `device="meta"` gives shape-only weights for tests that never run the layer.
    """
    lin = cls.__new__(cls)
    torch.nn.Module.__init__(lin)
    quant_method = VllmFp8LinearMethodTPU.__new__(VllmFp8LinearMethodTPU)
    quant_method.w8a16_max_rows = 0
    lin.quant_method = quant_method
    lin.prefix = prefix
    lin.gather_output = False
    lin.skip_bias_add = False
    lin.return_bias = True
    setattr(lin, WEIGHT_FLIPPED_ATTR, True)
    if device == "meta":
        weight = torch.empty((k, n_out), dtype=torch.float8_e4m3fn, device="meta")
        scale = torch.empty((n_out,), dtype=torch.float32, device="meta")
        bias = None
    else:
        weight = (torch.randn((k, n_out)) * 0.05).to(torch.float8_e4m3fn).to(device)
        scale = torch.full((n_out,), 0.04, dtype=torch.float32).to(device)
        bias = (torch.randn((n_out,)) * 0.01).to(torch.bfloat16).to(device)
    for name, value in (("weight", weight), ("weight_scale", scale), ("bias", bias)):
        param = (
            None if value is None else torch.nn.Parameter(value, requires_grad=False)
        )
        lin.register_parameter(name, param)
    return lin


class _ToyAttn(torch.nn.Module):
    def __init__(self, k: int, n_qkv: int, device: str):
        super().__init__()
        self.k = k
        self.qkv_proj = _fp8_linear(
            QKVParallelLinear,
            k,
            n_qkv,
            prefix="model.layers.0.self_attn.qkv_proj",
            device=device,
        )

    def forward(self, positions, hidden_states):
        del positions
        qkv, _ = self.qkv_proj(hidden_states)
        return qkv[..., : self.k]


class _ToyMLP(torch.nn.Module):
    def __init__(self, k: int, n_gate_up: int, device: str = "meta"):
        super().__init__()
        self.k = k
        self.gate_up_proj = _fp8_linear(
            MergedColumnParallelLinear, k, n_gate_up, device=device
        )

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        return gate_up[..., : self.k]


class _ToyLayer(torch.nn.Module):
    """`Gemma4DecoderLayer.forward` up to and including the MLP."""

    def __init__(self, k: int, n_qkv: int, n_gate_up: int, device: str):
        super().__init__()
        self.input_layernorm = _rms_norm(k).to(device)
        self.self_attn = _ToyAttn(k, n_qkv, device)
        self.pre_feedforward_layernorm = _rms_norm(k)
        # With unit gamma RMSNorm is idempotent, so normalizing twice would go
        # unnoticed.
        with torch.no_grad():
            self.pre_feedforward_layernorm.weight.copy_(torch.linspace(0.5, 1.5, k))
        self.pre_feedforward_layernorm.to(device)
        self.mlp = _ToyMLP(k, n_gate_up, device)

    def forward(self, positions, hidden_states):
        residual = hidden_states
        hidden_states = self.input_layernorm(residual)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states = hidden_states + residual
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return hidden_states


def _toy_layer(k: int, n_qkv: int, n_gate_up: int, device: str = "cpu") -> _ToyLayer:
    """Same weights on every call, so a bound layer has an unbound twin."""
    torch.manual_seed(17)
    return _ToyLayer(k, n_qkv, n_gate_up, device)


def _bind(layer: torch.nn.Module, vmem_capacity_bytes: int) -> bool:
    with _rms_norm_priority(TPU_IR_PROVIDER):
        return adapter._bind_norm_and_proj(
            layer.pre_feedforward_layernorm,
            layer.mlp.gate_up_proj,
            vmem_capacity_bytes,
        )


def _dequant_mm(x, w, ws, w8a16_max_rows=0):
    """CPU stand-in for `quantized_matmul`."""
    del w8a16_max_rows
    return (x.float() @ (w.float() * ws.unsqueeze(0))).to(x.dtype)


def _reference_fused_mm(
    x,
    gamma,
    w_q,
    w_s,
    eps=1e-6,
    gamma_offset=0.0,
    w8a16_max_rows=0,
    vmem_capacity_bytes=0,
):
    """CPU stand-in for `pallas::fused_rmsnorm_fp8_matmul`."""
    del w8a16_max_rows, vmem_capacity_bytes
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = (xf * inv_rms * (gamma.float() + gamma_offset)).to(x.dtype)
    return _dequant_mm(normed, w_q, w_s)


class _TpuDevice:
    type = "tpu"


class _AsTpuInput:
    """What the input check reads from a tensor, with the device set to TPU.

    A plain class, because TorchDynamo cannot trace building a SimpleNamespace.
    """

    device = _TpuDevice()

    def __init__(self, x: torch.Tensor) -> None:
        self.dtype = x.dtype
        self.ndim = x.ndim
        self.shape = x.shape


def _is_fused_op_node(node: torch.fx.Node) -> bool:
    return node.op == "call_function" and "fused_rmsnorm_fp8_matmul" in str(node.target)


def _fused_op_node_count(gm: torch.fx.GraphModule) -> int:
    return sum(_is_fused_op_node(node) for node in gm.graph.nodes)


def _model_config(model_type: str = "gemma4_text") -> SimpleNamespace:
    return SimpleNamespace(hf_text_config=SimpleNamespace(model_type=model_type))


@pytest.fixture
def warnings(monkeypatch) -> list[str]:
    logged: list[str] = []
    monkeypatch.setattr(
        adapter.logger,
        "warning_once",
        lambda msg, *args: logged.append(msg % args if args else msg),
    )
    return logged


@pytest.fixture
def flag_on_v7x(monkeypatch) -> None:
    monkeypatch.setenv("TPU_FUSED_RMSNORM_FP8", "1")
    monkeypatch.setattr(vllm_envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_7X)


@pytest.mark.parametrize(
    ("flag", "model_config", "batch_invariant", "chip", "expected", "warning"),
    [
        # Flag off completes at platform_activation, before a model config exists.
        pytest.param(False, None, False, "TPU_7X", None, None, id="flag-off"),
        pytest.param(True, None, False, "TPU_7X", False, None, id="no-config-yet"),
        pytest.param(
            True,
            _model_config("llama"),
            False,
            "TPU_7X",
            False,
            "only Gemma 4 is supported",
            id="other-model",
        ),
        pytest.param(
            True,
            _model_config(),
            True,
            "TPU_7X",
            None,
            "VLLM_BATCH_INVARIANT=1",
            id="batch-invariant",
        ),
        pytest.param(
            True, _model_config(), False, "TPU_V6E", None, "on chip", id="not-v7x"
        ),
    ],
)
def test_maybe_patch_is_gated(
    monkeypatch, warnings, flag, model_config, batch_invariant, chip, expected, warning
):
    """Where the flag cannot apply, nothing is registered or patched."""
    if flag:
        monkeypatch.setenv("TPU_FUSED_RMSNORM_FP8", "1")
    else:
        monkeypatch.delenv("TPU_FUSED_RMSNORM_FP8", raising=False)
    monkeypatch.setattr(vllm_envs, "VLLM_BATCH_INVARIANT", batch_invariant)
    monkeypatch.setattr(
        tpu_info, "get_chip_version", lambda: getattr(pltpu.ChipVersion, chip)
    )
    register_op = mock.Mock()
    monkeypatch.setattr(adapter, "_register_op", register_op)
    orig_init = Gemma4DecoderLayer.__init__

    assert adapter.maybe_patch_rmsnorm_fp8(model_config) is expected

    register_op.assert_not_called()
    assert Gemma4DecoderLayer.__init__ is orig_init
    assert len(warnings) == (1 if warning else 0)
    assert warning is None or warning in warnings[0]


def test_maybe_patch_skips_replaced_forward(monkeypatch, warnings, flag_on_v7x):
    """Dense sequence parallelism replaces the forward and bypasses proj.forward."""
    monkeypatch.setattr(Gemma4DecoderLayer, "forward", lambda self, *args, **kw: None)
    orig_init = Gemma4DecoderLayer.__init__

    assert adapter.maybe_patch_rmsnorm_fp8(_model_config()) is None

    assert Gemma4DecoderLayer.__init__ is orig_init
    assert len(warnings) == 1 and "replaced Gemma4DecoderLayer.forward" in warnings[0]


def test_maybe_patch_binds_gemma4_layers_once(monkeypatch, flag_on_v7x):
    k = 128

    def _stub_init(self):
        torch.nn.Module.__init__(self)
        self.pre_feedforward_layernorm = _rms_norm(k)
        self.mlp = _ToyMLP(k, 512)

    # monkeypatch also restores the wrapper that maybe_patch installs.
    monkeypatch.setattr(Gemma4DecoderLayer, "__init__", _stub_init)

    assert adapter.maybe_patch_rmsnorm_fp8(_model_config()) is None
    patched_init = Gemma4DecoderLayer.__init__
    assert patched_init.__wrapped__ is _stub_init
    assert "matmul" in adapter._ops
    # A second call (model_load after platform_activation) does not wrap again.
    assert adapter.maybe_patch_rmsnorm_fp8(_model_config()) is None
    assert Gemma4DecoderLayer.__init__ is patched_init

    class _OwnForward(Gemma4DecoderLayer):
        def forward(self, *args, **kwargs):
            raise NotImplementedError

    with _rms_norm_priority(TPU_IR_PROVIDER):
        layer, own_forward_layer = Gemma4DecoderLayer(), _OwnForward()
    assert "forward" in layer.pre_feedforward_layernorm.__dict__
    assert "forward" in layer.mlp.gate_up_proj.__dict__
    assert "forward" not in own_forward_layer.pre_feedforward_layernorm.__dict__
    assert "forward" not in own_forward_layer.mlp.gate_up_proj.__dict__


def test_gemma4_forwards_keep_the_shape_binding_relies_on():
    """If a vLLM bump fails this, re-check the pair named in maybe_patch."""
    layer_src = "".join(inspect.getsource(Gemma4DecoderLayer.forward).split())
    assert layer_src.count("self.pre_feedforward_layernorm(") == 1
    assert layer_src.count("self.mlp(") == 1
    assert (
        "hidden_states=self.pre_feedforward_layernorm(hidden_states)"
        "hidden_states=self.mlp(hidden_states)"
    ) in layer_src
    assert inspect.getsource(Gemma4MLP.forward).count("self.gate_up_proj(") == 1


def test_flag_is_forwarded_to_ray_workers():
    # Ray copies only VLLM_* and additional_env_vars to remote workers, where
    # maybe_patch_rmsnorm_fp8 reads the flag at model load.
    assert "TPU_FUSED_RMSNORM_FP8" in TpuPlatform.additional_env_vars


class _RMSNormSubclass(RMSNorm):
    pass


class _MergedSubclass(MergedColumnParallelLinear):
    pass


def _pair(
    k: int = 128,
    norm_cls: type = RMSNorm,
    proj_cls: type = MergedColumnParallelLinear,
    prefix: str = _GATE_UP_PREFIX,
    **norm_kwargs,
):
    return _rms_norm(k, norm_cls, **norm_kwargs), _fp8_linear(
        proj_cls, k, 512, prefix=prefix
    )


def _pair_with(**proj_attrs):
    norm, proj = _pair()
    for name, value in proj_attrs.items():
        setattr(proj, name, value)
    return norm, proj


@pytest.mark.parametrize(
    "make_pair",
    [
        pytest.param(lambda: _pair(has_weight=False), id="norm-without-weight"),
        pytest.param(lambda: _pair(var_hidden_size=64), id="norm-variance-override"),
        pytest.param(lambda: _pair(norm_cls=GemmaRMSNorm), id="gemma-rmsnorm"),
        pytest.param(lambda: _pair(norm_cls=_RMSNormSubclass), id="rmsnorm-subclass"),
        pytest.param(lambda: _pair(proj_cls=QKVParallelLinear), id="qkv-linear"),
        pytest.param(lambda: _pair(proj_cls=ColumnParallelLinear), id="column-linear"),
        pytest.param(lambda: _pair(proj_cls=RowParallelLinear), id="row-linear"),
        pytest.param(lambda: _pair(proj_cls=_MergedSubclass), id="merged-subclass"),
        pytest.param(
            lambda: _pair(prefix="draft_model.layers.0.mlp.gate_up_proj"),
            id="drafter-prefix",
        ),
        pytest.param(lambda: _pair_with(gather_output=True), id="gather-output"),
        pytest.param(lambda: _pair_with(quant_method=object()), id="not-fp8"),
        pytest.param(lambda: _pair_with(forward=lambda x: x), id="forward-taken"),
        pytest.param(lambda: _pair(k=100), id="hidden-size-not-lane-aligned"),
    ],
)
def test_bind_rejects_unsupported_pair(make_pair):
    norm, proj = make_pair()
    with _rms_norm_priority(TPU_IR_PROVIDER):
        assert not adapter._bind_norm_and_proj(norm, proj, _v7x_vmem())
    assert "forward" not in norm.__dict__


@pytest.mark.parametrize("context", ["native-provider", "lora", "drafter-model-tag"])
def test_bind_rejects_unsupported_context(context):
    norm, proj = _pair()
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            _rms_norm_priority(
                "native" if context == "native-provider" else TPU_IR_PROVIDER
            )
        )
        if context == "lora":
            # LoRA wraps gate_up_proj later and bypasses its forward, so a
            # deferred norm would never run.
            lora_vllm_config = _cpu_vllm_config()
            lora_vllm_config.lora_config = LoRAConfig()
            stack.enter_context(set_current_vllm_config(lora_vllm_config))
        if context == "drafter-model-tag":
            stack.enter_context(set_model_tag("eagle_head"))
        assert not adapter._bind_norm_and_proj(norm, proj, _v7x_vmem())
    assert "forward" not in norm.__dict__ and "forward" not in proj.__dict__


@pytest.mark.parametrize(
    ("x", "expected"),
    [
        pytest.param(("tpu", torch.bfloat16, 2), True, id="tpu-bf16-2d"),
        pytest.param(("tpu", torch.bfloat16, 3), True, id="tpu-bf16-3d"),
        pytest.param(("cpu", torch.bfloat16, 2), False, id="cpu"),
        pytest.param(("tpu", torch.float32, 2), False, id="f32"),
        pytest.param(("tpu", torch.bfloat16, 1), False, id="1d"),
    ],
)
def test_is_fusible_input(x, expected):
    device, dtype, ndim = x
    fake = SimpleNamespace(
        device=SimpleNamespace(type=device),
        dtype=dtype,
        ndim=ndim,
        shape=(16, 128)[-ndim:],
    )
    assert adapter._is_fusible_input(fake) is expected


def _set_param(module: torch.nn.Module, name: str, value: torch.Tensor) -> None:
    module._parameters[name] = torch.nn.Parameter(value, requires_grad=False)


@pytest.mark.parametrize(
    "break_layout",
    [
        pytest.param(
            lambda norm, proj: proj._parameters.pop("weight_scale"),
            id="weight-scale-not-loaded-yet",
        ),
        pytest.param(
            lambda norm, proj: delattr(proj, WEIGHT_FLIPPED_ATTR), id="not-flipped"
        ),
        pytest.param(
            lambda norm, proj: setattr(proj, KEEP_VLLM_LAYOUT_ATTR, True),
            id="keeps-vllm-layout",
        ),
        pytest.param(
            lambda norm, proj: _set_param(
                proj, "weight_scale", torch.empty((1, 1, 1, 512), device="meta")
            ),
            id="block-scale",
        ),
        pytest.param(
            lambda norm, proj: _set_param(
                proj,
                "weight_scale",
                torch.empty((512,), dtype=torch.int32, device="meta"),
            ),
            id="integer-scale",
        ),
        pytest.param(
            lambda norm, proj: _set_param(
                proj,
                "weight",
                torch.empty((128, 512), dtype=torch.bfloat16, device="meta"),
            ),
            id="weight-not-fp8",
        ),
        pytest.param(lambda norm, proj: norm.double(), id="f64-gamma"),
    ],
)
def test_bound_forward_falls_back_on_unsupported_layout(monkeypatch, break_layout):
    """Weight layout is only final after load, so the bound forward checks it."""
    unfused_norm = mock.Mock(return_value="normed")
    unfused_proj = mock.Mock(return_value="unfused")
    monkeypatch.setattr(RMSNorm, "forward", unfused_norm)
    monkeypatch.setattr(ColumnParallelLinear, "forward", unfused_proj)
    op_spy = mock.Mock(return_value=torch.zeros((16, 512), dtype=torch.bfloat16))
    monkeypatch.setitem(adapter._ops, "matmul", op_spy)
    monkeypatch.setattr(adapter, "_is_fusible_input", lambda x: True)
    norm, proj = _pair()
    with _rms_norm_priority(TPU_IR_PROVIDER):
        assert adapter._bind_norm_and_proj(norm, proj, _v7x_vmem())
    x = torch.zeros((16, 128), dtype=torch.bfloat16)

    proj.forward(x)
    assert op_spy.call_count == 1
    unfused_proj.assert_not_called()

    break_layout(norm, proj)
    assert proj.forward(x) == "unfused"
    assert op_spy.call_count == 1
    unfused_norm.assert_called_once_with(x)
    unfused_proj.assert_called_once_with("normed")


def test_bound_layer_matches_unfused_and_compiles_one_graph_cpu(monkeypatch):
    """A bound layer matches its unbound twin eagerly and under fullgraph=True."""
    k, n_qkv, n_gate_up = 128, 256, 512
    monkeypatch.setattr(
        "vllm_torchtpu.layers.adapter.quantization.fp8.quantized_matmul", _dequant_mm
    )
    ref = _toy_layer(k, n_qkv, n_gate_up)
    layer = _toy_layer(k, n_qkv, n_gate_up)
    assert _bind(layer, _v7x_vmem())
    # Only the pre-MLP pair is bound; the attention norm and QKVParallelLinear
    # are left alone.
    assert "forward" in layer.pre_feedforward_layernorm.__dict__
    assert "forward" in layer.mlp.gate_up_proj.__dict__
    assert "forward" not in layer.input_layernorm.__dict__
    assert "forward" not in layer.self_attn.qkv_proj.__dict__

    adapter._register_op()
    real_op = adapter._ops["matmul"]
    op_spy = mock.Mock(side_effect=_reference_fused_mm)
    monkeypatch.setitem(adapter._ops, "matmul", op_spy)
    real_is_fusible_input = adapter._is_fusible_input
    pos = torch.arange(16)
    x = torch.randn((16, k), dtype=torch.bfloat16)

    with torch.no_grad():
        expected = ref(pos, x)
        # CPU input takes the unfused fallback, and normalizes exactly once.
        torch.testing.assert_close(layer(pos, x), expected, rtol=0, atol=0)
        assert op_spy.call_count == 0

        # From here the real input check runs, on inputs presented as TPU ones.
        monkeypatch.setattr(
            adapter,
            "_is_fusible_input",
            lambda x: real_is_fusible_input(_AsTpuInput(x)),  # type: ignore[arg-type]
        )
        torch.testing.assert_close(layer(pos, x), expected, rtol=1e-2, atol=1e-2)
        assert op_spy.call_count == 1
        assert op_spy.call_args.args[5] == 0.0  # gamma_offset

        # [B, S, K] input is flattened for the op and restored afterwards.
        flat, flat_bias = layer.mlp.gate_up_proj(x)
        batched, _ = layer.mlp.gate_up_proj(x.reshape(2, 8, k))
        assert flat_bias is None
        torch.testing.assert_close(
            batched, flat.reshape(2, 8, n_gate_up), rtol=0, atol=0
        )

    # CPU cannot run the Pallas op, so the backend counts its nodes and swaps
    # in CPU math before running the graph. The real op is traced, so its
    # registered fake implementation runs under Dynamo.
    monkeypatch.setitem(adapter._ops, "matmul", real_op)
    fused_node_counts: list[int] = []

    def _counting_backend(gm: torch.fx.GraphModule, _example_inputs):
        fused_node_counts.append(_fused_op_node_count(gm))
        for node in gm.graph.nodes:
            if _is_fused_op_node(node):
                node.target = _reference_fused_mm
        gm.recompile()
        return gm.forward

    def _run_two_token_counts() -> None:
        compiled = torch.compile(
            layer, backend=_counting_backend, fullgraph=True, dynamic=True
        )
        for m in (16, 512):
            pos = torch.arange(m)
            x = torch.randn((m, k), dtype=torch.bfloat16)
            torch.testing.assert_close(
                compiled(pos, x), ref(pos, x), rtol=1e-2, atol=1e-2
            )

    with torch.no_grad():
        # One dynamic graph covers both token counts and calls the fused op
        # once. A token-count guard in the bound forward would add a graph.
        _run_two_token_counts()
        assert fused_node_counts == [1]

        fused_node_counts.clear()
        monkeypatch.setattr(adapter, "_is_fusible_input", real_is_fusible_input)
        _run_two_token_counts()
        assert fused_node_counts == [0]


@pytest.mark.tpu_test
def test_bound_layer_compiles_one_fullgraph_on_tpu():
    """On TPU the bound layer matches its unbound twin through one graph."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU")

    k, n_qkv, n_gate_up = 1024, 2048, 4096
    ref = _toy_layer(k, n_qkv, n_gate_up, device="tpu")
    layer = _toy_layer(k, n_qkv, n_gate_up, device="tpu")
    adapter._register_op()
    assert _bind(layer, int(pltpu.get_tpu_info().vmem_capacity_bytes))

    traced_graphs: list[torch.fx.GraphModule] = []

    def _recording_backend(gm: torch.fx.GraphModule, _example_inputs):
        traced_graphs.append(gm)
        return gm.forward

    compiled = torch.compile(
        layer, backend=_recording_backend, fullgraph=True, dynamic=True
    )
    with torch.no_grad(), _rms_norm_priority(TPU_IR_PROVIDER):
        # Inside the op, 128 rows lower to XLA and 512 rows (the
        # FP8_RMSNORM_MIN_TOKENS floor) lower to the Pallas kernel.
        for m in (128, 512):
            pos = torch.arange(m, device="tpu")
            x = torch.randn((m, k), dtype=torch.bfloat16).to("tpu")
            # The unbound twin runs first so quantized_matmul builds its cached
            # op outside fullgraph=True tracing.
            expected = ref(pos, x).cpu().float()
            actual = compiled(pos, x).cpu().float()
            cos = torch.nn.functional.cosine_similarity(
                actual.flatten(), expected.flatten(), dim=0
            )
            assert cos > 0.9999, f"m={m} cos={float(cos):.6f}"

    # One graph covers both token counts and calls the fused op once.
    assert [_fused_op_node_count(gm) for gm in traced_graphs] == [1]
