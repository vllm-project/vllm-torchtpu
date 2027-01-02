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
"""Gating, post-load arming, fallback, and fullgraph tests for RMSNorm+FP8."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import jax
import jax.experimental.pallas.tpu as pltpu
import pytest
import torch
import torch.nn as nn
from vllm import envs as vllm_envs
from vllm import ir
from vllm.config import (
    CompilationConfig,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.lora import LoRAConfig
from vllm.model_executor.layers.activation import get_act_and_mul_fn
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.models.gemma4 import (
    Gemma4Attention,
    Gemma4DecoderLayer,
    Gemma4MLP,
)

from vllm_torchtpu import additional_config_flags, tpu_info
from vllm_torchtpu.layers.adapter import rmsnorm_fp8 as adapter
from vllm_torchtpu.layers.adapter.ir_ops import TPU_IR_PROVIDER
from vllm_torchtpu.layers.adapter.linear_common import (
    KEEP_VLLM_LAYOUT_ATTR,
    WEIGHT_FLIPPED_ATTR,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import (
    FUSED_RMSNORM_FP8_ATTR,
    VllmFp8Config,
    VllmFp8LinearMethodTPU,
)
from vllm_torchtpu.models.gemma4 import patch as gemma4_rmsnorm_patch

_GATE_UP_PREFIX = "model.layers.0.mlp.gate_up_proj"


@pytest.fixture(autouse=True)
def _isolate_rmsnorm_oot_registry(monkeypatch):
    """Undo process-wide OOT RMSNorm registration and cached ops after each test."""
    from vllm.model_executor.custom_op import op_registry_oot

    prev = op_registry_oot.get("RMSNorm")
    monkeypatch.setattr(adapter, "_oot_rms_norm_cls", None)
    monkeypatch.setattr(adapter, "_ops", {})
    op_registry_oot.pop("RMSNorm", None)
    try:
        yield
    finally:
        if prev is not None:
            op_registry_oot["RMSNorm"] = prev
        else:
            op_registry_oot.pop("RMSNorm", None)


def _v7x_vmem() -> int:
    return int(
        pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1).vmem_capacity_bytes
    )


def _cpu_vllm_config(*, custom_ops: list[str] | None = None) -> VllmConfig:
    if custom_ops is None:
        return VllmConfig(device_config=DeviceConfig(device="cpu"))
    return VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        compilation_config=CompilationConfig(custom_ops=custom_ops),
    )


def _rms_norm(
    k: int,
    cls: type = RMSNorm,
    *,
    custom_ops: list[str] | None = None,
    **kwargs,
) -> Any:
    with set_current_vllm_config(_cpu_vllm_config(custom_ops=custom_ops)):
        return cls(k, eps=1e-6, **kwargs)


def _rms_norm_priority(first: str):
    return ir.ops.rms_norm.set_priority(
        [first] if first == "native" else [first, "native"]
    )


def _fp8_linear(
    cls: type[nn.Module],
    k: int,
    n_out: int,
    *,
    prefix: str = _GATE_UP_PREFIX,
    device: str = "meta",
    online_fp8: bool = False,
    online_fp8_policy: Any = None,
    linear_quant_config: tuple = ("float8_e4m3fn", torch.float8_e4m3fn, None, False),
) -> Any:
    """An FP8 linear in the post-load `(k, n)` layout, without vLLM's loader."""
    lin: Any = cls.__new__(cls)
    nn.Module.__init__(lin)
    quant_method = VllmFp8LinearMethodTPU.__new__(VllmFp8LinearMethodTPU)
    quant_method.w8a16_max_rows = 0
    quant_method.online_fp8 = online_fp8
    quant_method.online_fp8_policy = online_fp8_policy
    quant_method._linear_quant_config = linear_quant_config
    lin.quant_method = quant_method
    lin.prefix = prefix
    lin.gather_output = False
    lin.skip_bias_add = False
    lin.return_bias = True
    lin.tp_size = 1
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
        param = None if value is None else nn.Parameter(value, requires_grad=False)
        lin.register_parameter(name, param)
    return lin


class _ToyAttn(nn.Module):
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


class _ToyMLP(nn.Module):
    def __init__(self, k: int, n_gate_up: int, device: str = "meta"):
        super().__init__()
        self.k = k
        self.gate_up_proj = _fp8_linear(
            MergedColumnParallelLinear, k, n_gate_up, device=device
        )

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        return gate_up[..., : self.k]


class _ToyLayer(nn.Module):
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
    """Same weights on every call, so an armed layer has an unarmed twin."""
    torch.manual_seed(17)
    return _ToyLayer(k, n_qkv, n_gate_up, device)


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


def _model_config(model_type: str = "gemma4_text") -> Any:
    return SimpleNamespace(hf_text_config=SimpleNamespace(model_type=model_type))


def _vllm_cfg(
    *,
    enabled: bool = True,
    dense_sp: bool = False,
    lora: bool = False,
    model_type: str = "gemma4_text",
) -> Any:
    extra: dict[str, object] = {}
    if enabled:
        extra[additional_config_flags.FUSED_RMSNORM_FP8_KEY] = True
    if dense_sp:
        extra[additional_config_flags.DENSE_SEQUENCE_PARALLEL_KEY] = True
    return SimpleNamespace(
        additional_config=extra,
        lora_config=LoRAConfig() if lora else None,
        model_config=_model_config(model_type),
    )


@pytest.fixture
def patch_warnings(monkeypatch) -> list[str]:
    logged: list[str] = []
    monkeypatch.setattr(
        gemma4_rmsnorm_patch.logger,
        "warning_once",
        lambda msg, *args: logged.append(msg % args if args else msg),
    )
    return logged


@pytest.fixture
def adapter_warnings(monkeypatch) -> list[str]:
    logged: list[str] = []
    monkeypatch.setattr(
        adapter.logger,
        "warning_once",
        lambda msg, *args: logged.append(msg % args if args else msg),
    )
    return logged


@pytest.fixture
def v7x_env(monkeypatch) -> None:
    monkeypatch.setattr(vllm_envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_7X)


@pytest.mark.parametrize(
    (
        "model_config",
        "vllm_config",
        "batch_invariant",
        "chip",
        "expected",
        "warning",
    ),
    [
        pytest.param(
            _model_config(),
            _vllm_cfg(enabled=False),
            False,
            "TPU_7X",
            False,
            None,
            id="flag-off",
        ),
        pytest.param(
            _model_config(), None, False, "TPU_7X", False, None, id="no-vllm-config"
        ),
        pytest.param(
            None, _vllm_cfg(), False, "TPU_7X", False, None, id="no-model-config"
        ),
        pytest.param(
            _model_config("llama"),
            _vllm_cfg(model_type="llama"),
            False,
            "TPU_7X",
            False,
            "only Gemma 4 is supported",
            id="other-model",
        ),
        pytest.param(
            _model_config(),
            _vllm_cfg(dense_sp=True),
            False,
            "TPU_7X",
            False,
            "tpu_dense_sequence_parallel",
            id="dense-sp",
        ),
        pytest.param(
            _model_config(),
            _vllm_cfg(lora=True),
            False,
            "TPU_7X",
            False,
            "LoRA is enabled",
            id="lora",
        ),
        pytest.param(
            _model_config(),
            _vllm_cfg(),
            True,
            "TPU_7X",
            None,
            "VLLM_BATCH_INVARIANT=1",
            id="batch-invariant",
        ),
        pytest.param(
            _model_config(),
            _vllm_cfg(),
            False,
            "TPU_V5P",
            None,
            "on chip",
            id="unsupported-chip",
        ),
    ],
)
def test_maybe_patch_is_gated(
    monkeypatch,
    patch_warnings,
    model_config,
    vllm_config,
    batch_invariant,
    chip,
    expected,
    warning,
):
    """Where the setting cannot apply, nothing is registered."""
    monkeypatch.setattr(vllm_envs, "VLLM_BATCH_INVARIANT", batch_invariant)
    monkeypatch.setattr(
        tpu_info, "get_chip_version", lambda: getattr(pltpu.ChipVersion, chip)
    )
    register_oot = mock.Mock()
    register_op = mock.Mock()
    monkeypatch.setattr(adapter, "register_rms_norm_oot", register_oot)
    monkeypatch.setattr(adapter, "register_op", register_op)

    assert (
        gemma4_rmsnorm_patch.maybe_patch_gemma4_rmsnorm_fp8(model_config, vllm_config)
        is expected
    )

    register_oot.assert_not_called()
    register_op.assert_not_called()
    assert len(patch_warnings) == (1 if warning else 0)
    assert warning is None or warning in patch_warnings[0]


def test_maybe_patch_and_arm_support_v6e(monkeypatch, patch_warnings):
    """TPU v6e is admitted and armed with v6e's VMEM capacity."""
    monkeypatch.setattr(vllm_envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_V6E)
    register_oot = mock.Mock()
    register_op = mock.Mock()
    monkeypatch.setattr(adapter, "register_rms_norm_oot", register_oot)
    monkeypatch.setattr(adapter, "register_op", register_op)

    assert (
        gemma4_rmsnorm_patch.maybe_patch_gemma4_rmsnorm_fp8(
            _model_config(), _vllm_cfg()
        )
        is None
    )
    register_oot.assert_called_once()
    register_op.assert_called_once()
    assert patch_warnings == []

    captured_vmem: list[int] = []

    def fake_arm(norm, proj, vmem_bytes):
        captured_vmem.append(vmem_bytes)
        return True

    monkeypatch.setattr(adapter, "arm_norm_and_proj", fake_arm)
    layer = Gemma4DecoderLayer.__new__(Gemma4DecoderLayer)
    nn.Module.__init__(layer)
    layer.pre_feedforward_layernorm = nn.Identity()  # type: ignore[assignment]
    layer.mlp = SimpleNamespace(gate_up_proj=nn.Identity())  # type: ignore[assignment]
    wrapper = nn.Module()
    wrapper.layer = layer

    armed = gemma4_rmsnorm_patch.arm_gemma4_rmsnorm_fp8(wrapper, _vllm_cfg())
    expected_vmem = int(
        pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_V6E, 1).vmem_capacity_bytes
    )
    assert armed == 1
    assert captured_vmem == [expected_vmem]


def test_arm_skips_replaced_forward(monkeypatch, patch_warnings, v7x_env):
    """If another patch replaced Gemma4DecoderLayer.forward, arming stands down."""
    monkeypatch.setattr(Gemma4DecoderLayer, "forward", lambda self, *args, **kw: None)
    assert (
        gemma4_rmsnorm_patch.arm_gemma4_rmsnorm_fp8(nn.Module(), _vllm_cfg()) == 0  # type: ignore[arg-type]
    )
    assert (
        len(patch_warnings) == 1
        and "replaced Gemma4DecoderLayer.forward" in patch_warnings[0]
    )


def test_maybe_patch_and_arm_gemma4_layers_once(v7x_env):
    k = 128
    vllm_cfg = _vllm_cfg()
    assert (
        gemma4_rmsnorm_patch.maybe_patch_gemma4_rmsnorm_fp8(_model_config(), vllm_cfg)
        is None
    )
    assert "matmul" in adapter._ops
    assert adapter._oot_rms_norm_cls is not None

    def _make_gemma_layer(cls: type[Gemma4DecoderLayer]) -> Gemma4DecoderLayer:
        layer = cls.__new__(cls)
        nn.Module.__init__(layer)
        layer.pre_feedforward_layernorm = _rms_norm(k)  # type: ignore[assignment]
        layer.mlp = _ToyMLP(k, 512)  # type: ignore[assignment]
        return layer

    class _OwnForward(Gemma4DecoderLayer):
        def forward(self, *args, **kwargs):
            raise NotImplementedError

    model = nn.ModuleList(
        [_make_gemma_layer(Gemma4DecoderLayer), _make_gemma_layer(_OwnForward)]
    )
    with _rms_norm_priority(TPU_IR_PROVIDER):
        assert gemma4_rmsnorm_patch.arm_gemma4_rmsnorm_fp8(model, vllm_cfg) == 1  # type: ignore[arg-type]
        # Second call is idempotent.
        assert gemma4_rmsnorm_patch.arm_gemma4_rmsnorm_fp8(model, vllm_cfg) == 0  # type: ignore[arg-type]

    stock_layer: Any = model[0]
    own_fwd_layer: Any = model[1]
    assert getattr(
        stock_layer.pre_feedforward_layernorm, adapter._FUSED_RMSNORM_SKIP_ATTR, False
    )
    assert hasattr(stock_layer.mlp.gate_up_proj, FUSED_RMSNORM_FP8_ATTR)
    assert not getattr(
        own_fwd_layer.pre_feedforward_layernorm,
        adapter._FUSED_RMSNORM_SKIP_ATTR,
        False,
    )
    assert not hasattr(own_fwd_layer.mlp.gate_up_proj, FUSED_RMSNORM_FP8_ATTR)


def test_gemma4_forwards_keep_the_shape_arming_relies_on():
    """If a vLLM bump fails this, re-check the pair named in models/gemma4/patch."""
    layer_src = "".join(inspect.getsource(Gemma4DecoderLayer.forward).split())
    assert layer_src.count("self.pre_feedforward_layernorm(") == 1
    assert layer_src.count("self.mlp(") == 1
    assert (
        "hidden_states=self.pre_feedforward_layernorm(hidden_states)"
        "hidden_states=self.mlp(hidden_states)"
    ) in layer_src
    assert inspect.getsource(Gemma4MLP.forward).count("self.gate_up_proj(") == 1


class _MergedSubclass(MergedColumnParallelLinear):
    pass


def _pair(
    k: int = 128,
    norm_cls: type = RMSNorm,
    proj_cls: type = MergedColumnParallelLinear,
    prefix: str = _GATE_UP_PREFIX,
    linear_kwargs: dict | None = None,
    **norm_kwargs,
):
    adapter.register_rms_norm_oot()
    return _rms_norm(k, norm_cls, **norm_kwargs), _fp8_linear(
        proj_cls, k, 512, prefix=prefix, **(linear_kwargs or {})
    )


def _pair_with(**proj_attrs):
    norm, proj = _pair()
    for name, value in proj_attrs.items():
        setattr(proj, name, value)
    return norm, proj


def _set_param(module: nn.Module, name: str, value: torch.Tensor) -> None:
    module._parameters[name] = nn.Parameter(value, requires_grad=False)


def _pair_mutated(mutate):
    norm, proj = _pair()
    mutate(norm, proj)
    return norm, proj


@pytest.mark.parametrize(
    ("make_pair", "priority", "expected_reason"),
    [
        pytest.param(
            lambda: _pair(has_weight=False),
            TPU_IR_PROVIDER,
            "no weight",
            id="norm-without-weight",
        ),
        pytest.param(
            lambda: _pair(var_hidden_size=64),
            TPU_IR_PROVIDER,
            "variance_size_override",
            id="norm-variance-override",
        ),
        pytest.param(
            lambda: _pair(norm_cls=GemmaRMSNorm),
            TPU_IR_PROVIDER,
            "expected registered OOT RMSNorm",
            id="gemma-rmsnorm",
        ),
        pytest.param(
            lambda: _pair(custom_ops=["none"]),
            TPU_IR_PROVIDER,
            "forward_oot",
            id="custom-ops-none",
        ),
        pytest.param(
            lambda: _pair(proj_cls=QKVParallelLinear),
            TPU_IR_PROVIDER,
            "MergedColumnParallelLinear",
            id="qkv-linear",
        ),
        pytest.param(
            lambda: _pair(proj_cls=ColumnParallelLinear),
            TPU_IR_PROVIDER,
            "MergedColumnParallelLinear",
            id="column-linear",
        ),
        pytest.param(
            lambda: _pair(proj_cls=RowParallelLinear),
            TPU_IR_PROVIDER,
            "MergedColumnParallelLinear",
            id="row-linear",
        ),
        pytest.param(
            lambda: _pair(proj_cls=_MergedSubclass),
            TPU_IR_PROVIDER,
            "MergedColumnParallelLinear",
            id="merged-subclass",
        ),
        pytest.param(
            lambda: _pair(prefix="draft_model.layers.0.mlp.gate_up_proj"),
            TPU_IR_PROVIDER,
            "drafter prefix",
            id="drafter-prefix",
        ),
        pytest.param(
            lambda: _pair_with(gather_output=True),
            TPU_IR_PROVIDER,
            "gather_output",
            id="gather-output",
        ),
        pytest.param(
            lambda: _pair(),
            "native",
            "rms_norm IR priority",
            id="native-provider",
        ),
        pytest.param(
            lambda: _pair_with(quant_method=object()),
            TPU_IR_PROVIDER,
            "not FP8",
            id="not-fp8",
        ),
        pytest.param(
            lambda: _pair(
                linear_kwargs={"linear_quant_config": ("int8", torch.int8, None, False)}
            ),
            TPU_IR_PROVIDER,
            "REQUANTIZE_WEIGHT_DTYPE",
            id="int8-requant",
        ),
        pytest.param(
            lambda: _pair(
                linear_kwargs={
                    "linear_quant_config": (
                        "float8_e4m3fn",
                        torch.float8_e4m3fn,
                        128,
                        False,
                    )
                }
            ),
            TPU_IR_PROVIDER,
            "REQUANTIZE_BLOCK_SIZE",
            id="block-scaled-config",
        ),
        pytest.param(
            lambda: _pair(
                linear_kwargs={
                    "online_fp8": True,
                    "online_fp8_policy": SimpleNamespace(weight_scheme="per_block"),
                }
            ),
            TPU_IR_PROVIDER,
            "per_block",
            id="online-fp8-per-block",
        ),
        pytest.param(
            lambda: _pair_with(**{KEEP_VLLM_LAYOUT_ATTR: True}),
            TPU_IR_PROVIDER,
            "canonical (k, n)",
            id="keeps-vllm-layout",
        ),
        pytest.param(
            lambda: _pair_mutated(
                lambda _n, p: delattr(p, WEIGHT_FLIPPED_ATTR),
            ),
            TPU_IR_PROVIDER,
            "flipped (k, n)",
            id="not-flipped",
        ),
        pytest.param(
            lambda: _pair_mutated(lambda _n, p: p._parameters.pop("weight_scale")),
            TPU_IR_PROVIDER,
            "weight/scale layout",
            id="weight-scale-missing",
        ),
        pytest.param(
            lambda: _pair_mutated(
                lambda _n, p: _set_param(
                    p, "weight_scale", torch.empty((1, 1, 1, 512), device="meta")
                )
            ),
            TPU_IR_PROVIDER,
            "weight/scale layout",
            id="block-scale-tensor",
        ),
        pytest.param(
            lambda: _pair_mutated(
                lambda _n, p: _set_param(
                    p,
                    "weight_scale",
                    torch.empty((512,), dtype=torch.int32, device="meta"),
                )
            ),
            TPU_IR_PROVIDER,
            "weight/scale layout",
            id="integer-scale",
        ),
        pytest.param(
            lambda: _pair_mutated(
                lambda _n, p: _set_param(
                    p,
                    "weight",
                    torch.empty((128, 512), dtype=torch.bfloat16, device="meta"),
                )
            ),
            TPU_IR_PROVIDER,
            "weight/scale layout",
            id="weight-not-fp8",
        ),
        pytest.param(
            lambda: _pair_mutated(lambda n, _p: n.double()),
            TPU_IR_PROVIDER,
            "norm weight",
            id="f64-gamma",
        ),
        pytest.param(
            lambda: _pair(k=100),
            TPU_IR_PROVIDER,
            "cannot be tiled in VMEM",
            id="hidden-size-not-lane-aligned",
        ),
    ],
)
def test_arm_rejects_unsupported_pair_with_warning(
    adapter_warnings, make_pair, priority, expected_reason
):
    norm, proj = make_pair()
    with _rms_norm_priority(priority):
        assert not adapter.arm_norm_and_proj(norm, proj, _v7x_vmem())
    assert not getattr(norm, adapter._FUSED_RMSNORM_SKIP_ATTR, False)
    assert not hasattr(proj, FUSED_RMSNORM_FP8_ATTR)
    assert len(adapter_warnings) == 1 and expected_reason in adapter_warnings[0]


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
    assert adapter._is_fusible_input(fake) is expected  # type: ignore[arg-type]


def test_armed_layer_matches_unfused_and_compiles_one_graph_cpu(monkeypatch):
    """An armed layer matches its unarmed twin bit-for-bit and compiles 1 graph."""
    k, n_qkv, n_gate_up = 128, 256, 512
    adapter.register_rms_norm_oot()
    monkeypatch.setattr(
        "vllm_torchtpu.layers.adapter.quantization.fp8.quantized_matmul", _dequant_mm
    )
    monkeypatch.setattr(
        "vllm_torchtpu.layers.adapter.linear_common.quantized_matmul", _dequant_mm
    )
    ref = _toy_layer(k, n_qkv, n_gate_up)
    layer = _toy_layer(k, n_qkv, n_gate_up)
    with _rms_norm_priority(TPU_IR_PROVIDER):
        assert adapter.arm_norm_and_proj(
            layer.pre_feedforward_layernorm,
            layer.mlp.gate_up_proj,
            _v7x_vmem(),
        )
    # Only the pre-MLP pair is armed; the attention norm and QKVParallelLinear
    # are left alone.
    assert getattr(
        layer.pre_feedforward_layernorm, adapter._FUSED_RMSNORM_SKIP_ATTR, False
    )
    assert hasattr(layer.mlp.gate_up_proj, FUSED_RMSNORM_FP8_ATTR)
    assert not getattr(layer.input_layernorm, adapter._FUSED_RMSNORM_SKIP_ATTR, False)
    assert not hasattr(layer.self_attn.qkv_proj, FUSED_RMSNORM_FP8_ATTR)

    adapter.register_op()
    real_op = adapter._ops["matmul"]
    op_spy = mock.Mock(side_effect=_reference_fused_mm)
    monkeypatch.setitem(adapter._ops, "matmul", op_spy)
    real_is_fusible_input = adapter._is_fusible_input
    pos = torch.arange(16)
    x = torch.randn((16, k), dtype=torch.bfloat16)

    with torch.no_grad(), _rms_norm_priority(TPU_IR_PROVIDER):
        expected = ref(pos, x)
        # CPU input takes the unfused fallback, and normalizes exactly once.
        torch.testing.assert_close(layer(pos, x), expected, rtol=0, atol=0)
        assert op_spy.call_count == 0

        # From here the real input check runs, on inputs presented as TPU ones.
        monkeypatch.setattr(
            adapter,
            "_is_fusible_input",
            lambda t: real_is_fusible_input(_AsTpuInput(t)),  # type: ignore[arg-type]
        )
        torch.testing.assert_close(layer(pos, x), expected, rtol=0, atol=0)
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
            torch.testing.assert_close(compiled(pos, x), ref(pos, x), rtol=0, atol=0)

    with torch.no_grad(), _rms_norm_priority(TPU_IR_PROVIDER):
        # One dynamic graph covers both token counts and calls the fused op
        # once. A token-count guard in the armed forward would add a graph.
        _run_two_token_counts()
        assert fused_node_counts == [1]

        fused_node_counts.clear()
        monkeypatch.setattr(adapter, "_is_fusible_input", real_is_fusible_input)
        _run_two_token_counts()
        assert fused_node_counts == [0]


def _build_real_gemma4_layer(
    quant_config: VllmFp8Config,
    *,
    hidden: int = 1024,
    intermediate: int = 2048,
    heads: int = 4,
    head_dim: int = 256,
    seed: int = 20261126,
) -> Gemma4DecoderLayer:
    """Builds a real `Gemma4DecoderLayer` with real FP8 linears post-load."""
    gen = torch.Generator().manual_seed(seed)

    def rand_fp8(out_dim: int, in_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
        w = (torch.randn(out_dim, in_dim, generator=gen) * 0.5).to(torch.float8_e4m3fn)
        scale = torch.rand((out_dim, 1), generator=gen, dtype=torch.float32) * 0.4 + 0.3
        return w, scale

    qkv_proj = QKVParallelLinear(
        hidden_size=hidden,
        head_size=head_dim,
        total_num_heads=heads,
        total_num_kv_heads=heads,
        bias=False,
        quant_config=quant_config,
        prefix="model.layers.0.self_attn.qkv_proj",
        params_dtype=torch.bfloat16,
    )
    o_proj = RowParallelLinear(
        input_size=heads * head_dim,
        output_size=hidden,
        bias=False,
        quant_config=quant_config,
        prefix="model.layers.0.self_attn.o_proj",
        params_dtype=torch.bfloat16,
    )
    gate_up_proj = MergedColumnParallelLinear(
        input_size=hidden,
        output_sizes=[intermediate, intermediate],
        bias=False,
        quant_config=quant_config,
        prefix="model.layers.0.mlp.gate_up_proj",
        params_dtype=torch.bfloat16,
    )
    down_proj = RowParallelLinear(
        input_size=intermediate,
        output_size=hidden,
        bias=False,
        quant_config=quant_config,
        prefix="model.layers.0.mlp.down_proj",
        params_dtype=torch.bfloat16,
    )

    for proj_id in ("q", "k", "v"):
        w_full, s_full = rand_fp8(heads * head_dim, hidden)
        qkv_proj.weight_loader(cast("nn.Parameter", qkv_proj.weight), w_full, proj_id)
        qkv_proj.weight_loader(
            cast("nn.Parameter", qkv_proj.weight_scale), s_full, proj_id
        )
    o_w, o_s = rand_fp8(hidden, heads * head_dim)
    o_proj.weight_loader(cast("nn.Parameter", o_proj.weight), o_w)
    o_proj.weight_loader(cast("nn.Parameter", o_proj.weight_scale), o_s)

    for shard_id in (0, 1):
        w_full, s_full = rand_fp8(intermediate, hidden)
        gate_up_proj.weight_loader(
            cast("nn.Parameter", gate_up_proj.weight), w_full, shard_id
        )
        gate_up_proj.weight_loader(
            cast("nn.Parameter", gate_up_proj.weight_scale), s_full, shard_id
        )
    d_w, d_s = rand_fp8(hidden, intermediate)
    down_proj.weight_loader(cast("nn.Parameter", down_proj.weight), d_w)
    down_proj.weight_loader(cast("nn.Parameter", down_proj.weight_scale), d_s)

    for proj in (qkv_proj, o_proj, gate_up_proj, down_proj):
        proj.to("tpu")
        assert proj.quant_method is not None
        proj.quant_method.process_weights_after_loading(proj)

    attn: Any = Gemma4Attention.__new__(Gemma4Attention)
    nn.Module.__init__(attn)
    attn.config = SimpleNamespace(num_hidden_layers=1)
    attn.is_kv_shared_layer = False
    attn.num_heads = attn.num_kv_heads = heads
    attn.head_dim = head_dim
    attn.q_size = attn.kv_size = heads * head_dim
    attn.qkv_proj = qkv_proj
    attn.o_proj = o_proj
    attn.q_norm = attn.k_norm = attn.v_norm = nn.Identity()
    attn.rotary_emb = lambda positions, q, k: (
        q + positions.unsqueeze(-1).to(q.dtype) * 0.0,
        k,
    )
    attn.attn = lambda q, k, v: (torch.tanh(q) + (k * v) * 0.05).to(q.dtype)

    mlp = Gemma4MLP.__new__(Gemma4MLP)
    nn.Module.__init__(mlp)
    mlp.gate_up_proj = gate_up_proj
    mlp.down_proj = down_proj
    mlp.act_fn = get_act_and_mul_fn("gelu_pytorch_tanh")

    layer = Gemma4DecoderLayer.__new__(Gemma4DecoderLayer)
    nn.Module.__init__(layer)
    layer.layer_idx = 0
    layer.self_attn = attn
    layer.mlp = mlp
    norms = []
    for _ in range(4):
        norm = RMSNorm(hidden, eps=1e-6).to(torch.bfloat16)
        norm.weight.data.copy_(
            (1.0 + 0.1 * torch.randn(hidden, generator=gen)).to(torch.bfloat16)
        )
        norms.append(norm)
    (
        layer.input_layernorm,
        layer.post_attention_layernorm,
        layer.pre_feedforward_layernorm,
        layer.post_feedforward_layernorm,
    ) = norms
    layer.enable_moe_block = False
    layer.per_layer_input_gate = None
    layer.register_buffer(
        "layer_scalar",
        torch.tensor([0.75], dtype=torch.bfloat16),
    )
    layer.to("tpu")
    return layer


@pytest.mark.tpu_test
def test_armed_gemma4_layer_compiles_one_fullgraph_on_tpu(monkeypatch, tmp_path):
    """Real Gemma4DecoderLayer + process_weights_after_loading matches unfused."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU")
    if tpu_info.get_chip_version() != pltpu.ChipVersion.TPU_7X:
        pytest.skip("requires TPU v7x")

    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
        model_parallel_is_initialized,
    )

    import vllm_torchtpu.layers  # noqa: F401 - registers TPU FP8 linear adapters

    monkeypatch.setattr(vllm_envs, "VLLM_BATCH_INVARIANT", False)
    vllm_cfg = _vllm_cfg()
    assert (
        gemma4_rmsnorm_patch.maybe_patch_gemma4_rmsnorm_fp8(_model_config(), vllm_cfg)
        is None
    )

    hidden = 1024
    inited_dist = False
    inited_mp = False
    try:
        with (
            set_current_vllm_config(VllmConfig()),
            _rms_norm_priority(TPU_IR_PROVIDER),
        ):
            if not torch.distributed.is_initialized():
                init_distributed_environment(
                    world_size=1,
                    rank=0,
                    local_rank=0,
                    distributed_init_method=f"file://{tmp_path / 'dist_init'}",
                    backend="gloo",
                )
                inited_dist = True
            if not model_parallel_is_initialized():
                initialize_model_parallel(tensor_model_parallel_size=1)
                inited_mp = True
            quant_config = VllmFp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme="dynamic",
            )
            quant_config.is_channel_quant = True
            ref = _build_real_gemma4_layer(quant_config, hidden=hidden)
            layer = _build_real_gemma4_layer(quant_config, hidden=hidden)
            assert gemma4_rmsnorm_patch.arm_gemma4_rmsnorm_fp8(layer, vllm_cfg) == 1  # type: ignore[arg-type]

            assert getattr(
                layer.pre_feedforward_layernorm,
                adapter._FUSED_RMSNORM_SKIP_ATTR,
                False,
            )
            assert hasattr(layer.mlp.gate_up_proj, FUSED_RMSNORM_FP8_ATTR)
            assert not getattr(
                layer.input_layernorm, adapter._FUSED_RMSNORM_SKIP_ATTR, False
            )
            assert not hasattr(layer.self_attn.qkv_proj, FUSED_RMSNORM_FP8_ATTR)

            traced_graphs: list[torch.fx.GraphModule] = []

            def _recording_backend(gm: torch.fx.GraphModule, _example_inputs):
                traced_graphs.append(gm)
                return gm.forward

            compiled = torch.compile(
                layer, backend=_recording_backend, fullgraph=True, dynamic=True
            )
            with torch.no_grad():
                # Inside the op, 128 rows lower to XLA and 512 rows (the
                # FP8_RMSNORM_MIN_TOKENS floor) lower to the Pallas kernel.
                for m in (128, 512):
                    pos = torch.arange(m, device="tpu")
                    x = torch.randn((m, hidden), dtype=torch.bfloat16).to("tpu")
                    # Unarmed twin runs first so quantized_matmul caches its op
                    # outside fullgraph=True tracing.
                    expected, _ = ref(pos, x, None)
                    actual, _ = compiled(pos, x, None)
                    cos = torch.nn.functional.cosine_similarity(
                        actual.cpu().float().flatten(),
                        expected.cpu().float().flatten(),
                        dim=0,
                    )
                    assert cos > 0.9999, f"m={m} cos={float(cos):.6f}"
    finally:
        if inited_mp:
            destroy_model_parallel()
        if inited_dist:
            destroy_distributed_environment()

    # One graph covers both token counts and calls the fused op once.
    assert [_fused_op_node_count(gm) for gm in traced_graphs] == [1]


@pytest.mark.parametrize(
    ("flag_key", "arm_fn_name"),
    [
        (additional_config_flags.FUSED_RMSNORM_FP8_KEY, "arm_gemma4_rmsnorm_fp8"),
        (additional_config_flags.FUSED_GATED_MLP_FP8_KEY, "arm_gemma4_gated_mlp_fp8"),
    ],
    ids=["rmsnorm-fp8", "gated-mlp-fp8"],
)
@pytest.mark.parametrize("enabled", [True, False], ids=["flag-on", "flag-off"])
def test_tpu_runner_load_model_arms_target_model_only(
    monkeypatch, flag_key, arm_fn_name, enabled
):
    """TPUModelRunner.load_model arms only self.model when opted in, never a drafter."""
    import contextlib

    from vllm_torchtpu import model_loader_patches, rope_in_graph_flag
    from vllm_torchtpu.layers.adapter import (
        dp_vocab_parallel,
        expert_placement,
        moe_skip_policy,
    )
    from vllm_torchtpu.runner import distributed_sampling, tpu_runner
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    target_model = nn.Linear(1, 1)
    drafter_model = nn.Linear(1, 1)
    armed_calls: list[tuple[Any, Any]] = []
    relayout_models: list[Any] = []

    monkeypatch.setattr(
        gemma4_rmsnorm_patch,
        arm_fn_name,
        lambda m, cfg: armed_calls.append((m, cfg)) or 0,
    )

    nullctx = lambda *a, **k: contextlib.nullcontext()  # noqa: E731
    real_device = torch.device
    monkeypatch.setattr(
        tpu_runner.torch,
        "device",
        lambda dev, *a, **k: real_device("cpu" if dev == "tpu" else dev, *a, **k),
    )
    monkeypatch.setattr(tpu_runner, "get_tpu_quantization_config", lambda cfg: None)
    monkeypatch.setattr(tpu_runner, "set_vllm_model_wrapper_context", nullctx)
    monkeypatch.setattr(tpu_runner, "set_current_vllm_config", nullctx)
    monkeypatch.setattr(moe_skip_policy, "bf16_policy_scope", nullctx)
    monkeypatch.setattr(expert_placement, "reset_model_state", lambda: None)
    monkeypatch.setattr(expert_placement, "check_routers_permuted", lambda: None)
    monkeypatch.setattr(
        tpu_runner,
        "get_model_loader",
        lambda cfg: SimpleNamespace(load_model=lambda **kw: target_model),
    )
    monkeypatch.setattr(tpu_runner, "validate_online_fp8", lambda *a: None)
    monkeypatch.setattr(
        dp_vocab_parallel, "check_layers_sharded_over_dp", lambda m: False
    )
    monkeypatch.setattr(
        distributed_sampling, "get_vocab_parallel_sampling_config", lambda c: None
    )
    monkeypatch.setattr(rope_in_graph_flag, "in_graph_enabled", lambda c: False)
    monkeypatch.setattr(
        model_loader_patches, "evict_loaded_weights_page_cache", lambda: None
    )
    for flag in (
        "TPU_ROPE_CACHE_TRUNCATE",
        "TPU_ROPE_CACHE_ROW_MAJOR",
        "TPU_MOE_HASH_TABLE_ROW_MAJOR",
        "FUSED_MOE_DECODE_KERNEL",
        "TPU_MOE_SKIP_PADDED_TOKENS",
        "USE_MOE_TP_DECODE_KERNEL",
    ):
        monkeypatch.setattr(tpu_runner.envs, flag, False)

    additional_cfg = {flag_key: True} if enabled else {}
    vllm_cfg = SimpleNamespace(additional_config=additional_cfg)
    drafter = SimpleNamespace(draft_model=drafter_model)
    runner = SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="Gemma4ForCausalLM", quantization=None
        ),
        kv_cache_manager=SimpleNamespace(),
        device_config=SimpleNamespace(),
        vllm_config=vllm_cfg,
        load_config=None,
        mesh=None,
        lora_config=None,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        is_pooling_model=True,
        _pp_is_last=True,
        _two_slot_ckpts=False,
        _is_async_drafter=True,
        speculative_config=SimpleNamespace(use_eagle=lambda: False),
        drafter=None,
        _async_drafter=None,
        _resolve_bf16_moe_skip_policy=lambda: None,
        _prompt_logprobs_unsupported_reason=lambda: None,
        _resolve_static_pooler=lambda: None,
        _init_token_lookback=lambda: None,
        _initialize_pallas_kernels=lambda: None,
        _install_model_all_reduce=lambda: None,
        _arm_hier_reduce_scatter=lambda: None,
        _update_num_xla_graphs=lambda case: None,
        _relayout_tables=lambda m: relayout_models.append(m),
    )

    def _load_async_drafter() -> None:
        runner.drafter = drafter
        runner._async_drafter = drafter

    runner._load_async_drafter = _load_async_drafter
    TPUModelRunner.load_model(cast(Any, runner))
    assert relayout_models == [drafter_model]
    expected_calls = [(target_model, vllm_cfg)] if enabled else []
    assert armed_calls == expected_calls
