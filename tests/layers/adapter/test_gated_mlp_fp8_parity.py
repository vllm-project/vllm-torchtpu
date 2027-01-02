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
"""CPU and TPU tests for fused gated-MLP activation + dynamic FP8 quantization."""

from __future__ import annotations

import ast
import inspect
import textwrap
from types import SimpleNamespace
from unittest import mock

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu import additional_config_sections, tpu_info
from vllm_torchtpu.kernels import gated_mlp_fp8 as kernel
from vllm_torchtpu.kernels.quantized_matmul.util import (
    quantize_tensor,
    xla_quantized_matmul,
)
from vllm_torchtpu.layers.adapter import gated_mlp_fp8 as adapter
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.layers.adapter.quantization.fp8 import (
    FUSED_GATED_MLP_FP8_ATTR,
    VllmFp8LinearMethodTPU,
)
from vllm_torchtpu.models.gemma4 import patch as gemma4_patch


def _apply_ref_act(gate_f32: jax.Array, act_kind: int) -> jax.Array:
    if act_kind == int(kernel.GatedActivationKind.GELU_TANH):
        return jax.nn.gelu(gate_f32, approximate=True)
    return jax.nn.silu(gate_f32)


def _reference(
    gate_up: jax.Array, w_q: jax.Array, w_s: jax.Array, *, act_kind: int
) -> tuple[jax.Array, jax.Array]:
    d = gate_up.shape[-1] // 2
    act = (
        _apply_ref_act(gate_up[:, :d].astype(jnp.float32), act_kind).astype(
            gate_up.dtype
        )
        * gate_up[:, d:]
    )
    return xla_quantized_matmul(act, w_q, w_s, quantize_activation=True), act


def _fp32_oracle(act: jax.Array, w_q: jax.Array, w_s: jax.Array) -> jax.Array:
    w_f32 = w_q.astype(jnp.float32) * jnp.expand_dims(w_s, 0)
    return (act.astype(jnp.float32) @ w_f32).astype(act.dtype)


def _vllm_cfg(
    *,
    enabled: bool = True,
    model_type: str = "gemma4_text",
    lora: bool = False,
):
    extra: dict[str, object] = {}
    if enabled:
        extra[additional_config_sections.FUSED_GATED_MLP_FP8_KEY] = True
    model_cfg = SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type=model_type),
    )
    return SimpleNamespace(
        additional_config=extra,
        lora_config=SimpleNamespace() if lora else None,
        model_config=model_cfg,
    )


def _make_stub_down_proj(
    d: int = 256,
    n: int = 128,
    *,
    prefix: str = "model.layers.0.mlp.down_proj",
    flipped: bool = True,
    input_is_parallel: bool = True,
    weight_dtype: torch.dtype = torch.float8_e4m3fn,
    scale_dtype: torch.dtype = torch.float32,
    rejection_reason: str | None = None,
):
    from vllm.model_executor.layers.linear import RowParallelLinear

    qm = VllmFp8LinearMethodTPU.__new__(VllmFp8LinearMethodTPU)
    qm.w8a16_max_rows = 0
    qm.online_fp8 = False
    qm.online_fp8_policy = None
    qm.block_quant = False
    qm.canonical_fp8_xla_rejection_reason = (  # type: ignore[method-assign]
        lambda _layer: rejection_reason
    )

    layer = RowParallelLinear.__new__(RowParallelLinear)
    torch.nn.Module.__init__(layer)
    layer.prefix = prefix
    layer.quant_method = qm
    layer.input_is_parallel = input_is_parallel
    layer.return_bias = True
    layer.skip_bias_add = False
    layer.tp_size = 1
    layer.tp_rank = 0
    layer.reduce_results = False
    layer.register_parameter("bias", None)
    w = torch.zeros((d, n), dtype=weight_dtype)
    s = torch.ones((n,), dtype=scale_dtype)
    layer.register_parameter("weight", torch.nn.Parameter(w, requires_grad=False))
    layer.register_parameter("weight_scale", torch.nn.Parameter(s, requires_grad=False))
    if flipped:
        setattr(layer, WEIGHT_FLIPPED_ATTR, True)
    return layer


def test_select_block_m_cpu():
    vmem = 64 * 1024 * 1024
    # Gemma 4 31B TP=2 decode (256 x 10752) uses 2-tile pipeline (bm=128).
    assert kernel.select_block_m(256, 10752, vmem) == 128
    assert kernel.select_block_m(512, 10752, vmem) == 128
    assert kernel.select_block_m(2048, 10752, vmem) == 128
    # Unaligned custom decode bucket (216 = 27*8) uses single-tile bm=m.
    assert kernel.select_block_m(216, 10752, vmem) == 216
    assert kernel.select_block_m(128, 5376, vmem) == 64
    assert kernel.select_block_m(128, 64, vmem) is None
    assert kernel.select_block_m(128, 192, vmem) is None


def test_gemma4_mlp_forward_source_contract_cpu():
    """Fail if the pinned vLLM Gemma4MLP.forward changes its call structure."""
    from vllm.model_executor.models.gemma4 import Gemma4MLP

    orig = getattr(
        Gemma4MLP, gemma4_patch._GATED_MLP_ORIG_FORWARD_ATTR, Gemma4MLP.forward
    )
    tree = ast.parse(textwrap.dedent(inspect.getsource(orig)))
    fn = tree.body[0]
    assert isinstance(fn, ast.FunctionDef) and fn.name == "forward"
    # Expected 4 statements: gate_up, _ = self.gate_up_proj(x);
    # x = self.act_fn(gate_up); x, _ = self.down_proj(x); return x.
    stmts = [
        s
        for s in fn.body
        if not (
            isinstance(s, ast.Expr)
            and isinstance(s.value, ast.Constant)
            and isinstance(s.value.value, str)
        )
    ]
    assert len(stmts) == 4
    calls = [
        node.func.attr
        for node in ast.walk(fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    ]
    assert calls == ["gate_up_proj", "act_fn", "down_proj"]


def test_gemma4_gated_mlp_eligibility_and_on_to_off_cpu(monkeypatch):
    """Verify eligibility gates and that unarmed MLPs still run orig_forward."""
    from vllm import envs as vllm_envs
    from vllm.model_executor.layers.activation import GeluAndMul
    from vllm.model_executor.models.gemma4 import Gemma4MLP

    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_7X)
    monkeypatch.setattr(vllm_envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(adapter, "register_op", lambda: None)

    # Disabled / non-gemma4 / LoRA / batch-invariant / non-v7x checks.
    assert (
        gemma4_patch._check_gated_mlp_eligible(
            _vllm_cfg(enabled=False).model_config, _vllm_cfg(enabled=False)
        )
        is False
    )
    cfg_other = _vllm_cfg(model_type="llama")
    assert (
        gemma4_patch._check_gated_mlp_eligible(cfg_other.model_config, cfg_other)
        is False
    )
    cfg_lora = _vllm_cfg(lora=True)
    assert (
        gemma4_patch._check_gated_mlp_eligible(cfg_lora.model_config, cfg_lora) is False
    )
    cfg_ok = _vllm_cfg()
    assert gemma4_patch._check_gated_mlp_eligible(cfg_ok.model_config, cfg_ok) is True

    monkeypatch.setattr(vllm_envs, "VLLM_BATCH_INVARIANT", True)
    assert gemma4_patch._check_gated_mlp_eligible(cfg_ok.model_config, cfg_ok) is None
    monkeypatch.setattr(vllm_envs, "VLLM_BATCH_INVARIANT", False)

    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_V6E)
    assert gemma4_patch._check_gated_mlp_eligible(cfg_ok.model_config, cfg_ok) is None
    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_7X)

    # Patch Gemma4MLP.forward and verify on-to-off isolation in the same process.
    orig_fwd = Gemma4MLP.forward
    try:
        assert (
            gemma4_patch.maybe_patch_gemma4_gated_mlp_fp8(cfg_ok.model_config, cfg_ok)
            is None
        )

        def _make_mlp():
            m = Gemma4MLP.__new__(Gemma4MLP)
            torch.nn.Module.__init__(m)
            m.gate_up_proj = lambda x: (x, None)  # type: ignore[assignment]
            m.act_fn = mock.MagicMock(
                spec=GeluAndMul,
                side_effect=lambda gu: gu[:, : gu.shape[-1] // 2],
            )
            m.act_fn.approximate = "tanh"
            down = _make_stub_down_proj(d=256, n=128)
            seen_widths: list[int] = []
            down.forward = (  # type: ignore[method-assign]
                lambda inp: (seen_widths.append(inp.shape[-1]) or inp[:, :128], None)
            )
            m.down_proj = down
            return m, seen_widths

        armed_mlp, armed_widths = _make_mlp()
        unarmed_mlp, unarmed_widths = _make_mlp()

        assert gemma4_patch.arm_gemma4_gated_mlp_fp8(armed_mlp, cfg_ok) == 1
        assert (
            gemma4_patch.arm_gemma4_gated_mlp_fp8(unarmed_mlp, _vllm_cfg(enabled=False))
            == 0
        )

        x = torch.zeros((4, 512), dtype=torch.bfloat16)
        armed_mlp(x)
        unarmed_mlp(x)

        # Armed MLP passes full 2*D gate_up straight to down_proj (skipping act_fn).
        assert armed_widths == [512]
        assert armed_mlp.act_fn.call_count == 0
        # Unarmed MLP runs orig_forward: calls act_fn and passes width D to down_proj.
        assert unarmed_widths == [256]
        assert unarmed_mlp.act_fn.call_count == 1
    finally:
        Gemma4MLP.forward = orig_fwd  # type: ignore[method-assign]
        if hasattr(Gemma4MLP, gemma4_patch._GATED_MLP_ORIG_FORWARD_ATTR):
            delattr(Gemma4MLP, gemma4_patch._GATED_MLP_ORIG_FORWARD_ATTR)


def test_arm_mlp_guards_and_fp8_apply_dispatch_cpu(monkeypatch):
    """Verify arm_mlp rejections and VllmFp8LinearMethodTPU.apply width-2K dispatch."""
    from vllm.model_executor.layers.activation import GeluAndMul

    vmem = 64 * 1024 * 1024
    monkeypatch.setattr(adapter, "register_op", lambda: None)

    def _mlp_with(down_proj):
        m = torch.nn.Module()
        act = mock.MagicMock(spec=GeluAndMul)
        act.approximate = "tanh"
        m.act_fn = act
        m.down_proj = down_proj
        return m

    # Drafter, unflipped, non-floating scale, and canonical rejections return False.
    for down in (
        _make_stub_down_proj(prefix="draft_model.layers.0.mlp.down_proj"),
        _make_stub_down_proj(input_is_parallel=False),
        _make_stub_down_proj(flipped=False),
        _make_stub_down_proj(scale_dtype=torch.int32),
        _make_stub_down_proj(rejection_reason="block-scaled"),
        torch.nn.Linear(256, 128),
    ):
        mlp = _mlp_with(down)
        assert adapter.arm_mlp(mlp, down, vmem) is False  # type: ignore[arg-type]
        assert not hasattr(down, FUSED_GATED_MLP_FP8_ATTR)

    # Valid layer arms and dispatches only when input width == 2 * K.
    down = _make_stub_down_proj(d=256, n=128)
    mlp = _mlp_with(down)
    assert adapter.arm_mlp(mlp, down, vmem) is True
    assert hasattr(down, FUSED_GATED_MLP_FP8_ATTR)

    fused_calls: list[tuple[int, ...]] = []
    unfused_calls: list[tuple[int, ...]] = []
    monkeypatch.setattr(
        down,
        FUSED_GATED_MLP_FP8_ATTR,
        lambda x, w, ws, w8: (
            fused_calls.append(tuple(x.shape)) or torch.zeros(x.shape[0], w.shape[-1])
        ),
    )
    monkeypatch.setattr(
        "vllm_torchtpu.layers.adapter.quantization.fp8.quantized_matmul",
        lambda x, w, ws, w8a16_max_rows=0: (
            unfused_calls.append(tuple(x.shape)) or torch.zeros(x.shape[0], w.shape[-1])
        ),
    )

    # Width 2*K=512 hits fused path; width K=256 (e.g. SP partial sum) hits unfused.
    down.quant_method.apply(down, torch.zeros(8, 512, dtype=torch.bfloat16))
    down.quant_method.apply(down, torch.zeros(8, 256, dtype=torch.bfloat16))
    assert fused_calls == [(8, 512)]
    assert unfused_calls == [(8, 256)]


def test_w8a16_fallback_and_fused_apply_arg_slots_cpu(monkeypatch):
    """Verify w8a16_max_rows skips Pallas and lands in the right fused op arg slot."""
    from jax.experimental import pallas as pl
    from vllm.model_executor.layers.activation import SiluAndMul

    from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul

    # 1. Kernel-level: w8a16_max_rows >= m skips pallas_call and matches W8A16 XLA.
    m, d, n = 128, 256, 64
    vmem = 64 * 1024 * 1024
    k1, k2 = jax.random.split(jax.random.PRNGKey(11))
    gu = jax.random.normal(k1, (m, 2 * d), dtype=jnp.float32).astype(jnp.bfloat16)
    w_q = (jax.random.normal(k2, (d, n)) * 2.0).astype(jnp.float8_e4m3fn)
    w_s = jnp.full((n,), 0.05, dtype=jnp.float32)

    pallas_calls = 0

    def _fail_pallas(*_a, **_kw):
        nonlocal pallas_calls
        pallas_calls += 1
        raise AssertionError("pallas_call should not run when m <= w8a16_max_rows")

    monkeypatch.setattr(pl, "pallas_call", _fail_pallas)
    got = kernel.fused_gated_act_fp8_matmul(
        gu,
        w_q,
        w_s,
        act_kind=int(kernel.GatedActivationKind.SILU),
        w8a16_max_rows=m,
        vmem_capacity_bytes=vmem,
    )
    act = jax.nn.silu(gu[:, :d].astype(jnp.float32)).astype(jnp.bfloat16) * gu[:, d:]
    ref = xla_quantized_matmul(act, w_q, w_s, quantize_activation=False)
    assert pallas_calls == 0
    assert jnp.array_equal(got, ref)

    # 2. Adapter-level: real _fused_apply forwards act_kind (slot 3) and
    #    w8a16_max_rows (slot 4) distinctly when both are nonzero.
    captured_args: list[tuple[object, ...]] = []
    monkeypatch.setattr(adapter, "register_op", lambda: None)
    monkeypatch.setitem(
        adapter._ops,
        "matmul",
        lambda *args: captured_args.append(args) or torch.zeros(args[0].shape[0], 128),
    )
    monkeypatch.setattr(adapter, "_is_fusible_input", lambda _x: True)

    down = _make_stub_down_proj(d=256, n=128)
    down.quant_method.w8a16_max_rows = 64
    mlp = torch.nn.Module()
    mlp.act_fn = mock.MagicMock(spec=SiluAndMul)
    mlp.down_proj = down
    assert adapter.arm_mlp(mlp, down, vmem) is True

    down.quant_method.apply(down, torch.zeros(128, 512, dtype=torch.bfloat16))
    assert len(captured_args) == 1
    assert captured_args[0][3] == int(kernel.GatedActivationKind.SILU)  # 1
    assert captured_args[0][4] == 64
    assert captured_args[0][5] == vmem


def test_kernel_input_and_tile_validation_cpu():
    """Verify standalone kernel guards on dtype, rank, d/bm alignment, VMEM, and w_s."""
    vmem = 64 * 1024 * 1024
    assert kernel.select_block_m(128, 64, vmem) is None
    assert kernel.select_block_m(128, 192, vmem) is None
    assert kernel.select_block_m(0, 128, vmem) is None
    assert kernel.select_block_m(128, 128, 0) is None

    gu = jnp.zeros((128, 256), dtype=jnp.bfloat16)
    w_q = jnp.zeros((128, 64), dtype=jnp.float8_e4m3fn)
    w_s = jnp.ones((64,), dtype=jnp.float32)

    for bad_dt in (jnp.bfloat16, jnp.float32, jnp.int8):
        with pytest.raises(ValueError, match="1-byte floating FP8"):
            kernel.fused_gated_act_fp8_quant(
                gu, bad_dt, bm=64, vmem_capacity_bytes=vmem
            )
        with pytest.raises(ValueError, match="1-byte floating FP8"):
            kernel.fused_gated_act_fp8_matmul(
                gu, jnp.zeros((128, 64), dtype=bad_dt), w_s, vmem_capacity_bytes=vmem
            )

    for bad_gu in (
        jnp.zeros((256,), dtype=jnp.bfloat16),
        jnp.zeros((1, 128, 256), dtype=jnp.bfloat16),
        jnp.zeros((128, 256), dtype=jnp.float32),
        jnp.zeros((128, 255), dtype=jnp.bfloat16),
        jnp.zeros((128, 0), dtype=jnp.bfloat16),
    ):
        with pytest.raises(ValueError):
            kernel.fused_gated_act_fp8_matmul(
                bad_gu, w_q, w_s, vmem_capacity_bytes=vmem
            )

    with pytest.raises(ValueError, match="d >= 128"):
        kernel.fused_gated_act_fp8_quant(
            jnp.zeros((128, 128), dtype=jnp.bfloat16),
            jnp.float8_e4m3fn,
            bm=64,
            vmem_capacity_bytes=vmem,
        )
    for m_bad, bm_bad, vmem_bad in (
        (12, 12, vmem),
        (128, 16, vmem),
        (128, 64, 1024),
    ):
        with pytest.raises(ValueError, match="Invalid tile config"):
            kernel.fused_gated_act_fp8_quant(
                jnp.zeros((m_bad, 256), dtype=jnp.bfloat16),
                jnp.float8_e4m3fn,
                bm=bm_bad,
                vmem_capacity_bytes=vmem_bad,
            )

    with pytest.raises(ValueError, match="Expected 2D w_q"):
        kernel.fused_gated_act_fp8_matmul(
            gu,
            jnp.zeros((128, 64, 1), dtype=jnp.float8_e4m3fn),
            w_s,
            vmem_capacity_bytes=vmem,
        )
    for bad_ws in (
        jnp.ones((64, 1), dtype=jnp.float32),
        jnp.ones((1, 64), dtype=jnp.float32),
        jnp.ones((65,), dtype=jnp.float32),
        jnp.ones((64,), dtype=jnp.int32),
    ):
        with pytest.raises(ValueError, match="Expected 1D"):
            kernel.fused_gated_act_fp8_matmul(gu, w_q, bad_ws, vmem_capacity_bytes=vmem)

    for bad_act in (99, True):
        with pytest.raises(ValueError, match="Unsupported gated activation"):
            kernel.fused_gated_act_fp8_matmul(
                gu, w_q, w_s, act_kind=bad_act, vmem_capacity_bytes=vmem
            )

    with pytest.raises(ValueError, match="vmem_capacity_bytes must be positive"):
        kernel.fused_gated_act_fp8_matmul(gu, w_q, w_s, vmem_capacity_bytes=0)


@pytest.mark.parametrize("act_kind", [0, 1])
@pytest.mark.parametrize("per_tensor_scale", [False, True])
def test_kernel_pallas_interpret_parity_cpu(monkeypatch, act_kind, per_tensor_scale):
    """Run _gated_act_fp8_kernel + fused_gated_act_fp8_matmul via Pallas interpret."""
    orig_pallas_call = pl.pallas_call
    pallas_calls = 0

    def _interpret_pallas_call(
        f, *, out_shape, grid_spec, compiler_params=None, name=None
    ):
        nonlocal pallas_calls
        del compiler_params
        pallas_calls += 1
        return orig_pallas_call(
            f,
            out_shape=out_shape,
            grid_spec=pl.GridSpec(
                grid=grid_spec.grid,
                in_specs=grid_spec.in_specs,
                out_specs=grid_spec.out_specs,
            ),
            interpret=True,
            name=name,
        )

    monkeypatch.setattr(pl, "pallas_call", _interpret_pallas_call)

    m, d, n = 128, 256, 64
    vmem = 64 * 1024 * 1024
    k1, k2 = jax.random.split(jax.random.key(19 + act_kind))
    gu = jax.random.normal(k1, (m, 2 * d), jnp.float32).astype(jnp.bfloat16)
    w = jax.random.normal(k2, (d, n), jnp.float32) * 0.05
    w_q, w_s_ch = quantize_tensor(w.T, jnp.float8_e4m3fn)
    w_q = w_q.T
    w_s = (
        jnp.array([0.05], dtype=jnp.float32) if per_tensor_scale else w_s_ch.reshape(-1)
    )

    out = kernel.fused_gated_act_fp8_matmul(
        gu, w_q, w_s, act_kind=act_kind, w8a16_max_rows=0, vmem_capacity_bytes=vmem
    )
    assert pallas_calls == 1
    ref, _ = _reference(gu, w_q, w_s, act_kind=act_kind)
    assert out.shape == (m, n) and out.dtype == jnp.bfloat16
    f = np.asarray(out.astype(jnp.float32))
    r = np.asarray(ref.astype(jnp.float32))
    cos = float(np.sum(f * r) / (np.linalg.norm(f) * np.linalg.norm(r)))
    rms_rel = float(np.linalg.norm(f - r) / np.linalg.norm(r))
    assert cos > 0.9997
    assert rms_rel < 0.025, f"fused vs ref RMS rel diff too high: {rms_rel:.6f}"


@pytest.mark.tpu_test
@pytest.mark.parametrize("m", [128, 256, 2048])
@pytest.mark.parametrize("d", [10752, 2688])
@pytest.mark.parametrize("act_kind", [0, 1])
def test_fused_quant_intermediate_bit_accuracy_tpu(m, d, act_kind):
    """Compare fused (x_q, x_s) directly against quantize_tensor(act): <=1 FP8 bin."""
    if jax.devices()[0].platform != "tpu":
        pytest.skip("requires TPU")

    vmem = int(pltpu.get_tpu_info().vmem_capacity_bytes)
    bm = kernel.select_block_m(m, d, vmem)
    assert bm is not None

    gu = jax.random.normal(jax.random.key(11), (m, 2 * d), jnp.float32).astype(
        jnp.bfloat16
    )
    x_q, x_s = jax.jit(
        lambda x: kernel.fused_gated_act_fp8_quant(
            x, jnp.float8_e4m3fn, act_kind, bm=bm, vmem_capacity_bytes=vmem
        )
    )(gu)

    @jax.jit
    def _ref_quant(x):
        act = (
            _apply_ref_act(x[:, :d].astype(jnp.float32), act_kind).astype(x.dtype)
            * x[:, d:]
        )
        return quantize_tensor(act, jnp.float8_e4m3fn)

    ref_q, ref_s = _ref_quant(gu)

    u8_fused = np.asarray(jax.lax.bitcast_convert_type(x_q, jnp.uint8))
    u8_ref = np.asarray(jax.lax.bitcast_convert_type(ref_q, jnp.uint8))
    exact_frac = float(np.mean(u8_fused == u8_ref))
    same_sign = (u8_fused >> 7) == (u8_ref >> 7)
    bin_diff = np.where(
        same_sign,
        np.abs((u8_fused & 0x7F).astype(np.int16) - (u8_ref & 0x7F).astype(np.int16)),
        (u8_fused & 0x7F).astype(np.int16) + (u8_ref & 0x7F).astype(np.int16),
    )
    s_fused = np.asarray(x_s)
    s_ref = np.asarray(ref_s)
    max_scale_rel = float(np.max(np.abs(s_fused - s_ref) / np.maximum(s_ref, 1e-12)))

    assert exact_frac >= 0.965, (
        f"Expected >=96.5% bit-exact FP8 elements, got {exact_frac:.4f}"
    )
    assert int(np.max(bin_diff)) <= 1, f"Max FP8 bin diff {int(np.max(bin_diff))} > 1"
    assert max_scale_rel < 1e-2, f"Max scale rel diff too high: {max_scale_rel:.6e}"


@pytest.mark.tpu_test
@pytest.mark.parametrize("m", [128, 216, 256, 512, 2048, 16384])
@pytest.mark.parametrize(
    "d,n",
    [(10752, 5376), (9728, 4096), (5376, 5376), (5632, 4096), (1024, 512)],
)
@pytest.mark.parametrize("act_kind", [0, 1])
def test_fused_matches_unfused_tpu(m, d, n, act_kind):
    if jax.devices()[0].platform != "tpu":
        pytest.skip("requires TPU")
    if m == 16384 and d not in (10752, 5376):
        pytest.skip("16k covered on Gemma 4 TP=2 and TP=4 shapes")

    vmem = int(pltpu.get_tpu_info().vmem_capacity_bytes)
    bm = kernel.select_block_m(m, d, vmem)
    assert bm is not None, f"Expected valid block_m for (m={m}, d={d})"

    k1, k2 = jax.random.split(jax.random.key(42))
    gate_up = jax.random.normal(k1, (m, 2 * d), jnp.float32).astype(jnp.bfloat16)
    w = jax.random.normal(k2, (d, n), jnp.float32) * 0.02
    w_q, w_s = quantize_tensor(w.T, jnp.float8_e4m3fn)
    w_q, w_s = w_q.T, w_s.reshape(-1)

    with mock.patch.object(
        kernel, "fused_gated_act_fp8_quant", wraps=kernel.fused_gated_act_fp8_quant
    ) as quant_spy:
        fused = jax.jit(
            lambda gu, wq, ws: kernel.fused_gated_act_fp8_matmul(
                gu,
                wq,
                ws,
                act_kind=act_kind,
                w8a16_max_rows=0,
                vmem_capacity_bytes=vmem,
            )
        )(gate_up, w_q, w_s)
        assert quant_spy.call_count == 1
    ref, act = jax.jit(lambda gu, wq, ws: _reference(gu, wq, ws, act_kind=act_kind))(
        gate_up, w_q, w_s
    )
    oracle = jax.jit(_fp32_oracle)(act, w_q, w_s)

    assert fused.shape == ref.shape and fused.dtype == ref.dtype
    f = np.asarray(fused.astype(jnp.float32))
    r = np.asarray(ref.astype(jnp.float32))
    o = np.asarray(oracle.astype(jnp.float32))

    cos_fr = float(np.sum(f * r) / (np.linalg.norm(f) * np.linalg.norm(r)))
    rms_rel_fr = float(np.linalg.norm(f - r) / np.linalg.norm(r))
    cos_fo = float(np.sum(f * o) / (np.linalg.norm(f) * np.linalg.norm(o)))
    cos_ro = float(np.sum(r * o) / (np.linalg.norm(r) * np.linalg.norm(o)))

    assert cos_fr > 0.9997, f"fused vs ref cosine too low: {cos_fr:.6f}"
    assert rms_rel_fr < 0.025, f"fused vs ref RMS rel diff too high: {rms_rel_fr:.6f}"
    assert cos_fo > 0.9995, f"fused vs fp32 oracle cosine too low: {cos_fo:.6f}"
    assert abs(cos_fo - cos_ro) < 2e-4, (
        f"fused vs oracle ({cos_fo:.6f}) diverged from ref vs oracle ({cos_ro:.6f})"
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("act_kind", [0, 1])
def test_fused_matches_unfused_per_tensor_scale_tpu(act_kind):
    """Verify per-tensor (1,) w_s magnitude and direction parity on TPU."""
    if jax.devices()[0].platform != "tpu":
        pytest.skip("requires TPU")

    m, d, n = 256, 1024, 512
    vmem = int(pltpu.get_tpu_info().vmem_capacity_bytes)
    k1, k2 = jax.random.split(jax.random.key(99 + act_kind))
    gate_up = jax.random.normal(k1, (m, 2 * d), jnp.float32).astype(jnp.bfloat16)
    w_q = (jax.random.normal(k2, (d, n), jnp.float32) * 0.5).astype(jnp.float8_e4m3fn)
    w_s = jnp.array([0.05], dtype=jnp.float32)

    with mock.patch.object(
        kernel, "fused_gated_act_fp8_quant", wraps=kernel.fused_gated_act_fp8_quant
    ) as quant_spy:
        fused = jax.jit(
            lambda gu, wq, ws: kernel.fused_gated_act_fp8_matmul(
                gu,
                wq,
                ws,
                act_kind=act_kind,
                w8a16_max_rows=0,
                vmem_capacity_bytes=vmem,
            )
        )(gate_up, w_q, w_s)
        assert quant_spy.call_count == 1
    ref, _ = jax.jit(lambda gu, wq, ws: _reference(gu, wq, ws, act_kind=act_kind))(
        gate_up, w_q, w_s
    )

    f = np.asarray(fused.astype(jnp.float32))
    r = np.asarray(ref.astype(jnp.float32))
    cos_fr = float(np.sum(f * r) / (np.linalg.norm(f) * np.linalg.norm(r)))
    rms_rel_fr = float(np.linalg.norm(f - r) / np.linalg.norm(r))
    assert cos_fr > 0.9997, f"per-tensor fused vs ref cosine too low: {cos_fr:.6f}"
    assert rms_rel_fr < 0.025, (
        f"per-tensor fused vs ref RMS rel diff too high: {rms_rel_fr:.6f}"
    )


@pytest.mark.tpu_test
def test_fused_mlp_forward_torch_compile_tpu_backend(monkeypatch, tmp_path):
    """Build real FP8 down_proj via process_weights_after_loading, compile once,
    and assert one dynamic FX graph covers m=256 (fused) and m=64/32 (fallback)."""
    if jax.devices()[0].platform != "tpu":
        pytest.skip("requires TPU")

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
        model_parallel_is_initialized,
    )
    from vllm.model_executor.layers.activation import GeluAndMul
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        RowParallelLinear,
    )
    from vllm.model_executor.models import gemma4 as gemma4_mod

    from vllm_torchtpu.layers.adapter.linear_common import quantized_matmul
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8Config

    d, n = 512, 256
    vmem = int(pltpu.get_tpu_info().vmem_capacity_bytes)
    quant_traced_m: list[int] = []
    real_quant = kernel.fused_gated_act_fp8_quant

    def _spy_quant(gate_up, quant_dtype, act_kind=0, *, bm, vmem_capacity_bytes):
        quant_traced_m.append(int(gate_up.shape[0]))
        return real_quant(
            gate_up,
            quant_dtype,
            act_kind,
            bm=bm,
            vmem_capacity_bytes=vmem_capacity_bytes,
        )

    monkeypatch.setattr(kernel, "fused_gated_act_fp8_quant", _spy_quant)
    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_7X)

    orig_fwd = gemma4_mod.Gemma4MLP.forward
    inited_dist = False
    inited_mp = False
    try:
        cfg = _vllm_cfg()
        gemma4_patch.maybe_patch_gemma4_gated_mlp_fp8(cfg.model_config, cfg)

        mlp = gemma4_mod.Gemma4MLP.__new__(gemma4_mod.Gemma4MLP)
        torch.nn.Module.__init__(mlp)
        gu_layer = MergedColumnParallelLinear.__new__(MergedColumnParallelLinear)
        torch.nn.Module.__init__(gu_layer)
        gu_layer.forward = lambda x: (x, None)  # type: ignore[method-assign]
        mlp.gate_up_proj = gu_layer

        fp8_cfg = VllmFp8Config(
            is_checkpoint_fp8_serialized=True, activation_scheme="dynamic"
        )
        fp8_cfg.is_channel_quant = True
        vcfg = VllmConfig()
        vcfg.model_config = SimpleNamespace(dtype=torch.bfloat16, is_moe=False)  # type: ignore[assignment]
        with set_current_vllm_config(vcfg):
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
                initialize_model_parallel(1, 1)
                inited_mp = True
            act_fn = GeluAndMul(approximate="tanh")
            down_proj = RowParallelLinear(
                d,
                n,
                bias=False,
                input_is_parallel=True,
                return_bias=True,
                reduce_results=False,
                disable_tp=True,
                quant_config=fp8_cfg,
                prefix="model.layers.0.mlp.down_proj",
            )
        assert isinstance(down_proj.quant_method, VllmFp8LinearMethodTPU)
        # Populate checkpoint-shaped [N, D] FP8 weights and run real post-load path.
        w_fp8 = (torch.randn((n, d), dtype=torch.float32) * 0.02).to(
            torch.float8_e4m3fn
        )
        w_scale = torch.full((n, 1), 0.02, dtype=torch.float32)
        down_proj.weight = torch.nn.Parameter(w_fp8.to("tpu"), requires_grad=False)
        down_proj.weight_scale = torch.nn.Parameter(
            w_scale.to("tpu"), requires_grad=False
        )
        down_proj.quant_method.process_weights_after_loading(down_proj)
        mlp.act_fn = act_fn
        mlp.down_proj = down_proj

        assert adapter.arm_mlp(mlp, down_proj, vmem) is True

        traced_graphs: list[torch.fx.GraphModule] = []

        def _recording_backend(gm: torch.fx.GraphModule, _example_inputs):
            traced_graphs.append(gm)
            return gm.forward

        compiled_dyn = torch.compile(
            mlp,
            backend=_recording_backend,
            dynamic=True,
            fullgraph=True,
        )
        compiled_tpu = torch.compile(mlp, backend="tpu", fullgraph=True)

        with torch.no_grad():
            for m, expected_quant_m in ((256, [256]), (64, []), (32, [])):
                gu_tpu = torch.randn((m, 2 * d), dtype=torch.bfloat16).to("tpu")
                quant_traced_m.clear()
                out_compiled = compiled_tpu(gu_tpu).cpu().float()
                assert quant_traced_m == expected_quant_m, (
                    f"m={m}: expected Pallas trace {expected_quant_m}, "
                    f"got {quant_traced_m}"
                )
                compiled_dyn(gu_tpu)
                ref = (
                    quantized_matmul(
                        act_fn(gu_tpu), down_proj.weight, down_proj.weight_scale
                    )
                    .cpu()
                    .float()
                )
                assert out_compiled.shape == (m, n)
                if m < kernel.FP8_MIN_TOKENS:
                    # Small-bucket XLA fallback is bit-identical to unpatched
                    # GeluAndMul + quantized_matmul on TPU.
                    assert torch.equal(out_compiled, ref), f"m={m} not bit-identical"
                else:
                    cos = float(
                        torch.sum(out_compiled * ref)
                        / (torch.linalg.norm(out_compiled) * torch.linalg.norm(ref))
                    )
                    rms_rel = float(
                        torch.linalg.norm(out_compiled - ref) / torch.linalg.norm(ref)
                    )
                    assert cos > 0.9997, f"m={m} compiled fullgraph cos={cos:.6f}"
                    assert rms_rel < 0.025, (
                        f"m={m} compiled fullgraph rms_rel={rms_rel:.6f}"
                    )

        assert len(traced_graphs) == 1, (
            f"Expected 1 dynamic FX graph, got {len(traced_graphs)}"
        )
    finally:
        gemma4_mod.Gemma4MLP.forward = orig_fwd  # type: ignore[method-assign]
        if hasattr(gemma4_mod.Gemma4MLP, gemma4_patch._GATED_MLP_ORIG_FORWARD_ATTR):
            delattr(gemma4_mod.Gemma4MLP, gemma4_patch._GATED_MLP_ORIG_FORWARD_ATTR)
        if inited_mp:
            destroy_model_parallel()
        if inited_dist:
            destroy_distributed_environment()
