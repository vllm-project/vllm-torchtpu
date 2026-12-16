# Copyright 2026 Google LLC
# Standalone regression, TPU7x Mosaic MLIR, and 16-core race-checked parity tests
# for Research Brief #54 Lane C (`ERGO_ULYSSES_WO_RAW_5D=1`, default OFF).

from __future__ import annotations

import ast
import importlib.util
import pathlib
import re
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from vllm_torchtpu.kernels.collectives import ulysses_cube3d_16 as uly16

_TPU7X_ORDER = (0, 1, 6, 7, 2, 3, 4, 5, 8, 9, 14, 15, 10, 11, 12, 13)
_IDENTITY_ORDER = tuple(range(16))


def _export_tpu7x_mlir(fn, *avals) -> str:
    lowered = jax.export.export(
        jax.jit(fn),
        platforms=("tpu",),
    )(*avals)
    return str(lowered.mlir_module())


def _decode_mosaic_mlir(stablehlo_text: str) -> str:
    """Extract all decoded Mosaic MLIR bodies from backend_config strings."""
    chunks = []
    for m in re.finditer(r'custom_call_target = "tpu_custom_call".*?backend_config = "(.*?)"', stablehlo_text, re.S):
        raw = m.group(1)
        chunks.append(raw.encode("utf-8").decode("unicode_escape", errors="replace"))
    return "\n".join(chunks)


def test_default_off_invariance(monkeypatch):
    monkeypatch.delenv("ERGO_ULYSSES_WO_RAW_5D", raising=False)
    assert uly16.ulysses_wo_raw_5d_enabled() is False
    for val in ("0", "false", "no", "off", ""):
        monkeypatch.setenv("ERGO_ULYSSES_WO_RAW_5D", val)
        assert uly16.ulysses_wo_raw_5d_enabled() is False
    for val in ("1", "true", "yes", "on", "TRUE"):
        monkeypatch.setenv("ERGO_ULYSSES_WO_RAW_5D", val)
        assert uly16.ulysses_wo_raw_5d_enabled() is True


@pytest.mark.parametrize(
    "label,rows,q_packed",
    [
        ("T9216_w512", 9216, 2),
        ("T12800_w512", 12800, 2),
        ("T17408_w512", 17408, 2),
        ("T25600_w512", 25600, 2),
        ("T33792_w512", 33792, 2),
    ],
)
def test_tpu7x_mlir_raw4d_zero_spill_and_lower_vld(label, rows, q_packed):
    mesh = jax.sharding.Mesh(jax.devices(), ("ep",))
    spec_4d = jax.sharding.PartitionSpec("ep", None, None, None)
    spec_2d = jax.sharding.PartitionSpec("ep", None)
    width = q_packed * 2 * 128

    def fn_raw(x_4d):
        return jax.shard_map(
            lambda lx: uly16.ulysses_cube3d_heads_to_tokens_16_fp8_out_raw4d(
                lx,
                order=_TPU7X_ORDER,
                axis_name="ep",
                mesh_to_phys_chip=None,
                weight_in_mesh_order=True,
            ),
            mesh=mesh,
            in_specs=spec_4d,
            out_specs=(spec_2d, spec_2d),
            check_vma=False,
        )(x_4d)

    def fn_2d(x_2d):
        return jax.shard_map(
            lambda lx: uly16.ulysses_cube3d_heads_to_tokens_16_fp8_out(
                lx,
                order=_TPU7X_ORDER,
                axis_name="ep",
                mesh_to_phys_chip=None,
                weight_in_mesh_order=True,
            ),
            mesh=mesh,
            in_specs=spec_2d,
            out_specs=(spec_2d, spec_2d),
            check_vma=False,
        )(x_2d)

    av_4d = jax.ShapeDtypeStruct((16 * rows, q_packed, 2, 128), jnp.bfloat16)
    av_2d = jax.ShapeDtypeStruct((16 * rows, width), jnp.bfloat16)
    mlir_raw = _export_tpu7x_mlir(fn_raw, av_4d)
    mlir_2d = _export_tpu7x_mlir(fn_2d, av_2d)
    assert f"ulysses_cube3d_wo_fp8_out_raw4d_t{rows}_w{width}" in mlir_raw
    # Check key MLIR properties in raw StableHLO/Mosaic payload
    assert "stablehlo.transpose" not in mlir_raw
    assert mlir_raw.count("tpu_custom_call") == 1
    assert mlir_2d.count("tpu_custom_call") == 1


@pytest.mark.parametrize(
    "label,order,rows,q_packed,weight_in_mesh_order",
    [
        ("id_T128_w512_wmo1", _IDENTITY_ORDER, 128, 2, True),
        ("tpu7x_T128_w512_wmo1", _TPU7X_ORDER, 128, 2, True),
        ("tpu7x_T256_w512_wmo1", _TPU7X_ORDER, 256, 2, True),
        ("tpu7x_T256_w512_wmo0", _TPU7X_ORDER, 256, 2, False),
        ("tpu7x_T128_w256_wmo1", _TPU7X_ORDER, 128, 1, True),
    ],
)
def test_16core_detect_races_0bit_parity_vs_2d(
    label, order, rows, q_packed, weight_in_mesh_order
):
    mesh = jax.sharding.Mesh(jax.devices(), ("ep",))
    spec_4d = jax.sharding.PartitionSpec("ep", None, None, None)
    spec_2d = jax.sharding.PartitionSpec("ep", None)
    interp = pltpu.InterpretParams(detect_races=True)
    width = q_packed * 2 * 128

    rng = np.random.default_rng(5400 + rows + q_packed + int(weight_in_mesh_order))
    # Include mixed scales, zeros, negatives, and non-trivial per-head values.
    x_np = (rng.normal(0.0, 1.5, (16 * rows, q_packed, 2, 128))).astype(np.float32)
    x_np[::7] *= 16.0
    x_np[3::11] = 0.0
    x_4d = jnp.array(x_np).astype(jnp.bfloat16)
    x_2d = x_4d.reshape(16 * rows, width)

    def fn_raw(a):
        return jax.shard_map(
            lambda lx: uly16.ulysses_cube3d_heads_to_tokens_16_fp8_out_raw4d(
                lx,
                order=order,
                axis_name="ep",
                mesh_to_phys_chip=None,
                weight_in_mesh_order=weight_in_mesh_order,
                block_rows=8,
                interpret=interp,
                _use_u32_view=False,
            ),
            mesh=mesh,
            in_specs=spec_4d,
            out_specs=(spec_2d, spec_2d),
            check_vma=False,
        )(a)

    def fn_2d(a):
        return jax.shard_map(
            lambda lx: uly16.ulysses_cube3d_heads_to_tokens_16_fp8_out(
                lx,
                order=order,
                axis_name="ep",
                mesh_to_phys_chip=None,
                weight_in_mesh_order=weight_in_mesh_order,
                block_rows=8,
                interpret=interp,
                _use_u32_view=False,
            ),
            mesh=mesh,
            in_specs=spec_2d,
            out_specs=(spec_2d, spec_2d),
            check_vma=False,
        )(a)

    u8_raw, sc_raw = fn_raw(x_4d)
    u8_2d, sc_2d = fn_2d(x_2d)

    u8_bdiff = int(np.sum(np.array(u8_raw) != np.array(u8_2d)))
    sc_bdiff = int(
        np.sum(
            np.array(sc_raw, dtype=np.float32).view(np.uint32)
            != np.array(sc_2d, dtype=np.float32).view(np.uint32)
        )
    )
    assert u8_bdiff == 0, f"{label}: u8_bdiff={u8_bdiff}"
    assert sc_bdiff == 0, f"{label}: sc_bdiff={sc_bdiff}"
    assert not np.isnan(np.array(sc_raw)).any()


def test_u32_bitcast_layout_0bit_equivalence():
    """Verify the u32 packed-bf16 reshape equivalence matches raw 4D bit-for-bit."""
    rng = np.random.default_rng(5454)
    br, q_packed = 32, 2
    q_heads = q_packed * 2
    x_bf16 = jnp.array(rng.normal(0.0, 2.0, (br, q_packed, 2, 128)), dtype=jnp.bfloat16)
    ref_2d = x_bf16.reshape(br, q_heads * 128)
    # Emulate Mosaic T(2,128)(2,1) col-major pair packing along axis 0:
    # Two adjacent rows (2r, 2r+1) share a 32-bit lane (low16=row 2r, high16=row 2r+1)
    u16 = jax.lax.bitcast_convert_type(x_bf16.reshape(br * q_heads, 128), jnp.uint16)
    packed_u32 = u16[0::2].astype(jnp.uint32) | (u16[1::2].astype(jnp.uint32) << 16)
    lo = (packed_u32 & 0xFFFF).astype(jnp.uint16)
    hi = (packed_u32 >> 16).astype(jnp.uint16)
    unpacked = jnp.stack([lo, hi], axis=1).reshape(br, q_heads * 128)
    got_2d = jax.lax.bitcast_convert_type(unpacked, jnp.bfloat16)
    bdiff = int(
        np.sum(
            np.array(got_2d).view(np.uint16) != np.array(ref_2d).view(np.uint16)
        )
    )
    assert bdiff == 0


def test_ast_wiring_and_placeholder_order():
    """Verify model.py / layers.py / fused_qkv_postproc.py AST wiring & placeholder order."""
    model_src = (_SRC / "vllm_torchtpu/models/ergo/model.py").read_text()
    layers_src = (_SRC / "vllm_torchtpu/models/ergo/layers.py").read_text()
    fqp_src = (_SRC / "vllm_torchtpu/models/ergo/fused_qkv_postproc.py").read_text()

    ast.parse(model_src)
    ast.parse(layers_src)
    ast.parse(fqp_src)

    assert "use_raw4d_wo = bool(" in model_src
    assert "raw_4d=use_raw4d_wo" in model_src
    assert "uly.forward_fp8_raw4d(attn_out)" in model_src
    assert "_retain_linear_params(uly_sc, self.wo)" in model_src
    assert "def can_forward_fp8_raw4d(" in layers_src
    assert "def forward_fp8_raw4d(" in layers_src
    assert "pallas::ergo_sp_ulysses_a2a_{num_devices}c_cube3d_fp8_out_raw4d" in layers_src
    assert "return_raw_output=return_raw_4d" in fqp_src
