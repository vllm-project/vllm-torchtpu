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
"""Unit and TPU7x SparseCore MLIR export tests for ``ERGO_SP_RAGGED_GATHER_V3=1``."""

from __future__ import annotations

import os
import sys
import types
import warnings
from unittest.mock import MagicMock, patch

import jax
import jax.export as jexport
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu_sc as plsc
from jax.sharding import (
    AbstractDevice,
    AbstractMesh,
    AxisType,
    NamedSharding,
    PartitionSpec as P,
    use_abstract_mesh,
)

from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_ag_stream_16 import (
    all_gather_stream_16_local,
)
from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor
from vllm_torchtpu.kernels.sparse_core import ragged_gather_reduce_v3 as rgr3
from vllm_torchtpu.kernels.sparse_core import ragged_gather_v3 as rg3
from vllm_torchtpu.kernels.sparse_core.ragged_gather_v3 import (
    _flat_partition_reference,
    _select_flat_partition,
    _select_fp8_colpacked_partition,
    _unpack_colpacked_fp8_to_bf16_reference,
    ragged_gather_fp8_colpacked_v3,
    ragged_gather_v3,
)


def _import_fused_moe_gmm():
    """Import fused_moe_gmm cleanly in minimal CPU venvs without torch."""
    if "vllm_torchtpu.layers" not in sys.modules:
        pkg = types.ModuleType("vllm_torchtpu.layers")
        pkg.__path__ = [
            os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(rg3.__file__))),
                "layers",
            )
        ]
        sys.modules["vllm_torchtpu.layers"] = pkg
    from vllm_torchtpu.layers.core import fused_moe_gmm as fmg

    return fmg


def _tpu7x_mesh() -> AbstractMesh:
    return AbstractMesh(
        (1,),
        ("x",),
        axis_types=(AxisType.Auto,),
        abstract_device=AbstractDevice("TPU7x", 2, "tpu"),
    )


@pytest.mark.parametrize(
    "hidden_size,packing,expected",
    [
        (8192, 2, (4, 8, 2048)),  # Ergo BF16: 4 col x 8 row
        (8192, 4, (4, 8, 2048)),  # Ergo INT8/FP8: 4 col x 8 row
        (8192, 1, (8, 4, 1024)),  # Ergo F32: 8 col x 4 row
        (4096, 2, (2, 16, 2048)),  # Half-width BF16
        (2048, 2, (1, 32, 2048)),  # Single col part
        (100, 2, None),  # Unaligned -> clean fallback to v2
    ],
)
def test_select_flat_partition_tpu7x(hidden_size: int, packing: int, expected):
    # TPU7x SparseCore: 2 cores x 16 subcores = 32, 16 lanes, 512 KiB VMEM.
    got = _select_flat_partition(
        hidden_size=hidden_size,
        packing=packing,
        num_cores_total=32,
        num_lanes=16,
        vmem_capacity_bytes=524288,
    )
    assert got == expected


@pytest.mark.parametrize(
    "end_val", [0, 1, 13, 16, 17, 511, 512, 513, 1024, 2047, 12347, 12800]
)
def test_flat4x8_subchunk_balance_and_bf16_unpack_zero_ulp(end_val: int):
    """Verify exact subchunk balance + 0-ULP bit-exact BF16 row-pack/unpack logic."""
    rng = np.random.default_rng(100 + end_val)
    num_tokens = 25600
    out_size = 32768
    h = 256  # multiple of 128
    x_u16 = rng.integers(0, 65536, size=(num_tokens, h), dtype=np.uint16)
    in_u32 = x_u16.reshape(num_tokens // 2, 2, h)
    in_packed = in_u32[:, 0, :].astype(np.uint32) | (
        in_u32[:, 1, :].astype(np.uint32) << 16
    )
    # Match moe_route_compact's 2048-aligned tail zeroing + sentinel -999 beyond tail!
    idx_np = np.full((out_size,), -999, dtype=np.int32)
    idx_np[:end_val] = rng.integers(0, num_tokens, size=(end_val,), dtype=np.int32)
    tail_end = min(out_size, ((end_val + 2047) // 2048) * 2048)
    idx_np[end_val:tail_end] = 0

    total_sc = (end_val + 15) // 16
    num_row_parts = 8
    base_sc = total_sc // num_row_parts
    rem_sc = total_sc % num_row_parts

    # Verify strict 1-subchunk max imbalance across all 8 row parts
    counts = [base_sc + (1 if rp < rem_sc else 0) for rp in range(num_row_parts)]
    assert sum(counts) == total_sc
    assert max(counts) - min(counts) <= 1

    # Simulate exact kernel addressing (including 64-subchunk chunks & BF16 unpack)
    idx_padded = np.pad(idx_np, (0, 1024))
    out_packed = np.zeros((out_size // 2, h), dtype=np.uint32)
    written_scs: set[int] = set()
    for rp in range(num_row_parts):
        my_start = rp * base_sc + min(rp, rem_sc)
        my_cnt = counts[rp]
        for ci in range((my_cnt + 63) // 64):
            cur_sc = my_start + ci * 64
            cur_n = min(64, my_cnt - ci * 64)
            idx_vmem = idx_padded[cur_sc * 16 : cur_sc * 16 + 1024]
            for r in range(cur_n):
                sc = cur_sc + r
                assert sc not in written_scs, f"duplicate subchunk write {sc}"
                written_scs.add(sc)
                sub = idx_vmem[r * 16 : (r + 1) * 16]
                # Must NEVER read any -999 unzeroed sentinel!
                assert np.all((sub >= 0) & (sub < num_tokens)), (
                    f"out-of-bounds gather idx in subchunk {sc}: {sub}"
                )
                gathered = in_packed[sub >> 1]
                rem = sub & 1
                for i in range(8):
                    k0, k1 = 2 * i, 2 * i + 1
                    w0 = np.where(rem[k0] != 0, gathered[k0] >> 16, gathered[k0] & 0xFFFF)
                    w1 = np.where(rem[k1] != 0, gathered[k1] >> 16, gathered[k1] & 0xFFFF)
                    out_packed[sc * 8 + i] = w0 | (w1 << 16)

    assert len(written_scs) == total_sc
    out_u16 = (
        np.stack([out_packed & 0xFFFF, out_packed >> 16], axis=1)
        .reshape(-1, h)
        .astype(np.uint16)
    )
    if end_val > 0:
        np.testing.assert_array_equal(out_u16[:end_val], x_u16[idx_np[:end_val]])


@pytest.mark.parametrize("end_val", [0, 1, 13, 16, 17, 513, 1025])
def test_flat_int8_packing4_zero_ulp(end_val: int):
    """Verify exact bit-level INT8/FP8 packing=4 unpack/repack."""
    rng = np.random.default_rng(500 + end_val)
    num_tokens = 1024
    out_size = 2048
    h = 128
    x_u8 = rng.integers(0, 256, size=(num_tokens, h), dtype=np.uint8)
    in_u32 = x_u8.reshape(num_tokens // 4, 4, h).astype(np.uint32)
    in_packed = (
        in_u32[:, 0, :]
        | (in_u32[:, 1, :] << 8)
        | (in_u32[:, 2, :] << 16)
        | (in_u32[:, 3, :] << 24)
    )
    idx_np = np.zeros((out_size,), dtype=np.int32)
    idx_np[:end_val] = rng.integers(0, num_tokens, size=(end_val,), dtype=np.int32)

    total_sc = (end_val + 15) // 16
    out_packed = np.zeros((out_size // 4, h), dtype=np.uint32)
    for sc in range(total_sc):
        sub = idx_np[sc * 16 : (sc + 1) * 16]
        gathered = in_packed[sub >> 2]
        rem = sub & 3
        for i in range(4):
            packed = np.zeros((h,), dtype=np.uint32)
            for j in range(4):
                k = i * 4 + j
                shift = np.uint32(int(rem[k]) << 3)
                val = (gathered[k] >> shift) & np.uint32(0xFF)
                packed |= val << np.uint32(j * 8)
            out_packed[sc * 4 + i] = packed

    out_u8 = (
        np.stack(
            [
                out_packed & 0xFF,
                (out_packed >> 8) & 0xFF,
                (out_packed >> 16) & 0xFF,
                (out_packed >> 24) & 0xFF,
            ],
            axis=1,
        )
        .reshape(-1, h)
        .astype(np.uint8)
    )
    if end_val > 0:
        np.testing.assert_array_equal(out_u8[:end_val], x_u8[idx_np[:end_val]])


def test_cpu_fallback_and_reference_parity():
    """On CPU (no SparseCore), ragged_gather_v3 returns exact x[indices]."""
    rng = np.random.default_rng(42)
    x = jnp.asarray(rng.standard_normal((128, 256)), dtype=jnp.bfloat16)
    indices = jnp.asarray(rng.integers(0, 128, size=(256,)), dtype=jnp.int32)
    got = ragged_gather_v3(x, indices, jnp.array([0], dtype=jnp.int32), jnp.array([173], dtype=jnp.int32))
    ref = _flat_partition_reference(x, indices, jnp.array([0], dtype=jnp.int32), jnp.array([173], dtype=jnp.int32))
    np.testing.assert_array_equal(np.asarray(got[:173]), np.asarray(ref[:173]))
    np.testing.assert_array_equal(np.asarray(got), np.asarray(x[indices]))


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.int8, jnp.float32])
@pytest.mark.parametrize("total_tokens", [1024, 2048, 9216, 17408, 25600, 33792])
def test_ragged_gather_v3_tpu7x_sc_mlir_export_zero_warnings(dtype, total_tokens: int):
    """Real TPU7x SparseCore MLIR export across all 6 Ergo buckets & 3 dtypes with zero warnings."""
    h = 8192
    m_tot = total_tokens * 8
    expected_name = (
        "sc_ragged_gather_v3_flat8x4"
        if dtype == jnp.float32
        else "sc_ragged_gather_v3_flat4x8"
    )

    with use_abstract_mesh(_tpu7x_mesh()):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            exported = jexport.export(ragged_gather_v3, platforms=("tpu",))(
                jax.ShapeDtypeStruct((total_tokens, h), dtype),
                jax.ShapeDtypeStruct((m_tot,), jnp.int32),
                jax.ShapeDtypeStruct((1,), jnp.int32),
                jax.ShapeDtypeStruct((1,), jnp.int32),
            )
        mlir = exported.mlir_module()
        # Any SparseCorePushStreamWarning must come ONLY from JAX's internal
        # emit_pipeline output lowering (sc_lowering.py), never from ragged_gather_v3.py.
        bad_warns = [
            f"{w.filename}:{w.lineno}: {w.message}"
            for w in caught
            if "ragged_gather_v3.py" in (w.filename or "")
        ]
        assert not bad_warns, f"Unexpected warnings in ragged_gather_v3.py: {bad_warns}"
        assert expected_name in mlir
        assert "AllocateBuffer" not in mlir
        assert "sc_ragged_gather_v2" not in mlir
        # Verify zero-copy output (no slice on [m_tot, 8192] HBM output!)
        assert "stablehlo.slice" not in mlir


def test_ragged_gather_v3_odd_x_rows_and_unaligned_out_tpu7x_export():
    """Verify odd input rows and non-16-aligned out_size export cleanly on TPU7x."""
    with use_abstract_mesh(_tpu7x_mesh()):
        exported = jexport.export(ragged_gather_v3, platforms=("tpu",))(
            jax.ShapeDtypeStruct((129, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((1030,), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
        )
    mlir = exported.mlir_module()
    assert "sc_ragged_gather_v3_flat4x8" in mlir


def test_fused_moe_gmm_wiring_default_off_and_opt_in(monkeypatch):
    """Verify ERGO_SP_RAGGED_GATHER_V3 defaults OFF and activates in both fused & standard paths."""
    fmg = _import_fused_moe_gmm()
    monkeypatch.delenv("ERGO_SP_RAGGED_GATHER_V3", raising=False)
    assert not fmg._ergo_sp_ragged_gather_v3()

    monkeypatch.setenv("ERGO_SP_RAGGED_GATHER_V3", "1")
    monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE", "load")
    monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE_SMEM", "1")
    monkeypatch.setenv("ERGO_GMM_FOLDED_RMS_NORM", "1")
    assert fmg._ergo_sp_ragged_gather_v3()

    amesh = _tpu7x_mesh()
    sh = NamedSharding(amesh, P())
    t_tokens, h, inter, e_local = 25600, 8192, 4096, 32
    specs = (
        jax.ShapeDtypeStruct((t_tokens, h), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((e_local, h, inter), jnp.float4_e2m1fn, sharding=sh),
        jax.ShapeDtypeStruct((e_local, inter, h), jnp.float4_e2m1fn, sharding=sh),
        jax.ShapeDtypeStruct((e_local, h // 32, inter), jnp.uint8, sharding=sh),
        jax.ShapeDtypeStruct((e_local, inter // 32, h), jnp.uint8, sharding=sh),
        jax.ShapeDtypeStruct((t_tokens, 8), jnp.float32, sharding=sh),
        jax.ShapeDtypeStruct((t_tokens, 8), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((e_local, h), jnp.float32, sharding=sh),
    )

    def _run_export(fused_route: str, split: bool) -> str:
        monkeypatch.setenv("ERGO_SP_FUSED_MOE_ROUTE", fused_route)
        target_fn = fmg.fused_moe_func_split if split else fmg.fused_moe_func
        with (
            use_abstract_mesh(amesh),
            patch.object(fmg, "ragged_gather_reduce", rgr3.ragged_gather_reduce),
            patch.object(fmg, "logger", MagicMock()),
        ):
            fn = jax.jit(
                lambda hs, w1, w2, w1s, w2s, tw, tids, estart, nscale: target_fn(
                    hs,
                    w1,
                    w2,
                    w1s,
                    w2s,
                    None,
                    None,
                    tw,
                    tids,
                    experts_start=estart,
                    expert_output_norm_scale=nscale,
                    topk=8,
                    activation="relu2_no_mul",
                    rhs_quant_dtype=jnp.float4_e2m1fn,
                    use_ep=True,
                    use_sparse_core=True,
                    ep_size=16,
                    ep_num_replicas=2,
                    skip_padded_tokens=True,
                )
            )
            return jexport.export(fn, platforms=("tpu",))(*specs).mlir_module()

    # 1. Stacked with ERGO_SP_FUSED_MOE_ROUTE=1 (split + full)
    mlir_fused_split = _run_export("1", split=True)
    assert "sc_moe_route_compact_e32_nrp8" in mlir_fused_split
    assert "sc_ragged_gather_v3_flat4x8" in mlir_fused_split
    assert "sc_ragged_gather_v2" not in mlir_fused_split
    assert "stablehlo.sort" not in mlir_fused_split

    mlir_fused_full = _run_export("1", split=False)
    assert "sc_moe_route_compact_e32_nrp4" in mlir_fused_full
    assert "sc_ragged_gather_v3_flat4x8" in mlir_fused_full
    assert "sc_ragged_gather_v2" not in mlir_fused_full
    assert "stablehlo.sort" not in mlir_fused_full

    # 2. Standalone (ERGO_SP_FUSED_MOE_ROUTE=0) via prepare_routed_gmm_inputs
    mlir_std = _run_export("0", split=True)
    assert "sc_ragged_gather_v3_flat4x8" in mlir_std
    assert "sc_ragged_gather_v2" not in mlir_std


@pytest.mark.parametrize(
    "hidden_size,num_tokens,expected",
    [
        (8192, 1024, (2, 16, 1024)),  # Small scale_vmem -> wider 2x16 DMA bursts!
        (8192, 9216, (2, 16, 1024)),
        (8192, 17408, (4, 8, 512)),
        (8192, 25600, (4, 8, 512)),
        (8192, 33792, (4, 8, 512)),
        (8192, 55000, (4, 8, 512)),
        (8192, 100000, None),  # Exceeds SC VMEM scale budget -> clean fallback
        (256, 1024, None),  # Not multiple of 512 -> clean fallback
    ],
)
def test_select_fp8_colpacked_partition_tpu7x(hidden_size: int, num_tokens: int, expected):
    got = _select_fp8_colpacked_partition(
        hidden_size=hidden_size,
        num_tokens_pad=num_tokens,
        num_cores_total=32,
        num_lanes=16,
        vmem_capacity_bytes=524288,
    )
    assert got == expected


@pytest.mark.parametrize("end_val", [0, 1, 13, 16, 17, 511, 512, 513, 2047, 12347])
def test_fp8_colpacked_gather_zero_ulp_bit_exact(end_val: int):
    """Verify exact 0-ULP bit-exact parity of col-packed u8->i32->SC e4m3 dequant->BF16."""
    rng = np.random.default_rng(900 + end_val)
    t_rows = 256
    h = 512
    out_size = max(16384, ((end_val + 2047) // 2048) * 2048)
    x_bf16 = jnp.asarray(rng.standard_normal((t_rows, h)) * 1.3, dtype=jnp.bfloat16)
    x_q_fp8, x_scale = jax.jit(lambda a: quantize_tensor(a, jnp.float8_e4m3fn))(x_bf16)
    x_q_u8 = jax.lax.bitcast_convert_type(x_q_fp8, jnp.uint8)
    # Exact col-packing performed inside ErgoSPHierAllGather.make_u8_colpacked_local_fn
    x_i32 = jax.lax.bitcast_convert_type(x_q_u8.reshape(t_rows, h // 4, 4), jnp.int32)

    # Exact reference: fp8_linear_op.dequantize_fp8_activations
    ref_full = (x_q_fp8.astype(jnp.float32) * x_scale).astype(jnp.bfloat16)
    ref_unpacked = _unpack_colpacked_fp8_to_bf16_reference(x_i32, x_scale)
    np.testing.assert_array_equal(
        np.asarray(ref_unpacked).view(np.uint16),
        np.asarray(ref_full).view(np.uint16),
    )

    idx_np = np.full((out_size,), -999, dtype=np.int32)
    idx_np[:end_val] = rng.integers(0, t_rows, size=(end_val,), dtype=np.int32)
    tail_end = min(out_size, ((end_val + 2047) // 2048) * 2048)
    idx_np[end_val:tail_end] = 0

    # Verify little-endian byte extraction & BF16 row-packing bit-by-bit
    x_i32_np = np.asarray(x_i32)
    scale_np = np.asarray(x_scale).reshape(-1)
    total_sc = (end_val + 15) // 16
    out_packed = np.zeros((out_size // 2, h), dtype=np.uint32)
    for sc in range(total_sc):
        sub = idx_np[sc * 16 : (sc + 1) * 16]
        assert np.all((sub >= 0) & (sub < t_rows))
        g_words = x_i32_np[sub]  # (16, h//4) int32
        # Unpack 4 col-packed f8e4m3fn bytes per int32 (matching pltpu.bitcast(dim=-1))
        g_fp8 = jax.lax.bitcast_convert_type(jnp.asarray(g_words), jnp.float8_e4m3fn).reshape(16, h)
        s16 = jnp.asarray(scale_np[sub])[:, None]
        g_bf16 = np.asarray((g_fp8.astype(jnp.float32) * s16).astype(jnp.bfloat16)).view(np.uint16)
        for i in range(8):
            out_packed[sc * 8 + i] = g_bf16[2 * i].astype(np.uint32) | (
                g_bf16[2 * i + 1].astype(np.uint32) << np.uint32(16)
            )
    out_u16 = (
        np.stack([out_packed & 0xFFFF, out_packed >> 16], axis=1)
        .reshape(-1, h)
        .astype(np.uint16)
    )
    if end_val > 0:
        np.testing.assert_array_equal(
            out_u16[:end_val],
            np.asarray(ref_full).view(np.uint16)[idx_np[:end_val]],
        )

    # Also verify CPU fallback of ragged_gather_fp8_colpacked_v3
    idx_safe = np.where(idx_np >= 0, idx_np, 0)
    got_cpu = ragged_gather_fp8_colpacked_v3(
        x_i32,
        x_scale,
        jnp.asarray(idx_safe),
        jnp.array([0], dtype=jnp.int32),
        jnp.array([end_val], dtype=jnp.int32),
    )
    if end_val > 0:
        np.testing.assert_array_equal(
            np.asarray(got_cpu[:end_val]).view(np.uint16),
            np.asarray(ref_full).view(np.uint16)[idx_safe[:end_val]],
        )


@pytest.mark.parametrize("total_tokens", [1024, 2048, 9216, 17408, 25600, 33792])
def test_ragged_gather_fp8_colpacked_v3_tpu7x_sc_mlir_export(total_tokens: int):
    """Real TPU7x SC MLIR export of col-packed FP8 gather across all 6 Ergo buckets."""
    h = 8192
    m_tot = total_tokens * 8
    with use_abstract_mesh(_tpu7x_mesh()):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            exported = jexport.export(ragged_gather_fp8_colpacked_v3, platforms=("tpu",))(
                jax.ShapeDtypeStruct((total_tokens, h // 4), jnp.int32),
                jax.ShapeDtypeStruct((total_tokens, 1), jnp.float32),
                jax.ShapeDtypeStruct((m_tot,), jnp.int32),
                jax.ShapeDtypeStruct((1,), jnp.int32),
                jax.ShapeDtypeStruct((1,), jnp.int32),
            )
        mlir = exported.mlir_module()
        bad_warns = [
            f"{w.filename}:{w.lineno}: {w.message}"
            for w in caught
            if "ragged_gather_v3.py" in (w.filename or "")
        ]
        assert not bad_warns, f"Unexpected warnings in ragged_gather_v3.py: {bad_warns}"
        expected_tag = (
            "sc_ragged_gather_fp8_v3_flat2x16"
            if total_tokens <= 9216
            else "sc_ragged_gather_fp8_v3_flat4x8"
        )
        assert expected_tag in mlir
        assert "AllocateBuffer" not in mlir
        assert "stablehlo.slice" not in mlir


@pytest.mark.parametrize("total_tokens", [1024, 2048, 9216, 17408, 25600, 33792])
def test_hier_ag_u8_colpacked_i32_16c_tpu7x_mlir_export(total_tokens: int):
    """Real 16-device TPU7x MLIR export of col-packed u8->i32 hier_ag_stream16."""
    num_devices = 16
    ts = total_tokens // num_devices
    h = 8192
    order = (0, 1, 3, 2, 4, 5, 7, 6, 12, 13, 15, 14, 8, 9, 11, 10)
    mesh = AbstractMesh(
        (num_devices,), ("ep",), abstract_device=AbstractDevice("TPU7x", 2, "tpu")
    )
    spec = P("ep", None)

    def _local(x_u8: jax.Array) -> jax.Array:
        x_i32 = jax.lax.bitcast_convert_type(
            x_u8.reshape(ts, h // 4, 4), jnp.int32
        )
        return all_gather_stream_16_local(x_i32, axis_name="ep", order=order)

    fn = jax.jit(
        jax.shard_map(_local, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False)
    )
    exported = jexport.export(fn, platforms=("tpu",))(
        jax.ShapeDtypeStruct(
            (total_tokens, h), jnp.uint8, sharding=NamedSharding(mesh, spec)
        )
    )
    mlir = exported.mlir_module()
    assert "hier_ag_stream16_i32_r16" in mlir
    assert "dequant" not in mlir


def test_fused_moe_colpacked_fp8_end_to_end_tpu7x_mlir_export(monkeypatch):
    """End-to-end TPU7x MLIR export: sc_moe_route_compact + sc_ragged_gather_fp8_v3 + gmm + sc_reduce_halves."""
    fmg = _import_fused_moe_gmm()
    monkeypatch.setenv("ERGO_SP_FUSED_MOE_ROUTE", "1")
    monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE", "load")
    monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE_SMEM", "1")
    monkeypatch.setenv("ERGO_GMM_FOLDED_RMS_NORM", "1")

    amesh = _tpu7x_mesh()
    sh = NamedSharding(amesh, P())
    t_tokens, h, inter, e_local = 25600, 8192, 4096, 32
    specs = (
        jax.ShapeDtypeStruct((t_tokens, h // 4), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((e_local, h, inter), jnp.float4_e2m1fn, sharding=sh),
        jax.ShapeDtypeStruct((e_local, inter, h), jnp.float4_e2m1fn, sharding=sh),
        jax.ShapeDtypeStruct((e_local, h // 32, inter), jnp.uint8, sharding=sh),
        jax.ShapeDtypeStruct((e_local, inter // 32, h), jnp.uint8, sharding=sh),
        jax.ShapeDtypeStruct((t_tokens, 8), jnp.float32, sharding=sh),
        jax.ShapeDtypeStruct((t_tokens, 8), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((e_local, h), jnp.float32, sharding=sh),
        jax.ShapeDtypeStruct((t_tokens, 1), jnp.float32, sharding=sh),
    )

    with (
        use_abstract_mesh(amesh),
        patch.object(fmg, "ragged_gather_reduce", rgr3.ragged_gather_reduce),
        patch.object(fmg, "logger", MagicMock()),
    ):
        for target_fn, expect_route in (
            (fmg.fused_moe_func_fp8_lhs_split, "sc_moe_route_compact_e32_nrp8"),
            (fmg.fused_moe_func_fp8_lhs, "sc_moe_route_compact_e32_nrp4"),
        ):
            fn = jax.jit(
                lambda hs, w1, w2, w1s, w2s, tw, tids, estart, nscale, hscale: target_fn(
                    hs,
                    w1,
                    w2,
                    w1s,
                    w2s,
                    None,
                    None,
                    tw,
                    tids,
                    experts_start=estart,
                    row_info=None,
                    expert_output_norm_scale=nscale,
                    hidden_scale=hscale,
                    topk=8,
                    activation="relu2_no_mul",
                    rhs_quant_dtype=jnp.float4_e2m1fn,
                    use_ep=True,
                    use_sparse_core=True,
                    ep_size=16,
                    ep_num_replicas=2,
                    skip_padded_tokens=True,
                )
            )
            mlir = jexport.export(fn, platforms=("tpu",))(*specs).mlir_module()
            assert expect_route in mlir
            assert "sc_ragged_gather_fp8_v3_flat4x8" in mlir
            assert "sc_ragged_gather_v2" not in mlir
            assert "stablehlo.sort" not in mlir
            # Zero legacy 1D scalar scale gather (gmm1 receives dequantized BF16 directly!)
            assert "stablehlo.gather" not in mlir
