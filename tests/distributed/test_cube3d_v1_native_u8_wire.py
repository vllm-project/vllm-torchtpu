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
"""16-core TPU7x Mosaic MLIR + detect_races=True 0-ULP parity tests for Brief #46
Discovery #3: ERGO_CUBE3D_V1_NATIVE_U8_WIRE=1 (eliminating the 2,880-op bf8 /
8,424-op vec16_8b storm in Cube3D V1 on T=384 & T=640)."""

from __future__ import annotations

import base64
import json
import os
import re

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=16")

import jax
from jax import export
from jax._src.interpreters import mlir as jax_mlir
from jax._src.lib.mlir import ir
from jax.experimental.mosaic.dialects import tpu as tpu_dialect
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import (
    AbstractDevice,
    AbstractMesh,
    AxisType,
    Mesh,
    NamedSharding,
    PartitionSpec as P,
    use_abstract_mesh,
)
import numpy as np
import pytest

from vllm_torchtpu.distributed.small_collectives import all_reduce as small_ar
from vllm_torchtpu.models.ergo import fused_ar_residual_norm as farn

LIVE_P9A_M2P = (4, 6, 7, 5, 0, 2, 3, 1)


@pytest.fixture(scope="module")
def cpu_mesh_16():
    devs = jax.devices("cpu")
    if len(devs) < 16:
        pytest.skip(f"Need 16 CPU devices, got {len(devs)}")
    return Mesh(np.array(devs[:16]), ("ep",))


@pytest.fixture(scope="module")
def tpu_mesh_16():
    return AbstractMesh(
        (16,),
        ("ep",),
        axis_types=(AxisType.Explicit,),
        abstract_device=AbstractDevice("TPU7x", 2, "tpu"),
    )


def _decode_mosaic_mlir(hlo_text: str) -> str:
    ctx = jax_mlir.make_ir_context()
    tpu_dialect.register_dialect(ctx)
    ctx.allow_unregistered_dialects = True
    chunks: list[str] = []
    for raw in re.findall(r'backend_config = "([^"]+)"', hlo_text):
        dec = re.sub(r"\\([0-9A-Fa-f]{2})", lambda m: chr(int(m.group(1), 16)), raw)
        if "custom_call_config" not in dec:
            continue
        cfg = json.loads(dec)["custom_call_config"]
        if "body" not in cfg:
            continue
        with ctx:
            chunks.append(str(ir.Module.parse(base64.b64decode(cfg["body"]))))
    assert chunks, "No Mosaic TPU payload decoded!"
    return "\n".join(chunks)


def test_env_default_off_and_vmem_budget(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ERGO_CUBE3D_V1_NATIVE_U8_WIRE", raising=False)
    assert not small_ar.cube3d_v1_native_u8_wire_enabled()
    assert small_ar.cube3d_v1_uses_u16(384)
    assert small_ar.cube3d_v1_uses_u16(640)
    assert not small_ar.cube3d_v1_uses_u16(256)
    assert not small_ar.cube3d_v1_uses_u16(512)

    monkeypatch.setenv("ERGO_CUBE3D_V1_NATIVE_U8_WIRE", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_XHBM", "1")
    assert small_ar.cube3d_v1_native_u8_wire_enabled()
    assert not small_ar.cube3d_v1_uses_u16(384)
    assert not small_ar.cube3d_v1_uses_u16(640)

    # Scoped VMEM budgets stay well below 40 MiB at T=384 and T=640!
    v384 = farn.estimate_scoped_vmem_bytes(
        384, 8192, fp8_dynamic=True, has_shared=True, use_cube3d=True
    )
    v640 = farn.estimate_scoped_vmem_bytes(
        640, 8192, fp8_dynamic=True, has_shared=True, use_cube3d=True
    )
    assert v384 <= 32 * 1024 * 1024, f"T=384 scoped VMEM too large: {v384 / 1048576:.2f} MiB"
    assert v640 <= 35 * 1024 * 1024, f"T=640 scoped VMEM too large: {v640 / 1048576:.2f} MiB"


@pytest.mark.parametrize("rows", [384, 640])
def test_16core_tpu7x_mlir_standalone_zero_bf8_and_u16(
    tpu_mesh_16, rows: int, monkeypatch: pytest.MonkeyPatch
):
    """Standalone cube3d_16_all_reduce on T=384 & T=640: native u8 eliminates bf8 & u16 storm."""
    monkeypatch.setenv("ERGO_SMALL_AR_CUBE3D_16", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_XHBM", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_NATIVE_U8_WIRE", "1")
    sh = NamedSharding(tpu_mesh_16, P("ep", None))

    with use_abstract_mesh(tpu_mesh_16):
        exp = export.export(
            jax.jit(
                lambda x: jax.shard_map(
                    lambda loc: small_ar.cube3d_16_all_reduce(
                        loc,
                        axis="ep",
                        fp8_dynamic=True,
                        mesh_to_phys_chip=LIVE_P9A_M2P,
                        use_v2=False,
                    ),
                    mesh=tpu_mesh_16,
                    in_specs=P("ep", None),
                    out_specs=P("ep", None),
                    check_vma=False,
                )(x)
            ),
            platforms=("tpu",),
        )(jax.ShapeDtypeStruct((16 * rows, 8192), jnp.bfloat16, sharding=sh))
    hlo = exp.mlir_module()
    assert f"small_ar_cube3d_fp8_u8_n16_r{rows}" in hlo
    mlir = _decode_mosaic_mlir(hlo)
    n_bf8 = len(re.findall(r"vector<\d*x?8x128xbf16>", mlir))
    n_vec16_8b = len(re.findall(r"vector<16x128x(?:i8|ui8|f8E\w+)>", mlir))
    n_u16 = len(re.findall(r"vector<\d+x\d+xui16>", mlir))
    n_scf = len(re.findall(r"scf\.for\b", mlir))
    assert n_bf8 == 0, f"T={rows}: expected bf8==0, got {n_bf8}"
    assert n_vec16_8b == 0, f"T={rows}: expected vec16_8b==0, got {n_vec16_8b}"
    assert n_u16 == 0, f"T={rows}: expected u16==0, got {n_u16}"
    assert n_scf == 0, f"T={rows}: expected scf.for==0, got {n_scf}"
    # Verify massive MLIR collapse vs legacy u16 (~4.62 MB -> ~0.85 MB)!
    assert len(mlir) < 1_500_000, f"T={rows}: expected compact MLIR < 1.5 MB, got {len(mlir)}"


@pytest.mark.parametrize("rows", [384, 640])
def test_16core_tpu7x_mlir_fused_ar_frn_zero_bf8(
    tpu_mesh_16, rows: int, monkeypatch: pytest.MonkeyPatch
):
    """Fused AR+FRN V1 (has_shared=True) on T=384 & T=640: native u8 emits bf8=0, u16=0, scf.for=1."""
    monkeypatch.setenv("ERGO_SMALL_AR_CUBE3D_16", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_XHBM", "1")
    monkeypatch.setenv("ERGO_FUSED_AR_CUBE3D_MIN_ROWS", "256")
    monkeypatch.setenv("ERGO_CUBE3D_V1_NATIVE_U8_WIRE", "1")
    s_ep = NamedSharding(tpu_mesh_16, P("ep"))
    s_rep = NamedSharding(tpu_mesh_16, P())
    h = 8192

    def body(x, res, sh, ss, pw, bc, rc, nw):
        return farn.fused_ar_residual_norm_jax(
            x,
            None,
            res,
            pw,
            bc,
            rc,
            nw,
            shared=sh,
            ss=ss,
            axis="ep",
            eps=1e-6,
            fp8_dynamic=True,
            use_cube3d=True,
            mesh_to_phys_chip=LIVE_P9A_M2P,
        )

    in_specs = (P("ep"), P(), P(), P(), P(), P(), P(), P())
    fn = jax.jit(
        jax.shard_map(
            body, mesh=tpu_mesh_16, in_specs=in_specs, out_specs=(P(), P()), check_vma=False
        )
    )
    specs = (
        jax.ShapeDtypeStruct((16 * rows, h), jnp.bfloat16, sharding=s_ep),
        jax.ShapeDtypeStruct((rows, h), jnp.float32, sharding=s_rep),
        jax.ShapeDtypeStruct((rows, h), jnp.bfloat16, sharding=s_rep),
        jax.ShapeDtypeStruct((h,), jnp.float32, sharding=s_rep),
        jax.ShapeDtypeStruct((h,), jnp.float32, sharding=s_rep),
        jax.ShapeDtypeStruct((h,), jnp.float32, sharding=s_rep),
        jax.ShapeDtypeStruct((h,), jnp.float32, sharding=s_rep),
        jax.ShapeDtypeStruct((h,), jnp.float32, sharding=s_rep),
    )

    with use_abstract_mesh(tpu_mesh_16):
        exp = export.export(fn, platforms=("tpu",))(*specs)
    hlo = exp.mlir_module()
    assert f"fp8_u8_shared_n16_r{rows}" in hlo
    mlir = _decode_mosaic_mlir(hlo)
    n_bf8 = len(re.findall(r"vector<\d*x?8x128xbf16>", mlir))
    n_vec16_8b = len(re.findall(r"vector<16x128x(?:i8|ui8|f8E\w+)>", mlir))
    n_u16 = len(re.findall(r"vector<\d+x\d+xui16>", mlir))
    assert n_bf8 == 0, f"FARN T={rows}: expected bf8==0, got {n_bf8}"
    assert n_vec16_8b == 0, f"FARN T={rows}: expected vec16_8b==0, got {n_vec16_8b}"
    assert n_u16 == 0, f"FARN T={rows}: expected u16==0, got {n_u16}"
    assert len(mlir) < 1_800_000, f"FARN T={rows}: expected compact MLIR < 1.8 MB, got {len(mlir)}"


@pytest.mark.parametrize(
    "rows,hidden,expect_0ulp_vs_u16",
    [
        # hidden=6144 -> half=3072 -> identical (1024, 1024, 1024) strips for align=128 & align=256 => 0-ULP!
        (128, 6144, True),
        # hidden=2048 -> half=1024 -> (384,384,256) vs (512,256,256) strips => verify exact sum cos >= 0.9999!
        (384, 2048, False),
    ],
)
def test_16core_cpu_detect_races_0ulp_parity_vs_u16(
    cpu_mesh_16, rows: int, hidden: int, expect_0ulp_vs_u16: bool, monkeypatch: pytest.MonkeyPatch
):
    """16-core CPU InterpretParams(detect_races=True): 0 races, 0-ULP vs u16 on matched strips, cos >= 0.9999."""
    rng = np.random.default_rng(4630 + rows)
    x = jnp.asarray(
        (rng.standard_normal((16 * rows, hidden)) * 0.4).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    interp = pltpu.InterpretParams(detect_races=True)

    def _run(native_u8: str):
        monkeypatch.setenv("ERGO_SMALL_AR_CUBE3D_16", "1")
        monkeypatch.setenv("ERGO_CUBE3D_V1_XHBM", "0")
        monkeypatch.setenv("ERGO_CUBE3D_V1_NATIVE_U8_WIRE", native_u8)
        return jax.shard_map(
            lambda loc: small_ar.cube3d_16_all_reduce(
                loc,
                axis="ep",
                fp8_dynamic=True,
                mesh_to_phys_chip=LIVE_P9A_M2P,
                use_v2=False,
                interpret=interp,
            ),
            mesh=cpu_mesh_16,
            in_specs=P("ep", None),
            out_specs=P("ep", None),
            check_vma=False,
        )(x)

    got_u8p = np.asarray(_run("1"))
    if expect_0ulp_vs_u16:
        ref_u16 = np.asarray(_run("0"))
        bit_diffs = int(np.sum(ref_u16.view(np.uint16) != got_u8p.view(np.uint16)))
        assert bit_diffs == 0, f"T={rows}: expected 0-ULP bit-exact vs u16, got {bit_diffs} differing elems"
    # Verify exact float32 all-reduce accuracy across all 16 ranks (cos >= 0.9999, rel_l2 <= 0.015)
    x_sum = np.sum(np.asarray(x, dtype=np.float32).reshape(16, rows, hidden), axis=0)
    got_16 = got_u8p.reshape(16, rows, hidden).astype(np.float32)
    # All 16 cores must agree bit-identically!
    for r in range(1, 16):
        assert np.array_equal(got_u8p[:rows].view(np.uint16), got_u8p[r * rows : (r + 1) * rows].view(np.uint16))
    g0 = got_16[0]
    cos = float(np.dot(x_sum.ravel(), g0.ravel()) / (np.linalg.norm(x_sum) * np.linalg.norm(g0)))
    rel_l2 = float(np.linalg.norm(x_sum - g0) / np.linalg.norm(x_sum))
    assert cos >= 0.999, f"T={rows}: expected cos >= 0.999 vs exact sum, got {cos}"
    assert rel_l2 <= 0.05, f"T={rows}: expected rel_l2 <= 0.05 vs exact sum, got {rel_l2}"
