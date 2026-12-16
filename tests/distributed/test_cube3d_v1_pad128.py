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
"""16-core TPU7x Mosaic MLIR & detect_races=True tests for Brief #48 Lane A
(ERGO_CUBE3D_V1_PAD128=1 — unlocks Cube3D V1 for non-128-multiple rows % 16 == 0)."""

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


def test_default_off_and_eligibility_guards(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ERGO_SMALL_AR_CUBE3D_16", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_XHBM", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_NATIVE_U8_WIRE", "1")
    monkeypatch.delenv("ERGO_CUBE3D_V1_PAD128", raising=False)

    assert not small_ar.cube3d_v1_pad128_enabled()
    for r in (144, 192, 320, 448, 576, 704):
        assert small_ar.cube3d_v1_eff_rows(r) == r
        assert not small_ar.can_use_cube3d_16(r, 8192, num_cores=16, use_fp8_wire=True, fp8_dynamic=True)

    monkeypatch.setenv("ERGO_CUBE3D_V1_PAD128", "1")
    assert small_ar.cube3d_v1_pad128_enabled()
    expected = {144: 256, 192: 256, 320: 384, 448: 512, 576: 640, 704: 768}
    for r, eff in expected.items():
        assert small_ar.cube3d_v1_eff_rows(r) == eff
        assert small_ar.can_use_cube3d_16(r, 8192, num_cores=16, use_fp8_wire=True, fp8_dynamic=True)
        assert small_ar.can_use_cube3d_16(r, 8192, num_cores=16, use_fp8_wire=False, fp8_dynamic=False)

    # Non-16-aligned rows remain safely rejected
    assert not small_ar.can_use_cube3d_16(136, 8192, num_cores=16, use_fp8_wire=True, fp8_dynamic=True)
    # Without XHBM, max_v1_rows=512 rejects rows_eff > 512 (T=576/704) while allowing T=320/448
    monkeypatch.setenv("ERGO_CUBE3D_V1_XHBM", "0")
    assert small_ar.can_use_cube3d_16(320, 8192, num_cores=16, use_fp8_wire=True, fp8_dynamic=True)
    assert small_ar.can_use_cube3d_16(448, 8192, num_cores=16, use_fp8_wire=True, fp8_dynamic=True)
    assert not small_ar.can_use_cube3d_16(576, 8192, num_cores=16, use_fp8_wire=True, fp8_dynamic=True)
    assert not small_ar.can_use_cube3d_16(704, 8192, num_cores=16, use_fp8_wire=True, fp8_dynamic=True)


@pytest.mark.parametrize("rows", [144, 192, 320, 448, 576, 704])
@pytest.mark.parametrize("fp8_dynamic", [True, False])
def test_16core_tpu7x_mlir_standalone_pad128(
    tpu_mesh_16, rows: int, fp8_dynamic: bool, monkeypatch: pytest.MonkeyPatch
):
    """Standalone cube3d_16_all_reduce on non-128 buckets: 0 bf8, 0 vec16_8b, 0 u16, 0 scf.for."""
    monkeypatch.setenv("ERGO_SMALL_AR_CUBE3D_16", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_XHBM", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_NATIVE_U8_WIRE", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_PAD128", "1")
    sh = NamedSharding(tpu_mesh_16, P("ep", None))

    with use_abstract_mesh(tpu_mesh_16):
        exp = export.export(
            jax.jit(
                lambda x: jax.shard_map(
                    lambda loc: small_ar.cube3d_16_all_reduce(
                        loc,
                        axis="ep",
                        fp8_dynamic=fp8_dynamic,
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
    expected_tag = f"small_ar_cube3d_{'fp8_u8' if fp8_dynamic else 'bf16'}_n16_r{rows}"
    assert expected_tag in hlo
    mlir = _decode_mosaic_mlir(hlo)
    assert len(re.findall(r"vector<\d*x?8x128xbf16>", mlir)) == 0
    assert len(re.findall(r"vector<16x128x(?:i8|ui8|f8E\w+)>", mlir)) == 0
    assert len(re.findall(r"vector<\d+x\d+xui16>", mlir)) == 0
    assert "unaligned" not in mlir
    assert len(re.findall(r"scf\.for\b", mlir)) == 0


@pytest.mark.parametrize("rows", [320, 448, 576, 704])
def test_16core_tpu7x_mlir_fused_ar_frn_pad128(
    tpu_mesh_16, rows: int, monkeypatch: pytest.MonkeyPatch
):
    """Fused AR+FRN V1 (has_shared=True) on T=320/448/576/704: 0 bf8, 0 vec16_8b, scf.for=1."""
    monkeypatch.setenv("ERGO_SMALL_AR_CUBE3D_16", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_XHBM", "1")
    monkeypatch.setenv("ERGO_FUSED_AR_CUBE3D_MIN_ROWS", "256")
    monkeypatch.setenv("ERGO_CUBE3D_V1_NATIVE_U8_WIRE", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_PAD128", "1")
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
    assert len(re.findall(r"vector<\d*x?8x128xbf16>", mlir)) == 0
    assert len(re.findall(r"vector<16x128x(?:i8|ui8|f8E\w+)>", mlir)) == 0
    assert len(re.findall(r"vector<\d+x\d+xui16>", mlir)) == 0
    assert "unaligned" not in mlir
    assert len(re.findall(r"scf\.for\b", mlir)) == 1


@pytest.mark.parametrize("rows,fp8_dynamic", [(144, True), (320, True), (320, False), (576, True)])
def test_16core_cpu_detect_races_0ulp_vs_padded_reference(
    cpu_mesh_16, rows: int, fp8_dynamic: bool, monkeypatch: pytest.MonkeyPatch
):
    """16-core CPU detect_races=True: 0 races & 0-ULP bit-exact vs zero-padded rows_eff input."""
    monkeypatch.setenv("ERGO_SMALL_AR_CUBE3D_16", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_XHBM", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_NATIVE_U8_WIRE", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_PAD128", "1")

    hidden = 2048
    rows_eff = small_ar.cube3d_v1_eff_rows(rows)
    rng = np.random.default_rng(4800 + rows + int(fp8_dynamic))
    x_np = (rng.standard_normal((16, rows, hidden)) * 0.4).astype(np.float32)
    x_bf16 = jnp.asarray(x_np, dtype=jnp.bfloat16)
    x_pad_bf16 = jnp.pad(x_bf16, ((0, 0), (0, rows_eff - rows), (0, 0)))

    interp = pltpu.InterpretParams(detect_races=True)

    def _run(arr, r_len):
        flat = arr.reshape(16 * r_len, hidden)
        out = jax.shard_map(
            lambda loc: small_ar.cube3d_16_all_reduce(
                loc,
                axis="ep",
                fp8_dynamic=fp8_dynamic,
                mesh_to_phys_chip=LIVE_P9A_M2P,
                use_v2=False,
                interpret=interp,
            ),
            mesh=cpu_mesh_16,
            in_specs=P("ep", None),
            out_specs=P("ep", None),
            check_vma=False,
        )(flat)
        return np.asarray(out).reshape(16, r_len, hidden)

    got = _run(x_bf16, rows)
    ref_padded = _run(x_pad_bf16, rows_eff)[:, :rows, :]

    # 1. Exact 0-ULP match against native rows_eff cube3d on zero-padded input!
    assert np.array_equal(got.view(np.uint16), ref_padded.view(np.uint16))
    # 2. All 16 ranks strictly bit-identical!
    for r in range(1, 16):
        assert np.array_equal(got[0].view(np.uint16), got[r].view(np.uint16))
    # 3. High fidelity vs float32 ground-truth sum!
    exact_sum = np.sum(np.asarray(x_bf16, dtype=np.float32), axis=0)
    got_f32 = got[0].astype(np.float32)
    cos = float(np.dot(exact_sum.ravel(), got_f32.ravel()) / (np.linalg.norm(exact_sum) * np.linalg.norm(got_f32)))
    assert cos >= (0.999 if fp8_dynamic else 0.99998), f"rows={rows} fp8={fp8_dynamic}: cos={cos:.6f}"
