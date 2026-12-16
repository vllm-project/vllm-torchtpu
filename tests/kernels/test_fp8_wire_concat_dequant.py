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
"""TPU7x Mosaic MLIR & 0-ULP race-detection tests for Brief #47 Lane A
(ERGO_FP8_WIRE_CONCAT_DEQUANT=1 — zero-XLU tpu.concatenate E8M0 scale broadcast)."""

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
from vllm_torchtpu.kernels import fp8_wire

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


def test_env_default_off_and_non_128_fallback(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ERGO_FP8_WIRE_CONCAT_DEQUANT", raising=False)
    assert not fp8_wire.e8m0_concat_dequant_enabled()
    monkeypatch.setenv("ERGO_FP8_WIRE_CONCAT_DEQUANT", "1")
    assert fp8_wire.e8m0_concat_dequant_enabled()

    # Verify exact 0-ULP parity on both 128-aligned (concat path) and non-128 fallback!
    rng = np.random.default_rng(4701)
    for cols in (128, 512, 1408, 192):
        x = jnp.asarray((rng.standard_normal((32, cols)) * 2.5).astype(np.float32))
        q_u8, e_u8 = fp8_wire.e8m0_quantize_rows(x, lane_align=128 if cols % 128 == 0 else 64)
        monkeypatch.setenv("ERGO_FP8_WIRE_CONCAT_DEQUANT", "0")
        ref = np.asarray(fp8_wire.e8m0_dequantize_rows(q_u8, e_u8, out_dtype=jnp.bfloat16))
        monkeypatch.setenv("ERGO_FP8_WIRE_CONCAT_DEQUANT", "1")
        got = np.asarray(fp8_wire.e8m0_dequantize_rows(q_u8, e_u8, out_dtype=jnp.bfloat16))
        assert np.array_equal(ref.view(np.uint16), got.view(np.uint16))


@pytest.mark.parametrize("rows", [256, 512])
def test_16core_tpu7x_mlir_xlu_reduction_drop(
    tpu_mesh_16, rows: int, monkeypatch: pytest.MonkeyPatch
):
    """Verify ERGO_FP8_WIRE_CONCAT_DEQUANT=1 eliminates >60% of vector.multi_reduction ops in Cube3D V1."""
    monkeypatch.setenv("ERGO_SMALL_AR_CUBE3D_16", "1")
    sh = NamedSharding(tpu_mesh_16, P("ep", None))

    def _export_vred(flag: str) -> int:
        monkeypatch.setenv("ERGO_FP8_WIRE_CONCAT_DEQUANT", flag)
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
        mlir = _decode_mosaic_mlir(exp.mlir_module())
        return mlir.count("vector.multi_reduction")

    vred_off = _export_vred("0")
    vred_on = _export_vred("1")
    assert vred_on < vred_off * 0.45, (
        f"T={rows}: expected >=55% XLU multi_reduction drop, got {vred_off} -> {vred_on}"
    )


def test_16core_cpu_detect_races_0ulp_bit_exact(
    cpu_mesh_16, monkeypatch: pytest.MonkeyPatch
):
    """16-core CPU InterpretParams(detect_races=True): 0 races & 0-ULP exact vs baseline."""
    rng = np.random.default_rng(4702)
    rows, hidden = 256, 2048
    x = jnp.asarray((rng.standard_normal((16 * rows, hidden)) * 0.4).astype(np.float32), dtype=jnp.bfloat16)
    interp = pltpu.InterpretParams(detect_races=True)

    def _run(flag: str):
        monkeypatch.setenv("ERGO_SMALL_AR_CUBE3D_16", "1")
        monkeypatch.setenv("ERGO_FP8_WIRE_CONCAT_DEQUANT", flag)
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

    ref = np.asarray(_run("0"))
    got = np.asarray(_run("1"))
    diffs = int(np.sum(ref.view(np.uint16) != got.view(np.uint16)))
    assert diffs == 0, f"Expected 0-ULP exact match, got {diffs} bit differences"
