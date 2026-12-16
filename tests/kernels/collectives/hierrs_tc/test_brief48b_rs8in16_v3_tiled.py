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
"""TPU7x Mosaic MLIR & 16-core CPU detect_races=True parity tests for
Zero-spill column-tiled unrolled RS_8in16_V3 (`ERGO_HIERRS_8IN16_V3_UNROLLED_TILED=1`).
"""

from __future__ import annotations

import base64
import json
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export
from jax._src.lib.mlir import ir
from jax._src.pallas.mosaic import lowering as _ml
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, Mesh, PartitionSpec as P

from vllm_torchtpu.kernels.collectives.hierrs_tc import kernel_stream_8in16 as rs8

M2P_PERM = (3, 1, 2, 0, 7, 5, 6, 4)
ORDER_PERM = (7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8)


def _decode_mosaic_mlir(hlo: str) -> str:
    bcs = [
        b
        for b in re.findall(r'backend_config = "([^"]+)"', hlo)
        if "custom_call_config" in b
    ]
    assert bcs, "No Mosaic custom_call_config found in HLO"
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    _ml.tpu.register_dialect(ctx)
    out = []
    for b in bcs:
        cfg = re.sub(
            r"\\([0-9a-fA-F]{2})", lambda m: chr(int(m.group(1), 16)), b
        )
        body = base64.b64decode(json.loads(cfg)["custom_call_config"]["body"])
        out.append(str(ir.Module.parse(body, context=ctx)))
    return "\n".join(out)


def _audit_mlir(mlir: str) -> dict[str, int]:
    bf8 = len(re.findall(r"vector<\d+x\d+x(?:f8|i8|ui8)", mlir)) - len(
        re.findall(
            r"vector<(?:32|64|96|128|160|192|224|256|288|320|352|384|416|448|480|512)x\d+x(?:f8|i8|ui8)",
            mlir,
        )
    )
    sub16 = len(
        re.findall(r"vector<(?:1|2|4|8)x\d+x(?:bf16|f16|i16|ui16)", mlir)
    )
    scf = len(re.findall(r"\bscf\.for\b", mlir))
    vred = len(re.findall(r"vector\.multi_reduction|tpu\.reduce", mlir))
    unal = len(re.findall(r"unaligned|strided_load|strided_store", mlir))
    max_v = 0
    gt32 = 0
    for vm in re.finditer(
        r"vector<(\d+)x(\d+)x(f32|bf16|f16|i32|i16|i8|ui8|ui16|f8E4M3FN)>", mlir
    ):
        r, c, dt = int(vm.group(1)), int(vm.group(2)), vm.group(3)
        bpe = (
            4
            if dt in ("f32", "i32")
            else (2 if dt in ("bf16", "f16", "i16", "ui16") else 1)
        )
        r_per_v = 8 if bpe == 4 else (16 if bpe == 2 else 32)
        vregs = ((r + r_per_v - 1) // r_per_v) * ((c + 127) // 128)
        if vregs > max_v:
            max_v = vregs
        if vregs > 32:
            gt32 += 1
    return dict(
        scf=scf, bf8=bf8, sub16=sub16, unal=unal, vred=vred, maxV=max_v, gt32=gt32
    )


def _halfcube_rs_reference(
    arr: np.ndarray,
    *,
    order: tuple[int, ...],
    mesh_to_phys_chip: tuple[int, ...] | None,
) -> np.ndarray:
    """Exact FP32 half-cube reduce-scatter reference over the 2 physical Z-planes."""
    _, _, _, _, (hc0, hc1) = rs8.build_halfcube_plane_tables(
        order, mesh_to_phys_chip
    )
    rows, hidden = arr.shape[1], arr.shape[2]
    ts = rows // 8
    x_4d = arr.astype(np.float32).reshape(16, 8, ts, hidden)
    ref = np.zeros((16, ts, hidden), dtype=np.float32)
    for hc in (hc0, hc1):
        hc_sum = np.sum(x_4d[list(hc)], axis=0)
        for slot, mesh_dev in enumerate(hc):
            ref[mesh_dev] = hc_sum[slot]
    return ref


def test_env_flag_defaults_and_modes(monkeypatch):
    monkeypatch.delenv("ERGO_HIERRS_8IN16_V3_UNROLLED_TILED", raising=False)
    assert rs8.hierrs_8in16_v3_unrolled_tiled_enabled() is False

    monkeypatch.setenv("ERGO_HIERRS_8IN16_V3_UNROLLED_TILED", "0")
    assert rs8.hierrs_8in16_v3_unrolled_tiled_enabled() is False

    monkeypatch.setenv("ERGO_HIERRS_8IN16_V3_UNROLLED_TILED", "1")
    assert rs8.hierrs_8in16_v3_unrolled_tiled_enabled() is True

    monkeypatch.setenv("ERGO_HIERRS_8IN16_V3_UNROLLED_TILED", "true")
    assert rs8.hierrs_8in16_v3_unrolled_tiled_enabled() is True


@pytest.mark.parametrize("rows", [4608, 12800, 16896, 17408])
@pytest.mark.parametrize("fp8", [True, False])
def test_tpu7x_mlir_zero_spill_v3ut(monkeypatch, rows, fp8):
    tpu_mesh = AbstractMesh(
        (16,), ("ep",), abstract_device=AbstractDevice("TPU7x", 2, "tpu")
    )
    x_s = jax.ShapeDtypeStruct((rows, 8192), jnp.bfloat16)

    monkeypatch.setenv("ERGO_HIERRS_8IN16_V3", "1")
    monkeypatch.setenv("ERGO_HIERRS_8IN16_V3_UNROLLED_TILED", "1")
    with jax.sharding.use_abstract_mesh(tpu_mesh):
        @jax.jit
        def _fn(x):
            return jax.shard_map(
                lambda a: rs8.reduce_scatter_stream_8in16_v3_local(
                    a,
                    axis_name="ep",
                    order=ORDER_PERM,
                    mesh_to_phys_chip=M2P_PERM,
                    fp8_wire_mode=fp8,
                ),
                mesh=tpu_mesh,
                in_specs=P(),
                out_specs=P(),
                check_vma=False,
            )(x)

        hlo = export.export(_fn, platforms=("tpu",))(x_s).mlir_module()
    st = _audit_mlir(_decode_mosaic_mlir(hlo))

    assert "v3ut_" in hlo
    assert st["scf"] == 1
    assert st["bf8"] == 0
    assert st["sub16"] == 0
    assert st["unal"] == 0
    assert st["maxV"] <= 16
    assert st["gt32"] == 0


@pytest.mark.parametrize("rows,hidden", [(1024, 1024), (1024, 2048), (1536, 2048)])
@pytest.mark.parametrize("fp8", [True, False])
def test_16core_cpu_detect_races_parity(monkeypatch, rows, hidden, fp8):
    devs = jax.devices()
    if len(devs) < 16:
        pytest.skip(f"Need 16 JAX devices, got {len(devs)}")
    cpu_mesh = Mesh(np.array(devs[:16]), ("ep",))
    interp = pltpu.InterpretParams(detect_races=True)
    rng = np.random.default_rng(7 + rows + hidden + int(fp8))
    arr = rng.standard_normal((16, rows, hidden)).astype(np.float32) * 0.5
    # Inject adversarial exact-zero rows and non-finite entries in fp8 mode
    arr[:, 0, :] = 0.0
    if fp8:
        arr[0, 3, 7] = np.inf
        arr[5, 9, 13] = np.nan
    x_bf = jnp.asarray(arr, dtype=jnp.bfloat16)

    monkeypatch.setenv("ERGO_HIERRS_8IN16_V3", "1")
    monkeypatch.setenv("ERGO_HIERRS_8IN16_V3_UNROLLED_TILED", "1")
    got = np.asarray(
        jax.shard_map(
            lambda a: rs8.reduce_scatter_stream_8in16_v3_local(
                a[0],
                axis_name="ep",
                order=ORDER_PERM,
                mesh_to_phys_chip=M2P_PERM,
                fp8_wire_mode=fp8,
                interpret=interp,
            )[None],
            mesh=cpu_mesh,
            in_specs=P("ep", None, None),
            out_specs=P("ep", None, None),
            check_vma=False,
        )(x_bf),
        dtype=np.float32,
    )

    ref = _halfcube_rs_reference(
        np.asarray(x_bf, dtype=np.float32),
        order=ORDER_PERM,
        mesh_to_phys_chip=M2P_PERM,
    )
    finite_rows = np.all(np.isfinite(ref), axis=-1)
    assert np.all(np.isfinite(got[finite_rows]))
    zero_rows = finite_rows & np.all(ref == 0.0, axis=-1)
    assert np.any(zero_rows)
    np.testing.assert_array_equal(got[zero_rows], 0.0)

    nz_rows = finite_rows & ~zero_rows
    g_nz = got[nz_rows]
    r_nz = ref[nz_rows]
    cos = np.sum(g_nz * r_nz, axis=-1) / (
        np.linalg.norm(g_nz, axis=-1) * np.linalg.norm(r_nz, axis=-1)
    )
    min_cos = float(np.min(cos))
    assert min_cos > (0.995 if fp8 else 0.999), f"fp8={fp8} min_cos={min_cos}"
    if fp8:
        # Non-finite entries must not poison scale computation for other columns.
        bad_rows = ~finite_rows
        assert np.any(bad_rows)
        other_cols = np.isfinite(ref[bad_rows])
        assert np.all(np.isfinite(got[bad_rows][other_cols]))
