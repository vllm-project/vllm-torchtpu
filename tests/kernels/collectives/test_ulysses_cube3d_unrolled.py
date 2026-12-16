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
"""16-core TPU7x MLIR & detect_races=True 0-ULP parity tests for Brief #46 Whale A
(ERGO_ULYSSES_CUBE3D_UNROLLED=1 — zero inner scf.for barriers, br=64 BF16 QKV,
hoisted own_is_k coalesced Q+K store, and single-op XLU FP8 scale broadcast)."""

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

from vllm_torchtpu.kernels.collectives.ulysses_cube3d_16 import (
    pick_ulysses_cube3d_block_rows,
    ulysses_cube3d_heads_to_tokens_16,
    ulysses_cube3d_tokens_to_qkv_2rep_16,
    ulysses_cube3d_unrolled_enabled,
)

LIVE_P9A_M2P = (4, 6, 7, 5, 0, 2, 3, 1)
LIVE_ORDER = (8, 9, 12, 13, 14, 15, 10, 11, 0, 1, 4, 5, 6, 7, 2, 3)
FLIPPED_GRAY_ORDER = (9, 8, 12, 13, 15, 14, 10, 11, 1, 0, 4, 5, 7, 6, 2, 3)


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


def _decode_tpu_mosaic_mlir(hlo_text: str) -> str:
    """Decode every Mosaic TPU custom_call payload from StableHLO text."""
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
    assert chunks, "No Mosaic TPU custom_call payloads decoded from StableHLO!"
    return "\n".join(chunks)


def test_env_default_off_and_toggle(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ERGO_ULYSSES_CUBE3D_UNROLLED", raising=False)
    assert not ulysses_cube3d_unrolled_enabled()
    monkeypatch.setenv("ERGO_ULYSSES_CUBE3D_UNROLLED", "0")
    assert not ulysses_cube3d_unrolled_enabled()
    monkeypatch.setenv("ERGO_ULYSSES_CUBE3D_UNROLLED", "1")
    assert ulysses_cube3d_unrolled_enabled()


def test_pick_block_rows_qkv_br64_upgrade():
    # BF16 QKV (q=512, kv=128 -> width=640): rolled=32, unrolled=64 (19.50 MiB < 24 MiB)
    assert pick_ulysses_cube3d_block_rows(1600, 640, is_qkv=True, kv_w=128, fp8_wire=False, unrolled=False) == 32
    assert pick_ulysses_cube3d_block_rows(1600, 640, is_qkv=True, kv_w=128, fp8_wire=False, unrolled=True) == 64
    assert pick_ulysses_cube3d_block_rows(576, 640, is_qkv=True, kv_w=128, fp8_wire=False, unrolled=True) == 64
    assert pick_ulysses_cube3d_block_rows(2112, 640, is_qkv=True, kv_w=128, fp8_wire=False, unrolled=True) == 64
    # Small ts=128 caps at ts//4=32 so n_blocks >= 4 pipeline fill is preserved
    assert pick_ulysses_cube3d_block_rows(128, 640, is_qkv=True, kv_w=128, fp8_wire=False, unrolled=True) == 32
    # WO BF16 & FP8 stay br=64
    assert pick_ulysses_cube3d_block_rows(1600, 512, is_qkv=False, fp8_wire=True, unrolled=True) == 64


@pytest.mark.parametrize("mode", ["wo_bf16", "wo_fp8", "qkv_bf16", "qkv_fp8"])
@pytest.mark.parametrize("ts", [576, 1600, 2112])
def test_16core_tpu7x_mlir_scf_for_collapsed_to_1(
    tpu_mesh_16, mode: str, ts: int, monkeypatch: pytest.MonkeyPatch
):
    """Audit real 16-core TPU7x Mosaic MLIR: scf.for == 1, bf16_r8 == 0, kernel tag `_u_`."""
    monkeypatch.setenv("ERGO_ULYSSES_CUBE3D_UNROLLED", "1")
    is_qkv = mode.startswith("qkv")
    fp8_wire = mode.endswith("fp8")

    with use_abstract_mesh(tpu_mesh_16):
        sh = NamedSharding(tpu_mesh_16, P("ep", None))
        if is_qkv:
            q_w, kv_w = 512, 128
            x_spec = jax.ShapeDtypeStruct((16 * ts, 16 * (q_w + kv_w)), jnp.bfloat16, sharding=sh)

            def fn(x):
                return jax.shard_map(
                    lambda loc: ulysses_cube3d_tokens_to_qkv_2rep_16(
                        loc,
                        q_per_rank=q_w,
                        kv_per_rank=kv_w,
                        axis_name="ep",
                        order=LIVE_ORDER,
                        mesh_to_phys_chip=LIVE_P9A_M2P,
                        fp8_wire=fp8_wire,
                    ),
                    mesh=tpu_mesh_16,
                    in_specs=P("ep", None),
                    out_specs=P("ep", None),
                    check_vma=False,
                )(x)

            expected_tag = f"ulysses_cube3d_qkv{'_fp8' if fp8_wire else ''}_u_"
        else:
            width = 512
            x_spec = jax.ShapeDtypeStruct((16 * (16 * ts), width), jnp.bfloat16, sharding=sh)

            def fn(x):
                return jax.shard_map(
                    lambda loc: ulysses_cube3d_heads_to_tokens_16(
                        loc,
                        axis_name="ep",
                        order=LIVE_ORDER,
                        mesh_to_phys_chip=LIVE_P9A_M2P,
                        fp8_wire=fp8_wire,
                    ),
                    mesh=tpu_mesh_16,
                    in_specs=P("ep", None),
                    out_specs=P("ep", None),
                    check_vma=False,
                )(x)

            expected_tag = f"ulysses_cube3d_wo{'_fp8' if fp8_wire else ''}_u_"

        exported = export.export(
            jax.jit(fn),
            platforms=("tpu",),
        )(x_spec)
        hlo = exported.mlir_module()
        assert expected_tag in hlo, f"Expected {expected_tag} in HLO!"
        mlir = _decode_tpu_mosaic_mlir(hlo)
        n_scf_for = len(re.findall(r"scf\.for\b", mlir))
        n_bf8 = len(re.findall(r"vector<\d*x?8x128xbf16>", mlir))
        assert n_scf_for == 1, f"{mode} ts={ts}: expected scf.for==1, got {n_scf_for}"
        assert n_bf8 == 0, f"{mode} ts={ts}: unexpected bf16_r8 count={n_bf8}"


@pytest.mark.parametrize(
    "mode,order,m2p",
    [
        ("wo_bf16", LIVE_ORDER, LIVE_P9A_M2P),
        ("wo_fp8", LIVE_ORDER, LIVE_P9A_M2P),
        ("qkv_bf16", FLIPPED_GRAY_ORDER, LIVE_P9A_M2P),
        ("qkv_fp8", FLIPPED_GRAY_ORDER, LIVE_P9A_M2P),
    ],
)
def test_16core_cpu_detect_races_0ulp_parity_vs_rolled(
    cpu_mesh_16, mode: str, order: tuple[int, ...], m2p: tuple[int, ...]
):
    """16-core CPU InterpretParams(detect_races=True): 0 races & 0.0 (0-ULP) vs rolled."""
    is_qkv = mode.startswith("qkv")
    fp8_wire = mode.endswith("fp8")
    # ts=128 with br=32 gives 4 blocks (>= _SLOTS=3 wrap-around!).
    ts = 128
    br = 32
    rng = np.random.default_rng(4600 + hash((mode, order)) % 1000)
    sh = NamedSharding(cpu_mesh_16, P("ep", None))
    interp = pltpu.InterpretParams(detect_races=True)

    if is_qkv:
        q_w, kv_w = 128, 128
        x_np = (rng.standard_normal((16 * ts, 16 * (q_w + kv_w))) * 0.5).astype(np.float32)
        x = jnp.asarray(x_np, dtype=jnp.bfloat16)

        def _run(unr: bool):
            return jax.shard_map(
                lambda loc: ulysses_cube3d_tokens_to_qkv_2rep_16(
                    loc,
                    q_per_rank=q_w,
                    kv_per_rank=kv_w,
                    axis_name="ep",
                    order=order,
                    mesh_to_phys_chip=m2p,
                    fp8_wire=fp8_wire,
                    block_rows=br,
                    unrolled=unr,
                    interpret=interp,
                ),
                mesh=cpu_mesh_16,
                in_specs=P("ep", None),
                out_specs=P("ep", None),
                check_vma=False,
            )(x)
    else:
        width = 128
        x_np = (rng.standard_normal((16 * 16 * ts, width)) * 0.5).astype(np.float32)
        x = jnp.asarray(x_np, dtype=jnp.bfloat16)

        def _run(unr: bool):
            return jax.shard_map(
                lambda loc: ulysses_cube3d_heads_to_tokens_16(
                    loc,
                    axis_name="ep",
                    order=order,
                    mesh_to_phys_chip=m2p,
                    fp8_wire=fp8_wire,
                    block_rows=br,
                    unrolled=unr,
                    interpret=interp,
                ),
                mesh=cpu_mesh_16,
                in_specs=P("ep", None),
                out_specs=P("ep", None),
                check_vma=False,
            )(x)

    ref = np.asarray(_run(False), dtype=np.float32)
    got = np.asarray(_run(True), dtype=np.float32)
    max_diff = float(np.max(np.abs(ref - got)))
    assert max_diff == 0.0, f"{mode}: expected 0-ULP exact match vs rolled, got max_diff={max_diff}"
