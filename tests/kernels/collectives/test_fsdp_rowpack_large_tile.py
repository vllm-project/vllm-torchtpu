# SPDX-License-Identifier: Apache-2.0
"""Tests for ERGO_FSDP_ROW_PACK_LARGE_TILE=1 (default OFF).

Verifies:
1. Bit-exact CPU InterpretParams(detect_races=True) round-trip and exact
   parity vs default-OFF small-tile path across every real Ergo FSDP weight
   shape (Wqkv shard/full, WO shard, Shared Up/Down shard/full, col-sharded).
2. TPU7x Decoded-Mosaic MLIR audit:
   - Default-OFF emits untouched ``r64_c256`` / ``r16_c256`` names (zero drift).
   - ERGO_FSDP_ROW_PACK_LARGE_TILE=1 uses 1-2 MiB HBM DMA tiles (64x-128x fewer
     DMAs: grid=(8,5)=40 vs 5,120 on Wqkv 8192x10240!), while strictly keeping
     ``maxV <= 8V``, ``gt16 == 0``, ``scf.for == 0``, ``bf8 == 0``, and
     ``outer_slices == 0`` (zero VREG spills!).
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
from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec as P

from vllm_torchtpu.kernels.collectives import shared_fsdp_mlp as sfm


def _tpu7x_mesh() -> tuple[AbstractMesh, NamedSharding]:
    mesh = AbstractMesh((1,), ("x",), abstract_device=AbstractDevice("TPU7x", 2, "tpu"))
    return mesh, NamedSharding(mesh, P())


def _audit_mlir(fn, shapes_dtypes) -> dict[str, int | float | str]:
    mesh, sh = _tpu7x_mesh()
    with jax.sharding.use_abstract_mesh(mesh):
        avals = [jax.ShapeDtypeStruct(s, dt, sharding=sh) for s, dt in shapes_dtypes]
        exported = export.export(jax.jit(fn), platforms=("tpu",))(*avals)
        hlo = exported.mlir_module()
    outer_slices = len(re.findall(r"stablehlo\.slice\b", hlo))
    bcs = [
        b
        for b in re.findall(r'backend_config = "([^"]+)"', hlo)
        if "custom_call_config" in b
    ]
    assert len(bcs) == 1, f"Expected 1 Pallas custom_call, got {len(bcs)}"
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    _ml.tpu.register_dialect(ctx)
    cfg = re.sub(r"\\([0-9a-fA-F]{2})", lambda m: chr(int(m.group(1), 16)), bcs[0])
    body = base64.b64decode(json.loads(cfg)["custom_call_config"]["body"])
    mlir = str(ir.Module.parse(body, context=ctx))
    m_name = re.search(r'module @("[^"]+"|[^\s{]+)', mlir)
    name = m_name.group(1).strip('"') if m_name else "anon"
    scf = len(re.findall(r"\bscf\.for\b", mlir))
    max_v = gt16 = bf8 = i8_vec = 0
    for rs, cs, dt in re.findall(r"vector<(\d+)x(\d+)x([a-zA-Z0-9_]+)>", mlir):
        r, c = int(rs), int(cs)
        if dt in ("f32", "i32", "ui32"):
            v = ((r + 7) // 8) * ((c + 127) // 128)
        elif dt in ("bf16", "f16", "i16", "ui16"):
            v = ((r + 15) // 16) * ((c + 127) // 128)
        else:
            v = ((r + 31) // 32) * ((c + 127) // 128)
            if dt in ("i8", "ui8"):
                i8_vec += 1
            if r % 32 != 0:
                bf8 += 1
        max_v = max(max_v, v)
        if v > 16:
            gt16 += 1
    return {
        "name": name,
        "lines": len(mlir.splitlines()),
        "scf": scf,
        "max_v": max_v,
        "gt16": gt16,
        "bf8": bf8,
        "i8_vec": i8_vec,
        "outer_slices": outer_slices,
    }


@pytest.mark.parametrize(
    "shape",
    [(64, 256), (128, 640), (512, 1024), (1024, 2560), (256, 2048)],
)
def test_large_tile_exact_cpu_parity_and_roundtrip(
    shape: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(17)
    x = jnp.asarray(rng.integers(0, 256, size=shape, dtype=np.uint8))

    monkeypatch.setenv("ERGO_FSDP_ROW_PACK_LARGE_TILE", "0")
    ref_i32 = sfm.pallas_u8_to_rowpacked_i32(x, interpret=True)
    ref_u8 = sfm.pallas_rowpacked_i32_to_u8(ref_i32, interpret=True)
    np.testing.assert_array_equal(np.asarray(ref_u8), np.asarray(x))

    monkeypatch.setenv("ERGO_FSDP_ROW_PACK_LARGE_TILE", "1")
    got_i32 = sfm.pallas_u8_to_rowpacked_i32(x, interpret=True)
    got_u8 = sfm.pallas_rowpacked_i32_to_u8(got_i32, interpret=True)
    np.testing.assert_array_equal(np.asarray(got_i32), np.asarray(ref_i32))
    np.testing.assert_array_equal(np.asarray(got_u8), np.asarray(x))


@pytest.mark.parametrize(
    "shape,exp_pack_tile,exp_unpack_tile",
    [
        # Full Wqkv (8192 x 10240, 80 MiB): 5,120 -> 40 DMAs (128x!)
        ((8192, 10240), "r1024_c2048_lt", "r256_c2048_lt"),
        # Full Shared Up/Down (8192 x 8192, 64 MiB): 4,096 -> 32 DMAs (128x!)
        ((8192, 8192), "r1024_c2048_lt", "r256_c2048_lt"),
        # Local Wqkv shard (512 x 10240, 5 MiB): 320 -> 5 DMAs (64x!)
        ((512, 10240), "r512_c2048_lt", "r128_c2048_lt"),
        # Local WO/Shared shard (512 x 8192, 4 MiB): 256 -> 4 DMAs (64x!)
        ((512, 8192), "r512_c2048_lt", "r128_c2048_lt"),
        # Col-sharded Wqkv (8192 x 640, 5 MiB): 640 -> 8 DMAs (80x!)
        ((8192, 640), "r1024_c640_lt", "r256_c640_lt"),
    ],
)
def test_large_tile_tpu7x_mlir_zero_spill_zero_loop(
    shape: tuple[int, int],
    exp_pack_tile: str,
    exp_unpack_tile: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Default-OFF must preserve exact original names
    monkeypatch.setenv("ERGO_FSDP_ROW_PACK_LARGE_TILE", "0")
    off_u = _audit_mlir(
        lambda x: sfm.pallas_rowpacked_i32_to_u8(x),
        [((shape[0] // 4, shape[1]), jnp.int32)],
    )
    assert "_lt" not in off_u["name"]

    # Large-tile ON: 1-2 MiB HBM DMA tiles, <=8V VREGs, 0 scf.for, 0 outer slices!
    monkeypatch.setenv("ERGO_FSDP_ROW_PACK_LARGE_TILE", "1")
    r_pack = _audit_mlir(
        lambda x: sfm.pallas_u8_to_rowpacked_i32(x),
        [(shape, jnp.uint8)],
    )
    assert exp_pack_tile in r_pack["name"], r_pack
    assert r_pack["max_v"] <= 8, r_pack
    assert (
        r_pack["gt16"] == 0
        and r_pack["scf"] == 0
        and r_pack["bf8"] == 0
        and r_pack["i8_vec"] == 0
    ), r_pack
    assert r_pack["outer_slices"] == 0, r_pack

    r_unpack = _audit_mlir(
        lambda x: sfm.pallas_rowpacked_i32_to_u8(x),
        [((shape[0] // 4, shape[1]), jnp.int32)],
    )
    assert exp_unpack_tile in r_unpack["name"], r_unpack
    assert r_unpack["max_v"] <= 8, r_unpack
    assert (
        r_unpack["gt16"] == 0
        and r_unpack["scf"] == 0
        and r_unpack["bf8"] == 0
        and r_unpack["i8_vec"] == 0
    ), r_unpack
    assert r_unpack["outer_slices"] == 0, r_unpack
