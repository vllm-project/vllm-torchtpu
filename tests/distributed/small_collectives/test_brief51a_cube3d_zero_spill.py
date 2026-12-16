"""Unit, TPU7x MLIR, and 16-core detect_races parity tests for Brief #51 Lane A (ERGO_CUBE3D_ZERO_SPILL=1)."""

from __future__ import annotations

import base64
import json
import re

import jax
from jax import export
from jax._src.mesh import AbstractDevice
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import AbstractMesh, Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from vllm_torchtpu.distributed.small_collectives import all_reduce as sar
from vllm_torchtpu.models.ergo import fused_ar_residual_norm as farn


def _mlir_stats(hlo_text: str) -> dict[str, object]:
    from jax._src.lib.mlir import ir
    from jax._src.pallas.mosaic import lowering as _ml

    bcs = [b for b in re.findall(r'backend_config = "([^"]+)"', hlo_text) if "custom_call_config" in b]
    assert bcs, "No tpu_custom_call backend_config found in exported HLO"
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    _ml.tpu.register_dialect(ctx)
    text_all = ""
    knames = []
    for raw_bc in bcs:
        cfg = re.sub(r"\\([0-9a-fA-F]{2})", lambda m: chr(int(m.group(1), 16)), raw_bc)
        body = base64.b64decode(json.loads(cfg)["custom_call_config"]["body"])
        txt = str(ir.Module.parse(body, context=ctx))
        text_all += txt + "\n"
        km = re.search(r"module @([^\s{]+)", txt)
        if km:
            knames.append(km.group(1))
    scf = len(re.findall(r"\bscf\.for\b", text_all))
    vred = len(re.findall(r"vector\.multi_reduction|vector\.reduction|tpu\.reduce", text_all))
    bf8 = s16 = max_v = gt32 = 0
    for tm_s, tn_s, dt in re.findall(r"vector<(\d+)x(\d+)x([a-zA-Z0-9_]+)>", text_all):
        r, c = int(tm_s), int(tn_s)
        if dt in ("f32", "i32", "ui32"):
            bits, ru = 32, 8
        elif dt in ("bf16", "f16", "i16", "ui16"):
            bits, ru = 16, 16
        elif dt in ("f8E4M3FN", "f8E5M2", "f8E8M0FNU", "i8", "ui8"):
            bits, ru = 8, 32
        else:
            bits, ru = 32, 8
        if bits == 8 and r % 32 != 0:
            bf8 += 1
        if bits == 16 and r < 8:
            s16 += 1
        vi = ((r + ru - 1) // ru) * ((c + 127) // 128)
        if vi > max_v:
            max_v = vi
        if vi > 32:
            gt32 += 1
    return {"scf": scf, "vred": vred, "maxV": max_v, "gt32": gt32, "bf8": bf8, "s16": s16, "names": knames}


def test_default_off_flag(monkeypatch):
    monkeypatch.delenv("ERGO_CUBE3D_ZERO_SPILL", raising=False)
    assert not sar.cube3d_zero_spill_enabled()
    monkeypatch.setenv("ERGO_CUBE3D_ZERO_SPILL", "0")
    assert not sar.cube3d_zero_spill_enabled()
    monkeypatch.setenv("ERGO_CUBE3D_ZERO_SPILL", "1")
    assert sar.cube3d_zero_spill_enabled()


@pytest.mark.parametrize("rows,fp8_dyn", [(144, True), (256, True), (256, False), (320, True), (512, True), (576, True), (704, True)])
def test_tpu7x_mlir_standalone_cube3d_zero_spill(monkeypatch, rows: int, fp8_dyn: bool):
    tpu16 = AbstractMesh((16,), ("tp",), abstract_device=AbstractDevice("TPU7x", 2, "tpu"))
    sh_r = NamedSharding(tpu16, P("tp", None))
    h = 8192
    x_s = jax.ShapeDtypeStruct((16 * rows, h), jnp.bfloat16, sharding=sh_r)

    monkeypatch.setenv("ERGO_SMALL_AR_CUBE3D_16", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_XHBM", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_NATIVE_U8_WIRE", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_PAD128", "1")
    monkeypatch.setenv("ERGO_FP8_WIRE_CONCAT_DEQUANT", "1")
    monkeypatch.setenv("ERGO_CUBE3D_ZERO_SPILL", "1")

    def _fn(x):
        return jax.shard_map(
            lambda xi: sar.cube3d_16_all_reduce(
                xi, axis="tp", rank=None, fp8_dynamic=fp8_dyn, use_v2=False
            ),
            mesh=tpu16,
            in_specs=P("tp", None),
            out_specs=P(None, None),
            check_vma=False,
        )(x)

    with jax.sharding.use_abstract_mesh(tpu16):
        hlo = export.export(jax.jit(_fn), platforms=("tpu",))(x_s).mlir_module()
    st = _mlir_stats(hlo)
    assert any("_zs_n16_r" in n for n in st["names"]), f"Unexpected kernel names: {st['names']}"
    assert st["scf"] == 0
    assert st["maxV"] <= 16
    assert st["gt32"] == 0
    assert st["bf8"] == 0
    assert st["s16"] == 0


@pytest.mark.parametrize("rows", [144, 256, 320, 512, 576, 704])
@pytest.mark.parametrize("has_shared", [False, True])
def test_tpu7x_mlir_farn_cube3d_zero_spill(monkeypatch, rows: int, has_shared: bool):
    tpu16 = AbstractMesh((16,), ("tp",), abstract_device=AbstractDevice("TPU7x", 2, "tpu"))
    sh_r = NamedSharding(tpu16, P("tp", None))
    sh_rep = NamedSharding(tpu16, P(None, None))
    sh_1d = NamedSharding(tpu16, P(None))
    h = 8192
    x_s = jax.ShapeDtypeStruct((16 * rows, h), jnp.bfloat16, sharding=sh_r)
    r_s = jax.ShapeDtypeStruct((rows, h), jnp.float32, sharding=sh_rep)
    b_s = jax.ShapeDtypeStruct((rows, h), jnp.bfloat16, sharding=sh_rep)
    w_s = jax.ShapeDtypeStruct((h,), jnp.float32, sharding=sh_1d)

    monkeypatch.setenv("ERGO_SMALL_AR_CUBE3D_16", "1")
    monkeypatch.setenv("ERGO_FUSED_AR_CUBE3D_MIN_ROWS", "128")
    monkeypatch.setenv("ERGO_CUBE3D_V1_XHBM", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_NATIVE_U8_WIRE", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_PAD128", "1")
    monkeypatch.setenv("ERGO_FP8_WIRE_CONCAT_DEQUANT", "1")
    monkeypatch.setenv("ERGO_CUBE3D_ZERO_SPILL", "1")

    def _fn(x, res, sh, ss, pw, bc, rc, nw):
        return jax.shard_map(
            lambda xi, ri, si, ssi, pwi, bci, rci, nwi: farn.fused_ar_residual_norm_jax(
                xi, None, ri, pwi, bci, rci, nwi,
                shared=si if has_shared else None,
                ss=ssi if has_shared else None,
                axis="tp", eps=1e-6, fp8_dynamic=True,
                use_cube3d=True,
            ),
            mesh=tpu16,
            in_specs=(P("tp", None), P(None, None), P(None, None), P(None), P(None), P(None), P(None), P(None)),
            out_specs=(P(None, None), P(None, None)),
            check_vma=False,
        )(x, res, sh, ss, pw, bc, rc, nw)

    with jax.sharding.use_abstract_mesh(tpu16):
        hlo = export.export(jax.jit(_fn), platforms=("tpu",))(
            x_s, r_s, b_s, w_s, w_s, w_s, w_s, w_s
        ).mlir_module()
    st = _mlir_stats(hlo)
    assert any("_zs_ar_frn" in n for n in st["names"]), f"Unexpected kernel names: {st['names']}"
    assert st["maxV"] <= 16
    assert st["gt32"] == 0
    assert st["bf8"] == 0
    assert st["s16"] == 0


@pytest.mark.parametrize("rows,fp8_dyn,concat_dq,dict_ids", [
    (144, True, "1", False),
    (144, True, "1", True),
    (256, True, "1", False),
    (256, True, "0", False),
    (256, False, "0", False),
    (320, True, "1", True),
])
def test_16core_standalone_cube3d_zero_bit_diff(
    monkeypatch, rows: int, fp8_dyn: bool, concat_dq: str, dict_ids: bool
):
    devs = jax.devices()
    if len(devs) < 16:
        pytest.skip("Requires 16 host CPU devices")
    mesh = Mesh(np.array(devs[:16]), ("tp",))
    sh_r = NamedSharding(mesh, P("tp", None))
    sh_1r = NamedSharding(mesh, P("tp"))
    interp = pltpu.InterpretParams(detect_races=True)

    h = 2048
    rng = np.random.default_rng(700 + rows + int(fp8_dyn) * 10 + int(dict_ids))
    x_np = (rng.standard_normal((16, rows, h)) * 0.5).astype(np.float32)
    x_j = jax.device_put(jnp.asarray(x_np.reshape(16 * rows, h), jnp.bfloat16), sh_r)
    ranks = jax.device_put(jnp.arange(16, dtype=jnp.int32), sh_1r)

    monkeypatch.setenv("ERGO_SMALL_AR_CUBE3D_16", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_XHBM", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_NATIVE_U8_WIRE", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_PAD128", "1")
    monkeypatch.setenv("ERGO_FP8_WIRE_CONCAT_DEQUANT", concat_dq)

    def _run(zs_flag: str):
        monkeypatch.setenv("ERGO_CUBE3D_ZERO_SPILL", zs_flag)
        if dict_ids:
            return jax.jit(
                jax.shard_map(
                    lambda xi, rk: sar.cube3d_16_all_reduce(
                        xi, axis="tp", rank=rk, fp8_dynamic=fp8_dyn, use_v2=False, interpret=interp
                    ),
                    mesh=mesh,
                    in_specs=(P("tp", None), P("tp")),
                    out_specs=P(None, None),
                    check_vma=False,
                )
            )(x_j, ranks)
        return jax.jit(
            jax.shard_map(
                lambda xi: sar.cube3d_16_all_reduce(
                    xi, axis="tp", rank=None, fp8_dynamic=fp8_dyn, use_v2=False, interpret=interp
                ),
                mesh=mesh,
                in_specs=P("tp", None),
                out_specs=P(None, None),
                check_vma=False,
            )
        )(x_j)

    y_ref = _run("0")
    y_zs = _run("1")
    u_ref = np.asarray(jax.lax.bitcast_convert_type(y_ref, jnp.uint16))
    u_zs = np.asarray(jax.lax.bitcast_convert_type(y_zs, jnp.uint16))
    assert np.array_equal(u_ref, u_zs), f"Bit diff found: {int(np.sum(u_ref != u_zs))}"


@pytest.mark.parametrize("rows,has_shared", [(144, True), (256, False), (256, True)])
def test_16core_farn_cube3d_zero_spill_parity(monkeypatch, rows: int, has_shared: bool):
    devs = jax.devices()
    if len(devs) < 16:
        pytest.skip("Requires 16 host CPU devices")
    mesh = Mesh(np.array(devs[:16]), ("tp",))
    sh_r = NamedSharding(mesh, P("tp", None))
    sh_rep = NamedSharding(mesh, P(None, None))
    sh_1d = NamedSharding(mesh, P(None))
    interp = pltpu.InterpretParams(detect_races=True)

    h = 2048
    rng = np.random.default_rng(900 + rows + int(has_shared))
    x_j = jax.device_put(jnp.asarray((rng.standard_normal((16 * rows, h)) * 0.5), jnp.bfloat16), sh_r)
    res_j = jax.device_put(jnp.asarray((rng.standard_normal((rows, h)) * 0.5), jnp.float32), sh_rep)
    sh_j = jax.device_put(jnp.asarray((rng.standard_normal((rows, h)) * 0.5), jnp.bfloat16), sh_rep)
    ss_j = jax.device_put(jnp.full((h,), 0.7, jnp.float32), sh_1d)
    pw_j = jax.device_put(jnp.full((h,), 1.1, jnp.float32), sh_1d)
    bc_j = jax.device_put(jnp.full((h,), 0.9, jnp.float32), sh_1d)
    rc_j = jax.device_put(jnp.full((h,), 1.0, jnp.float32), sh_1d)
    nw_j = jax.device_put(jnp.full((h,), 1.2, jnp.float32), sh_1d)

    monkeypatch.setenv("ERGO_SMALL_AR_CUBE3D_16", "1")
    monkeypatch.setenv("ERGO_FUSED_AR_CUBE3D_MIN_ROWS", "128")
    monkeypatch.setenv("ERGO_CUBE3D_V1_XHBM", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_NATIVE_U8_WIRE", "1")
    monkeypatch.setenv("ERGO_CUBE3D_V1_PAD128", "1")
    monkeypatch.setenv("ERGO_FP8_WIRE_CONCAT_DEQUANT", "1")

    def _run(zs_flag: str):
        monkeypatch.setenv("ERGO_CUBE3D_ZERO_SPILL", zs_flag)
        return jax.jit(
            jax.shard_map(
                lambda xi, ri, si, ssi, pwi, bci, rci, nwi: farn.fused_ar_residual_norm_jax(
                    xi, None, ri, pwi, bci, rci, nwi,
                    shared=si if has_shared else None,
                    ss=ssi if has_shared else None,
                    axis="tp", eps=1e-6, fp8_dynamic=True,
                    use_cube3d=True,
                    interpret=interp,
                ),
                mesh=mesh,
                in_specs=(P("tp", None), P(None, None), P(None, None), P(None), P(None), P(None), P(None), P(None)),
                out_specs=(P(None, None), P(None, None)),
                check_vma=False,
            )
        )(x_j, res_j, sh_j, ss_j, pw_j, bc_j, rc_j, nw_j)

    ro0, no0 = _run("0")
    ro1, no1 = _run("1")
    for a, b in ((ro0, ro1), (no0, no1)):
        an, bn = np.asarray(a, np.float32), np.asarray(b, np.float32)
        cos = float(np.dot(an.ravel(), bn.ravel()) / (np.linalg.norm(an) * np.linalg.norm(bn)))
        assert cos > 0.999999
        assert not np.isnan(bn).any()
