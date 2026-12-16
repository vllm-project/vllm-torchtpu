"""Unit, MLIR, and numerical parity tests for Brief #51 Lane B (ERGO_FRN_V2_FAST=1)."""

from __future__ import annotations

import base64
import re

import jax
from jax import export
from jax._src.mesh import AbstractDevice
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import AbstractMesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from vllm_torchtpu.models.ergo import fused_residual_norm as frn


def _mlir_stats(hlo_text: str) -> dict[str, int]:
    import json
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
    divf = len(re.findall(r"\barith\.divf\b", text_all))
    vred = len(re.findall(r"vector\.multi_reduction|vector\.reduction|tpu\.reduce", text_all))
    bf8 = max_v = gt32 = 0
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
        vi = ((r + ru - 1) // ru) * ((c + 127) // 128)
        if vi > max_v:
            max_v = vi
        if vi > 32:
            gt32 += 1
    return {"scf": scf, "divf": divf, "vred": vred, "maxV": max_v, "gt32": gt32, "bf8": bf8, "names": knames}


def test_default_off_behavior(monkeypatch):
    monkeypatch.delenv("ERGO_FRN_V2_FAST", raising=False)
    assert not frn.fused_residual_norm_v2_fast_enabled()
    monkeypatch.setenv("ERGO_FRN_V2_FAST", "0")
    assert not frn.fused_residual_norm_v2_fast_enabled()
    monkeypatch.setenv("ERGO_FRN_V2_FAST", "1")
    assert frn.fused_residual_norm_v2_fast_enabled()


@pytest.mark.parametrize("ts", [64, 128, 576, 1600, 2112])
@pytest.mark.parametrize("has_shared,emit_bf16", [(False, True), (False, False), (True, False)])
def test_tpu7x_mlir_frn_v2_fp8_fast(monkeypatch, ts: int, has_shared: bool, emit_bf16: bool):
    tpu1 = AbstractMesh((1,), ("x",), abstract_device=AbstractDevice("TPU7x", 2, "tpu"))
    sh2 = NamedSharding(tpu1, P(None, None))
    sh1 = NamedSharding(tpu1, P(None))
    h = 8192
    b_s = jax.ShapeDtypeStruct((ts, h), jnp.bfloat16, sharding=sh2)
    r_s = jax.ShapeDtypeStruct((ts, h), jnp.float32, sharding=sh2)
    w_s = jax.ShapeDtypeStruct((h,), jnp.float32, sharding=sh1)

    monkeypatch.setenv("ERGO_FRN_V2_FAST", "1")

    def _fn(b, r, pw, bc, rc, nw, sh, ss):
        return frn.fused_residual_norm_fp8_jax(
            b, r, pw, bc, rc, nw,
            shared=sh if has_shared else None,
            shared_scale=ss if has_shared else None,
            eps=1e-6,
            emit_bf16=emit_bf16,
        )

    with jax.sharding.use_abstract_mesh(tpu1):
        hlo = export.export(jax.jit(_fn), platforms=("tpu",))(
            b_s, r_s, w_s, w_s, w_s, w_s, b_s, w_s
        ).mlir_module()
    st = _mlir_stats(hlo)
    assert any("ergo_fused_residual_norm_v2_fp8_fast" in n for n in st["names"])
    assert st["scf"] == 0
    assert st["divf"] == 1
    assert st["vred"] == (4 if has_shared else 3)
    assert st["maxV"] <= 8
    assert st["gt32"] == 0
    assert st["bf8"] == 0


@pytest.mark.parametrize("has_shared", [False, True])
def test_tpu7x_mlir_frn_v2_non_fp8_fast(monkeypatch, has_shared: bool):
    tpu1 = AbstractMesh((1,), ("x",), abstract_device=AbstractDevice("TPU7x", 2, "tpu"))
    sh2 = NamedSharding(tpu1, P(None, None))
    sh1 = NamedSharding(tpu1, P(None))
    h = 8192
    b_s = jax.ShapeDtypeStruct((1600, h), jnp.bfloat16, sharding=sh2)
    r_s = jax.ShapeDtypeStruct((1600, h), jnp.float32, sharding=sh2)
    w_s = jax.ShapeDtypeStruct((h,), jnp.float32, sharding=sh1)

    monkeypatch.setenv("ERGO_FUSED_RESIDUAL_RMSNORM_V2", "1")
    monkeypatch.setenv("ERGO_FRN_V2_FAST", "1")

    def _fn(b, r, pw, bc, rc, nw, sh, ss):
        return frn.fused_residual_norm_jax(
            b, r, pw, bc, rc, nw,
            shared=sh if has_shared else None,
            shared_scale=ss if has_shared else None,
            eps=1e-6,
            v2=True,
        )

    with jax.sharding.use_abstract_mesh(tpu1):
        hlo = export.export(jax.jit(_fn), platforms=("tpu",))(
            b_s, r_s, w_s, w_s, w_s, w_s, b_s, w_s
        ).mlir_module()
    st = _mlir_stats(hlo)
    assert any("ergo_fused_residual_norm_v2_fast" in n for n in st["names"])
    assert st["scf"] == 0
    assert st["vred"] == (3 if has_shared else 2)
    assert st["maxV"] <= 8
    assert st["gt32"] == 0


@pytest.mark.parametrize("ts", [16, 48, 64])
@pytest.mark.parametrize("has_shared,emit_bf16", [(False, True), (False, False), (True, False)])
def test_cpu_detect_races_parity_and_adversarial_edges(
    monkeypatch, ts: int, has_shared: bool, emit_bf16: bool
):
    rng = np.random.default_rng(100 + ts + int(has_shared) * 10 + int(emit_bf16))
    h = 1024
    b_np = rng.standard_normal((ts, h)).astype(np.float32) * 0.5
    r_np = rng.standard_normal((ts, h)).astype(np.float32) * 0.5
    sh_np = rng.standard_normal((ts, h)).astype(np.float32) * 0.5
    # Inject adversarial rows: all-zeros, tiny subnormal + zeros, large outliers
    b_np[0, :] = 0.0
    r_np[0, :] = 0.0
    sh_np[0, :] = 0.0
    b_np[1, :] = 0.0
    r_np[1, :] = 0.0
    r_np[1, 0] = 1e-37
    sh_np[1, :] = 0.0
    b_np[2, 0] = 1e4
    r_np[2, 1] = -1e4

    b = jnp.asarray(b_np, jnp.bfloat16)
    r = jnp.asarray(r_np, jnp.float32)
    sh = jnp.asarray(sh_np, jnp.bfloat16) if has_shared else None
    ss = jnp.asarray(rng.uniform(0.5, 1.5, size=(h,)), jnp.float32) if has_shared else None
    pw = jnp.asarray(rng.uniform(0.5, 1.5, size=(h,)), jnp.float32)
    bc = jnp.asarray(rng.uniform(0.5, 1.5, size=(h,)), jnp.float32)
    rc = jnp.asarray(rng.uniform(0.5, 1.5, size=(h,)), jnp.float32)
    nw = jnp.asarray(rng.uniform(0.5, 1.5, size=(h,)), jnp.float32)

    interp = pltpu.InterpretParams(detect_races=True)

    monkeypatch.setenv("ERGO_FRN_V2_FAST", "0")
    ref = frn.fused_residual_norm_fp8_jax(
        b, r, pw, bc, rc, nw, shared=sh, shared_scale=ss, eps=1e-6, emit_bf16=emit_bf16, interpret=interp
    )
    monkeypatch.setenv("ERGO_FRN_V2_FAST", "1")
    fast = frn.fused_residual_norm_fp8_jax(
        b, r, pw, bc, rc, nw, shared=sh, shared_scale=ss, eps=1e-6, emit_bf16=emit_bf16, interpret=interp
    )

    ro_ref, ro_fast = np.asarray(ref[0], np.float32), np.asarray(fast[0], np.float32)
    cos_ro = float(np.dot(ro_ref.ravel(), ro_fast.ravel()) / (np.linalg.norm(ro_ref) * np.linalg.norm(ro_fast)))
    assert cos_ro > 0.9999999
    assert not np.isnan(ro_fast).any()

    q_idx = 2 if emit_bf16 else 1
    sc_idx = 3 if emit_bf16 else 2
    q_ref = np.asarray(jax.lax.bitcast_convert_type(ref[q_idx], jnp.float8_e4m3fn), np.float32)
    q_fast = np.asarray(jax.lax.bitcast_convert_type(fast[q_idx], jnp.float8_e4m3fn), np.float32)
    sc_ref, sc_fast = np.asarray(ref[sc_idx], np.float32), np.asarray(fast[sc_idx], np.float32)
    assert not np.isnan(q_fast).any()
    assert not np.isnan(sc_fast).any()
    dq_ref = q_ref * sc_ref
    dq_fast = q_fast * sc_fast
    cos_dq = float(np.dot(dq_ref.ravel(), dq_fast.ravel()) / (np.linalg.norm(dq_ref) * np.linalg.norm(dq_fast)))
    assert cos_dq > 0.999999


def test_subnormal_nw_zero_nan_guard(monkeypatch):
    """Verify subnormal scale_raw <= 1e-37 never overflows 1.0/scale to +inf -> NaN."""
    monkeypatch.setenv("ERGO_FRN_V2_FAST", "1")
    t, h = 32, 512
    b = jnp.zeros((t, h), jnp.bfloat16).at[0, 0].set(jnp.bfloat16(1.0))
    r = jnp.zeros((t, h), jnp.float32)
    ones = jnp.ones((h,), jnp.float32)
    # Produces nv[0, 0] ~ 1e-37 (nonzero bf16) and nv[0, 1:] == 0.0 -> scale_raw ~ 2.2e-40
    nw = jnp.full((h,), 5e-38, jnp.float32)
    ro, no, q, sc = frn.fused_residual_norm_fp8_jax(
        b, r, ones, ones, ones, nw, eps=1e-6, emit_bf16=True,
        interpret=pltpu.InterpretParams(detect_races=True),
    )
    qf = np.asarray(jax.lax.bitcast_convert_type(q, jnp.float8_e4m3fn), np.float32)
    assert not np.isnan(qf).any()
    assert not np.isinf(np.asarray(sc)).any()
    assert float(sc[0, 0]) == 1.0
