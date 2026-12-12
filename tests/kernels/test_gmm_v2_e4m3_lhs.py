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
"""CPU tests of gmm_v2's pre-quantized e4m3 lhs (``lhs_row_scale``,
TPU_MOE_SP_E4M3_LHS).

Numerics: the fp8 x fp8 bucket body reading the row-scale tile instead of
quantizing the rows, in a Pallas interpret kernel, against an f32 reference
and against the served body (dequantize to bf16, requantize per row).
Configs: logical bf16 choices, 8-bit sublane, the all-W8A8 condition and its
bf16 fallback, key-off metadata. Lowering: the full gmm_v2 kernel lowers for
tpu7x with an e4m3 lhs and contracts it e4m3 x e4m3.
"""

import base64
import re
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from vllm_torchtpu.kernels.megablox import gmm_v2 as G

ENV = "TPU_GMM_FP8_W8A8"
F4 = jnp.float4_e2m1fn
F8 = jnp.float8_e4m3fn
H, FE, LOCAL = 6144, 3072, 18
VMEM = int(64 * 1024 * 1024 * 0.9)


def _fp4_weights(key, k, n, qbs=128):
    w = jax.random.normal(key, (k, n), jnp.float32)
    wb = w.reshape(k // qbs, qbs, n)
    scale = jnp.max(jnp.abs(wb), axis=1, keepdims=True) / float(jnp.finfo(F4).max)
    wq = (wb / scale).astype(F4).reshape(k, n)
    return wq, scale.astype(jnp.float32)


def _dequant_w(wq, scale, qbs=128):
    k, n = wq.shape
    return (wq.astype(jnp.float32).reshape(k // qbs, qbs, n) * scale).reshape(k, n)


def _e4m3_rows(key, m, k):
    """An SP all-gather's rows: e4m3 with per-row amax/448 f32 scales."""
    x = jax.random.normal(key, (m, k), jnp.float32) * jnp.linspace(0.1, 4, m)[:, None]
    x = x.at[5].set(0)  # all-zero row: scale 0
    x8, rs = G.quantize_rows_fp8(x)
    return x8, rs


def _body(lhs_ref, w_ref, s_ref, *rest, qbs, mxu, sub, prequant):
    # Same steps as gmm_v2's _matmul on a W8A8 bucket, with the lhs tile
    # [m // sub, sub, k] and (prequant) the row-scale tile [m // sub, sub, 1].
    if prequant:
        rs_ref, out_ref = rest
    else:
        (out_ref,) = rest
    rhs, col_scale = G.requantize_fp8_colscale(
        w_ref[...], s_ref[...], qbs, jnp.bfloat16
    )
    lhs = lhs_ref[...].reshape(-1, lhs_ref.shape[-1])
    if prequant:
        row_scale = rs_ref[:, :, :1].reshape(-1, 1)
    else:
        lhs, row_scale = G.quantize_rows_fp8(lhs)
    accs = []
    for start_n in range(0, rhs.shape[1], mxu):
        acc = jnp.matmul(
            lhs, rhs[:, start_n : start_n + mxu], preferred_element_type=jnp.float32
        )
        accs.append(acc * (col_scale[:, start_n : start_n + mxu] * row_scale))
    out_ref[...] = jnp.concatenate(accs, axis=1)


@pytest.mark.parametrize("m,k,n", [(64, 256, 256), (320, 512, 512)])
def test_prequant_body_interpret_vs_served(m, k, n):
    k1, k2 = jax.random.split(jax.random.key(m))
    x8, rs = _e4m3_rows(k1, m, k)
    wq, scale = _fp4_weights(k2, k, n)
    sub = 32
    out_shape = jax.ShapeDtypeStruct((m, n), jnp.float32)
    fixa = pl.pallas_call(
        lambda *r: _body(*r, qbs=128, mxu=256, sub=sub, prequant=True),
        out_shape=out_shape,
        interpret=True,
    )(x8.reshape(m // sub, sub, k), wq, scale, rs.reshape(m // sub, sub, 1))
    # Served: the rows dequantized to bf16 upstream, requantized in the kernel.
    xb = G.dequantize_rows_fp8(x8, rs)
    served = pl.pallas_call(
        lambda *r: _body(*r, qbs=128, mxu=256, sub=16, prequant=False),
        out_shape=out_shape,
        interpret=True,
    )(xb.reshape(m // 16, 16, k), wq, scale)
    fixa, served = np.asarray(fixa), np.asarray(served)
    # Reference: the gathered rows (exact in f32) times the fp4 weight.
    ref = np.asarray((x8.astype(jnp.float32) * rs) @ _dequant_w(wq, scale))
    assert np.isfinite(fixa).all() and np.all(fixa[5] == 0)
    rel_fixa = np.linalg.norm(fixa - ref) / np.linalg.norm(ref)
    rel_served = np.linalg.norm(served - ref) / np.linalg.norm(ref)
    # One rounding fewer (only the rhs requant): no worse than served.
    assert rel_fixa <= rel_served + 1e-6, (rel_fixa, rel_served)
    assert rel_fixa < 0.08
    # The kernel matches the same math traced outside Pallas.
    rhs8, cs = G.requantize_fp8_colscale(wq, scale, 128, jnp.bfloat16)
    jref = np.asarray(
        jnp.matmul(x8, rhs8, preferred_element_type=jnp.float32) * cs * rs
    )
    np.testing.assert_allclose(fixa, jref, rtol=1e-5, atol=1e-5 * np.abs(jref).max())


def test_dequantize_rows():
    x8, rs = _e4m3_rows(jax.random.key(3), 64, 256)
    xb = G.dequantize_rows_fp8(x8, rs)
    assert xb.dtype == jnp.bfloat16 and xb.shape == x8.shape
    np.testing.assert_array_equal(
        np.asarray(xb), np.asarray((x8.astype(jnp.float32) * rs).astype(jnp.bfloat16))
    )


# --- configs ----------------------------------------------------------------


@pytest.fixture
def tpu7x(monkeypatch):
    monkeypatch.setattr(
        G.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(
            num_lanes=128,
            mxu_column_size=256,
            vmem_capacity_bytes=64 * 1024 * 1024,
            is_matmul_supported=lambda a, b: True,
            get_sublane_tiling=lambda dtype: 32
            if jnp.dtype(dtype).itemsize == 1
            else 16,
        ),
    )
    for name in (
        ENV,
        G._PREFILL_TILES_ENV,
        G._E4M3_LHS_TILES_ENV,
        G._DECODE_W13_ENV,
        G._K1_BODY_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    G._tile_env.cache_clear()
    G._e4m3_lhs_tile_env.cache_clear()
    G._k1_body_env.cache_clear()
    yield monkeypatch
    G._tile_env.cache_clear()
    G._e4m3_lhs_tile_env.cache_clear()
    G._k1_body_env.cache_clear()


def _cfgs(size_m, prequant, gate_up=True):
    k, n = (H, 2 * FE) if gate_up else (FE, H)
    sds = jax.ShapeDtypeStruct
    lhs = sds((size_m, k), F8 if prequant else jnp.bfloat16)
    rs = sds((size_m, 1), jnp.float32) if prequant else None
    return G.make_gmm_configs(
        lhs,
        sds((LOCAL, k, n), F4),
        sds((LOCAL, k // 128, 1, n), jnp.float32),
        None,
        sds((LOCAL,), jnp.int32),
        sds((1,), jnp.int32),
        tile_info=G.calculate_tiling,
        vmem_limit_bytes=VMEM,
        out_dtype=None,
        acc_dtype=None,
        maybe_quantize_lhs=False,
        zero_initialize=False,
        fuse_act="swigluoai" if gate_up else None,
        lhs_row_scale=rs,
    )


@pytest.mark.parametrize("prefill_tiles", [None, "256:128/192/256"])
@pytest.mark.parametrize("size_m", [4096, 8192, 32768, 65536])
def test_prequant_configs_are_the_bf16_calls(tpu7x, size_m, prefill_tiles):
    tpu7x.setenv(ENV, "1")
    if prefill_tiles:
        tpu7x.setenv(G._PREFILL_TILES_ENV, prefill_tiles)
    bf16, q8 = _cfgs(size_m, False), _cfgs(size_m, True)
    assert q8.lhs_cfgs.dtype == jnp.bfloat16 and q8.lhs_cfgs.prequantized_fp8
    assert not bf16.lhs_cfgs.prequantized_fp8
    assert q8.out_dtype == jnp.bfloat16 and q8.acc_dtype == bf16.acc_dtype
    assert q8.tiles == bf16.tiles  # same tiling (lhs VMEM only shrinks)
    assert q8.dims.size_lhs_sublane == 32 and bf16.dims.size_lhs_sublane == 16
    assert G._w8a8_buckets(q8) == G._w8a8_buckets(bf16) == q8.tiles.bucket_sizes
    assert G._row_scaled_lhs_ok(q8)
    if prefill_tiles:
        assert q8.tiles.bucket_sizes == (128, 192, 256)
    assert G._k1_body_mode(q8) in (None, "single")
    est = dict(tm=q8.tiles.tile_m, tn=q8.tiles.tile_n, tk=q8.tiles.tile_k)
    vq = G.gmm_vmem_estimate(
        **est, lhs_cfgs=q8.lhs_cfgs, rhs_cfgs=q8.rhs_cfgs, fuse_act="swigluoai"
    )
    vb = G.gmm_vmem_estimate(
        **est, lhs_cfgs=bf16.lhs_cfgs, rhs_cfgs=bf16.rhs_cfgs, fuse_act="swigluoai"
    )
    tm, tk = est["tm"], est["tk"]
    assert vb - vq == 2 * tm * tk - 2 * tm * 128 * 4
    # Metadata / name: one extra key and a suffix, only on this call.
    mq, mb = G.get_metadata(q8), G.get_metadata(bf16)
    assert mq.pop("lhs_cfgs.prequantized_fp8") == 1
    assert not any("prequantized" in key for key in mb)
    assert (
        mq.pop("dims.size_lhs_sublane") == 32 and mb.pop("dims.size_lhs_sublane") == 16
    )
    assert mq == mb
    assert G.get_scope_name(q8) == G.get_scope_name(bf16) + "-lhs_e4m3"


def test_e4m3_lhs_tiles_apply_to_prequant_calls_only(tpu7x):
    tpu7x.setenv(ENV, "1")
    tpu7x.setenv(G._PREFILL_TILES_ENV, "256:128/192/256")
    tpu7x.setenv(G._E4M3_LHS_TILES_ENV, "288:128/256/288")
    bf16, q8 = _cfgs(32768, False), _cfgs(32768, True)
    assert bf16.tiles.tile_m == 256 and bf16.tiles.bucket_sizes == (128, 192, 256)
    assert q8.tiles.tile_m == 288 and q8.tiles.bucket_sizes == (128, 256, 288)
    assert G._row_scaled_lhs_ok(q8)
    # Buckets must be multiples of the 32-row e4m3 sublane block.
    tpu7x.setenv(G._E4M3_LHS_TILES_ENV, "240:128/240")
    G._e4m3_lhs_tile_env.cache_clear()
    # Not applied: the calculated tiles (all multiples of 32), still W8A8.
    q8 = _cfgs(32768, True)
    assert q8.tiles.tile_m != 240 and all(b % 32 == 0 for b in q8.tiles.bucket_sizes)
    assert G._row_scaled_lhs_ok(q8)


def test_prequant_needs_w8a8_on_every_bucket(tpu7x):
    # W8A8 off: no fp8 x fp8 body reads the scales -> the wrapper dequantizes.
    assert not G._row_scaled_lhs_ok(_cfgs(8192, True))
    tpu7x.setenv(ENV, "1")
    assert G._row_scaled_lhs_ok(_cfgs(8192, True))
    # Decode-sized calls (fp8 rhs feed buckets) are not covered.
    assert not G._row_scaled_lhs_ok(_cfgs(2048, True))
    # A bucket on the fp8 rhs feed (<= 48 rows) is not W8A8 either.
    tpu7x.setenv(G._PREFILL_TILES_ENV, "256:32/128/256")
    G._tile_env.cache_clear()
    G._e4m3_lhs_tile_env.cache_clear()
    assert not G._row_scaled_lhs_ok(_cfgs(8192, True))


def test_validate_inputs_pairs_e4m3_with_scale(tpu7x):
    sds = jax.ShapeDtypeStruct
    args = (
        sds((LOCAL, 256, 256), F4),
        sds((LOCAL, 2, 1, 256), jnp.float32),
        None,
        sds((LOCAL,), jnp.int32),
        sds((1,), jnp.int32),
    )
    with pytest.raises(AssertionError):
        G.validate_inputs(
            sds((64, 256), jnp.bfloat16), *args, lhs_row_scale=sds((64, 1), jnp.float32)
        )
    with pytest.raises(AssertionError):
        G.validate_inputs(
            sds((64, 256), F8), *args, lhs_row_scale=sds((64,), jnp.float32)
        )
    with pytest.raises(AssertionError):
        G.validate_inputs(
            sds((64, 256), F8), *args, lhs_row_scale=sds((64, 2), jnp.float32)
        )
    dims = G.validate_inputs(
        sds((64, 256), F8), *args, lhs_row_scale=sds((64, 1), jnp.float32)
    )
    assert dims.size_lhs_sublane == 32
    # Lane-broadcast scales from the SparseCore gather.
    G.validate_inputs(
        sds((64, 256), F8), *args, lhs_row_scale=sds((64, 128), jnp.float32)
    )


# --- lowering (tpu7x, no device) ------------------------------------------


def _lowered(size_m, prequant, monkeypatch, w8a8=True, scale_width=1):
    from jax._src.interpreters import mlir
    from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh
    from jaxlib.mlir import ir
    from jaxlib.mosaic.python import tpu as tpu_dialect

    for name in (
        ENV,
        G._PREFILL_TILES_ENV,
        G._E4M3_LHS_TILES_ENV,
        G._DECODE_W13_ENV,
        G._K1_BODY_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    if w8a8:
        monkeypatch.setenv(ENV, "1")
    G._tile_env.cache_clear()
    G._e4m3_lhs_tile_env.cache_clear()
    G._k1_body_env.cache_clear()
    k, n, e = 1024, 1024, 4
    args = [
        jax.ShapeDtypeStruct((size_m, k), F8 if prequant else jnp.bfloat16),
        jax.ShapeDtypeStruct((e, k, n), F4),
        jax.ShapeDtypeStruct((e,), jnp.int32),
        jax.ShapeDtypeStruct((e, k // 128, 1, n), jnp.float32),
    ]
    if prequant:
        args.append(jax.ShapeDtypeStruct((size_m, scale_width), jnp.float32))

    def f(lhs, w, gs, s, rs=None):
        return G.gmm_v2(
            lhs,
            w,
            gs,
            rhs_scale=s,
            fuse_act="swigluoai",
            zero_initialize=False,
            maybe_quantize_lhs=False,
            lhs_row_scale=rs,
        )

    jax.clear_caches()
    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        txt = jax.jit(f).trace(*args).lower(lowering_platforms=("tpu",)).as_text()
    names = re.findall(r"gmm_v2-g_[A-Za-z0-9_\-]+", txt)
    body = re.search(r"\\22body\\22: \\22([A-Za-z0-9+/=]+)\\22", txt).group(1)
    with mlir.make_ir_context() as ctx:
        tpu_dialect.register_dialect(ctx)
        ctx.allow_unregistered_dialects = True
        mod = ir.Module.parse(base64.b64decode(body))
        return names, mod.operation.get_asm(enable_debug_info=False)


def test_lowering_tpu7x_prequant(monkeypatch):
    pytest.importorskip("jaxlib.mlir")
    names_q, body_q = _lowered(4096, True, monkeypatch)
    names_b, body_b = _lowered(4096, False, monkeypatch)
    assert names_q and all(nm.endswith("-lhs_e4m3") for nm in names_q)
    assert not any(nm.endswith("-lhs_e4m3") for nm in names_b)
    f8 = r"vector<[0-9x]+xf8E4M3FN>"
    fp8_mm = re.compile(rf"tpu\.matmul.*\({f8}, {f8}")
    assert fp8_mm.search(body_q) and fp8_mm.search(body_b)
    # The kernel reads the e4m3 rows from memory (no bf16 lhs loads).
    assert re.search(r"memref<[0-9x]+xf8E4M3FN", body_q)
    # The served call's per-row amax (max over |lhs|) is gone: fewer
    # multi_reductions than the served kernel.
    red = r"kind = #vector\.kind<maximumf>, reduction_dims = array<i64: 1>"
    assert len(re.findall(red, body_q)) < len(re.findall(red, body_b))


def test_lowering_prequant_falls_back_without_w8a8(monkeypatch):
    pytest.importorskip("jaxlib.mlir")
    names, body = _lowered(4096, True, monkeypatch, w8a8=False)
    # Dequantized in the wrapper: the plain bf16 call.
    assert names and not any(nm.endswith("-lhs_e4m3") for nm in names)
    names_b, body_b = _lowered(4096, False, monkeypatch, w8a8=False)
    assert body == body_b


@pytest.mark.parametrize("m,k,n", [(64, 256, 256)])
def test_prequant_body_lane_broadcast_scale(m, k, n):
    # [m, 128] lane-broadcast scales (column 0) give the [m, 1] result.
    k1, k2 = jax.random.split(jax.random.key(m))
    x8, rs = _e4m3_rows(k1, m, k)
    wq, scale = _fp4_weights(k2, k, n)
    sub = 32
    call = pl.pallas_call(
        lambda *r: _body(*r, qbs=128, mxu=256, sub=sub, prequant=True),
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
        interpret=True,
    )
    a = call(x8.reshape(m // sub, sub, k), wq, scale, rs.reshape(m // sub, sub, 1))
    wide = jnp.broadcast_to(rs, (m, 128)).reshape(m // sub, sub, 128)
    b = call(x8.reshape(m // sub, sub, k), wq, scale, wide)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    np.testing.assert_array_equal(
        np.asarray(G.dequantize_rows_fp8(x8, rs)),
        np.asarray(G.dequantize_rows_fp8(x8, jnp.broadcast_to(rs, (m, 128)))),
    )


def test_lowering_tpu7x_prequant_lane_broadcast_scale(monkeypatch):
    pytest.importorskip("jaxlib.mlir")
    names_1, body_1 = _lowered(4096, True, monkeypatch)
    names_w, body_w = _lowered(4096, True, monkeypatch, scale_width=128)
    assert names_w and all(nm.endswith("-lhs_e4m3") for nm in names_w)
    # Same kernel apart from the scale block's lane width.
    assert re.search(r"memref<[0-9x]+x128xf32", body_w)
    f8 = r"vector<[0-9x]+xf8E4M3FN>"
    assert re.search(rf"tpu\.matmul.*\({f8}, {f8}", body_w)
