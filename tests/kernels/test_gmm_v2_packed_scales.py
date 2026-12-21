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
"""gmm_v2 fp8 x fp8 tiles on bf16-pair block scales (MOE_REQUANTIZE_SCALE_DTYPE=
bfloat16) kept packed: the tile's widened scales equal its f32 columns (fused
gate/up and both halves of an unfused call), only all-W8A8 prefill calls keep
them packed, and the call lowers for tpu7x without a separate unpack kernel."""

import re
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from vllm_torchtpu.kernels.megablox import gmm_v2 as G
from vllm_torchtpu.kernels.megablox import scale_pairs

ENV = "TPU_GMM_FP8_W8A8"
F4 = jnp.float4_e2m1fn
H, FE, LOCAL = 6144, 3072, 18
VMEM = int(64 * 1024 * 1024 * 0.9)


def _bf16_scales(key, nb, n):
    s = jax.random.uniform(key, (LOCAL, nb, 1, n), jnp.float32, 1e-3, 1e-2)
    return s.astype(jnp.bfloat16).astype(jnp.float32)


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
            get_sublane_tiling=lambda dtype: (
                32 if jnp.dtype(dtype).itemsize == 1 else 16
            ),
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
    yield monkeypatch
    G._tile_env.cache_clear()


def _cfg(fuse_act, size_n, tile_n):
    return SimpleNamespace(
        fuse_act=fuse_act,
        dims=SimpleNamespace(size_n=size_n),
        tiles=SimpleNamespace(tile_n=tile_n),
        rhs_cfgs=SimpleNamespace(scale_packed=True),
    )


@pytest.mark.parametrize("tile_n,size_n", [(256, 1024), (512, 1024), (128, 512)])
def test_unfused_tiles_widen_to_their_columns(tile_n, size_n):
    """Tile n_id of an unfused call reads words n_id mod (N/2 / tile_n) and their
    low (n_id < half) or high half: the f32 columns [n_id tile_n, +tile_n)."""
    nb = 3
    s = _bf16_scales(jax.random.key(0), nb, size_n)[0]
    packed = scale_pairs.pack(s)
    cfg = _cfg(None, size_n, tile_n)
    half_tiles = G._packed_half_tiles(cfg)

    def kernel(w_ref, o_ref):
        o_ref[...] = G._w8a8_block_scale(
            G.WeightsRef(weight=None, scale=w_ref, bias=None), cfg
        )

    num_n = size_n // tile_n
    out = pl.pallas_call(
        kernel,
        grid=(num_n,),
        in_specs=[pl.BlockSpec((nb, 1, tile_n), lambda n: (0, 0, n % half_tiles))],
        out_specs=pl.BlockSpec((nb, 1, tile_n), lambda n: (0, 0, n)),
        out_shape=jax.ShapeDtypeStruct((nb, 1, size_n), jnp.float32),
        interpret=True,
    )(packed)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(s))


def test_fused_gate_up_widen_to_interleaved_columns(tpu7x):
    """A fused gate/up tile shares its words (gate low, up high) and widens to
    the interleave_lane layout of the f32 gate and up columns."""
    nb, out_n, tile_n = 2, 512, 256
    s = _bf16_scales(jax.random.key(1), nb, 2 * out_n)[0]
    packed = scale_pairs.pack(s)
    cfg = _cfg("swigluoai", 2 * out_n, tile_n)

    def kernel(w_ref, o_ref):
        ref = G.WeightsRef(weight=None, scale=w_ref, bias=None)
        o_ref[...] = G._w8a8_block_scale(G.FusedWeightsRef(gate=ref, up=ref), cfg)

    out = pl.pallas_call(
        kernel,
        grid=(out_n // tile_n,),
        in_specs=[pl.BlockSpec((nb, 1, tile_n), lambda n: (0, 0, n))],
        out_specs=pl.BlockSpec((nb, 1, 2 * tile_n), lambda n: (0, 0, n)),
        out_shape=jax.ShapeDtypeStruct((nb, 1, 2 * out_n), jnp.float32),
        interpret=True,
    )(packed)
    gate, up = np.asarray(s[..., :out_n]), np.asarray(s[..., out_n:])
    for t in range(out_n // tile_n):
        cols = slice(t * tile_n, (t + 1) * tile_n)
        want = G.interleave_lane(
            jnp.asarray(gate[..., cols]), jnp.asarray(up[..., cols])
        )
        np.testing.assert_array_equal(
            np.asarray(out)[..., 2 * t * tile_n : 2 * (t + 1) * tile_n],
            np.asarray(want),
        )


def test_wrong_half_is_caught():
    """Fault check: reading the other half of the words gives other scales."""
    s = _bf16_scales(jax.random.key(2), 2, 512)[0]
    packed = scale_pairs.pack(s)
    lo = scale_pairs.unpack_half(packed, high=False)
    hi = scale_pairs.unpack_half(packed, high=True)
    np.testing.assert_array_equal(np.asarray(lo), np.asarray(s[..., :256]))
    assert not np.array_equal(np.asarray(hi), np.asarray(s[..., :256]))


def _cfgs(size_m, gate_up, packed=True):
    k, n = (H, 2 * FE) if gate_up else (FE, H)
    sds = jax.ShapeDtypeStruct
    scale = (
        sds((LOCAL, k // 128, 1, n // 2), jnp.int32)
        if packed
        else sds((LOCAL, k // 128, 1, n), jnp.float32)
    )
    return G.make_gmm_configs(
        sds((size_m, k), jnp.bfloat16),
        sds((LOCAL, k, n), F4),
        scale,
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
    )


@pytest.mark.parametrize("gate_up", [True, False])
@pytest.mark.parametrize(
    "tiles", ["384:128/192/256/320/384:1536/3072@65536", "256:128/192/256", None]
)
def test_prefill_w8a8_keeps_pairs(tpu7x, gate_up, tiles):
    tpu7x.setenv(ENV, "1")
    if tiles:
        tpu7x.setenv(G._PREFILL_TILES_ENV, tiles)
    cfgs = _cfgs(32768, gate_up)
    assert cfgs.rhs_cfgs.scale_packed
    # An unfused tile must lie in one half of the words (tile_n <= N / 2).
    halves = gate_up or cfgs.tiles.tile_n <= H // 2
    assert G._packed_scale_ok(cfgs) == halves
    if not halves:
        return
    assert G.get_metadata(cfgs)["rhs_cfgs.scale_packed"] == 1
    # f32 scales: no key, so their custom call is unchanged.
    assert "rhs_cfgs.scale_packed" not in G.get_metadata(
        _cfgs(32768, gate_up, packed=False)
    )


@pytest.mark.parametrize("gate_up", [True, False])
def test_other_calls_widen_up_front(tpu7x, gate_up):
    # Decode sizes keep the fp8 rhs feed on some buckets; W8A8 off: bf16 bodies.
    tpu7x.setenv(ENV, "1")
    assert not G._packed_scale_ok(_cfgs(512, gate_up))
    tpu7x.delenv(ENV)
    assert not G._packed_scale_ok(_cfgs(32768, gate_up))


@pytest.mark.parametrize("fuse_act", ["swigluoai", None])
def test_lowering_tpu7x_packed_scales(monkeypatch, fuse_act):
    """The prefill call takes the int32 words into the kernel (no unpack
    kernel); f32 scales keep their call unchanged."""
    pytest.importorskip("jaxlib.mlir")
    from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

    for name in (
        ENV,
        G._PREFILL_TILES_ENV,
        G._E4M3_LHS_TILES_ENV,
        G._DECODE_W13_ENV,
        G._K1_BODY_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(ENV, "1")
    # tile_n 256: an unfused tile within one half of the 1024 columns.
    monkeypatch.setenv(G._PREFILL_TILES_ENV, "256:128/192/256:256/256")
    G._tile_env.cache_clear()
    size_m, k, n, e = 4096, 1024, 1024, 4

    def f(lhs, w, gs, s):
        return G.gmm_v2(
            lhs,
            w,
            gs,
            rhs_scale=s,
            fuse_act=fuse_act,
            zero_initialize=False,
            maybe_quantize_lhs=False,
        )

    def lower(scale):
        args = [
            jax.ShapeDtypeStruct((size_m, k), jnp.bfloat16),
            jax.ShapeDtypeStruct((e, k, n), F4),
            jax.ShapeDtypeStruct((e,), jnp.int32),
            scale,
        ]
        jax.clear_caches()
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with use_abstract_mesh(mesh):
            return jax.jit(f).trace(*args).lower(lowering_platforms=("tpu",)).as_text()

    packed = lower(jax.ShapeDtypeStruct((e, k // 128, 1, n // 2), jnp.int32))
    f32 = lower(jax.ShapeDtypeStruct((e, k // 128, 1, n), jnp.float32))
    assert re.search(r"gmm_v2-g_", packed) and "unpack_bf16_scale_pairs" not in packed
    assert "scale_packed" in packed and "scale_packed" not in f32
    G._tile_env.cache_clear()


def test_lowering_tpu7x_packed_scale_stack(monkeypatch):
    """MKB layer stacks: a packed [L, G, B, 1, N/2] scale stack is read at the
    layer row inside the kernel (no unpack_bf16_scale_pairs_stk), with an e4m3
    lhs too (TPU_MOE_SP_E4M3_LHS rows on stacked experts)."""
    pytest.importorskip("jaxlib.mlir")
    from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

    for name in (
        ENV,
        G._PREFILL_TILES_ENV,
        G._E4M3_LHS_TILES_ENV,
        G._DECODE_W13_ENV,
        G._K1_BODY_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(ENV, "1")
    G._tile_env.cache_clear()
    G._e4m3_lhs_tile_env.cache_clear()
    size_m, k, n, e, layers = 4096, 1024, 1024, 4, 3

    def f(lhs, w, gs, s, layer, rs=None):
        return G.gmm_v2(
            lhs,
            w,
            gs,
            rhs_scale=s,
            fuse_act="swigluoai",
            zero_initialize=False,
            maybe_quantize_lhs=False,
            layer=layer,
            lhs_row_scale=rs,
        )

    def lower(prequant):
        args = [
            jax.ShapeDtypeStruct(
                (size_m, k), jnp.float8_e4m3fn if prequant else jnp.bfloat16
            ),
            jax.ShapeDtypeStruct((layers, e, k, n), F4),
            jax.ShapeDtypeStruct((e,), jnp.int32),
            jax.ShapeDtypeStruct((layers, e, k // 128, 1, n // 2), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
        ]
        if prequant:
            args.append(jax.ShapeDtypeStruct((size_m, 128), jnp.float32))
        jax.clear_caches()
        dev = AbstractDevice("TPU7x", 1, "tpu")
        with use_abstract_mesh(AbstractMesh((), (), (), abstract_device=dev)):
            return jax.jit(f).trace(*args).lower(lowering_platforms=("tpu",)).as_text()

    for prequant in (False, True):
        txt = lower(prequant)
        names = re.findall(r"gmm_v2-g_[A-Za-z0-9_\-]+", txt)
        assert names and "unpack_bf16_scale_pairs" not in txt, prequant
        assert "scale_packed" in txt
        assert all(nm.endswith("-lhs_e4m3") == prequant for nm in names)
    G._tile_env.cache_clear()
    G._e4m3_lhs_tile_env.cache_clear()


def test_requantize_dense_scales_match_padded():
    """The [blocks, tile_n] scale layout of fp8 x fp8 tiles requantizes to the
    same e4m3 tile and column scales as [blocks, 1, tile_n]."""
    w = jax.random.normal(jax.random.key(3), (512, 256), jnp.float32).astype(F4)
    s = _bf16_scales(jax.random.key(4), 4, 256)[0]  # [4, 1, 256]
    w8a, csa = G.requantize_fp8_colscale(w, s, 128, jnp.bfloat16)
    w8b, csb = G.requantize_fp8_colscale(w, s[:, 0, :], 128, jnp.bfloat16)
    assert csa.shape == csb.shape == (1, 256)
    np.testing.assert_array_equal(
        np.asarray(w8a, np.float32), np.asarray(w8b, np.float32)
    )
    np.testing.assert_array_equal(np.asarray(csa), np.asarray(csb))


@pytest.mark.parametrize("packed", [True, False])
def test_dense_scale_rows_widen_in_kernel(packed):
    """The squeezed [blocks, tile_n] scale block (fp8-x-fp8-only calls) widens
    to the same f32 rows as the f32 columns, in an interpret kernel."""
    nb, size_n, tile_n = 3, 1024, 256
    s = _bf16_scales(jax.random.key(5), nb, size_n)[0]  # [nb, 1, N]
    src = scale_pairs.pack(s) if packed else s
    cfg = SimpleNamespace(
        fuse_act=None,
        dims=SimpleNamespace(size_n=size_n),
        tiles=SimpleNamespace(tile_n=tile_n),
        rhs_cfgs=SimpleNamespace(scale_packed=packed),
    )
    half_tiles = size_n // 2 // tile_n

    def kernel(w_ref, o_ref):
        ref = G.WeightsRef(weight=None, scale=w_ref, bias=None)
        o_ref[...] = G._w8a8_block_scale(ref, cfg)

    out = pl.pallas_call(
        kernel,
        grid=(size_n // tile_n,),
        in_specs=[
            pl.BlockSpec(
                (nb, None, tile_n),
                lambda n: (0, 0, n % half_tiles if packed else n),
            )
        ],
        out_specs=pl.BlockSpec((nb, tile_n), lambda n: (0, n)),
        out_shape=jax.ShapeDtypeStruct((nb, size_n), jnp.float32),
        interpret=True,
    )(src)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(s[:, 0, :]))


@pytest.mark.parametrize("size_m,dense", [(32768, True), (512, False)])
def test_dense_scale_block_spec_iff_w8a8_only(tpu7x, size_m, dense):
    tpu7x.setenv(ENV, "1")
    cfgs = _cfgs(size_m, gate_up=True, packed=False)
    assert G._w8a8_only(cfgs) == dense
    meta = G.MetadataRef(gm_id_to_group_id=None, gm_id_to_m_offset=None)
    (_, rhs_spec), _ = G.generate_block_specs(meta, cfgs)
    assert (rhs_spec.scale.block_shape[2] is None) == dense
