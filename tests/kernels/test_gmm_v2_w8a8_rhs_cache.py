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
"""TPU_GMM_V2_W8A8_RHS_CACHE: gmm_v2 W8A8 prefill calls reuse the requantized
rhs tile across grid steps of one group. CPU: selection, the chunked requant
equals the whole-tile requant, and a deviceless tpu7x compile. Bitwise
equality of the whole kernel is checked on TPU (the interpret mode cannot run
gmm_v2's reshaped-ref DMAs)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.megablox import gmm_v2 as G

F4 = jnp.float4_e2m1fn


def _tpu7x_info():
    from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        return pltpu.get_tpu_info()


@pytest.fixture
def tpu7x(monkeypatch):
    from jax._src import tpu_info

    try:
        info = _tpu7x_info()
    except Exception as e:  # noqa: BLE001 - no tpu7x description in this jax
        pytest.skip(f"no tpu7x info: {e}")
    # The kernel and the interpret-mode pipeline both ask for the chip.
    monkeypatch.setattr(G.pltpu, "get_tpu_info", lambda: info)
    monkeypatch.setattr(tpu_info, "get_tpu_info", lambda *a, **k: info)
    monkeypatch.setattr(envs, "TPU_GMM_FP8_W8A8", True)
    monkeypatch.setenv(G._PREFILL_TILES_ENV, "128:64/128")
    for name in (G._DECODE_W13_ENV, G._K1_BODY_ENV):
        monkeypatch.delenv(name, raising=False)
    G._tile_env.cache_clear()
    G._k1_body_env.cache_clear()
    yield monkeypatch
    G._tile_env.cache_clear()
    G._k1_body_env.cache_clear()


def _fp4(key, e, k, n, qbs=128):
    w = jax.random.normal(key, (e, k, n), jnp.float32)
    wb = w.reshape(e, k // qbs, qbs, n)
    s = jnp.max(jnp.abs(wb), axis=2, keepdims=True) / float(jnp.finfo(F4).max)
    wq = (wb / s).astype(F4).reshape(e, k, n)
    return wq, s.reshape(e, k // qbs, 1, n).astype(jnp.float32)


def _compile(act, m=4096, k=1024, n=1024, e=8):
    """Deviceless tpu7x compile of one gmm_v2 call (full Mosaic, VMEM checked)."""
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    mesh = Mesh(np.array(topo.devices[:1]), ("x",))
    sh = NamedSharding(mesh, P())
    args = (
        jax.ShapeDtypeStruct((m, k), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((e, k, n), F4, sharding=sh),
        jax.ShapeDtypeStruct((e,), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((e, k // 128, 1, n), jnp.float32, sharding=sh),
    )

    def f(lhs, w, gs, s):
        return G.gmm_v2(
            lhs, w, gs, rhs_scale=s, rhs_quant_dtype=F4, fuse_act=act,
            maybe_quantize_lhs=False, preferred_element_type=jnp.bfloat16,
        )

    jax.clear_caches()
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        return jax.jit(f).lower(*args).compile()


@pytest.mark.parametrize("act", [None, "swigluoai"])
def test_rhs_cache_compiles_tpu7x(act, monkeypatch):
    """The cached kernel lowers and fits VMEM. Bitwise equality vs the
    uncached kernel is checked on TPU (p_moe_gmm_bench SHA rows)."""
    try:
        from jax.experimental import topologies

        topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # noqa: BLE001 - no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    monkeypatch.setattr(envs, "TPU_GMM_FP8_W8A8", True)
    monkeypatch.setattr(envs, "TPU_GMM_V2_W8A8_RHS_CACHE", True)
    monkeypatch.setenv(G._PREFILL_TILES_ENV, "320:128/256/320")
    G._tile_env.cache_clear()
    try:
        _compile(act)
    finally:
        G._tile_env.cache_clear()


def test_rhs_cache_selection(tpu7x):
    """Off by default; decode-sized calls (no W8A8 bucket) never take it."""
    k, n, e = 256, 512, 8
    w, s = _fp4(jax.random.key(1), e, k, n)

    def cfg(size_m):
        lhs = jax.ShapeDtypeStruct((size_m, k), jnp.bfloat16)
        return G.make_gmm_configs(
            lhs, w, s, None, jax.ShapeDtypeStruct((e,), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32), tile_info=G.calculate_tiling,
            vmem_limit_bytes=int(64 * 1024 * 1024 * 0.9), out_dtype=None,
            acc_dtype=None, maybe_quantize_lhs=False, zero_initialize=False,
            rhs_quant_dtype=F4,
        )

    tpu7x.setattr(envs, "TPU_GMM_V2_W8A8_RHS_CACHE", False)
    assert not G.w8a8_rhs_cache(cfg(4096))
    tpu7x.setattr(envs, "TPU_GMM_V2_W8A8_RHS_CACHE", True)
    assert G.w8a8_rhs_cache(cfg(4096))
    assert not G.w8a8_rhs_cache(cfg(512))


def test_chunked_requant_equals_whole_tile():
    """_requantize's per-lane-chunk requant (fused: gate chunk ++ up chunk)
    equals requantizing the interleaved tile at once."""
    k, n, lanes = 512, 1024, 128
    wg, sg = _fp4(jax.random.key(3), 1, k, n)
    wu, su = _fp4(jax.random.key(4), 1, k, n)
    wg, sg, wu, su = wg[0], sg[0], wu[0], su[0]

    def inter(a, b):
        parts = []
        for c in range(a.shape[-1] // lanes):
            sl = slice(c * lanes, (c + 1) * lanes)
            parts += [a[..., sl], b[..., sl]]
        return jnp.concatenate(parts, axis=-1)

    w8, cs = G.requantize_fp8_colscale(inter(wg, wu), inter(sg, su), 128, jnp.bfloat16)
    c8, cscale = [], []
    for c in range(n // lanes):
        sl = slice(c * lanes, (c + 1) * lanes)
        a8, a_s = G.requantize_fp8_colscale(
            jnp.concatenate([wg[:, sl], wu[:, sl]], -1),
            jnp.concatenate([sg[:, :, sl], su[:, :, sl]], -1),
            128,
            jnp.bfloat16,
        )
        c8.append(a8)
        cscale.append(a_s)
    np.testing.assert_array_equal(
        np.asarray(jnp.concatenate(c8, -1).view(jnp.uint8)),
        np.asarray(w8.view(jnp.uint8)),
    )
    np.testing.assert_array_equal(
        np.asarray(jnp.concatenate(cscale, -1)), np.asarray(cs)
    )
