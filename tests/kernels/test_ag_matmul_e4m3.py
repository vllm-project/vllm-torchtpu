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
"""kernels/collectives/ag_matmul_e4m3.py on 8 CPU devices: the fused call in
interpret mode against the XLA all-gather + dot (every row block in place,
any mesh order), and a deviceless tpu7x 2x2x1 compile."""

import dataclasses
import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import ag_matmul_e4m3 as agm  # noqa: E402


@dataclasses.dataclass(frozen=True)
class _Dev:
    id: int
    coords: tuple
    core_on_chip: int


def _devices(order=tuple(range(8))):
    """tpu7x id layout (id = 2 * chip + core, chips x-major), in mesh order."""
    return [_Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in order]


@pytest.fixture
def tpu7x(monkeypatch):
    # Mosaic tiling queries the TPU generation even in interpret mode.
    from jax._src import tpu_info

    monkeypatch.setattr(tpu_info, "get_device_kind", lambda: "TPU7x")
    monkeypatch.setattr(tpu_info, "get_num_device_cores", lambda: 1)


def _inputs(r, k, n, seed=0):
    """Per-rank e4m3 rows [8 r, k] (rank-major) with distinct per-row scales,
    every rank's scales [8 r, 1] (replicated), e4m3 weight blocks [8 k, n]
    (rank-major) and per-channel scales [8 n]."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((8 * r, k)) * 64
    q = jnp.asarray(np.clip(x, -448, 448), jnp.float8_e4m3fn)
    scale = jnp.asarray(np.exp(rng.standard_normal((8 * r, 1))) / 448, jnp.float32)
    w = jnp.asarray(np.clip(rng.standard_normal((8 * k, n)) * 32, -448, 448),
                    jnp.float8_e4m3fn)
    ws = jnp.asarray(np.exp2(rng.integers(-12, -6, (8 * n,))), jnp.float32)
    return q, scale, w, ws


def _run(body, args, order=tuple(range(8))):
    if len(jax.devices()) < 8:
        pytest.skip("needs 8 devices (XLA_FLAGS host device count)")
    mesh = Mesh(np.array([jax.devices()[i] for i in order]), ("x",))
    f = jax.jit(jax.shard_map(body, mesh=mesh,
                              in_specs=(P("x"), P(), P("x"), P("x"), P("x")),
                              out_specs=P("x"), check_vma=False))
    rank = jnp.arange(8, dtype=jnp.int32).reshape(8, 1)
    return np.asarray(f(*args, rank).astype(jnp.float32))


def _ref(q, s, w, ws, rank):
    # Every rank's [8 r, n] output, stacked rank-major by out_specs.
    return agm.ag_matmul_ref(q, s, w, ws, "x")


def _fused(tab, pieces=1, window=0):
    def body(q, s, w, ws, rank):
        return agm.ag_matmul(q, s, w, ws, rank[0], tab, interpret=pltpu.InterpretParams(),
                             pieces=pieces, window=window)

    return body


@pytest.mark.parametrize("r,k,n,pieces,window", [
    (128, 256, 256, 1, 0), (256, 512, 384, 1, 0), (64, 128, 128, 1, 0),
    # Row pieces in flight: all at once, a window of 2, strictly one.
    (256, 256, 256, 4, 0), (256, 256, 256, 4, 2), (256, 256, 256, 2, 1),
])
def test_fused_interpret_matches_xla(tpu7x, r, k, n, pieces, window):
    q, s, w, ws = _inputs(r, k, n, seed=r + k + n)
    ref = _run(_ref, (q, s, w, ws))
    got = _run(_fused(agm.layout_table(_devices()), pieces, window), (q, s, w, ws))
    assert got.shape == (8 * 8 * r, n)
    # bf16 output of the same f32 products; only the K accumulation order
    # can differ: at most 1 bf16 ulp per element.
    # (atol: a near-zero sum can differ by more than 1 ulp of itself.)
    np.testing.assert_allclose(got, ref, rtol=2 ** -7, atol=1e-6 * np.abs(ref).max())
    # Every row block is in place (a misplaced block would differ by O(1)).
    blk = got.reshape(8, 8, r, n)
    want = ref.reshape(8, 8, r, n)
    for dev in range(8):
        for b in range(8):
            rel = np.linalg.norm(blk[dev, b] - want[dev, b]) / np.linalg.norm(want[dev, b])
            assert rel < 1e-2, (dev, b, rel)


def test_fused_interpret_any_mesh_order(tpu7x):
    """The table describes the mesh order: a shuffled device order still
    gives row block j the rows of mesh index j."""
    order = (5, 2, 7, 0, 3, 6, 1, 4)
    q, s, w, ws = _inputs(64, 128, 128, seed=7)
    ref = _run(_ref, (q, s, w, ws), order)
    got = _run(_fused(agm.layout_table(_devices(order))), (q, s, w, ws), order)
    np.testing.assert_allclose(got, ref, rtol=2 ** -7, atol=0)


def test_gathered_rows_returned(tpu7x):
    """``gathered`` also returns the all-gathered e4m3 rows, bit for bit."""
    q, s, w, ws = _inputs(128, 256, 256, seed=3)
    tab = agm.layout_table(_devices())

    def body(q, s, w, ws, rank):
        return agm.ag_matmul(q, s, w, ws, rank[0], tab, interpret=pltpu.InterpretParams(),
                             pieces=2, window=2, gathered=True)[1].astype(jnp.float32)

    got = _run(body, (q, s, w, ws))
    want = np.tile(np.asarray(q.astype(jnp.float32)), (8, 1))
    np.testing.assert_array_equal(got, want)


def test_pieces_for():
    assert agm.pieces_for(1024, 0) == 4  # auto: 128-row pieces
    assert agm.pieces_for(512, 0) == 2
    assert agm.pieces_for(128, 0) == 1
    assert agm.pieces_for(1024, 4) == 4
    assert agm.pieces_for(128, 4) == 2  # 64-row halves: whole 32-row tiles
    assert agm.pieces_for(64, 4) == 1


def test_applies():
    assert agm.applies(1024, 6144, 1280)
    assert not agm.applies(1000, 6144, 1280)
    assert not agm.applies(1024, 6144, 1000)


@pytest.mark.parametrize("r,n,pieces,window", [(1024, 1280, 1, 0), (512, 1280, 1, 0),
                                                (1024, 1280, 4, 2), (1024, 768, 2, 0)])
def test_compiles_for_tpu7x(r, n, pieces, window):
    """Mosaic lowers the fused call for 8 TensorCores (deviceless tpu7x
    2x2x1, hidden 6144, the qkv block width)."""
    from jax.experimental import topologies
    from jax.sharding import NamedSharding

    try:
        topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    devs = topo.devices
    tab = agm.layout_table(devs)
    mesh = Mesh(np.array(devs), ("x",))
    f = jax.jit(jax.shard_map(
        lambda q, s, w, ws, rk: agm.ag_matmul(q, s, w, ws, rk[0], tab, pieces=pieces,
                                               window=window), mesh=mesh,
        in_specs=(P("x"), P(), P("x"), P("x"), P("x")), out_specs=P("x"),
        check_vma=False))
    sh = NamedSharding(mesh, P("x"))
    rep = NamedSharding(mesh, P())
    k = 6144
    args = (jax.ShapeDtypeStruct((8 * r, k), jnp.float8_e4m3fn, sharding=sh),
            jax.ShapeDtypeStruct((8 * r, 1), jnp.float32, sharding=rep),
            jax.ShapeDtypeStruct((8 * k, n), jnp.float8_e4m3fn, sharding=sh),
            jax.ShapeDtypeStruct((8 * n,), jnp.float32, sharding=sh),
            jax.ShapeDtypeStruct((8, 1), jnp.int32, sharding=sh))
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        f.lower(*args).compile()


@pytest.mark.parametrize("r,k,n,e,pieces", [(128, 256, 256, 128, 1), (256, 256, 128, 128, 4)])
def test_fused_router_outputs(tpu7x, r, k, n, e, pieces):
    """router_w: the dequantized rows are bitwise bf16(f32(xg) * scale) and
    the logits match the XLA dot of those rows (f32 accumulation order only);
    out is unchanged."""
    if len(jax.devices()) < 8:
        pytest.skip("needs 8 devices (XLA_FLAGS host device count)")
    q, s, w, ws = _inputs(r, k, n, seed=7 + r)
    rng = np.random.default_rng(3)
    wr = jnp.asarray(rng.standard_normal((k, e)) * 0.05, jnp.bfloat16)
    tab = agm.layout_table(_devices())
    mesh = Mesh(np.array(jax.devices()[:8]), ("x",))

    def fused(q, s, w, ws, rank):
        return agm.ag_matmul(q, s, w, ws, rank[0], tab, interpret=pltpu.InterpretParams(),
                             pieces=pieces, router_w=wr)

    def ref(q, s, w, ws, rank):
        out = agm.ag_matmul_ref(q, s, w, ws, "x")
        xg = jax.lax.all_gather(q, "x", tiled=True)
        xb = (xg.astype(jnp.float32) * s).astype(jnp.bfloat16)
        return out, xg, xb, jnp.dot(xb, wr, preferred_element_type=jnp.float32)

    spec = (P("x"), P(), P("x"), P("x"), P("x"))
    rank = jnp.arange(8, dtype=jnp.int32).reshape(8, 1)
    got = jax.jit(jax.shard_map(fused, mesh=mesh, in_specs=spec, out_specs=P("x"),
                                check_vma=False))(q, s, w, ws, rank)
    want = jax.jit(jax.shard_map(ref, mesh=mesh, in_specs=spec, out_specs=P("x"),
                                 check_vma=False))(q, s, w, ws, rank)
    g = [np.asarray(x.astype(jnp.float32)) for x in got]
    t = [np.asarray(x.astype(jnp.float32)) for x in want]
    np.testing.assert_allclose(g[0], t[0], rtol=2 ** -7, atol=1e-6 * np.abs(t[0]).max())
    np.testing.assert_array_equal(g[1], t[1])  # gathered e4m3 rows
    np.testing.assert_array_equal(g[2], t[2])  # dequantized rows: bitwise
    np.testing.assert_allclose(g[3], t[3], rtol=1e-5, atol=1e-5 * np.abs(t[3]).max())
