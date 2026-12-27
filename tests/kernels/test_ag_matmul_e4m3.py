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


_ORDER = tuple(range(8))


def _devices(order=_ORDER):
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
    w = jnp.asarray(
        np.clip(rng.standard_normal((8 * k, n)) * 32, -448, 448), jnp.float8_e4m3fn
    )
    ws = jnp.asarray(np.exp2(rng.integers(-12, -6, (8 * n,))), jnp.float32)
    return q, scale, w, ws


def _run(body, args, order=_ORDER):
    if len(jax.devices()) < 8:
        pytest.skip("needs 8 devices (XLA_FLAGS host device count)")
    mesh = Mesh(np.array([jax.devices()[i] for i in order]), ("x",))
    f = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("x"), P(), P("x"), P("x"), P("x")),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    rank = jnp.arange(8, dtype=jnp.int32).reshape(8, 1)
    return np.asarray(f(*args, rank).astype(jnp.float32))


def _ref(q, s, w, ws, rank):
    # Every rank's [8 r, n] output, stacked rank-major by out_specs.
    return agm.ag_matmul_ref(q, s, w, ws, "x")


def _fused(tab):
    def body(q, s, w, ws, rank):
        return agm.ag_matmul(
            q, s, w, ws, rank[0], tab, interpret=pltpu.InterpretParams()
        )

    return body


@pytest.mark.parametrize(
    "r,k,n",
    [
        (128, 256, 256),
        (256, 512, 384),
        (64, 128, 128),
        (384, 128, 256),
        (1024, 128, 256),
    ],
)
def test_fused_interpret_matches_xla(tpu7x, r, k, n):
    q, s, w, ws = _inputs(r, k, n, seed=r + k + n)
    ref = _run(_ref, (q, s, w, ws))
    got = _run(_fused(agm.layout_table(_devices())), (q, s, w, ws))
    assert got.shape == (8 * 8 * r, n)
    # bf16 output of the same f32 products; only the K accumulation order
    # can differ (CPU dots of other row counts): ~1 bf16 ulp per element,
    # more only where the sum cancels to near zero.
    np.testing.assert_allclose(got, ref, rtol=2**-7, atol=1e-5 * np.abs(ref).max())
    # Every row block is in place (a misplaced block would differ by O(1)).
    blk = got.reshape(8, 8, r, n)
    want = ref.reshape(8, 8, r, n)
    for dev in range(8):
        for b in range(8):
            rel = np.linalg.norm(blk[dev, b] - want[dev, b]) / np.linalg.norm(
                want[dev, b]
            )
            assert rel < 1e-2, (dev, b, rel)


def test_fused_interpret_any_mesh_order(tpu7x):
    """The table describes the mesh order: a shuffled device order still
    gives row block j the rows of mesh index j."""
    order = (5, 2, 7, 0, 3, 6, 1, 4)
    q, s, w, ws = _inputs(64, 128, 128, seed=7)
    ref = _run(_ref, (q, s, w, ws), order)
    got = _run(_fused(agm.layout_table(_devices(order))), (q, s, w, ws), order)
    np.testing.assert_allclose(got, ref, rtol=2**-7, atol=1e-5 * np.abs(ref).max())


def _fused_local(tab, shift=0):
    """`_fused` handing the call this rank's scales only (``shift``: rank
    me + shift's, a fault the comparison must catch)."""

    def body(q, s, w, ws, rank):
        r = q.shape[0]
        me = (rank[0, 0] + shift) % 8
        local = jax.lax.dynamic_slice_in_dim(s, me * r, r)
        return agm.ag_matmul(
            q, local, w, ws, rank[0], tab, interpret=pltpu.InterpretParams()
        )

    return body


@pytest.mark.parametrize("r,k,n", [(256, 256, 256), (512, 128, 256), (1024, 128, 128)])
def test_fused_interpret_local_scales_bitwise(tpu7x, r, k, n):
    """Taking this rank's scales and gathering them in the call gives the
    bits of the call on the gathered scales; another rank's scales differ."""
    assert agm.gathers_scales(r)
    q, s, w, ws = _inputs(r, k, n, seed=3 * r + n)
    tab = agm.layout_table(_devices())
    want = _run(_fused(tab), (q, s, w, ws))
    got = _run(_fused_local(tab), (q, s, w, ws))
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
    fault = _run(_fused_local(tab, shift=1), (q, s, w, ws))
    assert not np.array_equal(fault, want)


def test_gathers_scales():
    assert agm.gathers_scales(1024) and agm.gathers_scales(512)
    assert agm.gathers_scales(256)
    assert not agm.gathers_scales(2048)  # 256-row chunks, two tiles of scales
    assert not agm.gathers_scales(192)


def test_applies():
    assert agm.applies(1024, 6144, 1280)
    assert not agm.applies(1000, 6144, 1280)
    assert not agm.applies(1024, 6144, 1000)


@pytest.mark.parametrize(
    "r,n",
    [(1024, 1536), (768, 1536), (512, 1536), (384, 1536), (256, 1536), (128, 1536)],
)
@pytest.mark.parametrize("local", [False, True], ids=["gathered", "local_scales"])
def test_compiles_for_tpu7x(r, n, local):
    """Mosaic lowers the fused call for 8 TensorCores (deviceless tpu7x
    2x2x1, hidden 6144, the qkv block width), on gathered scales and, where
    `gathers_scales`, on this rank's."""
    if local and not agm.gathers_scales(r):
        pytest.skip(f"{r} rows do not gather their scales")
    from jax.experimental import topologies
    from jax.sharding import NamedSharding

    try:
        topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    devs = topo.devices
    tab = agm.layout_table(devs)
    mesh = Mesh(np.array(devs), ("x",))
    f = jax.jit(
        jax.shard_map(
            lambda q, s, w, ws, rk: agm.ag_matmul(q, s, w, ws, rk[0], tab),
            mesh=mesh,
            in_specs=(P("x"), P("x") if local else P(), P("x"), P("x"), P("x")),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    sh = NamedSharding(mesh, P("x"))
    rep = NamedSharding(mesh, P())
    k = 6144
    args = (
        jax.ShapeDtypeStruct((8 * r, k), jnp.float8_e4m3fn, sharding=sh),
        jax.ShapeDtypeStruct((8 * r, 1), jnp.float32, sharding=sh if local else rep),
        jax.ShapeDtypeStruct((8 * k, n), jnp.float8_e4m3fn, sharding=sh),
        jax.ShapeDtypeStruct((8 * n,), jnp.float32, sharding=sh),
        jax.ShapeDtypeStruct((8, 1), jnp.int32, sharding=sh),
    )
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        f.lower(*args).compile()


def test_fused_interpret_column_groups(tpu7x):
    """Column groups give the same bits as the one-group call, split."""
    q, s, w, ws = _inputs(64, 256, 384, seed=11)
    tab = agm.layout_table(_devices())
    whole = _run(_fused(tab), (q, s, w, ws))

    def body(q, s, w, ws, rank):
        a, b = agm.ag_matmul(
            q,
            s,
            w,
            ws,
            rank[0],
            tab,
            interpret=pltpu.InterpretParams(),
            widths=(256, 128),
        )
        return jax.numpy.concatenate([a, b], axis=1)

    got = _run(body, (q, s, w, ws))
    np.testing.assert_array_equal(got, whole)


def _exact_inputs(r, k, n, seed):
    """`_inputs` with a sparse ternary weight: every f32 partial sum of the
    dot is exact, so any summation order gives the same bits."""
    q, s, _, ws = _inputs(r, k, n, seed)
    rng = np.random.default_rng(seed + 1)
    w = rng.integers(-1, 2, (8 * k, n)) * (rng.random((8 * k, n)) < 0.1)
    return q, s, jnp.asarray(w, jnp.float8_e4m3fn), ws


@pytest.mark.parametrize("r,k,n", [(128, 256, 256), (256, 128, 384), (64, 128, 128)])
def test_fused_interpret_bitexact(tpu7x, r, k, n):
    """Bit for bit the XLA all-gather + dot on exact sums; a table with two
    ring positions' owners swapped (row blocks in each other's place) is
    caught."""
    args = _exact_inputs(r, k, n, seed=r + k + n)
    ref = _run(_ref, args)
    tab = agm.layout_table(_devices())
    np.testing.assert_array_equal(_run(_fused(tab), args), ref)
    bad = tab.copy()
    bad[agm.OWNER, [0, 2]] = bad[agm.OWNER, [2, 0]]
    assert not np.array_equal(_run(_fused(bad), args), ref)
