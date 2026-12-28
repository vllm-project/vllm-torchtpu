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
from vllm_torchtpu.kernels.collectives import tp_all_reduce  # noqa: E402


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


def test_applies():
    assert agm.applies(1024, 6144, 1280)
    assert not agm.applies(1000, 6144, 1280)
    assert not agm.applies(1024, 6144, 1000)


@pytest.mark.parametrize("view", [False, True])
@pytest.mark.parametrize(
    "r,n",
    [(1024, 1536), (768, 1536), (512, 1536), (384, 1536), (256, 1536), (128, 1536)],
)
def test_compiles_for_tpu7x(r, n, view):
    """Mosaic lowers the fused call for 8 TensorCores (deviceless tpu7x
    2x2x1, hidden 6144, the qkv block width), with the gathered scales as a
    column or (``view``) as `tp_all_reduce.all_gather_small_view`'s view."""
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
            in_specs=(P("x"), P(), P("x"), P("x"), P("x")),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    sh = NamedSharding(mesh, P("x"))
    rep = NamedSharding(mesh, P())
    k = 6144
    args = (
        jax.ShapeDtypeStruct((8 * r, k), jnp.float8_e4m3fn, sharding=sh),
        jax.ShapeDtypeStruct(
            (8 * tp_all_reduce.gather_view(r, 4)[0], 128) if view else (8 * r, 1),
            jnp.float32,
            sharding=rep,
        ),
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


@pytest.mark.parametrize("r", [64, 128, 384])
def test_fused_interpret_scale_view(tpu7x, r):
    """The scales as `tp_all_reduce.all_gather_small_view`'s lane-dense view
    give the bits of the gathered [8 r, 1] column (r 384: 64-row chunks at
    lane offsets 0 and 64 of a view row); a view whose rows are each other
    rank's fails."""
    k, n = 128, 256
    q, s, w, ws = _inputs(r, k, n, seed=r)
    tab = agm.layout_table(_devices())
    assert agm.takes_scale_view(r)
    ref = _run(_fused(tab), (q, s, w, ws))
    m = tp_all_reduce.gather_view(r, 4)[0]
    view = jnp.pad(s.reshape(8, r), ((0, 0), (0, m * 128 - r))).reshape(8 * m, 128)
    got = _run(_fused(tab), (q, view, w, ws))
    np.testing.assert_array_equal(got, ref)
    swapped = jnp.roll(view.reshape(8, m, 128), 1, axis=0).reshape(8 * m, 128)
    bad = _run(_fused(tab), (q, swapped, w, ws))
    assert not np.array_equal(bad, ref)


def test_takes_scale_view():
    # The served shards (3072-8192 tokens over 8 ranks): 64- or 128-row chunks.
    assert all(agm.takes_scale_view(r) for r in (384, 512, 768, 1024))
    assert not agm.takes_scale_view(640)  # 160-row chunks


def _kv_norm_inputs(r, seed):
    """MiniMax-M3's prefill KV columns (k | v | index_q | index_k, one head of
    128 each) on a qkv of 128 query columns, cos_sin rows [8 r, 64] of
    distinct positions and a ``1 + w`` table of the 3 normed heads."""
    rng = np.random.default_rng(seed)
    pos = rng.permutation(16 * r)[: 8 * r]
    inv = 1.0 / (1e7 ** (np.arange(0, 64, 2) / 64))
    ang = pos[:, None] * inv[None, :]
    cos_sin = jnp.asarray(np.concatenate([np.cos(ang), np.sin(ang)], 1), jnp.bfloat16)
    weight = jnp.asarray(1.0 + 0.1 * rng.standard_normal((3, 128)), jnp.float32)
    return cos_sin, weight


@pytest.mark.parametrize("r", [64, 128, 384])
def test_fused_interpret_norm_rope_epilogue(tpu7x, r):
    """`qk_norm_rope.RowNormRope` as the epilogue gives the bits of the
    unfused call followed by `qk_norm_rope.qk_norm_rope_kv` on its KV
    columns; cos_sin rows of another chunk fail."""
    from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as qknr

    k, nq, d = 256, 128, 128
    n = nq + 4 * d
    q, s, w, ws = _inputs(r, k, n, seed=3 * r)
    cos_sin, weight = _kv_norm_inputs(r, r)
    tab = agm.layout_table(_devices())
    interp = pltpu.InterpretParams()
    if len(jax.devices()) < 8:
        pytest.skip("needs 8 devices (XLA_FLAGS host device count)")
    mesh = Mesh(np.array(jax.devices()[:8]), ("x",))
    table = jnp.concatenate([jnp.ones((1, d), jnp.float32), weight])  # q row unused

    def run(body, cs):
        f = jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=(P("x"), P(), P("x"), P("x"), P("x"), P()),
                out_specs=P("x"),
                check_vma=False,
            )
        )
        rank = jnp.arange(8, dtype=jnp.int32).reshape(8, 1)
        return [np.asarray(o.astype(jnp.float32)) for o in f(q, s, w, ws, rank, cs)]

    def unfused(q, s, w, ws, rank, cs):
        _, kv = agm.ag_matmul(
            q, s, w, ws, rank[0], tab, interpret=interp, widths=(nq, 4 * d)
        )
        return qknr.qk_norm_rope_kv(
            kv,
            cs,
            table,
            num_heads=1,
            num_kv_heads=1,
            head_dim=d,
            eps=1e-6,
            interpret=True,
        )

    epi = qknr.RowNormRope(
        cols=(nq, nq + 2 * d, nq + 3 * d), rows=(0, 1, 2), head_dim=d, eps=1e-6
    )

    def fused(q, s, w, ws, rank, cs):
        return agm.ag_matmul(
            q,
            s,
            w,
            ws,
            rank[0],
            tab,
            interpret=interp,
            widths=(nq, d, d, d, d),
            epilogue=epi,
            row_operands=(cs,),
            constants=qknr.epilogue_constants(weight, d, 64),
        )[1:]

    want = run(unfused, cos_sin)
    got = run(fused, cos_sin)
    for g, wnt in zip(got, want):
        np.testing.assert_array_equal(g, wnt)
    bad = run(fused, jnp.roll(cos_sin, agm.ROW_ALIGN // 2, axis=0))
    assert not np.array_equal(bad[0], want[0])
    np.testing.assert_array_equal(bad[1], want[1])  # v passes through


@pytest.mark.parametrize("r", [1024, 768, 512])
def test_norm_rope_epilogue_compiles_for_tpu7x(r):
    """The served split qkv call (q 1024 | k, v, index_q, index_k) with
    `qk_norm_rope.RowNormRope` lowers for 8 TensorCores (deviceless tpu7x
    2x2x1, hidden 6144, scales as the gathered view)."""
    from jax.experimental import topologies
    from jax.sharding import NamedSharding

    from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as qknr

    try:
        topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    devs = topo.devices
    tab = agm.layout_table(devs)
    mesh = Mesh(np.array(devs), ("x",))
    d, nq, k = 128, 1024, 6144
    epi = qknr.RowNormRope(
        cols=(nq, nq + 2 * d, nq + 3 * d), rows=(0, 1, 2), head_dim=d, eps=1e-6
    )

    def body(q, s, w, ws, rk, cs, wt):
        return agm.ag_matmul(
            q,
            s,
            w,
            ws,
            rk[0],
            tab,
            widths=(nq, d, d, d, d),
            epilogue=epi,
            row_operands=(cs,),
            constants=qknr.epilogue_constants(wt, d, 64),
        )

    f = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("x"), P(), P("x"), P("x"), P("x"), P("x"), P()),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    sh = NamedSharding(mesh, P("x"))
    rep = NamedSharding(mesh, P())
    args = (
        jax.ShapeDtypeStruct((8 * r, k), jnp.float8_e4m3fn, sharding=sh),
        jax.ShapeDtypeStruct(
            (8 * tp_all_reduce.gather_view(r, 4)[0], 128), jnp.float32, sharding=rep
        ),
        jax.ShapeDtypeStruct((8 * k, nq + 4 * d), jnp.float8_e4m3fn, sharding=sh),
        jax.ShapeDtypeStruct((8 * (nq + 4 * d),), jnp.float32, sharding=sh),
        jax.ShapeDtypeStruct((8, 1), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((64 * r, 64), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((3, d), jnp.float32, sharding=rep),
    )
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        f.lower(*args).compile()
