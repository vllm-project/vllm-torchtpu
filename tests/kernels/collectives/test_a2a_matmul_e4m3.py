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
"""kernels/collectives/a2a_matmul_e4m3.py on 8 CPU devices: the fused call in
interpret mode against the XLA all-to-all + per-source dots (both weight
orders, any mesh order), and a deviceless tpu7x 2x2x1 compile at the SP
o_proj shapes."""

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

from vllm_torchtpu.kernels.collectives import a2a_matmul_e4m3 as a2am  # noqa: E402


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
    """Per rank (stacked rank-major): e4m3 blocks [8, r, k] with power-of-two
    row scales [8, r / 128, 128] spread over 2**-20..2**4, e4m3 weight blocks
    [8, k, n] and per-channel scales [n]."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((8 * 8, r, k)) * 64
    q = jnp.asarray(np.clip(x, -448, 448), jnp.float8_e4m3fn)
    s = jnp.asarray(np.exp2(rng.integers(-20, 5, (8 * 8, r // 128, 128))), jnp.float32)
    w = np.clip(rng.standard_normal((8 * 8, k, n)) * 32, -448, 448)
    ws = jnp.asarray(np.exp2(rng.integers(-12, -6, (8 * n,))), jnp.float32)
    return q, s, jnp.asarray(w, jnp.float8_e4m3fn), ws


def _run(body, args, order=_ORDER):
    if len(jax.devices()) < 8:
        pytest.skip("needs 8 devices (XLA_FLAGS host device count)")
    mesh = Mesh(np.array([jax.devices()[i] for i in order]), ("x",))
    f = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("x"),) * 5,
            out_specs=P("x"),
            check_vma=False,
        )
    )
    rank = jnp.arange(8, dtype=jnp.int32).reshape(8, 1)
    return np.asarray(f(*args, rank).astype(jnp.float32))


def _ref(rotated):
    def body(q, s, w, ws, rank):
        return a2am.a2a_matmul_ref(q, s, w, ws, "x", rank[0], rotated)

    return body


def _fused(tab, rotated, **tuning):
    def body(q, s, w, ws, rank):
        return a2am.a2a_matmul(
            q,
            s,
            w,
            ws,
            rank[0],
            tab,
            rotated,
            interpret=pltpu.InterpretParams(),
            **tuning,
        )

    return body


def _check(got, ref, r):
    # bf16 output of the same f32 products: only the summation order differs.
    np.testing.assert_allclose(got, ref, rtol=2**-7, atol=1e-5 * np.abs(ref).max())
    blk = got.reshape(8, r, -1)
    want = ref.reshape(8, r, -1)
    for dev in range(8):
        rel = np.linalg.norm(blk[dev] - want[dev]) / np.linalg.norm(want[dev])
        assert rel < 1e-2, (dev, rel)


@pytest.mark.parametrize("rotated", [False, True])
@pytest.mark.parametrize(
    "r,k,n,tuning",
    [
        (256, 128, 256, dict(tn=128, rc=128)),
        (256, 256, 384, dict(tn=128, rc=256, nbuf=2, depth=2)),
        (128, 128, 256, dict(tn=256, rc=128, depth=1)),
    ],
)
def test_fused_interpret_matches_xla(tpu7x, rotated, r, k, n, tuning):
    args = _inputs(r, k, n, seed=r + k + n)
    ref = _run(_ref(rotated), args)
    got = _run(_fused(a2am.order_table(_devices()), rotated, **tuning), args)
    assert got.shape == (8 * r, n)
    _check(got, ref, r)


def test_fused_interpret_any_mesh_order(tpu7x):
    """The table describes the mesh order: a shuffled device order still
    pairs every rank's block with its weight block."""
    order = (5, 2, 7, 0, 3, 6, 1, 4)
    args = _inputs(128, 128, 256, seed=7)
    ref = _run(_ref(False), args, order)
    got = _run(
        _fused(a2am.order_table(_devices(order)), False, tn=128, rc=128), args, order
    )
    _check(got, ref, 128)


def test_wrong_weight_order_is_caught(tpu7x):
    """Fault arm: pairing source blocks with the rotated weight order (a
    wrong source-to-weight-block map) must fail the check."""
    args = _inputs(128, 128, 256, seed=3)
    ref = _run(_ref(False), args)
    got = _run(_fused(a2am.order_table(_devices()), True, tn=128, rc=128), args)
    with pytest.raises(AssertionError):
        _check(got, ref, 128)


@pytest.mark.parametrize("rotated", [False, True])
def test_quant_in_kernel_same_bits(tpu7x, rotated):
    """Quantizing in the kernel gives the bits of quantize_rows_pow2 + the
    e4m3 call (the products and their order are the same)."""
    r, k, n = 256, 128, 256
    rng = np.random.default_rng(5)
    x = rng.standard_normal((8 * 8, r, k)) * np.exp(rng.standard_normal((8 * 8, r, 1)))
    x = jnp.asarray(x, jnp.bfloat16)
    _, _, w, ws = _inputs(r, k, n, seed=5)
    tab = a2am.order_table(_devices())
    interp = pltpu.InterpretParams()

    def split(x, w, ws, rank):
        q, s = a2am.quantize_rows_pow2(x)
        s = s.reshape(8, r // 128, 128)
        return a2am.a2a_matmul(
            q, s, w, ws, rank[0], tab, rotated, interpret=interp, tn=128, rc=128
        )

    def fused(x, w, ws, rank):
        return a2am.a2a_quant_matmul(
            x, w, ws, rank[0], tab, rotated, interpret=interp, tn=128, rc=128
        )

    want = _run4(split, (x, w, ws))
    got = _run4(fused, (x, w, ws))
    np.testing.assert_array_equal(got, want)


def _run4(body, args):
    if len(jax.devices()) < 8:
        pytest.skip("needs 8 devices (XLA_FLAGS host device count)")
    mesh = Mesh(np.array(jax.devices()[:8]), ("x",))
    f = jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=(P("x"),) * 4, out_specs=P("x"), check_vma=False
        )
    )
    rank = jnp.arange(8, dtype=jnp.int32).reshape(8, 1)
    return np.asarray(f(*args, rank).astype(jnp.float32))


def test_order_table_rounds_pair_both_ways():
    tab = a2am.order_table(_devices((5, 2, 7, 0, 3, 6, 1, 4)))
    assert (tab[0] == np.arange(8)).all()
    for k in range(1, 8):
        assert sorted(tab[k]) == list(range(8))
        assert (tab[k][tab[k]] == np.arange(8)).all()
    for i in range(8):
        assert sorted(tab[:, i]) == list(range(8))


def test_applies():
    assert a2am.applies(1024, 1024, 6144)
    assert not a2am.applies(1000, 1024, 6144)
    assert not a2am.applies(1024, 1024, 6000)


@pytest.mark.parametrize(
    "rotated,quant", [(False, False), (True, False), (False, True)]
)
def test_compiles_for_tpu7x(rotated, quant):
    """Mosaic lowers the fused call for 8 TensorCores (deviceless tpu7x
    2x2x1) at the 8192-token SP o_proj shapes."""
    from jax.experimental import topologies
    from jax.sharding import NamedSharding

    try:
        topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    devs = topo.devices
    tab = a2am.order_table(devs)
    mesh = Mesh(np.array(devs), ("x",))
    tune = dict(tn=1536, rc=256, nbuf=2)

    def body(q, s, w, ws, rk):
        if quant:
            return a2am.a2a_quant_matmul(
                q.astype(jnp.bfloat16), w, ws, rk[0], tab, rotated, **tune
            )
        return a2am.a2a_matmul(q, s, w, ws, rk[0], tab, rotated, **tune)

    f = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("x"),) * 5,
            out_specs=P("x"),
            check_vma=False,
        )
    )
    sh = NamedSharding(mesh, P("x"))
    r, k, n = 1024, 1024, 6144
    args = (
        jax.ShapeDtypeStruct((64, r, k), jnp.float8_e4m3fn, sharding=sh),
        jax.ShapeDtypeStruct((64, r // 128, 128), jnp.float32, sharding=sh),
        jax.ShapeDtypeStruct((64, k, n), jnp.float8_e4m3fn, sharding=sh),
        jax.ShapeDtypeStruct((8 * n,), jnp.float32, sharding=sh),
        jax.ShapeDtypeStruct((8, 1), jnp.int32, sharding=sh),
    )
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        f.lower(*args).compile()
