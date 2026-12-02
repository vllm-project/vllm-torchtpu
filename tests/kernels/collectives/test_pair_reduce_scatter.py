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
"""The chip-pairs-first reduce-scatter (TPU_TP_PAIR_REDUCE_SCATTER_MIN_BYTES,
kernels/collectives/pair_reduce_scatter.py): topology table, shape rules, and
the kernel in interpret mode over 8 CPU devices on both wires."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import pair_reduce_scatter as prs  # noqa: E402

N = 8


@pytest.mark.parametrize("order", [tuple(range(N)), (3, 6, 0, 5, 1, 7, 2, 4)])
def test_topology_table(order):
    tab = prs.topology_table(order)
    assert tab.shape == (N, 5)
    for i, d in enumerate(order):
        partner = int(tab[i, prs.PARTNER])
        assert order[partner] == d ^ 1 and tab[partner, prs.PARTNER] == i
        group = [int(v) for v in tab[i, prs.GROUP :]]
        assert group[0] == i
        # Same core index, four distinct chips; relations are symmetric.
        assert {order[g] % 2 for g in group} == {d % 2}
        assert len({order[g] // 2 for g in group}) == 4
        for slot, g in enumerate(group):
            assert tab[g, prs.GROUP + slot] == i


def test_topology_table_refuses_other_meshes():
    with pytest.raises(ValueError):
        prs.topology_table(range(1, N + 1))


def test_chunk_rows():
    assert prs.chunk_rows(8 * 32, 6144, 8, "bf16") == prs.CHUNK_ROWS
    assert prs.chunk_rows(8 * 32, 6144, 4, "bf16") is None  # 8 ranks only
    assert prs.chunk_rows(8 * 16, 6144, 8, "bf16") is None  # whole 32-row chunks
    assert prs.chunk_rows(8 * 32, 6144 + 128, 8, "bf16") is None  # lane halves
    # The block sits in VMEM: int8 takes larger blocks than bf16.
    big = 8 * 32 * 26
    assert prs.chunk_rows(big, 6144, 8, "bf16") is None
    assert prs.chunk_rows(big, 6144, 8, "int8") == prs.CHUNK_ROWS


def _inputs(rows, hidden):
    d = np.arange(N)[:, None, None]
    r = np.arange(rows)[None, :, None]
    c = np.arange(hidden)[None, None, :] // 128
    return (((d + 1) * 3 + r * 5 + c * 7) % 11 - 5).astype(np.float32)


@pytest.mark.parametrize("wire,tol", [("bf16", 0.0), ("int8", 0.75)])
def test_reduce_scatter_interpret(wire, tol):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    rows, hidden = N * 64, 256
    order = tuple(range(N))
    tab = prs.topology_table(order)
    chunk = prs.chunk_rows(rows, hidden, N, wire)
    assert chunk is not None
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    f = jax.jit(
        jax.shard_map(
            lambda x, r: prs.reduce_scatter(
                x, r, tab, chunk, wire, interpret=pltpu.InterpretParams()
            ),
            mesh=mesh,
            in_specs=(P("x"), P("x")),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    parts = _inputs(rows, hidden)
    ranks = np.arange(N, dtype=np.int32).reshape(N, 1)
    out = f(jnp.asarray(parts.reshape(N * rows, hidden), jnp.bfloat16), ranks)
    got = np.asarray(out.astype(jnp.float32))  # [N * rows / N, hidden]
    want = parts.sum(0)  # rank i's block is rows [i * rows / N, ...)
    assert got.shape == want.shape
    assert float(np.max(np.abs(got - want))) <= tol


def _mesh():
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    return Mesh(np.array(jax.devices()[:N]), ("x",))


@pytest.mark.parametrize("wire", prs.WIRES)
def test_op_body_routes_by_bytes(monkeypatch, wire):
    """pallas_all_reduce's pair body: the kernel from min_bytes where the
    shape fits, psum_scatter below (and on shapes the kernel refuses)."""
    pytest.importorskip("torch_tpu")
    from vllm_torchtpu.distributed import pallas_all_reduce as par

    called = []
    real = prs.reduce_scatter

    def interp(x, rank, table, chunk, w):
        called.append(x.shape)
        return real(x, rank, table, chunk, w, interpret=pltpu.InterpretParams())

    monkeypatch.setattr(prs, "reduce_scatter", interp)
    mesh = _mesh()
    tab = prs.topology_table(range(N))
    hidden = 256
    big, small = N * 64, N * 32
    body = par._pair_rs_body(N, big * hidden * 2, "x", tab, wire)
    f = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("x"), P("x")),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    ranks = np.arange(N, dtype=np.int32).reshape(N, 1)
    for rows in (big, small):
        parts = _inputs(rows, hidden)
        out = f(jnp.asarray(parts.reshape(N * rows, hidden), jnp.bfloat16), ranks)
        got = np.asarray(out.astype(jnp.float32))
        tol = 0.0 if wire == "bf16" or rows < big else 0.75
        assert float(np.max(np.abs(got - parts.sum(0)))) <= tol
    assert called == [(big, hidden)]


@pytest.mark.parametrize("wire", prs.WIRES)
def test_make_rs_op_constructs(wire):
    """The torch op over the CPU mesh (jax_op smoke)."""
    pytest.importorskip("torch_tpu")
    from vllm_torchtpu.distributed import pallas_all_reduce as par

    op = par._make_rs_op(_mesh(), 4 << 20, pair_wire=wire)
    assert f"tp_pair_reduce_scatter_{wire}" in str(op)


@pytest.mark.parametrize("wire,rows", [("bf16", 512), ("bf16", 4096), ("int8", 4096)])
def test_compiles_for_tpu7x(wire, rows):
    """Mosaic lowers the kernel for 8 TensorCores (deviceless tpu7x 2x2x1,
    the serving shard_map, hidden 6144)."""
    from jax.experimental import topologies
    from jax.sharding import NamedSharding

    try:
        topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    devs = topo.devices
    tab = prs.topology_table(d.id for d in devs)
    hidden = 6144
    chunk = prs.chunk_rows(rows, hidden, N, wire)
    assert chunk is not None
    mesh = Mesh(np.array(devs), ("x",))
    f = jax.jit(
        jax.shard_map(
            lambda x, r: prs.reduce_scatter(x, r, tab, chunk, wire),
            mesh=mesh,
            in_specs=(P("x"), P("x")),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    sh = NamedSharding(mesh, P("x"))
    x = jax.ShapeDtypeStruct((N * rows, hidden), jnp.bfloat16, sharding=sh)
    r = jax.ShapeDtypeStruct((N, 1), jnp.int32, sharding=sh)
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        f.lower(x, r).compile()
