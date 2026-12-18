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
"""The one-round Pallas all-to-all over a named mesh axis
(`axis_all_to_all.all_to_all`) in interpret mode over 8 CPU devices, on the
full-world ``(lane, dcp)`` mesh the DCP ops run on (2 lanes x DCP 4): bit for
bit `jax.lax.all_to_all` at the GQA DCP merge's shapes (each rank's partial
[T, DCP, H, D] split along the rank axis, its LSEs [DCP, T, H]), each lane
exchanging only within its own group."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import axis_all_to_all as kernel  # noqa: E402
from vllm_torchtpu.kernels.collectives import valid_rows  # noqa: E402

LANES, DCP = 2, 4
H, D = 2, 256


@pytest.fixture
def mesh():
    if len(jax.devices()) < LANES * DCP:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    return Mesh(
        np.array(jax.devices()[: LANES * DCP]).reshape(LANES, DCP), ("lane", "dcp")
    )


def _merge_parts(t, rng):
    """Per-device inputs [lanes, dcp, ...]: the partial (bf16) and its LSEs."""
    out = rng.standard_normal((LANES, DCP, t, DCP, H, D)).astype(np.float32)
    out = jnp.asarray(out).astype(jnp.bfloat16)
    lse = jnp.asarray(rng.standard_normal((LANES, DCP, DCP, t, H)), jnp.float32)
    return [out, lse], (1, 0)


def _run(mesh, xs, fn):
    spec = P("lane", "dcp")
    ranks = jnp.broadcast_to(jnp.arange(DCP, dtype=jnp.int32), (LANES, DCP))

    def body(rank, *xs):
        xs = [x[0, 0] for x in xs]
        return tuple(y[None, None] for y in fn(rank, xs))

    f = jax.shard_map(
        body,
        mesh=mesh,
        in_specs=(spec,) * (1 + len(xs)),
        out_specs=(spec,) * len(xs),
        check_vma=False,
    )
    return [np.asarray(y) for y in jax.jit(f)(ranks, *xs)]


def _pallas(axes, module=kernel):
    return lambda rank, xs: module.all_to_all(
        xs, rank, "dcp", axes=axes, interpret=True
    )


def _xla(axes):
    return lambda rank, xs: [
        jax.lax.all_to_all(x, "dcp", a, a, tiled=True) for x, a in zip(xs, axes)
    ]


@pytest.mark.parametrize("t", [8, 64, 128])
def test_matches_xla_all_to_all(mesh, t):
    """Partial and LSEs in one call: every byte equal to XLA's all-to-all."""
    xs, axes = _merge_parts(t, np.random.default_rng(t))
    got = _run(mesh, xs, _pallas(axes))
    want = _run(mesh, xs, _xla(axes))
    for g, w in zip(got, want):
        assert g.shape == w.shape and g.dtype == w.dtype
        assert np.array_equal(g.view(np.uint8), w.view(np.uint8))


@pytest.mark.parametrize("n_valid", [1, 20, 64])
def test_valid_rows_match_xla_all_to_all(mesh, n_valid):
    """With a row spec, the first n_valid rows (rounded up to 8) of every
    partial block equal XLA's exchange; the LSEs (no row axis) move whole."""
    t = 64
    xs, axes = _merge_parts(t, np.random.default_rng(n_valid))
    rows = valid_rows.RowSpec(axes=(0, None), total=t, granule=8)
    nv = jnp.full((LANES, DCP, 1), n_valid, jnp.int32)

    def fn(rank, xs):
        out, lse, nv = xs
        return kernel.all_to_all(
            [out, lse], rank, "dcp", axes=axes, rows=rows, n_valid=nv, interpret=True
        ) + [nv]

    got = _run(mesh, [*xs, nv], fn)
    want = _run(mesh, xs, _xla(axes))
    moved = -(-n_valid // 8) * 8
    np.testing.assert_array_equal(
        got[0][:, :, :moved].view(np.uint16),
        want[0][:, :, :moved].view(np.uint16),
    )
    np.testing.assert_array_equal(got[1], want[1])


def test_exchanges_within_each_lane(mesh):
    """Lane l's rank r receives block r of each of lane l's ranks, in rank
    order."""
    t = 8
    x = jnp.arange(LANES * DCP * DCP * t * 128, dtype=jnp.float32).reshape(
        LANES, DCP, DCP, t, 128
    )
    (got,) = _run(mesh, [x], _pallas((0,)))
    x = np.asarray(x)
    for lane in range(LANES):
        for r in range(DCP):
            np.testing.assert_array_equal(got[lane, r], x[lane, :, r])


def mutated_module():
    """`axis_all_to_all` whose remote copies send block me instead of the
    target's block (local copy and semaphores unchanged, so the protocol
    still completes)."""
    import types

    with open(kernel.__file__) as f:
        src = f.read()
    old = "block(x_refs[i], i, target, n_rows),"
    assert src.count(old) == 1
    src = src.replace(old, "block(x_refs[i], i, me, n_rows),")
    mod = types.ModuleType("axis_all_to_all_mutated")
    exec(compile(src, "axis_all_to_all_mutated", "exec"), mod.__dict__)
    return mod


def test_negative_control_mutated_block(mesh):
    """An exchange that sends the wrong block: the comparison catches it."""
    xs, axes = _merge_parts(64, np.random.default_rng(0))
    got = _run(mesh, xs, _pallas(axes, mutated_module()))
    want = _run(mesh, xs, _xla(axes))
    assert not np.array_equal(got[0].view(np.uint8), want[0].view(np.uint8))
    assert not np.array_equal(got[1], want[1])
