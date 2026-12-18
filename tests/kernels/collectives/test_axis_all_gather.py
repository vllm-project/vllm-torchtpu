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
"""The one-round Pallas all-gather over a named mesh axis
(`axis_all_gather.all_gather`) in interpret mode over 8 CPU devices, on the
full-world ``(lane, dcp)`` mesh the DCP ops run on (2 lanes x DCP 4): bit for
bit `jax.lax.all_gather` at DCP decode shapes (TP 8, DCP 4: 8 query heads per
rank, plus a packed per-token block and token-major LSEs), each lane gathering
only within its own group."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import axis_all_gather as kernel  # noqa: E402

LANES, DCP = 2, 4
HL, D, G, TOPK = 8, 128, 2, 16


@pytest.fixture
def mesh():
    if len(jax.devices()) < LANES * DCP:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    return Mesh(
        np.array(jax.devices()[: LANES * DCP]).reshape(LANES, DCP), ("lane", "dcp")
    )


def _served_parts(t, rng):
    """Per-device inputs [lanes, dcp, ...] of the decode path's gathers: the
    rotated query heads (tiled along heads), the packed candidates and the
    token-major LSEs (both stacked)."""
    q = rng.standard_normal((LANES, DCP, t, HL, D)).astype(np.float32)
    q = jnp.asarray(q).astype(jnp.bfloat16)
    cand = jnp.asarray(rng.standard_normal((LANES, DCP, t, G * 2 * TOPK)), jnp.float32)
    lse = jnp.asarray(rng.standard_normal((LANES, DCP, t, DCP * HL)), jnp.float32)
    return [q, cand, lse], (1, 0, 0), (True, False, False)


def _run(mesh, xs, axes, tiled, fn):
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


def _pallas(axes, tiled):
    return lambda rank, xs: kernel.all_gather(
        xs, rank, "dcp", axes=axes, tiled=tiled, interpret=True
    )


def _xla(axes, tiled):
    return lambda rank, xs: [
        jax.lax.all_gather(x, "dcp", axis=a, tiled=t)
        for x, a, t in zip(xs, axes, tiled)
    ]


@pytest.mark.parametrize("t", [96, 128, 192])
def test_matches_xla_all_gather(mesh, t):
    """Query heads + candidates in one call (as `_dcp_attend` packs them),
    the LSEs in another: every byte equal to XLA's all-gather."""
    rng = np.random.default_rng(t)
    xs, axes, tiled = _served_parts(t, rng)
    for sel in ((0, 1), (2,)):
        sx = [xs[i] for i in sel]
        sa = tuple(axes[i] for i in sel)
        st = tuple(tiled[i] for i in sel)
        got = _run(mesh, sx, sa, st, _pallas(sa, st))
        want = _run(mesh, sx, sa, st, _xla(sa, st))
        for g, w in zip(got, want):
            assert g.shape == w.shape and g.dtype == w.dtype
            assert np.array_equal(g.view(np.uint8), w.view(np.uint8))


def test_gathers_within_each_lane(mesh):
    """Lane l's ranks see only lane l's blocks, in DCP-rank order."""
    t = 16
    x = jnp.arange(LANES * DCP * t * 128, dtype=jnp.float32).reshape(LANES, DCP, t, 128)
    (got,) = _run(mesh, [x], (0,), (False,), _pallas((0,), (False,)))
    x = np.asarray(x)
    for lane in range(LANES):
        for r in range(DCP):
            np.testing.assert_array_equal(got[lane, r], x[lane])


def mutated_module():
    """`axis_all_gather` whose remote copies land one slot off (the local
    copy and the semaphores unchanged, so the protocol still completes)."""
    import types

    with open(kernel.__file__) as f:
        src = f.read()
    old = "slot(o_refs[i], i, me, n_rows),\n                        send_sem"
    assert src.count(old) == 1
    src = src.replace(
        old,
        "slot(o_refs[i], i, lax.rem(me + 1, n), n_rows),\n"
        "                        send_sem",
    )
    mod = types.ModuleType("axis_all_gather_mutated")
    exec(compile(src, "axis_all_gather_mutated", "exec"), mod.__dict__)
    return mod


def test_negative_control_mutated_slot(mesh):
    """A gather whose remote copies go one slot off: the comparison catches
    it (and the mutation itself is caught by the same check the real
    kernel passes)."""
    t = 96
    rng = np.random.default_rng(0)
    xs, axes, tiled = _served_parts(t, rng)
    sx, sa, st = xs[:2], axes[:2], tiled[:2]
    bad = mutated_module()

    def mutated(rank, xs):
        return bad.all_gather(xs, rank, "dcp", axes=sa, tiled=st, interpret=True)

    got = _run(mesh, sx, sa, st, mutated)
    want = _run(mesh, sx, sa, st, _xla(sa, st))
    assert not np.array_equal(got[0].view(np.uint8), want[0].view(np.uint8))
    assert not np.array_equal(got[1], want[1])
