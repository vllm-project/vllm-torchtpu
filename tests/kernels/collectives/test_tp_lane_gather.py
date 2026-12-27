# SPDX-License-Identifier: Apache-2.0
"""The Pallas lane gather (`tp_all_reduce.lane_gather`) in interpret mode over
8 CPU devices: every rank gets its lane mates' local blocks and every rank's
shared block, bit for bit."""

import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import tp_all_reduce as kernel  # noqa: E402

N = 8


@pytest.fixture
def interpret(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    monkeypatch.setattr(
        kernel.pl,
        "pallas_call",
        functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()),
    )
    kernel._lane_gather_call.cache_clear()
    yield
    kernel._lane_gather_call.cache_clear()


@pytest.mark.parametrize("lane", [2, 4])
@pytest.mark.parametrize("rows,wl,ws", [(48, 256, 128), (64, 256, 128), (16, 128, 256)])
def test_lane_gather(interpret, lane, rows, wl, ws):
    rng = np.random.default_rng(rows + lane)
    loc = jnp.asarray(rng.standard_normal((N, rows, wl)), jnp.bfloat16)
    sh = jnp.asarray(rng.standard_normal((N, rows, ws)), jnp.bfloat16)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    ranks = np.arange(N, dtype=np.int32).reshape(N, 1)
    f = jax.shard_map(
        lambda a, b, r: kernel.lane_gather(a[0], b[0], r, N, lane),
        mesh=mesh,
        in_specs=(P("x"), P("x"), P("x")),
        out_specs=(P("x"), P("x")),
        check_vma=False,
    )
    loc_all, sh_all = jax.jit(f)(loc, sh, ranks)
    loc_all = np.asarray(loc_all.astype(jnp.float32)).reshape(N, lane, rows, wl)
    sh_all = np.asarray(sh_all.astype(jnp.float32)).reshape(N, N, rows, ws)
    loc32, sh32 = np.asarray(loc.astype(jnp.float32)), np.asarray(sh.astype(jnp.float32))
    for r in range(N):
        first = r // lane * lane
        np.testing.assert_array_equal(loc_all[r], loc32[first : first + lane])
        np.testing.assert_array_equal(sh_all[r], sh32)
