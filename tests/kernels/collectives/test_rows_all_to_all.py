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
"""The HBM row-block all-to-all (`rows_all_to_all.all_to_all`) in interpret
mode over 8 CPU devices: the same bits as XLA's all-to-all."""

import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import rows_all_to_all as kernel  # noqa: E402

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
    kernel._call.cache_clear()
    yield
    kernel._call.cache_clear()


def _mesh():
    return Mesh(np.array(jax.devices()[:N]), ("x",))


def _pallas(xs):
    ranks = np.arange(N, dtype=np.int32).reshape(N, 1)
    f = jax.shard_map(
        lambda *a: kernel.all_to_all(
            tuple(x.reshape(N, -1, *x.shape[1:]) for x in a[:-1]), a[-1], N
        ),
        mesh=_mesh(),
        in_specs=(P("x"),) * len(xs) + (P("x"),),
        out_specs=(P("x"),) * len(xs),
        check_vma=False,
    )
    return [np.asarray(o) for o in jax.jit(f)(*xs, ranks)]


def _xla(xs):
    f = jax.shard_map(
        lambda *a: tuple(
            jax.lax.all_to_all(x.reshape(N, -1, *x.shape[1:]), "x", 0, 0, tiled=True)
            for x in a
        ),
        mesh=_mesh(),
        in_specs=(P("x"),) * len(xs),
        out_specs=(P("x"),) * len(xs),
        check_vma=False,
    )
    return [np.asarray(o) for o in jax.jit(f)(*xs)]


@pytest.mark.parametrize("rows,k", [(32, 128), (64, 256)])
def test_matches_xla_all_to_all_e4m3_and_scales(interpret, rows, k):
    """The SP o_proj payload: e4m3 head rows and their f32 scales (as
    [rows / 128 ... , 128] lane-dense blocks), sent together."""
    rng = np.random.default_rng(rows)
    # Per rank: [N blocks x rows, k] e4m3 and [N blocks x 1, 128] f32.
    q = jnp.asarray(rng.standard_normal((N * N * rows, k), np.float32) * 8).astype(
        jnp.float8_e4m3fn
    )
    s = jnp.asarray(np.exp2(rng.integers(-20, 5, (N * N * 8, 128))).astype(np.float32))
    got = _pallas([q, s])
    want = _xla([q, s])
    for g, w in zip(got, want):
        assert g.dtype == w.dtype
        np.testing.assert_array_equal(
            np.asarray(g).view(np.uint8), np.asarray(w).view(np.uint8)
        )


def test_block_routing(interpret):
    # Rank r's block j holds 100 r + j: rank r receives block r of every rank.
    xs = np.array(
        [[100 * r + j] * 128 for r in range(N) for j in range(N)], np.int32
    ).reshape(N * N, 1, 128)
    (out,) = _pallas([jnp.asarray(xs)])
    out = out.reshape(N, N, 128)
    for r in range(N):
        for src in range(N):
            assert (out[r, src] == 100 * src + r).all()
