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
"""The persistent all-reduce chain kernel (interpret mode over 8 CPU devices):
each all-reduce has the bits of tp_all_reduce, and the chain matches the
per-op chain."""

import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import mk_ar_chain as mk  # noqa: E402
from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat  # noqa: E402

N, H = 8, 1024


@pytest.fixture
def interpret(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    monkeypatch.setattr(
        flat.pl, "pallas_call",
        functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()),
    )
    mk._call.cache_clear()
    flat._call.cache_clear()
    yield
    mk._call.cache_clear()
    flat._call.cache_clear()


def _rms(x, w):
    xf = x.astype(jnp.float32)
    return (xf * lax.rsqrt(jnp.mean(xf * xf, -1, keepdims=True) + 1e-6) * w).astype(x.dtype)


def _run(mode, rows, nar, seed=0):
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.standard_normal((N * rows, H)), jnp.bfloat16)
    w = jnp.asarray(1 + 0.1 * rng.standard_normal((8, H)), jnp.float32)
    ranks = jnp.arange(N, dtype=jnp.int32).reshape(N, 1)

    def mk_body(x, r, w):
        return mk.chain(x, r, w, N, nar, mode)

    def ref_body(x, r, w):
        h, res, y = x, x, x
        for i in range(nar):
            y = flat.all_reduce(h, r, N, 8) if mode != "none" else h * jnp.bfloat16(0.125)
            res = res + y
            h = _rms(res, w[i % 8])
        return h, y

    spec = dict(mesh=mesh, in_specs=(P("x"), P("x"), P()), out_specs=(P("x"), P("x")),
                check_vma=False)
    got = jax.jit(jax.shard_map(mk_body, **spec))(x, ranks, w)
    want = jax.jit(jax.shard_map(ref_body, **spec))(x, ranks, w)
    return [np.asarray(a.astype(jnp.float32)).reshape(N, rows, H) for a in (*got, *want)]


EXACT = ["flat", "rsag", "bs_flat", "bs_rsag"]
LOSSY = ["bs_hier1", "bs_hier2", "bs_hier3"]  # bf16 rounding of partial sums


@pytest.mark.parametrize("mode", EXACT + LOSSY)
@pytest.mark.parametrize("rows", [8, 16])
def test_single_all_reduce(interpret, mode, rows):
    h, y, _, y_ref = _run(mode, rows, 1)
    assert all(np.array_equal(y[i], y[0]) for i in range(N))
    if mode in EXACT:
        assert np.array_equal(y, y_ref)
    else:
        rel = np.linalg.norm(y - y_ref) / np.linalg.norm(y_ref)
        assert rel < 1e-2


@pytest.mark.parametrize("mode", EXACT + LOSSY + ["none"])
def test_chain_matches_per_op(interpret, mode):
    # 5 steps: both slots reused twice, odd count ends on slot 1.
    h, y, h_ref, y_ref = _run(mode, 8, 5, seed=1)
    np.testing.assert_allclose(h, h_ref, rtol=5e-2, atol=5e-2)
    if mode in LOSSY:
        assert np.linalg.norm(y - y_ref) / np.linalg.norm(y_ref) < 1e-2
    else:
        assert np.mean(h != h_ref) < 0.01
        np.testing.assert_allclose(y, y_ref, rtol=2e-2, atol=2e-2)


def test_scratch_bytes():
    assert mk.scratch_bytes(8, 32, 6144, "flat") > mk.scratch_bytes(8, 32, 6144, "rsag")
    assert mk.scratch_bytes(8, 32, 6144, "bs_flat") > mk.scratch_bytes(8, 32, 6144, "bs_rsag")
    with pytest.raises(ValueError):
        mk._call(8, 8, 1024, 1, "ring")
