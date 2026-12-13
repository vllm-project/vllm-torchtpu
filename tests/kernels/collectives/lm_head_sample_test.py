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
"""On-TPU tests for the LM head that samples in the call
(kernels/collectives/lm_head_sample.py), against the LM head all-gather
kernel's logits (the same per-tile dot): a greedy row takes their first
argmax over the whole vocabulary, a sampled row the argmax of
logits / T + the kernel's Gumbel noise recomputed in NumPy, on every rank,
with mesh index i holding vocab block n - 1 - i."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.collectives import lm_head_all_gather as lmh
from vllm_torchtpu.kernels.collectives import lm_head_sample as lms

P = jax.sharding.PartitionSpec

pytestmark = [pytest.mark.tpu_test, pytest.mark.multichip]


@pytest.fixture(autouse=True)
def _needs_tpus():
    # A fixture, not a module-level skipif: touching the backend during
    # collection claims the TPU (tests/conftest.py).
    if jax.default_backend() != "tpu" or jax.device_count() < 2:
        pytest.skip("needs at least 2 TPU devices")


def _mesh():
    devices = sorted(jax.devices(), key=lambda d: d.id)
    return jax.sharding.Mesh(np.asarray(devices), ("d",))


def _setup(m, v, k, seed):
    mesh = _mesh()
    n = mesh.devices.size
    blocks = list(range(n))[::-1]
    rng = np.random.default_rng(seed)
    xs = rng.standard_normal((n, m, k), dtype=np.float32).astype(jnp.bfloat16)
    ws = (rng.standard_normal((n, v, k), dtype=np.float32) * 0.02).astype(jnp.bfloat16)
    sharding = jax.sharding.NamedSharding(mesh, P("d"))
    x = jax.device_put(jnp.asarray(xs.reshape(n * m, k)), sharding)
    w = jax.device_put(jnp.asarray(ws.reshape(n * v, k)), sharding)
    ranks = np.asarray([[d, *blocks] for d in range(n)], np.int32).reshape(-1)
    ranks = jax.device_put(jnp.asarray(ranks), sharding)
    return mesh, n, x, w, ranks


def _logits(mesh, n, x, w, ranks, m, v):
    """The all-gather kernel's logits [m, n * v] in vocab-block order (f32)."""
    body = functools.partial(lmh.lm_head_all_gather, axis_name="d", n=n)
    fn = jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=(P("d"),) * 3, out_specs=P("d"), check_vma=False
        )
    )
    out = np.asarray(fn(x, w, ranks).astype(jnp.float32)).reshape(n, m, n * v)
    return out[0]


def _sample_fn(mesh, n):
    body = functools.partial(lms.lm_head_sample, n=n)
    return jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=(P("d"),) * 5, out_specs=P("d"), check_vma=False
        )
    )


def _temps(m):
    """Greedy (0), and sampled rows at a few temperatures."""
    return np.asarray([[[0.0, 1.0, 0.7, 1.5][r % 4]] for r in range(m)], np.float32)


def _sample(mesh, n, x, w, ranks, temps, seed):
    sharding = jax.sharding.NamedSharding(mesh, P("d"))
    t = jax.device_put(jnp.asarray(np.tile(temps, (n, 1))), sharding)
    s = jax.device_put(jnp.full((n,), seed, jnp.int32), sharding)
    fn = _sample_fn(mesh, n)
    out = np.asarray(fn(x, w, t, s, ranks)).reshape(n, -1)
    for d in range(n):
        np.testing.assert_array_equal(out[d], out[0])
    return fn, out[0]


@pytest.mark.parametrize("m", [1, 8, 16, 32])
@pytest.mark.parametrize(("v", "k"), [(4096, 12288), (16384, 12288), (2048, 1024)])
def test_tokens_match_gumbel_max_of_the_gathered_logits(m, v, k):
    mesh, n, x, w, ranks = _setup(m, v, k, seed=m * 31 + v)
    logits = _logits(mesh, n, x, w, ranks, m, v)
    temps = _temps(m)
    greedy = temps[:, 0] <= lms.SAMPLING_EPS
    for seed in (0, 7, -12345):
        _, tokens = _sample(mesh, n, x, w, ranks, temps, seed)
        noise = lms.reference_noise(seed, max(16, m), np.arange(n * v))[:m]
        inv_t = 1.0 / np.where(greedy, 1.0, temps[:, 0])
        val = np.where(greedy[:, None], logits, logits * inv_t[:, None] + noise)
        want = np.argmax(val, axis=1)
        top2 = np.sort(val, axis=1)[:, -2:]
        # NumPy's log may differ from the kernel's in the last bits: a
        # sampled row may only differ where its two best values are that close.
        near_tie = (top2[:, 1] - top2[:, 0]) < 1e-4
        np.testing.assert_array_equal(tokens[greedy], want[greedy])
        assert np.all((tokens == want) | (near_tie & ~greedy)), (tokens, want)


def test_seeds_draw_independently_and_rows_follow_their_softmax():
    m, v, k = 32, 2048, 1024
    mesh, n, x, w, ranks = _setup(m, v, k, seed=3)
    # Every row the same logits, at temperature 1: the tokens of many seeds
    # and rows are draws of one softmax.
    sharding = jax.sharding.NamedSharding(mesh, P("d"))
    xs = np.asarray(x).reshape(n, m, k)
    xs[:] = xs[:, :1]
    x = jax.device_put(jnp.asarray(xs.reshape(n * m, k)), sharding)
    logits = _logits(mesh, n, x, w, ranks, m, v)[0].astype(np.float64)
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    temps = np.ones((m, 1), np.float32)
    counts = np.zeros(n * v)
    draws = 0
    for seed in range(64):
        _, tokens = _sample(mesh, n, x, w, ranks, temps, seed)
        np.add.at(counts, tokens, 1)
        draws += m
    top = np.argsort(probs)[::-1][:20]
    expected = probs[top] * draws
    # Chi-square over the 20 likeliest tokens and the rest.
    obs = np.append(counts[top], draws - counts[top].sum())
    exp = np.append(expected, draws - expected.sum())
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    assert chi2 < 50.0, chi2  # 20 dof: p ~ 2e-4


def test_reference_noise_is_gumbel():
    g = lms.reference_noise(11, 32, np.arange(65536)).ravel().astype(np.float64)
    assert np.all(np.isfinite(g))
    assert abs(g.mean() - 0.5772157) < 0.01
    assert abs(g.var() - np.pi**2 / 6) < 0.03


def test_supported():
    assert lms.supported(8, 16, 16384, 12288)
    assert lms.supported(8, 32, 16384, 12288)
    assert not lms.supported(8, 48, 16384, 12288)
    assert not lms.supported(8, 16, 1000, 12288)
