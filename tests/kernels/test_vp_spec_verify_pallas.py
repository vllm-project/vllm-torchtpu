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
"""The vector kernels of the vocabulary-parallel verify.

vp_topp_cand_mass: the threshold search compares these masses with top_p.
Against float64 they must sit within f32 accumulation error, a bound tight
enough that a `>` in place of `>=` fails it.

vp_post_topp_race_and_mass: the draft probability, kept mass and exponential
race against a NumPy reference that draws the same Threefry-2x32-20 uniforms;
the race winner must match exactly, and a key off by one must not."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import vp_spec_verify_pallas as vp

LANE = vp.LANE

# Pallas TPU kernel (no CPU interpret mode): off the CPU unit-test lane.
pytestmark = pytest.mark.tpu_test

RTOL = 2e-6


def _inputs(m, n_pad, num_cand, seed=0):
    rng = np.random.default_rng(seed)
    logits = rng.standard_normal((m, n_pad)) * 3.0
    p = np.exp(logits - logits.max(-1, keepdims=True))
    p = (p / (8.0 * p.sum(-1, keepdims=True))).astype(np.float32)
    # Thresholds on element values, so `>=` and `>` keep different sets.
    q = np.sort(p, axis=-1)
    cols = np.linspace(n_pad // 2, n_pad - 2, num_cand).astype(int)
    return jnp.asarray(p), jnp.asarray(q[:, cols].T)


def _f64(p, thr):
    p = np.asarray(p, np.float64)
    return np.stack(
        [np.where(p >= t[:, None], p, 0.0).sum(-1) for t in np.asarray(thr)]
    )


def _masses(p, thr):
    return np.asarray(vp.vp_topp_cand_mass(p, thr))


# n_pad 19456: the GLM-5.2 shard at TP8. 96 rows: the served decode bucket.
@pytest.mark.parametrize("m", [5, 96])
@pytest.mark.parametrize("n_pad", [256, 1280, 19456])
@pytest.mark.parametrize("num_cand", [1, 7, 15])
def test_cand_mass_matches_float64(m, n_pad, num_cand):
    p, thr = _inputs(m, n_pad, num_cand)
    np.testing.assert_allclose(_masses(p, thr), _f64(p, thr), rtol=RTOL)


def test_cand_mass_at_the_largest_shape():
    # The longest unrolled row and the most candidates the wrapper admits.
    p, thr = _inputs(96, vp.MAX_N_PAD, vp.MAX_CAND)
    np.testing.assert_allclose(_masses(p, thr), _f64(p, thr), rtol=RTOL)


def test_float64_check_rejects_a_strict_compare():
    p, thr = _inputs(96, 19456, 7)
    strict = _masses(p, jnp.nextafter(thr, jnp.inf))
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(strict, _f64(p, thr), rtol=RTOL)


_ROTS = (13, 15, 26, 6, 17, 29, 16, 24)
_U32 = np.uint64(0xFFFFFFFF)


def _threefry(rows, ctr, k0, k1, k2):
    x0, x1, ks = (rows + k0) & _U32, (ctr + k1) & _U32, (k0, k1, k2)
    for r in range(20):
        rot = np.uint64(_ROTS[r & 7])
        x0 = (x0 + x1) & _U32
        x1 = (((x1 << rot) & _U32) | (x1 >> (np.uint64(32) - rot))) ^ x0
        if r & 3 == 3:
            s = (r + 1) >> 2
            x0 = (x0 + ks[s % 3]) & _U32
            x1 = (x1 + ks[(s + 1) % 3] + np.uint64(s)) & _U32
    return [((x >> np.uint64(8)) * 2.0**-24).astype(np.float32) for x in (x0, x1)]


def _race_reference(p, thr, excl, key, meta):
    m, n_pad = p.shape
    key = key.astype(np.int64) & 0xFFFFFFFF
    k0 = np.uint64(((key[0] << 9) & 0xFFFFFFFF) ^ key[1])
    k1 = np.uint64(((key[2] << 9) & 0xFFFFFFFF) ^ key[3])
    k2 = np.uint64(int(k0) ^ int(k1) ^ 0x1BD11BDA)
    ctr0 = (int(meta[1]) // int(meta[2])) * (n_pad // 2)
    rows = np.broadcast_to(np.arange(m, dtype=np.uint64)[:, None], (m, LANE))
    u = np.zeros((m, n_pad), np.float32)
    for c in range(0, n_pad, 2 * LANE):
        ctr = np.uint64(ctr0 + c // 2) + np.arange(LANE, dtype=np.uint64)[None, :]
        u[:, c : c + LANE], u[:, c + LANE : c + 2 * LANE] = _threefry(
            rows, np.broadcast_to(ctr, (m, LANE)), k0, k1, k2
        )
    cols = np.arange(n_pad)[None, :]
    kept = (cols < meta[0]) & (p >= thr[:, None])
    is_excl = cols == excl[:, None]
    p64 = p.astype(np.float64)
    tiny = np.finfo(np.float32).tiny
    u64 = np.clip(u, tiny, np.float32(1 - np.finfo(np.float32).eps)).astype(np.float64)
    score = np.where(kept & ~is_excl, p64, 0.0) / (-np.log(u64) + tiny)
    score = np.where(cols < meta[0], score, -np.inf)
    win = np.argmax(score, -1)
    return (
        np.where(kept & is_excl, p64, 0.0).sum(-1),
        np.where(kept, p64, 0.0).sum(-1),
        score[np.arange(m), win],
        win + int(meta[1]),
    )


def _race_inputs(m, n_pad, seed):
    rng = np.random.default_rng(seed)
    num_org = n_pad - 96
    logits = rng.standard_normal((m, n_pad)) * 3.0
    logits[:, num_org:] = -np.inf
    p = np.exp(logits - logits.max(-1, keepdims=True))
    p = (p / (8.0 * p.sum(-1, keepdims=True))).astype(np.float32)
    thr = np.sort(p, -1)[:, n_pad - 200].astype(np.float32)
    thr[::7] = -np.inf  # rows with top_p >= 1 keep every column
    excl = rng.integers(-1, num_org, m).astype(np.int32)
    key = rng.integers(0, 2**22, 4).astype(np.int32)
    meta = np.array([num_org, num_org * 3, n_pad], np.int32)
    return p, thr, excl, key, meta


@pytest.mark.parametrize("m,n_pad", [(96, 19456), (5, 1280)])
def test_race_matches_the_numpy_race(m, n_pad):
    args = _race_inputs(m, n_pad, seed=m)
    got = np.asarray(vp.vp_post_topp_race_and_mass(*map(jnp.asarray, args)))
    draft, mass, race_max, race_id = _race_reference(*args)
    np.testing.assert_allclose(got[:, 0], draft, rtol=RTOL)
    np.testing.assert_allclose(got[:, 1], mass, rtol=RTOL)
    np.testing.assert_allclose(got[:, 2], race_max, rtol=1e-5)
    np.testing.assert_array_equal(got[:, 3].astype(np.int64), race_id)


def test_race_reference_rejects_another_key():
    p, thr, excl, key, meta = _race_inputs(96, 19456, seed=3)
    got = np.asarray(
        vp.vp_post_topp_race_and_mass(*map(jnp.asarray, (p, thr, excl, key + 1, meta)))
    )
    assert np.any(
        got[:, 3].astype(np.int64) != _race_reference(p, thr, excl, key, meta)[3]
    )
