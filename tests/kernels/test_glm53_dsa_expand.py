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
"""CPU tests for prefix-packed pool-to-token expansion with the tail."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.glm53_dsa import kpool

K = kpool.INDEX_KPOOL
P = kpool.INDEX_TOPK_POOLS
W = kpool.topk_buffer_width()


def _reference(pool_ids: np.ndarray, positions: np.ndarray, width: int) -> np.ndarray:
    out = np.full((len(positions), width), -1, np.int64)
    for r, pos in enumerate(positions):
        if pos < 0:
            continue
        visible = (pos + 1) // K
        pools = sorted(int(p) for p in pool_ids[r] if 0 <= p < visible)
        tokens = [K * p + o for p in pools for o in range(K)]
        tokens += list(range(K * visible, pos + 1))
        out[r, : len(tokens)] = tokens
    return out


def _random_selection(rng, pos, n_select=P, hole_fraction=0.1):
    visible = (pos + 1) // K
    n = min(visible, n_select)
    ids = np.full(n_select, -1, np.int64)
    ids[:n] = rng.choice(visible, n, replace=False) if n else []
    # Unordered with interspersed -1, as the SparseCore top-k may emit.
    holes = rng.random(n_select) < hole_fraction
    ids[holes & (np.arange(n_select) >= n - 5)] = -1
    return rng.permutation(ids)


def _expand(ids, positions, width=W):
    return np.asarray(
        kpool.expand_pools_and_append_tail(
            jnp.asarray(ids, jnp.int32), jnp.asarray(positions, jnp.int32), width=width
        )
    )


def test_mixed_batch_prefix_packed():
    rng = np.random.default_rng(0)
    positions = np.array([100, 8192, 8191, 8190, 8189])
    ids = np.stack([_random_selection(rng, p) for p in positions])
    got = _expand(ids, positions)
    np.testing.assert_array_equal(got, _reference(ids, positions, W))
    # Prefix-packed: valid entries form a prefix in every row.
    valid = got >= 0
    assert np.all(valid[:, :-1] >= valid[:, 1:])
    # pos=100: up to 25 visible pools, then the 1-token tail [100].
    n0 = int((ids[0] >= 0).sum())
    assert valid[0].sum() == n0 * K + 1 and got[0, n0 * K] == 100
    # pos=8192: the tail is the single token 8192.
    n = valid[1].sum()
    assert got[1, n - 1] == 8192 and n % K == 1


@pytest.mark.parametrize("pos", [0, 1, 2, 3, 4, 7, 100, 2046, 2047, 2049, 2050])
def test_early_prefill_rows_select_everything(pos):
    """Rows with at most 512 visible pools that select all of them are causal."""
    rng = np.random.default_rng(pos)
    visible = (pos + 1) // K
    ids = np.full(P, -1)
    ids[:visible] = rng.permutation(visible)
    got = _expand(rng.permutation(ids)[None], np.array([pos]))
    np.testing.assert_array_equal(
        got, np.asarray(kpool.causal_token_rows(jnp.asarray([pos]), W))
    )


def test_causal_packed_pools_expand_to_causal_rows():
    """The dense path's packed pools expand to exactly the causal rows."""
    positions = jnp.arange(-1, P * K + K - 1, dtype=jnp.int32)
    packed = kpool.causal_packed_pools(positions, P)
    np.testing.assert_array_equal(
        np.asarray(kpool.expand_packed_pools(packed, positions)),
        np.asarray(kpool.causal_token_rows(positions, W)),
    )


def test_exactly_512_pools_plus_three_tail_tokens():
    rng = np.random.default_rng(1)
    pos = K * 3000 + 2  # 3000 visible pools, tail of 3 tokens.
    ids = rng.choice(3000, P, replace=False)
    got = _expand(ids[None], np.array([pos]))[0]
    assert (got >= 0).sum() == P * K + 3 == 2051
    np.testing.assert_array_equal(got[P * K : P * K + 3], [pos - 2, pos - 1, pos])
    np.testing.assert_array_equal(got[2051:], -1)
    np.testing.assert_array_equal(got[: P * K].reshape(P, K)[:, 0] // K, np.sort(ids))


def test_zero_pools():
    positions = np.array([0, 1, 2, 3, 2000, -1])
    ids = np.full((6, P), -1)
    got = _expand(ids, positions)
    np.testing.assert_array_equal(got[0, :2], [0, -1])
    np.testing.assert_array_equal(got[1, :3], [0, 1, -1])
    np.testing.assert_array_equal(got[2, :4], [0, 1, 2, -1])
    # pos=3 completes pool 0 but none is selected; the tail is empty.
    np.testing.assert_array_equal(got[3], -1)
    # pos=2000: tail is [2000].
    np.testing.assert_array_equal(got[4, :2], [2000, -1])
    np.testing.assert_array_equal(got[5], -1)


def test_invisible_and_padding_ids_are_dropped():
    pos = 50  # 12 visible pools
    ids = np.full(P, -1)
    ids[:5] = [3, 12, 40, 0, 11]  # 12 and 40 are not visible yet.
    got = _expand(ids[None], np.array([pos]))[0]
    expected = [0, 1, 2, 3, 12, 13, 14, 15, 44, 45, 46, 47, 48, 49, 50]
    np.testing.assert_array_equal(got[: len(expected)], expected)
    np.testing.assert_array_equal(got[len(expected) :], -1)


def test_random_batch_jit_and_width():
    rng = np.random.default_rng(2)
    positions = rng.integers(0, 20000, 64)
    positions[:3] = [2050, 2051, 2052]
    ids = np.stack([_random_selection(rng, p, hole_fraction=0.3) for p in positions])
    fn = jax.jit(kpool.expand_pools_and_append_tail, static_argnames=("width", "kpool"))
    got = np.asarray(fn(jnp.asarray(ids, jnp.int32), jnp.asarray(positions, jnp.int32)))
    assert got.shape == (64, 2176) and got.dtype == np.int32
    np.testing.assert_array_equal(got, _reference(ids, positions, W))
    with pytest.raises(ValueError):
        _expand(ids[:1], positions[:1], width=2050)


def test_visible_pools_rule():
    positions = jnp.asarray([0, 3, 4, 99, 8191, 5], jnp.int32)
    seq_lens = jnp.asarray([1, 4, 8, 100, 8192, 3], jnp.int32)
    np.testing.assert_array_equal(
        np.asarray(kpool.visible_pools(positions, seq_lens)), [0, 1, 1, 25, 2048, 0]
    )
