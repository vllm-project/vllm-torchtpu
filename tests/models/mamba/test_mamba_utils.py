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
"""Unit tests for Mamba-2 and Mamba-3 JAX helper utilities."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.mamba.ops.mamba_utils import (
    gather_active_mamba_states,
    pack_active_chunk_initial_states,
    pack_ragged_ssm_chunks,
    run_replicated_shard_map,
    scatter_mamba_states,
)


def test_pack_ragged_ssm_chunks_tight_bounds() -> None:
    """Small bucket bounds static chunk count to <= T (SISO) and <= T//2 (MIMO skip)."""
    num_tokens, max_reqs, chunk_size = 16, 256, 64
    X = jnp.ones((num_tokens, 4, 8), dtype=jnp.float32)
    B = jnp.ones((num_tokens, 2, 8), dtype=jnp.float32)
    C = jnp.ones((num_tokens, 2, 8), dtype=jnp.float32)
    decay = -0.1 * jnp.ones((num_tokens, 4), dtype=jnp.float32)
    qsl_256 = jnp.concatenate(
        [
            jnp.array([0, 6, 16], dtype=jnp.int32),
            jnp.full((max_reqs - 2,), 16, dtype=jnp.int32),
        ]
    )
    dist_256 = jnp.array([0, 2, 2], dtype=jnp.int32)

    X_c, B_c, C_c, decay_c, _, _, _, _ = pack_ragged_ssm_chunks(
        X, B, C, decay, qsl_256, dist_256, chunk_size
    )
    assert X_c.shape == (16, 4, chunk_size, 8)
    assert B_c.shape == C_c.shape == (16, 2, chunk_size, 8)
    assert decay_c.shape == (16, 4, chunk_size)

    X_mimo = jnp.arange(num_tokens * 4 * 2 * 8, dtype=jnp.float32).reshape(
        num_tokens, 4, 2, 8
    )
    B_mimo = jnp.ones((num_tokens, 2, 2, 8), dtype=jnp.float32)
    C_mimo = jnp.ones((num_tokens, 2, 2, 8), dtype=jnp.float32)
    X_c_skip, _, _, _, reset_skip, last_skip, _, _ = pack_ragged_ssm_chunks(
        X_mimo,
        B_mimo,
        C_mimo,
        decay,
        qsl_256,
        dist_256,
        chunk_size,
        compute_dtype=jnp.float32,
        skip_single_token_seqs=True,
    )
    assert X_c_skip.shape == (8, 4, chunk_size * 2, 8)
    assert bool(reset_skip[0]) and bool(reset_skip[1])
    assert int(last_skip[0]) == 0 and int(last_skip[1]) == 1
    np.testing.assert_allclose(
        np.asarray(X_c_skip[0, :, : 6 * 2, :]),
        np.asarray(X_mimo[:6].transpose(1, 0, 2, 3).reshape(4, 12, 8)),
    )
    np.testing.assert_allclose(
        np.asarray(X_c_skip[1, :, : 10 * 2, :]),
        np.asarray(X_mimo[6:16].transpose(1, 0, 2, 3).reshape(4, 20, 8)),
    )


def test_run_replicated_shard_map_rejects_multi_device_mesh() -> None:
    class _FakeTwoCoreMesh:
        size = 2
        shape = {"model": 2}

    with pytest.raises(ValueError, match="single-device worker mesh"):
        run_replicated_shard_map(
            lambda x: (x, x, x),
            _FakeTwoCoreMesh(),  # type: ignore[arg-type]
            jnp.ones((2, 4)),
        )


def test_active_bounded_state_gather_and_scatter() -> None:
    """Verify `gather_active_mamba_states` and `scatter_mamba_states` bounds."""
    pool = jnp.arange(6 * 2 * 4, dtype=jnp.float32).reshape(6, 2, 4)
    safe_slots = jnp.array([3, 1, 5, 2], dtype=jnp.int32)
    # Rows 2 and 3 have `should_read=True` past `num_active=2` and must stay 0.0:
    should_read = jnp.array([True, False, True, True], dtype=bool)
    gathered = gather_active_mamba_states(
        pool, safe_slots, should_read, num_active=jnp.int32(2)
    )
    np.testing.assert_allclose(np.asarray(gathered[0]), np.asarray(pool[3]))
    np.testing.assert_allclose(np.asarray(gathered[1]), 0.0)
    np.testing.assert_allclose(np.asarray(gathered[2:]), 0.0)

    # Fresh prefill (`should_read` all False) returns zeros cleanly:
    gathered_zero = gather_active_mamba_states(
        pool, safe_slots, jnp.zeros((4,), dtype=bool), num_active=jnp.int32(2)
    )
    np.testing.assert_allclose(np.asarray(gathered_zero), 0.0)

    updates = jnp.full((4, 2, 4), -9.0, dtype=jnp.float32)
    slots = jnp.array([4, -1, 0, 2], dtype=jnp.int32)
    valid = jnp.array([True, False, True, True], dtype=bool)
    # `num_active=2` limits updates to rows 0..1 (slots 0 & 2 stay untouched):
    updated = scatter_mamba_states(pool, slots, valid, updates, num_active=jnp.int32(2))
    np.testing.assert_allclose(np.asarray(updated[4]), -9.0)
    np.testing.assert_allclose(np.asarray(updated[0]), np.asarray(pool[0]))
    np.testing.assert_allclose(np.asarray(updated[2]), np.asarray(pool[2]))


@pytest.mark.parametrize(
    ("num_active", "all_active"),
    [(0, False), (1, False), (5, False), (8, False), (8, True)],
)
def test_state_gather_scatter_pack_match_per_row_reference(
    num_active: int, all_active: bool
) -> None:
    """Vectorized state gather/scatter/pack equal a per-row NumPy reference exactly."""
    rng = np.random.default_rng(num_active)
    num_slots, k_cap, max_chunk_seqs = 11, 8, 6
    pool = rng.standard_normal((num_slots, 3, 4, 5)).astype(np.float32)
    slots = rng.permutation(num_slots)[:k_cap].astype(np.int32)
    slots[2] = -1  # an invalid slot must be dropped, not wrapped
    flags = rng.random(k_cap) < 0.7
    updates = rng.standard_normal((k_cap, 3, 4, 5)).astype(np.float32)
    # all_active takes more rows than max_chunk_seqs: the overflow must drop.
    active = np.ones(k_cap, bool) if all_active else rng.random(k_cap) < 0.6

    want_gather = np.zeros((k_cap, 3, 4, 5), np.float32)
    want_scatter = pool.copy()
    want_pack = np.zeros((max_chunk_seqs, 3, 4, 5), np.float32)
    packed = 0
    for i in range(num_active):
        if flags[i]:
            want_gather[i] = pool[max(slots[i], 0)]
            if slots[i] >= 0:
                want_scatter[slots[i]] = updates[i]
        if active[i]:
            if packed < max_chunk_seqs:
                want_pack[packed] = updates[i]
            packed += 1

    n = jnp.int32(num_active)
    got_gather = gather_active_mamba_states(
        jnp.asarray(pool),
        jnp.asarray(np.maximum(slots, 0)),
        jnp.asarray(flags),
        num_active=n,
    )
    got_scatter = scatter_mamba_states(
        jnp.asarray(pool),
        jnp.asarray(slots),
        jnp.asarray(flags),
        jnp.asarray(updates),
        num_active=n,
    )
    got_pack = pack_active_chunk_initial_states(
        jnp.asarray(updates),
        jnp.asarray(active),
        jnp.bool_(True),
        num_active=n,
        max_chunk_seqs=max_chunk_seqs,
    )
    np.testing.assert_array_equal(np.asarray(got_gather), want_gather)
    np.testing.assert_array_equal(np.asarray(got_scatter), want_scatter)
    np.testing.assert_array_equal(np.asarray(got_pack), want_pack)

    no_init = pack_active_chunk_initial_states(
        jnp.asarray(updates),
        jnp.asarray(active),
        jnp.bool_(False),
        num_active=n,
        max_chunk_seqs=max_chunk_seqs,
    )
    np.testing.assert_array_equal(np.asarray(no_init), 0.0)
