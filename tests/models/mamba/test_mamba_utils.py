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


@pytest.mark.parametrize("num_active", [0, 1, 2, 8, 16])
def test_active_bounded_gather_and_scatter_loop_and_vectorized_parity(
    num_active: int,
) -> None:
    """Exercise both loop (< k_cap // 8) and vectorized (>= k_cap // 8) branches."""
    k_cap = 16
    num_slots = 20
    pool = jnp.arange(num_slots * 2 * 4, dtype=jnp.float32).reshape(num_slots, 2, 4)
    # Assign distinct slots for active rows; include invalid -1 and masked False rows.
    raw_slots = jnp.array(
        [1, 3, -1, 5, 7, 9, 11, 13, 2, 4, 6, 8, 10, 12, 14, 15], dtype=jnp.int32
    )
    safe_slots = jnp.clip(raw_slots, 0, num_slots - 1)
    should_read = jnp.array(
        [i % 3 != 2 and int(raw_slots[i]) >= 0 for i in range(k_cap)], dtype=bool
    )

    gathered = gather_active_mamba_states(
        pool, safe_slots, should_read, num_active=jnp.int32(num_active)
    )
    expected_gather = np.zeros((k_cap, 2, 4), dtype=np.float32)
    pool_np = np.asarray(pool)
    for i in range(num_active):
        if bool(should_read[i]):
            expected_gather[i] = pool_np[int(safe_slots[i])]
    np.testing.assert_allclose(np.asarray(gathered), expected_gather)

    updates = jnp.arange(k_cap * 2 * 4, dtype=jnp.float32).reshape(k_cap, 2, 4) - 50.0
    valid = jnp.array([i % 4 != 1 for i in range(k_cap)], dtype=bool)
    updated = scatter_mamba_states(
        pool, raw_slots, valid, updates, num_active=jnp.int32(num_active)
    )
    expected_pool = pool_np.copy()
    updates_np = np.asarray(updates)
    for i in range(num_active):
        slot = int(raw_slots[i])
        if bool(valid[i]) and 0 <= slot < num_slots:
            expected_pool[slot] = updates_np[i]
    np.testing.assert_allclose(np.asarray(updated), expected_pool)
