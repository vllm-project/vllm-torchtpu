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
"""CPU unit tests for selective MoE expert replication and load balancing."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.moe import selective_eplb


def _numpy_diffusion_thresholds(
    counts: np.ndarray,
    replica_shifts: tuple[int, ...],
    *,
    ep_size: int,
    num_primary: int,
    min_tokens: int,
) -> np.ndarray:
    """Independent int64 reference for 8-iter Q8 damped diffusion."""
    counts_2d = counts.astype(np.int64).reshape(ep_size, num_primary)
    num_rep = len(replica_shifts)
    is_hot = np.zeros_like(counts_2d, dtype=bool)
    is_hot[:, :num_rep] = counts_2d[:, :num_rep] >= min_tokens
    frac = np.where(is_hot, 128, 0).astype(np.int64)
    for _ in range(8):
        loads_q8 = np.sum(counts_2d * (256 - frac), axis=1)
        for slot, shift in enumerate(replica_shifts):
            loads_q8 += np.roll(counts_2d[:, slot] * frac[:, slot], shift)
        loads = loads_q8 >> 8
        for slot, shift in enumerate(replica_shifts):
            load0 = loads
            load1 = np.roll(loads, -shift)
            num = (load0 - load1) * 205
            den = load0 + load1 + 1
            step = np.where(num >= 0, num // den, -((-num) // den))
            frac[:, slot] = np.where(
                is_hot[:, slot], np.clip(frac[:, slot] + step, 0, 256), 0
            )
    return frac.astype(np.int32)


@pytest.mark.parametrize(
    ("num_experts", "ep_size", "num_redundant", "expected"),
    [
        (256, 16, 0, (1, 0)),
        (256, 16, 64, (1, 4)),
        (256, 16, 128, (1, 8)),
        (256, 16, 256, (2, 0)),
        (256, 16, 256 * 15, (16, 0)),
        (256, 1, 0, (1, 0)),
    ],
)
def test_resolve_expert_replication(num_experts, ep_size, num_redundant, expected):
    assert (
        selective_eplb.resolve_expert_replication(num_experts, ep_size, num_redundant)
        == expected
    )


@pytest.mark.parametrize(
    ("num_experts", "ep_size", "num_redundant"),
    [
        (256, 16, -1),
        (256, 16, 10),
        (255, 16, 0),
        (256, 0, 0),
        (256, 1, 16),
        (256, 16, 256 * 16),
    ],
)
def test_resolve_expert_replication_rejects_invalid(
    num_experts, ep_size, num_redundant
):
    with pytest.raises(ValueError):
        selective_eplb.resolve_expert_replication(num_experts, ep_size, num_redundant)


def test_selective_replica_shifts_and_owners():
    primary_shifts, extra_shifts = selective_eplb.build_selective_replica_shifts(
        num_experts=256, ep_size=16, extra_slots_per_rank=4
    )
    assert primary_shifts == (0,) * 16
    assert extra_shifts == (1, 3, 5, 7)

    # Odd ep_size // 2 (ep_size=6, half=3) still covers all 5 non-zero shifts.
    odd_half = selective_eplb.build_selective_replica_shifts(
        num_experts=12, ep_size=6, extra_slots_per_rank=1, num_replicas=5
    )
    assert len({row[0] for row in odd_half}) == 6

    owners = selective_eplb.build_replica_owners(
        num_experts=256, ep_size=16, num_replicas=1, extra_slots_per_rank=4
    )
    assert len(owners) == 256
    for expert, ranks in enumerate(owners):
        primary_rank, slot = divmod(expert, 16)
        assert ranks[0] == primary_rank
        if slot < 4:
            assert ranks[1] != primary_rank
        else:
            assert ranks[1] == primary_rank


@pytest.mark.parametrize(
    ("num_replicas", "extra_slots"),
    [(1, 4), (2, 0)],
    ids=["selective", "uniform_r2"],
)
def test_route_replicated_prefill_experts_matches_reference(num_replicas, extra_slots):
    ep_size = 8
    num_primary = 8
    num_experts = ep_size * num_primary
    min_tokens = 16
    rng = np.random.default_rng(7)

    # Skew heavily toward rank 0's leading slots plus some cold and invalid pairs.
    num_tokens, top_k = 256, 4
    topk_ids = rng.integers(0, num_experts, size=(num_tokens, top_k), dtype=np.int32)
    topk_ids[:160, 0] = 0  # hot replicated expert on rank 0
    topk_ids[:120, 1] = 1  # hot replicated expert on rank 0
    topk_ids[:100, 2] = 6  # cold slot when extra_slots == 4, hot when uniform
    topk_weights = rng.uniform(0.1, 1.0, size=(num_tokens, top_k)).astype(np.float32)
    # Inject invalid IDs and zero-weight padded entries.
    topk_ids[0, 3] = -1
    topk_ids[1, 3] = num_experts
    topk_weights[2, 3] = 0.0

    valid = (topk_ids >= 0) & (topk_ids < num_experts) & (topk_weights != 0)
    counts = np.bincount(topk_ids[valid], minlength=num_experts).astype(np.int32)
    shifts = (
        selective_eplb.build_selective_replica_shifts(
            num_experts, ep_size, extra_slots, num_replicas=num_replicas
        )
        if extra_slots > 0
        else selective_eplb.build_replica_shifts(num_experts, ep_size, num_replicas)
    )
    replica_shifts = shifts[1]
    ref_frac = _numpy_diffusion_thresholds(
        counts,
        replica_shifts,
        ep_size=ep_size,
        num_primary=num_primary,
        min_tokens=min_tokens,
    )

    owner_count = np.zeros((num_tokens, top_k), dtype=np.int32)
    replica_hits_e0 = 0
    for rank in range(ep_size):
        got_thresh = np.asarray(
            selective_eplb._prefill_diffusion_smem(
                jnp.asarray(counts),
                replica_shifts,
                jnp.int32(rank),
                ep_size=ep_size,
                num_primary=num_primary,
                min_tokens=min_tokens,
                interpret=True,
            )
        )
        expected_thresh = np.concatenate(
            [
                ref_frac[rank],
                np.array(
                    [
                        ref_frac[(rank - s) % ep_size, slot]
                        for slot, s in enumerate(replica_shifts)
                    ],
                    dtype=np.int32,
                ),
            ]
        )
        np.testing.assert_array_equal(got_thresh, expected_thresh)

        local_ids, masked_w = selective_eplb.route_replicated_prefill_experts(
            jnp.asarray(topk_ids),
            jnp.asarray(topk_weights),
            jnp.int32(rank),
            ep_size=ep_size,
            num_primary=num_primary,
            num_replicas=num_replicas,
            extra_slots_per_rank=extra_slots,
            min_tokens=min_tokens,
            interpret=True,
        )
        local_ids_np = np.asarray(local_ids)
        masked_w_np = np.asarray(masked_w)
        owned = local_ids_np >= 0
        assert np.all(local_ids_np[~owned] == -1)
        assert np.all(masked_w_np[~owned] == 0.0)
        np.testing.assert_array_equal(masked_w_np[owned], topk_weights[owned])
        owner_count += owned.astype(np.int32)

        for t, k in zip(*np.nonzero(owned)):
            slot = int(local_ids_np[t, k])
            if slot < num_primary:
                global_e = rank * num_primary + slot
            else:
                rep_slot = slot - num_primary
                global_e = (
                    (rank - replica_shifts[rep_slot]) % ep_size
                ) * num_primary + rep_slot
                assert counts[global_e] >= min_tokens
                if global_e == 0:
                    replica_hits_e0 += 1
            assert global_e == int(topk_ids[t, k])

    np.testing.assert_array_equal(owner_count, valid.astype(np.int32))
    assert replica_hits_e0 > 0


def test_route_replicated_prefill_experts_rejects_non_two_owners_and_lowers():
    ids = jnp.zeros((8, 2), dtype=jnp.int32)
    weights = jnp.ones((8, 2), dtype=jnp.float32)
    with pytest.raises(NotImplementedError, match="2 owners"):
        selective_eplb.route_replicated_prefill_experts(
            ids,
            weights,
            jnp.int32(0),
            ep_size=8,
            num_primary=8,
            num_replicas=3,
        )

    device = jax.sharding.AbstractDevice(
        device_kind="TPU7x", num_cores=1, platform="tpu"
    )
    mesh = jax.sharding.AbstractMesh((), (), abstract_device=device)
    with jax.sharding.use_abstract_mesh(mesh):
        lowered = (
            jax.jit(
                lambda i, w, r: selective_eplb.route_replicated_prefill_experts(
                    i,
                    w,
                    r,
                    ep_size=16,
                    num_primary=16,
                    num_replicas=1,
                    extra_slots_per_rank=4,
                )
            )
            .trace(ids, weights, jnp.int32(0))
            .lower(lowering_platforms=("tpu",))
        )
    assert "moe_prefill_diffusion_ep16_p16_r4" in lowered.as_text()
