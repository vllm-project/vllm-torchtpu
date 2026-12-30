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
"""CPU interpret parity tests for the Pallas VMEM EPLB LUT kernel."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.kernels.eplb_to_slots import eplb_to_slots
from vllm_torchtpu.layers.adapter import expert_placement


def test_eplb_to_slots_max_reps_1_perm_parity():
    perm = jnp.array([3, 1, 0, 2, 7, 5, 4, 6], dtype=jnp.int32)
    slot_table = perm[:, None]
    rep_counts = jnp.ones_like(perm)
    topk_ids = jnp.array([[0, -1, 3, 7], [2, 9, 4, -5]], dtype=jnp.int32)
    got = eplb_to_slots(topk_ids, slot_table, rep_counts, interpret=True)
    assert got.tolist() == [[3, -1, 2, 6], [0, -1, 7, -5]]

    # Multi-chunk (512 experts, 4x128 lane chunks) parity incl. out-of-range.
    perm512 = jnp.roll(jnp.arange(512, dtype=jnp.int32), 37)
    ids512 = jnp.array([[0, 127, 128, 255, 511, 512, -1, 300]], dtype=jnp.int32)
    got512 = eplb_to_slots(
        ids512, perm512[:, None], jnp.ones_like(perm512), interpret=True
    )
    expected512 = [
        int(perm512[i]) if 0 <= i < 512 else (i if i < 0 else -1)
        for i in ids512[0].tolist()
    ]
    assert got512[0].tolist() == expected512


@pytest.mark.parametrize("num_experts,rows,topk", [(256, 17, 8), (512, 1025, 10)])
def test_eplb_to_slots_replicas_match_to_slots(num_experts, rows, topk):
    rng = np.random.default_rng((num_experts, rows))
    max_reps = 5
    rep_counts = rng.integers(1, max_reps + 1, size=(num_experts,), dtype=np.int32)
    slot_table = np.full((num_experts, max_reps), -1, dtype=np.int32)
    for e in range(num_experts):
        slot_table[e, : rep_counts[e]] = rng.choice(
            num_experts + 64, size=int(rep_counts[e]), replace=False
        )
    topk_ids_np = rng.integers(-2, num_experts + 5, size=(rows, topk), dtype=np.int32)
    got = np.asarray(
        eplb_to_slots(
            jnp.asarray(topk_ids_np),
            jnp.asarray(slot_table),
            jnp.asarray(rep_counts),
            interpret=True,
        )
    )
    layer = SimpleNamespace(
        _expert_slot_table=torch.from_numpy(slot_table),
        _expert_rep_counts=torch.from_numpy(rep_counts),
    )
    ref = expert_placement.to_slots(layer, torch.from_numpy(topk_ids_np)).numpy()
    np.testing.assert_array_equal(got, ref)


def test_eplb_to_slots_validates_inputs():
    with pytest.raises(ValueError, match="2-D topk_ids"):
        eplb_to_slots(
            jnp.zeros((4,), dtype=jnp.int32),
            jnp.zeros((8, 1), dtype=jnp.int32),
            jnp.ones((8,), dtype=jnp.int32),
            interpret=True,
        )
    with pytest.raises(ValueError, match="max_reps"):
        eplb_to_slots(
            jnp.zeros((2, 2), dtype=jnp.int32),
            jnp.zeros((8, 128), dtype=jnp.int32),
            jnp.ones((8,), dtype=jnp.int32),
            interpret=True,
        )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "num_experts,rows,topk,max_reps",
    [
        (300, 17, 8, 1),
        (300, 17, 8, 5),
        (300, 1025, 10, 1),
        (300, 1025, 10, 5),
    ],
)
def test_eplb_to_slots_tpu_matches_to_slots(num_experts, rows, topk, max_reps):
    """Run eplb_to_slots on TPU (interpret=False) vs CPU to_slots."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU backend")
    rng = np.random.default_rng((num_experts, rows, max_reps))
    if max_reps == 1:
        rep_counts = np.ones((num_experts,), dtype=np.int32)
        slot_table = rng.permutation(num_experts).astype(np.int32)[:, None]
    else:
        rep_counts = rng.integers(1, max_reps + 1, size=(num_experts,), dtype=np.int32)
        slot_table = np.full((num_experts, max_reps), -1, dtype=np.int32)
        for e in range(num_experts):
            slot_table[e, : rep_counts[e]] = rng.choice(
                num_experts + 64, size=int(rep_counts[e]), replace=False
            )
    topk_ids_np = rng.integers(-2, num_experts + 5, size=(rows, topk), dtype=np.int32)
    fn = jax.jit(
        lambda ids, tbl, rc: eplb_to_slots(ids, tbl, rc, interpret=False),
    )
    got = np.asarray(
        fn(
            jnp.asarray(topk_ids_np),
            jnp.asarray(slot_table),
            jnp.asarray(rep_counts),
        )
    )
    layer = SimpleNamespace(
        _expert_slot_table=torch.from_numpy(slot_table),
        _expert_rep_counts=torch.from_numpy(rep_counts),
    )
    ref = expert_placement.to_slots(layer, torch.from_numpy(topk_ids_np)).numpy()
    np.testing.assert_array_equal(got, ref)
