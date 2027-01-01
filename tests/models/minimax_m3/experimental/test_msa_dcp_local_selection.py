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
"""`msa_dcp.local_selection` (the dcp 1 selection of `msa_attend_dcp`) is
`merge_head_candidates` of one rank's pick-order lists, bit for bit (CPU)."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp

_TOPK, _HEADS = 8, 2


def _lists(seed, num_tokens, num_cols):
    """Each head's picks by `local_candidates` (interpret mode) over scores
    of few distinct values (ties), with forced blocks and short contexts
    (lists ending in -inf misses), packed as `candidates_dcp` packs them."""
    rng = np.random.default_rng(seed)
    pos = jnp.asarray(rng.integers(0, num_cols * 128, num_tokens), jnp.int32)
    packed = []
    for _ in range(_HEADS):
        scores = jnp.asarray(rng.integers(0, 5, (num_tokens, 1, num_cols)), jnp.float32)
        s, b = msa_dcp.local_candidates(
            scores, pos, block_size=128, topk=_TOPK, init_blocks=1,
            local_blocks=1, rank=0, dcp=1, interpret=True,
        )  # fmt: skip
        packed.append(msa_dcp.pack_candidates(s, b))
    return jnp.concatenate(packed, axis=-1)


@pytest.mark.parametrize("num_tokens,num_cols", [(64, 40), (136, 200)])
def test_local_selection_is_the_merge(num_tokens, num_cols):
    cands = np.asarray(_lists(11, num_tokens, num_cols)).copy()
    lists = cands.reshape(num_tokens, _HEADS, 2, _TOPK)
    missing = lists[:, :, 0] == -np.inf
    assert missing.any()  # some short lists
    # A missing pick may carry a block id (a decoded key's, `ClassPicks`).
    lists[:, :, 1][missing] = 7.0
    cands = jnp.asarray(cands)
    want = msa_dcp.merge_head_candidates(cands[None], _TOPK, interpret=True)
    got = msa_dcp.local_selection(cands, _TOPK)
    assert got.dtype == want.dtype and got.shape == want.shape
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_local_selection_needs_pick_order():
    """Lists out of pick order are where the two differ: the merge reorders
    them, the selection keeps them in place."""
    cands = np.asarray(_lists(3, 64, 40)).copy()
    cands[:, [0, 1]] = cands[:, [1, 0]]
    cands[:, [_TOPK, _TOPK + 1]] = cands[:, [_TOPK + 1, _TOPK]]
    cands = jnp.asarray(cands)
    want = msa_dcp.merge_head_candidates(cands[None], _TOPK, interpret=True)
    got = msa_dcp.local_selection(cands, _TOPK)
    assert (np.asarray(got) != np.asarray(want)).any()
