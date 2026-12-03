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
"""TPU_MOE_ONEHOT_GATHER_MATERIALIZE_TOKENS: the EP one-hot permute reads
materialized hidden rows at the listed token counts, with the same values."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.layers.core import fused_moe_gmm

TOPK, LOCAL_EXPERTS, HIDDEN = 4, 19, 256


def _inputs(num_tokens, seed):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, 4 * LOCAL_EXPERTS, (num_tokens, TOPK))
    local_ids = np.where(ids < LOCAL_EXPERTS, ids, -1).astype(np.int32)
    weights = rng.random((num_tokens, TOPK)).astype(np.float32)
    hidden = rng.standard_normal((num_tokens, HIDDEN)).astype(np.float32)
    hidden[1, 3] = np.nan  # zeroed by the permute in both arms
    hidden[2, 5] = np.inf
    return (
        jnp.asarray(hidden, jnp.bfloat16),
        jnp.asarray(local_ids),
        jnp.asarray(weights),
    )


def _run(hidden, ids, weights):
    return jax.jit(
        lambda h, i, w: fused_moe_gmm.prepare_routed_gmm_inputs(
            h,
            i,
            w,
            local_num_experts=LOCAL_EXPERTS,
            topk=TOPK,
            use_ep=True,
            use_sparse_core=True,
            onehot_moe_permute_threshold=4096,
            skip_padded_tokens=True,
        )
    )(hidden, ids, weights)


@pytest.mark.parametrize("num_tokens", [8, 16, 24])
@pytest.mark.parametrize("counting_sort", [True, False])
def test_materialized_rows_same_values(monkeypatch, num_tokens, counting_sort):
    monkeypatch.setattr(fused_moe_gmm, "_BOUNDED_ONEHOT", False)
    if not counting_sort:
        monkeypatch.setattr(
            fused_moe_gmm,
            "_counting_sort_positions",
            lambda *a, **kw: (None, None, None),
        )
    args = _inputs(num_tokens, seed=num_tokens)
    monkeypatch.setattr(fused_moe_gmm, "_GATHER_MATERIALIZE_TOKENS", frozenset())
    base = _run(*args)
    monkeypatch.setattr(
        fused_moe_gmm, "_GATHER_MATERIALIZE_TOKENS", frozenset({num_tokens})
    )
    got = _run(*args)
    assert len(base) == len(got)
    for b, g in zip(base, got):
        np.testing.assert_array_equal(np.asarray(b), np.asarray(g))
    assert bool(jnp.all(jnp.isfinite(got[0])))


def test_materialize_lowers_barrier_only_at_listed_tokens(monkeypatch):
    monkeypatch.setattr(fused_moe_gmm, "_BOUNDED_ONEHOT", False)
    monkeypatch.setattr(fused_moe_gmm, "_GATHER_MATERIALIZE_TOKENS", frozenset({16}))
    for num_tokens, want in ((16, True), (8, False)):
        h, i, w = _inputs(num_tokens, seed=1)
        text = (
            jax.jit(
                lambda h, i, w: fused_moe_gmm.prepare_routed_gmm_inputs(
                    h,
                    i,
                    w,
                    local_num_experts=LOCAL_EXPERTS,
                    topk=TOPK,
                    use_ep=True,
                    use_sparse_core=True,
                    onehot_moe_permute_threshold=4096,
                )[0]
            )
            .lower(h, i, w)
            .as_text()
        )
        assert ("optimization_barrier" in text) == want, num_tokens
