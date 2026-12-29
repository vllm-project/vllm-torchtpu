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
"""The model copy's values kernel (`select_values`, served through
TPU_MOE_ROUTER_TOPK_VALUES): the router's biased top-k and its gather of the
unbiased scores, against the torch reference (interpret mode)."""

import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.core.rowmax_topk import rowmax_topk
from vllm_torchtpu.models.minimax_m3.experimental.kernels.router_topk import (
    MAX_BLOCK_ROWS,
    select,
    select_values,
)

EXPERTS = 128
TOPK = 8


def _reference(choice: np.ndarray, values: np.ndarray):
    _, ids = rowmax_topk(torch.from_numpy(choice), TOPK)
    return np.take_along_axis(values, ids.numpy().astype(np.int64), 1), ids.numpy()


@pytest.mark.parametrize("rows", [8, MAX_BLOCK_ROWS + 40])
def test_values_match_biased_topk_and_gather(rows):
    """Last block partial at MAX_BLOCK_ROWS + 40 rows; ties go to the lowest
    id (bias steps of 1/8 make many)."""
    rng = np.random.default_rng(rows)
    scores = rng.random((rows, EXPERTS), dtype=np.float32)
    bias = (rng.integers(0, 4, EXPERTS) / 8).astype(np.float32)
    choice = np.round((scores + bias) * 8) / 8
    w, ids = select_values(jnp.asarray(choice), jnp.asarray(scores), TOPK, True)
    ref_w, ref_ids = _reference(choice, scores)
    np.testing.assert_array_equal(np.asarray(ids), ref_ids)
    np.testing.assert_array_equal(np.asarray(w), ref_w)
    # Same picks as the plain kernel.
    _, plain_ids = select(jnp.asarray(choice), TOPK, True)
    np.testing.assert_array_equal(np.asarray(ids), np.asarray(plain_ids))


def test_rows_without_a_real_maximum_pick_distinct_experts():
    """NaN / -inf rows: k distinct real experts, weights read from `values`
    (never NaN, unlike `select`'s poisoned rows)."""
    rng = np.random.default_rng(0)
    scores = rng.random((8, EXPERTS), dtype=np.float32)
    choice = scores.copy()
    choice[1] = np.nan
    choice[2] = -np.inf
    w, ids = select_values(jnp.asarray(choice), jnp.asarray(scores), TOPK, True)
    ids, w = np.asarray(ids), np.asarray(w)
    for r in (1, 2):
        assert len(set(ids[r].tolist())) == TOPK
        assert ((ids[r] >= 0) & (ids[r] < EXPERTS)).all()
        np.testing.assert_array_equal(w[r], scores[r, ids[r]])
    ref_w, ref_ids = _reference(choice[[0, 3]], scores[[0, 3]])
    np.testing.assert_array_equal(ids[[0, 3]], ref_ids)
    np.testing.assert_array_equal(w[[0, 3]], ref_w)


def test_select_experts_dispatches_biased_values(monkeypatch):
    """`moe_routing.select_experts` with TPU_MOE_ROUTER_TOPK_VALUES (served:
    rowmax + values) picks by the biased scores, weights by the unbiased
    sigmoid scores, through `rowmax_select_values`."""
    pytest.importorskip("torch_tpu")
    from types import SimpleNamespace

    from vllm_torchtpu.models.minimax_m3.experimental import moe_routing

    calls = []
    real = moe_routing.rowmax_select_values

    def spy(scores, values, topk):
        calls.append(topk)
        return real(scores, values, topk)

    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK_VALUES", True)
    monkeypatch.setattr(moe_routing, "rowmax_select_values", spy)
    rows = 6
    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(rows, EXPERTS, generator=gen)
    # A bias that moves the choice: the biased and unbiased top-k differ.
    bias = torch.zeros(EXPERTS)
    bias[-TOPK:] = 10.0
    layer = SimpleNamespace(
        use_grouped_topk=False,
        e_score_correction_bias=bias,
        routed_scaling_factor=1.0,
    )
    weights, ids = moe_routing.select_experts(
        torch.zeros(rows, 4, dtype=torch.bfloat16),
        logits,
        topk=TOPK,
        renormalize=False,
        scoring_fn="sigmoid",
        layer=layer,
        topk_weights_float32=True,
    )
    assert calls == [TOPK]
    scores = torch.sigmoid(logits.float())
    _, want_ids = rowmax_topk(scores + bias, TOPK)
    assert torch.equal(ids, want_ids.to(torch.int32))
    assert set(ids[0].tolist()) == set(range(EXPERTS - TOPK, EXPERTS))
    torch.testing.assert_close(weights, scores.gather(-1, want_ids.long()))
