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
"""Static expert relabeling (TPU_MOE_EXPERT_PERMUTATION), host-only.

The relabeling must leave the layer's function unchanged: experts loaded into
their slots plus router rows reordered the same way pick the same experts with
the same weights, and the EP ranks' partial sums add up to the same output.
"""

from __future__ import annotations

import numpy as np
import pytest

from vllm_torchtpu.layers.adapter import moe_permutation as mp

E, EP, H, F, TOPK = 16, 4, 8, 6, 3


def _moe(x, gate, bias, w1, w2, ep):
    """Sigmoid-routed EP MoE: routing bias picks, scores weigh; per-rank
    partial sums over the rank's slots, then the all-reduce."""
    scores = 1.0 / (1.0 + np.exp(-(x @ gate.T)))
    ids = np.argsort(-(scores + bias), axis=-1, kind="stable")[:, :TOPK]
    w = np.take_along_axis(scores, ids, -1)
    w = w / w.sum(-1, keepdims=True)
    local = E // ep
    out = np.zeros_like(x)
    for r in range(ep):
        part = np.zeros_like(x)
        for t in range(x.shape[0]):
            for k in range(TOPK):
                e = ids[t, k]
                if e // local == r:
                    part[t] += w[t, k] * (np.maximum(x[t] @ w1[e], 0) @ w2[e])
        out += part
    return out, ids


def test_relabeled_layer_computes_the_same_function(monkeypatch):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((5, H))
    gate, bias = rng.standard_normal((E, H)), rng.standard_normal(E)
    w1, w2 = rng.standard_normal((E, H, F)), rng.standard_normal((E, F, H))
    perm = [int(s) for s in rng.permutation(E)]
    monkeypatch.setattr(mp, "table", lambda: {7: tuple(perm)})
    name = "model.layers.7.block_sparse_moe"

    w1_p, w2_p = np.empty_like(w1), np.empty_like(w2)
    for e in range(E):
        s = mp.slot(f"{name}.experts.w13_weight", e, E)
        w1_p[s], w2_p[s] = w1[e], w2[e]
    gate_p = mp.rows_to_slots(f"{name}.gate.weight", gate)
    bias_p = mp.rows_to_slots(f"{name}.e_score_correction_bias", bias)

    ref, ids = _moe(x, gate, bias, w1, w2, EP)
    out, ids_p = _moe(x, gate_p, bias_p, w1_p, w2_p, EP)
    np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-12)
    assert (ids_p == np.asarray(perm)[ids]).all()


def test_layers_without_an_entry_keep_checkpoint_order(monkeypatch):
    monkeypatch.setattr(mp, "table", lambda: {3: tuple(reversed(range(E)))})
    rows = np.arange(E)
    assert (
        mp.rows_to_slots("model.layers.4.block_sparse_moe.gate.weight", rows) == rows
    ).all()
    assert mp.slot("model.layers.4.block_sparse_moe.experts.5.w1.weight", 5) == 5
    assert mp.slot("model.layers.3.block_sparse_moe.experts.5.w1.weight", 5) == E - 6
    assert mp.slot("model.norm.weight", 5) == 5


def test_a_model_that_does_not_apply_the_table_is_refused(monkeypatch):
    monkeypatch.setattr(mp, "ENABLED", True)
    monkeypatch.setattr(mp, "_model_applies", False)
    mp.table.cache_clear()
    with pytest.raises(ValueError, match="does not apply"):
        mp.table()


def test_parse_table_rejects_bad_tables():
    with pytest.raises(ValueError, match="not a permutation"):
        mp.parse_table({"L3": [0, 0, 1]})
    with pytest.raises(ValueError, match="L<layer index>"):
        mp.parse_table({"moe0": [0, 1]})


@pytest.mark.parametrize(
    "name",
    [
        "minimax_m31_agentx_perm_r5",
        "minimax_m31_agentx_perm_r6",
        "minimax_m31_agentx_perm_r7",
    ],
)
def test_builtin_minimax_table_is_a_permutation_per_moe_layer(name):
    data = mp._read(f"builtin:{name}")
    table = mp.parse_table(data)
    assert sorted(table) == list(range(3, 60))
    for perm in table.values():
        assert len(perm) == 128
        assert np.bincount(np.asarray(perm) // 16, minlength=8).tolist() == [16] * 8


@pytest.mark.parametrize(
    "name,redundant",
    [
        ("minimax_m31_agentx_perm_r5_rx2", 2),
        ("minimax_m31_agentx_perm_r6_rx2", 2),
        ("minimax_m31_agentx_perm_r5_rx3", 3),
        ("minimax_m31_agentx_perm_r5_rx4", 4),
    ],
)
def test_builtin_minimax_redundant_table_is_valid_per_moe_layer(name, redundant):
    from vllm_torchtpu.layers.adapter import moe_redundant as mr

    data = mr._load_source(f"builtin:{name}")
    assert sorted(int(k[1:]) for k in data) == list(range(3, 60))
    for entry in data.values():
        mr.explicit_placement(128, 8, redundant, entry["rep"])
