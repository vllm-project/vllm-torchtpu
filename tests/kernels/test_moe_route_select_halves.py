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
"""moe_route_select with half-expert units (interpret mode): the whole-expert
kernel's picks and weights, each pick on its two units, and the move walk over
unit copies against a host reference of the same rule."""

import numpy as np
import pytest

pytest.importorskip("jax")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from vllm_torchtpu.kernels import moe_route_select as mrs  # noqa: E402
from vllm_torchtpu.kernels.router_topk import select_values  # noqa: E402
from vllm_torchtpu.layers.adapter import moe_half_experts as mhe  # noqa: E402

EP, LOCAL, REDUNDANT, TOPK, SCALE = 8, 16, 2, 4, 2.0
E = EP * LOCAL


def _picks(logits, bias, padding):
    """The routing chain's picks (test_moe_route_select's chain without the
    replica walk): weights [T, K] bf16, expert slots [T, K] (-1 padded)."""
    scores = jax.nn.sigmoid(logits)
    w, ids = select_values(scores + bias[None, :], scores, TOPK, interpret=True)
    w = np.asarray(w, np.float32)
    total = (w[:, 0:1] + w[:, 2:3]) + (w[:, 1:2] + w[:, 3:4])
    w = w / np.maximum(total, np.float32(1e-20)) * np.float32(SCALE)
    w = np.asarray(jnp.asarray(w).astype(jnp.bfloat16).astype(jnp.float32))
    w = np.where(np.asarray(padding)[:, None] != 0, 0, w)
    return w, np.where(w != 0, np.asarray(ids), -1)


def _plan(seed):
    rng = np.random.default_rng(seed)
    while True:
        b = rng.permutation(E)
        if all(b[p] // LOCAL != p // LOCAL for p in range(E)):
            break
    units = []
    for r in range(EP):
        cand = [u for u in range(2 * E) if u // (2 * LOCAL) != r and u not in units]
        units += [int(u) for u in rng.choice(cand, 2 * REDUNDANT, replace=False)]
    return mhe.build_plan({"b": b.tolist(), "rep": units}, E, EP, REDUNDANT)


def _reference(w, ids, half):
    """The chain's picks ``(w, ids)`` [T, K] on units: A and B routes, the
    native slots, then the move walk over the unit copies in table order."""
    plan = half.units
    t = ids.shape[0]
    units = np.full((t, 2 * TOPK), -1, np.int64)
    for i in range(t):
        for k in range(TOPK):
            if ids[i, k] >= 0:
                units[i, k] = half.a_unit(int(ids[i, k]))
                units[i, k + TOPK] = half.b_unit(int(ids[i, k]))
    hit = sorted({int(u) for u in units.flatten() if u >= 0})
    load = [0] * EP
    for u in hit:
        load[u // plan.local_native] += 1
    phys = np.where(
        units >= 0,
        units // plan.local_native * plan.slots_total + units % plan.local_native,
        -1,
    )
    tab = mhe.moves_table(half).numpy()
    for i in range(len(plan.rep_logical)):
        e, u, p = (int(x) for x in tab[1:, i])
        h, r = u // plan.local_native, p // plan.slots_total
        if u in hit and load[h] > load[r] + 1:
            load[h] -= 1
            load[r] += 1
            phys = np.where(units == u, p, phys)
    return np.concatenate([w, w], 1), phys


@pytest.mark.parametrize("t,seed", [(8, 0), (64, 2)])
def test_halves_match_reference(t, seed):
    rng = np.random.default_rng(seed)
    logits = jnp.asarray(rng.normal(0, 1, (t, E)).astype(np.float32))
    bias = jnp.asarray(rng.normal(0, 0.05, E).astype(np.float32))
    padding = (jnp.arange(t) >= t - t // 4).astype(jnp.int32)
    half = _plan(seed)
    plan = half.units
    w0, ids0 = _picks(logits, bias, padding)
    w, phys = mrs.route_select(
        logits,
        bias,
        padding,
        jnp.asarray(mhe.moves_table(half).numpy()),
        topk=TOPK,
        scale=SCALE,
        ep=EP,
        local=plan.local_native,
        slots=plan.slots_total,
        halves=len(plan.rep_logical),
        interpret=True,
    )
    ref_w, ref_phys = _reference(w0, ids0, half)
    np.testing.assert_array_equal(np.asarray(w, np.float32), ref_w)
    np.testing.assert_array_equal(np.asarray(phys), ref_phys)
    moved = (ref_phys % plan.slots_total >= plan.local_native).sum()
    assert t < 64 or moved > 0  # the walk is exercised


def test_moves_table_layout():
    half = _plan(5)
    tab = mhe.moves_table(half).numpy()
    expert = half.unit_expert()
    assert sorted(expert) == sorted(list(range(E)) * 2)
    for i in range(len(half.units.rep_logical)):
        assert expert[tab[2, i]] == tab[1, i]
        assert (
            tab[3, i] // half.units.slots_total != tab[2, i] // half.units.local_native
        )
