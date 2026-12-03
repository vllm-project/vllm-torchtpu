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
"""The selection MK draft step 0 hands to the loop steps
(VLLM_TPU_MK_DRAFT_FRESH_SELECTION)."""

import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.megakernel_runtime.qwen38_draft_selection import carried_selection

T, RATIO, BUDGET, KU, REQS = 4, 4, 8, 256, 16
WIDTH = BUDGET * RATIO + RATIO - 1


def _sel(rng, groups_per_row):
    """Each request's rows select random groups; the union ids ascending, the row codes
    (bit t: row t), zeros past the union."""
    sel = np.zeros((REQS, 2 * KU), np.int32)
    rows = []
    for q in range(REQS):
        picks = [set(rng.choice(200, groups_per_row, replace=False)) for _ in range(T)]
        union = sorted(set().union(*picks))
        sel[q, : len(union)] = union
        sel[q, KU : KU + len(union)] = [
            sum(1 << t for t in range(T) if g in picks[t]) for g in union
        ]
        rows.append(picks)
    return sel, rows


def _carried(sel, draft_rows, context=None, positions=None):
    if context is None:  # every row at the step's first position: no group completed
        context = np.full(REQS, 4 * 1000, np.int32)
        positions = np.repeat(context, T)
    out = carried_selection(
        jnp.asarray(sel),
        jnp.asarray(draft_rows),
        jnp.asarray(positions),
        jnp.asarray(context),
        T=T,
        ratio=RATIO,
        budget=BUDGET,
        width=WIDTH,
    )
    return np.asarray(out)


def test_each_slot_takes_its_rows_groups_ascending():
    rng = np.random.default_rng(0)
    sel, picks = _sel(rng, BUDGET)
    draft_rows = np.array([q * T + (q * 3) % T for q in range(12)] + [-1] * 4, np.int32)
    # The kernel's requests (12) are fewer than the request slots (16).
    out = _carried(sel[:12], draft_rows, np.full(12, 4000, np.int32), np.full(48, 4000))
    assert out.shape == (16, WIDTH)
    for i, r in enumerate(draft_rows):
        if r < 0:
            assert (out[i] == -1).all()
            continue
        want = sorted(picks[r // T][r % T])
        groups = out[i, : BUDGET * RATIO : RATIO]
        assert (groups % RATIO == 0).all()
        assert groups.tolist() == [g * RATIO for g in want]
        np.testing.assert_array_equal(
            out[i, : BUDGET * RATIO].reshape(BUDGET, RATIO) - groups[:, None],
            np.broadcast_to(np.arange(RATIO), (BUDGET, RATIO)),
        )
        assert (out[i, BUDGET * RATIO :] == -1).all()


def test_short_rows_pad_and_long_rows_keep_the_budget():
    rng = np.random.default_rng(1)
    for n in (3, BUDGET + 2):
        sel, picks = _sel(rng, n)
        draft_rows = np.arange(16, dtype=np.int32) * T + 1
        out = _carried(sel, draft_rows)
        for i, r in enumerate(draft_rows):
            want = sorted(picks[r // T][r % T])[:BUDGET]
            groups = out[i, : BUDGET * RATIO : RATIO]
            got = [int(g) // RATIO for g in groups if g >= 0]
            assert got == want
            assert (groups[len(want) :] == -1).all()


def test_the_group_the_step_completed_follows_the_pool_groups():
    """A row past the end of the group its step started in completed that group,
    which the union (pool-path groups only) lacks: it follows the row's groups while
    the budget has room."""
    rng = np.random.default_rng(2)
    sel, picks = _sel(rng, BUDGET - 1)
    context = np.full(REQS, 4 * 1000 + 2, np.int32)  # the step starts mid group 1000
    positions = np.repeat(context, T) + np.tile(np.arange(T), REQS)
    draft_rows = np.arange(16, dtype=np.int32) * T + np.arange(16) % T
    out = _carried(sel, draft_rows, context, positions)
    for i, r in enumerate(draft_rows):
        want = sorted(picks[r // T][r % T])
        if positions[r] + 1 >= 4 * 1001:  # rows 2 and 3 complete group 1000
            want = want + [1000]
        got = [int(g) // RATIO for g in out[i, : BUDGET * RATIO : RATIO] if g >= 0]
        assert got == want, (i, r)
    full, _ = _sel(rng, BUDGET)  # no room: the row's own groups stay
    out = _carried(full, draft_rows, context, positions)
    assert (out[:, : BUDGET * RATIO : RATIO] != 4000).all()


def test_wide_unions_and_large_group_ids():
    """Unions over several 128-lane chunks and group ids past one byte (the served
    shapes: 4 rows x 512 groups in 2048 lanes, ids up to 2**16)."""
    rng = np.random.default_rng(4)
    t_, budget, ku, reqs = 4, 512, 2048, 16
    sel = np.zeros((reqs, 2 * ku), np.int32)
    picks = []
    for q in range(reqs):
        base = rng.choice(65000, 700, replace=False)
        rows = [
            set(rng.choice(base, rng.integers(1, budget + 1), replace=False))
            for _ in range(t_)
        ]
        union = sorted(set().union(*rows))
        sel[q, : len(union)] = union
        sel[q, ku : ku + len(union)] = [
            sum(1 << t for t in range(t_) if g in rows[t]) for g in union
        ]
        picks.append(rows)
    draft_rows = np.array([q * t_ + (q * 5) % t_ for q in range(reqs)], np.int32)
    context = np.full(reqs, 4 * 70000, np.int32)
    out = np.asarray(
        carried_selection(
            jnp.asarray(sel),
            jnp.asarray(draft_rows),
            jnp.asarray(np.repeat(context, t_)),
            jnp.asarray(context),
            T=t_,
            ratio=4,
            budget=budget,
            width=budget * 4 + 3,
        )
    )
    for i, r in enumerate(draft_rows):
        want = sorted(picks[r // t_][r % t_])
        got = [int(g) // 4 for g in out[i, : budget * 4 : 4] if g >= 0]
        assert got == want, (i, len(got), len(want))


def test_more_kernel_requests_than_slots():
    """A capacity below the kernel's request rows (M // T is at least 4): the rows past
    the slots are padding and are dropped."""
    rng = np.random.default_rng(5)
    sel, picks = _sel(rng, BUDGET)
    draft_rows = np.array([1, 6, -1], np.int32)
    out = np.asarray(
        carried_selection(
            jnp.asarray(sel),
            jnp.asarray(draft_rows),
            jnp.asarray(np.full(64, 4000)),
            jnp.asarray(np.full(REQS, 4000, np.int32)),
            T=T,
            ratio=RATIO,
            budget=BUDGET,
            width=WIDTH,
        )
    )
    assert out.shape == (3, WIDTH) and (out[2] == -1).all()
    for i in (0, 1):
        r = draft_rows[i]
        got = [int(g) // RATIO for g in out[i, : BUDGET * RATIO : RATIO] if g >= 0]
        assert got == sorted(picks[r // T][r % T])
