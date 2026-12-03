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
"""The selection MK draft step 0 hands to the MTP draft's loop steps
(VLLM_TPU_MK_DRAFT_FRESH_SELECTION)."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp


def carried_selection(
    sel: Any,
    rows: Any,
    positions: Any,
    context: Any,
    *,
    T: int,
    ratio: int,
    budget: int,
    width: int,
) -> Any:
    """The loop steps' carried selection rows `[W, width]` from draft step 0's
    `sel [requests, 2 * KU]` (`SEL_OUT`: union ids, then row codes) and `rows [W]`, each
    request slot's last verified row among the step's `T`-row requests (< 0: no
    request; its slot gets -1 throughout). Slot i is request i (a uniform verify step:
    request i holds rows `[i * T, (i + 1) * T)`), so its union is row i of `sel`, read
    without a gather (XLA lowers a vector-indexed row gather to a loop of slices).
    Slot i takes the groups its row selected,
    ascending, in `qsa_rpa.selected_tokens`' layout (group g at columns
    `[j * ratio, (j + 1) * ratio)` as `g * ratio + k`; -1 past them), which
    `pooled_qsa.shared_blocks` reads. The union holds pool-path groups only (those
    complete before the step, `context [requests]`): the group the step's own rows
    completed up to the row (`positions [rows]`), which the kernel attends outside the
    union, follows them while the budget has room: a row's selection fills the budget
    across the pool and that group, so room means the kernel picked it. At most one
    group completes inside a step of `T <= ratio` rows."""
    assert ratio >= T, (T, ratio)
    KU, W = sel.shape[1] // 2, rows.shape[0]
    # Kernel request rows past the slots are padding (real requests fit the slots).
    sel = sel[:W]
    sel = jnp.pad(sel, ((0, W - len(sel)), (0, 0)))
    context = context[:W]  # the runner's request rows: slot i's context is row i
    context = jnp.pad(context, (0, W - len(context)))
    r = jnp.maximum(rows, 0)
    ids, codes = sel[:, :KU], sel[:, KU:]
    picked = (jnp.right_shift(codes, (r % T)[:, None]) & 1) == 1
    keep = picked & (rows >= 0)[:, None]
    # Compaction on the MXU, with no scatter, cumsum or lane gather (XLA lowers a 2-D
    # scatter and a cumsum to loops): running counts per 128-lane chunk by a triangular
    # matmul, slot j's chunk by comparing it with the chunk ends, the chunk's lanes by a
    # one-hot matmul (values split into bytes: exact in BF16), then the lane where the
    # count reaches j + 1.
    C = KU // 128
    k3 = keep.reshape(W, C, 128).astype(jnp.bfloat16)
    tri = (jnp.arange(128)[:, None] <= jnp.arange(128)[None, :]).astype(jnp.bfloat16)
    inner = jnp.einsum("wcl,lm->wcm", k3, tri, preferred_element_type=jnp.float32)
    upper = (jnp.arange(C)[:, None] <= jnp.arange(C)[None, :]).astype(jnp.bfloat16)
    ends = jnp.einsum(  # [W, C]: counts through each chunk (chunk counts <= 128: exact)
        "wc,cd->wd",
        inner[:, :, -1].astype(jnp.bfloat16),
        upper,
        preferred_element_type=jnp.float32,
    )
    count = jnp.minimum(ends[:, -1], budget).astype(jnp.int32)
    j = jnp.arange(budget, dtype=jnp.int32)
    chunk = jnp.sum(ends[:, None, :] <= j[None, :, None], axis=-1)  # [W, budget]
    pick = (chunk[..., None] == jnp.arange(C)[None, None]).astype(jnp.bfloat16)
    before = jnp.sum(pick.astype(jnp.float32) * (ends - inner[:, :, -1])[:, None], -1)

    def lanes(x):  # [W, C, 128] ints < 2**16 -> slot j's chunk row [W, budget, 128]
        hi, lo = x // 256, x % 256
        halves = [
            jnp.einsum(
                "wjc,wcl->wjl",
                pick,
                v.astype(jnp.bfloat16),
                preferred_element_type=jnp.float32,
            )
            for v in (hi, lo)
        ]
        return halves[0] * 256 + halves[1]

    seen = lanes(inner.astype(jnp.int32)) + before[..., None]  # global running counts
    hit = (seen == (j + 1)[None, :, None]) & (lanes(keep.reshape(W, C, 128)) > 0)
    gid = lanes(ids.reshape(W, C, 128))
    groups = jnp.sum(jnp.where(hit, gid, 0), axis=-1).astype(jnp.int32)
    groups = jnp.where(j[None] < count[:, None], groups, -1)
    new = context // ratio  # the first group not in the pool before the step
    fresh = (rows >= 0) & ((positions[r] + 1) // ratio > new) & (count < budget)
    groups = jnp.where(
        fresh[:, None] & (j[None] == count[:, None]), new[:, None], groups
    )
    tokens = jnp.where(
        groups[..., None] >= 0,
        groups[..., None] * ratio + jnp.arange(ratio, dtype=jnp.int32),
        -1,
    ).reshape(W, budget * ratio)
    return jnp.pad(tokens, ((0, 0), (0, width - budget * ratio)), constant_values=-1)
