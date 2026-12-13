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
"""q38 UAISSUE: cheap, exact union-walk DMA descriptors for the whole step.

`VLLM_TPU_MK_UNION_ISSUE` selects the indexed block option `union_issue`, served by
the lean class (`qsa_full_lean`):

* level 1, stage (a): the union walk reads physical micro-page ids (`wholephys`'s
  recipe, `union_attn.physical_ids`), but instead of a per-request table-row DMA on
  the request's critical path, every QSA layer copies the main-table columns a union
  id can address (`slab_cols`) of every request into a VMEM slab once, issued with
  the layer's table windows and waited before the first request.
* level 2, stages (a) + (b): the walk's copies use flat micro-page source rows, the
  slot's ring base and semaphore taken once per tile, no copies for the last tile's
  padded slots, and one wait sized to the bytes the tile's live copies move.

Exact: every scored ring row receives the same bytes; the last tile's padded rows
are left unwritten and are masked before any arithmetic reaches the output.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.core.modules.qsa_attn.block import MICRO, TILE

LEVELS = (0, 1, 2)  # off, stage (a), stages (a) + (b)
GROUPS = TILE // MICRO  # copies per ring tile (`union_attn.GROUPS_PER_TILE`)


def slab_cols(max_groups: int, per_page: int, dcp: int, pps: int) -> int:
    """Main-table columns a union id `v < max_groups` can address (a column covers
    `per_page * dcp` groups), 128-lane aligned, at most `pps`."""
    assert per_page & (per_page - 1) == 0 and dcp & (dcp - 1) == 0, (per_page, dcp)
    need = -(-max_groups // (per_page * dcp))
    assert need <= pps, ("the main table cannot address max_groups", need, pps)
    return min(pps, -(-need // 128) * 128)


def slab_width(pps: int, dcp: int) -> int:
    """Slab columns allocated per request: `pps / dcp`, 128-lane aligned, at most
    `pps`. Planned before the pool is seen; `slab_cols <= slab_width` holds for pool
    pages of >= 128 tokens (asserted when the layer is traced)."""
    need = -(-pps // max(dcp, 1))
    return min(pps, -(-need // 128) * 128)


def slab_copy(mtab: Any, o: Any, cols: int, slab: Any, sem: Any) -> Any:
    """Layer `o`'s main-table rows of every request, columns `[0, cols)`, in one DMA
    into `slab [nreq, width]` (`mtab [layers, nreq, pps]` in HBM)."""
    return pltpu.make_async_copy(
        mtab.at[o, :, pl.ds(0, cols)], slab.at[:, pl.ds(0, cols)], sem
    )


def prep(
    *,
    nreq: int,
    union_ids: Any,
    n_union: Any,
    slab: Any,
    cols: int,
    per_page: int,
    dcp: int,
    pv: Any,
) -> None:
    """Every request's union ids (`union_ids(q)` `[1, KU]` ref) -> physical micro-page
    ids in `pv[q]`, against its slab row bounded to `cols` lanes (requests unrolled,
    so slab and id rows are static sublane slices)."""
    for q in range(nreq):
        phys_ids(
            union_ids(q),
            slab[q : q + 1, 0:cols],
            n_union(q),
            per_page,
            dcp,
            pv.at[pl.ds(q, 1)],
        )


def phys_ids(src: Any, tab: jax.Array, n_u: Any, per_page: int, dcp: int, dst: Any):
    """Union ids `src [1, KU]` -> physical micro-page ids in `dst [1, KU]` for every
    slot a tile reads, against the request's slab row `tab [1, cols]`."""
    from . import union_attn as ua

    tab_t = ua.transpose_page_table(tab) if ua._row52b_fast_enabled() else None

    def chunk(c: Any, carry: Any) -> Any:
        lo = pl.multiple_of(c * 128, 128)
        dst[:, pl.ds(lo, 128)] = ua.physical_ids(
            src[:, pl.ds(lo, 128)], tab, per_page, dcp, tab_t=tab_t
        )
        return carry

    jax.lax.fori_loop(0, (n_u + 127) // 128, chunk, 0)


class When:
    """A copy that starts (and waits) only when the traced `pred` holds; it keeps
    the descriptor interface (`start` / `wait`)."""

    def __init__(self, cp: Any, pred: Any) -> None:
        self.cp, self.pred = cp, pred

    def start(self) -> None:
        pl.when(self.pred)(self.cp.start)

    def wait(self) -> None:
        pl.when(self.pred)(self.cp.wait)


def fast_copies(
    *,
    pool: Any,
    ring: Any,
    sems: Any,
    ids: Any,
    t: Any,
    s: Any,
    n_union: Any,
    interpret: bool,
) -> list[Any]:
    """Stage (b): tile `t`'s copies into ring slot `s` from physical micro-page ids
    (`ids` SMEM `[1, KU + 128]`): one row slice of the ids, the slot's ring base and
    semaphore once, flat micro-page source rows `v * MICRO` of the pool viewed as
    `[pages * page_tokens, ...]`, and copy `j` only while `t * 64 + j < n_union`.
    Interpret mode has no ref reshape, so there the same rows are addressed as
    `(v >> shift, (v & (per_page - 1)) * MICRO)`."""
    per_page = pool.shape[1] // MICRO
    assert per_page & (per_page - 1) == 0, per_page
    shift = per_page.bit_length() - 1
    base = t * GROUPS
    row = ids.at[0, pl.ds(base, GROUPS)]
    dst, sem = ring.at[s], sems.at[s]
    live = n_union - base
    flat = (
        None
        if interpret
        else pool.reshape(pool.shape[0] * pool.shape[1], *pool.shape[2:])
    )
    out = []
    for j in range(GROUPS):
        v = row[j]
        if flat is None:
            src = pool.at[v >> shift, pl.ds((v & (per_page - 1)) * MICRO, MICRO)]
        else:
            src = flat.at[pl.ds(pl.multiple_of(v * MICRO, MICRO), MICRO)]
        out.append(
            When(
                pltpu.make_async_copy(src, dst.at[pl.ds(j * MICRO, MICRO)], sem),
                j < live,
            )
        )
    return out


def fast_wait(*, ring: Any, sems: Any, t: Any, s: Any, n_union: Any) -> None:
    """Stage (b): one wait on slot `s` sized to the bytes tile `t`'s live copies
    move (`min(n_union - 64 t, 64)` micro pages)."""
    rows = jnp.clip(n_union - t * GROUPS, 0, GROUPS) * MICRO
    view = ring.at[s, pl.ds(0, rows)]
    pltpu.make_async_copy(view, view, sems.at[s]).wait()
