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
"""Per-request union attention: a request's `T` verify rows read one union of their
selections.

`attend_row` streams every row's own selected groups, so the `T` rows of a request read
their
shared groups `T` times. Here the request's pool-path selections are merged into one
ascending
union of groups, each tagged with a `T`-bit code (bit `t`: row `t` selected it); the
union is
streamed once through the ring and scored for all `T * nh` query rows in one matmul per
tile,
each row masked to its own groups. Every row attends exactly the tokens it attends in
`attend_row`, in the same ascending order; only the tile partition of the online softmax
differs
(a row's groups sit in fewer, fuller tiles), so results agree to f32 rounding, not bit
for bit.
"""

from __future__ import annotations

import contextlib
import os
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.core.modules.qsa_attn.block import MICRO, TILE, _unpack_kv
from vllm_torchtpu.megakernel.core.ops import BF16, F32, I32

from . import union_issue
from .indexer import exclusive_prefix

GROUPS_PER_TILE = TILE // MICRO  # one group = one micro-page of 4 tokens


UNION_CHUNK = 256  # output slots compacted per pass (bounds the [slots, S] temporaries)


# VLLM_TPU_MK_UNION_STACK (default on): stack a request's rows in union attention.
STACK_ROWS = (
    os.environ.get("VLLM_TPU_MK_UNION_STACK", "1")
    != "0"  # experimental-env-read: MK knob
)


def _row52b_fast_enabled() -> bool:
    """True when explicit `VLLM_TPU_MK_ROW52_UNION_ATTN` is enabled."""
    from .. import envs as mk_envs

    return bool(getattr(mk_envs, "VLLM_TPU_MK_ROW52_UNION_ATTN", False))


def union_consts(S: int, KU: int) -> tuple:
    """Constants of `compact_union` (`compact_consts` at the per-pass slot width)."""
    W = min(KU, UNION_CHUNK)
    li = jax.lax.broadcasted_iota(I32, (128, 128), 0)
    lj = jax.lax.broadcasted_iota(I32, (128, 128), 1)
    return (
        (li <= lj).astype(BF16),
        (li < lj).astype(BF16),  # `indexer.exclusive_prefix`'s 128-lane strict triangle
        jax.lax.broadcasted_iota(I32, (W, 1), 0),
        jax.lax.broadcasted_iota(I32, (1, S), 1),
        jax.lax.broadcasted_iota(I32, (W, 128), 1),
    )


def compact_union(
    code: jax.Array,
    KU: int,
    consts: tuple,
    *,
    t1: bool = False,
    fast: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Ascending union of the groups with a nonzero row code, as lane-major `[1, KU]`
    ids and
    codes (slots past the count: 0) and the count `[1, 1]`.

    `code [S, 128]` int32 (lane = group id, value = row bits < 2^T). The compaction of
    `indexer.compact_row` with every coded lane selected, `UNION_CHUNK` output slots per
    pass
    (the `[slots, S]` one-hot temporaries overflow VMEM: all 2048 slots at once 62.8 of
    62.1 MiB at 16 rows; 512 per pass still 62.4); each slot's code is
    gathered from its group's sublane row by the
    same one-hot matmul (codes <= 15 are exact in BF16).

    `fast` (`VLLM_TPU_MK_INDEXER_FAST_THR`): when `t1=True` (`T == 1`), skips the `Cg`
    code-gather matmul (every live code is `1`); when `KU > W`, runs only the live
    prefix `ceil(n / W)` windows in a `jax.lax.fori_loop` instead of all `KU // W`.
    """
    U, Us, jcol0, srow, lane = consts
    S, W = code.shape[0], jcol0.shape[0]
    assert KU % W == 0, f"union window {W} must divide KU={KU}"
    sel = code > 0
    P = jnp.dot(sel.astype(F32).astype(BF16), U, preferred_element_type=F32)
    c_row = jnp.transpose(jnp.broadcast_to(P[:, 127:128], (S, 128)))[0:1, :]
    O_row = exclusive_prefix(c_row, Us)
    E_row = O_row + c_row
    Pb = P.astype(BF16)
    codeb = None if (t1 and fast) else code.astype(F32).astype(BF16)
    n = jnp.sum(sel.astype(I32), axis=(0, 1), keepdims=True)

    def _do_chunk(j0: Any) -> tuple[jax.Array, jax.Array]:
        jcol = jcol0 + j0
        jf = jcol.astype(F32)
        r_j = jnp.sum((E_row <= jf).astype(I32), axis=1, keepdims=True)
        hit = srow == r_j
        oh = hit.astype(F32).astype(BF16)
        Pg = jnp.dot(oh, Pb, preferred_element_type=F32)
        O_rj = jnp.sum(jnp.where(hit, O_row, 0.0), axis=1, keepdims=True)
        lane_j = jnp.sum((Pg <= jf - O_rj).astype(I32), axis=1, keepdims=True)
        live = jcol < n
        ids = jnp.where(live, r_j * 128 + lane_j, 0).astype(F32)
        id_row = jnp.transpose(jnp.broadcast_to(ids, (W, 128)))[0:1, :].astype(I32)
        if codeb is None:
            # Cast to F32 before transpose so Mosaic never transposes a bool (i1) array.
            codes = jnp.where(live, 1.0, 0.0)
            cd_row = jnp.transpose(jnp.broadcast_to(codes, (W, 128)))[0:1, :].astype(
                I32
            )
        else:
            Cg = jnp.dot(oh, codeb, preferred_element_type=F32)
            code_j = jnp.sum(jnp.where(lane == lane_j, Cg, 0.0), axis=1, keepdims=True)
            codes = jnp.where(live, code_j, 0.0)
            cd_row = jnp.transpose(jnp.broadcast_to(codes, (W, 128)))[0:1, :].astype(
                I32
            )
        return id_row, cd_row

    if fast and KU > W:
        n_chunks = jnp.minimum((jnp.sum(n) + W - 1) // W, KU // W)
        n_rep = KU // W
        chunk_id = jax.lax.broadcasted_iota(I32, (1, KU), 1) // W

        def _loop_body(c: Any, carry: Any) -> Any:
            ids_acc, cds_acc = carry
            id_row, cd_row = _do_chunk(c * W)
            mask = chunk_id == c
            id_full = jnp.concatenate([id_row] * n_rep, axis=1)
            cd_full = jnp.concatenate([cd_row] * n_rep, axis=1)
            return (
                jnp.where(mask, id_full, ids_acc),
                jnp.where(mask, cd_full, cds_acc),
            )

        ids_acc, cds_acc = jax.lax.fori_loop(
            0, n_chunks, _loop_body, (jnp.zeros((1, KU), I32), jnp.zeros((1, KU), I32))
        )
        return ids_acc, cds_acc, n
    ids_out, codes_out = [], []
    for j0 in range(0, KU, W):
        id_row, cd_row = _do_chunk(j0)
        ids_out.append(id_row)
        codes_out.append(cd_row)
    cat = lambda xs: xs[0] if len(xs) == 1 else jnp.concatenate(xs, axis=1)  # noqa: E731
    return cat(ids_out), cat(codes_out), n


def transpose_page_table(tab: jax.Array) -> jax.Array | None:
    """Pre-transpose `tab [1, cols]` (`cols in (128, 256)`) to `[cols, 128]` for
    0-ULP vertical `axis=0` `physical_ids` lookups (`0` horizontal reductions)."""
    cols = tab.shape[1]
    if cols % 128 != 0 or cols > 256:
        return None
    tiles = [
        jnp.transpose(jnp.broadcast_to(tab[:, c : c + 128], (128, 128)))
        for c in range(0, cols, 128)
    ]
    return tiles[0] if len(tiles) == 1 else jnp.concatenate(tiles, axis=0)


def physical_ids(
    ids: jax.Array,
    tab: jax.Array,
    per_page: int,
    dcp: int = 1,
    *,
    tab_t: jax.Array | None = None,
) -> jax.Array:
    """Physical micro-page ids `[1, 128]` of 128 request-local group ids `ids [1, 128]`:
    what
    `attend_request` computes per copy (`tab[v >> shift] * per_page + (v & (per_page -
    1))`), as
    one vector pass against the request's page-table row `tab [1, pps]` (lane select +
    lane sum:
    exact int32), so each copy issues from a single SMEM load (RPAd's precomputed page
    ids).
    `dcp` = 2: a table column covers `2 * per_page` groups (main-KV DCP; the row is
    unchanged).
    """
    shift = per_page.bit_length() - 1
    cshift = shift + dcp.bit_length() - 1
    if tab_t is None and _row52b_fast_enabled():
        tab_t = transpose_page_table(tab)
    if tab_t is not None:
        row = jax.lax.broadcasted_iota(I32, (tab_t.shape[0], 128), 0)
        page = jnp.sum(
            jnp.where(row == (ids >> cshift), tab_t, 0), axis=0, keepdims=True
        )
        return page * per_page + (ids & (per_page - 1))
    col = jnp.transpose(jnp.broadcast_to(ids, (128, 128)))[:, 0:1]
    lane = jax.lax.broadcasted_iota(I32, (1, tab.shape[1]), 1)
    page = jnp.sum(jnp.where((col >> cshift) == lane, tab, 0), axis=1, keepdims=True)
    phys = page * per_page + (col & (per_page - 1))
    return jnp.transpose(jnp.broadcast_to(phys, (128, 128)))[0:1, :]


def union_tiles(n_union: Any) -> Any:
    """Ring tiles of a union of `n_union` groups."""
    return (n_union * MICRO + TILE - 1) // TILE


def split_tiles(n_union: Any, rank: Any, ways: int) -> tuple[Any, Any]:
    """`(first tile, tiles)` of group rank `rank`'s share of a union's tiles
    (`union_split`, VLLM_TPU_MK_QSA_UNION_SPLIT): consecutive runs of
    ceil(ntiles / ways) tiles rounded up to even (each run's first id starts a
    128-lane chunk), the last ranks' runs shorter or empty."""
    ntiles = union_tiles(n_union)
    run = ((ntiles + ways - 1) // ways + 1) // 2 * 2
    t0 = rank * run
    return t0, jnp.clip(ntiles - t0, 0, run)


def attend_request(
    *,
    T: int,
    nh: int,
    pool: Any,
    ring: Any,
    sems: Any,
    ids: Any,
    codes: Any,
    n_union: Any,
    table: Any,
    table_row: Any,
    qs: list[jax.Array],
    gates: list[jax.Array],
    has: list[Any],
    off: Any,
    scale_k: Any,
    scale_v: Any,
    sm_scale: float,
    interpret: bool,
    recent: tuple[jax.Array, jax.Array, list[jax.Array], jax.Array],
    phys: bool = False,
    dcp: int = 1,
    sc: Any = None,
    # q38 L2-UAISSUE begin
    fast: bool = False,
    # q38 L2-UAISSUE end
    unpack: bool = False,
    split: Any = None,
) -> list[Any]:
    """Gated sparse attention of one request's `T` rows over their union: `T` `[nh,
    256]` F32.

    `ids` SMEM `[1, KU + 128]` request-local group ids of the union (ascending), `codes`
    a
    `[1, KU]` VMEM ref of their row bits, `n_union` the count; `table[table_row, v >>
    shift]`
    maps a group to its micro-page as `attend_row`'s `table` does. `qs` / `gates` `[nh,
    256]` and
    `phys`: `ids` already holds physical micro-page ids (`physical_ids`) for every slot
    a tile
    reads (`< ceil(n_union / 64) * 64`); each copy is then one SMEM load, no table, no
    clamp.
    `dcp` = 2 (main-KV DCP): a table column covers `2 * per_page` groups; the caller
    zeroes the
    codes of groups this rank does not own (their slots then hold the pair rank's rows:
    read,
    sanitised, never scored), and each row returns its ungated partial `(attn [nh, 256],
    lse
    [nh, 1])` (`lse = -inf`: no owned token) for the pair's LSE combine.
    `has` (the row has pool tokens) per row. `recent = (k [8, 256], v [8, 256], ok_rows,
    ok_any
    [8, 1])` in pool units, `ok_rows` `T` `[1, 8]` masks. Each tile is copied and
    unpacked once and
    scored per row (`[nh, 256]` queries, as `attend_row`); scaling follows `attend_row`
    without
    `fold`: K by `scale_k`, scores by `sm_scale`, V by `scale_v`, per tile.
    `fast` (UAISSUE stage b, needs `phys`): `union_issue`'s copies and sized wait.
    `unpack` (UAUNPACK): the tile body reads its slot with `union_unpack.unpack_kv`
    (head pair 0, static `off` 0).
    `split = (rank, ways)` (`union_split`; `rank` traced): only this group rank's
    share of the union's tiles (`split_tiles`) is streamed and scored, and, as under
    `dcp` = 2, each row returns its ungated partial `(attn, lse)` for the group's LSE
    combine; the caller masks the recent tile to one group rank.
    """
    sc = sc or (lambda *_: contextlib.nullcontext())
    per_page = pool.shape[1] // MICRO
    nslots = ring.shape[0]
    ncols = ids.shape[1]
    assert per_page & (per_page - 1) == 0, per_page
    shift = per_page.bit_length() - 1
    cshift = shift + dcp.bit_length() - 1
    length = n_union * MICRO
    ntiles = (length + TILE - 1) // TILE
    t0: Any = 0
    if split is not None:
        assert not fast and not unpack, "union_split: the plain tile issue only"
        t0, ntiles = split_tiles(n_union, *split)
    partial_out = dcp > 1 or split is not None
    read_kv = _unpack_kv
    if unpack:
        from .union_unpack import check_offset, unpack_kv

        check_offset(off)
        read_kv = unpack_kv

    def copies(t: Any, s: Any) -> list[Any]:
        if fast:
            assert phys, "union_issue stage (b) issues from physical micro-page ids"
            return union_issue.fast_copies(
                pool=pool,
                ring=ring,
                sems=sems,
                ids=ids,
                t=t,
                s=s,
                n_union=n_union,
                interpret=interpret,
            )
        out = []
        base = t * GROUPS_PER_TILE
        for j in range(GROUPS_PER_TILE):
            if phys:
                v = ids[0, base + j]
            else:
                v = ids[0, jnp.minimum(base + j, ncols - 1)]
                v = table[table_row, v >> cshift] * per_page + (v & (per_page - 1))
            out.append(
                pltpu.make_async_copy(
                    pool.at[v >> shift, pl.ds((v & (per_page - 1)) * MICRO, MICRO)],
                    ring.at[s, pl.ds(j * MICRO, MICRO)],
                    sems.at[s],
                )
            )
        return out

    def start(t: Any, s: Any) -> None:
        for cp in copies(t, s):
            cp.start()

    def wait(t: Any, s: Any) -> None:
        if fast:
            return union_issue.fast_wait(
                ring=ring, sems=sems, t=t, s=s, n_union=n_union
            )
        if interpret:
            for cp in copies(t, s):
                cp.wait()
        else:
            pltpu.make_async_copy(ring.at[s], ring.at[s], sems.at[s]).wait()

    def tix(t: Any) -> Any:
        """Union tile of stream position `t` (`split`: this rank's run from `t0`)."""
        return t if split is None else t0 + t

    for k in range(nslots - 1):

        @pl.when(k < ntiles)
        def _(k=k):
            start(tix(k), k)

    # A tile's 64 group codes sit in one half of an aligned 128-lane window; expanding
    # the whole
    # window with the half's one-hot map gives each of the tile's 256 tokens its group's
    # code
    # (token i: group slot i // 4), with no sub-vreg lane slice.
    gi = jax.lax.broadcasted_iota(I32, (2 * GROUPS_PER_TILE, TILE), 0)
    ti = jax.lax.broadcasted_iota(I32, (2 * GROUPS_PER_TILE, TILE), 1)
    expand = [
        (ti // MICRO == gi - h * GROUPS_PER_TILE).astype(F32).astype(BF16)
        for h in (0, 1)
    ]
    qf = [q.astype(F32) for q in qs]
    # The request's T rows stacked: one [T * nh, 256] score / PV matmul and one masked
    # online
    # softmax per tile (each output row is the same dot and elementwise math as per
    # row).
    stack = STACK_ROWS
    qcat = jnp.concatenate(qf, axis=0) if stack else None
    rowbit = jax.lax.broadcasted_iota(I32, (T * nh, 1), 0) // nh

    def tile(t: Any, carry: Any) -> Any:
        s = jax.lax.rem(t, nslots)
        with sc("u_wait", 3):
            wait(tix(t), s)
        ahead = t + nslots - 1

        @pl.when(ahead < ntiles)
        def _():
            start(tix(ahead), jax.lax.rem(ahead, nslots))

        return _tile_body(tix(t), s, carry)

    def _tile_body(t: Any, s: Any, carry: Any) -> Any:
        with sc("u_unpack", 3):
            win = (
                codes[:, pl.ds(pl.multiple_of((t // 2) * 128, 128), 128)]
                .astype(F32)
                .astype(BF16)
            )
            tok_code = jnp.where(
                jax.lax.rem(t, 2) == 0,
                jnp.dot(win, expand[0], preferred_element_type=F32),
                jnp.dot(win, expand[1], preferred_element_type=F32),
            ).astype(I32)
            tok = t * TILE + jax.lax.broadcasted_iota(I32, (1, TILE), 1)
            k8, v8 = read_kv(ring.at[s], off, interpret)
            key = k8.astype(F32) * scale_k
            tok_col = t * TILE + jax.lax.broadcasted_iota(I32, (TILE, 1), 0)
            value = v8.astype(F32)
            if dcp > 1:  # unowned slots hold the pair rank's rows (FP8: may be NaN)
                value = jnp.where(value == value, value, 0.0)
            value = jnp.where(tok_col < length, value * scale_v, 0.0)
        with sc("u_rows", 3):
            if stack:
                m, l, acc = carry  # noqa: E741
                valid = (tok < length) & ((jnp.right_shift(tok_code, rowbit) & 1) != 0)
                score = jax.lax.dot_general(
                    qcat, key, (((1,), (1,)), ((), ())), preferred_element_type=F32
                )
                score = jnp.where(valid, score * sm_scale, -jnp.inf)
                m_new = jnp.maximum(m, jnp.max(score, axis=-1, keepdims=True))
                safe = jnp.where(m_new == -jnp.inf, 0.0, m_new)
                p = jnp.where(valid, jnp.exp(score - safe), 0.0)
                alpha = jnp.where(
                    m == -jnp.inf,
                    jnp.where(m_new == -jnp.inf, 1.0, 0.0),
                    jnp.exp(m - safe),
                )
                return (
                    m_new,
                    l * alpha + jnp.sum(p, axis=-1, keepdims=True),
                    acc * alpha + jnp.dot(p, value, preferred_element_type=F32),
                )
            out = []
            for r in range(T):
                m, l_sum, acc = carry[r]
                valid = (tok < length) & ((tok_code & (1 << r)) != 0)
                score = jax.lax.dot_general(
                    qf[r], key, (((1,), (1,)), ((), ())), preferred_element_type=F32
                )
                score = jnp.where(valid, score * sm_scale, -jnp.inf)
                m_new = jnp.maximum(m, jnp.max(score, axis=-1, keepdims=True))
                safe = jnp.where(
                    m_new == -jnp.inf, 0.0, m_new
                )  # no token of this row so far
                p = jnp.where(valid, jnp.exp(score - safe), 0.0)
                alpha = jnp.where(
                    m == -jnp.inf,
                    jnp.where(m_new == -jnp.inf, 1.0, 0.0),
                    jnp.exp(m - safe),
                )
                out.append(
                    (
                        m_new,
                        l_sum * alpha + jnp.sum(p, axis=-1, keepdims=True),
                        acc * alpha + jnp.dot(p, value, preferred_element_type=F32),
                    )
                )
            return tuple(out)

    dim = qs[0].shape[-1]
    init = tuple(
        (
            jnp.full((nh, 1), -jnp.inf, F32),
            jnp.zeros((nh, 1), F32),
            jnp.zeros((nh, dim), F32),
        )
        for _ in range(T)
    )
    if stack:
        init = (
            jnp.full((T * nh, 1), -jnp.inf, F32),
            jnp.zeros((T * nh, 1), F32),
            jnp.zeros((T * nh, dim), F32),
        )
    state = jax.lax.fori_loop(0, ntiles, tile, init)
    rk, rv, ok_rows, ok_any = recent
    rkey = rk * scale_k
    rval = jnp.where(ok_any, rv * scale_v, 0.0)
    if stack and _row52b_fast_enabled():
        m, l_sum, acc = state
        ok_cat = (
            jnp.concatenate(
                [
                    jnp.broadcast_to(
                        jnp.where(ok_rows[r], jnp.int32(1), jnp.int32(0)),
                        (nh, rkey.shape[0]),
                    )
                    for r in range(T)
                ],
                axis=0,
            )
            != 0
        )
        sc_mat = jax.lax.dot_general(
            qcat, rkey, (((1,), (1,)), ((), ())), preferred_element_type=F32
        )
        sc_mat = jnp.where(ok_cat, sc_mat * sm_scale, -jnp.inf)
        m_new = jnp.maximum(m, jnp.max(sc_mat, axis=-1, keepdims=True))
        safe = jnp.where(m_new == -jnp.inf, 0.0, m_new)
        p = jnp.where(ok_cat, jnp.exp(sc_mat - safe), 0.0)
        alpha = jnp.where(m == -jnp.inf, 0.0, jnp.exp(m - safe))
        l_sum = l_sum * alpha + jnp.sum(p, axis=-1, keepdims=True)
        acc = acc * alpha + jnp.dot(p, rval, preferred_element_type=F32)
        safe_l = jnp.where(l_sum > 0, l_sum, 1.0)
        attn = acc / safe_l
        if partial_out:
            pos_l = l_sum > 0
            attn_out = jnp.where(pos_l, attn, 0.0)
            lse = jnp.where(pos_l, m_new + jnp.log(safe_l), -jnp.inf)
            return [
                (attn_out[r * nh : (r + 1) * nh], lse[r * nh : (r + 1) * nh])
                for r in range(T)
            ]
        out_fast = []
        for r in range(T):
            lo, hi = r * nh, (r + 1) * nh
            gated = (
                (
                    attn[lo:hi].astype(BF16).astype(F32)
                    * jax.nn.sigmoid(gates[r].astype(F32)).astype(BF16).astype(F32)
                )
                .astype(BF16)
                .astype(F32)
            )
            row_has = has[r] | (
                jnp.max(jnp.where(ok_rows[r], jnp.int32(1), jnp.int32(0))) > 0
            )
            out_fast.append(jnp.where(row_has, gated, 0.0))
        return out_fast
    if stack:
        state = tuple(tuple(x[r * nh : (r + 1) * nh] for x in state) for r in range(T))
    if partial_out:
        partial = []
    out = []
    for r in range(T):
        m, l_sum, acc = state[r]
        ok = ok_rows[r]
        sc = jax.lax.dot_general(
            qf[r], rkey, (((1,), (1,)), ((), ())), preferred_element_type=F32
        )
        sc = jnp.where(ok, sc * sm_scale, -jnp.inf)
        m_new = jnp.maximum(m, jnp.max(sc, axis=-1, keepdims=True))
        safe = jnp.where(m_new == -jnp.inf, 0.0, m_new)
        p = jnp.where(ok, jnp.exp(sc - safe), 0.0)
        alpha = jnp.where(m == -jnp.inf, 0.0, jnp.exp(m - safe))
        l_sum = l_sum * alpha + jnp.sum(p, axis=-1, keepdims=True)
        acc = acc * alpha + jnp.dot(p, rval, preferred_element_type=F32)
        attn = acc / jnp.where(l_sum > 0, l_sum, 1.0)
        if partial_out:
            lse = jnp.where(
                l_sum > 0, m_new + jnp.log(jnp.where(l_sum > 0, l_sum, 1.0)), -jnp.inf
            )
            partial.append((jnp.where(l_sum > 0, attn, 0.0), lse))
            continue
        gated = (
            (
                attn.astype(BF16).astype(F32)
                * jax.nn.sigmoid(gates[r].astype(F32)).astype(BF16).astype(F32)
            )
            .astype(BF16)
            .astype(F32)
        )
        row_has = has[r] | (jnp.max(jnp.where(ok, 1, 0)) > 0)
        out.append(jnp.where(row_has, gated, 0.0))
    return partial if partial_out else out


# ===================================================================== q38 L2-UAPIPE
# (X-UA-PIPE parts (i) and (ii))
