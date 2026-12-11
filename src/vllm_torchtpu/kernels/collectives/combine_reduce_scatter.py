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
"""The MoE TensorCore combine with the shared expert's down projection
(megablox/tc_combine.tc_combine_shared) and the row reduce-scatter of its
output (qar_reduce_scatter.reduce_scatter) in one Pallas call, so the
combine's MXU work runs while the reduce-scatter's DMAs are in flight.

Run back to back, the two kernels serialize: the links idle during the
combine, and the TensorCore mostly waits on the ring during the
reduce-scatter. Here the combine runs item by item (a token block's routed
rows and shared product for one column half), in the order the ring reads
them: the sibling's rows of the next ring unit, then this core's rows of the
current one. Each finished item goes to an HBM copy of the combine output,
from which the d2d leg reads exactly as qar_reduce_scatter does, as soon as
their rows exist; this core's own rows of a ring unit stay in VMEM for that
unit (they never take the HBM round trip). Every element's arithmetic is the
two kernels': same combine roundings, same ring quantization and order.
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import qar_reduce_scatter as qrs
from vllm_torchtpu.kernels.megablox import tc_combine as tc

BF16, F32 = jnp.bfloat16, jnp.float32
TB = tc.TOKEN_BLOCK
_N = 8
_MESH = pl.DeviceIdType.MESH
_TILE_ROWS = tc.TILE_ROWS
_CHUNK_ROWS = 256
_TILES_PER_CHUNK = _CHUNK_ROWS // _TILE_ROWS
_N_CHUNK = 256  # output columns per MXU product / store
_FUSED_MAX_CHUNKS = 2
_VMEM_LIMIT_BYTES = 60 * 1024 * 1024
_FP8_WEIGHTS = (jnp.float8_e4m3fn, jnp.float8_e5m2)
assert TB == qrs.TILE, "a ring tile is one combine token block"


def _vmem_bytes(
    num_tokens: int, hidden: int, topk: int, num_experts: int, shared_k: int, fp8: bool
) -> int:
    w = hidden // 2
    tiles = tc.max_tiles(TB, topk, num_experts)
    wb = qrs.col_block(w)
    return (
        2 * tiles * _TILE_ROWS * w * 2  # double-buffered routed row tiles
        + TB * w * 4  # f32 accumulator (blocks of > 2 chunks)
        + 2 * TB * w * 2  # output staging
        + shared_k * hidden * (3 if fp8 else 2)  # resident bf16 weight (+ fp8 stage)
        + 2 * TB * shared_k * 2  # activation blocks
        + 2 * 4 * TB * wb * 2  # ring step pipeline: bf16 tiles
        + 2 * 4 * TB * wb  # ring step pipeline: int8 tiles
        + 8 * TB * wb * 4  # ring step body f32 temporaries
        + 2 * (num_tokens // _N) * w * 2  # own rows of a ring unit (1 part at most)
    )


def supported(
    num_tokens: int,
    hidden: int,
    topk: int,
    num_experts: int,
    dtype,
    shared_k: int,
    weight_dtype=BF16,
) -> bool:
    """Shapes the fused call takes: tc_combine_shared's, a chunk of whole
    ring tiles (no padding), and its VMEM."""
    if not tc.supported_shared(
        num_tokens, hidden, topk, num_experts, dtype, shared_k, weight_dtype
    ):
        return False
    if num_tokens % (_N * TB) or hidden % (2 * 256):
        return False
    fp8 = weight_dtype in _FP8_WEIGHTS
    return (
        _vmem_bytes(num_tokens, hidden, topk, num_experts, shared_k, fp8)
        <= _VMEM_LIMIT_BYTES - 4 * 2**20
    )


@dataclasses.dataclass(frozen=True)
class RowScatter:
    """The static half of a fused combine reduce-scatter (hashable, for jit
    static arguments): the mesh's qrs.layout_table rows and the row parts."""

    table: tuple[tuple[int, ...], ...]
    parts: int

    @classmethod
    def of(cls, tab: np.ndarray, parts: int) -> "RowScatter":
        return cls(tuple(tuple(int(v) for v in row) for row in tab), parts)

    def tab(self) -> np.ndarray:
        return np.asarray(self.table, np.int32)


def _items(nh: int, bpp: int):
    """Static work order. A unit (ring step i, row part hf) reads, per
    direction d, its rows of chunk pos + rel(i, d) of this core ("own") and,
    over d2d, the sibling's rows of the same chunk of the sibling's core
    ("sib": this core produces them). Items are (rel, sib, hf, sub, d); the
    order puts each unit's sib items one unit ahead of its own items, so the
    sibling's d2d has a unit's combine time to land."""
    units = [(i, hf) for i in range(4) for hf in range(nh)]

    def items(u, sib):
        i, hf = u
        return [
            ((-1 - i, 1 + i)[d], sib, hf, sub, d)
            for d in range(2)
            for sub in range(bpp)
        ]

    order, d2d_after, ring_after = [], {}, {}
    order += items(units[0], True)
    d2d_after[units[0]] = len(order) - 1
    for j, u in enumerate(units):
        order += items(u, False)
        ring_after[u] = len(order) - 1
        if j + 1 < len(units):
            order += items(units[j + 1], True)
            d2d_after[units[j + 1]] = len(order) - 1
    return units, order, d2d_after, ring_after


def schedule(me: jax.Array, tab: np.ndarray, num_tokens: int, nh: int):
    """int32 [K] token block, [K] column half and [K] own-row block of each
    work item: an item of this core's own rows of a ring unit gives its block
    within the unit's rows (it stays in VMEM for the unit), else -1."""
    cr = num_tokens // _N
    th = cr // nh
    bpp, bpc = th // TB, cr // TB
    _, order, _, _ = _items(nh, bpp)
    t = jnp.asarray(tab)
    me = me.reshape(()).astype(jnp.int32)
    pos, core = t[qrs.POS, me], t[qrs.CORE, me]
    blocks = []
    for rel, sib, hf, sub, _ in order:
        c = 1 - core if sib else core
        chunk = t[qrs.OWNER, lax.rem(pos + rel + 8, 4) * 2 + c]
        blocks.append(chunk * bpc + hf * (th // TB) + sub)
    half = np.array([it[4] for it in order], np.int32)
    own = np.array([-1 if it[1] else it[3] for it in order], np.int32)
    return jnp.stack(blocks).astype(jnp.int32), jnp.asarray(half), jnp.asarray(own)


@functools.cache
def _fused_call(
    t: int,
    h: int,
    nh: int,
    ks: int,
    maxt: int,
    topk: int,
    routed_scale: float,
    w_dtype,
    x_rows: int,
    w_dt,
    interpret=None,
):
    cr = t // _N
    w = h // 2
    wb = qrs.col_block(w)
    nc = w // wb
    th = cr // nh
    nt = th // qrs.TILE
    ct = cr // qrs.TILE
    bpp = th // TB
    sr = qrs.TILE // qrs.QROWS
    sw = wb // 2
    nbuf = 3 * 2 * nh
    units, order, d2d_after, ring_after = _items(nh, bpp)
    assert len(order) == 2 * (t // TB)
    K = len(order)
    convert_w = w_dtype in _FP8_WEIGHTS
    split = {(0, 0), (2, nh - 1), (3, nh - 1)}

    def pieces(u):
        return [(c, 1) for c in range(nc)] if u in split else [(0, nc)]

    d2d_keys = [(u, p, d) for u in units for p in pieces(u) for d in range(2)]
    ring_keys = [
        (u, p, d) for u in units if u[0] < 3 for p in pieces(u) for d in range(2)
    ]
    d2d_idx = {k: n for n, k in enumerate(d2d_keys)}
    ring_idx = {k: n for n, k in enumerate(ring_keys)}

    # Grid step at which each unit's d2d starts and its ring step runs: one
    # item after its last, so the item's HBM write has been waited for.
    def at(k):
        return min(k + 1, K - 1)

    actions = {}
    for u, k in d2d_after.items():
        actions.setdefault(at(k), []).append(("d2d", u))
    for u, k in ring_after.items():
        actions.setdefault(at(k), []).append(("ring", u))
    first_d2d = min(at(k) for k in d2d_after.values())

    def slot(i, d, hf):
        return (i * 2 + d) * nh + hf

    def kernel(
        tiles_ref,
        count_ref,
        valid_rows_ref,
        rank_ref,
        tab_ref,
        sched_ref,
        half_ref,
        own_ref,
        row_ref,
        w_ref,
        x_hbm,
        act_ref,
        ws_hbm,
        wscale_ref,
        out,
        recv,
        sq,
        ss,
        rq,
        rs,
        y,
        buf,
        acc,
        sems,
        ystage,
        ysem,
        ws_vmem,
        ws_sem,
        *rest,
    ):
        ws_stage = rest[0] if convert_w else None
        d2d_send, d2d_recv, rs_send, rs_recv, yown = rest[1:] if convert_w else rest
        k = pl.program_id(0)
        me = rank_ref[0]
        core = tab_ref[qrs.CORE, me]
        pos = tab_ref[qrs.POS, me]
        sib = tab_ref[qrs.SIB, me]

        # ---- the combine of item k (token block sched[k], column half half[k])
        def ws_copies():
            dst = ws_vmem if ws_stage is None else ws_stage
            return [
                pltpu.make_async_copy(
                    ws_hbm.at[:, pl.ds(d * w, w)], dst.at[d], ws_sem.at[d]
                )
                for d in range(2)
            ]

        @pl.when(k == 0)
        def _():
            for c in ws_copies():
                c.start()

        def tile_copy(item, i, parity):
            blk = sched_ref[item]
            t_ = tiles_ref[blk * maxt + i]
            cols = pl.ds(pl.multiple_of(half_ref[item] * w, 128), w)
            return pltpu.make_async_copy(
                x_hbm.at[
                    pl.ds(pl.multiple_of(t_ * _TILE_ROWS, _TILE_ROWS), _TILE_ROWS), cols
                ],
                buf.at[
                    parity,
                    pl.ds(pl.multiple_of(i * _TILE_ROWS, _TILE_ROWS), _TILE_ROWS),
                ],
                sems.at[parity],
            )

        def issue(item):
            parity = item % 2
            count = count_ref[sched_ref[item]]

            def body4(g, c):
                for u_ in range(4):
                    tile_copy(item, g * 4 + u_, parity).start()
                return c

            def body(i, c):
                tile_copy(item, i, parity).start()
                return c

            lax.fori_loop(0, count // 4, body4, 0)
            lax.fori_loop(count // 4 * 4, count, body, 0)

        @pl.when(k == 0)
        def _():
            issue(0)

        @pl.when(k + 1 < K)
        def _():
            issue(k + 1)

        blk = sched_ref[k]
        d = half_ref[k]
        parity = k % 2
        n = count_ref[blk]

        def wait_tiles(m):
            def body(i, c):
                pltpu.make_async_copy(
                    x_hbm.at[pl.ds(0, m * _TILE_ROWS), pl.ds(0, w)],
                    buf.at[parity, pl.ds(0, m * _TILE_ROWS)],
                    sems.at[parity],
                ).wait()
                return c

            return body

        lax.fori_loop(0, n // _TILES_PER_CHUNK, wait_tiles(_TILES_PER_CHUNK), 0)
        lax.fori_loop(0, n % _TILES_PER_CHUNK, wait_tiles(1), 0)
        n_chunks = -(-n // _TILES_PER_CHUNK)

        def zero_tile(i, c):
            start = pl.multiple_of(i * _TILE_ROWS, _TILE_ROWS)
            buf[parity, pl.ds(start, _TILE_ROWS), :] = jnp.zeros(
                (_TILE_ROWS, w), buf.dtype
            )
            return c

        valid_rows = valid_rows_ref[0]
        edge = valid_rows // _TILE_ROWS
        edge_rows = valid_rows % _TILE_ROWS

        def is_edge(i):
            return (i >= 0) & (tiles_ref[blk * maxt + jnp.maximum(i, 0)] == edge)

        def mask_edge(i):
            start = pl.multiple_of(i * _TILE_ROWS, _TILE_ROWS)
            tile = buf[parity, pl.ds(start, _TILE_ROWS), :]
            row = lax.broadcasted_iota(jnp.int32, (_TILE_ROWS, 1), 0)
            buf[parity, pl.ds(start, _TILE_ROWS), :] = jnp.where(
                row < edge_rows, tile, jnp.zeros_like(tile)
            )
            return i - 1

        @pl.when(edge_rows != 0)
        def _():
            lax.while_loop(is_edge, mask_edge, n - 1)

        @pl.when(k == 0)
        def _():
            for c in ws_copies():
                c.wait()
            if ws_stage is not None:
                # Exact: bf16 holds every fp8 value, as the unfused graph's cast.
                for dd in range(2):
                    for k0 in range(0, ks, 32):
                        ws_vmem[dd, k0 : k0 + 32, :] = ws_stage[
                            dd, k0 : k0 + 32, :
                        ].astype(BF16)

        p_dtype = BF16 if w_ref.dtype == BF16 else F32
        lane = lax.broadcasted_iota(jnp.int32, (1, _CHUNK_ROWS), 1)
        route_rows, route_w = tc._routes_by_slot(row_ref[...], w_ref[...], topk)
        groups = row_ref.shape[0]
        per_group = route_rows[0].shape[0]

        def weights_of(c):
            parts = []
            for g in range(groups):
                p = jnp.zeros((per_group, _CHUNK_ROWS), F32)
                for j in range(topk):
                    local = route_rows[j][:, g : g + 1] - c * _CHUNK_ROWS
                    p = jnp.where(local == lane, route_w[j][:, g : g + 1], p)
                parts.append(p)
            return jnp.concatenate(parts, axis=0).astype(p_dtype)

        def rows_of(c, cols=slice(None), masked=False):
            start = pl.multiple_of(c * _CHUNK_ROWS, _CHUNK_ROWS)
            xs = buf[parity, pl.ds(start, _CHUNK_ROWS), cols]
            if masked:
                row = lax.broadcasted_iota(jnp.int32, (_CHUNK_ROWS, 1), 0)
                live = row < n * _TILE_ROWS - c * _CHUNK_ROWS
                xs = jnp.where(live, xs, jnp.zeros_like(xs))
            return xs.astype(p_dtype)

        def output_pass(routed):
            # tc_combine_shared's roundings: out = bf16(bf16(routed) *
            # routed_scale + bf16(act @ W) * w_scale).
            act = act_ref[...]
            for n0 in range(0, w, _N_CHUNK):
                sl = slice(n0, n0 + _N_CHUNK)
                s = jnp.dot(act, ws_vmem[d, :, sl], preferred_element_type=F32)
                s = s.astype(BF16) * wscale_ref[d, :, sl]
                r = routed(sl).astype(BF16)
                if routed_scale != 1.0:
                    r = r * jnp.asarray(routed_scale, BF16)
                ystage[parity, :, sl] = (r.astype(F32) + s.astype(F32)).astype(BF16)

        for ncs in range(1, _FUSED_MAX_CHUNKS + 1):

            @pl.when(n_chunks == ncs)
            def _(*, ncs=ncs):
                ps = [weights_of(c) for c in range(ncs)]

                def routed(cols):
                    xs = [rows_of(c, cols, masked=c == ncs - 1) for c in range(ncs)]
                    r = jnp.dot(ps[0], xs[0], preferred_element_type=F32)
                    for c in range(1, ncs):
                        r += jnp.dot(ps[c], xs[c], preferred_element_type=F32)
                    return r

                output_pass(routed)

        @pl.when((n_chunks == 0) | (n_chunks > _FUSED_MAX_CHUNKS))
        def _():
            lax.fori_loop(n, n_chunks * _TILES_PER_CHUNK, zero_tile, 0)

            def chunk(c, carry):
                p = weights_of(c)
                xs = rows_of(c)

                @pl.when(c == 0)
                def _():
                    acc[...] = jnp.dot(p, xs, preferred_element_type=F32)

                @pl.when(c > 0)
                def _():
                    acc[...] += jnp.dot(p, xs, preferred_element_type=F32)

                return carry

            lax.fori_loop(0, n_chunks, chunk, 0)

            @pl.when(n_chunks == 0)
            def _():
                acc[...] = jnp.zeros_like(acc)

            output_pass(lambda cols: acc[:, cols])

        def y_write(item, par):
            rows = pl.ds(pl.multiple_of(sched_ref[item] * TB, TB), TB)
            cols = pl.ds(pl.multiple_of(half_ref[item] * w, 128), w)
            return pltpu.make_async_copy(ystage.at[par], y.at[rows, cols], ysem.at[par])

        def own_write(item, par):
            rows = pl.ds(pl.multiple_of(own_ref[item] * TB, TB), TB)
            return pltpu.make_async_copy(
                ystage.at[par], yown.at[half_ref[item], rows], ysem.at[par]
            )

        @pl.when(own_ref[k] >= 0)
        def _():
            own_write(k, parity).start()

        @pl.when(own_ref[k] < 0)
        def _():
            y_write(k, parity).start()

        # Waits take the y write's descriptor: both copies move one item.

        @pl.when(k > 0)
        def _():
            y_write(k - 1, 1 - parity).wait()

        @pl.when(k == K - 1)
        def _():
            y_write(k, parity).wait()

        # ---- the reduce-scatter (qar_reduce_scatter's d2d leg and ring) ----
        peer = (tab_ref[qrs.CW_NEXT, me], tab_ref[qrs.CW_PREV, me])

        def owner(kk, c):
            return tab_ref[qrs.OWNER, lax.rem(kk + 8, 4) * 2 + c]

        def remote(src, dst, ssem, rsem, dev):
            return pltpu.make_async_remote_copy(
                src, dst, ssem, rsem, device_id=(dev,), device_id_type=_MESH
            )

        def d2d(key):
            (i, hf), (c0, nb), dd = key
            s = (qrs._CW_SLOT, qrs._CC_SLOT)[dd][i]
            src = owner(pos + qrs._REL[s], 1 - core) * cr + hf * th
            cols = pl.ds(dd * w + c0 * wb, nb * wb)
            m = d2d_idx[key]
            return remote(
                y.at[pl.ds(pl.multiple_of(src, qrs.TILE), th), cols],
                recv.at[pl.ds(s * cr + hf * th, th), cols],
                d2d_send.at[m],
                d2d_recv.at[m],
                sib,
            )

        def ring(key):
            (i, hf), (c0, nb), dd = key
            j = slot(i, dd, hf)
            m = ring_idx[key]
            qs = (pl.ds(j * th, th), pl.ds(c0 * wb, nb * wb))
            ssl = (
                pl.ds(j * (th // qrs.QROWS), th // qrs.QROWS),
                pl.ds(c0 * sw, nb * sw),
            )
            return (
                remote(
                    sq.at[qs], rq.at[qs], rs_send.at[2 * m], rs_recv.at[2 * m], peer[dd]
                ),
                remote(
                    ss.at[ssl],
                    rs.at[ssl],
                    rs_send.at[2 * m + 1],
                    rs_recv.at[2 * m + 1],
                    peer[dd],
                ),
            )

        def tile(rb, cb):
            return pl.BlockSpec((qrs.TILE, wb), lambda r, c: (rb + r, cb + c))

        def own_tile(dd, cb):
            return pl.BlockSpec((None, qrs.TILE, wb), lambda r, c: (dd, r, cb + c))

        def qspec(j, c0):
            return pl.BlockSpec((qrs.TILE, wb), lambda r, c: (j * nt + r, c0 + c))

        def sspec(j, c0):
            return pl.BlockSpec((sr, sw), lambda r, c: (j * nt + r, c0 + c))

        def ring_unit(u):
            i, hf = u
            waited = set()
            for c0, nb in pieces(u):
                for dd in range(2):
                    d2d((u, (c0, nb), dd)).wait_recv()
                if i > 0:  # the previous step's copies of these columns
                    for pc0, pnb in pieces((i - 1, hf)):
                        pk = ((i - 1, hf), (pc0, pnb))
                        if pc0 < c0 + nb and c0 < pc0 + pnb and pk not in waited:
                            waited.add(pk)
                            for dd in range(2):
                                for c in ring(pk + (dd,)):
                                    c.wait_recv()
                # This core's rows of chunks pos -+ (1 + i): the unit's own
                # items, column half 0 (cw) and 1 (cc), in VMEM.
                in_specs = [
                    own_tile(0, c0),
                    tile(qrs._CW_SLOT[i] * ct + hf * nt, c0),
                    own_tile(1, c0),
                    tile(qrs._CC_SLOT[i] * ct + hf * nt, nc + c0),
                ]
                args = [yown, recv, yown, recv]
                if i > 0:
                    for dd in range(2):
                        j = slot(i - 1, dd, hf)
                        in_specs += [qspec(j, c0), sspec(j, c0)]
                        args += [rq, rs]
                if i < 3:
                    out_specs, outs = [], []
                    for dd in range(2):
                        j = slot(i, dd, hf)
                        out_specs += [qspec(j, c0), sspec(j, c0)]
                        outs += [sq, ss]
                else:
                    out_specs = [tile(hf * nt, c0), tile(hf * nt, nc + c0)]
                    outs = [out, out]
                pltpu.emit_pipeline(
                    qrs._step_body(i > 0, i == 3),
                    grid=(nt, nb),
                    in_specs=in_specs,
                    out_specs=out_specs,
                )(*args, *outs)
                if i < 3:
                    for dd in range(2):
                        for c in ring((u, (c0, nb), dd)):
                            c.start()

        for step, acts in sorted(actions.items()):

            @pl.when(k == step)
            def _(acts=acts, step=step):
                if step == first_d2d:
                    barrier = pltpu.get_barrier_semaphore()
                    for dv in range(_N):
                        pl.semaphore_signal(
                            barrier, 1, device_id=(dv,), device_id_type=_MESH
                        )
                    pl.semaphore_wait(barrier, _N)
                for kind, u in acts:
                    if kind == "d2d":
                        for p in pieces(u):
                            for dd in range(2):
                                d2d((u, p, dd)).start()
                    else:
                        ring_unit(u)
                if step == K - 1:
                    for key in d2d_keys:
                        d2d(key).wait_send()
                    for key in ring_keys:
                        for c in ring(key):
                            c.wait_send()

    groups = TB * topk // 128
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    in_specs = [
        pl.BlockSpec((None, groups, 128), lambda k, *r: (r[5][k], 0, 0)),
        pl.BlockSpec((None, groups, 128), lambda k, *r: (r[5][k], 0, 0)),
        pl.BlockSpec(memory_space=pl.ANY),
        pl.BlockSpec((TB, ks), lambda k, *r: (r[5][k], 0)),
        pl.BlockSpec(memory_space=pl.ANY),
        pl.BlockSpec((2, 1, w), lambda k, *r: (0, 0, 0)),
    ]
    outs = (
        jax.ShapeDtypeStruct((cr, h), BF16),  # out
        jax.ShapeDtypeStruct((4 * cr, h), BF16),  # recv (d2d)
        jax.ShapeDtypeStruct((nbuf * th, w), jnp.int8),  # sq
        jax.ShapeDtypeStruct((nbuf * th // qrs.QROWS, w // 2), jnp.uint32),  # ss
        jax.ShapeDtypeStruct((nbuf * th, w), jnp.int8),  # rq
        jax.ShapeDtypeStruct((nbuf * th // qrs.QROWS, w // 2), jnp.uint32),  # rs
        jax.ShapeDtypeStruct((t, h), BF16),  # y: combine output
    )
    scratch = [
        pltpu.VMEM((2, maxt * _TILE_ROWS, w), BF16),
        pltpu.VMEM((TB, w), F32),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.VMEM((2, TB, w), BF16),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.VMEM((2, ks, w), BF16),
        pltpu.SemaphoreType.DMA((2,)),
    ]
    if convert_w:
        scratch.append(pltpu.VMEM((2, ks, w), w_dtype))
    scratch += [
        pltpu.SemaphoreType.DMA((len(d2d_keys),)),
        pltpu.SemaphoreType.DMA((len(d2d_keys),)),
        pltpu.SemaphoreType.DMA((2 * len(ring_keys),)),
        pltpu.SemaphoreType.DMA((2 * len(ring_keys),)),
        pltpu.VMEM((2, th, w), BF16),  # own rows of the current ring unit
    ]
    kw = {} if interpret is None else dict(interpret=interpret)
    return pl.pallas_call(
        kernel,
        out_shape=outs,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=8,
            grid=(K,),
            in_specs=in_specs,
            out_specs=[hbm] * len(outs),
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
            collective_id=qrs.COLLECTIVE_ID,
        ),
        name=f"combine_rs-t_{t}-h_{h}-nh_{nh}",
        **kw,
    )


def combine_reduce_scatter(
    x: jax.Array,
    pos: jax.Array,
    weights: jax.Array,
    valid: jax.Array,
    group_sizes: jax.Array,
    shared_act: jax.Array,
    shared_w: jax.Array,
    shared_scale: jax.Array,
    me: jax.Array,
    tab: np.ndarray,
    *,
    topk: int,
    routed_scale: float = 1.0,
    parts: int = 2,
    interpret=None,
) -> jax.Array:
    """qrs.reduce_scatter(tc_combine_shared(x, ..., fallback=False), me, tab,
    parts=parts) in one call: rank me's [T / 8, H] rows of the sum over ranks
    of each rank's combine + shared down projection. Call under shard_map
    over the 1-D mesh `tab` (qrs.layout_table) describes; `supported` must
    hold. The routes come from a stable sort by expert (no gather fallback)."""
    num_tokens = pos.shape[0] // topk
    h = x.shape[1]
    num_experts = group_sizes.shape[0]
    if not supported(
        num_tokens, h, topk, num_experts, x.dtype, shared_act.shape[1], shared_w.dtype
    ):
        raise ValueError(
            f"combine_reduce_scatter does not take T={num_tokens}, H={h}, "
            f"topk={topk}, E={num_experts}, Ks={shared_act.shape[1]}"
        )
    nb = num_tokens // TB
    maxt = tc.max_tiles(TB, topk, num_experts)
    tiles, counts, rows = tc._plan(
        pos.astype(jnp.int32), valid, group_sizes, num_tokens, topk, TB
    )
    if x.shape[0] % _TILE_ROWS:
        x = jnp.pad(x, ((0, _TILE_ROWS - x.shape[0] % _TILE_ROWS), (0, 0)))
    valid_rows = jnp.sum(group_sizes, dtype=jnp.int32)[None]
    w = weights.reshape(nb, -1, 128)
    if w.dtype != BF16:
        w = w.astype(F32)
    ws = shared_w if shared_w.dtype in _FP8_WEIGHTS else shared_w.astype(BF16)
    wscale = shared_scale.astype(BF16).reshape(2, 1, h // 2)
    nh = qrs.halves(num_tokens // _N, parts)
    sched, half, own = schedule(me, tab, num_tokens, nh)
    rank = me.reshape(1).astype(jnp.int32)
    call = _fused_call(
        num_tokens,
        h,
        nh,
        shared_act.shape[1],
        maxt,
        topk,
        float(routed_scale),
        ws.dtype,
        x.shape[0],
        w.dtype,
        interpret,
    )
    return call(
        tiles,
        counts,
        valid_rows,
        rank,
        jnp.asarray(tab),
        sched,
        half,
        own,
        rows,
        w,
        x,
        shared_act.astype(BF16),
        ws,
        wscale,
    )[0]
