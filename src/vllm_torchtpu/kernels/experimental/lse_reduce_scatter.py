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
"""Reduce-scatter of projected attention partials that merges their
log-sum-exps on the way, over the 16 cores of a 2x2x2 slice of 2-core chips
(rotated halving-doubling by remote DMAs, as
``rotated_collectives.reduce_scatter``).

Each core holds, for every row of every head, a partial output ``v`` (bf16,
normalized by its own softmax sum) and its log-sum-exp ``l``. Two partials of
the same row combine as

    l = logaddexp(l1, l2)
    v = v1 * exp(l1 - l) + v2 * exp(l2 - l)

which is associative and commutative, so the halving-doubling can merge them
in any order and the result is the softmax merge over every core: no core
needs the other cores' log-sum-exps first, and the all-gather of them that the
weighted reduce-scatter needs goes away. A partial with ``l = -inf`` (a core
that owns no key of the row) gets weight 0 whatever its value.

Each core's partial is projected through W_UV inside the kernel, head block by
head block, into the slot the reduce-scatter sends it from, so the V-space
partial never goes to HBM. The rows of each head block are split into three
parts, each running its own halving-doubling over the chip-mate link and then
the x, y and z chip links in another axis order, so every chip link carries a
part in every phase. Each part's log-sum-exps travel beside its rows as one
[16, 128] f32 tile (up to 2,048 rows). Each combine reads two bf16 blocks,
computes in float32 and rounds to bf16, as the bf16 reduce-scatter rounds
every partial sum.
"""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.rotated_collectives import (
    CORES,
    LANES,
    MESH,
    SUPPORTED_CORES,
    TABLE_WIDTH,
    _wait,
    spec_for,
    spec_for_table,
)

COLLECTIVE_ID = 15
ROW_TILE = LANES
LSE_ROWS = 16
MAX_PART_ROWS = LSE_ROWS * LANES
ROW_UNIT = 32
HEAD_GROUP = 16


def _column(w):
    """[1, 128] f32 -> [128, 128] f32 whose row i holds w[i] in every lane."""
    return jnp.transpose(jnp.broadcast_to(w, (ROW_TILE, ROW_TILE)))


def head_part_rows(tokens, parts=None, *, cores=CORES):
    """Rows per head of each part of `tokens` rows: whole 32-row units, as
    even as they go, so a part of 4 (or 8) heads fills whole 128-row tiles."""
    if parts is None:
        parts = spec_for(cores).nsub
    units = tokens // ROW_UNIT
    return [ROW_UNIT * (units // parts + (j < units % parts)) for j in range(parts)]


def _chunk_supported(tokens, heads, latent, vdim, cores=CORES):
    """Whether a chunk of `tokens` rows splits into `cores` head blocks of whole
    128-row part tiles (at most 2,048 rows each), with whole lane tiles."""
    if cores not in SUPPORTED_CORES:
        return False
    nsub = spec_for(cores).nsub
    if heads % cores or tokens % ROW_UNIT or tokens < nsub * ROW_UNIT:
        return False
    hb = heads // cores
    rows = [hb * p for p in head_part_rows(tokens, parts=nsub)]
    return (
        all(r % ROW_TILE == 0 for r in rows)
        and max(rows) <= MAX_PART_ROWS
        and latent % LANES == 0
        and vdim % LANES == 0
    )


def head_lse_tiles(lse, hb, cores=CORES):
    """[t, H] f32 log-sum-exps -> [cores * nsub, 16, 128] f32: per head block
    and part, the values of its heads' part rows in (head, row) order, padded
    with -inf."""
    tokens, _ = lse.shape
    nsub = spec_for(cores).nsub
    blocks = jnp.transpose(lse).reshape(cores, hb, tokens)
    tiles = []
    start = 0
    for size in head_part_rows(tokens, parts=nsub):
        part = blocks[:, :, start : start + size].reshape(cores, hb * size)
        part = jnp.pad(
            part, ((0, 0), (0, MAX_PART_ROWS - hb * size)), constant_values=-jnp.inf
        )
        tiles.append(part.reshape(cores, 1, LSE_ROWS, LANES))
        start += size
    return jnp.concatenate(tiles, axis=1).reshape(cores * nsub, LSE_ROWS, LANES)


def _merge_rows(dst, ldst, src, lsrc, rows, H):
    """(dst, ldst) = the merge of (dst, ldst) and (src, lsrc) over `rows` rows;
    a partial of weight 0 is dropped whatever its value (it may be NaN)."""
    n_tiles = rows // ROW_TILE
    vec_rows = (
        8
        if (H == 256 and n_tiles % 8 == 0)
        else (4 if (H == 256 and n_tiles % 4 == 0) else 0)
    )
    if vec_rows:
        for g in range(0, n_tiles, vec_rows):
            l1 = ldst[pl.ds(g, vec_rows), :]
            l2 = lsrc[pl.ds(g, vec_rows), :]
            hi = jnp.maximum(l1, l2)
            lo = jnp.minimum(l1, l2)
            live = hi > -jnp.inf
            d = jnp.where(lo > -jnp.inf, lo - hi, -jnp.inf)
            ed = jnp.exp(d)
            s = 1.0 + ed
            ldst[pl.ds(g, vec_rows), :] = jnp.where(live, hi + jnp.log(s), -jnp.inf)
            inv_s = 1.0 / s
            w_big = jnp.where(live, inv_s, 0.0)
            w_sml = jnp.where(live, ed * inv_s, 0.0)
            ge = l1 >= l2
            w1_all = jnp.where(ge, w_big, w_sml)
            w2_all = jnp.where(ge, w_sml, w_big)
            for a in range(vec_rows):
                w1 = _column(w1_all[a : a + 1, :])
                w2 = _column(w2_all[a : a + 1, :])
                rs = pl.ds((g + a) * ROW_TILE, ROW_TILE)
                for b in range(2):
                    cs = pl.ds(b * ROW_TILE, ROW_TILE)
                    v1 = dst[rs, cs].astype(jnp.float32)
                    v2 = src[rs, cs].astype(jnp.float32)
                    dst[rs, cs] = (
                        jnp.where(w1 > 0, v1 * w1, 0.0)
                        + jnp.where(w2 > 0, v2 * w2, 0.0)
                    ).astype(jnp.bfloat16)
        return

    CC = 512 if H % 512 == 0 else LANES

    def tile(a, carry):
        l1 = ldst[pl.ds(a, 1), :]
        l2 = lsrc[pl.ds(a, 1), :]
        m = jnp.maximum(l1, l2)
        shift = jnp.where(m == -jnp.inf, 0.0, m)
        e1 = jnp.exp(l1 - shift)
        e2 = jnp.exp(l2 - shift)
        s = e1 + e2
        live = s > 0
        safe = jnp.where(live, s, 1.0)
        ldst[pl.ds(a, 1), :] = jnp.where(live, shift + jnp.log(safe), -jnp.inf)
        w1 = _column(jnp.where(live, e1 / safe, 0.0))
        w2 = _column(jnp.where(live, e2 / safe, 0.0))
        if CC != ROW_TILE:
            w1 = jnp.tile(w1, (1, CC // ROW_TILE))
            w2 = jnp.tile(w2, (1, CC // ROW_TILE))
        rs = pl.ds(pl.multiple_of(a * ROW_TILE, ROW_TILE), ROW_TILE)

        def cols(b, carry2):
            cs = pl.ds(pl.multiple_of(b * CC, CC), CC)
            v1 = dst[rs, cs].astype(jnp.float32)
            v2 = src[rs, cs].astype(jnp.float32)
            dst[rs, cs] = (
                jnp.where(w1 > 0, v1 * w1, 0.0) + jnp.where(w2 > 0, v2 * w2, 0.0)
            ).astype(jnp.bfloat16)
            return carry2

        return lax.fori_loop(0, H // CC, cols, carry)

    lax.fori_loop(0, n_tiles, tile, 0)


CHUNK_TOKENS = 256
VMEM_CAP = 63 << 20
# 16-core defaults retained for callers: depth = phases (3 on 16 cores, 2 on 8),
# obufs = 3 on 16 cores (len(groups) = 3 * 2m) and 4 on 8 cores (2 * 2m).
DEPTH = 3
OBUFS = 3


def _depth_and_obufs(cores: int) -> tuple[int, int]:
    spec = spec_for(cores)
    return spec.phases, (3 if spec.nsub == 3 else 4)


def _chunks_need(chunk_tokens, heads, latent, vdim, w_bytes, cores=CORES):
    """Scoped VMEM bytes of `lse_matmul_reduce_scatter_chunks`."""
    spec = spec_for(cores)
    depth, obufs = _depth_and_obufs(cores)
    nsub, chips, slots = spec.nsub, spec.chips, spec.slots
    per_head = head_part_rows(chunk_tokens, parts=nsub)
    RS = heads // cores * max(per_head)
    return (
        (depth * nsub * slots + 2 * chips * nsub) * RS * vdim * 2
        + depth * (nsub * slots + cores * nsub) * LSE_ROWS * LANES * 4
        + heads * latent * vdim * w_bytes
        + heads * vdim * 4
        + obufs * max(per_head) * HEAD_GROUP * latent * 2
    )


def chunks_supports(
    tokens, heads, latent, vdim, w_bytes=1, chunk_tokens=CHUNK_TOKENS, cores=CORES
):
    """Shapes `lse_matmul_reduce_scatter_chunks` is written for: whole chunks
    of whole head-block part tiles, in 16-head groups of whole head blocks,
    with every buffer in scoped VMEM."""
    if cores not in SUPPORTED_CORES:
        return False
    hb = heads // cores
    if not (
        _chunk_supported(chunk_tokens, heads, latent, vdim, cores=cores)
        and heads % HEAD_GROUP == 0
        and (heads // HEAD_GROUP) % 2 == 0
        and HEAD_GROUP % hb == 0
        and hb % 2 == 0
        and _chunks_need(chunk_tokens, heads, latent, vdim, w_bytes, cores=cores)
        + (4 << 20)
        <= VMEM_CAP
    ):
        return False
    return tokens >= chunk_tokens and tokens % chunk_tokens == 0


def _head_pair(obuf, b, g, rows, latent, interpret, *, out_bf16=False):
    """Heads g and g + 1 (g even) of the o group in obuf[b], [rows, latent]
    f32 (or bf16 when `out_bf16`) each. The bf16 copy packs heads g and g + 1
    of a token into one 32-bit word, so one strided load of words reads both,
    and their halves are the two heads' values exactly."""
    RH = obuf.shape[2]
    low, high = [], []
    for t in range(latent // LANES):
        if interpret is None:
            words = obuf.at[b, t].reshape(RH * HEAD_GROUP, LANES).bitcast(jnp.uint32)
            w32 = words[pl.ds(g // 2, rows, stride=HEAD_GROUP // 2), :]
        else:
            # Interpret mode cannot reshape a ref: the same words by
            # pltpu.bitcast's semantics on the loaded tile.
            tile = obuf[b, t, pl.ds(0, rows)].reshape(rows * HEAD_GROUP, LANES)
            w32 = pltpu.bitcast(tile, jnp.uint32)[g // 2 :: HEAD_GROUP // 2]
        lo = lax.bitcast_convert_type(w32 << 16, jnp.float32)
        hi = lax.bitcast_convert_type(w32 & jnp.uint32(0xFFFF0000), jnp.float32)
        if out_bf16 and interpret is None:
            lo = lo.astype(jnp.bfloat16)
            hi = hi.astype(jnp.bfloat16)
        low.append(lo)
        high.append(hi)
    return jnp.concatenate(low, axis=1), jnp.concatenate(high, axis=1)


def lse_matmul_reduce_scatter_chunks(
    o_parts,
    w,
    w_scale,
    lse,
    rank,
    table,
    *,
    axis,
    other_ids=None,
    chunk_tokens=CHUNK_TOKENS,
    interpret=None,
    name=None,
    native_fp8_w=False,
):
    """The softmax merge over the cores of this core's V-space partials, as
    a reduce-scatter that merges log-sum-exps over a 16-core (2x2x2) or 8-core
    (2x2x1) slice: o_parts [span, H, C] bf16 (the attention calls' latent
    partials of every head, in row order; the last may repeat to fill a fixed
    count), w [H, C, V] (W_UV, fp8 or bf16), w_scale [H, V] f32 or None, lse
    [t, H] f32 for rows [0, t). Returns [H / cores, t, V] bf16: the merge of
    head block `rank`, heads-major. rank int32 [1] (this core's mesh index),
    table int32 [cores * TABLE_WIDTH] (``rotated_collectives.peer_table``
    "reduce_scatter"). other_ids: this core's index on each other mesh axis, if
    the mesh has any."""
    nparts = len(o_parts)
    if not nparts or len({x.shape for x in o_parts}) != 1:
        raise ValueError(
            "lse_matmul_reduce_scatter_chunks takes equal o parts, got "
            f"{[x.shape for x in o_parts]}"
        )
    if o_parts[0].dtype != jnp.bfloat16:
        raise ValueError(
            "lse_matmul_reduce_scatter_chunks reads 2 bf16 heads per 32-bit "
            f"word and takes bf16 o parts, got {o_parts[0].dtype}"
        )
    spec = spec_for_table(table)
    cores, chips, phases, nsub, slots = (
        spec.cores,
        spec.chips,
        spec.phases,
        spec.nsub,
        spec.slots,
    )
    depth, obufs = _depth_and_obufs(cores)
    top_k = phases - 1
    span, H, C = o_parts[0].shape
    tokens = lse.shape[0]
    V = w.shape[2]
    w_bytes = jnp.dtype(w.dtype).itemsize
    if (
        tokens > nparts * span
        or span % chunk_tokens
        or not chunks_supports(tokens, H, C, V, w_bytes, chunk_tokens, cores=cores)
    ):
        raise ValueError(
            f"lse_matmul_reduce_scatter_chunks ({cores} cores) does not take o parts "
            f"[{span}, {H}, {C}], "
            f"{tokens} rows in chunks of {chunk_tokens}, V {V}, W {w.dtype}"
        )
    per_part = span // chunk_tokens
    chunks = tokens // chunk_tokens
    hb = H // cores
    per_head = head_part_rows(chunk_tokens, parts=nsub)
    starts = [sum(per_head[:j]) for j in range(nsub)]
    sizes = [hb * p for p in per_head]
    RS = max(sizes)
    RH = max(per_head)
    scaled = w_scale is not None
    use_native_fp8 = bool(
        native_fp8_w and w.dtype == jnp.float8_e4m3fn and interpret is None
    )
    groups = [(j, q) for j in range(nsub) for q in range(H // HEAD_GROUP)]
    # Group n of every chunk uses o buffer n mod obufs, so the rotation runs
    # on across chunks.
    assert len(groups) % obufs == 0 and len(groups) >= 2
    ltiles = cores * nsub
    SENT, KEPT = 0, 1

    def peer(p):
        return {**(other_ids or {}), axis: p}

    def kernel(rank_ref, t_ref, *refs):
        o_refs = refs[:nparts]
        (
            w_ref,
            s_ref,
            l_ref,
            out_ref,
            buf,
            lbuf,
            pair,
            lown,
            wbuf,
            sbuf,
            obuf,
            wsem,
            osem_in,
            lsem,
            send,
            recv,
            msend,
            osem,
            free,
        ) = refs[nparts:]
        base = rank_ref[0] * TABLE_WIDTH

        def at(column):
            return t_ref[base + column]

        mate = at(spec.mate)
        peers = [mate] + [at(spec.partner + k) for k in range(phases)]
        barrier = pltpu.get_barrier_semaphore()

        weights = [pltpu.make_async_copy(w_ref, wbuf, wsem.at[0])]
        if scaled:
            weights.append(pltpu.make_async_copy(s_ref, sbuf, wsem.at[1]))
        for c in weights:
            c.start()

        def slot(b, j, s):
            return buf.at[(b * nsub + j) * slots + s, pl.ds(0, sizes[j])]

        def lslot(b, j, s):
            return lbuf.at[(b * nsub + j) * slots + s]

        def rsem(b, j, s):
            return recv.at[(b * nsub + j) * slots + s]

        def o_group(o_ref, row, n):
            j, q = groups[n]
            return [
                pltpu.make_async_copy(
                    o_ref.at[
                        pl.ds(row + starts[j], per_head[j]),
                        pl.ds(q * HEAD_GROUP, HEAD_GROUP),
                        pl.ds(t * LANES, LANES),
                    ],
                    obuf.at[n % obufs, t, pl.ds(0, per_head[j])],
                    osem_in.at[n % obufs],
                )
                for t in range(C // LANES)
            ]

        def o_start(c, n):
            c = jnp.int32(c)
            row = lax.rem(c, per_part) * chunk_tokens
            for a, o_ref in enumerate(o_refs):

                @pl.when(c // per_part == a)
                def _(*, o_ref=o_ref):
                    for d in o_group(o_ref, row, n):
                        d.start()

        def o_wait(n):
            for d in o_group(o_refs[0], 0, n):
                d.wait()

        def own_lses(c, b):
            return pltpu.make_async_copy(
                l_ref.at[pl.ds(c * ltiles, ltiles)],
                lown.at[pl.ds(b * ltiles, ltiles)],
                lsem.at[b],
            )

        def place(block, j):
            """(slot i, SENT or KEPT) of head block `block` in part j."""
            i = jnp.int32(0)
            side = jnp.int32(KEPT)
            for k in range(chips):
                to_mate = at(spec.rs_to_mate + j * chips + k) == block
                kept = at(spec.rs_own + j * chips + k) == block
                i = jnp.where(to_mate | kept, k, i)
                side = jnp.where(to_mate, SENT, side)
            return i, side

        def mate_sends_done(b):
            """Wait for the mate sends (blocks and log-sum-exps) of the chunk
            in set b."""
            for j in range(nsub):
                _wait(
                    buf.at[pl.ds((b * nsub + j) * slots, chips), pl.ds(0, sizes[j])],
                    msend.at[b],
                )
            _wait(lbuf.at[pl.ds(b * nsub * slots, chips * nsub)], msend.at[b])

        def project(c, n):
            b = lax.rem(c, depth)
            j, q = groups[n]
            rows = per_head[j]
            if n == 0:
                own_lses(c, b).start()

                # The projected blocks keep 1 set: chunk c - 1's mate sends
                # read them until they complete (its kept blocks are merged
                # by now).
                @pl.when(c >= 1)
                def _():
                    mate_sends_done(lax.rem(c + depth - 1, depth))

            # Group n + 2 goes into an o buffer finished >= 1 group ago.
            if n + 2 < len(groups):
                o_start(c, n + 2)
            else:

                @pl.when(c + 1 < chunks)
                def _():
                    o_start(c + 1, n + 2 - len(groups))

            o_wait(n)
            for blk in range(HEAD_GROUP // hb):
                block = q * (HEAD_GROUP // hb) + blk
                i, side = place(block, j)
                dst = pair.at[j * chips + i, side]
                for h in range(0, hb, 2):
                    g = blk * hb + h
                    for k, x in enumerate(
                        _head_pair(
                            obuf,
                            n % obufs,
                            g,
                            rows,
                            C,
                            interpret,
                            out_bf16=use_native_fp8,
                        )
                    ):
                        head = q * HEAD_GROUP + g + k
                        w_h = (
                            wbuf[head]
                            if use_native_fp8
                            else wbuf[head].astype(jnp.bfloat16)
                        )
                        y = lax.dot_general(
                            x if use_native_fp8 else x.astype(jnp.bfloat16),
                            w_h,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                        if scaled:
                            y = y * sbuf[pl.ds(head, 1), :]
                        dst[pl.ds((h + k) * rows, rows), :] = y.astype(jnp.bfloat16)

                if n == 0 and blk == 0:
                    # The entry barrier: every peer is in this call before
                    # the first copy or signal to it.
                    @pl.when(c == 0)
                    def _():
                        pl.semaphore_wait(barrier, len(peers))

                    @pl.when(c >= depth)
                    def _():
                        pl.semaphore_wait(free.at[b], len(peers))

                @pl.when(side == SENT)
                def _(*, i=i, block=block):
                    rv = rsem(b, j, i)
                    for src, dst_ in (
                        (
                            pair.at[j * chips + i, SENT, pl.ds(0, sizes[j])],
                            slot(b, j, i),
                        ),
                        (l_ref.at[(c * cores + block) * nsub + j], lslot(b, j, i)),
                    ):
                        pltpu.make_async_remote_copy(
                            src,
                            dst_,
                            msend.at[b],
                            rv,
                            device_id=peer(mate),
                            device_id_type=MESH,
                        ).start()

        def arrived(b, j, s):
            _wait(slot(b, j, s), rsem(b, j, s))
            _wait(lslot(b, j, s), rsem(b, j, s))

        def complete(c, j, i):
            """Slot i of part j = the merge of the mate's partial and this
            core's own block."""
            b = lax.rem(c, depth)
            arrived(b, j, i)
            own = lown.at[b * ltiles + at(spec.rs_own + j * chips + i) * nsub + j]
            _merge_rows(
                slot(b, j, i),
                lslot(b, j, i),
                pair.at[j * chips + i, KEPT, pl.ds(0, sizes[j])],
                own,
                sizes[j],
                V,
            )

        def send_slot(c, j, k, i):
            """Send slot i of part j, chip phase k, to its partner."""
            b = lax.rem(c, depth)
            dst = spec.base[k] + i - 2**k
            partner = at(spec.partner + j * phases + k)
            for src, dst_ in (
                (slot(b, j, i), slot(b, j, dst)),
                (lslot(b, j, i), lslot(b, j, dst)),
            ):
                pltpu.make_async_remote_copy(
                    src,
                    dst_,
                    send.at[b],
                    rsem(b, j, dst),
                    device_id=peer(partner),
                    device_id_type=MESH,
                ).start()

        def send_top_phase(c, j):
            if j == 0:
                own_lses(c, lax.rem(c, depth)).wait()
            for i in spec.sends[top_k]:
                complete(c, j, i)
                send_slot(c, j, top_k, i)

        def merge_phase(c, j, k):
            """Phase k's merges of part j; for k > 0 each slot that phase
            k - 1 sends goes out as soon as it and the slots sent before it
            are merged (the send order stays spec.sends[k - 1])."""
            b = lax.rem(c, depth)
            pending = list(spec.sends[k - 1]) if k else []
            merged = set()
            for i in spec.priority[k]:
                if k == top_k:
                    complete(c, j, i)
                s = spec.base[k] + i
                arrived(b, j, s)
                _merge_rows(
                    slot(b, j, i),
                    lslot(b, j, i),
                    slot(b, j, s),
                    lslot(b, j, s),
                    sizes[j],
                    V,
                )
                merged.add(i)
                while pending and pending[0] in merged:
                    send_slot(c, j, k - 1, pending.pop(0))
            assert not pending

        def finish(c):
            b = lax.rem(c, depth)
            outs = [
                pltpu.make_async_copy(
                    buf.at[
                        b * nsub * slots + j * slots,
                        pl.ds(h * per_head[j], per_head[j]),
                    ],
                    out_ref.at[h, pl.ds(c * chunk_tokens + starts[j], per_head[j])],
                    osem,
                )
                for j in range(nsub)
                for h in range(hb)
            ]
            for d in outs:
                d.start()
            for j in range(nsub):
                first = (b * nsub + j) * slots
                _wait(buf.at[pl.ds(first, chips - 1), pl.ds(0, sizes[j])], send.at[b])
            _wait(lbuf.at[pl.ds(b * nsub * slots, (chips - 1) * nsub)], send.at[b])

            # The next chunk's projection waited for these mate sends.
            @pl.when(c + 1 >= chunks)
            def _():
                mate_sends_done(b)

            for d in outs:
                d.wait()

            @pl.when(c + depth < chunks)
            def _():
                for p in peers:
                    pl.semaphore_signal(
                        free.at[b], 1, device_id=peer(p), device_id_type=MESH
                    )

        def proj_steps(c):
            steps = []
            for n, (j, _) in enumerate(groups):

                def step(n=n, j=j):
                    project(c, n)
                    if n + 1 == len(groups) or groups[n + 1][0] != j:
                        send_top_phase(c, j)

                steps.append(step)
            return steps

        # The W_UV load and chunk 0's first 2 o groups need no peer: they
        # start before the barrier, and its wait is in chunk 0's projection,
        # just before the first mate send.
        o_start(0, 0)
        o_start(0, 1)
        for p in peers:
            pl.semaphore_signal(barrier, 1, device_id=peer(p), device_id_type=MESH)
        for d in weights:
            d.wait()

        def body(i, carry):
            if phases == 3:
                for j in range(nsub):
                    pl.when((i >= 1) & (i <= chunks))(
                        lambda j=j: merge_phase(i - 1, j, 2)
                    )
                for j in range(nsub):
                    pl.when(i >= 2)(lambda j=j: merge_phase(i - 2, j, 1))
                for step in proj_steps(i):
                    pl.when(i < chunks)(step)
                for j in range(nsub):
                    pl.when(i >= 2)(lambda j=j: merge_phase(i - 2, j, 0))
                pl.when(i >= 2)(lambda: finish(i - 2))
            else:
                for j in range(nsub):
                    pl.when((i >= 1) & (i <= chunks))(
                        lambda j=j: merge_phase(i - 1, j, 1)
                    )
                for step in proj_steps(i):
                    pl.when(i < chunks)(step)
                for j in range(nsub):
                    pl.when(i >= 1)(lambda j=j: merge_phase(i - 1, j, 0))
                pl.when(i >= 1)(lambda: finish(i - 1))
            return carry

        lax.fori_loop(0, chunks + depth - 1, body, 0)

    need = _chunks_need(chunk_tokens, H, C, V, w_bytes, cores=cores)
    kw = {"interpret": interpret} if interpret is not None else {}
    scale = (w_scale if scaled else jnp.zeros((H, V), jnp.float32)).astype(jnp.float32)
    lses = jax.vmap(lambda x: head_lse_tiles(x, hb, cores=cores))(
        lse.astype(jnp.float32).reshape(chunks, chunk_tokens, H)
    ).reshape(chunks * ltiles, LSE_ROWS, LANES)
    default_name = (
        f"lse_matmul_reduce_scatter_chunks_n{cores}_t{tokens}"
        f"_c{chunk_tokens}_h{H}_c{C}_v{V}"
        + ("-wfp8" if native_fp8_w and w.dtype == jnp.float8_e4m3fn else "")
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((hb, tokens, V), jnp.bfloat16),
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)] * 2
        + [pl.BlockSpec(memory_space=pl.ANY)] * (nparts + 3),
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        scratch_shapes=[
            pltpu.VMEM((depth * nsub * slots, RS, V), jnp.bfloat16),
            pltpu.VMEM((depth * nsub * slots, LSE_ROWS, LANES), jnp.float32),
            pltpu.VMEM((chips * nsub, 2, RS, V), jnp.bfloat16),
            pltpu.VMEM((depth * ltiles, LSE_ROWS, LANES), jnp.float32),
            pltpu.VMEM((H, C, V), w.dtype),
            pltpu.VMEM((H, V), jnp.float32),
            pltpu.VMEM((obufs, C // LANES, RH, HEAD_GROUP, LANES), o_parts[0].dtype),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((obufs,)),
            pltpu.SemaphoreType.DMA((depth,)),
            pltpu.SemaphoreType.DMA((depth,)),
            pltpu.SemaphoreType.DMA((depth * nsub * slots,)),
            pltpu.SemaphoreType.DMA((depth,)),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.REGULAR((depth,)),
        ],
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=min(max(32 << 20, need + (8 << 20)), VMEM_CAP),
        ),
        name=name or default_name,
        **kw,
    )(
        rank.reshape(1).astype(jnp.int32),
        table,
        *o_parts,
        w,
        scale,
        lses,
    )
