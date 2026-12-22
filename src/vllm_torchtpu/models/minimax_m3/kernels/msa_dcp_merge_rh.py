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
"""The MSA DCP head merge of a decode step as one Pallas call per rank: the
LSE merge of every rank's partial attention output of every head, reduced
onto the head block's owner along a recursive-halving tree over the 8
TensorCores of a tpu7x 2x2x1, then normalized and unrotated in place.

The XLA path (`msa_dcp_heads._merge_partials_lse_free`) scales the
partials in one kernel, reduce-scatters ``[64, T + R, 128]`` bf16 with
XLA's collective and divides and unrotates in two fusions after it. Here
the tree is `tp_all_reduce_rh`'s reduce-scatter half (the same layout
table), with head blocks as its chunks:

1. d2d: each core sends its sibling the raw bf16 partials and f32 LSEs of
   the 4 head blocks the sibling's half owns (DMA straight from HBM, no
   compute ahead of it).
2. ICI, first chip dimension: the pair's merge of 2 of the core's 4 blocks
   goes to the same-index core of the neighbouring chip; 2 are kept.
3. ICI, second dimension: the 4-core merge of 1 block goes on, 1 is kept.
4. The owner merges the last block, unrotates it and writes it token-major
   (the output projection's input layout).

A partial on the wire is normalized (``sum w o / sum w`` of the cores it
holds, every value inside the range of the value rows it mixes) with the
LSE of its weights, so any number of merges needs no shared scale. Wire
"i8" sends it as int8 with one f32 absmax scale per (head, token) row:
about half the ICI bytes of bf16 (`wire_bytes`); "bf16" for steps whose
rows do not tile int8 (multiples of 32) or are latency bound. Every merge
is in f32; the result is rounded to bf16 once before the unrotation, as
the XLA path rounds it. A token no rank attended (every LSE -inf) gets 0.

Steps of up to `DIRECT_MAX_TOKENS` rows are latency bound: they merge in one
hop instead (`_call_direct`), every core sending each other core the raw
partials of that core's head block, with the all-to-all merge's arithmetic.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import tp_all_reduce
from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh

BF16, F32, I8 = jnp.bfloat16, jnp.float32, jnp.int8
WIRES = ("i8", "bf16")
DCP = 8
# The TP all-reduce kernels and the DCP exchange use 0 too: every core waits
# only for data its partners send after their own barrier.
COLLECTIVE_ID = 0
_LANES = 128
# Rows of the layout table: tp_all_reduce_rh's, then OWNER + k = the mesh
# index that owns tree chunk k (whose head block chunk k carries).
OWNER = rh._TAB_ROWS
_TAB_ROWS = OWNER + DCP
# Rows of a wire chunk's f32 side rows: the LSE of each of its heads, then
# each head's dequantization scale (unused by wire "bf16").
_LSE, _SCALE = 0, 1
# A call's duration as XLA should see it (`merge(estimate=True)`), fitted on a
# served tpu7x decode capture of 64 heads x 128 dims, wire i8: 13.8 us at 128
# rows, 16.8 us at 192 (median of each). A scheduling hint, not a model.
EST_FIXED_US = 7.7
EST_US_PER_MIB = 3.0
# Rows up to which the bf16 wire still splits its heads in two parts
# (`default_parts`). 8-TC tpu7x bench (64 heads x 128 dims, 3 reps), per call,
# one part -> two: i8 T32 10.72 -> 10.15 us, T64 12.35 -> 11.41, T128 13.92 ->
# 12.36, T192 16.98 -> 15.34, T256 18.27 -> 17.22, T512 29.06 -> 29.07; bf16 T16
# 9.80 -> 9.68, T48 11.86 -> 11.19, T128 15.89 -> 15.75, T192 21.50 -> 22.06.
_BF16_PARTS_MAX_TOKENS = 128
# Steps of at most this many rows merge in one hop (`_call_direct`) instead of
# the tree's three.
DIRECT_MAX_TOKENS = 16


def layout_table(devices) -> np.ndarray:
    """int32 [_TAB_ROWS, 8] over the mesh order (devices with `.coords` and
    `.core_on_chip`, a 2x2x1 of 4 chips x 2 cores): `tp_all_reduce_rh`'s
    table and the owner of each tree chunk."""
    tab = rh.layout_table(devices)
    owner = np.zeros((DCP, DCP), np.int32)
    for i in range(DCP):
        owner[int(tab[rh.OWN, i])] = i
    return np.concatenate([tab, owner]).astype(np.int32)


def layout_ok(devices) -> bool:
    """Whether devices (mesh order, with `.coords` and `.core_on_chip`) are
    the 4 chips x 2 cores `layout_table` takes."""
    cores = {(tuple(d.coords[:2]), int(d.core_on_chip)) for d in devices}
    return (len(devices) == DCP and len(cores) == DCP
            and len({c for c, _ in cores}) == DCP // 2 and {k for _, k in cores} == {0, 1})


def supported(num_heads: int, num_tokens: int, head_dim: int, dcp: int, wire: str) -> bool:
    """Whether `merge` takes partials ``[num_heads, num_tokens, head_dim]``
    of a DCP group of `dcp` ranks over `wire`."""
    rows = 32 if wire == "i8" else 16
    return (
        dcp == DCP
        and wire in WIRES
        and num_heads % (8 * DCP) == 0
        and head_dim == _LANES
        and num_tokens > 0
        and num_tokens % rows == 0
    )


def _padded(num_tokens: int) -> int:
    return -(-num_tokens // _LANES) * _LANES


def wire_bytes(num_heads: int, num_tokens: int, head_dim: int, wire: str) -> int:
    """Bytes of one chunk (a rank's head block) on the chip-to-chip wire."""
    local = num_heads // DCP
    item = 1 if wire == "i8" else 2
    return local * num_tokens * head_dim * item + 2 * local * _padded(num_tokens) * 4


def vmem_bytes(num_heads: int, num_tokens: int, head_dim: int, wire: str) -> int:
    local = num_heads // DCP
    tp = _padded(num_tokens)
    block = local * num_tokens * head_dim
    lse = local * tp * 4
    wire_block = block * (1 if wire == "i8" else 2) + 2 * lse
    total = 2 * 4 * (block * 2 + lse)  # own blocks + the sibling's
    total += 2 * (block * 4 + lse)  # kept merges
    total += 6 * wire_block  # stage 2 (2 out, 2 in) and stage 3 (1 out, 1 in)
    total += tp * _LANES * 4 + 2 * lse  # scale columns, weight rows
    total += num_tokens * local * head_dim * 2 + head_dim * head_dim * 2  # out, hadamard
    return total


def _quantize(o):
    """f32 ``[T, D]`` -> (int8 ``[T, D]``, f32 scales ``[T, 1]``): one absmax
    scale per row, ``q = round(o * 127 / absmax)``."""
    amax = jnp.max(jnp.abs(o), axis=1, keepdims=True)
    inv = jnp.where(amax > 0, 127.0 / jnp.where(amax > 0, amax, 1.0), 0.0)
    q = jnp.round(o * inv).astype(jnp.int32).astype(I8)
    return q, amax * (1.0 / 127.0)


def _lse_merge(fac_ref, a, b, h0, hp, num_tokens, emit):
    """The LSE merge of partials a and b over heads ``h0 .. h0 + hp``:
    ``emit(h, o)`` per head with ``o [T, D]`` f32 normalized; returns the
    merged LSE rows ``[hp, T]``. A partial is ``(values(h) -> [T, D], lse
    [hp, T], scale [hp, T] or None)``. The per-row weights are computed on
    rows (tokens on lanes) and turned into columns by one transpose of
    ``fac_ref [2 * hp, tp]``."""
    T = num_tokens
    (va, la, sa), (vb, lb, sb) = a, b
    m = jnp.maximum(la, lb)
    m = jnp.where(m == -jnp.inf, 0.0, m)
    wa, wb = jnp.exp(la - m), jnp.exp(lb - m)
    s = wa + wb
    inv = jnp.where(s > 0, 1.0 / jnp.where(s > 0, s, 1.0), 0.0)
    fa, fb = wa * inv, wb * inv
    fac_ref[:hp, :T] = fa if sa is None else fa * sa
    fac_ref[hp:, :T] = fb if sb is None else fb * sb
    fac = fac_ref[...].T  # [tp, 2 * hp]
    for h in range(hp):
        # A zero weight meets a zero partial (a rank that attended nothing
        # for a token writes zeros), never NaN.
        emit(h0 + h, va(h0 + h) * fac[:T, h:h + 1]
             + vb(h0 + h) * fac[:T, hp + h:hp + h + 1])
    return m + jnp.log(s)


def cost_estimate(num_heads: int, num_tokens: int, head_dim: int) -> pl.CostEstimate:
    """A call's expected duration, stated as flops (XLA times a custom call
    by its flops alone; `tp_all_reduce.cost_estimate`). Without it the call
    looks free, and memory-space assignment cannot place a weight prefetch
    under it. Scaled by the bf16 partials' bytes."""
    partial_bytes = num_heads * num_tokens * head_dim * 2
    us = EST_FIXED_US + EST_US_PER_MIB * partial_bytes / (1 << 20)
    return pl.CostEstimate(
        flops=int(us * tp_all_reduce.PEAK_FLOPS_PER_US),
        transcendentals=0,
        bytes_accessed=2 * partial_bytes,
    )


@functools.cache
def _call(num_heads: int, num_tokens: int, head_dim: int, wire: str, parts: int,
          axis: str, interpret: bool, estimate: bool = False):
    local = num_heads // DCP
    hp = local // parts  # heads per part: a part moves on as soon as it is merged
    T, D = num_tokens, head_dim
    tp = _padded(T)
    wdt = I8 if wire == "i8" else BF16

    def device(d):
        # The CPU interpreter's discharge of a remote DMA takes a bare index
        # on a 1-D mesh; TPU takes the named axis.
        return d if interpret else {axis: d}

    def kernel(rank_ref, tab_ref, o_hbm, lse_hbm, had_ref, y_ref,
               own_o, own_l, s1_o, s1_l, keep_o, keep_l,
               s2_src, s2_side, s2_in, s2_in_side, s3_src, s3_side, s3_in, s3_in_side,
               cols_ref, fac_ref,
               load_sem, s1_send, s1_recv, s2_send, s2_recv, s3_send, s3_recv):
        me = rank_ref[0]
        sib = tab_ref[rh.SIB, me]
        p2 = tab_ref[rh.P2, me]
        p3 = tab_ref[rh.P3, me]
        own = tab_ref[rh.OWN, me]
        p3own = tab_ref[rh.P3OWN, me]

        def heads(k):
            """Rows of tree chunk k's head block in [H, ...]."""
            return pl.ds(pl.multiple_of(tab_ref[OWNER + k, me] * local, local), local)

        def remote(src, dst, ssem, rsem, dev):
            c = pltpu.make_async_remote_copy(src, dst, ssem, rsem, device_id=device(dev),
                                             device_id_type=pl.DeviceIdType.MESH)
            c.start()
            return c

        def wait(ref, sem):
            pltpu.make_async_copy(ref, ref, sem).wait()

        for i in range(4):
            k = tab_ref[rh.ORDER + i, me]
            j = jax.lax.rem(k, 4)
            for src, dst, n in ((o_hbm, own_o, 0), (lse_hbm, own_l, 1)):
                pltpu.make_async_copy(src.at[heads(k)], dst.at[j], load_sem.at[j, n]).start()

        barrier = pltpu.get_barrier_semaphore()
        for d in (sib, p2, p3):
            pl.semaphore_signal(barrier, inc=1, device_id=device(d),
                                device_id_type=pl.DeviceIdType.MESH)
        pl.semaphore_wait(barrier, 3)

        sends = []
        for i in range(4):  # the sibling's blocks, raw, in the order it merges them
            k = tab_ref[rh.SIBORDER + i, me]
            j = jax.lax.rem(k, 4)
            sends.append(remote(o_hbm.at[heads(k)], s1_o.at[j], s1_send.at[i, 0],
                                s1_recv.at[j, 0], sib))
            sends.append(remote(lse_hbm.at[heads(k)], s1_l.at[j], s1_send.at[i, 1],
                                s1_recv.at[j, 1], sib))

        lane = jax.lax.broadcasted_iota(jnp.int32, (T, _LANES), 1)

        def merge(a, b, h0, emit):
            return _lse_merge(fac_ref, a, b, h0, hp, T, emit)

        def raw(o_ref, l_ref, j, p):
            lse = l_ref[j, p * hp:(p + 1) * hp]
            return (lambda h: o_ref[j, h].astype(F32), lse, None)

        def wired(q_ref, side_ref, s, p):
            scale = side_ref[s, p, _SCALE, :, :T] if wire == "i8" else None
            lse = side_ref[s, p, _LSE, :, :T]
            return (lambda h: q_ref[s, h].astype(F32), lse, scale)

        def kept(s, p):
            return (lambda h: keep_o[s, h], keep_l[s, p], None)

        def to_wire(src, dst, side_dst, s, p):
            """Merge part p into wire chunk ``dst[s]`` and its side rows."""
            acc = [jnp.zeros((T, _LANES), F32)]

            def emit(h, o):
                if wire == "i8":
                    q, scale = _quantize(o)
                    dst[s, h] = q
                    acc[0] = jnp.where(lane == h - p * hp, scale, acc[0])
                else:
                    dst[s, h] = o.astype(BF16)

            side_dst[s, p, _LSE, :, :T] = merge(*src, p * hp, emit)
            if wire == "i8":
                cols_ref[:T] = acc[0]
                side_dst[s, p, _SCALE] = cols_ref[...].T[:hp]

        def to_keep(src, s, p):
            def emit(h, o):
                keep_o[s, h] = o

            keep_l[s, p] = merge(*src, p * hp, emit)

        def send(src, side, dst, dst_side, ssem, rsem, p, dev):
            rows = pl.ds(p * hp, hp)
            sends.append(
                remote(src.at[rows], dst.at[rows], ssem.at[p, 0], rsem.at[p, 0], dev))
            sends.append(
                remote(side.at[p], dst_side.at[p], ssem.at[p, 1], rsem.at[p, 1], dev))

        def wait_part(dst, dst_side, rsem, p):
            wait(dst.at[pl.ds(p * hp, hp)], rsem.at[p, 0])
            wait(dst_side.at[p], rsem.at[p, 1])

        # Stage 1 merges (own + sibling); the first two go on to p2.
        for i in range(4):
            k = tab_ref[rh.ORDER + i, me]
            j = jax.lax.rem(k, 4)
            wait(own_o.at[j], load_sem.at[j, 0])
            wait(own_l.at[j], load_sem.at[j, 1])
            wait(s1_o.at[j], s1_recv.at[j, 0])
            wait(s1_l.at[j], s1_recv.at[j, 1])
            s = jax.lax.rem(k, 2)
            for p in range(parts):
                src = (raw(own_o, own_l, j, p), raw(s1_o, s1_l, j, p))
                if i < 2:
                    to_wire(src, s2_src, s2_side, i, p)
                    send(s2_src.at[i], s2_side.at[i], s2_in.at[s], s2_in_side.at[s],
                         s2_send.at[i], s2_recv.at[s], p, p2)
                else:
                    to_keep(src, s, p)

        # Stage 2: p2's merges of the two kept blocks; p3's block goes on.
        for idx, k in enumerate((p3own, own)):
            s = jax.lax.rem(k, 2)
            for p in range(parts):
                wait_part(s2_in.at[s], s2_in_side.at[s], s2_recv.at[s], p)
                src = (kept(s, p), wired(s2_in, s2_in_side, s, p))
                if idx == 0:
                    to_wire(src, s3_src, s3_side, 0, p)
                    send(s3_src.at[0], s3_side.at[0], s3_in.at[0], s3_in_side.at[0],
                         s3_send, s3_recv, p, p3)
                else:
                    to_keep(src, s, p)

        # Stage 3: the owner's last merge, unrotated, token-major.
        hadamard = had_ref[...]

        def emit_out(h, o):
            o = jnp.dot(o.astype(BF16), hadamard, preferred_element_type=F32)
            y_ref[:, h * D:(h + 1) * D] = (o * (1.0 / D)).astype(BF16)

        s = jax.lax.rem(own, 2)
        for p in range(parts):
            wait_part(s3_in.at[0], s3_in_side.at[0], s3_recv, p)
            merge(kept(s, p), wired(s3_in, s3_in_side, 0, p), p * hp, emit_out)
        for c in sends:
            c.wait_send()

    block = (local, T, D)
    side = (parts, 2, hp, tp)
    scratch = [
        pltpu.VMEM((4, *block), BF16), pltpu.VMEM((4, local, T), F32),  # own
        pltpu.VMEM((4, *block), BF16), pltpu.VMEM((4, local, T), F32),  # sibling's
        pltpu.VMEM((2, *block), F32), pltpu.VMEM((2, parts, hp, T), F32),  # kept
        pltpu.VMEM((2, *block), wdt), pltpu.VMEM((2, *side), F32),  # s2 out
        pltpu.VMEM((2, *block), wdt), pltpu.VMEM((2, *side), F32),  # s2 in
        pltpu.VMEM((1, *block), wdt), pltpu.VMEM((1, *side), F32),  # s3 out
        pltpu.VMEM((1, *block), wdt), pltpu.VMEM((1, *side), F32),  # s3 in
        pltpu.VMEM((tp, _LANES), F32),  # cols_ref: scale columns
        pltpu.VMEM((2 * hp, tp), F32),  # fac_ref: merge weight rows
        pltpu.SemaphoreType.DMA((4, 2)),  # load
        pltpu.SemaphoreType.DMA((4, 2)),  # s1_send
        pltpu.SemaphoreType.DMA((4, 2)),  # s1_recv
        pltpu.SemaphoreType.DMA((2, parts, 2)),  # s2_send
        pltpu.SemaphoreType.DMA((2, parts, 2)),  # s2_recv
        pltpu.SemaphoreType.DMA((parts, 2)),  # s3_send
        pltpu.SemaphoreType.DMA((parts, 2)),  # s3_recv
    ]
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((T, local * D), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[any_spec, any_spec, vmem],
            out_specs=vmem,
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=vmem_bytes(num_heads, T, D, wire) + (4 << 20),
        ),
        cost_estimate=cost_estimate(num_heads, T, D) if estimate else None,
        interpret=pltpu.InterpretParams() if interpret else False,
        name=f"minimax_m3_msa_dcp_merge_rh_{wire}",
    )


@functools.cache
def _call_direct(num_heads: int, num_tokens: int, head_dim: int, axis: str,
                 interpret: bool, estimate: bool = False):
    """`merge` of a small step in one hop: every core sends each other core
    the raw bf16 partials and f32 LSEs of that core's head block, then
    merges the 8 partials of its own block in f32 and unrotates them, with
    `msa_dcp.merge_partials`' arithmetic (the all-to-all merge's bits)."""
    local = num_heads // DCP
    T, D = num_tokens, head_dim
    tp = _padded(T)
    rows = DCP * local  # weight rows: rank r's head h at r * local + h

    def device(d):
        return d if interpret else {axis: d}

    def kernel(rank_ref, o_hbm, lse_hbm, had_ref, y_ref, part_o, part_l, fac_ref,
               load_sem, send_sem, recv_sem):
        me = rank_ref[0]
        mine = pl.ds(pl.multiple_of(me * local, local), local)
        own = [pltpu.make_async_copy(o_hbm.at[mine], part_o.at[me], load_sem.at[0]),
               pltpu.make_async_copy(lse_hbm.at[mine], part_l.at[me], load_sem.at[1])]
        for c in own:
            c.start()

        barrier = pltpu.get_barrier_semaphore()
        peers = [jax.lax.rem(me + j, DCP) for j in range(1, DCP)]
        for d in peers:
            pl.semaphore_signal(barrier, inc=1, device_id=device(d),
                                device_id_type=pl.DeviceIdType.MESH)
        pl.semaphore_wait(barrier, DCP - 1)

        sends = []
        for j, d in enumerate(peers):
            theirs = pl.ds(pl.multiple_of(d * local, local), local)
            for n, (src, dst) in enumerate(((o_hbm, part_o), (lse_hbm, part_l))):
                c = pltpu.make_async_remote_copy(
                    src.at[theirs], dst.at[me], send_sem.at[j, n], recv_sem.at[me, n],
                    device_id=device(d), device_id_type=pl.DeviceIdType.MESH)
                c.start()
                sends.append(c)
        for c in own:
            c.wait()
        for d in peers:  # d's partials land in slot d
            for n, dst in enumerate((part_o, part_l)):
                pltpu.make_async_copy(dst.at[d], dst.at[d], recv_sem.at[d, n]).wait()

        # `msa_dcp._merge_partials_kernel`'s arithmetic (keep the two in step).
        lse = part_l[...]  # [DCP, local, T]
        peak = jnp.max(lse, axis=0)
        peak = jnp.where(jnp.isinf(peak), 0.0, peak)
        total = peak + jnp.log(jnp.sum(jnp.exp(lse - peak[None]), axis=0))
        weight = jnp.exp(lse - total[None])
        weight = jnp.where(weight > 0, weight, 0.0)  # NaN (no rank attended) -> 0
        fac_ref[:, :T] = weight.reshape(rows, T)
        fac = fac_ref[...].T  # [tp, rows]: a weight column per (rank, head)
        hadamard = had_ref[...]
        for h in range(local):
            merged = None
            for r in range(DCP):
                # A rank that attended nothing for a token wrote a zero
                # partial, never NaN: a plain product.
                col = r * local + h
                term = part_o[r, h].astype(F32) * fac[:T, col:col + 1]
                merged = term if merged is None else merged + term
            o = jnp.dot(merged.astype(BF16), hadamard, preferred_element_type=F32)
            y_ref[:, h * D:(h + 1) * D] = (o * (1.0 / D)).astype(BF16)
        for c in sends:
            c.wait_send()

    scratch = [
        pltpu.VMEM((DCP, local, T, D), BF16),  # every rank's partials of my heads
        pltpu.VMEM((DCP, local, T), F32),  # and their LSEs
        pltpu.VMEM((rows, tp), F32),  # fac_ref: weight rows
        pltpu.SemaphoreType.DMA((2,)),  # own loads
        pltpu.SemaphoreType.DMA((DCP - 1, 2)),  # sends
        pltpu.SemaphoreType.DMA((DCP, 2)),  # receives, by source rank
    ]
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    vmem_bytes = (DCP * local * T * (D * 2 + 4) + rows * tp * 4 + tp * rows * 4
                  + T * local * D * 2 + D * D * 2)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((T, local * D), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[any_spec, any_spec, vmem],
            out_specs=vmem,
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=2 * vmem_bytes + (4 << 20),
        ),
        # The tree's fit still holds roughly: 8.3 us a 16-row call (8-TC bench).
        cost_estimate=cost_estimate(num_heads, T, D) if estimate else None,
        interpret=pltpu.InterpretParams() if interpret else False,
        name="minimax_m3_msa_dcp_merge_direct",
    )


def default_parts(wire: str, num_tokens: int) -> int:
    """`merge`'s head parts: the two halves of a rank's head block, so one
    half's hop overlaps the other's merge, except on the bf16 wire past
    `_BF16_PARTS_MAX_TOKENS` rows (its larger chunks gain nothing from it)."""
    return 2 if wire == "i8" or num_tokens <= _BF16_PARTS_MAX_TOKENS else 1


def merge(out: jax.Array, lse: jax.Array, rank: jax.Array, table: np.ndarray, axis: str,
          *, wire: str, parts: int | None = None, interpret: bool = False,
          estimate: bool = False) -> jax.Array:
    """Inside a ``shard_map`` over the DCP axis `axis` (mesh order
    `layout_table` ``table``; ``rank``: this rank's index on it): this
    rank's heads of the LSE merge of every rank's head-major partials ``out
    [H, T, D]`` bf16 (rotated values; zero where ``lse [H, T]`` is -inf, as
    `msa_sparse_attention_lse` writes them), unrotated, ``[T, H / 8, D]`` bf16. Needs `supported`.
    `parts` (dividing H / 8; `default_parts` when None): head groups that go
    on to the next hop one at a time, so a group's transfer overlaps the next
    group's merge (same values). Steps of up to `DIRECT_MAX_TOKENS` rows merge
    in one hop (`_call_direct`), whatever `wire`, `parts` and `table`."""
    num_heads, num_tokens, head_dim = out.shape
    if parts is None:
        parts = default_parts(wire, num_tokens)
    if not supported(num_heads, num_tokens, head_dim, DCP, wire):
        raise ValueError(f"msa_dcp_merge_rh: unsupported {out.shape} wire {wire}")
    if (num_heads // DCP) % parts:
        raise ValueError(f"msa_dcp_merge_rh: {parts} parts of {num_heads // DCP} heads")
    from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4

    hadamard = jnp.asarray(msa_fp4.hadamard(head_dim).T, BF16)
    rank = jnp.asarray(rank, jnp.int32).reshape(1)
    if num_tokens <= DIRECT_MAX_TOKENS:
        y = _call_direct(num_heads, num_tokens, head_dim, axis, interpret, estimate)(
            rank, out.astype(BF16), lse.astype(F32), hadamard)
        return y.reshape(num_tokens, num_heads // DCP, head_dim)
    y = _call(num_heads, num_tokens, head_dim, wire, parts, axis, interpret, estimate)(
        rank, jnp.asarray(table, jnp.int32), out.astype(BF16), lse.astype(F32),
        hadamard)
    return y.reshape(num_tokens, num_heads // DCP, head_dim)


# The merge run inside the decode attention call (`msa_attention_lse`
# `_attention_call` `fused`): the call attends one KV head a grid step, in
# each rank's tree consumption order (`ORDER` rows: the two chunks that go on
# to p2, then p3's, then its own; a chunk's head block is half of one KV
# head's query heads when siblings own the two blocks of a KV head), and runs
# the tree's hops between the steps (`FusedMerge.boundary`). Per-rank fields
# of `fused_table`:
_F_SIB, _F_P2, _F_P3 = 0, 1, 2
_F_HEAD = 3  # 4: the KV head attended at step i (chunk _F_CHUNK[i]'s)
_F_CHUNK = 7  # 4: ORDER[i]
_F_SIBSLOT = 11  # 4: the sibling's stage-1 slot for this rank's step-i partials
_F_KOFF = 15  # 4: query-head offset (0 / 1 blocks) of _F_CHUNK[i]'s block in its KV head
_F_SOFF = 19  # 4: the same of the sibling's block of KV head _F_HEAD[i]
FUSED_FIELDS = 23
# Step at which each rank's partner sends what a boundary consumes, as
# `FusedMerge.boundary` runs it: the sibling's stage-1 partials of ORDER[i]
# (consumed at boundaries 1, 2, 2, 3: two at the boundary they are sent, the
# sibling's first action there), p2's stage-2 chunks of ORDER[2] / ORDER[3]
# (sent at 1 / 2, consumed at 2 / 3), p3's stage-3 chunk (sent at 2).
_SIB_SENT = (0, 2, 1, 3)
_P2_SENT = (1, 2)
# Stage-1 slot of ORDER[i]'s partials: ORDER[3]'s arrive (sibling step 3,
# after its step-2 wait for this rank's step-2 partials) once ORDER[0]'s were
# merged (boundary 1), so they share a slot.
_S1_SLOT = (0, 1, 2, 0)


def fused_table(table: np.ndarray, num_kv_heads: int) -> np.ndarray | None:
    """int32 [8, FUSED_FIELDS]: each mesh index's `FusedMerge` fields from
    `layout_table` ``table``, or None when the fused schedule does not hold
    (siblings must own the two head blocks of a KV head, and every partner
    must send each hop a boundary ahead of its use, as `_SIB_SENT` /
    `_P2_SENT` say)."""
    if num_kv_heads != DCP // 2:
        return None
    owner = table[OWNER:, 0]
    sib = table[rh.SIB]
    if any(int(sib[r]) != r ^ 1 for r in range(DCP)):
        return None
    order = table[rh.ORDER:rh.ORDER + 4].T  # [rank, i]
    head = owner[order] // 2
    step = {r: {int(g): i for i, g in enumerate(head[r])} for r in range(DCP)}
    out = np.zeros((DCP, FUSED_FIELDS), np.int32)
    for r in range(DCP):
        s, p2, p3 = (int(table[k, r]) for k in (rh.SIB, rh.P2, rh.P3))
        if tuple(step[s][int(g)] for g in head[r]) != _SIB_SENT:
            return None
        if tuple(1 + list(order[p2]).index(k) for k in order[r, 2:]) != _P2_SENT:
            return None
        if order[p3, 2] != order[r, 3]:
            return None
        # The sibling's chunk of each KV head this rank attends, and its slot.
        sib_pos = [int(np.flatnonzero(head[s] == g)[0]) for g in head[r]]
        out[r, :3] = (s, p2, p3)
        out[r, _F_HEAD:_F_HEAD + 4] = head[r]
        out[r, _F_CHUNK:_F_CHUNK + 4] = order[r]
        out[r, _F_SIBSLOT:_F_SIBSLOT + 4] = [_S1_SLOT[j] for j in sib_pos]
        out[r, _F_KOFF:_F_KOFF + 4] = owner[order[r]] % 2
        out[r, _F_SOFF:_F_SOFF + 4] = owner[order[s, sib_pos]] % 2
    return out


def fused_scratch(local: int, num_tokens: int, head_dim: int, lse_cols: int) -> list:
    """`FusedMerge`'s scratch."""
    T, D, tp = num_tokens, head_dim, _padded(num_tokens)
    block = (local, T, D)
    side = (1, 2, local, tp)
    return [
        pltpu.VMEM((3, *block), BF16), pltpu.VMEM((3, local, lse_cols), F32),  # stage 1 in
        pltpu.VMEM((2, *block), BF16), pltpu.VMEM((2, local, lse_cols), F32),  # own, steps 0-1
        pltpu.VMEM((2, *block), BF16), pltpu.VMEM((2, *side), F32),  # s2 out
        pltpu.VMEM((2, *block), BF16), pltpu.VMEM((2, *side), F32),  # s2 in
        pltpu.VMEM((1, *block), BF16), pltpu.VMEM((1, *side), F32),  # s3 out
        pltpu.VMEM((1, *block), BF16), pltpu.VMEM((1, *side), F32),  # s3 in
        pltpu.VMEM((6 * local, tp), F32),  # merge weight rows (up to 3 merges)
        pltpu.SemaphoreType.DMA((4, 2)),  # s1 send (by step)
        pltpu.SemaphoreType.DMA((3, 2)),  # s1 recv (by slot)
        pltpu.SemaphoreType.DMA((2, 2)),  # own copies
        pltpu.SemaphoreType.DMA((2, 2)),  # s2 send
        pltpu.SemaphoreType.DMA((2, 2)),  # s2 recv (by chunk % 2)
        pltpu.SemaphoreType.DMA((2,)),  # s3 send
        pltpu.SemaphoreType.DMA((2,)),  # s3 recv
    ]


def fused_vmem_bytes(local: int, num_tokens: int, head_dim: int, lse_cols: int) -> int:
    """`fused_scratch`'s bytes."""
    T, D, tp = num_tokens, head_dim, _padded(num_tokens)
    block = local * T * D * 2
    rows = local * lse_cols * 4
    side = 2 * local * tp * 4
    return 5 * (block + rows) + 6 * (block + side) + 6 * local * tp * 4


def _lse_chain(fac_ref, partials, hp, num_tokens, emit):
    """`_lse_merge` of ``partials[0]`` with ``partials[1]``, its result with
    ``partials[2]``, ...: each merge's arithmetic and order, so the bits of
    merging them one call at a time (each result kept in f32), with the
    intermediate values never stored. ``emit(h, o)`` per head."""
    T = num_tokens
    n = len(partials) - 1
    la = partials[0][1]
    for k in range(n):
        lb = partials[k + 1][1]
        m = jnp.maximum(la, lb)
        m = jnp.where(m == -jnp.inf, 0.0, m)
        wa, wb = jnp.exp(la - m), jnp.exp(lb - m)
        s = wa + wb
        inv = jnp.where(s > 0, 1.0 / jnp.where(s > 0, s, 1.0), 0.0)
        fac_ref[2 * k * hp:(2 * k + 1) * hp, :T] = wa * inv
        fac_ref[(2 * k + 1) * hp:(2 * k + 2) * hp, :T] = wb * inv
        la = m + jnp.log(s)
    fac = fac_ref[:2 * n * hp].T  # [tp, 2 * n * hp]
    for h in range(hp):
        o = partials[0][0](h)
        for k in range(n):
            a, b = 2 * k * hp + h, (2 * k + 1) * hp + h
            o = o * fac[:T, a:a + 1] + partials[k + 1][0](h) * fac[:T, b:b + 1]
        emit(h, o)
    return la


class FusedMerge:
    """`merge` (wire bf16) run by the attention call that writes the
    partials: after grid step i (KV head ``_F_HEAD[i]``, all its query heads
    in ``o_ref`` / ``l_ref``, the step's output blocks) `boundary(i)` runs
    that boundary's hops; the last writes ``y_ref``. Each block is merged as
    `merge` merges it (own / kept first, received second), so the output has
    its bits."""

    def __init__(self, mref, had_ref, y_ref, scratch, *, local: int, num_tokens: int,
                 head_dim: int, axis: str, interpret: bool):
        (self.s1_o, self.s1_l, self.own_o, self.own_l, self.s2_src, self.s2_side,
         self.s2_in, self.s2_in_side, self.s3_src, self.s3_side, self.s3_in,
         self.s3_in_side, self.fac_ref, self.s1_send, self.s1_recv, self.own_sem,
         self.s2_send, self.s2_recv, self.s3_send, self.s3_recv) = scratch
        self.had, self.y = had_ref, y_ref
        self.local, self.T, self.D = local, num_tokens, head_dim
        self.axis, self.interpret = axis, interpret
        row = 1 + mref[0] * FUSED_FIELDS
        self.field = lambda f, i=0: mref[row + f + i]

    def _device(self, d):
        return d if self.interpret else {self.axis: d}

    def _remote(self, src, dst, ssem, rsem, dev):
        return pltpu.make_async_remote_copy(src, dst, ssem, rsem, device_id=self._device(dev),
                                            device_id_type=pl.DeviceIdType.MESH)

    def signal(self):
        """At the call's start: every partner's barrier signal."""
        barrier = pltpu.get_barrier_semaphore()
        for f in (_F_SIB, _F_P2, _F_P3):
            pl.semaphore_signal(barrier, inc=1, device_id=self._device(self.field(f)),
                                device_id_type=pl.DeviceIdType.MESH)

    def _rows(self, f, i):
        return pl.ds(pl.multiple_of(self.field(f, i) * self.local, self.local), self.local)

    def _sib_sends(self, i, o_ref, l_ref):
        """Step i's partials of the sibling's block, raw, into its stage-1 slot."""
        slot = self.field(_F_SIBSLOT, i)
        rows = self._rows(_F_SOFF, i)
        dev = self.field(_F_SIB)
        return (self._remote(o_ref.at[rows], self.s1_o.at[slot], self.s1_send.at[i, 0],
                             self.s1_recv.at[slot, 0], dev),
                self._remote(l_ref.at[rows], self.s1_l.at[slot], self.s1_send.at[i, 1],
                             self.s1_recv.at[slot, 1], dev))

    def _own_copies(self, i, o_ref, l_ref):
        rows = self._rows(_F_KOFF, i)
        return (pltpu.make_async_copy(o_ref.at[rows], self.own_o.at[i], self.own_sem.at[i, 0]),
                pltpu.make_async_copy(l_ref.at[rows], self.own_l.at[i], self.own_sem.at[i, 1]))

    def _s2_sends(self, i):
        s = jax.lax.rem(self.field(_F_CHUNK, i), 2)
        dev = self.field(_F_P2)
        return (self._remote(self.s2_src.at[i], self.s2_in.at[s], self.s2_send.at[i, 0],
                             self.s2_recv.at[s, 0], dev),
                self._remote(self.s2_side.at[i], self.s2_in_side.at[s], self.s2_send.at[i, 1],
                             self.s2_recv.at[s, 1], dev))

    def _s3_sends(self):
        dev = self.field(_F_P3)
        return (self._remote(self.s3_src.at[0], self.s3_in.at[0], self.s3_send.at[0],
                             self.s3_recv.at[0], dev),
                self._remote(self.s3_side.at[0], self.s3_in_side.at[0], self.s3_send.at[1],
                             self.s3_recv.at[1], dev))

    @staticmethod
    def _wait(ref, sem):
        pltpu.make_async_copy(ref, ref, sem).wait()

    def _partial(self, o_ref, l_ref):
        return (lambda h: o_ref[h].astype(F32), l_ref[:, :self.T], None)

    def _own(self, i, o_ref, l_ref):
        """Step i's partials of this rank's chunk ORDER[i]: the step's output
        blocks at its own boundary, else the copy taken there (steps 0, 1)."""
        if o_ref is None:
            self._wait(self.own_o.at[i], self.own_sem.at[i, 0])
            self._wait(self.own_l.at[i], self.own_sem.at[i, 1])
            return self._partial(self.own_o.at[i], self.own_l.at[i])
        rows = self._rows(_F_KOFF, i)
        return self._partial(o_ref.at[rows], l_ref.at[rows])

    def _theirs(self, i):
        """Waits for the sibling's partials of chunk ORDER[i]."""
        j = _S1_SLOT[i]
        self._wait(self.s1_o.at[j], self.s1_recv.at[j, 0])
        self._wait(self.s1_l.at[j], self.s1_recv.at[j, 1])
        return self._partial(self.s1_o.at[j], self.s1_l.at[j])

    def _wired(self, q_ref, side_ref, s):
        return (lambda h: q_ref[s, h].astype(F32), side_ref[s, 0, _LSE, :, :self.T], None)

    def _stage2_in(self, i):
        """Waits for p2's merge of chunk ORDER[i] (i = 2, 3)."""
        s = jax.lax.rem(self.field(_F_CHUNK, i), 2)
        self._wait(self.s2_in.at[s], self.s2_recv.at[s, 0])
        self._wait(self.s2_in_side.at[s], self.s2_recv.at[s, 1])
        return self._wired(self.s2_in, self.s2_in_side, s)

    def _to_wire(self, partials, dst, side_dst, s):
        def emit(h, o):
            dst[s, h] = o.astype(BF16)

        side_dst[s, 0, _LSE, :, :self.T] = _lse_chain(
            self.fac_ref, partials, self.local, self.T, emit)

    def boundary(self, i: int, o_ref, l_ref):
        """The hops after grid step i (0..3), in the order that lets every wait
        meet data already sent: the sibling's partials of step i go first.
        ``o_ref [2 * local, T, D]`` / ``l_ref [2 * local, lse_cols]``: step i's
        output blocks, reused by the pipeline two steps later."""
        if i == 0:
            # Every partner has entered the call: its scratch is live until
            # it has received all it waits for.
            pl.semaphore_wait(pltpu.get_barrier_semaphore(), 3)
        if i:  # the previous step's blocks are reused by the next step
            for c in self._sib_sends(i - 1, o_ref, l_ref):
                c.wait_send()
        for c in self._sib_sends(i, o_ref, l_ref):
            c.start()
        if i < 2:
            for c in self._own_copies(i, o_ref, l_ref):
                c.start()
        if i == 1:
            self._to_wire((self._own(0, None, None), self._theirs(0)), self.s2_src,
                          self.s2_side, 0)
            for c in self._s2_sends(0):
                c.start()
        if i == 2:
            self._to_wire((self._own(2, o_ref, l_ref), self._theirs(2), self._stage2_in(2)),
                          self.s3_src, self.s3_side, 0)
            for c in self._s3_sends():
                c.start()
            self._to_wire((self._own(1, None, None), self._theirs(1)), self.s2_src,
                          self.s2_side, 1)
            for c in self._s2_sends(1):
                c.start()
        if i == 3:
            mine = (self._own(3, o_ref, l_ref), self._theirs(3), self._stage2_in(3))
            self._wait(self.s3_in.at[0], self.s3_recv.at[0])
            self._wait(self.s3_in_side.at[0], self.s3_recv.at[1])
            hadamard = self.had[...]
            D = self.D

            def emit_out(h, o):
                o = jnp.dot(o.astype(BF16), hadamard, preferred_element_type=F32)
                self.y[:, h * D:(h + 1) * D] = (o * (1.0 / D)).astype(BF16)

            _lse_chain(self.fac_ref, (*mine, self._wired(self.s3_in, self.s3_in_side, 0)),
                       self.local, self.T, emit_out)
            for c in self._sib_sends(3, o_ref, l_ref):
                c.wait_send()
            for j in range(2):
                for c in self._s2_sends(j):
                    c.wait_send()
            for c in self._s3_sends():
                c.wait_send()
