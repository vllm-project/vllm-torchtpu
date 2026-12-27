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
# Source: src/vllm_torchtpu/models/minimax_m3/kernels/msa_dcp_merge_rh.py
# at ecf1c2d549 (D tree).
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
            """The LSE merge of partials a and b over heads ``h0 .. h0 + hp``:
            ``emit(h, o)`` per head with ``o [T, D]`` f32 normalized; returns
            the merged LSE rows ``[hp, T]``. A partial is ``(values(h) -> [T,
            D], lse [hp, T], scale [hp, T] or None)``. The per-row weights are
            computed on rows (tokens on lanes) and turned into columns by one
            transpose."""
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
                # A zero weight meets a zero partial (a rank that attended
                # nothing for a token writes zeros), never NaN.
                emit(h0 + h, va(h0 + h) * fac[:T, h:h + 1]
                     + vb(h0 + h) * fac[:T, hp + h:hp + h + 1])
            return m + jnp.log(s)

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
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_fp4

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
