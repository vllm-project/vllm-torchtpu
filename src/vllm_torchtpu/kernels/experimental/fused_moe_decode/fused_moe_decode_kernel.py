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
"""Fused MoE decode kernel: routed experts, shared expert and all-reduce in one call.

Under MoE tensor parallelism every rank holds all experts with the
intermediate dimension sharded, so each expert's local slice is small (for
Qwen3.5-397B at TP8: i = 128, 1.5 MiB of FP8 per expert) and rows per expert
at decode are ~1-3. The GMM path pays a fixed cost per active expert in each
of its two kernels plus a permute/sort/combine around them.

This kernel visits each active expert once. Its w13/w2 slices stream from HBM
through a ring of VMEM slots while the previous expert computes on ALL tokens
in their original order; the route weight zeroes rows the expert does not
own. The first matmul of expert j+1 is issued in step j, ahead
of expert j's elementwise chain and second matmul, so the MXU stays busy while
the VPU quantizes. Nothing is permuted and no intermediate goes to HBM.
Experts too large for three whole-expert slots (GLM-5.2 at EP16: 37.7 MB of
FP8 each) stream instead in blocks of the intermediate dimension, each block a
ring unit (blocked mode, plan_weight_ring).

The same call also runs the layer's shared expert slice and the TP
all-reduce, so one kernel replaces the whole MoE block after the router
(served by layers/adapter/fused_moe_decode.py). With expert parallelism and
TP attention a rank holds whole experts instead of slices and the call is the
same, restricted to the rank's expert range.

Numerics: hidden states are quantized to FP8 once per call with one scale per
row per 512 columns, as gmm_v2 quantizes them with the kernel off; the
activated intermediate likewise per row per 512 columns of the expert (per row
per block in blocked mode). Both matmuls are FP8 x FP8; each 512-column block's
partial is scaled and summed in FP32, into an FP32 VMEM accumulator.
Router top-k stays with the caller.

Derived from moe_dense_expert.py, which admits 128-aligned intermediate widths
at least the hardware MXU column width, including TP slices, when native FP8
support and the remaining admission requirements hold.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Output columns per second-matmul step. Each step computes an f32 block of
# [tokens, _N_CHUNK] and adds it into the accumulator, so this bounds the live
# f32 result. It is a compile-time constant: keep it a multiple of 128 (the
# lane width) that divides the hidden size. Smaller lowers register and VMEM
# pressure at large token counts and issues more, shorter matmuls.
_N_CHUNK = 512
# Upper bound on the weight ring depth. The depth one call uses is picked by
# _weight_ring_depth: at most this and at least 3, one slot for the unit being
# finished plus the slots that hold _RING_AHEAD_BYTES, if half of VMEM holds
# them. For Qwen3.5-397B at 8 ranks this bound sets the depth with TP
# experts (6 slots of 1.5 MiB); with EP experts (12 MiB per slot) VMEM caps it
# at 3. A deeper ring hides more DMA latency when experts are small, but the
# VMEM it takes lowers the token cap vmem_bytes allows.
_NUM_BUFFERS = 6
# Expert weight bytes the ring holds besides the slot being finished. Fewer
# starve the loop of HBM bandwidth; more concurrent transfers than that stream
# slower, not faster: with 3 MiB experts (Qwen3.5-35B-A3B at EP4) a ring of 4
# slots ran the loop fastest, ahead of 3, 5 and 6. Measured on that one shape
# on tpu7x only; blocked mode (plan_weight_ring) still takes as many units as
# fit, untested against this rule.
_RING_AHEAD_BYTES = 9 << 20
# Columns per FP8 activation scale: each row of the hidden states (and of the
# activated intermediate) gets one scale per block of this many columns, the
# block gmm_v2 uses on the GMM path, so one outlier channel coarsens only its
# own block. Each block's partial product is scaled before it is summed.
_Q_BLOCK = 512
Q_BLOCK = _Q_BLOCK
# Up to this many padded rows the all-reduce is one hop: every rank sends its
# whole partial to every peer and sums the n it receives, in the order the
# two-hop form sums each column chunk (same result). Above it the two hops'
# smaller messages win on bytes.
_ONE_SHOT_MAX_ROWS = 32
# A one-hop all-reduce sends only the rows up to the last live (unpadded) row
# when the prologue knows it: those rows, in buckets of a quarter or half of
# the padded rows, are refolded lane-dense to [m, h * rows / m] before they go
# on the wire, so the bytes per peer scale with the live rows (4 of 16 at c4).
_ONE_SHOT_ROW_FRACTIONS = (4, 2)
# Up to this many local experts the active-expert scan is fully unrolled; above
# it, a loop keeps the code small.
_STATIC_SCAN_MAX_EXPERTS = 128
# Up to this many padded rows, BF16 router logits pick their top-k with tokens
# on lanes (_bf16_expert_set): one lane-wide tile of tokens. Its [n, 128] f32
# selection scratch, at most _TRANSPOSED_TOPK_MAX_EXPERTS rows (256 KiB), sits
# inside _VMEM_RESERVE.
_TRANSPOSED_TOPK_MAX_ROWS = 128
_TRANSPOSED_TOPK_MAX_EXPERTS = 512


# The expert loop, plus the layer's shared expert (its TP slice, gated by
# sigmoid(x . w_g) or ungated) and the TP all-reduce, in one call per rank under
# shard_map. The all-reduce is latency bound at decode sizes, so it runs once
# at the end, as a direct all-to-all with a local sum (reduce-scatter
# semantics, see all_to_all_sum) followed by an all-gather; the barrier it
# needs is signalled at entry and waited only before the all-to-all, so the
# expert loop hides it. bf16 on the wire, FP32 sum of the slots.


def _kernel(
    active_ref,
    rank_ref,
    x_ref,
    coeff_ref,
    shared_gate_ref,
    w1_hbm,
    w2_hbm,
    w1_scale_hbm,
    w2_scale_hbm,
    shared_w1_hbm,
    shared_w1_scale_hbm,
    shared_w2_hbm,
    shared_w2_scale_hbm,
    out_ref,
    w1_ring,
    w2_ring,
    w1_scale_ring,
    w2_scale_ring,
    shared_w1_vmem,
    shared_w1_scale_vmem,
    shared_w2_vmem,
    shared_w2_scale_vmem,
    xq_ref,
    xs_ref,
    acc_ref,
    ids_ref,
    sem_ref,
    shared_sem,
    *collective_scratch,
    m,
    h,
    i,
    experts,
    nb,
    n_ranks,
    weight_dtype,
    rows=None,
    ib=None,
    prologue=None,
    x_ready=None,
    one_shot=False,
):
    """One rank's MoE block. Shapes use m tokens (padded to 16), h hidden, i
    and i_s the routed and shared intermediate sizes of this rank's slice, E
    local experts, nb ring slots, n ranks and c = h // n.

    Scalar prefetch (SMEM):
      active_ref [E] int32: 1 where at least one token routes to local expert e.
        With `prologue` (the folded call), None: prologue() returns an
        object indexed the same way and the live rows: 1 + the last row that
        is not padding, an int32 scalar, or None when it cannot tell padding
        apart. coeff_ref and shared_gate_ref are written by the time
        x_ready() returns.
      rank_ref [1] int32: this rank's mesh index (the folded call: [2], then
        its first expert's global id).
    Inputs in VMEM:
      x_ref [m, h] bf16: hidden states.
      coeff_ref [m, E padded to 128] f32: route weight of token t for local
        expert e, 0 where t does not route to e.
      shared_gate_ref [m, 128] f32: sigmoid(x . w_g) per token, repeated over
        lanes; 1 for an ungated shared expert.
    Inputs in HBM (weights in `weight_dtype`, scales f32 per output channel):
      w1_hbm [E, h, 2 i] and w1_scale_hbm [E, 1, 1, 2 i]: gate and up projections.
      w2_hbm [E, i, h] and w2_scale_hbm [E, 1, 1, h]: down projection.
      shared_w1_hbm [h, 2 i_s], shared_w1_scale_hbm [1, 2 i_s],
      shared_w2_hbm [i_s, h], shared_w2_scale_hbm [1, h]: the shared expert.
    Output:
      out_ref [m, h] bf16: shared + routed output summed over the n ranks.
        With `rows` set (DP attention), [r_pad, h]: only this rank's `rows`
        token rows of that sum, r_pad = rows padded to the sublane tile.
    Scratch:
      w1_ring [nb, h, 2 i], w2_ring [nb, i, h], w1_scale_ring [nb, 1, 2 i],
        w2_scale_ring [nb, 1, h]: weight ring, one expert per slot. In
        blocked mode one unit per slot, with ib in place of i.
      shared_w1_vmem, shared_w1_scale_vmem, shared_w2_vmem,
        shared_w2_scale_vmem: the shared expert, loaded once.
      xq_ref [m, h] weight_dtype: hidden states quantized per row per
        _Q_BLOCK columns.
      xs_ref [h / _Q_BLOCK, m, 128] f32: their scales, one [m, 128] plane per
        column block, repeated over lanes.
      acc_ref [m, h] f32: this rank's partial sum.
      ids_ref [E] int32 (SMEM): active expert ids, compacted.
      sem_ref DMA [nb, 4]: ring slot transfers (w1, w2, w1 scale, w2 scale);
        [nb, 6] in blocked mode (gate and up blocks of w1 and w1 scale apart).
      shared_sem DMA [4]: shared expert transfers.
      When n_ranks > 1, trailing `collective_scratch` holds:
        acc_bf16 [m, h] bf16: this rank's partial sum, as the all-reduce source.
        recv [n, m, c] bf16: all-to-all receive slots, one per sending rank;
          [n, m, h] with `one_shot`.
        red [m, c] bf16: this rank's reduced column chunk (unused with
          `one_shot`).
        With `rows` set, acc_bf16 and recv are [n, r_pad, h] (index d holds
        peer d's tokens, the send slice for peer d) and red is unused.
        a2a_send DMA [n], a2a_recv DMA: all-to-all.
        ag_send DMA [n], ag_recv DMA: all-gather.

    x_ready (the folded call): called once the routed ring is primed, before
    x_ref and shared_gate_ref are first read; it waits for x_ref's copy and
    writes shared_gate_ref. rank_ref is read only after prologue().

    ib (static): None streams whole experts, one ring slot per expert; an int
    streams each expert as i // ib units of ib intermediate columns (gate
    block | matching up block of w13, the matching rows of w2). Every block
    adds its down-projection partial into the same f32 accumulator, which is
    exact because SiLU(gate) * up is elementwise in the intermediate and the
    down projection sums over it.
    """
    nblk = 1 if ib is None else i // ib
    qmax = float(jnp.finfo(weight_dtype).max)
    chunk = h // n_ranks
    barrier = pltpu.get_barrier_semaphore() if n_ranks > 1 else None
    if barrier is not None:
        for d in range(n_ranks):
            pl.semaphore_signal(
                barrier,
                inc=1,
                device_id=(jnp.int32(d),),
                device_id_type=pl.DeviceIdType.MESH,
            )

    shared_copies = [
        pltpu.make_async_copy(shared_w1_hbm, shared_w1_vmem, shared_sem.at[0]),
        pltpu.make_async_copy(shared_w2_hbm, shared_w2_vmem, shared_sem.at[1]),
        pltpu.make_async_copy(
            shared_w1_scale_hbm, shared_w1_scale_vmem, shared_sem.at[2]
        ),
        pltpu.make_async_copy(
            shared_w2_scale_hbm, shared_w2_scale_vmem, shared_sem.at[3]
        ),
    ]
    for copy in shared_copies:
        copy.start()
    live_rows = None
    if prologue is not None:
        active_ref, live_rows = prologue()

    def compact(e, count):
        # Branch-free: slot `count` is overwritten until an active expert
        # claims it, and count <= e keeps the store in bounds.
        ids_ref[count] = jnp.int32(e) if isinstance(e, int) else e
        return count + (active_ref[e] != 0).astype(jnp.int32)

    # The first routed transfer waits on this scan. Unrolled with static
    # expert ids it is a few scalar ops per expert; a loop index makes every
    # flag read select its 16-flag group at run time.
    count = jnp.int32(0)
    if experts <= _STATIC_SCAN_MAX_EXPERTS:
        for e in range(experts):
            count = compact(e, count)
    else:
        count = lax.fori_loop(0, experts, compact, count, unroll=16)
    # Ring units: one per active expert, or nblk per active expert (blocked).
    units = count if ib is None else count * nblk

    def transfers(step):
        if ib is not None:
            return block_transfers(step)
        e, slot = ids_ref[step], step % nb
        return [
            pltpu.make_async_copy(w1_hbm.at[e], w1_ring.at[slot], sem_ref.at[slot, 0]),
            pltpu.make_async_copy(w2_hbm.at[e], w2_ring.at[slot], sem_ref.at[slot, 1]),
            pltpu.make_async_copy(
                w1_scale_hbm.at[e, 0], w1_scale_ring.at[slot], sem_ref.at[slot, 2]
            ),
            pltpu.make_async_copy(
                w2_scale_hbm.at[e, 0], w2_scale_ring.at[slot], sem_ref.at[slot, 3]
            ),
        ]

    def block_transfers(step):
        """Unit `step` = block step % nblk of active expert step // nblk."""
        assert ib is not None
        e, slot = ids_ref[step // nblk], step % nb
        gate = pl.multiple_of((step % nblk) * ib, ib)
        up = pl.multiple_of(i + (step % nblk) * ib, ib)
        copies = []
        for dst, src in ((0, gate), (ib, up)):
            copies.append(
                pltpu.make_async_copy(
                    w1_hbm.at[e, :, pl.ds(src, ib)],
                    w1_ring.at[slot, :, pl.ds(dst, ib)],
                    sem_ref.at[slot, len(copies)],
                )
            )
            copies.append(
                pltpu.make_async_copy(
                    w1_scale_hbm.at[e, 0, :, pl.ds(src, ib)],
                    w1_scale_ring.at[slot, :, pl.ds(dst, ib)],
                    sem_ref.at[slot, len(copies)],
                )
            )
        copies.append(
            pltpu.make_async_copy(
                w2_hbm.at[e, pl.ds(gate, ib)], w2_ring.at[slot], sem_ref.at[slot, 4]
            )
        )
        copies.append(
            pltpu.make_async_copy(
                w2_scale_hbm.at[e, 0], w2_scale_ring.at[slot], sem_ref.at[slot, 5]
            )
        )
        return copies

    # Prime the weight ring: start the weight transfers of the first
    # min(units, nb) ring units (active experts, or their blocks) into slots
    # 0 .. nb - 1 now, so they stream from HBM while the hidden states are
    # quantized and the shared expert computes. The expert loop then waits on
    # slot step % nb and refills it with unit step + nb.
    @pl.when(count > 0)
    def prime_routed():
        for initial in range(nb):

            @pl.when(units > initial)
            def prime(*, initial=initial):
                for copy in transfers(jnp.int32(initial)):
                    copy.start()

    if x_ready is not None:
        x_ready()
    acc_ref[...] = jnp.zeros((m, h), jnp.float32)
    # K blocks lead xs_ref so each block's scales are one contiguous [m, 128]
    # plane (as in moe_dense_expert.py); K between tokens and lanes relayouts.
    for k in range(0, h, _Q_BLOCK):
        x = x_ref[:, k : k + _Q_BLOCK].astype(jnp.float32)
        xsc = jnp.max(jnp.abs(x), axis=1, keepdims=True) / qmax
        xq_ref[:, k : k + _Q_BLOCK] = (x * jnp.where(xsc == 0, 0.0, 1.0 / xsc)).astype(
            weight_dtype
        )
        xs_ref[k // _Q_BLOCK] = jnp.broadcast_to(xsc, (m, 128))
    cols = lax.broadcasted_iota(jnp.int32, coeff_ref.shape, 1)

    def first_matmul(w1):
        """xq @ w1 ([h, 2 width] ref) in f32, each _Q_BLOCK-row slab of w1
        against its column block of the hidden states, scaled by that block's
        row scales before the sum."""
        acc = None
        for k in range(0, h, _Q_BLOCK):
            part = jnp.matmul(
                xq_ref[:, k : k + _Q_BLOCK],
                w1[k : k + _Q_BLOCK, :],
                preferred_element_type=jnp.float32,
            )
            xs = xs_ref[k // _Q_BLOCK]
            part = part * jnp.concatenate([xs] * (part.shape[1] // 128), axis=1)
            acc = part if acc is None else acc + part
        return acc

    def accumulate(acc1, coeff, w1_scale, w2, w2_scale):
        """Finish one expert from its first-matmul result acc1 [m, 2 width]
        (x scales applied): dequantize, SiLU(gate) * up weighted by coeff
        [m, 1], quantize per row per _Q_BLOCK columns, and add the second
        matmul with w2 [width, h] into acc_ref."""
        width = acc1.shape[1] // 2  # the routed or the shared intermediate size
        acc1 = acc1 * w1_scale
        mid = jnp.where(
            coeff != 0, jax.nn.silu(acc1[:, :width]) * acc1[:, width:] * coeff, 0.0
        )
        qa = min(_Q_BLOCK, width)
        blocks = []
        for k in range(0, width, qa):
            blk = mid[:, k : k + qa]
            ms = jnp.max(jnp.abs(blk), axis=1, keepdims=True) / qmax
            blocks.append(
                ((blk * jnp.where(ms == 0, 0.0, 1.0 / ms)).astype(weight_dtype), ms)
            )
        for n in range(0, h, _N_CHUNK):
            acc2 = None
            for b, (mq, ms) in enumerate(blocks):
                part = jnp.matmul(
                    mq,
                    w2[b * qa : (b + 1) * qa, n : n + _N_CHUNK],
                    preferred_element_type=jnp.float32,
                )
                part = part * ms
                acc2 = part if acc2 is None else acc2 + part
            acc_ref[:, n : n + _N_CHUNK] += acc2 * w2_scale[:, n : n + _N_CHUNK]

    # Shared expert first; its weights were issued at entry with the routed primes.
    for copy in shared_copies:
        copy.wait()
    shared_coeff = jnp.max(shared_gate_ref[...], axis=1, keepdims=True)
    accumulate(
        first_matmul(shared_w1_vmem),
        shared_coeff,
        shared_w1_scale_vmem[...],
        shared_w2_vmem,
        shared_w2_scale_vmem[...],
    )

    @pl.when(count > 0)
    def run_routed():
        for copy in transfers(jnp.int32(0)):
            copy.wait()

        def finish(step, acc1):
            slot = step % nb
            e = ids_ref[step] if ib is None else ids_ref[step // nblk]
            coeff = jnp.sum(
                jnp.where(cols == e, coeff_ref[...], 0.0), axis=1, keepdims=True
            )
            accumulate(
                acc1, coeff, w1_scale_ring[slot], w2_ring.at[slot], w2_scale_ring[slot]
            )

        def expert_body(step, acc1):
            # Unit step + 1 exists: the last unit is finished after the loop,
            # so no iteration issues a first matmul on a slot nothing fills.
            nxt = step + 1
            for copy in transfers(nxt):
                copy.wait()
            acc1_next = first_matmul(w1_ring.at[nxt % nb])
            finish(step, acc1)

            @pl.when(step + nb < units)
            def refill():
                for copy in transfers(step + nb):
                    copy.start()

            return acc1_next

        last = lax.fori_loop(0, units - 1, expert_body, first_matmul(w1_ring.at[0]))
        # Traced a second time on purpose: the loop body cannot finish the
        # last unit without also issuing a first matmul past it.
        finish(units - 1, last)

    if n_ranks <= 1:
        if rows is not None:
            out_ref[...] = acc_ref[: out_ref.shape[0], :].astype(out_ref.dtype)
        else:
            out_ref[...] = acc_ref[...].astype(out_ref.dtype)
        return

    acc_bf16, recv, red, a2a_send, a2a_recv, ag_send, ag_recv = collective_scratch
    me = rank_ref[0]

    def all_to_all_sum(send_slice, dst, slots=recv):
        """Reduce-scatter semantics by a direct all-to-all and a local sum,
        which both output modes end with. send_slice(d) is this rank's partial
        of the slice rank d keeps; one remote copy per peer sends it straight
        to rank d's slots[me]. Each rank then sums the n slots it received in
        FP32 and passes the sum to dst: a ref it is stored to, or a function
        of the FP32 sum. There is no ring and no per-hop reduction: a single
        hop of n concurrent copies, where a ring needs n - 1 dependent steps
        for the same bytes, which suits the latency-bound sizes of decode."""
        # Every peer has entered this call, so its receive buffer is live.
        assert barrier is not None
        pl.semaphore_wait(barrier, n_ranks)
        copies = [
            pltpu.make_async_remote_copy(
                send_slice(d),
                slots.at[me],
                a2a_send.at[d],
                a2a_recv,
                device_id=(jnp.int32(d),),
                device_id_type=pl.DeviceIdType.MESH,
            )
            for d in range(n_ranks)
        ]
        for copy in copies:
            copy.start()
        pltpu.make_async_copy(slots, slots, a2a_recv).wait()
        acc = slots[0].astype(jnp.float32)
        for s in range(1, n_ranks):
            acc = acc + slots[s].astype(jnp.float32)
        if callable(dst):
            dst(acc)
        else:
            dst[...] = acc.astype(dst.dtype)
        for copy in copies:
            copy.wait_send()

    def one_shot_live_rows(b):
        """The one-hop all-reduce of rows [0, b) only (b static, the live rows
        at most b): row r's column block j of width w = h * b / m travels as
        row j * b + r of an [m, w] slab, and the sum is unfolded the same way.
        Rows from b on come out 0; padded rows below b keep the shared expert's
        output, so padded rows' contents depend on b. Each output element is the
        sum of the same n values in the same order as in the full form."""
        w = h * b // m
        for j in range(m // b):
            acc_bf16[j * b : (j + 1) * b, :w] = acc_ref[:b, j * w : (j + 1) * w].astype(
                acc_bf16.dtype
            )

        def unfold(acc):
            out_ref[...] = jnp.zeros(out_ref.shape, out_ref.dtype)
            for j in range(m // b):
                out_ref[:b, j * w : (j + 1) * w] = acc[j * b : (j + 1) * b, :].astype(
                    out_ref.dtype
                )

        all_to_all_sum(
            lambda d: acc_bf16.at[:, pl.ds(0, w)], unfold, recv.at[:, :, pl.ds(0, w)]
        )

    if rows is not None:
        # DP attention: all-to-all + local sum over token rows, no all-gather.
        # Send slice d is this rank's partial of tokens [d * rows, (d + 1) *
        # rows), the rows rank d keeps. Each send slice is a whole leading
        # index of acc_bf16 / recv, so it is tile aligned for any rows.
        for d in range(n_ranks):
            acc_bf16[d, :rows, :] = acc_ref[d * rows : (d + 1) * rows, :].astype(
                acc_bf16.dtype
            )
        all_to_all_sum(lambda d: acc_bf16.at[d], out_ref)
        return

    # TP attention, all-reduce: all-to-all + local sum over column chunks (rank
    # d keeps columns [d * chunk, (d + 1) * chunk) of every token), then an
    # all-gather of the reduced chunks.
    if one_shot:
        # Every rank must pick the same bucket, or a peer waits for bytes that
        # never come: live_rows derives from the router logits, which are
        # replicated (TP attention) and NaN on the shared padding mask.
        buckets = _live_row_buckets(m, h) if live_rows is not None else ()
        lo = None
        for b in buckets:
            live = live_rows <= b if lo is None else (live_rows > lo) & (live_rows <= b)
            pl.when(live)(functools.partial(one_shot_live_rows, b))
            lo = b

        def full():
            acc_bf16[...] = acc_ref[...].astype(acc_bf16.dtype)
            all_to_all_sum(lambda d: acc_bf16, out_ref)

        if lo is None:
            full()
        else:
            pl.when(live_rows > lo)(full)
        return
    acc_bf16[...] = acc_ref[...].astype(acc_bf16.dtype)
    all_to_all_sum(lambda d: acc_bf16.at[:, pl.ds(d * chunk, chunk)], red)
    col = pl.multiple_of(me * chunk, chunk)
    gather = [
        pltpu.make_async_remote_copy(
            red,
            out_ref.at[:, pl.ds(col, chunk)],
            ag_send.at[d],
            ag_recv,
            device_id=(jnp.int32(d),),
            device_id_type=pl.DeviceIdType.MESH,
        )
        for d in range(n_ranks)
    ]
    for copy in gather:
        copy.start()
    pltpu.make_async_copy(out_ref, out_ref, ag_recv).wait()
    for copy in gather:
        copy.wait_send()


class _ActiveBits:
    """The folded call's stand-in for the active_ref scalar prefetch: local
    expert e's flag, read from groups of 16 flag bits held as scalars."""

    def __init__(self, groups):
        self.groups = groups

    def __getitem__(self, e):
        if isinstance(e, int):
            return lax.shift_right_logical(self.groups[e // 16], jnp.int32(e % 16)) & 1
        g = self.groups[0]
        for j in range(1, len(self.groups)):
            g = jnp.where(e >= 16 * j, self.groups[j], g)
        return lax.shift_right_logical(g, e % 16) & 1


def _folded_kernel(
    rank_hbm,
    x_hbm,
    *refs,
    m,
    experts,
    expert_parallel,
    routed_scale,
    gated,
    route=None,
    transposed_topk=False,
    **kwargs,
):
    """_kernel behind the routing prologue (`_routing_prologue`), so the call
    takes the router's outputs as they are instead of an XLA-built route-weight
    table, active mask and shared-gate broadcast.

    Inputs in HBM, each copied in by this kernel: rank [2] int32: this rank's
    mesh index and, with expert parallelism, its first expert's global id; x
    [m, h] bf16; then the routes: tw [m, k] f32 route weights, already rounded
    to the activation dtype, and ti [m, k] int32 global expert ids; or, with
    `route` = (k, renormalize), logits [m, n] router logits over all n
    experts. With `gated`, gate [1, h]: w_g, the shared expert's gate is
    sigmoid(x . w_g). The routed weights, output and scratch are _kernel's,
    then coeff [m, E padded to 128] f32, shared gate [m, 128] f32, and the
    SMEM / VMEM copies of the inputs above with their DMA semaphores [5], and
    with `transposed_topk` the top-k selection [n, 128] f32 (_bf16_expert_set).

    From top-k routes each value is the one _routing_prologue computes, by
    the same f32 ops (every route adds its weight to +0: a row routes to an
    expert at most once), and the gate is an MXU dot like XLA's, so the
    output is the unfolded call's (the gate up to its last bit). From logits
    the routes are _routes_from_logits' (_routes_from_bf16_logits').

    The prologue runs after _kernel has signalled the barrier and started the
    shared expert's weight transfers; the shared gate is computed once the
    routed ring is primed, under its first transfers.
    """
    n_routes = 2 if route is None else 1
    route_hbm, refs = refs[:n_routes], refs[n_routes:]
    gate_hbm, refs = (refs[0], refs[1:]) if gated else (None, refs)
    hbm, out_ref, scratch = refs[:8], refs[8], refs[9:]
    sel_ref, scratch = (
        (scratch[-1], scratch[:-1]) if transposed_topk else (None, scratch)
    )
    *route_vmem, gate_ref, io_sem = scratch[-n_routes - 2 :]
    *scratch, coeff_ref, shared_gate_ref, rank_ref, x_ref = scratch[: -n_routes - 2]
    if route is None:
        tw_ref, ti_ref = route_vmem
    else:
        (logits_ref,) = route_vmem
    f32 = jnp.float32
    # The small inputs are copied in here, all at once, rather than ahead of
    # the body one after another: the routing waits for the rank and routes
    # only, and the hidden states and gate arrive under it.
    pairs = [(rank_hbm, rank_ref), *zip(route_hbm, route_vmem), (x_hbm, x_ref)]
    if gated:
        pairs.append((gate_hbm, gate_ref))
    assert len(pairs) <= io_sem.shape[0]
    copies = [
        pltpu.make_async_copy(src, dst, io_sem.at[k])
        for k, (src, dst) in enumerate(pairs)
    ]
    early, late = copies[: 1 + n_routes], copies[1 + n_routes :]
    for copy in copies:
        copy.start()

    def prologue():
        for copy in early:
            copy.wait()
        epad = coeff_ref.shape[1]
        live_rows = None
        if transposed_topk:
            return expert_set_prologue()
        if route is None:
            ids, w = ti_ref[...], tw_ref[...]
            weights = [w[:, r : r + 1] for r in range(w.shape[1])]
            ids = [ids[:, r : r + 1] for r in range(w.shape[1])]
        else:
            routes = (
                _routes_from_bf16_logits
                if logits_ref.dtype == jnp.bfloat16 and logits_ref.shape[1] <= 8192
                else _routes_from_logits
            )
            weights, ids, valid = routes(logits_ref[...], *route, x_ref.dtype)
        coeff = write_coeff(weights, ids)

        # The active mask as scalars: a vector reduces to a scalar, a vector
        # element cannot be read as one.
        act = jnp.max(jnp.where(coeff != 0, 1.0, 0.0), axis=0, keepdims=True)
        lane = lax.broadcasted_iota(jnp.int32, (1, epad), 1)
        groups = []
        for j in range(-(-experts // 16)):
            inside = (lane >= 16 * j) & (lane < 16 * j + 16)
            bit = jnp.left_shift(jnp.int32(1), jnp.where(inside, lane - 16 * j, 0))
            groups.append(
                jnp.sum(jnp.where(inside, act * bit.astype(f32), 0.0)).astype(jnp.int32)
            )
        if route is not None and kwargs["one_shot"]:
            # 1 + the last row with finite logits; padded rows are NaN.
            row = lax.broadcasted_iota(jnp.int32, valid.shape, 0) + 1
            live_rows = jnp.max(jnp.where(valid, row, 0).astype(f32)).astype(jnp.int32)
        return _ActiveBits(groups), live_rows

    def write_coeff(weights, ids):
        lanes = lax.broadcasted_iota(jnp.int32, coeff_ref.shape, 1)
        coeff = jnp.zeros(coeff_ref.shape, f32)
        for w, e in zip(weights, ids):
            if expert_parallel:
                e = e - rank_ref[1]
            if routed_scale != 1.0:
                w = w * f32(routed_scale)
            coeff = coeff + jnp.where((e == lanes) & (lanes < experts), w, 0.0)
        coeff_ref[...] = coeff
        return coeff

    deferred_coeff = []  # set by expert_set_prologue: the weight table, for x_ready

    def expert_set_prologue():
        """The prologue from BF16 logits when the ring need not wait on the
        route weights: the active experts come from the top-k ids alone, and
        the weight table is written in x_ready, under the first transfers."""
        valid_lane, routes = _bf16_expert_set(
            logits_ref[...], *route, x_ref.dtype, sel_ref
        )
        start = pl.multiple_of(rank_ref[1], 8) if expert_parallel else 0
        act = jnp.max(sel_ref[pl.ds(start, experts), :], axis=1, keepdims=True)
        # A valid row whose rounded weight is exactly 0 still marks its expert
        # active here (one transfer for nothing: accumulate masks coeff == 0).
        deferred_coeff.append(lambda: write_coeff(*routes()[:2]))
        # The active mask as scalars, from experts on sublanes.
        row = lax.broadcasted_iota(jnp.int32, (experts, 1), 0)
        groups = []
        for j in range(-(-experts // 16)):
            inside = (row >= 16 * j) & (row < 16 * j + 16)
            bit = jnp.left_shift(jnp.int32(1), jnp.where(inside, row - 16 * j, 0))
            groups.append(
                jnp.sum(jnp.where(inside, act * bit.astype(f32), 0.0)).astype(jnp.int32)
            )
        live_rows = None
        if kwargs["one_shot"]:
            # 1 + the last token with finite logits; padded rows are NaN.
            lane = lax.broadcasted_iota(jnp.int32, valid_lane.shape, 1) + 1
            live_rows = jnp.max(jnp.where(valid_lane, lane, 0).astype(f32)).astype(
                jnp.int32
            )
        return _ActiveBits(groups), live_rows

    def x_ready():
        for write in deferred_coeff:
            write()
        for copy in late:
            copy.wait()
        if gated:
            # w_g repeated over 128 rows, so the MXU returns the gate already
            # broadcast over lanes (an N=1 dot does not lower).
            wg = jnp.broadcast_to(
                gate_ref[...].astype(x_ref.dtype), (128, x_ref.shape[1])
            )
            shared_gate_ref[...] = jax.nn.sigmoid(
                lax.dot_general(
                    x_ref[...], wg, (((1,), (1,)), ((), ())), preferred_element_type=f32
                )
            )
        else:
            shared_gate_ref[...] = jnp.ones((m, 128), f32)

    _kernel(
        None,
        rank_ref,
        x_ref,
        coeff_ref,
        shared_gate_ref,
        *hbm,
        out_ref,
        *scratch,
        m=m,
        experts=experts,
        prologue=prologue,
        x_ready=x_ready,
        **kwargs,
    )


# Clamp floor of the router's top-k (kernels/router_topk.py): below any
# softmax score and above the mask of a selected column.
_ROUTE_NEG = -3.0e38


def _routes_from_bf16_logits(logits, topk, renormalize, dtype):
    """_routes_from_logits for BF16 logits over n <= 8192 experts, the same
    routes with one cross-lane f32 max per route instead of two. The top-k
    picks on the logits (the softmax is monotonic). A BF16 logit's 16 bits,
    mapped to an order-preserving unsigned integer, and below them
    (2^b - 1 - expert id), b bits, form a key under 2^29; added to the bits of
    1.0f it is a normal positive f32 that orders as the key. Keys are
    distinct: the larger logit wins and equal logits go to the lowest id, as
    kernels/router_topk.py breaks ties."""
    x, iota, key, _ = _bf16_route_keys(logits)
    ids = []
    for _ in range(topk):
        best = jnp.max(key, axis=1, keepdims=True)
        ids.append(_bf16_route_id(best, logits.shape[1]))
        key = jnp.where(key == best, 0.0, key)
    top = jnp.max(x, axis=1, keepdims=True)
    return _bf16_route_weights(x, top, iota, ids, renormalize, dtype), ids, top == top


def _bf16_route_keys(logits):
    """(x f32, expert iota, distinct order keys, NaN mask) of BF16 logits
    [m, n], for _routes_from_bf16_logits and _bf16_expert_set."""
    f32, i32 = jnp.float32, jnp.int32
    b = max(1, (logits.shape[1] - 1).bit_length())
    x = logits.astype(f32) + 0.0  # -0 -> +0: equal logits must tie
    bits = lax.bitcast_convert_type(x, i32)
    order = jnp.where(bits < 0, bits ^ jnp.int32(0x7FFFFFFF), bits)
    hi = lax.shift_right_arithmetic(order, 16) + 32768  # 0 .. 65535
    iota = lax.broadcasted_iota(i32, x.shape, 1)
    low = jnp.int32((1 << b) - 1)
    key = lax.bitcast_convert_type(_KEY_ONE + ((hi << b) | (low - iota)), f32)
    # A NaN orders above +inf (hi 0xFF80) or below -inf (hi 0x7F).
    return x, iota, key, (hi > 0xFF80) | (hi < 0x7F)


_KEY_ONE = 0x3F800000  # the bits of 1.0f: keys are normal positive floats


def _bf16_route_id(best, n):
    """The expert id a route key encodes."""
    low = jnp.int32((1 << max(1, (n - 1).bit_length())) - 1)
    return low - ((lax.bitcast_convert_type(best, jnp.int32) - _KEY_ONE) & low)


def _bf16_route_weights(x, top, iota, ids, renormalize, dtype):
    """_routes_from_bf16_logits' route weights for its ids [m, 1] per route,
    from x [m, n] f32 and its row max top [m, 1]."""
    f32 = jnp.float32
    e = jnp.exp(x - top)
    p = e / jnp.sum(e, axis=1, keepdims=True)
    weights = [
        jnp.sum(jnp.where(iota == idx, p, 0.0), axis=1, keepdims=True) for idx in ids
    ]
    if renormalize:
        total = jnp.maximum(sum(weights[1:], weights[0]), 1e-20)
        weights = [v / total for v in weights]
    valid = top == top
    return [jnp.where(valid, v.astype(dtype).astype(f32), 0.0) for v in weights]


def _bf16_expert_set(logits, topk, renormalize, dtype, sel_ref):
    """_routes_from_bf16_logits' top-k with tokens on lanes and experts on
    sublanes, for m <= 128 rows: each route's max is then a reduction over
    sublanes, not a cross-lane one, so the serial chain of k maxima is short.
    Writes sel_ref [n, 128] f32: 1 where token (lane) t routes to expert e
    (row) and t's logits are all finite, else 0. Returns the tokens' validity
    [1, 128] (False past m) and a function of nothing that returns
    _routes_from_bf16_logits(logits, ...) as (weights, ids, valid), bit for
    bit, in the tokens-on-sublanes layout."""
    i32 = jnp.int32
    m, n = logits.shape
    x, iota, key, nan = _bf16_route_keys(logits)

    def lanes(a, fill):  # [m, n] -> [n, 128], tokens on lanes
        if m < 128:
            a = jnp.concatenate([a, jnp.full((128 - m, n), fill, a.dtype)], axis=0)
        return a.T

    keys = lanes(key, 0.0)
    nan_t = lanes(jnp.where(nan, 1.0, 0.0), 1.0)
    valid_lane = jnp.max(nan_t, axis=0, keepdims=True) == 0.0
    rows = []
    for _ in range(topk):
        best = jnp.max(keys, axis=0, keepdims=True)
        rows.append(_bf16_route_id(best, n))
        keys = jnp.where(keys == best, 0.0, keys)  # keys are never 0
    sel_ref[...] = jnp.where((keys == 0.0) & valid_lane, 1.0, 0.0)

    def routes():
        ids_t = jnp.concatenate(rows + [jnp.zeros((128 - topk, 128), i32)]).T
        ids = [ids_t[:m, r : r + 1] for r in range(topk)]
        top = jnp.max(x, axis=1, keepdims=True)
        weights = _bf16_route_weights(x, top, iota, ids, renormalize, dtype)
        return weights, ids, top == top

    return valid_lane, routes


def _routes_from_logits(logits, topk, renormalize, dtype):
    """Softmax over the experts, top-k by repeated max-and-mask (ties to the
    lowest id), renormalized when asked and rounded to `dtype`: the router of
    moe_routing.select_experts with kernels/router_topk.py, over logits [m, n].
    Returns k route weights [m, 1] f32, k global expert ids [m, 1] int32 and
    the rows' validity [m, 1] bool. A row of NaN logits (a padded row) is not
    valid and routes with weight 0."""
    f32 = jnp.float32
    x = logits.astype(f32)
    n = x.shape[1]
    top = jnp.max(x, axis=1, keepdims=True)
    e = jnp.exp(x - top)
    p = e / jnp.sum(e, axis=1, keepdims=True)
    p = jnp.where(p > _ROUTE_NEG, p, _ROUTE_NEG)
    iota = lax.broadcasted_iota(jnp.int32, p.shape, 1)
    weights, ids = [], []
    for _ in range(topk):
        v = jnp.max(p, axis=1, keepdims=True)
        idx = jnp.min(jnp.where(p == v, iota, n - 1), axis=1, keepdims=True)
        weights.append(v)
        ids.append(idx)
        p = jnp.where(iota == idx, jnp.finfo(f32).min, p)
    if renormalize:
        total = jnp.maximum(sum(weights[1:], weights[0]), 1e-20)
        weights = [v / total for v in weights]
    # Any row with a NaN logit routes nowhere, as a padded row does: a real
    # row's NaN is dropped here, where the XLA router would carry it out.
    valid = top == top
    weights = [jnp.where(valid, v.astype(dtype).astype(f32), 0.0) for v in weights]
    return weights, ids, valid


def _weight_ring_depth(h, i, weight_dtype):
    """Weight ring depth (at most _NUM_BUFFERS slots, at least 3): one slot
    for the expert being finished plus the fewest that hold _RING_AHEAD_BYTES,
    if they fit in half of VMEM; one slot holds an expert's w1 and w2."""
    slot = 3 * h * i * jnp.dtype(weight_dtype).itemsize
    fit = pltpu.get_tpu_info().vmem_capacity_bytes // 2 // slot
    ahead = -(-_RING_AHEAD_BYTES // slot)
    return max(3, min(_NUM_BUFFERS, fit, ahead + 1))


# Blocked mode: candidate block widths in order of preference, and the VMEM
# held back from the weight ring for Mosaic's internal scratch. 256 first: on
# GLM-5.2 EP16 (2x2x2) it tied or beat 512 and 1024 at every token count
# measured (1-256), its deeper ring keeping more of the expert in flight.
_I_BLOCKS = (256, 128)
_VMEM_RESERVE = 8 << 20


def _unit_bytes(h, width, wt):
    """One ring slot: w13 [h, 2 width] + w2 [width, h] plus their f32 scales."""
    return 3 * h * width * wt + (2 * width + h) * 4


def _one_shot(m, n_ranks, rows):
    """Whether the call's all-reduce is the one-hop form (_ONE_SHOT_MAX_ROWS)."""
    return n_ranks > 1 and rows is None and m <= _ONE_SHOT_MAX_ROWS


def _live_row_buckets(m, h):
    """Row counts, ascending, below m that the one-hop all-reduce can send
    alone (_ONE_SHOT_ROW_FRACTIONS): the refolded slab must be whole lanes."""
    return tuple(
        m // f
        for f in _ONE_SHOT_ROW_FRACTIONS
        if m % f == 0 and (m // f) % 2 == 0 and (h * (m // f) // m) % 128 == 0
    )


def _token_side_bytes(m, h, i_s, experts, n_ranks, wt, scatter_rows=False):
    """Everything the call declares but the routed weight ring: the shared
    expert and the token-proportional buffers."""
    f32, bf16 = 4, 2
    shared = _unit_bytes(h, i_s, wt)
    per_token = (
        h * bf16  # hidden
        + (experts + (-experts) % 128) * f32  # coeff
        + 128 * f32  # shared gate
        + h * bf16  # output
        + h * wt  # quantized hidden
        + (h // _Q_BLOCK) * 128 * f32  # per-block row scales, over lanes
        + h * f32  # accumulator
    )
    if n_ranks > 1:
        one_shot = _one_shot(m, n_ranks, 0 if scatter_rows else None)
        per_token += (
            h * bf16  # accumulator in bf16, the all-reduce source
            + n_ranks * (h if one_shot else h // n_ranks) * bf16  # receive slots
            + (0 if one_shot else h // n_ranks) * bf16  # reduced chunk
        )
    return shared + m * per_token


def plan_weight_ring(
    m, h, i, i_s, experts, n_ranks, weight_dtype, i_block=None, scatter_rows=False
):
    """(ib, nb) for `m` padded tokens: the block width (None for whole
    experts) and the ring depth, chosen at trace time.

    Whole experts, depth _weight_ring_depth, whenever three whole-expert slots
    alone fit VMEM: the decision depends on the expert's size only, so small
    experts (Qwen3.5, GLM-5.2 at TP) never switch mode with the token count.
    Otherwise (or when i_block forces it) each expert streams in blocks of ib
    intermediate columns, ib the first of _I_BLOCKS narrower than and dividing
    i, the ring as deep as fits beside the token-side buffers (3 to
    _NUM_BUFFERS units). No such width: whole experts.
    """
    wt = jnp.dtype(weight_dtype).itemsize
    capacity = pltpu.get_tpu_info().vmem_capacity_bytes
    if i_block is None:
        widths = [w for w in _I_BLOCKS if w < i and i % w == 0]
        if 3 * _unit_bytes(h, i, wt) <= capacity or not widths:
            return None, _weight_ring_depth(h, i, weight_dtype)
    elif i % i_block or i_block % 128:
        raise ValueError(f"i_block {i_block} must divide i={i} in lanes of 128")
    else:
        widths = [i_block]

    def fit(w):
        live = 2 * m * 2 * w * 4  # this unit's and the next's first-matmul result
        free = (
            capacity
            - _VMEM_RESERVE
            - live
            - _token_side_bytes(m, h, i_s, experts, n_ranks, wt, scatter_rows)
        )
        return free // _unit_bytes(h, w, wt)

    ib = next((w for w in widths if fit(w) >= 3), widths[-1])
    return ib, max(3, min(_NUM_BUFFERS, fit(ib)))


def _vmem_limit_bytes(m, h, w, nb, i_s, experts, n_ranks, wt, scatter_rows):
    """Scoped VMEM the call asks the compiler for: vmem_bytes' terms, both
    first-matmul results in flight, and _VMEM_RESERVE for Mosaic's own scratch
    and the small operands those terms leave out (fold-mode routes, f32 wire
    buffers). XLA keeps no buffer in VMEM across a call that takes all of it,
    so the rest is left for the program's operands and prefetches."""
    declared = nb * _unit_bytes(h, w, wt) + _token_side_bytes(
        m, h, i_s, experts, n_ranks, wt, scatter_rows
    )
    live = 2 * m * 2 * w * 4
    capacity = pltpu.get_tpu_info().vmem_capacity_bytes
    return min(capacity, declared + live + _VMEM_RESERVE)


def vmem_bytes(tokens, h, i, i_s, experts, n_ranks, weight_dtype):
    """VMEM the call declares for `tokens` rows: its VMEM operands, output and
    scratch (compiler temporaries excluded). The weight ring takes about half
    of VMEM, so the token-proportional buffers bound the rows one call takes."""
    m = tokens + (-tokens) % 16
    wt = jnp.dtype(weight_dtype).itemsize
    ib, nb = plan_weight_ring(m, h, i, i_s, experts, n_ranks, weight_dtype)
    return nb * _unit_bytes(h, i if ib is None else ib, wt) + _token_side_bytes(
        m, h, i_s, experts, n_ranks, wt
    )


def fused_moe_decode(
    rank,
    hidden,
    w1,
    w2,
    w1_scale,
    w2_scale,
    shared_w1,
    shared_w1_scale,
    shared_w2,
    shared_w2_scale,
    shared_gate_weight,
    topk_weights,
    topk_ids,
    *,
    n_ranks,
    expert_start=None,
    scatter_rows=False,
    routed_scale=1.0,
    i_block=None,
    fold=False,
):
    """Per-rank body; call inside shard_map over the TP mesh.

    Returns the TP-all-reduced (shared + routed) MoE output, BF16 [tokens,
    hidden], identical on every rank (with scatter_rows, only this rank's
    rows; see below).

    Args:
      rank: this rank's mesh index, an int32 array of one element
        (partition-id cannot be exported through torch_tpu).
      hidden: [tokens, H] BF16 hidden states, the same on every rank.
      w1: [E, H, 2 i] this rank's gate and up projections of its E experts,
        concatenated on the last axis; i is the rank's intermediate slice.
      w2: [E, i, H] the down projections.
      w1_scale: [E, 1, 1, 2 i] FP32 per-output-channel scales of w1.
      w2_scale: [E, 1, 1, H] FP32 per-output-channel scales of w2.
      shared_w1: [H, 2 i_s] the shared expert's gate and up slice (i_s <= i).
      shared_w1_scale: [1, 2 i_s] FP32 scales of shared_w1.
      shared_w2: [i_s, H] the shared expert's down slice.
      shared_w2_scale: [1, H] FP32 scales of shared_w2.
      shared_gate_weight: [H, 1] or [1, H], the replicated shared_expert_gate;
        the shared expert's output is scaled by sigmoid(hidden . it) (Qwen3.5).
        None for an ungated shared expert (GLM-5.2, DeepSeek-V3).
      topk_weights: [tokens, k] route weights from the caller's router.
      topk_ids: [tokens, k] int32 expert ids of those routes.
      n_ranks: ranks in the mesh, the all-reduce width. At n_ranks <= 1, skips
        the entry barrier, collective scratch/semaphores, remote DMAs, and
        collective_id, writing the FP32 accumulator directly to the output.
      expert_start: with expert parallelism, the global id of this rank's
        first expert; the rank holds experts [expert_start, expert_start + E)
        and topk_ids are global. Routes to other ranks' experts contribute
        nothing here and are summed in by the all-reduce. None for TP experts.
      scatter_rows: for DP attention. The caller all-gathered every rank's
        tokens and routing rank-major, so `hidden` holds the global batch.
        The all-reduce becomes an all-to-all + local sum over token rows
        (reduce-scatter semantics): rank r returns only its own rows
        [r * tokens / n_ranks, (r + 1) * tokens / n_ranks), [tokens / n_ranks,
        H], and no all-gather runs. Needs tokens
        % n_ranks == 0. The wire is BF16 when tokens / n_ranks is a multiple
        of 16, else FP32.
      routed_scale: multiplies the routed experts' sum only, never the shared
        expert, as vLLM's MoERunner applies routed_scaling_factor to the
        routed output before adding the shared one (GLM-5.2: 2.5). Folded
        into the route weights after their rounding to the activation dtype,
        where the GMM path rounds them.
      i_block: force blocked mode with this block width (tests); by default
        plan_weight_ring picks it for experts too large to stream whole.
      fold: build the route-weight table, the active mask and the shared-gate
        broadcast inside the kernel (_folded_kernel) instead of as separate
        XLA ops ahead of it. The same output (gated: up to the gate's last
        bit). `rank` then holds two int32: this rank's mesh index and, with
        expert parallelism (`expert_start="rank"`), its first expert's
        global id. Needs the
        all-reduce output (no scatter_rows).

    The weights' dtype (FP8 in production) is also the dtype the kernel
    quantizes the hidden states and the activated intermediate to (one scale
    per row per 512 columns), so both matmuls run in it with FP32
    accumulation. The hidden size must be a multiple of 512.
    """
    return _fused_moe_decode(
        rank,
        hidden,
        w1,
        w2,
        w1_scale,
        w2_scale,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        shared_gate_weight,
        (topk_weights, topk_ids),
        n_ranks=n_ranks,
        expert_start=expert_start,
        scatter_rows=scatter_rows,
        routed_scale=routed_scale,
        i_block=i_block,
        fold=fold,
    )


def fused_moe_decode_from_logits(
    rank,
    hidden,
    w1,
    w2,
    w1_scale,
    w2_scale,
    shared_w1,
    shared_w1_scale,
    shared_w2,
    shared_w2_scale,
    shared_gate_weight,
    router_logits,
    *,
    topk,
    renormalize,
    n_ranks,
    expert_start=None,
    routed_scale=1.0,
    i_block=None,
):
    """fused_moe_decode(fold=True) with the router in the kernel too: from
    router_logits [tokens, n] over all n experts, a softmax, the top `topk`
    by repeated max-and-mask with ties to the lowest id, and the route weights
    renormalized to sum 1 when `renormalize`, as moe_routing.select_experts
    routes with kernels/router_topk.py. A row of NaN logits (a padded row)
    routes nowhere. The route weights can differ from that XLA router's in
    the last bit (exp and the sums are not bitwise the same). The experts
    picked are the same for BF16 logits (the top-k runs on them); for wider
    logits, the softmax's last bit can swap two near-tied experts."""
    return _fused_moe_decode(
        rank,
        hidden,
        w1,
        w2,
        w1_scale,
        w2_scale,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        shared_gate_weight,
        (router_logits,),
        n_ranks=n_ranks,
        expert_start=expert_start,
        scatter_rows=False,
        routed_scale=routed_scale,
        i_block=i_block,
        fold=True,
        route=(topk, renormalize),
    )


def _fused_moe_decode(
    rank,
    hidden,
    w1,
    w2,
    w1_scale,
    w2_scale,
    shared_w1,
    shared_w1_scale,
    shared_w2,
    shared_w2_scale,
    shared_gate_weight,
    routes,
    *,
    n_ranks,
    expert_start,
    scatter_rows,
    routed_scale,
    i_block,
    fold,
    route=None,
):
    """fused_moe_decode's body. `routes` is (topk_weights, topk_ids), or with
    `route` = (k, renormalize), (router_logits,)."""
    tokens, h = hidden.shape
    if h % _Q_BLOCK:
        raise ValueError(f"hidden size {h} must be a multiple of {_Q_BLOCK}")
    if scatter_rows and tokens % n_ranks:
        raise ValueError(f"scatter_rows needs tokens % n_ranks == 0; got {tokens}")
    rows = tokens // n_ranks if scatter_rows else None
    experts, i, _ = w2.shape
    pad = (-tokens) % 16
    if pad:
        hidden = jnp.pad(hidden, ((0, pad), (0, 0)))
        # Padded rows route nowhere: weight 0, or NaN logits.
        routes = tuple(
            jnp.pad(r, ((0, pad), (0, 0)), constant_values=jnp.nan if route else 0)
            for r in routes
        )
    m = tokens + pad
    if fold:
        if rows is not None:
            raise ValueError("fold does not support scatter_rows")
        if expert_start not in (None, "rank"):
            raise ValueError('fold takes expert_start from rank: pass "rank"')
    else:
        if expert_start == "rank":
            raise ValueError('expert_start="rank" needs fold=True')
        topk_weights, topk_ids = routes
        if expert_start is not None:
            topk_ids = topk_ids - expert_start
        gate = None
        if shared_gate_weight is not None:
            gate = jax.nn.sigmoid(
                jnp.dot(
                    hidden,
                    shared_gate_weight.reshape(-1, 1).astype(hidden.dtype),
                    preferred_element_type=jnp.float32,
                )
            )
        active, coeff, shared_gate = _routing_prologue(
            topk_weights, topk_ids, gate, m, experts, hidden.dtype, routed_scale
        )
    i_s = shared_w2.shape[0]
    weight_dtype = w1.dtype
    ib, nb = plan_weight_ring(
        m, h, i, i_s, experts, n_ranks, weight_dtype, i_block, rows is not None
    )
    w = i if ib is None else ib  # ring slot width
    if rows is None:
        out_rows, wire = m, hidden.dtype
    else:
        # BF16 packs 16 rows per tile; smaller send slices go over the wire in
        # FP32.
        wire = hidden.dtype if rows % 16 == 0 else jnp.float32
        out_rows = rows if rows % 16 == 0 else -(-rows // 8) * 8
    collective_scratch: list = []
    if n_ranks > 1:
        chunk = h // n_ranks
        if _one_shot(m, n_ranks, rows):
            acc_bf16_shape, recv_shape, red_shape = (m, h), (n_ranks, m, h), (8, 128)
        elif rows is None:
            acc_bf16_shape, recv_shape, red_shape = (
                (m, h),
                (n_ranks, m, chunk),
                (m, chunk),
            )
        else:
            acc_bf16_shape = recv_shape = (n_ranks, out_rows, h)
            red_shape = (8, 128)  # unused
        collective_scratch = [
            pltpu.VMEM(acc_bf16_shape, wire),
            pltpu.VMEM(recv_shape, wire),
            pltpu.VMEM(red_shape, wire),
            pltpu.SemaphoreType.DMA((n_ranks,)),
            pltpu.SemaphoreType.DMA(()),
            pltpu.SemaphoreType.DMA((n_ranks,)),
            pltpu.SemaphoreType.DMA(()),
        ]
    kernel_kwargs = dict(
        m=m,
        h=h,
        i=i,
        experts=experts,
        nb=nb,
        n_ranks=n_ranks,
        weight_dtype=weight_dtype,
        rows=rows,
        ib=ib,
        one_shot=_one_shot(m, n_ranks, rows),
    )
    fold_scratch: list = []
    if fold:
        n_global = routes[0].shape[1]
        transposed_topk = (
            route is not None
            and routes[0].dtype == jnp.bfloat16
            and m <= _TRANSPOSED_TOPK_MAX_ROWS
            and n_global % 128 == 0
            and n_global <= _TRANSPOSED_TOPK_MAX_EXPERTS
            # The rank's experts are a sublane-aligned slice of the selection:
            # every rank holds the same count, a multiple of 8.
            and (expert_start is None or experts * n_ranks == n_global)
            and experts % 8 == 0
        )
        kernel = functools.partial(
            _folded_kernel,
            expert_parallel=expert_start is not None,
            routed_scale=routed_scale,
            gated=shared_gate_weight is not None,
            route=route,
            transposed_topk=transposed_topk,
            **kernel_kwargs,
        )
        num_scalar_prefetch = 0
        scalars = []
        rank = rank.reshape(-1).astype(jnp.int32)
        if route is None:
            # Rounded to the activation dtype where the GMM path rounds them,
            # in f32: a [m, k] bf16 operand loads with its rows out of order.
            topk_weights, topk_ids = routes
            weights = topk_weights.astype(hidden.dtype).astype(jnp.float32)
            operands = [rank, hidden, weights, topk_ids]
        else:
            operands = [rank, hidden, *routes]
        gate = None
        if shared_gate_weight is not None:
            gate = shared_gate_weight.reshape(1, -1)
            operands.append(gate)
        fold_scratch = [
            pltpu.VMEM((m, experts + (-experts) % 128), jnp.float32),
            pltpu.VMEM((m, 128), jnp.float32),
            pltpu.SMEM(rank.shape, jnp.int32),
            pltpu.VMEM(hidden.shape, hidden.dtype),
            *(pltpu.VMEM(op.shape, op.dtype) for op in operands[2 : 2 + len(routes)]),
            # Allocated (and unused) for an ungated shared expert too, so the
            # scratch layout _folded_kernel unpacks is the same either way.
            pltpu.VMEM(
                (1, h) if gate is None else gate.shape,
                hidden.dtype if gate is None else gate.dtype,
            ),
            pltpu.SemaphoreType.DMA((5,)),
        ]
        if transposed_topk:
            fold_scratch.append(pltpu.VMEM((routes[0].shape[1], 128), jnp.float32))
    else:
        kernel = functools.partial(_kernel, **kernel_kwargs)
        num_scalar_prefetch = 2
        scalars = [active, rank.reshape(1).astype(jnp.int32)]
        operands = [hidden, coeff, shared_gate]
    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((out_rows, h), wire),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=num_scalar_prefetch,
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM if fold else pltpu.VMEM)]
            * len(operands)
            + [pl.BlockSpec(memory_space=pltpu.HBM)] * 8,
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=[
                pltpu.VMEM((nb, h, 2 * w), weight_dtype),
                pltpu.VMEM((nb, w, h), weight_dtype),
                pltpu.VMEM((nb, 1, 2 * w), jnp.float32),
                pltpu.VMEM((nb, 1, h), jnp.float32),
                pltpu.VMEM((h, 2 * i_s), weight_dtype),
                pltpu.VMEM((1, 2 * i_s), jnp.float32),
                pltpu.VMEM((i_s, h), weight_dtype),
                pltpu.VMEM((1, h), jnp.float32),
                pltpu.VMEM((m, h), weight_dtype),
                pltpu.VMEM((h // _Q_BLOCK, m, 128), jnp.float32),
                pltpu.VMEM((m, h), jnp.float32),
                pltpu.SMEM((experts,), jnp.int32),
                pltpu.SemaphoreType.DMA((nb, 4 if ib is None else 6)),
                pltpu.SemaphoreType.DMA((4,)),
                *collective_scratch,
                *fold_scratch,
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=0 if n_ranks > 1 else None,
            vmem_limit_bytes=_vmem_limit_bytes(
                m,
                h,
                w,
                nb,
                i_s,
                experts,
                n_ranks,
                jnp.dtype(weight_dtype).itemsize,
                rows is not None,
            ),
            # Every DMA index is bounded by construction (expert ids come from
            # the scan over [0, E), ring slots are taken mod nb, peers from
            # range(n_ranks)) and every semaphore is waited as often as it is
            # signalled; the run-time checks cost scalar work on the path to
            # the first routed transfer.
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        name=f"fused_moe_decode{'_rs' if rows else ''}{'_fold' if fold else ''}"
        f"{'_1hop' if _one_shot(m, n_ranks, rows) else ''}"
        f"{'_route' if route else ''}"
        f"-e_{experts}-m_{m}-h_{h}"
        f"-i_{i}-is_{i_s}-n_{n_ranks}-buffers_{nb}{f'-ib_{ib}' if ib else ''}",
    )(
        *scalars,
        *operands,
        w1,
        w2,
        w1_scale,
        w2_scale,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
    )
    if rows is not None:
        return out[:rows].astype(hidden.dtype)
    return out[:tokens] if pad else out


def _routing_prologue(topk_weights, topk_ids, gate, m, experts, dtype, routed_scale):
    """The unfolded call's kernel inputs, in XLA: active [E] int32, coeff
    [m, E padded to 128] f32 (route weight of token t for local expert e) and
    the shared gate [m, 128] f32 (1 for an ungated shared expert)."""
    expert_ids = jnp.arange(experts, dtype=jnp.int32)[None, :]
    weights = topk_weights.astype(dtype).astype(jnp.float32)
    if routed_scale != 1.0:
        weights = weights * jnp.float32(routed_scale)
    coeff = jnp.zeros((m, experts), jnp.float32)
    for route in range(topk_ids.shape[1]):
        selected = topk_ids[:, route : route + 1] == expert_ids
        coeff = coeff + selected.astype(jnp.float32) * weights[:, route : route + 1]
    active = jnp.any(coeff != 0, axis=0).astype(jnp.int32)
    coeff = jnp.pad(coeff, ((0, 0), (0, (-experts) % 128)))
    if gate is None:
        shared_gate = jnp.ones((m, 128), jnp.float32)
    else:
        shared_gate = jnp.broadcast_to(gate, (m, 128))
    return active, coeff, shared_gate
