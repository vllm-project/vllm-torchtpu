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
"""The DSpark greedy Markov chain over a vocab-parallel LM head, in one call.

The chain drafts K tokens per request, one after the other: token i is
``argmax(logits[i] + markov_w2 @ markov_w1[token i-1])`` over the whole vocab,
and the vocab is split over the n TP ranks. Done with XLA ops, every step is
a bias matvec, a local argmax, an all-gather of one (max, id) pair per rank and
a pick: seven latency-bound all-gathers in a row, ~21 us per step at decode.

This kernel runs the K steps in one Pallas call. The rank's Markov rows stay
in VMEM for all steps, the next step's logits are fetched while a step runs,
and the pairs go to the peers by remote DMA (one barrier for the whole call,
not one per step). Per step and rank:

  e      = markov_w1[prev]                 (one DMA per row, from HBM)
  bias   = bf16(e @ w2_shard.T)            (f32 accumulation, rounded once)
  scores = bf16(logits[i] + bias)          (pad columns masked to -inf)
  pair   = (max score, first global id of the max)
  prev   = id of the largest max over the ranks (the lowest id on ties)

which is the arithmetic of `markov_shard_pair` + `reduce_shard_argmax_pairs`.
A NaN score is not given torch.argmax's NaN-wins semantics here.

Step i's pairs land in a receive slot of parity i % 2: a rank sends step i + 1
only after it holds every rank's step-i pair, so a peer is at most one step
ahead and two slots are enough.

``lanes=True`` (TPU_DSPARK_MARKOV_KERNEL_LANES) scores with fewer vector ops
per vocab column, which is the part that grows with the rows: a running
elementwise max and 128-column chunk index per lane (strict ``>``, chunks in
id order, so each lane keeps its first maximum), one cross-lane reduction per
step, and pad columns as -inf logits instead of a per-element column mask.
The first-maximum id is the same as with ``lanes=False``.

``fast=True`` (TPU_DSPARK_MARKOV_KERNEL_FAST, `_call_fast`) scores as
``lanes=True`` and shortens each step's serial chain, with the same ids:
  - every row's pair travels in one 128-lane row (row r's max at lane r, its
    id at lane 64 + r): 512 bytes per peer instead of a lane tile per row;
  - the n-way pick is elementwise on the max and id lanes, where ``lanes``
    picks from width-1 lane slices (each candidate a dependent cross-lane
    round trip);
  - the tile loop is unrolled, so a tile's scoring overlaps the next tile's
    weight pushes to the MXU;
  - step 0's embedding rows are fetched under the entry barrier;
  - each row's id is read straight from the merged vector;
  - up to KEY_EXCHANGE_MAX_ROWS rows, each row's result travels as one
    31-bit key (`score_key`) in a remote semaphore increment per peer, not
    in a DMA (a signal lands in about half the time of the 512-byte copy),
    and the scalar core picks the winner from the counts it reads;
  - the Markov rows come K-major ([r, vp], `fast_w2`, transposed once at
    load), so the bias matmul pushes them to the MXU without the transposed
    weight push (per-step critical path 6899 -> 3763 cycles); same products
    and f32 sums, same bias bits.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.hbm_pin import pin_hbm

BF16, F32 = jnp.bfloat16, jnp.float32
COLLECTIVE_ID = 0
_MESH = pl.DeviceIdType.MESH
_LANES = 128
# Rows padded to whole bf16 sublane tiles.
_SUBLANES = 16
_SUBLANES_32 = 8
# Vocab columns per bias tile (a multiple of 128 lanes).
TILE_COLS = 3584
# Most rows (requests) one call takes: two logits slots of this many rows plus
# the Markov rows stay well inside VMEM. Larger draft buckets keep XLA's loop.
MAX_ROWS = 64
# Most rows whose per-step results `_call_fast` exchanges as remote semaphore
# counts (one per peer and row); more rows send one 512-byte DMA per peer.
KEY_EXCHANGE_MAX_ROWS = 11


def padded_vocab(vs: int) -> int:
    """Shard width padded to a whole number of bias tiles."""
    return -(-vs // TILE_COLS) * TILE_COLS


def padded_rows(rows: int) -> int:
    return -(-rows // _SUBLANES) * _SUBLANES


def vmem_bytes(rows: int, vp: int, rank_dim: int) -> int:
    rp = padded_rows(rows)
    return (
        vp * rank_dim * 2  # Markov rows
        + 2 * rp * vp * 2  # two logits slots
        + rp * 16 * rank_dim * 4  # embedding row blocks
        + 6 * rp * _LANES * 4  # pairs
        + 2 * 8 * rp * _LANES * 4  # receive slots (n <= 8)
    )


@functools.cache
def _call(
    n: int,
    k: int,
    rp: int,
    vp: int,
    vs: int,
    rank_dim: int,
    vocab: int,
    w1_dtype,
    rows: int,
    interpret=None,
    ablate: frozenset = frozenset(),
    lanes: bool = False,
):
    # `ablate` (timing attribution only; wrong ids): "gather" skips the
    # embedding DMAs, "dot" the bias matmul, "score" the whole tile loop,
    # "exchange" the remote DMAs, "w2load" the Markov row load, "barrier"
    # the entry barrier (only with "exchange"). "T" (same ids) streams the
    # Markov rows through the MXU against stationary embeddings.
    # Only the `rows` real rows gather embeddings and hand ids to the scalar
    # core; pad rows up to rp keep zero embeddings and are never read.
    nt = vp // TILE_COLS
    chunks = TILE_COLS // _LANES
    # Rows per (sublane) tile of markov_w1: 8 for 32-bit, 16 for bf16.
    blk = _SUBLANES_32 * 4 // jnp.dtype(w1_dtype).itemsize
    assert vocab % blk == 0, (vocab, blk)

    def kernel(
        rank_ref,  # SMEM [1] mesh index (remote DMA addressing)
        start_ref,  # SMEM [1] global id of this rank's first vocab column
        prev0_ref,  # SMEM [rp]
        logits_hbm,  # ANY [k, rp, vp] bf16
        w1_hbm,  # ANY [vocab, rank_dim] bf16
        w2_hbm,  # ANY [vp, rank_dim] bf16
        out_ref,  # SMEM [k, rp] int32
        w2_v,
        lg_v,
        e_v,
        send_v,
        recv_v,
        prev_s,
        load_sem,
        lg_sem,
        e_sem,
        send_sem,
        recv_sem,
    ):
        me = rank_ref[0]

        # The Markov rows load one tile per DMA; step 0 waits for each tile
        # just before it uses it, so the load overlaps the barrier, the first
        # gathers and step 0's own tiles.
        def w2_copy(t):
            c0 = pl.multiple_of(t * TILE_COLS, TILE_COLS)
            return pltpu.make_async_copy(
                w2_hbm.at[pl.ds(c0, TILE_COLS)],
                w2_v.at[pl.ds(c0, TILE_COLS)],
                load_sem.at[t],
            )

        if "w2load" not in ablate:
            for t in range(nt):
                w2_copy(t).start()

        def lg_copy(i):
            return pltpu.make_async_copy(
                logits_hbm.at[i], lg_v.at[i % 2], lg_sem.at[i % 2]
            )

        lg_copy(0).start()
        for r in range(rows):
            prev_s[r] = prev0_ref[r]

        if "barrier" not in ablate:
            barrier = pltpu.get_barrier_semaphore()
            for d in range(n):
                pl.semaphore_signal(
                    barrier, inc=1, device_id=(d,), device_id_type=_MESH
                )
            pl.semaphore_wait(barrier, n)

        lane = lax.broadcasted_iota(jnp.int32, (rp, _LANES), 1)
        lane_f = lane.astype(F32)
        col = lax.broadcasted_iota(jnp.int32, (rp, TILE_COLS), 1)
        start = start_ref[0]

        for i in range(k):
            par = i % 2
            # A DMA offset along the tiled row axis must be tile aligned:
            # fetch the aligned block of `blk` rows holding each row.
            gathers = []
            for r in range(0 if "gather" in ablate else rows):
                b0 = pl.multiple_of((prev_s[r] // blk) * blk, blk)
                g = pltpu.make_async_copy(
                    w1_hbm.at[pl.ds(b0, blk)], e_v.at[r], e_sem.at[0]
                )
                g.start()
                gathers.append(g)
            if i + 1 < k:
                lg_copy(i + 1).start()
            lg_copy(i).wait()
            for g in gathers:
                g.wait()
            # Pick row prev % blk of each block and assemble [rp, r] in f32
            # (exact for bf16 values).
            erow = lax.broadcasted_iota(jnp.int32, (rp, rank_dim), 0)
            bsub = lax.broadcasted_iota(jnp.int32, (blk, rank_dim), 0)
            e = jnp.zeros((rp, rank_dim), F32)
            for r in range(rows):
                hit = bsub == lax.rem(prev_s[r], blk)
                row = jnp.sum(
                    jnp.where(hit, e_v[r].astype(F32), 0.0), axis=0, keepdims=True
                )
                e = jnp.where(erow == r, row, e)
            e = e.astype(BF16)
            if "T" in ablate:
                # Markov rows as the streamed operand, embeddings stationary.
                e = jnp.concatenate([e, jnp.zeros((_LANES - rp, rank_dim), BF16)], 0)

            def tile_lanes(t, carry, par=par, e=e, first=(i == 0)):
                # acc_m [rp, 128]: each lane's running max; acc_q: the
                # 128-column chunk (global within the shard) it was first seen.
                acc_m, acc_q = carry
                if first and "w2load" not in ablate:
                    w2_copy(t).wait()
                c0 = pl.multiple_of(t * TILE_COLS, TILE_COLS)
                w = w2_v[pl.ds(c0, TILE_COLS), :]
                if "dot" in ablate:
                    bias = jnp.zeros((rp, TILE_COLS), BF16) + w[0:1, 0:1]
                else:
                    bias = lax.dot_general(
                        e, w, (((1,), (1,)), ((), ())), preferred_element_type=F32
                    ).astype(BF16)
                q0 = jnp.zeros((rp, _LANES), jnp.int32) + t * chunks
                for c in range(chunks):
                    lg = lg_v[par, :, pl.ds(c0 + c * _LANES, _LANES)]
                    b = bias[:, c * _LANES : (c + 1) * _LANES]
                    sc = (lg.astype(F32) + b.astype(F32)).astype(BF16).astype(F32)
                    take = sc > acc_m
                    acc_m = jnp.where(take, sc, acc_m)
                    acc_q = jnp.where(take, q0 + c, acc_q)
                return acc_m, acc_q

            def tile(t, carry, par=par, e=e, first=(i == 0)):
                best_m, best_i = carry
                if first and "w2load" not in ablate:
                    w2_copy(t).wait()
                c0 = pl.multiple_of(t * TILE_COLS, TILE_COLS)
                w = w2_v[pl.ds(c0, TILE_COLS), :]
                if "dot" in ablate:
                    bias = jnp.zeros((rp, TILE_COLS), BF16) + w[0:1, 0:1]
                elif "T" in ablate:
                    bias_t = lax.dot_general(
                        w, e, (((1,), (1,)), ((), ())), preferred_element_type=F32
                    )
                    bias = bias_t.T[:rp].astype(BF16)
                else:
                    bias = lax.dot_general(
                        e, w, (((1,), (1,)), ((), ())), preferred_element_type=F32
                    ).astype(BF16)
                lg = lg_v[par, :, pl.ds(c0, TILE_COLS)]
                s = (lg.astype(F32) + bias.astype(F32)).astype(BF16).astype(F32)
                # Column ids in f32 (exact below 2**24): the first max by min.
                gcol = (col + c0).astype(F32)
                s = jnp.where(gcol < vs, s, -jnp.inf)
                m = jnp.max(s, axis=1, keepdims=True)
                idx = jnp.min(jnp.where(s == m, gcol, 2.0**30), axis=1, keepdims=True)
                take = m > best_m
                return jnp.where(take, m, best_m), jnp.where(take, idx, best_i)

            if lanes:
                acc_m, acc_q = lax.fori_loop(
                    0,
                    0 if "score" in ablate else nt,
                    tile_lanes,
                    (
                        jnp.full((rp, _LANES), -jnp.inf, F32),
                        jnp.zeros((rp, _LANES), jnp.int32),
                    ),
                )
                # The first column of the maximum: the lowest of the lanes'
                # first-maximum columns among lanes that reach it.
                best_m = jnp.max(acc_m, axis=1, keepdims=True)
                best_i = jnp.min(
                    jnp.where(
                        acc_m == best_m, (acc_q * _LANES).astype(F32) + lane_f, 2.0**30
                    ),
                    axis=1,
                    keepdims=True,
                )
            else:
                best_m, best_i = lax.fori_loop(
                    0,
                    0 if "score" in ablate else nt,
                    tile,
                    (
                        jnp.full((rp, 1), -jnp.inf, F32),
                        jnp.zeros((rp, 1), F32),
                    ),
                )
            if i == 0 and "score" in ablate and "w2load" not in ablate:
                for t in range(nt):
                    w2_copy(t).wait()
            gid = best_i + (jnp.zeros((rp, 1), jnp.int32) + start).astype(F32)
            pair = jnp.where(lane == 0, best_m, jnp.where(lane == 1, gid, 0.0))
            send_v[par] = pair
            recv_v[par, me] = pair
            sends = []
            for step in range(1, 1 if "exchange" in ablate else n):
                t = lax.rem(me + step, n)
                cp = pltpu.make_async_remote_copy(
                    send_v.at[par],
                    recv_v.at[par, me],
                    send_sem.at[par, step],
                    recv_sem.at[par, me],
                    device_id=(t,),
                    device_id_type=_MESH,
                )
                cp.start()
                sends.append(cp)
            for step in range(1, 1 if "exchange" in ablate else n):
                t = lax.rem(me + n - step, n)
                pltpu.make_async_copy(
                    recv_v.at[par, t], recv_v.at[par, t], recv_sem.at[par, t]
                ).wait_recv()
            # Largest max; equal maxima -> the lower global id, whatever the
            # mesh order of the ranks.
            win = recv_v[par, 0]
            for s_ in range(1, n):
                cand = recv_v[par, s_]
                cv, wv = cand[:, 0:1], win[:, 0:1]
                better = (cv > wv) | ((cv == wv) & (cand[:, 1:2] < win[:, 1:2]))
                win = jnp.where(better, cand, win)
            ids = win[:, 1:2].astype(jnp.int32)  # [rp, 1]
            row = lax.broadcasted_iota(jnp.int32, (rp, 1), 0)
            for r in range(rows):
                v = jnp.sum(jnp.where(row == r, ids, 0))
                v = jnp.clip(v, 0, vocab - 1)
                prev_s[r] = v
                out_ref[i, r] = v
            for cp in sends:
                cp.wait_send()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((k, rp), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            in_specs=[hbm, hbm, hbm],
            out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
            scratch_shapes=[
                pltpu.VMEM((vp, rank_dim), BF16),
                pltpu.VMEM((2, rp, vp), BF16),
                pltpu.VMEM((rp, blk, rank_dim), w1_dtype),
                pltpu.VMEM((2, rp, _LANES), F32),
                pltpu.VMEM((2, n, rp, _LANES), F32),
                pltpu.SMEM((rp,), jnp.int32),
                pltpu.SemaphoreType.DMA((nt,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((2, n)),
                pltpu.SemaphoreType.DMA((2, n)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=vmem_bytes(rp, vp, rank_dim) + (8 << 20),
        ),
        name=f"dspark_markov_argmax-k_{k}-r_{rows}-v_{vp}-n_{n}{'-lanes' if lanes else ''}",
        **({} if interpret is None else {"interpret": interpret}),
    )


def score_key(score, col):
    """A positive 31-bit key per (bf16-valued f32 score, shard column < 2**15):
    the score's bf16 order bits (-0 as +0, so equal scores give equal keys)
    above the inverted column. A larger key is a larger score or, on equal
    scores, a lower column. NaN scores are out of scope (the pair compare
    never picks one; a key would rank it at an end)."""
    b = lax.bitcast_convert_type(score + 0.0, jnp.int32) >> 16
    u16 = (b ^ ((b >> 15) & 0x7FFF)) + 0x8000
    return (u16 << 15) | (0x7FFF - col.astype(jnp.int32))


def key_fields(key, first):
    """(score order, global id) of a `score_key` from the shard starting at
    global id ``first``: compare the orders, then the lower id wins."""
    return key >> 15, first + (0x7FFF - (key & 0x7FFF))


@functools.cache
def _call_fast(
    n: int,
    k: int,
    rp: int,
    vp: int,
    rank_dim: int,
    vocab: int,
    w1_dtype,
    rows: int,
    interpret=None,
    keys: bool = False,
):
    nt = vp // TILE_COLS
    chunks = TILE_COLS // _LANES
    blk = _SUBLANES_32 * 4 // jnp.dtype(w1_dtype).itemsize
    assert vocab % blk == 0, (vocab, blk)
    half = _LANES // 2
    # Pairs: one lane per row for the max, one for the id. Keys: a shard
    # column fits the key's 15 bits.
    assert (vp < 1 << 15) if keys else rows <= half, (rows, vp)

    def kernel(
        rank_ref,  # SMEM [1] mesh index (remote DMA addressing)
        start_ref,  # SMEM [1] global id of this rank's first vocab column
        prev0_ref,  # SMEM [rp]
        logits_hbm,  # ANY [k, rp, vp] bf16, pad columns -inf
        w1_hbm,  # ANY [vocab, rank_dim] bf16
        w2_hbm,  # ANY [rank_dim, vp] bf16 (K-major)
        out_ref,  # SMEM [k, rp] int32
        w2_v,
        lg_v,
        e_v,
        load_sem,
        lg_sem,
        e_sem,
        # keys: key_sem, start_sem, starts; pairs: send_v, recv_v, send_sem,
        # recv_sem
        *xs,
    ):
        me = rank_ref[0]

        def w2_copy(t):
            c0 = pl.multiple_of(t * TILE_COLS, TILE_COLS)
            return pltpu.make_async_copy(
                w2_hbm.at[:, pl.ds(c0, TILE_COLS)],
                w2_v.at[:, pl.ds(c0, TILE_COLS)],
                load_sem.at[t],
            )

        for t in range(nt):
            w2_copy(t).start()

        def lg_copy(i):
            return pltpu.make_async_copy(
                logits_hbm.at[i], lg_v.at[i % 2], lg_sem.at[i % 2]
            )

        lg_copy(0).start()

        def gather(ids):
            # One aligned `blk`-row block per row (see `_call`).
            gs = []
            for r in range(rows):
                b0 = pl.multiple_of((ids[r] // blk) * blk, blk)
                g = pltpu.make_async_copy(
                    w1_hbm.at[pl.ds(b0, blk)], e_v.at[r], e_sem.at[0]
                )
                g.start()
                gs.append(g)
            return gs

        def exchange_starts():
            # Every rank's first vocab id, as a count (+1: never zero).
            _, start_sem, starts = xs
            for step in range(1, n):
                pl.semaphore_signal(
                    start_sem.at[me],
                    start_ref[0] + 1,
                    device_id=(lax.rem(me + step, n),),
                    device_id_type=_MESH,
                )
            starts[me] = start_ref[0]
            for step in range(1, n):
                s_ = lax.rem(me + step, n)
                pl.semaphore_wait(start_sem.at[s_], 1, decrement=False)
                v = pl.semaphore_read(start_sem.at[s_])
                pl.semaphore_wait(start_sem.at[s_], v)
                starts[s_] = v - 1

        def exchange_keys(best_m, best_i, par):
            # Each row's key goes to every peer as a remote semaphore count.
            key_sem, _, starts = xs
            key = score_key(best_m, best_i)  # [rp, 1]
            mine = [key[r, 0] for r in range(rows)]
            for step in range(1, n):
                t = lax.rem(me + step, n)
                for r in range(rows):
                    pl.semaphore_signal(
                        key_sem.at[par, me, r],
                        mine[r],
                        device_id=(t,),
                        device_id_type=_MESH,
                    )

            best = [key_fields(mine[r], start_ref[0]) for r in range(rows)]
            got = []
            for step in range(1, n):
                s_ = lax.rem(me + step, n)
                for r in range(rows):
                    sem = key_sem.at[par, s_, r]
                    pl.semaphore_wait(sem, 1, decrement=False)
                    v = pl.semaphore_read(sem)
                    got.append((sem, v))
                    cu, cg = key_fields(v, starts[s_])
                    bu, bg = best[r]
                    better = (cu > bu) | ((cu == bu) & (cg < bg))
                    best[r] = (jnp.where(better, cu, bu), jnp.where(better, cg, bg))

            def done():
                # Zero the counts (a peer signals this parity again only
                # after this rank's next step).
                for sem, v in got:
                    pl.semaphore_wait(sem, v)

            return [g for _, g in best], done

        def exchange_pairs(best_m, best_i, par):
            send_v, recv_v, send_sem, recv_sem = xs
            gid = best_i + (jnp.zeros((rp, 1), jnp.int32) + start_ref[0]).astype(F32)
            # Row r's max to lane r and its id to lane 64 + r (a max over -inf).
            pair = jnp.max(
                jnp.where(
                    lane == sub, best_m, jnp.where(lane == sub + half, gid, -jnp.inf)
                ),
                axis=0,
                keepdims=True,
            )
            pair = jnp.broadcast_to(pair, (_SUBLANES_32, _LANES))
            send_v[par] = pair
            recv_v[par, me] = pair
            sends = []
            for step in range(1, n):
                t = lax.rem(me + step, n)
                cp = pltpu.make_async_remote_copy(
                    send_v.at[par, pl.ds(0, 1)],
                    recv_v.at[par, me, pl.ds(0, 1)],
                    send_sem.at[par, step],
                    recv_sem.at[par, me],
                    device_id=(t,),
                    device_id_type=_MESH,
                )
                cp.start()
                sends.append(cp)
            for step in range(1, n):
                t = lax.rem(me + n - step, n)
                rv = recv_v.at[par, t, pl.ds(0, 1)]
                pltpu.make_async_copy(rv, rv, recv_sem.at[par, t]).wait_recv()

            def split(c):
                # (max, id) lanes of a received pair: row r's at lane r (and
                # swapped at lane 64 + r). Only sublane 0 is a peer's.
                q = pltpu.roll(c, half, 1)
                return jnp.where(lane_x < half, c, q), jnp.where(lane_x < half, q, c)

            # Largest max; equal maxima -> the lower global id.
            wm, wi = split(recv_v[par, 0])
            for s_ in range(1, n):
                cm, ci = split(recv_v[par, s_])
                better = (cm > wm) | ((cm == wm) & (ci < wi))
                wm = jnp.where(better, cm, wm)
                wi = jnp.where(better, ci, wi)
            ids = wi.astype(jnp.int32)

            def done():
                for cp in sends:
                    cp.wait_send()

            return [ids[0, r] for r in range(rows)], done

        prev = [prev0_ref[r] for r in range(rows)]
        gathers = gather(prev)

        barrier = pltpu.get_barrier_semaphore()
        for d in range(n):
            pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
        pl.semaphore_wait(barrier, n)
        if keys:
            exchange_starts()

        lane = lax.broadcasted_iota(jnp.int32, (rp, _LANES), 1)
        lane_f = lane.astype(F32)
        sub = lax.broadcasted_iota(jnp.int32, (rp, _LANES), 0)
        lane_x = lax.broadcasted_iota(jnp.int32, (_SUBLANES_32, _LANES), 1)
        erow = lax.broadcasted_iota(jnp.int32, (rp, rank_dim), 0)
        bsub = lax.broadcasted_iota(jnp.int32, (blk, rank_dim), 0)

        for i in range(k):
            par = i % 2
            if i + 1 < k:
                lg_copy(i + 1).start()
            lg_copy(i).wait()
            for g in gathers:
                g.wait()
            e = jnp.zeros((rp, rank_dim), F32)
            for r in range(rows):
                hit = bsub == lax.rem(prev[r], blk)
                row = jnp.sum(
                    jnp.where(hit, e_v[r].astype(F32), 0.0), axis=0, keepdims=True
                )
                e = jnp.where(erow == r, row, e)
            e = e.astype(BF16)

            # Running per-lane max and its 128-column chunk, as `_call`'s
            # lanes path, over the tiles unrolled.
            acc_m = jnp.full((rp, _LANES), -jnp.inf, F32)
            acc_q = jnp.zeros((rp, _LANES), jnp.int32)
            for t in range(nt):
                if i == 0:
                    w2_copy(t).wait()
                c0 = t * TILE_COLS
                bias = lax.dot_general(
                    e,
                    w2_v[:, pl.ds(c0, TILE_COLS)],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=F32,
                ).astype(BF16)
                for c in range(chunks):
                    lg = lg_v[par, :, pl.ds(c0 + c * _LANES, _LANES)]
                    b = bias[:, c * _LANES : (c + 1) * _LANES]
                    sc = (lg.astype(F32) + b.astype(F32)).astype(BF16).astype(F32)
                    take = sc > acc_m
                    acc_m = jnp.where(take, sc, acc_m)
                    acc_q = jnp.where(take, t * chunks + c, acc_q)
            best_m = jnp.max(acc_m, axis=1, keepdims=True)
            best_i = jnp.min(
                jnp.where(
                    acc_m == best_m, (acc_q * _LANES).astype(F32) + lane_f, 2.0**30
                ),
                axis=1,
                keepdims=True,
            )
            exchange = exchange_keys if keys else exchange_pairs
            ids, done = exchange(best_m, best_i, par)
            prev = []
            for r in range(rows):
                v = jnp.clip(ids[r], 0, vocab - 1)
                prev.append(v)
                out_ref[i, r] = v
            if i + 1 < k:
                gathers = gather(prev)
            done()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((k, rp), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            in_specs=[hbm, hbm, hbm],
            out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
            scratch_shapes=[
                pltpu.VMEM((rank_dim, vp), BF16),
                pltpu.VMEM((2, rp, vp), BF16),
                pltpu.VMEM((rp, blk, rank_dim), w1_dtype),
                pltpu.SemaphoreType.DMA((nt,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((1,)),
                *(
                    [
                        pltpu.SemaphoreType.REGULAR((2, n, rows)),
                        pltpu.SemaphoreType.REGULAR((n,)),
                        pltpu.SMEM((n,), jnp.int32),
                    ]
                    if keys
                    else [
                        pltpu.VMEM((2, _SUBLANES_32, _LANES), F32),
                        pltpu.VMEM((2, n, _SUBLANES_32, _LANES), F32),
                        pltpu.SemaphoreType.DMA((2, n)),
                        pltpu.SemaphoreType.DMA((2, n)),
                    ]
                ),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=vmem_bytes(rp, vp, rank_dim) + (8 << 20),
        ),
        name=f"dspark_markov_argmax-k_{k}-r_{rows}-v_{vp}-n_{n}-fast",
        **({} if interpret is None else {"interpret": interpret}),
    )


def fast_w2(w2p):
    """The Markov rows [vp, r] as `_call_fast` reads them: [r, vp] (a jax
    array or a 2-D torch tensor; make the torch view contiguous)."""
    return w2p.T


def markov_argmax(
    logits: jax.Array,
    prev0: jax.Array,
    w1: jax.Array,
    w2p: jax.Array,
    rank: jax.Array,
    start: jax.Array,
    n: int,
    vs: int,
    interpret=None,
    ablate: frozenset = frozenset(),
    lanes: bool = False,
    fast: bool = False,
    rows: int | None = None,
) -> jax.Array:
    """Greedy Markov drafts ``[rows, k]`` int32 (global ids).

    Call under shard_map over the 1-D TP mesh, per rank:
      logits [rows, k, vs] bf16  this rank's vocab shard of the draft logits
      prev0  [rows] int          each row's first ``prev`` (the anchor id)
      w1     [vocab, r] bf16/f32 markov_w1 (replicated); vocab a multiple of
                                 the row tile (16 for bf16)
      w2p    [vp, r] bf16        this rank's markov_w2 rows, zero-padded to
                                 ``padded_vocab(vs)``; with ``fast`` their
                                 transpose [r, vp] (`fast_w2`)
      rank   [1] int32           this rank's mesh index
      start  [1] int32           global id of this rank's first vocab column

    ``fast`` selects `_call_fast` (scores as ``lanes``; same ids). ``rows``
    (fast only): ``logits`` is already the kernel's layout ``[k,
    padded_rows(rows), padded_vocab(vs)]`` (vocab pad -inf, row pad 0), as
    draft_stage.full_call(blocks_out=rows) writes it.
    """
    laid_out = rows is not None
    if laid_out:
        assert fast, "a laid-out input feeds the fast kernel"
        k, rp_in, width = logits.shape
    else:
        rows, k, width = logits.shape
    assert rows <= MAX_ROWS, (rows, MAX_ROWS)
    rank_dim, vp = w2p.shape if fast else w2p.shape[::-1]
    assert vp == padded_vocab(vs), (vp, vs)
    assert width == (vp if laid_out else vs), (width, vs)
    vocab = w1.shape[0]
    rp = padded_rows(rows)
    assert not laid_out or rp_in == rp, (rp_in, rows)
    assert not (fast and ablate), ablate
    if laid_out:
        lg = logits
    elif lanes or fast:
        lg = jnp.transpose(logits, (1, 0, 2))
        # Pad columns can never win: -inf plus any finite bias.
        lg = jnp.pad(lg, ((0, 0), (0, 0), (0, vp - vs)), constant_values=-jnp.inf)
        lg = jnp.pad(lg, ((0, 0), (0, rp - rows), (0, 0)))
    else:
        lg = jnp.pad(
            jnp.transpose(logits, (1, 0, 2)), ((0, 0), (0, rp - rows), (0, vp - vs))
        )
    p0 = jnp.pad(prev0.astype(jnp.int32), (0, rp - rows))
    if fast:
        # Interpret mode has no non-decrementing semaphore wait: it runs the
        # pair exchange (the key exchange is checked on device).
        keys = rows <= KEY_EXCHANGE_MAX_ROWS and vp < 1 << 15 and interpret is None
        call = _call_fast(
            n, k, rp, vp, rank_dim, vocab, jnp.dtype(w1.dtype), rows, interpret, keys
        )
    else:
        call = _call(
            n, k, rp, vp, vs, rank_dim, vocab, jnp.dtype(w1.dtype), rows, interpret,
            ablate, lanes,
        )
    out = call(
        rank.reshape(1).astype(jnp.int32),
        start.reshape(1).astype(jnp.int32),
        p0,
        lg,
        w1,
        # The kernel tiles its own w2 load; unpinned, XLA copied all 12.85 MB
        # into VMEM first (serial, ~4.7 us/step, c4/c16 twins j-02115926,
        # j-943c3466). Not w1 (too big for VMEM) nor lg (written in place).
        pin_hbm(w2p),
    )
    return jnp.transpose(out)[:rows]
