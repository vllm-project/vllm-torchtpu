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
"""Butterfly (recursive-doubling) all-reduce of a bf16 [m, h] partial over the
n = 2^k ranks of a 1-D mesh axis, for decode-sized payloads.

In step s every rank exchanges its whole running sum with the rank whose mesh
index differs in bit s, then adds the two in f32 and rounds to bf16. f32
addition is commutative, so both ends of an exchange hold the same bf16 value,
and after the last step every rank holds the same sum. That is log2(n)
dependent exchanges of the full partial, against 2 (n - 1) ring steps: the
fewest round trips, at more bytes, which is the right trade while a step's
latency outweighs its transfer. Mesh indices 2i and 2i + 1 should be the two
TensorCores of one chip, so the first exchange takes the die-to-die link.

Four variants take less time, with the same adds in the same order:
- Live rows: only the rows up to the call's live-row count go on the wire when
  it fits a bucket of m / 4 or m / 2 rows (`fold_rows`); they are refolded
  lane-dense to [m, h * b / m] first, and rows from the bucket on come out 0,
  the zero-tail contract of moe_tp_decode's all-reduce too.
- Pairs (n = 4, 8, from `PAIR_MIN_BYTES`): the chip pair exchanges halves
  (a reduce-scatter), each core exchanges its half of the pair's sum with the
  same core on every other chip at once, and the pair exchanges the reduced
  halves back: one cross-chip round of half the bytes per peer, for one more
  die-to-die step.
- Pair scatter-gather (n = 8, from `SCATTER_MIN_BYTES`): as the pair form,
  but the cross-chip round is a direct reduce-scatter of the core's half over
  the same core of every chip (each keeps a quarter of it) and a direct
  all-gather of the summed quarters: a quarter of the half per peer, where
  the pair form's cross-chip round sends the whole half to every peer and
  starts to be bandwidth bound.
- Direct (n = 4 only, up to `DIRECT_MAX_BYTES`): one exchange with every
  peer at once, for one round of latency at three times the bytes, which wins
  when the partial is small (the live rows of a decode step).

The barrier semaphore gets one signal from each rank the call writes to (its
butterfly partners; for the pair form the pair and the same core on every other
chip, also for the pair scatter-gather form; every rank for the direct form)
and from this rank, all sent at entry, so every peer's receive buffers are live
before it is written to. The pair forms wait for the chip pair's signals just
before the pair round and for the other chips' just before the cross-chip
round, so the cross-chip signals travel during the pair round; the other
forms wait for all signals before their first remote copy. A wait compares
the whole semaphore, so a round's signals weigh more than all later rounds'
together (`barrier_weights`). Every rank takes the same form, and the relation
is symmetric, so a rank signals each peer with the weight of the round that
peer waits for it in. A rank can only signal its next call's entry after it
received this rank's data of the current one, which this rank sends after its
last wait, so signals never cross calls. The same holds against the other
kernels on collective id 0 in one program (the barrier semaphore is the id's):
every rank's result depends on what this rank sends after its last wait, so
once a rank has it, this rank has passed this call's barrier. Every copy is
waited before exit, so every semaphore ends at 0."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

BF16, F32 = jnp.bfloat16, jnp.float32
COLLECTIVE_ID = 0
_MESH = pl.DeviceIdType.MESH
# Measured on tpu7x (chained calls, us), the pair form against the butterfly:
# 4 ranks over 2 chips 8.3-8.5 vs 9.4-10.5 at 256 KiB, 6.5-6.6 vs 6.9-7.1 at
# 128 KiB (inside the run-to-run spread), behind at 64 KiB; 8 ranks over 4 chips
# 8.6-10.3 vs 11.4-12.1 at 128 KiB, 12.4-12.5 vs 18.0-18.5 at 256 KiB, and on
# the live-row slabs of a 16-row call 7.0 vs 7.8 at 32 KiB and 7.9 vs 9.0 at
# 64 KiB (medians of 4 rounds; round spread 0.7-1.9).
PAIR_MIN_BYTES = {4: 256 * 1024, 8: 32 * 1024}
# The pair form's cutoff against XLA's all-reduce (same runs): ahead at 256 KiB
# on 4 and 8 ranks (8 ranks: 12.4-12.5 vs 15.4-16.5), and at 512 KiB on 8
# (18.4-19.2 vs 20.7-20.9); the cutoff stays at the largest size measured on 4.
PAIR_MAX_BYTES = 256 * 1024
# Measured likewise (4 chips x 2 cores, chained calls, medians of 4 rounds),
# pair scatter-gather against the pair form and XLA's all-reduce (with the
# SparseCore all-reduce flags of a GLM-5.3-Flash deployment): 11.3 vs 12.3 vs
# 16.2 at 256 KiB, 14.1 vs 18.7 vs 20.4 at 512 KiB, 21.1 vs 31.2 vs 25.5 at
# 1 MiB, 33.8 vs 55.8 vs 34.0 at 2 MiB, so it serves from 256 KiB up to the
# 1 MiB cutoff.
SCATTER_MIN_BYTES = {8: 256 * 1024}
SCATTER_MAX_BYTES = 1024 * 1024
# Measured likewise (2 chips x 2 cores): the direct form 3.8 vs the butterfly's
# 4.9 at 16 KiB, and 5.9-6.1 vs 5.5-5.7 at 64 KiB; 32 KiB is unmeasured.
DIRECT_MAX_BYTES = 16 * 1024
# Live-row buckets, as fractions of the padded rows.
_FOLD_FRACTIONS = (4, 2)


def supported(n: int, m: int, h: int, info) -> bool:
    """Whether a bf16 [m, h] partial over n ranks fits the kernel: n a power
    of two, whole bf16 row tiles and lane-aligned rows."""
    tile_rows = info.get_sublane_tiling(BF16)
    return (
        n >= 2
        and n & (n - 1) == 0
        and m >= tile_rows
        and m % tile_rows == 0
        and h % info.num_lanes == 0
    )


def fold_rows(m: int, h: int, lanes: int) -> tuple[int, ...]:
    """The live-row buckets b, ascending, whose rows refold to whole lanes of
    an [m, h * b / m] slab (b even: bf16 packs row pairs)."""
    return tuple(
        m // f
        for f in _FOLD_FRACTIONS
        if m % f == 0 and (m // f) % 2 == 0 and (h * (m // f) // m) % lanes == 0
    )


def bucket_rows(m: int, h: int, lanes: int, live: int) -> int:
    """The rows a call with `live` live rows reduces; the rest come out 0."""
    return next((b for b in fold_rows(m, h, lanes) if live <= b), m)


def pairs_fit(n: int, w: int, lanes: int) -> bool:
    """Whether the pair form can take a partial of width w over n ranks (rank
    counts it was measured at, lane-aligned halves)."""
    return n in PAIR_MIN_BYTES and (w // 2) % lanes == 0


def scatter_fits(n: int, w: int, lanes: int) -> bool:
    """Whether the pair scatter-gather form can take a partial of width w
    over n ranks (rank counts it was measured at, lane-aligned quarters of a
    core's half)."""
    return n in SCATTER_MIN_BYTES and (w // n) % lanes == 0


def _scatter(n: int, m: int, w: int, lanes: int) -> bool:
    return scatter_fits(n, w, lanes) and m * w * 2 >= SCATTER_MIN_BYTES[n]


def _pairs(n: int, m: int, w: int, lanes: int) -> bool:
    return pairs_fit(n, w, lanes) and m * w * 2 >= PAIR_MIN_BYTES[n]


def _direct(n: int, m: int, w: int) -> bool:
    return n == 4 and m * w * 2 <= DIRECT_MAX_BYTES


def barrier_weights(counts: list[int]) -> list[int]:
    """The barrier signal weight of each round of a call whose round k first
    writes to counts[k] ranks: each round's weight exceeds what every later
    round's signals add up to, so the semaphore reaches a round's
    count x weight only once all of that round's signals are in."""
    weights = [0] * len(counts)
    later = 0
    for k in reversed(range(len(counts))):
        weights[k] = later + 1
        later += counts[k] * weights[k]
    return weights


def _remote(src, dst, send_sem, recv_sem, peer):
    copy = pltpu.make_async_remote_copy(
        src, dst, send_sem, recv_sem, device_id=(peer,), device_id_type=_MESH
    )
    copy.start()
    return copy


def _wait_recv(ref, sem) -> None:
    pltpu.make_async_copy(ref, ref, sem).wait_recv()


def _butterfly(src, res, w, recv, part, send_sem, recv_sem, partners):
    """src [m, w] -> res: the sum over every rank, one exchange per partner."""
    steps = len(partners)
    cols = pl.ds(0, w)
    sends = []
    for s, peer in enumerate(partners):
        dst = recv.at[s, :, cols]
        sends.append(_remote(src, dst, send_sem.at[s], recv_sem.at[s], peer))
        _wait_recv(dst, recv_sem.at[s])
        total = (src[...].astype(F32) + dst[...].astype(F32)).astype(BF16)
        if s + 1 < steps:
            part[s, :, cols] = total
            src = part.at[s, :, cols]
        else:
            res[...] = total.astype(res.dtype)
    for copy in sends:
        copy.wait_send()


def _tree_sum(parts: list):
    """Pairwise sum in index order, each level rounded to bf16: the
    butterfly's adds when parts[i] is rank i's partial."""
    while len(parts) > 1:
        parts = [
            (parts[i].astype(F32) + parts[i + 1].astype(F32)).astype(BF16)
            for i in range(0, len(parts), 2)
        ]
    return parts[0]


def _scatter_gather(src, res, w, recv, part, send_sem, recv_sem, me, n, ready):
    """src [m, w] -> res, n = 8: the pair form with the cross-chip round as a
    reduce-scatter and an all-gather over the same core of every chip. Core c
    of a chip owns half c; rank (chip j, core c) owns quarter j of half c.
    The chip sums go through the butterfly's adds, so the result is
    bit-identical to it."""
    chips = n // 2
    hw = w // 2
    q = hw // chips
    pair = lax.bitwise_xor(me, 1)
    core = lax.bitwise_and(me, 1)
    chip = lax.shift_right_logical(me, 1)
    same_core = [2 * j + core for j in range(chips)]
    mine = pl.ds(pl.multiple_of(core * hw, hw), hw)
    other = pl.ds(pl.multiple_of((1 - core) * hw, hw), hw)
    # The pair's half, then this core's half of the chip sum.
    got_pair = recv.at[0, :, pl.ds(0, hw)]
    ready(0)
    sends = [_remote(src.at[:, other], got_pair, send_sem.at[0], recv_sem.at[0], pair)]
    _wait_recv(got_pair, recv_sem.at[0])
    acc = part.at[0, :, pl.ds(0, hw)]
    acc[...] = (src[:, mine].astype(F32) + got_pair[...].astype(F32)).astype(BF16)
    # Slot j of recv[1] holds chip j's sum of the quarter this rank owns.
    slots = recv.at[1, :, pl.ds(0, hw)]
    mine_q = pl.ds(pl.multiple_of(chip * q, q), q)
    ready(1)
    for j, peer in enumerate(same_core):
        sends.append(
            _remote(
                acc.at[:, pl.ds(j * q, q)],
                slots.at[:, mine_q],
                send_sem.at[1 + j],
                recv_sem.at[1],
                peer,
            )
        )
    _wait_recv(slots, recv_sem.at[1])
    red = part.at[1, :, pl.ds(0, q)]
    red[...] = _tree_sum([slots[:, j * q : (j + 1) * q] for j in range(chips)])
    col = pl.ds(pl.multiple_of(core * hw + chip * q, q), q)
    for j, peer in enumerate(same_core):
        sends.append(
            _remote(
                red, res.at[:, col], send_sem.at[1 + chips + j], recv_sem.at[2], peer
            )
        )
    _wait_recv(res.at[:, mine], recv_sem.at[2])
    # The pair owns the other half: write ours straight into its res.
    last = 1 + 2 * chips
    sends.append(
        _remote(
            res.at[:, mine], res.at[:, mine], send_sem.at[last], recv_sem.at[3], pair
        )
    )
    _wait_recv(res.at[:, other], recv_sem.at[3])
    for copy in sends:
        copy.wait_send()


def _pair_cross_peers(me, n: int) -> list:
    """The same core on every other chip: the ranks the pair form's
    cross-chip exchange writes to (n = 4: one; n = 8: three, sent at once)."""
    return [lax.bitwise_xor(me, 2 * k) for k in range(1, n // 2)]


def _pair_exchange(src, res, w, recv, part, send_sem, recv_sem, me, n, ready):
    """src [m, w] -> res, n = 4 or 8: pair reduce-scatter, one exchange of
    this core's half of the pair's sum with the same core on every other
    chip, pair all-gather. Core c of a chip owns half c. The cross-chip sums
    take the butterfly's adds (n = 8: the X neighbour's, the other two
    chips' sum, then the two), so the result is bit-identical to it."""
    pair = lax.bitwise_xor(me, 1)
    cross = _pair_cross_peers(me, n)
    hw = w // 2
    half = pl.ds(0, hw)
    core = lax.bitwise_and(me, 1)
    mine = pl.ds(pl.multiple_of(core * hw, hw), hw)
    other = pl.ds(pl.multiple_of((1 - core) * hw, hw), hw)
    got_pair = recv.at[0, :, half]
    ready(0)
    sends = [_remote(src.at[:, other], got_pair, send_sem.at[0], recv_sem.at[0], pair)]
    _wait_recv(got_pair, recv_sem.at[0])
    acc = part.at[0, :, half]
    acc[...] = (src[:, mine].astype(F32) + got_pair[...].astype(F32)).astype(BF16)
    # Slot k - 1 (half-width column block k - 1 of recv[1:]) holds the half of
    # rank me ^ 2k, which writes it into the same slot here as this rank does
    # there (the relation is symmetric).
    slots = [recv.at[1 + k // 2, :, pl.ds((k % 2) * hw, hw)] for k in range(len(cross))]
    ready(1)
    for k, peer in enumerate(cross, start=1):
        sends.append(_remote(acc, slots[k - 1], send_sem.at[k], recv_sem.at[k], peer))
    for k in range(1, len(cross) + 1):
        _wait_recv(slots[k - 1], recv_sem.at[k])
    sums = [acc[...]] + [slot[...] for slot in slots]
    while len(sums) > 1:
        sums = [
            (sums[i].astype(F32) + sums[i + 1].astype(F32)).astype(BF16)
            for i in range(0, len(sums), 2)
        ]
    res[:, mine] = sums[0].astype(res.dtype)
    # The pair partner owns the other half: write ours straight into its res.
    last = len(cross) + 1
    sends.append(
        _remote(
            res.at[:, mine], res.at[:, mine], send_sem.at[last], recv_sem.at[last], pair
        )
    )
    _wait_recv(res.at[:, other], recv_sem.at[last])
    for copy in sends:
        copy.wait_send()


def _direct_exchange(src, res, w, slots, send_sem, recv_sem, me, n):
    """src [m, w] -> res, n = 4: one exchange with every peer (slot i holds
    rank i's partial), then the butterfly's adds: the two pair sums rounded to
    bf16, then their sum, so the result is bit-identical to it."""
    cols = pl.ds(0, w)
    sends = [
        _remote(
            src,
            slots.at[me, :, cols],
            send_sem.at[k - 1],
            recv_sem.at[0],
            lax.bitwise_xor(me, k),
        )
        for k in range(1, n)
    ]
    slots[me, :, cols] = src[...]
    # DMA semaphores count bytes: one wait the size of n - 1 slots covers the
    # peers' copies (slot me is written locally).
    _wait_recv(slots.at[pl.ds(0, n - 1), :, cols], recv_sem.at[0])
    pairs = [
        (slots[i, :, cols].astype(F32) + slots[i + 1, :, cols].astype(F32)).astype(BF16)
        for i in (0, 2)
    ]
    res[...] = (pairs[0].astype(F32) + pairs[1].astype(F32)).astype(res.dtype)
    for copy in sends:
        copy.wait_send()


def _kernel(
    live_ref,
    x_ref,
    out_ref,
    recv,
    part,
    send_sem,
    recv_sem,
    *extra,
    axis,
    n,
    lanes,
    folds,
    direct,
):
    m, h = x_ref.shape
    steps = n.bit_length() - 1
    me = lax.axis_index(axis)
    partners = [lax.bitwise_xor(me, 1 << s) for s in range(steps)]
    stage = extra[0] if folds else None
    slots = extra[-1] if direct else None
    barrier = pltpu.get_barrier_semaphore()

    def enter(w):
        """Signal the ranks a call of width w writes to, weighted by the round
        that first writes to them; returns each round's wait."""
        if direct and _direct(n, m, w):
            rounds = [[jnp.int32(d) for d in range(n)]]
        elif _scatter(n, m, w, lanes) or _pairs(n, m, w, lanes):
            rounds = [[me, lax.bitwise_xor(me, 1)], _pair_cross_peers(me, n)]
        else:
            rounds = [[me, *partners]]
        weights = barrier_weights([len(peers) for peers in rounds])
        for peers, weight in zip(rounds, weights):
            for d in peers:
                pl.semaphore_signal(
                    barrier, inc=weight, device_id=(d,), device_id_type=_MESH
                )
        return [len(peers) * weight for peers, weight in zip(rounds, weights)]

    def reduce(src, res, w, waits):
        def ready(k):
            """Wait for the signals of round k's peers; the later rounds'
            signals land meanwhile (`barrier_weights`)."""
            pl.semaphore_wait(barrier, waits[k])

        if direct and _direct(n, m, w):
            ready(0)
            _direct_exchange(src, res, w, slots, send_sem, recv_sem, me, n)
        elif _scatter(n, m, w, lanes):
            _scatter_gather(src, res, w, recv, part, send_sem, recv_sem, me, n, ready)
        elif _pairs(n, m, w, lanes):
            _pair_exchange(src, res, w, recv, part, send_sem, recv_sem, me, n, ready)
        else:
            ready(0)
            _butterfly(src, res, w, recv, part, send_sem, recv_sem, partners)

    def folded(b):
        # Row r's column block j (width w) travels as row j * b + r.
        w = h * b // m
        waits = enter(w)
        slab, res = stage.at[0, :, pl.ds(0, w)], stage.at[1, :, pl.ds(0, w)]
        for j in range(m // b):
            slab[j * b : (j + 1) * b, :] = x_ref[:b, j * w : (j + 1) * w]
        reduce(slab, res, w, waits)
        out_ref[...] = jnp.zeros(out_ref.shape, out_ref.dtype)
        for j in range(m // b):
            out_ref[:b, j * w : (j + 1) * w] = res[j * b : (j + 1) * b, :]

    live = live_ref[0]
    lo = None
    for b in folds:
        pick = live <= b if lo is None else (live > lo) & (live <= b)
        pl.when(pick)(functools.partial(folded, b))
        lo = b

    def full():
        reduce(x_ref, out_ref, h, enter(h))

    if lo is None:
        full()
    else:
        pl.when(live > lo)(full)


def all_reduce_call(
    axis: str, n: int, m: int, h: int, lanes: int, *, live_rows: bool = True
):
    """pallas_call(live int32 [1], x bf16 [m, h]) -> x summed over the n ranks
    of mesh axis `axis` on rows [0, bucket_rows(m, h, lanes, live)), 0 below;
    call under shard_map over that axis with `live` the same on every rank.
    Without `live_rows` it ignores `live` and reduces every row. Check
    `supported` first."""
    steps = n.bit_length() - 1
    tile = m * h * 2
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    scratch = [
        pltpu.VMEM((steps, m, h), BF16),
        pltpu.VMEM((max(steps - 1, 1), m, h), BF16),
        # the butterfly's steps, the pair form's (n = 8: pair, 3 peers, pair),
        # or the pair scatter-gather's sends (pair, 2 per chip, pair)
        pltpu.SemaphoreType.DMA((max(steps + 2, n + 2),)),
        pltpu.SemaphoreType.DMA((steps + 2,)),
    ]
    folds = fold_rows(m, h, lanes) if live_rows else ()
    if folds:
        # the folded slab and its sum
        scratch.append(pltpu.VMEM((2, m, h), BF16))
    widths = [w for w in (h, *(h * b // m for b in folds)) if _direct(n, m, w)]
    if widths:
        # one slot per rank for the direct form
        scratch.append(pltpu.VMEM((n, m, max(widths)), BF16))
    # in, out, the scratch buffers and two f32 temporaries
    tiles = 2 + steps + max(steps - 1, 1) + (2 if folds else 0) + 4
    tiles += n * max(widths, default=0) / h
    return pl.pallas_call(
        functools.partial(
            _kernel, axis=axis, n=n, lanes=lanes, folds=folds, direct=bool(widths)
        ),
        out_shape=jax.ShapeDtypeStruct((m, h), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[vmem],
            out_specs=vmem,
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=int(2 * tile * tiles),
            collective_id=COLLECTIVE_ID,
        ),
        name=f"butterfly_all_reduce-m_{m}-h_{h}-n_{n}",
    )


def selftest_inputs(n: int, m: int, h: int) -> np.ndarray:
    """[n, m, h] f32 partials of small integers, so every partial sum is exact
    in bf16 and the reduction is exact; they differ by rank, row and lane."""
    d = np.arange(n)[:, None, None]
    r = np.arange(m)[None, :, None]
    c = np.arange(h)[None, None, :]
    return (((d + 1) * 3 + r * 5 + c * 7) % 11 - 5).astype(np.float32)


def selftest_ok(x: np.ndarray, out, rows: int) -> bool:
    """One rank's check of an all-reduce of selftest_inputs that reduces
    rows [0, rows)."""
    want = x.sum(0)
    want[rows:] = 0
    return bool(np.array_equal(np.asarray(out, np.float32), want))
