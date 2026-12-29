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

Two variants move fewer bytes, with the same adds in the same order:
- Live rows: only the rows up to the call's live-row count go on the wire when
  it fits a bucket of m / 4 or m / 2 rows (`fold_rows`); they are refolded
  lane-dense to [m, h * b / m] first, and rows from the bucket on come out 0,
  the zero-tail contract of moe_tp_decode's all-reduce too.
- Pairs (n = 4 only, `PAIR_MIN_BYTES` and up): the chip pair exchanges halves
  (a reduce-scatter), each core trades its half of the pair's sum with the
  other chip, and the pair exchanges the reduced halves back. The cross-chip
  step carries half the bytes for one more die-to-die step.

The barrier semaphore gets one signal from each partner and from this rank at
entry, and is waited for all of them before the first remote copy, so every
partner's receive buffers are live. A partner can only signal its next call's
entry after it received this rank's data of the current one, which this rank
sends after its own wait, so signals never cross calls. The same holds against
the other kernels on collective id 0 in one program (the barrier semaphore is
the id's): the result depends on every rank, so once a rank has it, every rank
has passed this call's barrier. Every copy is waited before exit, so every
semaphore ends at 0.
"""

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
# Measured on tpu7x, 4 ranks over 2 chips (chained calls, us): the pair form
# 8.3-8.5 vs 9.4-10.5 at 256 KiB, 6.5-6.6 vs 6.9-7.1 at 128 KiB (inside the
# run-to-run spread), behind at 64 KiB.
PAIR_MIN_BYTES = 256 * 1024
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


def _pairs(n: int, m: int, w: int, lanes: int) -> bool:
    return n == 4 and m * w * 2 >= PAIR_MIN_BYTES and (w // 2) % lanes == 0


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


def _pair_exchange(src, res, w, recv, part, send_sem, recv_sem, me, partners):
    """src [m, w] -> res, n = 4: pair reduce-scatter, cross-chip exchange of
    this core's half, pair all-gather. Core c of a chip owns half c; each add
    is the butterfly's, so the result is bit-identical to it."""
    pair, cross = partners
    hw = w // 2
    core = lax.bitwise_and(me, 1)
    mine = pl.ds(pl.multiple_of(core * hw, hw), hw)
    other = pl.ds(pl.multiple_of((1 - core) * hw, hw), hw)
    got_pair = recv.at[0, :, pl.ds(0, hw)]
    got_cross = recv.at[1, :, pl.ds(0, hw)]
    pair_sum = part.at[0, :, pl.ds(0, hw)]
    sends = [_remote(src.at[:, other], got_pair, send_sem.at[0], recv_sem.at[0], pair)]
    _wait_recv(got_pair, recv_sem.at[0])
    pair_sum[...] = (src[:, mine].astype(F32) + got_pair[...].astype(F32)).astype(BF16)
    sends.append(_remote(pair_sum, got_cross, send_sem.at[1], recv_sem.at[1], cross))
    _wait_recv(got_cross, recv_sem.at[1])
    res[:, mine] = (pair_sum[...].astype(F32) + got_cross[...].astype(F32)).astype(
        res.dtype
    )
    # The pair partner owns the other half: write ours straight into its res.
    sends.append(
        _remote(res.at[:, mine], res.at[:, mine], send_sem.at[2], recv_sem.at[2], pair)
    )
    _wait_recv(res.at[:, other], recv_sem.at[2])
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
    *stage,
    axis,
    n,
    lanes,
    folds,
):
    m, h = x_ref.shape
    steps = n.bit_length() - 1
    me = lax.axis_index(axis)
    partners = [lax.bitwise_xor(me, 1 << s) for s in range(steps)]
    barrier = pltpu.get_barrier_semaphore()
    for d in (me, *partners):
        pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)

    def reduce(src, res, w):
        pl.semaphore_wait(barrier, steps + 1)
        if _pairs(n, m, w, lanes):
            _pair_exchange(src, res, w, recv, part, send_sem, recv_sem, me, partners)
        else:
            _butterfly(src, res, w, recv, part, send_sem, recv_sem, partners)

    def folded(b):
        # Row r's column block j (width w) travels as row j * b + r.
        w = h * b // m
        slab, res = stage[0].at[0, :, pl.ds(0, w)], stage[0].at[1, :, pl.ds(0, w)]
        for j in range(m // b):
            slab[j * b : (j + 1) * b, :] = x_ref[:b, j * w : (j + 1) * w]
        reduce(slab, res, w)
        out_ref[...] = jnp.zeros(out_ref.shape, out_ref.dtype)
        for j in range(m // b):
            out_ref[:b, j * w : (j + 1) * w] = res[j * b : (j + 1) * b, :]

    live = live_ref[0]
    lo = None
    for b in folds:
        pick = live <= b if lo is None else (live > lo) & (live <= b)
        pl.when(pick)(functools.partial(folded, b))
        lo = b
    full = functools.partial(reduce, x_ref, out_ref, h)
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
        pltpu.SemaphoreType.DMA((steps + 1,)),
        pltpu.SemaphoreType.DMA((steps + 1,)),
    ]
    folds = fold_rows(m, h, lanes) if live_rows else ()
    if folds:
        # the folded slab and its sum
        scratch.append(pltpu.VMEM((2, m, h), BF16))
    # in, out, the scratch buffers and two f32 temporaries
    tiles = 2 + steps + max(steps - 1, 1) + (2 if folds else 0) + 4
    return pl.pallas_call(
        functools.partial(_kernel, axis=axis, n=n, lanes=lanes, folds=folds),
        out_shape=jax.ShapeDtypeStruct((m, h), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[vmem],
            out_specs=vmem,
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=2 * tile * tiles,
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
