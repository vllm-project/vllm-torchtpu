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
"""A vocab-parallel LM head that samples its token in the same call.

The decode step's LM head streams this rank's vocab shard ``w`` bf16 [v, k]
from HBM (kernels/collectives/lm_head_all_gather.py); sampling then needs the
whole [m, n * v] logits on every rank, one uniform per logit and a max over
the vocabulary. Gumbel-max sampling decomposes over the vocabulary: the token
of ``argmax(logits / T + G)`` over all columns is the best of every shard's own
``argmax``. So each rank folds its shard's logits into one (value, column)
pair per row while the weight streams, and the ranks exchange only those
pairs.

  barrier   as lm_head_all_gather: every rank signals every rank at entry and
            waits for n signals before its first remote copy.
  stream    tile t of w is multiplied by x exactly as lm_head_all_gather does
            (float32 accumulation over k, rounded to bf16), so a greedy row
            sees the same logits as the all-gathered path. A sampled row adds
            Gumbel noise ``-log(-log(u))`` to ``logit / T``; ``u`` comes from a
            counter-based hash of (seed, row, global column), so no uniforms
            are stored. A greedy row (T <= SAMPLING_EPS) takes the logit
            itself. Each tile's best (value, lowest column of that value) per
            row updates a running best; tiles go in column order, so a tie
            keeps the lowest column.
  exchange  each rank sends its [m] pairs to slot (its mesh index) of every
            rank's candidate buffer; every rank then takes the best value over
            the n slots, the lowest column among equal values, i.e. the
            first maximum over the whole vocabulary, as torch.argmax.

The columns are global vocab ids: the caller passes each mesh index's vocab
block (its TP rank), as lm_head_all_gather takes it.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import lm_head_all_gather as gather_kernel

BF16, F32, I32 = jnp.bfloat16, jnp.float32, jnp.int32
COLLECTIVE_ID = gather_kernel.COLLECTIVE_ID
MAX_ROWS = gather_kernel.MAX_ROWS
_MESH = pl.DeviceIdType.MESH
_NT = (((1,), (1,)), ((), ()))
_LANES = 128
_NBUF = gather_kernel._NBUF
_INT_MAX = np.iinfo(np.int32).max
# Rows at or below this temperature are greedy (top_k_top_p.SAMPLING_EPS).
SAMPLING_EPS = 1e-5
# lowbias32 (C. Wellons' hash-prospector): a 32-bit integer hash with low bias.
_H1 = 0x7FEB352D
_H2 = 0x846CA68B - (1 << 32)
_SEED_SALT = 0x2545F491


def supported(n: int, m: int, v: int, k: int) -> bool:
    """The geometries lm_head_all_gather takes (the stream is the same)."""
    return gather_kernel.supported(n, m, v, k)


def _shr(x, s):
    return lax.shift_right_logical(x, jnp.asarray(s, x.dtype))


def _hash(x):
    """lowbias32 on int32 lanes (wrapping multiplies, logical shifts)."""
    x = x ^ _shr(x, 16)
    x = x * jnp.asarray(_H1, I32)
    x = x ^ _shr(x, 15)
    x = x * jnp.asarray(_H2, I32)
    return x ^ _shr(x, 16)


def _gumbel(h):
    """Gumbel noise from 24 hash bits: u in (0, 1), strictly."""
    u = (_shr(h, 8).astype(F32) + 0.5) * (1.0 / (1 << 24))
    return -jnp.log(-jnp.log(u))


def _row_keys(seed, m):
    row = lax.broadcasted_iota(I32, (m, 1), 0)
    return _hash(_hash(seed ^ jnp.asarray(_SEED_SALT, I32)) + row)


def reference_noise(seed: int, m: int, cols: np.ndarray) -> np.ndarray:
    """The kernel's Gumbel noise [m, len(cols)] at global columns `cols`, in
    NumPy (for tests)."""

    def h(x):
        x = x.astype(np.uint32)
        x ^= x >> np.uint32(16)
        x *= np.uint32(_H1)
        x ^= x >> np.uint32(15)
        x *= np.uint32(_H2 & 0xFFFFFFFF)
        x ^= x >> np.uint32(16)
        return x

    with np.errstate(over="ignore"):
        s = h(np.array([seed ^ _SEED_SALT], np.int64) & 0xFFFFFFFF)
        rows = h(s + np.arange(m, dtype=np.uint32))[:, None]
        hh = h(h(np.asarray(cols, np.int64) & 0xFFFFFFFF)[None, :] ^ rows)
    u = ((hh >> np.uint32(8)).astype(np.float32) + np.float32(0.5)) * np.float32(
        1.0 / (1 << 24)
    )
    return -np.log(-np.log(u))


def _kernel(
    ranks_ref,
    seed_ref,
    x_hbm,
    w_hbm,
    t_ref,
    out_ref,
    x_v,
    wbuf,
    cand,
    wsem,
    lsem,
    send_sem,
    recv_sem,
    *,
    n,
    m,
    v,
    rows,
):
    me = ranks_ref[0]
    tiles = v // rows

    def weight_copy(t):
        return pltpu.make_async_copy(
            w_hbm.at[pl.ds(t * rows, rows), :], wbuf.at[t % _NBUF], wsem.at[t % _NBUF]
        )

    x_copy = pltpu.make_async_copy(x_hbm, x_v, lsem.at[0])
    x_copy.start()
    for t in range(min(_NBUF, tiles)):
        weight_copy(t).start()
    if n > 1:
        barrier = pltpu.get_barrier_semaphore()
        for d in range(n):
            pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)

    temps = t_ref[:, 0:1]
    greedy = temps <= SAMPLING_EPS
    inv_t = 1.0 / jnp.where(greedy, 1.0, temps)
    row_keys = _row_keys(seed_ref[0], m)
    first_col = ranks_ref[1 + me] * v
    lane = lax.broadcasted_iota(I32, (1, rows), 1)
    best_val = jnp.full((m, 1), -jnp.inf, F32)
    best_col = jnp.zeros((m, 1), I32)
    x_copy.wait()

    # Unrolled: ring slots are static.
    for t in range(tiles):
        weight_copy(t).wait()
        y = lax.dot_general(x_v[...], wbuf[t % _NBUF], _NT, preferred_element_type=F32)
        if t + _NBUF < tiles:
            weight_copy(t + _NBUF).start()
        logit = y.astype(BF16).astype(F32)
        col = first_col + t * rows + lane
        noise = _gumbel(_hash(_hash(col) ^ row_keys))
        val = jnp.where(greedy, logit, logit * inv_t + noise)
        tile_val = jnp.max(val, axis=1, keepdims=True)
        tile_col = jnp.min(
            jnp.where(val == tile_val, col, _INT_MAX), axis=1, keepdims=True
        )
        better = tile_val > best_val
        best_val = jnp.where(better, tile_val, best_val)
        best_col = jnp.where(better, tile_col, best_col)

    cand[me, 0] = jnp.broadcast_to(best_val, (m, _LANES))
    cand[me, 1] = jnp.broadcast_to(lax.bitcast_convert_type(best_col, F32), (m, _LANES))
    sends = []
    if n > 1:
        pl.semaphore_wait(barrier, n)
        for step in range(1, n):
            copy = pltpu.make_async_remote_copy(
                cand.at[me],
                cand.at[me],
                send_sem.at[step],
                recv_sem.at[me],
                device_id=(lax.rem(me + step, n),),
                device_id_type=_MESH,
            )
            copy.start()
            sends.append(copy)
        for step in range(1, n):
            sender = lax.rem(me + n - step, n)
            slot = cand.at[sender]
            pltpu.make_async_copy(slot, slot, recv_sem.at[sender]).wait_recv()

    top_val = cand[0, 0]
    for i in range(1, n):
        top_val = jnp.maximum(top_val, cand[i, 0])
    top_col = jnp.full((m, _LANES), _INT_MAX, I32)
    for i in range(n):
        col_i = lax.bitcast_convert_type(cand[i, 1], I32)
        top_col = jnp.minimum(
            top_col, jnp.where(cand[i, 0] == top_val, col_i, _INT_MAX)
        )
    out_ref[...] = top_col
    for copy in sends:
        copy.wait_send()


def kernel_name(n: int, m: int, v: int, k: int) -> str:
    return f"lm_head_sample-m_{m}-v_{v}-k_{k}-n_{n}"


@functools.cache
def lm_head_sample_call(n: int, m: int, v: int, k: int):
    """pallas_call(ranks int32 [1 + n], seed int32 [1], x bf16 [m, k], w bf16
    [v, k], temperatures f32 [m, 128] (lane 0 read)) -> int32 [m, 128], every
    lane the row's token id. ranks as lm_head_all_gather_call takes them; call
    under shard_map over the 1-D mesh of n ranks, every rank alike."""
    if not supported(n, m, v, k):
        raise ValueError(f"{kernel_name(n, m, v, k)}: unsupported geometry")
    rows = gather_kernel.tile_rows(v, k)
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    collective = {"collective_id": COLLECTIVE_ID} if n > 1 else {}
    return pl.pallas_call(
        functools.partial(_kernel, n=n, m=m, v=v, rows=rows),
        out_shape=jax.ShapeDtypeStruct((m, _LANES), I32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[hbm, hbm, vmem],
            out_specs=vmem,
            scratch_shapes=[
                pltpu.VMEM((m, k), BF16),
                pltpu.VMEM((_NBUF, rows, k), BF16),
                pltpu.VMEM((n, 2, m, _LANES), F32),
                pltpu.SemaphoreType.DMA((_NBUF,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((n,)),
                pltpu.SemaphoreType.DMA((n,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=_NBUF * rows * k * 2 + m * k * 2 + (8 << 20),
            # No has_side_effects: under torch_tpu's SPMD partitioner a
            # side-effecting custom call needs a sharding it does not get.
            **collective,
        ),
        name=kernel_name(n, m, v, k),
    )


def lm_head_sample(x, w, temperatures, seed, ranks, *, n: int):
    """Per-rank body (inside shard_map): one token id per row of x [m, k], int32
    [m, 1], sampled from softmax(x @ W.T / T) over the whole vocabulary W (the
    n ranks' shards w [v, k] in vocab-block order), or its first argmax for a
    row with T <= SAMPLING_EPS. temperatures f32 [m, 1]; seed int32 [1] picks
    the noise (pass a new one every call); ranks as `lm_head_sample_call`.
    Rows are zero-padded to whole bf16 row tiles, then sliced off."""
    m, k = x.shape
    v = w.shape[0]
    mp = -(-m // gather_kernel._SUBLANES) * gather_kernel._SUBLANES
    pad = ((0, mp - m), (0, 0))
    xp = x if mp == m else jnp.pad(x, pad)
    temps = temperatures.reshape(m, 1).astype(F32)
    temps = jnp.broadcast_to(temps if mp == m else jnp.pad(temps, pad), (mp, _LANES))
    w = pltpu.with_memory_space_constraint(w, pltpu.MemorySpace.HBM)
    out = lm_head_sample_call(n, mp, v, k)(
        ranks.reshape((1 + n,)).astype(I32),
        seed.reshape((1,)).astype(I32),
        xp,
        w,
        temps,
    )
    return out[:m, :1]
