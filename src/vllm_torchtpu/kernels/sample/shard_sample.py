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
"""One TP rank's LM head shard and its Gumbel-max / greedy picks, in one kernel.

Each rank streams its LM head shard ``w [v, k]`` through a ring of VMEM slots
and, per row of ``x [m, k]``, keeps the best ``bf16(x @ w_tile^T) / T + G`` and
the best plain logit, each with its global vocab id (ties go to the lowest id).
``G`` is a standard Gumbel variate of ``counter_uniform_at(counter, row *
v_total + id)`` (``layers/adapter/sample/counter_uniform.py``), so the noise of
a (row, token) pair does not depend on which rank holds the token: the
all-gathered per-rank picks reduced by max value are an exact Gumbel-max draw
from ``softmax(logits / T)`` over the whole vocabulary, and the reduced greedy
pairs are the full-vocab argmax. The logits never leave VMEM.

The result is ``int32 [4, m]``, one column per row: ``[f32 bits of the best
noisy value, its id, f32 bits of the max logit, its id]``. ``reference`` is
the same math in plain XLA ops, noise bit-for-bit.

Numerics: the logits round to bf16 after an f32 accumulation, as XLA's bf16
matmul output does; the noisy value is ``logit * (1 / T)`` in f32 (one
reciprocal per row), rows with ``T <= SAMPLING_EPS`` use ``T = 1``.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# counter_uniform.py's constants (int32 views of the MurmurHash3 words).
_FMIX_C1 = -2048144789
_FMIX_C2 = -1028477387
_GOLDEN = -1640531527
_KEY2_SALT = 0x5BD1E995
# top_k_top_p.SAMPLING_EPS: rows at or below it are greedy and sample at T = 1.
SAMPLING_EPS = 1e-5
_F32 = jnp.finfo(jnp.float32)

ROW_BUCKETS = (8, 16, 32)
# Rows per streamed tile and ring depth: the best of 256/512/1024/2048 rows and
# 2/3/4 slots measured at m = 8/16/32, v = 16384, k = 2688 on tpu7x, the only
# workload tuned so far (a per-workload table once there is a second one).
TILE_V = 1024
NUM_BUFFERS = 3
OUT_WIDTH = 4
_LANES = 128
# VMEM for the ring and x; vmem_limit_bytes adds _VMEM_HEADROOM for the rest.
_VMEM_BUDGET = 40 << 20
_VMEM_HEADROOM = 8 << 20


def fmix32(x: jax.Array) -> jax.Array:
    """MurmurHash3's 32-bit finalizer on int32 (wrapping multiply)."""
    x = x ^ lax.shift_right_logical(x, 16)
    x = x * jnp.int32(_FMIX_C1)
    x = x ^ lax.shift_right_logical(x, 13)
    x = x * jnp.int32(_FMIX_C2)
    return x ^ lax.shift_right_logical(x, 16)


def counter_keys(counter: jax.Array) -> tuple[jax.Array, jax.Array]:
    return fmix32(counter * jnp.int32(_GOLDEN)), fmix32(counter ^ _KEY2_SALT)


def gumbel_at(idx: jax.Array, k1: jax.Array, k2: jax.Array) -> jax.Array:
    """Gumbel noise of ``counter_uniform_at(counter, idx)``, keys of the counter."""
    h = fmix32(fmix32(idx ^ k1) + k2)
    u = lax.shift_right_logical(h, 8).astype(jnp.float32) * (1.0 / 16777216.0)
    u = jnp.clip(u, _F32.tiny, 1.0 - _F32.eps)
    return -jnp.log(-jnp.log(u))


def _inv_temperature(t: jax.Array) -> jax.Array:
    return 1.0 / jnp.where(t <= SAMPLING_EPS, 1.0, t)


def _vmem_bytes(m: int, k: int, tile_v: int, num_buffers: int) -> int:
    return (num_buffers * tile_v + m) * k * 2


def supported(
    m: int, v: int, k: int, *, tile_v: int = TILE_V, num_buffers: int = NUM_BUFFERS
) -> bool:
    """Shapes the kernel takes: a row bucket, whole vocab tiles, whole lane
    tiles, and a bf16 ring that fits the VMEM budget."""
    return (
        m in ROW_BUCKETS
        and tile_v % _LANES == 0
        and v % tile_v == 0
        and v >= tile_v
        and k % _LANES == 0
        and _vmem_bytes(m, k, tile_v, min(num_buffers, v // tile_v)) <= _VMEM_BUDGET
    )


def _kernel(
    counter_ref,
    vocab_start_ref,
    num_padding_ref,
    temps_hbm,
    x_hbm,
    w_hbm,
    out_ref,
    buf,
    x_ref,
    temps_ref,
    sem,
    in_sem,
    *,
    v_total,
    tile_v,
):
    m = x_ref.shape[0]
    nb = buf.shape[0]
    num_tiles = w_hbm.shape[0] // tile_v
    vocab_start = vocab_start_ref[0]
    limit = num_tiles * tile_v - num_padding_ref[0]
    k1, k2 = counter_keys(counter_ref[0])

    def copy(t, slot):
        src = w_hbm.at[pl.ds(pl.multiple_of(t * tile_v, tile_v), tile_v)]
        return pltpu.make_async_copy(src, buf.at[slot], sem.at[slot])

    # Every operand is copied in here, the weight ring primed right behind the
    # two small copies, so no XLA copy runs before the call.
    x_copy = pltpu.make_async_copy(x_hbm, x_ref, in_sem.at[0])
    temps_copy = pltpu.make_async_copy(temps_hbm, temps_ref, in_sem.at[1])
    x_copy.start()
    temps_copy.start()
    for s in range(nb):
        copy(s, s).start()

    temps_copy.wait()
    shape = (m, _LANES)
    rows = lax.broadcasted_iota(jnp.int32, shape, 0)
    lanes = lax.broadcasted_iota(jnp.int32, shape, 1)
    temps = jnp.zeros(shape, jnp.float32)
    for r in range(m):
        temps = jnp.where(rows == r, temps_ref[r], temps)
    inv_t = _inv_temperature(temps)
    # counter_uniform index of (row, local column 0) in each lane.
    noise_base = rows * v_total + vocab_start + lanes

    def tile(t, slot, acc):
        copy(t, slot).wait()
        logits = lax.dot_general(
            x_ref[...],
            buf[slot],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        logits = logits.astype(jnp.bfloat16).astype(jnp.float32)
        best, best_id, top, top_id = acc
        for j in range(tile_v // _LANES):
            c0 = t * tile_v + j * _LANES
            cols = lanes + c0
            logit = jnp.where(
                cols < limit, logits[:, j * _LANES : (j + 1) * _LANES], -jnp.inf
            )
            # Strict > keeps the lowest column of a tie: columns grow per lane.
            noisy = logit * inv_t + gumbel_at(noise_base + c0, k1, k2)
            better = noisy > best
            best = jnp.where(better, noisy, best)
            best_id = jnp.where(better, cols, best_id)
            higher = logit > top
            top = jnp.where(higher, logit, top)
            top_id = jnp.where(higher, cols, top_id)
        return best, best_id, top, top_id

    def refill_step(t, acc):
        slot = t % nb
        acc = tile(t, slot, acc)
        copy(t + nb, slot).start()
        return acc

    def last_step(t, acc):
        return tile(t, t % nb, acc)

    x_copy.wait()
    neg = jnp.full(shape, -jnp.inf, jnp.float32)
    zero = jnp.zeros(shape, jnp.int32)
    acc = (neg, zero, neg, zero)
    # Separate loops instead of a guarded refill: a DMA start under pl.when in
    # a loop is issued predicated on every iteration.
    acc = lax.fori_loop(0, num_tiles - nb, refill_step, acc)
    acc = lax.fori_loop(num_tiles - nb, num_tiles, last_step, acc)
    best, best_id, top, top_id = acc

    def pick(value, ids):
        row_max = jnp.max(value, axis=1, keepdims=True)
        winner = jnp.where(value == row_max, ids, jnp.iinfo(jnp.int32).max)
        return row_max, jnp.min(winner, axis=1, keepdims=True) + vocab_start

    best, best_id = pick(best, best_id)
    top, top_id = pick(top, top_id)
    packed = jnp.where(
        lanes == 0,
        pltpu.bitcast(best, jnp.int32),
        jnp.where(
            lanes == 1,
            best_id,
            jnp.where(lanes == 2, pltpu.bitcast(top, jnp.int32), top_id),
        ),
    )
    # Rows on lanes: the [4, m] result needs no relayout copy after the call.
    out_ref[...] = jnp.transpose(packed)[:OUT_WIDTH, :]


@functools.partial(jax.jit, static_argnames=("v_total", "tile_v", "num_buffers"))
def shard_sample(
    x,
    w,
    temperatures,
    counter,
    vocab_start,
    num_padding,
    *,
    v_total,
    tile_v=TILE_V,
    num_buffers=NUM_BUFFERS,
):
    """Per-row Gumbel-max and greedy picks over this rank's LM head shard.

    Args:
      x: [m, k] bf16 hidden states (m a ROW_BUCKETS entry).
      w: [v, k] this rank's bf16 LM head shard, left in HBM and streamed
        tile_v rows at a time.
      temperatures: [m] f32 (rows <= SAMPLING_EPS sample at T = 1).
      counter: [1] int32 counter of the draw (counter_uniform).
      vocab_start: [1] int32 global id of the shard's column 0.
      num_padding: [1] int32 trailing columns of the shard that are padding.
      v_total: noise row stride (the padded full vocabulary).

    Returns:
      int32 [4, m]: per row (column), bits of max(logit / T + G), its global
      id, bits of max(logit), its global id.
    """
    m = x.shape[0]
    v, k = w.shape
    if (
        not supported(m, v, k, tile_v=tile_v, num_buffers=num_buffers)
        or x.shape[1] != k
        or x.dtype != jnp.bfloat16
        or w.dtype != jnp.bfloat16
    ):
        raise ValueError(f"shard_sample does not take x {x.shape}, w {w.shape}")
    nb = min(num_buffers, v // tile_v)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        functools.partial(_kernel, v_total=v_total, tile_v=tile_v),
        out_shape=jax.ShapeDtypeStruct((OUT_WIDTH, m), jnp.int32),
        in_specs=[smem, smem, smem, hbm, hbm, hbm],
        out_specs=vmem,
        scratch_shapes=[
            pltpu.VMEM((nb, tile_v, k), w.dtype),
            pltpu.VMEM((m, k), x.dtype),
            pltpu.SMEM((m,), jnp.float32),
            pltpu.SemaphoreType.DMA((nb,)),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=_vmem_bytes(m, k, tile_v, nb) + _VMEM_HEADROOM
        ),
        name=f"shard_sample-m_{m}-v_{v}-k_{k}-tv_{tile_v}-nb_{nb}",
    )(
        counter,
        vocab_start,
        num_padding,
        # Pinned to HBM: XLA would otherwise prefetch them into VMEM with copies
        # serialized before the call; the kernel's own copies overlap the ring.
        pltpu.with_memory_space_constraint(temperatures, pltpu.HBM),
        pltpu.with_memory_space_constraint(x, pltpu.HBM),
        w,
    )


def sample_shard(
    hidden_states: jax.Array,
    weight: jax.Array,
    temperatures: jax.Array,
    counter: jax.Array,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    *,
    v_total: int,
) -> jax.Array:
    """``shard_sample`` on the operands as the sampler holds them, for
    ``torch.tpu.pallas.jax_op``: temperatures [m] or [m, 1] f32, and counter,
    vocab_start and num_padding int32 scalars ([] or [1]). The reshapes are
    bitcasts. Returns int32 [4, m] (see ``shard_sample``)."""
    return shard_sample(
        hidden_states,
        weight,
        temperatures.reshape(-1).astype(jnp.float32),
        counter.reshape(1).astype(jnp.int32),
        vocab_start.reshape(1).astype(jnp.int32),
        num_padding.reshape(1).astype(jnp.int32),
        v_total=v_total,
    )


def reference(x, w, temperatures, counter, vocab_start, num_padding, *, v_total):
    """``shard_sample`` in plain XLA ops (same noise bits, same tie rule)."""
    m = x.shape[0]
    v = w.shape[0]
    logits = lax.dot_general(
        x, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )
    # Explicit: XLA may fold a bf16 dot followed by a convert into an f32 dot.
    logits = lax.reduce_precision(logits, exponent_bits=8, mantissa_bits=7)
    cols = lax.broadcasted_iota(jnp.int32, (m, v), 1)
    logits = jnp.where(cols < v - num_padding[0], logits, -jnp.inf)
    k1, k2 = counter_keys(counter[0])
    rows = lax.broadcasted_iota(jnp.int32, (m, v), 0)
    noise = gumbel_at(rows * v_total + vocab_start[0] + cols, k1, k2)
    inv_t = _inv_temperature(temperatures.astype(jnp.float32))[:, None]
    noisy = logits * inv_t + noise
    best_id = jnp.argmax(noisy, axis=1).astype(jnp.int32)
    top_id = jnp.argmax(logits, axis=1).astype(jnp.int32)
    best = jnp.max(noisy, axis=1)
    top = jnp.max(logits, axis=1)
    return jnp.stack(
        [
            lax.bitcast_convert_type(best, jnp.int32),
            best_id + vocab_start[0],
            lax.bitcast_convert_type(top, jnp.int32),
            top_id + vocab_start[0],
        ],
        axis=0,
    )
