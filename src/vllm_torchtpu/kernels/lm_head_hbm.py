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
"""LM-head logits at decode row counts, weight streamed from HBM (TPU_LM_HEAD_HBM).

The vocab-parallel LM head is `x [m, k] bf16 @ w [n, k]^T bf16 -> [m, n] bf16` with the
weight N-major, row-major `[vocab/tp, hidden]` (vLLM's `F.linear`; GLM-5.2 TP16:
n = 9680, k = 6144, 119 MB per rank). XLA's dot streams that layout at about 2.6 TB/s
on tpu7x (44-47 us per call at m = 4..64), and torch_tpu/XLA will not keep the weight
K-major. This kernel takes the weight as an HBM operand -- constrained to HBM with
`pltpu.with_memory_space_constraint` -- and walks it through a
3-slot VMEM ring of contiguous row tiles `w[s:s+t, :]` in one grid step, computing each
tile as it lands with one dot that contracts k on both operands (the weight tile is the
MXU's transposed right-hand side; Mosaic absorbs the transpose into the push).

Measured on tpu7x, one TensorCore, jax 0.11.2 (chained calls with a dot between
them): this kernel 35.7-37.6 us at m <= 16 and 40.0-41.6 at m = 64, vs XLA's dot
43.8-48.1 in the same jobs. The dots bind, not HBM: the weight push alone (DMA
removed) runs 35.8-37.2 us, the DMA ring alone 33.1-34.9. Row tiles of 512 are the
measured best: 256-row tiles serialize the DMA with the dot (66-70 us), 640/768/1280
rows lose 4-10 us, and a 2-slot ring loses 8 us.

Numerics: one dot per tile over the full k, f32 accumulation, cast once to bf16. Not
bit-identical to XLA's dot: about 1-2 in 10^4 logits differ, by 1-4 bf16 ulp of
max(|logit|, 2^-6) (no k-chunking or summation order tried reproduces XLA's bits); the
error against the f64 product matches XLA's. Draft-token use is lossless for the
target distribution; the target sampler's use needs an accuracy check.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

MAX_M = 112
MAX_M_LOCAL_ARGMAX = 112
MAX_M_VERIFY_STATS = 128
TILE = 512
NBUF = 3
MAX_K = 8192  # ring = NBUF x TILE x k x 2 B <= 24 MiB
SUBLANE_BF16 = 16
LANE = 128
VMEM_LIMIT = 32 * 1024 * 1024  # default config: ring 18.9 MB + x / out blocks <= 4.1 MB
VMEM_LIMIT_MAX = 56 * 1024 * 1024

# Timing-only and fault-injection variants for the kernel's own tests and benchmark.
_VARIANTS = (
    None,
    "dma_only",
    "compute_only",
    "drop_tail",
    "off",
    "stale",
    "xrow",
    "kdrop",
)


def vmem_need(
    m: int, k: int, n: int, t: int = TILE, nbuf: int = NBUF, item: int = 2
) -> int:
    """Scoped VMEM bytes of one call: the ring plus the double-buffered x and out
    blocks."""
    t = min(t, n)
    return nbuf * t * k * item + 2 * m * k * item + 2 * m * n * item


def supports(m: int, x: jax.Array, w: jax.Array) -> bool:
    """Decode row counts (m <= MAX_M), bf16 operands, k a lane multiple <= MAX_K,
    n a bf16 sublane-tile multiple, and the default config's VMEM within the cap (a
    very wide vocab shard keeps XLA's dot instead of failing to compile)."""
    return (
        1 <= m <= MAX_M
        and x.ndim == 2
        and w.ndim == 2
        and x.shape[0] == m
        and x.dtype == jnp.bfloat16
        and w.dtype == jnp.bfloat16
        and x.shape[1] == w.shape[1]
        and w.shape[1] % LANE == 0
        and w.shape[1] <= MAX_K
        and w.shape[0] % SUBLANE_BF16 == 0
        and vmem_need(m, w.shape[1], w.shape[0]) + (4 << 20) <= VMEM_LIMIT_MAX
    )


def tiles_of(n: int, t: int) -> tuple[tuple[int, int], ...]:
    """(first row, rows) of each tile: full tiles of t, then the n % t tail."""
    out = [(j * t, t) for j in range(n // t)]
    if n % t:
        out.append(((n // t) * t, n % t))
    return tuple(out)


def _kernel(x_ref, w_hbm, o_ref, wbuf, sem, *, tiles, nbuf, variant):
    n_tiles = len(tiles)
    last = n_tiles - 1

    def copy(j):
        s, r = tiles[j]
        if variant == "off" and j == 0:
            # fault: the first tile is fetched 16 rows late (its first 16 rows dropped,
            # its last 16 slot rows never written)
            s, r = s + SUBLANE_BF16, r - SUBLANE_BF16
        return pltpu.make_async_copy(
            w_hbm.at[pl.ds(s, r), :],
            wbuf.at[j % nbuf, pl.ds(0, r), :],
            sem.at[j % nbuf],
        )

    compute_only = variant == "compute_only"
    for j in range(min(nbuf, n_tiles)):
        copy(j).start()
    if (
        compute_only
    ):  # timing only: fetch the first slots once, compute every tile from them
        for j in range(min(nbuf, n_tiles)):
            copy(j).wait()

    m, k = x_ref.shape
    dn = (((1,), (1,)), ((), ()))
    for j in range(n_tiles):
        s, r = tiles[j]
        if not compute_only:
            copy(j).wait()
        slot = (j + 1) % nbuf if variant == "stale" else j % nbuf
        if (
            variant == "dma_only"
        ):  # timing only: no dot; keep a live sink on the last tile
            if j == last:
                rows = min(r, m)
                o_ref[0:rows, 0:LANE] = wbuf[slot, 0:rows, 0:LANE].astype(o_ref.dtype)
        else:
            # x is re-read from its VMEM block for every tile (holding the [m, k] value
            # live across the unrolled loop measured +2.3 us at m = 4, probe 03).
            xx = x_ref[...]
            if variant == "xrow" and m > 1:  # fault: rows of x rotated by one
                xx = jnp.concatenate([xx[1:], xx[:1]], axis=0)
            w = wbuf[slot, 0:r, :]
            if variant == "kdrop":  # fault: the last lane-tile of k is not contracted
                xx, w = xx[:, : k - LANE], w[:, : k - LANE]
            y = jax.lax.dot_general(xx, w, dn, preferred_element_type=jnp.float32)
            if not (variant == "drop_tail" and j == last):
                o_ref[:, s : s + r] = y.astype(o_ref.dtype)
        if not compute_only and j + nbuf < n_tiles:
            copy(j + nbuf).start()


@functools.cache
def _build(m: int, k: int, n: int, dtype, t: int, nbuf: int, variant=None):
    if variant not in _VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    t = min(t, n)
    if t % SUBLANE_BF16 or n % SUBLANE_BF16:
        raise ValueError(f"tile {t} / rows {n} must be multiples of {SUBLANE_BF16}")
    tiles = tiles_of(n, t)
    nbuf = max(1, min(nbuf, len(tiles)))
    # a non-default config may need more than the default scoped limit (t=1024 x 3
    # slots: 37.7 MB), never more than 56 MiB
    need = vmem_need(m, k, n, t, nbuf, jnp.dtype(dtype).itemsize)
    vmem_limit = max(VMEM_LIMIT, need + (4 << 20))
    if vmem_limit > VMEM_LIMIT_MAX:
        raise ValueError(f"config t={t} nbuf={nbuf} needs {need} B of VMEM")
    kern = functools.partial(_kernel, tiles=tiles, nbuf=nbuf, variant=variant)
    return pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((m, n), dtype),
        grid=(1,),
        in_specs=[
            pl.BlockSpec((m, k), lambda g: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=pl.BlockSpec((m, n), lambda g: (0, 0)),
        scratch_shapes=[
            pltpu.VMEM((nbuf, t, k), dtype),
            pltpu.SemaphoreType.DMA((nbuf,)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=vmem_limit
        ),
        name=(
            f"lm_head_hbm_t{t}_b{nbuf}{'_' + variant if variant else ''}_m{m}_k{k}_n{n}"
        ),
    )


@functools.partial(jax.jit, static_argnums=0)
def _call_hbm_pinned(call, x, w):
    # The constraint sets the operand aval's memory space, which pallas_call lowers
    # to the custom call's `input_memory_space_colors` (HBM = 0); without it XLA may
    # stage the operand into VMEM first. It only binds a pallas_call input and cannot
    # run eagerly, hence the jit around both.
    return call(x, pltpu.with_memory_space_constraint(w, pltpu.HBM))


def lm_head_hbm(
    x: jax.Array,
    w: jax.Array,
    *,
    config: tuple[int, int] | None = None,
    _variant: str | None = None,
) -> jax.Array:
    """x [m <= MAX_M, k] bf16, w [n, k] bf16 -> x @ w.T [m, n] bf16, weight read from
    HBM. `config` = (tile rows, ring depth). `_variant`: tests and benchmarks only."""
    m, k = x.shape
    n = w.shape[0]
    t, nbuf = config or (TILE, NBUF)
    return _call_hbm_pinned(_build(m, k, n, x.dtype, t, nbuf, _variant), x, w)


def lm_head_logits(x: jax.Array, w: jax.Array) -> jax.Array:
    """`F.linear(x, w)` for a bias-free bf16 LM head: the HBM-streaming kernel at decode
    row counts, XLA's dot otherwise (unchanged arithmetic)."""
    if supports(x.shape[0], x, w):
        return lm_head_hbm(x, w)
    return jax.lax.dot_general(x, w, (((1,), (1,)), ((), ())))


def lm_head_adapter_logits(x: jax.Array, w: jax.Array) -> jax.Array:
    if x.shape[0] > 64 and (x.shape[0] % 4 != 0):
        return jax.lax.dot_general(x, w, (((1,), (1,)), ((), ())))
    return lm_head_logits(x, w)


def _pad_rows_f32(m: int) -> int:
    return max(8, ((m + 7) // 8) * 8)


def vmem_need_local_argmax(
    m_pad: int, k: int, n: int, t: int = TILE, nbuf: int = NBUF, item: int = 2
) -> int:
    t = min(t, n)
    return nbuf * t * k * item + 2 * m_pad * k * item + 2 * m_pad * LANE * 8


def supports_local_argmax(m: int, x: jax.Array, w: jax.Array) -> bool:
    """Whether `lm_head_hbm_local_argmax` supports `(x [m, k], w [n, k])`."""
    if not (
        1 <= m <= MAX_M_LOCAL_ARGMAX
        and x.ndim == 2
        and w.ndim == 2
        and x.shape[0] == m
        and x.dtype == jnp.bfloat16
        and w.dtype == jnp.bfloat16
        and x.shape[1] == w.shape[1]
        and w.shape[1] % LANE == 0
        and w.shape[1] <= MAX_K
        and w.shape[0] >= TILE
        and w.shape[0] % SUBLANE_BF16 == 0
    ):
        return False
    m_pad = _pad_rows_f32(m)
    return (
        vmem_need_local_argmax(m_pad, w.shape[1], w.shape[0]) + (4 << 20)
        <= VMEM_LIMIT_MAX
    )


def _full_tiles_of(n: int, t: int) -> tuple[tuple[int, int], ...]:
    """Full tiles of `t` rows covering `[0, n)`, shifting the tail back so every
    tile has exact width `t` (no ragged tail tile to pad)."""
    out = [(j * t, t) for j in range(n // t)]
    if n % t:
        out.append((n - t, t))
    return tuple(out)


def _kernel_local_argmax(
    x_ref, w_hbm, num_org_ref, val_ref, idx_ref, wbuf, sem, *, tiles, nbuf
):
    n_tiles = len(tiles)

    def copy(j):
        s, r = tiles[j]
        return pltpu.make_async_copy(
            w_hbm.at[pl.ds(s, r), :],
            wbuf.at[j % nbuf, pl.ds(0, r), :],
            sem.at[j % nbuf],
        )

    for j in range(min(nbuf, n_tiles)):
        copy(j).start()

    m_pad, k = x_ref.shape
    valid_limit = num_org_ref[0]
    dn = (((1,), (1,)), ((), ()))
    best_val = jnp.full((m_pad, LANE), -jnp.inf, dtype=jnp.float32)
    best_idx = jnp.zeros((m_pad, LANE), dtype=jnp.int32)
    lane_iota = jax.lax.broadcasted_iota(jnp.int32, (m_pad, LANE), 1)
    valid_vec = jnp.full((m_pad, LANE), valid_limit, dtype=jnp.int32)

    for j in range(n_tiles):
        s, r = tiles[j]
        copy(j).wait()
        slot = j % nbuf
        xx = x_ref[...]
        w = wbuf[slot, 0:r, :]
        y = jax.lax.dot_general(xx, w, dn, preferred_element_type=jnp.float32)
        # Match `lm_head_hbm` bf16 rounding exactly before argmax.
        y = y.astype(jnp.bfloat16).astype(jnp.float32)
        for c in range(0, r, LANE):
            col_ids = jnp.int32(s + c) + lane_iota
            y_chunk = y[:, c : c + LANE]
            y_chunk = jnp.where(col_ids < valid_vec, y_chunk, -jnp.inf)
            better = y_chunk > best_val
            best_val = jnp.where(better, y_chunk, best_val)
            best_idx = jnp.where(better, col_ids, best_idx)
        if j + nbuf < n_tiles:
            copy(j + nbuf).start()

    val_ref[...] = best_val
    idx_ref[...] = best_idx


@functools.cache
def _build_local_argmax(m_pad: int, k: int, n: int, dtype, t: int, nbuf: int):
    if t % LANE or n < t or n % SUBLANE_BF16:
        raise ValueError(
            f"tile {t} must be a multiple of {LANE} and n={n} >= {t} a multiple "
            f"of {SUBLANE_BF16}"
        )
    tiles = _full_tiles_of(n, t)
    nbuf = max(1, min(nbuf, len(tiles)))
    need = vmem_need_local_argmax(m_pad, k, n, t, nbuf, jnp.dtype(dtype).itemsize)
    vmem_limit = max(VMEM_LIMIT, need + (4 << 20))
    if vmem_limit > VMEM_LIMIT_MAX:
        raise ValueError(f"config t={t} nbuf={nbuf} needs {need} B of VMEM")
    kern = functools.partial(_kernel_local_argmax, tiles=tiles, nbuf=nbuf)
    return pl.pallas_call(
        kern,
        out_shape=(
            jax.ShapeDtypeStruct((m_pad, LANE), jnp.float32),
            jax.ShapeDtypeStruct((m_pad, LANE), jnp.int32),
        ),
        grid=(1,),
        in_specs=[
            pl.BlockSpec((m_pad, k), lambda g: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=(
            pl.BlockSpec((m_pad, LANE), lambda g: (0, 0)),
            pl.BlockSpec((m_pad, LANE), lambda g: (0, 0)),
        ),
        scratch_shapes=[
            pltpu.VMEM((nbuf, t, k), dtype),
            pltpu.SemaphoreType.DMA((nbuf,)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=vmem_limit
        ),
        name=f"lm_head_hbm_argmax_t{t}_b{nbuf}_m{m_pad}_k{k}_n{n}",
    )


@functools.partial(jax.jit, static_argnums=0)
def _call_local_argmax_hbm_pinned(call, x, w, num_org_local):
    return call(x, pltpu.with_memory_space_constraint(w, pltpu.HBM), num_org_local)


def lm_head_local_argmax_pair(x: jax.Array, w: jax.Array, meta: jax.Array) -> jax.Array:
    """Fused HBM-streaming LM head + per-shard lowest-index argmax.

    Args:
      x: [m, k] bf16 hidden states.
      w: [n, k] bf16 vocab shard weights.
      meta: [2] int32 device vector `[num_org_local, org_vocab_start]`.

    Returns:
      [m, 2] float32 `[local_max_f32, global_id_f32]` matching
      `_exchange_max_pairs`'s layout without materializing [m, n] logits in HBM.
    """
    m, k = x.shape
    n = w.shape[0]
    if supports_local_argmax(m, x, w):
        m_pad = _pad_rows_f32(m)
        x_in = x if m_pad == m else jnp.pad(x, ((0, m_pad - m), (0, 0)))
        cand_val, cand_idx = _call_local_argmax_hbm_pinned(
            _build_local_argmax(m_pad, k, n, x.dtype, TILE, NBUF),
            x_in,
            w,
            meta[0:1],
        )
        cand_val = cand_val[:m]
        cand_idx = cand_idx[:m]
        row_max = jnp.max(cand_val, axis=-1, keepdims=True)
        win_idx = jnp.min(
            jnp.where(cand_val == row_max, cand_idx, jnp.int32(0x7FFFFFFF)),
            axis=-1,
            keepdims=True,
        )
        gid = (win_idx + meta[1:2]).astype(jnp.float32)
        return jnp.concatenate([row_max, gid], axis=-1)

    logits = jax.lax.dot_general(x, w, (((1,), (1,)), ((), ()))).astype(x.dtype)
    cols = jnp.arange(n, dtype=jnp.int32)[None, :]
    masked = jnp.where(cols < meta[0], logits.astype(jnp.float32), -jnp.inf)
    win_idx = jnp.argmax(masked, axis=-1, keepdims=True).astype(jnp.int32)
    row_max = jnp.take_along_axis(masked, win_idx, axis=-1)
    gid = (win_idx + meta[1:2]).astype(jnp.float32)
    return jnp.concatenate([row_max, gid], axis=-1)


def n_pad256(n: int) -> int:
    """Pad vocabulary shard width `n` up to a multiple of 256 columns."""
    return ((n + 255) // 256) * 256


def _pad_rows_bf16(m: int) -> int:
    return max(SUBLANE_BF16, ((m + SUBLANE_BF16 - 1) // SUBLANE_BF16) * SUBLANE_BF16)


def vmem_need_verify_stats(
    m_pad: int, k: int, n_pad: int, t: int = TILE, nbuf: int = NBUF, item: int = 2
) -> int:
    t = min(t, n_pad)
    return (
        nbuf * t * k * item
        + 2 * m_pad * k * item
        + 2 * m_pad * n_pad * item
        + 2 * 5 * m_pad * LANE * 4
    )


def supports_verify_stats(m: int, x: jax.Array, w: jax.Array) -> bool:
    """Whether `lm_head_verify_logits_and_stats` runs the HBM-streaming Pallas
    kernel for `(x [m, k], w [n, k])`."""
    if m > 64 and (m % 4 != 0):
        return False
    if not (
        1 <= m <= MAX_M_VERIFY_STATS
        and x.ndim == 2
        and w.ndim == 2
        and x.shape[0] == m
        and x.dtype == jnp.bfloat16
        and w.dtype == jnp.bfloat16
        and x.shape[1] == w.shape[1]
        and w.shape[1] % LANE == 0
        and w.shape[1] <= MAX_K
        and w.shape[0] >= TILE
        and w.shape[0] % SUBLANE_BF16 == 0
    ):
        return False
    m_pad = _pad_rows_bf16(m)
    n_pad = n_pad256(w.shape[0])
    return (
        vmem_need_verify_stats(m_pad, w.shape[1], n_pad) + (4 << 20) <= VMEM_LIMIT_MAX
    )


def _kernel_verify_stats(
    x_ref,
    w_hbm,
    div_ref,
    num_org_ref,
    o_logits_ref,
    smax_ref,
    ssum_ref,
    rmax_ref,
    ridx_ref,
    wbuf,
    sem,
    *,
    tiles,
    nbuf,
    n: int,
    n_pad: int,
    t: int,
):
    n_tiles = len(tiles)
    last = n_tiles - 1

    def copy(j):
        s, r = tiles[j]
        return pltpu.make_async_copy(
            w_hbm.at[pl.ds(s, r), :],
            wbuf.at[j % nbuf, pl.ds(0, r), :],
            sem.at[j % nbuf],
        )

    for j in range(min(nbuf, n_tiles)):
        copy(j).start()

    m_pad, k = x_ref.shape
    div_vec = div_ref[...]
    valid_limit = jnp.minimum(num_org_ref[0], jnp.int32(n))
    valid_vec = jnp.full((m_pad, LANE), valid_limit, dtype=jnp.int32)
    lane_iota = jax.lax.broadcasted_iota(jnp.int32, (m_pad, LANE), 1)
    dn = (((1,), (1,)), ((), ()))

    smax = jnp.full((m_pad, LANE), -jnp.inf, dtype=jnp.float32)
    ssum = jnp.zeros((m_pad, LANE), dtype=jnp.float32)
    rmax = jnp.full((m_pad, LANE), -jnp.inf, dtype=jnp.float32)
    ridx = jnp.zeros((m_pad, LANE), dtype=jnp.int32)
    neg_inf_bf16 = jnp.full((m_pad, LANE), -jnp.inf, dtype=jnp.bfloat16)
    zero_f32 = jnp.zeros((m_pad, LANE), dtype=jnp.float32)

    for j in range(n_tiles):
        s, r = tiles[j]
        r_pad = t if j < last else (n_pad - s)
        copy(j).wait()
        slot = j % nbuf
        if r < r_pad:
            wbuf[slot, r:r_pad, :] = jnp.zeros((r_pad - r, k), dtype=wbuf.dtype)
        xx = x_ref[...]
        w = wbuf[slot, 0:r_pad, :]
        y = jax.lax.dot_general(xx, w, dn, preferred_element_type=jnp.float32)
        y_bf16 = y.astype(jnp.bfloat16)
        for c in range(0, r_pad, LANE):
            col_ids = jnp.int32(s + c) + lane_iota
            valid = col_ids < valid_vec
            yb = jnp.where(valid, y_bf16[:, c : c + LANE], neg_inf_bf16)
            o_logits_ref[:, s + c : s + c + LANE] = yb
            yf = yb.astype(jnp.float32)
            r_better = yf > rmax
            rmax = jnp.where(r_better, yf, rmax)
            ridx = jnp.where(r_better, col_ids, ridx)
            sf = yf / div_vec
            new_smax = jnp.maximum(smax, sf)
            safe_smax = jnp.where(new_smax == -jnp.inf, zero_f32, new_smax)
            ssum = ssum * jnp.exp(smax - safe_smax) + jnp.exp(sf - safe_smax)
            smax = new_smax
        if j + nbuf < n_tiles:
            copy(j + nbuf).start()

    smax_ref[...] = smax
    ssum_ref[...] = ssum
    rmax_ref[...] = rmax
    ridx_ref[...] = ridx


@functools.cache
def _build_verify_stats(m_pad: int, k: int, n: int, dtype, t: int, nbuf: int):
    if t % LANE or n < t or n % SUBLANE_BF16:
        raise ValueError(
            f"tile {t} must be a multiple of {LANE} and n={n} >= {t} a multiple "
            f"of {SUBLANE_BF16}"
        )
    n_pad = n_pad256(n)
    tiles = tiles_of(n, t)
    nbuf = max(1, min(nbuf, len(tiles)))
    need = vmem_need_verify_stats(m_pad, k, n_pad, t, nbuf, jnp.dtype(dtype).itemsize)
    vmem_limit = max(VMEM_LIMIT, need + (4 << 20))
    if vmem_limit > VMEM_LIMIT_MAX:
        raise ValueError(f"config t={t} nbuf={nbuf} needs {need} B of VMEM")
    kern = functools.partial(
        _kernel_verify_stats, tiles=tiles, nbuf=nbuf, n=n, n_pad=n_pad, t=t
    )
    return pl.pallas_call(
        kern,
        out_shape=(
            jax.ShapeDtypeStruct((m_pad, n_pad), dtype),
            jax.ShapeDtypeStruct((m_pad, LANE), jnp.float32),
            jax.ShapeDtypeStruct((m_pad, LANE), jnp.float32),
            jax.ShapeDtypeStruct((m_pad, LANE), jnp.float32),
            jax.ShapeDtypeStruct((m_pad, LANE), jnp.int32),
        ),
        grid=(1,),
        in_specs=[
            pl.BlockSpec((m_pad, k), lambda g: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec((m_pad, LANE), lambda g: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=(
            pl.BlockSpec((m_pad, n_pad), lambda g: (0, 0)),
            pl.BlockSpec((m_pad, LANE), lambda g: (0, 0)),
            pl.BlockSpec((m_pad, LANE), lambda g: (0, 0)),
            pl.BlockSpec((m_pad, LANE), lambda g: (0, 0)),
            pl.BlockSpec((m_pad, LANE), lambda g: (0, 0)),
        ),
        scratch_shapes=[
            pltpu.VMEM((nbuf, t, k), dtype),
            pltpu.SemaphoreType.DMA((nbuf,)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=vmem_limit
        ),
        name=f"lm_head_hbm_vstats_t{t}_b{nbuf}_m{m_pad}_k{k}_n{n}",
    )


@functools.partial(jax.jit, static_argnums=0)
def _call_verify_stats_hbm_pinned(call, x, w, div_in, num_org_local):
    return call(
        x, pltpu.with_memory_space_constraint(w, pltpu.HBM), div_in, num_org_local
    )


def lm_head_verify_logits_and_stats(
    x: jax.Array,
    w: jax.Array,
    divisor: jax.Array,
    meta: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Fused HBM-streaming LM head + per-shard verify softmax/argmax statistics.

    Args:
      x: [m, k] bf16 verify hidden rows (draft slots + bonus rows).
      w: [n, k] bf16 vocab shard weights.
      divisor: [m] f32 per-row temperature divisor.
      meta: [>=2] int32 device vector `[num_org_local, org_vocab_start, ...]`.

    Returns:
      logits_pad: [m, n_pad256(n)] bf16 shard logits with `-inf` in columns
        `>= min(num_org_local, n)`.
      stats_payload: [m, 4] f32 `[local_max, local_sum, raw_max, raw_gid]`.
    """
    m, k = x.shape
    n = w.shape[0]
    n_pad = n_pad256(n)
    div_col = divisor.astype(jnp.float32).reshape(m, 1)
    if supports_verify_stats(m, x, w):
        m_pad = _pad_rows_bf16(m)
        x_in = x if m_pad == m else jnp.pad(x, ((0, m_pad - m), (0, 0)))
        div_pad = (
            div_col
            if m_pad == m
            else jnp.pad(div_col, ((0, m_pad - m), (0, 0)), constant_values=1.0)
        )
        div_in = jnp.broadcast_to(div_pad, (m_pad, LANE))
        logits_pad, smax, ssum, rmax, ridx = _call_verify_stats_hbm_pinned(
            _build_verify_stats(m_pad, k, n, x.dtype, TILE, NBUF),
            x_in,
            w,
            div_in,
            meta[0:1],
        )
        logits_out = logits_pad[:m]
        smax_m = smax[:m]
        ssum_m = ssum[:m]
        rmax_m = rmax[:m]
        ridx_m = ridx[:m]
        local_max = jnp.max(smax_m, axis=-1, keepdims=True)
        safe_lmax = jnp.where(local_max == -jnp.inf, 0.0, local_max)
        local_sum = jnp.sum(
            ssum_m * jnp.exp(smax_m - safe_lmax), axis=-1, keepdims=True
        )
        local_sum = jnp.where(local_max == -jnp.inf, 0.0, local_sum)
        raw_max = jnp.max(rmax_m, axis=-1, keepdims=True)
        win_idx = jnp.min(
            jnp.where(rmax_m == raw_max, ridx_m, jnp.int32(0x7FFFFFFF)),
            axis=-1,
            keepdims=True,
        )
        win_idx = jnp.where(raw_max == -jnp.inf, jnp.int32(0), win_idx)
        raw_gid = (win_idx + meta[1:2]).astype(jnp.float32)
        stats_payload = jnp.concatenate(
            [local_max, local_sum, raw_max, raw_gid], axis=-1
        )
        return logits_out, stats_payload

    logits = lm_head_adapter_logits(x, w).astype(x.dtype)
    cols = jnp.arange(n, dtype=jnp.int32)[None, :]
    valid_limit = jnp.minimum(meta[0], jnp.int32(n))
    logits_masked = jnp.where(cols < valid_limit, logits, jnp.bfloat16(-jnp.inf))
    if n_pad > n:
        logits_pad = jnp.pad(
            logits_masked,
            ((0, 0), (0, n_pad - n)),
            constant_values=jnp.bfloat16(-jnp.inf),
        )
    else:
        logits_pad = logits_masked
    raw_f32 = logits_masked.astype(jnp.float32)
    raw_idx = jnp.argmax(raw_f32, axis=-1, keepdims=True).astype(jnp.int32)
    raw_max = jnp.take_along_axis(raw_f32, raw_idx, axis=-1)
    raw_gid = (raw_idx + meta[1:2]).astype(jnp.float32)
    scaled = raw_f32 / div_col
    local_max = jnp.max(scaled, axis=-1, keepdims=True)
    safe_lmax = jnp.where(local_max == -jnp.inf, 0.0, local_max)
    local_sum = jnp.sum(jnp.exp(scaled - safe_lmax), axis=-1, keepdims=True)
    local_sum = jnp.where(local_max == -jnp.inf, 0.0, local_sum)
    stats_payload = jnp.concatenate([local_max, local_sum, raw_max, raw_gid], axis=-1)
    return logits_pad, stats_payload
