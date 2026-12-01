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
"""FP8 matmul for a few activation rows, with the weight streamed from HBM.

The kernel computes ``x @ (w_q * w_s)`` for a per-channel FP8 weight: ``x`` is a
bf16 activation of at most 16 rows (``MAX_M``), ``w_q`` is an FP8 E4M3 weight in
K-major ``[k, n]`` layout, and ``w_s`` is one float32 scale per output column.
With so few rows, the call is bound by the time to read the weight from HBM. A
compiler that copies the whole weight into VMEM before the first MXU push, or
that streams it in a few windows with a fixed cost each, can take longer than
that read time. This kernel keeps the weight in HBM and reads it through a
small VMEM ring with several DMAs in flight, in one grid step. It computes each
weight tile as soon as the tile arrives.

Numerics: the kernel quantizes the activation per row with the formula of
``util.quantize_tensor``, as XLA compiles it:
scale = f32(amax|x|) * f32(1 / fp8_max), with scale = 1 where it is 0, and
x_q = fp8(clip(f32(x) * (1 / scale))). The x_q and scale values are therefore
bit for bit those of ``util.quantize_tensor``. The kernel then holds x_q as
bf16, which represents every E4M3 value exactly, and runs a bf16 x fp8 MXU dot
with float32 accumulation. XLA's fp8 x fp8 dot accumulates with less precision
than float32, so the output of this kernel differs from
``util.xla_quantized_matmul`` and is closer to the float64 product.

Tilings. Both multiply in NN form on the K-major ``[k, n]`` weight, which needs
``n % 128 == 0``. A weight whose width is not a multiple of 128 is padded once
with zero columns and unit scales (``padded_n``), and the caller cuts the
output back with ``n_logical``.

* ``'n'``: tile j is the column window ``W[:, j*t:(j+1)*t]``. Each tile writes
  its own output columns once.
* ``'k'``: tile j is the row window ``W[j*t:(j+1)*t, :]``, which is contiguous
  in HBM. A float32 accumulator in VMEM sums the tiles.

An N-major ``[n, k]`` weight would need an NT dot. Its transposed tile goes
through the XLU before the MXU push, which costs about as much as the weight
read itself, so the kernel takes only the K-major layout.

The weight ring follows the pattern of tokamax ``fused_moe_rs``. The prologue
starts ``nbuf`` tile copies. In the steady state, step j waits for slot
j % nbuf, computes tile j, and starts the copy of tile j + nbuf into the same
slot. The tile loop is unrolled in Python, so the slots and the lane offsets are
static.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.quantized_matmul import util

MAX_M = 16
LANE = 128
FP8 = jnp.float8_e4m3fn
# Fraction of the chip's VMEM that one call may plan to use. The rest stays free
# for Mosaic's internal scratch and for the XLA ops around the call. The kernels
# in kernels/experimental/moe_tp_decode use the same fraction.
VMEM_FRACTION = 0.75
# Sublane tile of the narrowest dtype here: 8 sublanes x 4 FP8 values per 32-bit
# word. Rounding every row count up to it gives an upper bound of the VMEM bytes.
_ROW_TILE = 32

# Per-shape setting: (k, n) -> (split, tile, nbuf). `split` is the tiling ('n' or
# 'k', see the module docstring), `tile` the tile extent along that axis, and
# `nbuf` the number of tile copies in flight. The entries come from a sweep on TPU
# v7x with a weight that is not in any cache; no other generation was measured. A
# later microbenchmark over 1 to 64 rows found faster settings for three shapes:
# ("n", 2688, 1) for (6144, 2688), ("k", 1024, 2) for (1024, 6144) and
# ("n", 1536, 1) for (6144, 1536). The entries stay until an end-to-end run
# measures those. `supports` routes only these shapes to the kernel; other shapes
# stay on XLA.
TUNED = {
    (6144, 2688): ("k", 1024, 3),
    (2048, 16384): ("n", 1024, 4),
    (1024, 6144): ("n", 2048, 3),
    (6144, 1536): ("k", 1536, 3),
}
# TPU generations TUNED was measured on, as jax reports `device_kind`.
TUNED_DEVICE_KINDS = frozenset({"TPU7x"})


@functools.cache
def _on_tuned_generation() -> bool:
    return jax.devices()[0].device_kind in TUNED_DEVICE_KINDS


def supports_weight(k: int, n: int) -> bool:
    """Whether ``(k, n)`` is in ``TUNED`` and the TPU is in ``TUNED_DEVICE_KINDS``."""
    return (k, n) in TUNED and _on_tuned_generation()


def _pick_config(k: int, n: int) -> tuple[str, int, int]:
    """``TUNED[(k, n)]``, else an 'n' tiling of the widest tile giving 3+ tiles."""
    if (k, n) in TUNED:
        return TUNED[(k, n)]
    for t in (2048, 1024, 512, 256, 128):
        if n % t == 0 and n // t >= 3:
            return ("n", t, 3)
    return ("n", n, 1)


def supports(x: jax.Array, w_q: jax.Array, w_s: jax.Array) -> bool:
    """Whether the kernel takes this call; a caller falls back to XLA otherwise.

    Requires a 2-D bf16 ``x`` of 1 to ``MAX_M`` rows, a 2-D FP8 E4M3 ``w_q``
    whose ``k`` matches ``x``, a 1-D ``w_s`` with one value per column, and a
    weight shape ``supports_weight`` accepts (``TUNED``, on TPU v7x).
    """
    return (
        x.ndim == 2
        and 1 <= x.shape[0] <= MAX_M
        and x.dtype == jnp.bfloat16
        and w_q.ndim == 2
        and x.shape[1] == w_q.shape[0]
        and w_s.ndim == 1
        and w_q.dtype == FP8
        and w_s.shape[0] == w_q.shape[1]
        and supports_weight(*w_q.shape)
    )


_NN = (((1,), (0,)), ((), ()))  # dot_general dims of x [m, k] @ w [k, n]


def _quantize_rows(x_ref, xq_ref, xs_ref):
    """Quantizes x per row as util.quantize_tensor does, into xq_ref and xs_ref."""
    q_max = float(jnp.finfo(FP8).max)
    x = x_ref[...]
    scale = jnp.max(jnp.abs(x), axis=1, keepdims=True).astype(
        jnp.float32
    ) * jnp.float32(1.0 / q_max)
    scale = jnp.where(scale == 0, jnp.float32(1.0), scale)
    x_q = jnp.clip(
        x.astype(jnp.float32) * (jnp.float32(1.0) / scale), -q_max, q_max
    ).astype(FP8)
    xq_ref[...] = x_q.astype(xq_ref.dtype)
    xs_ref[...] = scale


def _ring(tile_src, wbuf, sem, x_ref, xq_ref, xs_ref, n_tiles, nbuf, step):
    """Quantizes x, then runs step(j) on each weight tile as it lands."""

    def copy(j):
        return pltpu.make_async_copy(tile_src(j), wbuf.at[j % nbuf], sem.at[j % nbuf])

    for j in range(min(nbuf, n_tiles)):
        copy(j).start()
    _quantize_rows(x_ref, xq_ref, xs_ref)
    for j in range(n_tiles):
        copy(j).wait()
        step(j)
        if j + nbuf < n_tiles:
            copy(j + nbuf).start()


def _kernel_n(
    x_ref, ws_ref, w_hbm, o_ref, xq_ref, xs_ref, wbuf, sem, *, t, n_tiles, nbuf
):
    """Split 'n': tile j is the column window j and writes its own output columns."""

    def step(j):
        cols = slice(j * t, (j + 1) * t)
        y = jax.lax.dot_general(
            xq_ref[...], wbuf[j % nbuf], _NN, preferred_element_type=jnp.float32
        )
        o_ref[:, cols] = (y * xs_ref[...] * ws_ref[:, cols]).astype(o_ref.dtype)

    _ring(
        lambda j: w_hbm.at[:, pl.ds(j * t, t)],
        wbuf,
        sem,
        x_ref,
        xq_ref,
        xs_ref,
        n_tiles,
        nbuf,
        step,
    )


def _kernel_k(
    x_ref, ws_ref, w_hbm, o_ref, xq_ref, xs_ref, wbuf, sem, acc_ref, *, t, n_tiles, nbuf
):
    """Split 'k': tile j is the row window j, summed into acc_ref in float32."""

    def step(j):
        y = jax.lax.dot_general(
            xq_ref[:, j * t : (j + 1) * t],
            wbuf[j % nbuf],
            _NN,
            preferred_element_type=jnp.float32,
        )
        if j == 0:
            acc_ref[...] = y
        else:
            acc_ref[...] += y

    _ring(
        lambda j: w_hbm.at[pl.ds(j * t, t), :],
        wbuf,
        sem,
        x_ref,
        xq_ref,
        xs_ref,
        n_tiles,
        nbuf,
        step,
    )
    o_ref[...] = (acc_ref[...] * xs_ref[...] * ws_ref[...]).astype(o_ref.dtype)


def _vmem_bytes(m, k, n, split, t, nbuf) -> int:
    """Upper bound of one call's VMEM bytes: rows rounded to _ROW_TILE, columns
    to 128 lanes, and the pipelined input and output blocks counted twice."""

    def size(rows, cols, itemsize):
        return util.next_multiple(rows, _ROW_TILE) * padded_n(cols) * itemsize

    tile = (k, t) if split == "n" else (t, n)
    need = (
        2 * size(m, k, 2)  # x block
        + 2 * size(1, n, 4)  # weight scale block
        + 2 * size(m, n, 2)  # bf16 output block
        + size(m, k, 2)  # x_q as bf16
        + size(m, 1, 4)  # activation scale
        + nbuf * size(*tile, 1)  # weight ring
    )
    if split == "k":
        need += size(m, n, 4)  # float32 accumulator
    return need


@functools.cache
def _build(m, k, n, split, t, nbuf):
    if split not in ("n", "k"):
        raise ValueError(f"split must be 'n' or 'k', got {split!r}")
    full = k if split == "k" else n
    if t <= 0 or full % t or t % LANE:
        raise ValueError(
            f"tile {t} does not divide {split}-extent {full} in lane multiples"
        )
    n_tiles = full // t
    nbuf = max(1, min(nbuf, n_tiles))
    need = _vmem_bytes(m, k, n, split, t, nbuf)
    capacity = pltpu.get_tpu_info().vmem_capacity_bytes
    if need > int(capacity * VMEM_FRACTION):
        raise ValueError(
            f"setting ({split!r}, {t}, {nbuf}) for weight [{k}, {n}] needs about "
            f"{need} bytes of VMEM, more than {VMEM_FRACTION} of the {capacity} "
            "bytes of this chip; pass a config with a smaller tile or fewer copies"
        )
    tile = (k, t) if split == "n" else (t, n)
    scratch = [
        pltpu.VMEM((m, k), jnp.bfloat16),
        pltpu.VMEM((m, 1), jnp.float32),
        pltpu.VMEM((nbuf, *tile), FP8),
        pltpu.SemaphoreType.DMA((nbuf,)),
    ]
    if split == "k":
        scratch.append(pltpu.VMEM((m, n), jnp.float32))
    kern = functools.partial(
        _kernel_n if split == "n" else _kernel_k, t=t, n_tiles=n_tiles, nbuf=nbuf
    )
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        grid=(1,),
        in_specs=[
            pl.BlockSpec((m, k), lambda g: (0, 0)),
            pl.BlockSpec((1, n), lambda g: (0, 0)),
            # The weight stays in HBM, so the compiler cannot move it into VMEM;
            # the kernel copies its tiles.
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=pl.BlockSpec((m, n), lambda g: (0, 0)),
        scratch_shapes=scratch,
    )
    return pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        name=f"fp8_skinny_{split}{t}_b{nbuf}_m{m}_k{k}_n{n}",
    )


def fp8_skinny_matmul(
    x: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    *,
    n_logical: int | None = None,
    config: tuple[str, int, int] | None = None,
) -> jax.Array:
    """Computes ``quantize(x) @ (w_q * w_s)`` with the weight streamed from HBM.

    Args:
      x: Activation ``[m, k]``, bf16, with 1 to ``MAX_M`` rows.
      w_q: FP8 E4M3 weight ``[k, n]`` (K-major), ``n % 128 == 0``.
      w_s: Float32 weight scale ``[n]``, one value per output column.
      n_logical: Output columns to return, for a weight padded by ``padded_n``.
      config: ``(split, tile, nbuf)`` to use instead of the ``TUNED`` setting.

    Returns:
      ``[m, n_logical or n]`` in bf16; raises ValueError on inputs it cannot take.
    """
    m, k = x.shape
    k_w, n = w_q.shape
    if not 1 <= m <= MAX_M:
        raise ValueError(f"x has {m} rows; the kernel takes 1 to {MAX_M} rows")
    if x.dtype != jnp.bfloat16:
        raise ValueError(f"x must be bfloat16, got {x.dtype}")
    if w_q.dtype != FP8:
        raise ValueError(f"weight must be float8_e4m3fn, got {w_q.dtype}")
    if k_w != k:
        raise ValueError(f"x has k = {k} columns, but the weight has {k_w} rows")
    if n % LANE:
        raise ValueError(
            f"weight width {n} is not a multiple of {LANE}; pass a copy padded "
            "to padded_n(n) columns with n_logical"
        )
    if tuple(w_s.shape) != (n,):
        raise ValueError(
            f"weight scale must have shape ({n},), one value per output column, "
            f"got {tuple(w_s.shape)}"
        )
    if n_logical is not None and not 1 <= n_logical <= n:
        raise ValueError(
            f"n_logical must be 1 to the weight width {n}, got {n_logical}"
        )
    split, t, nbuf = config or _pick_config(k, n)
    call = _build(m, k, n, split, t, nbuf)
    out = call(x, w_s.reshape(1, n).astype(jnp.float32), w_q)
    if n_logical is not None and n_logical != n:
        out = out[:, :n_logical]
    return out


def padded_n(n: int) -> int:
    """The width, a multiple of 128 lanes, to zero-pad an ``n``-column weight to."""
    return util.next_multiple(n, LANE)
