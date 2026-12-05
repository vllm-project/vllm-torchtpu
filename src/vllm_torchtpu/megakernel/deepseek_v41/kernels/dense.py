# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-channel FP8 dense products in the stock serving numerics, from HBM.

The weight is the stock load-time format: FP8 E4M3 ``[k, n]`` with one FP32
scale per output column. Each activation row is quantized to FP8, the product
is FP8 x FP8 with FP32 accumulation, and ``y = (acc * row_factor) *
column_scale``. The row quantization (``DenseSpec.quant``) follows the stock
kernel each projection runs on:

* ``divide``: ``scale = amax / 448``, ``q = clip(x / scale)`` (the
  quantized-matmul bridge, the fused Q-A/KV projection);
* ``reciprocal``: ``scale = amax * (1 / 448)``, ``q = clip(x / scale)`` (the
  Q-B projection, the shared expert, ``wo_b``);
* ``group``: ``inverse = bf16(448 / max(amax, 1e-30))`` in BF16, ``q =
  fp8(bf16(x * inverse))``, row factor ``1 / inverse`` (``wo_a``, per group).

A caller whose rows span ranks (a contraction-split shard) passes the row
scale it computed from the exchanged row maxima instead (:func:`row_amax`).

The weight streams through a ring of ``depth`` slots of ``chunk_columns``
output columns and the whole contraction, so every output column is one MXU
accumulation over ``k``, as in the stock single dot. :meth:`DenseStream.start`
issues the first chunks and the column scales (a prefetch the caller can
place early); consuming a chunk refills its slot with the chunk ``depth``
ahead, and past the last with the first chunks of ``next_layer``, of this
stream or of another one on the same ring (``next_stream``: e.g. the next
column part of one weight). A call can take the LHS an earlier call on the
same scratch quantized (``quantized``) instead of quantizing it again.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .common import dot_f32, round_up

BF16, F32, FP8 = jnp.bfloat16, jnp.float32, jnp.float8_e4m3fn
FP8_MAX = 448.0
LANES = 128
LHS_ROWS = 32  # FP8 left-operand rows of one MXU pass
QUANT_BLOCK = 64  # rows quantized at a time above this many rows
QUANTS = ("divide", "reciprocal", "group")
# The standalone wrapper claims this much VMEM, so XLA cannot stage its HBM
# operands in VMEM ahead of the call.
VMEM_LIMIT = 60 << 20


@dataclasses.dataclass(frozen=True)
class DenseSpec:
    """One projection shard: ``rows`` activation rows (a multiple of 8),
    contraction ``k``, ``n`` output columns."""

    rows: int
    k: int
    n: int
    quant: str = "divide"
    chunk_columns: int = 512
    depth: int = 4

    def __post_init__(self):
        if self.quant not in QUANTS:
            raise ValueError(f"quant must be one of {QUANTS}")
        if self.rows % 8 or self.k % 32:
            raise ValueError("rows must be a multiple of 8 and k of 32")
        if self.chunk_columns % LANES or self.n_padded % self.chunk_columns:
            raise ValueError(
                f"chunk_columns {self.chunk_columns} must be whole lane tiles "
                f"dividing {self.n_padded}"
            )

    @property
    def n_padded(self) -> int:
        return round_up(self.n, LANES)

    @property
    def chunks(self) -> int:
        return self.n_padded // self.chunk_columns

    @property
    def slots(self) -> int:
        return min(self.depth, self.chunks)

    @property
    def lhs_rows(self) -> int:
        return round_up(self.rows, LHS_ROWS)

    def weight_shape(self, layers: int) -> tuple[int, ...]:
        return (layers, self.k, self.n_padded)

    def scale_shape(self, layers: int) -> tuple[int, ...]:
        """Column scales, 128 columns per row."""
        return (layers, self.n_padded // LANES, LANES)

    def scratch(self) -> dict[str, Any]:
        return {
            "ring": pltpu.VMEM((self.slots, self.k, self.chunk_columns), FP8),
            "ring_sem": pltpu.SemaphoreType.DMA((self.slots,)),
            "scales": pltpu.VMEM((self.n_padded // LANES, LANES), F32),
            "scale_sem": pltpu.SemaphoreType.DMA((1,)),
            "lhs": pltpu.VMEM((self.lhs_rows, self.k), FP8),
            "row_factor": pltpu.VMEM((self.lhs_rows, 1), F32),
        }

    def vmem_bytes(self) -> int:
        return sum(
            math.prod(ref.shape) * jnp.dtype(ref.dtype).itemsize
            for name, ref in self.scratch().items()
            if not name.endswith("_sem")
        )

    def bytes_per_layer(self) -> int:
        """HBM bytes one product reads: 1 B per weight, 4 B per column."""
        return self.k * self.n_padded + 4 * self.n_padded


def row_amax(x):
    """Row maxima of ``|x|`` in FP32 ([rows, 1]); a contraction-split caller
    exchanges these and passes :func:`row_scale` of their maximum."""
    return jnp.max(jnp.abs(x.astype(F32)), axis=1, keepdims=True)


def row_scale(amax, quant: str = "reciprocal"):
    """The FP32 row scale of row maxima ``amax`` (zero rows get 1)."""
    divide = quant == "divide"
    scale = amax / FP8_MAX if divide else amax * jnp.float32(1.0 / FP8_MAX)
    return jnp.where(scale == 0, 1.0, scale)


def quantize_rows(x, quant: str, scale=None):
    """``(q, row_factor)``: FP8 rows of ``x`` and the FP32 factor [rows, 1]
    their products owe, in the stock form of ``quant``."""
    if quant == "group" and scale is None:
        values = x.astype(BF16)
        amax = jnp.max(jnp.abs(values), axis=1, keepdims=True)
        inverse = (FP8_MAX / jnp.maximum(amax, jnp.bfloat16(1e-30))).astype(BF16)
        return (values * inverse).astype(FP8), 1.0 / inverse.astype(F32)
    values = x.astype(F32)
    if scale is None:
        scale = row_scale(row_amax(values), quant)
    q = jnp.clip(values / scale, -FP8_MAX, FP8_MAX).astype(FP8)
    return q, scale


class DenseStream:
    """The product of ``spec`` over HBM ``weight`` / ``scales`` (``spec``'s
    shapes) and its scratch ``refs`` (names of :meth:`DenseSpec.scratch`)."""

    def __init__(self, spec: DenseSpec, weight, scales, refs: dict):
        self.spec, self.weight, self.scales, self.refs = spec, weight, scales, refs

    def _slot(self, base, chunk: int):
        position = base + chunk
        if isinstance(position, int):
            return position % self.spec.slots
        return lax.rem(position, self.spec.slots)

    def _copy(self, layer, chunk: int, slot):
        spec, refs = self.spec, self.refs
        columns = pl.ds(chunk * spec.chunk_columns, spec.chunk_columns)
        return pltpu.make_async_copy(
            self.weight.at[layer, :, columns],
            refs["ring"].at[slot],
            refs["ring_sem"].at[slot],
        )

    def _scale_copy(self, layer):
        refs = self.refs
        return pltpu.make_async_copy(
            self.scales.at[layer], refs["scales"], refs["scale_sem"].at[0]
        )

    def start(self, layer, base=0) -> None:
        """Issue the first ``slots`` chunks of ``layer`` and its column scales;
        ``base`` is the ring position of its chunk 0."""
        for chunk in range(self.spec.slots):
            self._copy(layer, chunk, self._slot(base, chunk)).start()
        self._scale_copy(layer).start()

    def wait_started(self, layer, base=0) -> None:
        """Wait for what :meth:`start` issued (to retire an unused prefetch)."""
        for chunk in range(self.spec.slots):
            self._copy(layer, chunk, self._slot(base, chunk)).wait()
        self._scale_copy(layer).wait()

    def _check_ring(self, other: DenseStream) -> None:
        spec, theirs = self.spec, other.spec
        if (theirs.k, theirs.chunk_columns, theirs.slots, theirs.lhs_rows) != (
            spec.k,
            spec.chunk_columns,
            spec.slots,
            spec.lhs_rows,
        ):
            raise ValueError("next_stream must have this stream's ring geometry")
        if any(other.refs[n] is not self.refs[n] for n in self.refs):
            raise ValueError("next_stream must use this stream's scratch refs")

    def __call__(
        self,
        x,
        layer,
        out,
        *,
        scale=None,
        base=0,
        next_layer=None,
        next_base=None,
        accumulate: bool = False,
        next_stream: DenseStream | None = None,
        quantized: bool = False,
    ) -> None:
        """``out`` [rows, n_padded] = ``x @ W[layer]`` scaled, in ``out``'s
        dtype (FP32 keeps the products unrounded); ``x`` is [rows, k] (a
        value, a ref, or ``x(start, size)`` returning those rows). Expects
        :meth:`start` for ``(layer, base)``; with ``next_layer`` the freed
        slots prefetch it, of ``next_stream`` (same ring geometry and scratch
        refs) if given, else of this stream; that stream's call then expects
        no :meth:`start`. ``accumulate`` adds the product to ``out`` instead
        of writing it. ``quantized``: reuse the FP8 LHS and row factors the
        last call on these refs stored for the same ``x`` (``x`` and
        ``scale`` are not read; the same bits as quantizing it again)."""
        spec, refs = self.spec, self.refs
        following = self if next_stream is None else next_stream
        if following is not self:
            self._check_ring(following)
        if not quantized:
            # Rows quantize independently: large row counts go in blocks, so
            # no whole [rows, k] FP32 value is materialized.
            block = spec.rows if spec.rows <= QUANT_BLOCK else QUANT_BLOCK
            for start in range(0, spec.rows, block):
                size = min(block, spec.rows - start)
                if callable(x):
                    values = x(start, size)
                elif block == spec.rows:
                    values = x[...]
                else:
                    values = x[start : start + size]
                part = None if scale is None else scale[start : start + size]
                q, factor = quantize_rows(values, spec.quant, part)
                refs["lhs"][start : start + size] = q
                refs["row_factor"][start : start + size] = factor
            if spec.lhs_rows > spec.rows:
                pad = spec.lhs_rows - spec.rows
                refs["lhs"][spec.rows :] = jnp.zeros((pad, spec.k), FP8)
        if next_base is None:
            next_base = base + spec.chunks
        lhs = refs["lhs"][...]
        factor = refs["row_factor"][: spec.rows]
        self._scale_copy(layer).wait()
        # Read before a chunk issues ``next_layer``'s scales into the buffer.
        scales = refs["scales"][...]
        for chunk in range(spec.chunks):
            slot = self._slot(base, chunk)
            self._copy(layer, chunk, slot).wait()
            acc = dot_f32(lhs, refs["ring"][slot])[: spec.rows]
            first = chunk * spec.chunk_columns // LANES
            column_scale = jnp.concatenate(
                [
                    scales[first + j : first + j + 1, :]
                    for j in range(spec.chunk_columns // LANES)
                ],
                axis=1,
            )
            columns = pl.ds(chunk * spec.chunk_columns, spec.chunk_columns)
            value = ((acc * factor) * column_scale).astype(out.dtype)
            if accumulate:
                out[:, columns] += value
            else:
                out[:, columns] = value
            ahead = chunk + spec.slots
            if ahead < spec.chunks:
                self._copy(layer, ahead, self._slot(base, ahead)).start()
            elif next_layer is not None:
                follow = ahead - spec.chunks
                target = following._slot(next_base, follow)
                following._copy(next_layer, follow, target).start()
                if follow == 0:
                    following._scale_copy(next_layer).start()


# -- kernel layout (host side) ----------------------------------------------


def pack_weight(spec: DenseSpec, weight: np.ndarray) -> np.ndarray:
    """A stock ``[k, n]`` FP8 shard -> one layer of ``spec``'s HBM weight
    (columns zero-padded to whole lane tiles)."""
    if weight.shape != (spec.k, spec.n):
        raise ValueError(f"weight {weight.shape} does not match ({spec.k}, {spec.n})")
    out = np.zeros((spec.k, spec.n_padded), dtype=jnp.dtype(FP8))
    out[:, : spec.n] = weight
    return out


def pack_scales(spec: DenseSpec, scale: np.ndarray) -> np.ndarray:
    """A stock ``[n]`` FP32 column scale -> one layer of ``spec``'s scales."""
    out = np.zeros((spec.n_padded,), np.float32)
    out[: spec.n] = scale
    return out.reshape(spec.n_padded // LANES, LANES)


# -- standalone wrapper -------------------------------------------------------


def dense_call(
    spec: DenseSpec,
    layers: int,
    *,
    prefetch: bool = True,
    out_dtype=F32,
    interpret=None,
):
    """``f(iterations, x, weight, scales)``: ``iterations`` int32 [1], ``x`` BF16
    [rows, k], packed ``weight`` / ``scales`` of ``layers`` layers. Iteration
    ``i`` multiplies by layer ``i % layers``; with ``prefetch`` it streams the
    next iteration's first chunks behind its own. Returns the last product
    [rows, n_padded] in ``out_dtype``."""
    names = list(spec.scratch())

    def kernel(count_ref, x_ref, w_hbm, s_hbm, out_ref, *scratch):
        refs = dict(zip(names, scratch))
        stream = DenseStream(spec, w_hbm, s_hbm, refs)
        count = count_ref[0]

        def position(i):
            return lax.rem(i * spec.chunks, spec.slots)

        stream.start(0, 0)

        @pl.loop(0, count)
        def _(i):
            layer = lax.rem(i, layers)
            base = position(i)
            if prefetch:
                stream(
                    x_ref,
                    layer,
                    out_ref,
                    base=base,
                    next_layer=lax.rem(i + 1, layers),
                    next_base=position(i + 1),
                )
            else:
                stream(x_ref, layer, out_ref, base=base)

                @pl.when(i + 1 < count)
                def _():
                    stream.start(lax.rem(i + 1, layers), position(i + 1))

        if prefetch:
            stream.wait_started(lax.rem(count, layers), position(count))

    vmem = pltpu.MemorySpace.VMEM
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((spec.rows, spec.n_padded), out_dtype),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=vmem),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=pl.BlockSpec(memory_space=vmem),
        scratch_shapes=[spec.scratch()[name] for name in names],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=VMEM_LIMIT, has_side_effects=True
        ),
        interpret=interpret if interpret is not None else False,
        name=f"dsv41_dense_{spec.quant}",
    )
    return jax.jit(call)
