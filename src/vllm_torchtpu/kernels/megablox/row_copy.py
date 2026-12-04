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
"""Whole-tile send-row copy kernel for ragged all-to-all MoE exchange.

Ragged all-to-all transfers each bfloat16 hidden row of length ``H`` as one
``[16, H // 16]`` block of whole native tiles so arbitrary row offsets stay
tile-aligned. ``copy_send_rows`` relayouts input activations in VMEM once and
copies only the active indexed send rows into an HBM buffer.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple, Protocol

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Sublanes per packed exchange row: one bf16 row of H elements is [16, H // 16].
ROW_SUBLANES = 16
# Rows per outgoing DMA chunk.
_SEND_CHUNK_ROWS = 64
# BFloat16 rows per native sublane tile.
_ROWS_PER_TILE = 16
# Native lane width along the minor dimension.
_LANES_PER_TILE = 128
# Maximum fraction of VMEM capacity allowed for copy_send_rows staging buffers.
_VMEM_UTILIZATION_LIMIT = 0.9
# Compiler VMEM headroom above explicit scratch buffers (stage + rows_vmem) to
# cover pipelined BlockSpec input tile buffers, temporaries, and spills.
_SEND_VMEM_HEADROOM_BYTES = 16 << 20
_TOKENS_NDIM = 2


@dataclasses.dataclass(frozen=True, slots=True)
class RowCopyOptions:
    """Execution options for ``copy_send_rows``.

    Attributes:
        vmem_budget_bytes: Optional explicit VMEM capacity in bytes. When
            ``None``, queries ``pltpu.get_tpu_info().vmem_capacity_bytes``.
        interpret: Whether to run in the Pallas TPU CPU interpreter, or an
            explicit ``pltpu.InterpretParams`` configuration.
    """

    vmem_budget_bytes: int | None = None
    interpret: bool | pltpu.InterpretParams = False


DEFAULT_ROW_COPY_OPTIONS = RowCopyOptions()


class _AsyncCopyLike(Protocol):
    """Structural interface for Pallas async DMA copy handles."""

    def start(self) -> None:
        """Start the asynchronous DMA transfer."""
        ...

    def wait(self) -> None:
        """Wait for the asynchronous DMA transfer to complete."""
        ...


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class _SendScalars[T]:
    """Scalar-prefetched metadata refs for ``copy_send_rows``."""

    index: T
    count: T


class _SendScratch[BufT, SemT](NamedTuple):
    """VMEM staging buffers and DMA semaphore for ``copy_send_rows``."""

    stage: BufT
    rows_vmem: BufT
    sem: SemT


def row_copy_supported(dtype: jax.typing.DTypeLike, hidden: int) -> bool:
    """Check whether rows of ``dtype`` and width ``hidden`` fit whole tiles.

    Args:
        dtype: Element data type of the activation rows.
        hidden: Hidden dimension length per row.

    Returns:
        ``True`` when ``dtype`` is bfloat16 and ``hidden`` is a positive
        multiple of ``ROW_SUBLANES * 128`` (2048).
    """
    return (
        jnp.dtype(dtype) == jnp.bfloat16
        and hidden > 0
        and hidden % (ROW_SUBLANES * _LANES_PER_TILE) == 0
    )


def _resolve_interpret(
    *, interpret: bool | pltpu.InterpretParams
) -> tuple[bool, bool | pltpu.InterpretParams]:
    """Normalize ``interpret`` into ``(is_interpret, pallas_interpret_arg)``.

    Args:
        interpret: Boolean toggle or explicit ``pltpu.InterpretParams``.

    Returns:
        Tuple ``(is_interpret, interpret_params)``.
    """
    if interpret is False:
        return False, False
    if interpret is True:
        return True, pltpu.InterpretParams()
    return True, interpret


def _resolve_vmem_budget_bytes(vmem_budget_bytes: int | None) -> int:
    """Resolve the VMEM capacity budget in bytes without unnecessary TPU queries.

    Args:
        vmem_budget_bytes: Explicit caller budget, or ``None`` to query TPU info.

    Returns:
        Positive VMEM budget in bytes.

    Raises:
        ValueError: If an explicit non-positive budget is supplied.
    """
    if vmem_budget_bytes is not None:
        if vmem_budget_bytes <= 0:
            msg = f"vmem_budget_bytes must be positive, got {vmem_budget_bytes}"
            raise ValueError(msg)
        return vmem_budget_bytes
    return int(pltpu.get_tpu_info().vmem_capacity_bytes)


def _send_vmem_limit_bytes(
    num_tokens: int, hidden: int, rows: int, itemsize: int
) -> int:
    """Compute required VMEM limit in bytes for ``copy_send_rows``.

    Args:
        num_tokens: Input token row count.
        hidden: Hidden dimension width.
        rows: Capacity of the send buffer in rows.
        itemsize: Element byte width.

    Returns:
        Total VMEM allocation limit in bytes including compiler headroom.
    """
    num_chunks = pl.cdiv(num_tokens, _ROWS_PER_TILE)
    vmem = (num_chunks * _ROWS_PER_TILE + rows) * hidden * itemsize
    return vmem + _SEND_VMEM_HEADROOM_BYTES


def copy_send_rows_fits(
    num_tokens: int,
    hidden: int,
    rows: int,
    dtype: jax.typing.DTypeLike,
    *,
    vmem_budget_bytes: int | None = None,
) -> bool:
    """Check whether ``copy_send_rows`` supports this shape within VMEM budget.

    Args:
        num_tokens: Input token row count.
        hidden: Hidden dimension width.
        rows: Send buffer row capacity.
        dtype: Input activation element dtype.
        vmem_budget_bytes: Optional explicit VMEM capacity in bytes. When
            ``None``, queries ``pltpu.get_tpu_info().vmem_capacity_bytes``.

    Returns:
        ``True`` if ``dtype``/``hidden`` are supported and staging fits VMEM.
    """
    if num_tokens <= 0 or rows <= 0 or not row_copy_supported(dtype, hidden):
        return False
    vmem_limit = _send_vmem_limit_bytes(
        num_tokens, hidden, rows, jnp.dtype(dtype).itemsize
    )
    budget = _resolve_vmem_budget_bytes(vmem_budget_bytes)
    return vmem_limit <= budget * _VMEM_UTILIZATION_LIMIT


def _relayout_token_block(
    block: jax.Array, stage: jax.Ref, program_idx: jax.Array
) -> None:
    """Relayout a ``[num_rows, H]`` block into whole-tile rows in ``stage``.

    Args:
        block: Input bfloat16 block of up to 16 rows.
        stage: VMEM staging buffer ``[num_chunks * 16 * 16, H // 16]``.
        program_idx: Current grid program index along the token axis.
    """
    lanes = stage.shape[1]
    num_rows = block.shape[0]
    tiled = block.reshape(num_rows, ROW_SUBLANES, lanes)
    stride = _ROWS_PER_TILE * ROW_SUBLANES
    start = pl.multiple_of(program_idx * stride, stride)
    stage[pl.ds(start, num_rows * ROW_SUBLANES)] = tiled.reshape(
        num_rows * ROW_SUBLANES, lanes
    )


def _flush_send_rows(
    scalars: _SendScalars[jax.Ref],
    out_ref: jax.Ref,
    scratch: _SendScratch[jax.Ref, jax.Ref],
    *,
    num_tokens: int,
) -> None:
    """Copy indexed staged rows into ``rows_vmem`` and stream out in chunks.

    Active row indices are clamped to ``[0, num_tokens - 1]`` so VMEM reads
    stay in bounds under ``disable_bounds_checks=True``. Disjoint full chunks
    transfer and retire before any trailing clamped chunk starts, preventing
    concurrent overlapping DMAs when ``rows`` is not a multiple of ``chunk``.

    Args:
        scalars: Prefetched row index and active row count refs.
        out_ref: Output HBM/ANY send buffer ``[rows * 16, H // 16]``.
        scratch: VMEM staging buffer, send buffer, and DMA semaphore.
        num_tokens: Exact number of valid input token rows in ``stage``.
    """
    rows = scratch.rows_vmem.shape[0] // ROW_SUBLANES
    count = jnp.clip(scalars.count[0], 0, rows)
    chunk = min(_SEND_CHUNK_ROWS, rows)

    def _copy_row(row_idx: jax.Array, carry: jax.Array) -> jax.Array:
        """Copy one staged row into its destination slot in ``rows_vmem``."""
        clamped_idx = jnp.clip(scalars.index[row_idx], 0, num_tokens - 1)
        src_offset = pl.multiple_of(clamped_idx * ROW_SUBLANES, ROW_SUBLANES)
        dst_offset = pl.multiple_of(row_idx * ROW_SUBLANES, ROW_SUBLANES)
        scratch.rows_vmem[pl.ds(dst_offset, ROW_SUBLANES)] = scratch.stage[
            pl.ds(src_offset, ROW_SUBLANES)
        ]
        return carry

    def _copy_at(start_row: jax.Array) -> _AsyncCopyLike:
        """Build an async DMA descriptor covering ``[start_row, start_row + chunk)``."""
        first = pl.multiple_of(start_row * ROW_SUBLANES, ROW_SUBLANES)
        return pltpu.make_async_copy(
            scratch.rows_vmem.at[pl.ds(first, chunk * ROW_SUBLANES)],
            out_ref.at[pl.ds(first, chunk * ROW_SUBLANES)],
            scratch.sem.at[0],
        )

    def _copy_and_start_full(chunk_idx: jax.Array, carry: jax.Array) -> jax.Array:
        """Pack rows for full chunk ``chunk_idx`` and launch the outgoing DMA."""
        start_row = chunk_idx * chunk
        lax.fori_loop(start_row, start_row + chunk, _copy_row, 0)
        _copy_at(start_row).start()
        return carry

    def _wait_full(chunk_idx: jax.Array, carry: jax.Array) -> jax.Array:
        """Wait for the outgoing DMA of full chunk ``chunk_idx``."""
        _copy_at(chunk_idx * chunk).wait()
        return carry

    full = count // chunk
    lax.fori_loop(0, full, _copy_and_start_full, 0)
    lax.fori_loop(0, full, _wait_full, 0)

    @pl.when(count > full * chunk)
    def _flush_tail() -> None:
        """Pack remaining active rows and transfer the trailing clamped chunk."""
        lax.fori_loop(full * chunk, count, _copy_row, 0)
        tail_start = jnp.minimum(full * chunk, rows - chunk)
        tail_copy = _copy_at(tail_start)
        tail_copy.start()
        tail_copy.wait()


def _send_kernel(
    scalars: _SendScalars[jax.Ref],
    x_ref: jax.Ref,
    out_ref: jax.Ref,
    scratch: _SendScratch[jax.Ref, jax.Ref],
    *,
    num_tokens: int,
) -> None:
    """Relayout active input rows into whole-tile send blocks and flush to HBM.

    Args:
        scalars: Prefetched send index and active count refs.
        x_ref: Input block reference ``[16, H]`` for the current grid step.
        out_ref: Output HBM/ANY buffer ``[rows * 16, H // 16]``.
        scratch: VMEM stage, send buffer, and DMA semaphore.
        num_tokens: Exact number of valid rows in the input matrix.
    """
    program_idx = pl.program_id(0)
    whole, rest = divmod(num_tokens, _ROWS_PER_TILE)
    if rest == 0:
        _relayout_token_block(x_ref[...], scratch.stage, program_idx)
    else:
        if whole > 0:

            @pl.when(program_idx < whole)
            def _full_block() -> None:
                """Relayout a full 16-row block."""
                _relayout_token_block(x_ref[...], scratch.stage, program_idx)

        # Read only the trailing valid rows so VMEM inputs are never overrun.
        @pl.when(program_idx == whole)
        def _partial_block() -> None:
            """Relayout the trailing partial block of ``rest`` rows."""
            _relayout_token_block(x_ref[pl.ds(0, rest)], scratch.stage, program_idx)

    @pl.when(program_idx == pl.num_programs(0) - 1)
    def _flush() -> None:
        """Copy selected rows and stream them to the output buffer."""
        _flush_send_rows(scalars, out_ref, scratch, num_tokens=num_tokens)


def _validate_send_inputs(
    x: jax.Array, index: jax.Array, count: jax.Array, rows: int
) -> tuple[int, int]:
    """Validate shapes and dtypes for ``copy_send_rows`` before kernel launch.

    Args:
        x: Input activation matrix ``[S, H]`` bfloat16.
        index: Source row index per send slot ``[>= rows]`` int32.
        count: Single-element int32 array giving active send row count.
        rows: Static capacity of the returned send buffer.

    Returns:
        Tuple ``(num_tokens, hidden)``.

    Raises:
        ValueError: If any tensor rank, shape, alignment, or dtype is invalid.
    """
    if x.ndim != _TOKENS_NDIM:
        msg = f"copy_send_rows takes bf16 rows of 2048k elements, got {x.shape}"
        raise ValueError(msg)
    num_tokens, hidden = x.shape
    if num_tokens <= 0 or rows <= 0 or not row_copy_supported(x.dtype, hidden):
        msg = f"copy_send_rows takes bf16 rows of 2048k elements, got {x.shape}"
        raise ValueError(msg)
    if index.ndim != 1 or index.shape[0] < rows or index.dtype != jnp.int32:
        msg = (
            f"copy_send_rows requires 1D int32 index with length >= {rows}, "
            f"got shape {index.shape} and dtype {index.dtype}"
        )
        raise ValueError(msg)
    if count.shape != (1,) or count.dtype != jnp.int32:
        msg = (
            "copy_send_rows requires int32 count of shape (1,), "
            f"got shape {count.shape} and dtype {count.dtype}"
        )
        raise ValueError(msg)
    return num_tokens, hidden


@functools.partial(jax.jit, static_argnames=("rows", "options"))
def copy_send_rows(
    x: jax.Array,
    index: jax.Array,
    count: jax.Array,
    rows: int,
    *,
    options: RowCopyOptions = DEFAULT_ROW_COPY_OPTIONS,
) -> jax.Array:
    """Build the whole-tile send buffer for ragged all-to-all.

    Row ``r`` of the returned ``[rows, 16, H // 16]`` buffer holds row
    ``clip(index[r], 0, S - 1)`` of ``x`` for ``r < clip(count[0], 0, rows)``;
    rows at or past ``count[0]`` hold unspecified values and must not be read.

    Args:
        x: Input activation matrix ``[S, H]`` bfloat16.
        index: Source row index per send slot ``[>= rows]`` int32.
        count: Single-element int32 array giving active send row count.
        rows: Static capacity of the returned send buffer.
        options: VMEM budget override and CPU interpret setting.

    Returns:
        Whole-tile send buffer ``[rows, 16, H // 16]`` bfloat16.

    Raises:
        ValueError: If shapes, dtypes, alignments, or VMEM budget checks fail.
    """
    num_tokens, hidden = _validate_send_inputs(x, index, count, rows)
    vmem_limit = _send_vmem_limit_bytes(num_tokens, hidden, rows, x.dtype.itemsize)
    if not copy_send_rows_fits(
        num_tokens,
        hidden,
        rows,
        x.dtype,
        vmem_budget_bytes=options.vmem_budget_bytes,
    ):
        msg = f"copy_send_rows: {rows} rows do not fit VMEM"
        raise ValueError(msg)

    lanes = hidden // ROW_SUBLANES
    num_chunks = pl.cdiv(num_tokens, _ROWS_PER_TILE)
    is_interpret, interpret_params = _resolve_interpret(interpret=options.interpret)
    if is_interpret:
        # Transfer raw 16-bit payloads in interpret mode so CPU BlockSpec
        # padding preserves bf16 NaN payload bits identically to TPU hardware.
        work_x = lax.bitcast_convert_type(x, jnp.uint16)
        work_dtype = jnp.uint16
        out_shape: jax.ShapeDtypeStruct | pl.MemoryRef = jax.ShapeDtypeStruct(
            (rows * ROW_SUBLANES, lanes), work_dtype
        )
        out_spec = pl.BlockSpec(memory_space=pl.ANY)
    else:
        work_x = x
        work_dtype = x.dtype
        out_shape = pltpu.HBM((rows * ROW_SUBLANES, lanes), work_dtype)
        out_spec = pl.BlockSpec(memory_space=pltpu.HBM)

    def _input_index_map(
        chunk_idx: jax.Array, _scalars: jax.Ref
    ) -> tuple[jax.Array, int]:
        """Map grid chunk index to the corresponding 16-row block of ``x``."""
        return (chunk_idx, 0)

    scalars = _SendScalars(index=index, count=count)
    scratch_spec = _SendScratch(
        stage=pltpu.VMEM(
            (num_chunks * _ROWS_PER_TILE * ROW_SUBLANES, lanes), work_dtype
        ),
        rows_vmem=pltpu.VMEM((rows * ROW_SUBLANES, lanes), work_dtype),
        sem=pltpu.SemaphoreType.DMA((1,)),
    )
    out = pl.pallas_call(
        functools.partial(_send_kernel, num_tokens=num_tokens),
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_chunks,),
            in_specs=[pl.BlockSpec((_ROWS_PER_TILE, hidden), _input_index_map)],
            out_specs=out_spec,
            scratch_shapes=[scratch_spec],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            disable_bounds_checks=True,
            vmem_limit_bytes=vmem_limit,
        ),
        name=f"row_copy_send-s_{num_tokens}-r_{rows}-h_{hidden}",
        interpret=interpret_params,
    )(scalars, work_x)
    if is_interpret:
        out = lax.bitcast_convert_type(out, x.dtype)
    return out.reshape(rows, ROW_SUBLANES, lanes)
