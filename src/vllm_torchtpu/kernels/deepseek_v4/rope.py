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

import dataclasses
import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.deepseek_v41.cost_estimates import latency_cost_estimate
from vllm_torchtpu.layers.core.quantization import dtype_max
from vllm_torchtpu.utils import largest_divisor

# Native lane count; the roped channels are the tail of the last lane block.
LANE = 128

DEFAULT_VMEM_LIMIT_BYTES = 100 * 1024 * 1024
# Up to this many tokens (decode buckets) a call claims only the VMEM its
# windows need (at least this much), so XLA can keep other buffers and the
# next layer's weight prefetches in VMEM across it.
_DECODE_TOKENS = 64
_DECODE_VMEM_MIN_BYTES = 16 * 1024 * 1024
# Measured on v7 (DSv4.1, 16-1024 tokens): ~1.8 us + 5.7 ns per token.
_US_FIXED = 1.8
_US_PER_TOKEN = 0.0057


def _compiler_params(num_tokens: int, x_block_shape, dtype) -> pltpu.CompilerParams:
    limit = DEFAULT_VMEM_LIMIT_BYTES
    if num_tokens <= _DECODE_TOKENS:
        # Up to six windows of the x block (in, out, quantized out), FP32
        # temporaries of it, and the cos/sin rows; x2 headroom.
        block = math.prod(x_block_shape)
        need = 2 * block * (6 * jnp.dtype(dtype).itemsize + 2 * 4) + 4 * LANE * 4 * 128
        limit = min(limit, max(2 * need, _DECODE_VMEM_MIN_BYTES))
    return pltpu.CompilerParams(vmem_limit_bytes=limit, disable_bounds_checks=True)


def _cost_estimate(num_tokens: int) -> pl.CostEstimate:
    # Latency-bound at decode sizes: XLA hides weight prefetches behind a
    # call only by its estimate's flops. See deepseek_v41/cost_estimates.
    return latency_cost_estimate(_US_FIXED + _US_PER_TOKEN * num_tokens)


# Headroom over the pipeline buffers when a call asks only for what it needs.
_VMEM_MARGIN_BYTES = 8 * 1024 * 1024


def _padded_block_bytes(shape: tuple[int, ...], dtype: jnp.dtype) -> int:
    """VMEM bytes of one block, rounded to whole (32, 128) tiles."""
    *lead, rows, lanes = (1, *shape) if len(shape) == 1 else shape
    rows, lanes = -(-rows // 32) * 32, -(-lanes // LANE) * LANE
    count = 1
    for n in lead:
        count *= n
    return count * rows * lanes * jnp.dtype(dtype).itemsize


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class CosSinRef(pltpu.BufferedRef):
    """Per-token gather of ``cos_sin_cache`` rows into a ``(tile_n, rotary_dim)``"""

    tile_n: int = dataclasses.field(metadata=dict(static=True))

    @classmethod
    def create(
        cls, *, spec: pl.BlockSpec, dtype: jnp.dtype, buffer_count: int, tile_n: int
    ) -> "CosSinRef":
        standard_ref = pltpu.BufferedRef.create(
            spec=spec,
            dtype_or_type=dtype,
            buffer_type=pltpu.BufferType.INPUT,
            buffer_count=buffer_count,
            grid_rank=1,
            use_lookahead=False,
        )
        return cls(
            tile_n=tile_n,
            **{
                f.name: getattr(standard_ref, f.name)
                for f in dataclasses.fields(pltpu.BufferedRef)
            },
        )

    def copy_in(
        self,
        src_ref: tuple[jax.Ref, jax.Ref],
        grid_indices: tuple[int | jax.Array, ...],
    ) -> None:
        cos_sin_cache_ref, positions_ref = src_ref
        slot = self.current_copy_in_slot
        sem = self.sem_recvs.at[slot]
        pid = grid_indices[0]

        dest_ref = self.window_ref.at[slot]  # (tile_n, rotary_dim)
        width = self.window_ref.shape[-1]

        @pl.loop(0, self.tile_n, unroll=True)
        def _(i):
            position = positions_ref[pid * self.tile_n + i]
            src = cos_sin_cache_ref.at[position, pl.ds(0, width)]
            pltpu.make_async_copy(src, dest_ref.at[i, :], sem).start()

    def wait_in(
        self,
        src_ref: tuple[jax.Ref, jax.Ref],
        grid_indices: tuple[int | jax.Array, ...],
    ) -> None:
        del src_ref, grid_indices
        slot = self.current_wait_in_slot
        vmem_ref = self.window_ref.at[slot]
        pltpu.make_async_copy(vmem_ref, vmem_ref, self.sem_recvs.at[slot]).wait()


def _lane_gather(operand: jax.Array, indices: jax.Array) -> jax.Array:
    """``out[b..., i] = operand[b..., indices[i]]`` over the last axis.

    The leading axes come along as batch dimensions. ``indices`` is a constant
    1-D array.
    """
    rank = operand.ndim
    lanes = indices.shape[0]
    coords = jnp.broadcast_to(indices, (*operand.shape[:-1], lanes))[..., None]
    batching = tuple(range(rank - 1))
    dimension_numbers = jax.lax.GatherDimensionNumbers(
        offset_dims=(),
        collapsed_slice_dims=(rank - 1,),
        start_index_map=(rank - 1,),
        operand_batching_dims=batching,
        start_indices_batching_dims=batching,
    )
    return jax.lax.gather(
        operand,
        coords,
        dimension_numbers=dimension_numbers,
        slice_sizes=(1,) * rank,
        unique_indices=False,
        mode=jax.lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )


def _cos_sin_lanes(
    cos_sin: jax.Array, *, rotary_dim: int, inverse: bool
) -> tuple[jax.Array, jax.Array]:
    """The reference's ``np.split`` + ``np.repeat(..., 2)``, over a whole block.

    ``cos_sin`` is one packed ``[cos | sin]`` row per token. The reference splits
    it in half, repeats each half so both channels of a pair share a frequency,
    rotates ``x[..., -rotary_dim:]`` and concatenates the NoPE part back on.

    A kernel block is ``LANE`` lanes wide and the roped channels are its tail, so
    rather than slicing them out we widen cos/sin to the full block and hand the
    NoPE lanes the identity rotation -- multiplying by ``cos = 1``, ``sin = 0``
    is exactly the reference's pass-through concatenation::

        lane      0 ... 63 | 64  65  66  67 ...   (LANE 128, rotary_dim 64)
        channel   -- NoPE -|  0   1   2   3
        cos       1 ...  1 | c0  c0  c1  c1       <- np.repeat(cos, 2)
        sin       0 ...  0 | s0  s0  s1  s1
    """
    half = rotary_dim // 2
    channel = jnp.arange(LANE) - (LANE - rotary_dim)  # < 0 on the NoPE lanes
    is_rot = channel >= 0
    # ``np.repeat(..., 2)``: channels 2k and 2k+1 both read frequency k. Clamped
    # to keep the gather in bounds on the NoPE lanes, replaced just below.
    freq = jnp.maximum(channel, 0) // 2

    cos = _lane_gather(cos_sin, freq)  # np.split(...)[0], repeated
    sin = _lane_gather(cos_sin, half + freq)  # np.split(...)[1], repeated
    if inverse:
        sin = -sin
    return jnp.where(is_rot, cos, 1.0), jnp.where(is_rot, sin, 0.0)


def _rotate_gptj(x: jax.Array) -> jax.Array:
    """The reference's ``rotated``: ``[-x1, x0, -x3, x2, ...]`` along the lanes.

    ``np.stack([-x[..., 1::2], x[..., 0::2]], -1).reshape(...)`` says, lane by
    lane, "take the partner lane ``i ^ 1``, negated on the even ones" -- a
    constant-index lane shuffle and a sign, no reshape. Lane parity may be read
    for channel parity because ``LANE - rotary_dim`` is even.
    """
    lane = jnp.arange(LANE)
    sign = jnp.where(lane % 2 == 0, -1.0, 1.0).astype(jnp.float32)
    return _lane_gather(x, lane ^ 1) * sign


def _rope_body(
    x_ref: jax.Ref,
    cos_sin_ref: jax.Ref,
    *out_refs: jax.Ref,
    rotary_dim: int,
    inverse: bool,
    out_dtype: jnp.dtype,
    quant_dtype: jnp.dtype | None,
    power_of_two: bool = False,
    weighted: bool = False,
) -> None:
    """Process one ``(tile_n, [num_heads,] LANE)`` chunk.

    Without ``quant_dtype`` the whole rotated chunk (NoPE lanes pass through via
    the identity rotation) is written to the single ``out_ref``. With it, the
    rotated chunk is quantized along the lanes and written to the
    ``(q_ref, scale_ref)`` outputs instead; ``weighted`` reads a per-row weight
    ref first and writes ``weight * scale`` in place of the scale.
    """
    x = x_ref[...].astype(jnp.float32)
    cos, sin = _cos_sin_lanes(cos_sin_ref[...], rotary_dim=rotary_dim, inverse=inverse)
    if x.ndim == 3:  # [tokens, heads, lanes]: cos/sin are per token
        cos = cos[:, None, :]
        sin = sin[:, None, :]

    rotated = _rotate_gptj(x)
    y = x * cos + rotated * sin

    if quant_dtype is None:
        (out_ref,) = out_refs
        out_ref[...] = y.astype(out_dtype)
        return

    if weighted:
        weight_ref, q_ref, scale_ref = out_refs
    else:
        q_ref, scale_ref = out_refs
    qmax = dtype_max(quant_dtype)
    if power_of_two:
        # Match a standalone RoPE output followed by the Indexer quantizer.
        y = y.astype(out_dtype).astype(jnp.float32)
        amax = jnp.maximum(jnp.max(jnp.abs(y), axis=-1, keepdims=True), 1e-4)
        scale = jnp.exp2(jnp.ceil(jnp.log2(amax / qmax)))
        q_ref[...] = (y / scale).astype(quant_dtype)
        scale = scale.reshape(scale_ref.shape)
        if weighted:
            scale = weight_ref[...].astype(jnp.float32) * scale
        scale_ref[...] = scale
        return

    # One scale per row, i.e. over the whole ``LANE``-wide channel axis.
    abs_max = jnp.max(jnp.abs(y), axis=-1, keepdims=True)
    scale = abs_max / qmax
    scale_inv = jnp.where(abs_max == 0.0, 0.0, 1.0 / scale)
    q_ref[...] = (y * scale_inv).astype(quant_dtype)
    scale = scale.reshape(scale_ref.shape)
    if weighted:
        scale = weight_ref[...].astype(jnp.float32) * scale
    scale_ref[...] = scale


def _kernel(
    # scalar prefetch (positions), then the HBM inputs x and either the
    # cos_sin_cache table (gathered per token) or the step's cos/sin rows
    *refs: jax.Ref,
    num_tiles: int,
    tile_n: int,
    x_block_shape: tuple[int, ...],
    scale_block_shape: tuple[int, ...],
    lane_block: int,
    rotary_dim: int,
    inverse: bool,
    in_dtype: jnp.dtype,
    out_dtype: jnp.dtype,
    cos_sin_dtype: jnp.dtype,
    quant_dtype: jnp.dtype | None,
    power_of_two: bool = False,
    weight_dtype: jnp.dtype | None = None,
    given_rows: bool = False,
) -> None:
    if given_rows:
        positions_ref = None
        x_hbm_ref, cos_sin_hbm_ref, *out_hbm_refs = refs
    else:
        positions_ref, x_hbm_ref, cos_sin_hbm_ref, *out_hbm_refs = refs

    def x_index_map(i):
        if len(x_block_shape) == 3:
            return (i, 0, lane_block)
        return (i, lane_block)

    x_spec = pl.BlockSpec(
        block_shape=x_block_shape, memory_space=pltpu.VMEM, index_map=x_index_map
    )

    cos_sin_spec = pl.BlockSpec(
        block_shape=(tile_n, rotary_dim),
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i, 0),
    )
    if given_rows:
        cos_sin_alloc = pltpu.BufferedRef.input(
            cos_sin_spec, cos_sin_dtype, buffer_count=2
        )
        cos_sin_args = cos_sin_hbm_ref
    else:
        cos_sin_alloc = CosSinRef.create(
            spec=cos_sin_spec, dtype=cos_sin_dtype, buffer_count=2, tile_n=tile_n
        )
        cos_sin_args = (cos_sin_hbm_ref, positions_ref)

    if quant_dtype is None:
        # ``out`` is aliased onto ``x`` in HBM (same pattern as qnorm_rope), but
        # the VMEM windows are kept separate: input(2) + output(2).
        #
        # Do not use a shared ``input_output(..., buffer_count=2)`` window here.
        # On JAX < 0.12 the pipeline prefetches tile i+1 into the slot whose async
        # writeback of tile i-1 is only awaited at the end of the step, so the
        # prefetch can overwrite rows that output DMA has not read yet (>= 3
        # tiles), producing non-deterministic results. With separate windows the
        # prefetch only touches input slots, and an output slot is rewritten by
        # the body only after its previous writeback was awaited, while input
        # DMA, compute and writeback still fully overlap.
        (out_hbm_ref,) = out_hbm_refs
        x_ref_args = (x_hbm_ref,)
        out_ref_args = (out_hbm_ref,)
        out_specs = [x_spec]
        x_alloc = pltpu.BufferedRef.input(x_spec, in_dtype, buffer_count=2)
        out_allocs = (pltpu.BufferedRef.output(x_spec, out_dtype, buffer_count=2),)
    else:
        *weight_hbm_refs, q_hbm_ref, scale_hbm_ref = out_hbm_refs
        x_ref_args = (x_hbm_ref,)
        out_ref_args = (q_hbm_ref, scale_hbm_ref)
        q_spec = pl.BlockSpec(
            block_shape=x_block_shape,
            memory_space=pltpu.VMEM,
            index_map=x_index_map,
        )
        scale_spec = pl.BlockSpec(
            block_shape=scale_block_shape,
            memory_space=pltpu.VMEM,
            # Same block as ``q``, minus the channel axis it reduces away.
            index_map=lambda i: x_index_map(i)[:-1],
        )
        out_specs = [q_spec, scale_spec]
        x_alloc = pltpu.BufferedRef.input(x_spec, in_dtype, buffer_count=2)
        out_allocs = (
            pltpu.BufferedRef.output(q_spec, quant_dtype, buffer_count=2),
            pltpu.BufferedRef.output(scale_spec, jnp.float32, buffer_count=2),
        )
    weighted = weight_dtype is not None
    weight_specs, weight_allocs, weight_args = [], (), ()
    if weighted:
        weight_specs = [scale_spec]
        weight_allocs = (
            pltpu.BufferedRef.input(scale_spec, weight_dtype, buffer_count=2),
        )
        weight_args = tuple(weight_hbm_refs)

    pipeline = pltpu.emit_pipeline(
        functools.partial(
            _rope_body,
            rotary_dim=rotary_dim,
            inverse=inverse,
            out_dtype=out_dtype,
            quant_dtype=quant_dtype,
            power_of_two=power_of_two,
            weighted=weighted,
        ),
        grid=(num_tiles,),
        in_specs=[x_spec, cos_sin_spec, *weight_specs],
        out_specs=out_specs,
    )

    @pl.with_scoped(allocations=(x_alloc, cos_sin_alloc, *weight_allocs, *out_allocs))
    def _run(allocations):
        pipeline(
            *x_ref_args,
            cos_sin_args,
            *weight_args,
            *out_ref_args,
            allocations=allocations,
        )

    _run()


def _qnorm_rope_body(
    x_ref: jax.Ref,
    cos_sin_ref: jax.Ref,
    out_ref: jax.Ref,
    *,
    rotary_dim: int,
    eps: float,
    inverse: bool,
    out_dtype: jnp.dtype,
) -> None:
    """Process one ``(tile_n, num_heads, head_dim)`` chunk.

    Per-head RMSNorm (no weight) over the whole ``head_dim``, then the same
    rotation ``_rope_body`` applies.
    """
    x = x_ref[...].astype(jnp.float32)
    rms = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
    y = x * rms

    # Only the last lane block holds roped channels; the rest of the row passes
    # through with nothing but the norm applied.
    tail = y[..., -LANE:]
    cos, sin = _cos_sin_lanes(cos_sin_ref[...], rotary_dim=rotary_dim, inverse=inverse)
    assert tail.ndim == 3
    cos = cos[:, None, :]
    sin = sin[:, None, :]
    roped = tail * cos + _rotate_gptj(tail) * sin

    out_ref[...] = jnp.concatenate([y[..., :-LANE], roped], axis=-1).astype(out_dtype)


def _qnorm_rope_kernel(
    # scalar prefetch
    positions_ref: jax.Ref,
    # HBM inputs
    x_hbm_ref: jax.Ref,
    cos_sin_cache_hbm_ref: jax.Ref,
    # HBM output, aliased onto x_hbm_ref
    out_hbm_ref: jax.Ref,
    *,
    num_tiles: int,
    tile_n: int,
    x_block_shape: tuple[int, ...],
    rotary_dim: int,
    eps: float,
    inverse: bool,
    in_dtype: jnp.dtype,
    cos_sin_dtype: jnp.dtype,
) -> None:
    x_spec = pl.BlockSpec(
        block_shape=x_block_shape,
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i, 0, 0),
    )
    cos_sin_spec = pl.BlockSpec(
        block_shape=(tile_n, rotary_dim),
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i, 0),
    )
    cos_sin_alloc = CosSinRef.create(
        spec=cos_sin_spec, dtype=cos_sin_dtype, buffer_count=2, tile_n=tile_n
    )

    pipeline = pltpu.emit_pipeline(
        functools.partial(
            _qnorm_rope_body,
            rotary_dim=rotary_dim,
            eps=eps,
            inverse=inverse,
            out_dtype=in_dtype,
        ),
        grid=(num_tiles,),
        in_specs=[x_spec, cos_sin_spec],
        out_specs=[x_spec],
    )
    allocations = (
        pltpu.BufferedRef.input(x_spec, in_dtype, buffer_count=2),
        cos_sin_alloc,
        pltpu.BufferedRef.output(x_spec, in_dtype, buffer_count=2),
    )

    @pl.with_scoped(allocations=allocations)
    def _run(allocations):
        pipeline(
            x_hbm_ref,
            (cos_sin_cache_hbm_ref, positions_ref),
            out_hbm_ref,
            allocations=allocations,
        )

    _run()


def _rope_call(
    x: jax.Array,
    positions: jax.Array | None,
    cos_sin_cache: jax.Array,
    *,
    inverse: bool,
    quant_dtype: jnp.dtype | None,
    power_of_two: bool = False,
    row_weights: jax.Array | None = None,
    hbm_outputs: bool = False,
    name: str,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Builds the ``pallas_call``; see the public wrappers for the contract.

    ``positions=None`` means ``cos_sin_cache`` already holds each token's
    ``[cos | sin]`` row (``[num_tokens, rotary_dim]``), read as a plain block
    instead of one row DMA per token."""
    if x.ndim not in (2, 3):
        raise ValueError(f"x must be rank 2 or 3, got {x.shape}")
    given_rows = positions is None
    if given_rows:
        assert cos_sin_cache.shape[0] == x.shape[0]
    else:
        assert positions.ndim == 1 and positions.shape[0] == x.shape[0]
    assert cos_sin_cache.ndim == 2

    num_tokens = x.shape[0]
    head_dim = x.shape[-1]
    rows_per_token = x.shape[1] if x.ndim == 3 else 1
    rotary_dim = cos_sin_cache.shape[1]

    assert head_dim % LANE == 0
    assert rotary_dim % 2 == 0 and rotary_dim <= LANE
    if quant_dtype is not None and head_dim != LANE:
        # Only the last lane block is pipelined in, but the scale is a reduction
        # over the whole row, so the two have to coincide (the indexer's head_dim
        # is exactly LANE).
        raise ValueError(f"quantization requires head_dim == {LANE}, got {head_dim}")

    tile_n = largest_divisor(num_tokens, cap=128)
    assert num_tokens % tile_n == 0
    if row_weights is not None:
        # The weights ride in the scales' (tile_n, ...) blocks: a packed dtype
        # needs whole sublane tiles there (BF16: 16 rows; 144 tokens give
        # tile_n 72), else read them as FP32, which the kernel converts to.
        packing = 4 // jnp.dtype(row_weights.dtype).itemsize
        if tile_n != num_tokens and tile_n % (8 * packing):
            row_weights = row_weights.astype(jnp.float32)

    x_block_shape = (tile_n, rows_per_token, LANE) if x.ndim == 3 else (tile_n, LANE)
    # One scale per row: x.shape minus the channel axis.
    scale_block_shape = x_block_shape[:-1]
    kernel = functools.partial(
        _kernel,
        num_tiles=num_tokens // tile_n,
        tile_n=tile_n,
        x_block_shape=x_block_shape,
        scale_block_shape=scale_block_shape,
        lane_block=head_dim // LANE - 1,  # last lane block has the roped channels
        rotary_dim=rotary_dim,
        inverse=inverse,
        in_dtype=x.dtype,
        out_dtype=x.dtype,
        cos_sin_dtype=cos_sin_cache.dtype,
        quant_dtype=quant_dtype,
        power_of_two=power_of_two,
        weight_dtype=None if row_weights is None else row_weights.dtype,
        given_rows=given_rows,
    )

    weights = ()
    if row_weights is not None:
        assert quant_dtype is not None and row_weights.shape == x.shape[:-1]
        weights = (row_weights,)

    if quant_dtype is None:
        out_shape = jax.ShapeDtypeStruct(x.shape, x.dtype)
        out_specs = pl.BlockSpec(memory_space=pltpu.HBM)
        # x (after the scalar prefetch, if any) -> out
        input_output_aliases = {0 if given_rows else 1: 0}
    else:
        # A plain ShapeDtypeStruct lets XLA keep the outputs in VMEM; a
        # consumer that reads them from HBM then waits on a copy out.
        space = pltpu.HBM if hbm_outputs else jax.ShapeDtypeStruct
        out_shape = (
            space(shape=x.shape, dtype=quant_dtype),
            space(shape=x.shape[:-1], dtype=jnp.float32),
        )
        out_specs = (
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        )
        input_output_aliases = {}

    if given_rows:
        # Every pipelined block is double-buffered, and the body holds a few
        # FP32 copies of the x block (x, its rotation, y, cos/sin). Asking for
        # no more than that leaves XLA the rest of VMEM for the neighbours'
        # operands across the call (measured for the from-rows calls; the
        # table path keeps _compiler_params' limit).
        blocks = [
            (x_block_shape, x.dtype),
            ((tile_n, rotary_dim), cos_sin_cache.dtype),
            (x_block_shape, x.dtype if quant_dtype is None else quant_dtype),
        ]
        if quant_dtype is not None:
            blocks.append((scale_block_shape, jnp.float32))
        if row_weights is not None:
            blocks.append((scale_block_shape, row_weights.dtype))
        compiler_params = pltpu.CompilerParams(
            vmem_limit_bytes=_VMEM_MARGIN_BYTES
            + 2 * sum(_padded_block_bytes(shape, dtype) for shape, dtype in blocks)
            + 4 * _padded_block_bytes(x_block_shape, jnp.float32),
            disable_bounds_checks=True,
        )
    else:
        compiler_params = _compiler_params(num_tokens, x_block_shape, x.dtype)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0 if given_rows else 1,
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),  # x
            pl.BlockSpec(memory_space=pltpu.HBM),  # cos_sin_cache or its rows
        )
        + (pl.BlockSpec(memory_space=pltpu.HBM),) * len(weights),  # row_weights
        out_specs=out_specs,
    )
    scalars = () if given_rows else (positions,)

    return pl.pallas_call(
        kernel,
        out_shape=out_shape,
        grid_spec=grid_spec,
        input_output_aliases=input_output_aliases,
        compiler_params=compiler_params,
        cost_estimate=_cost_estimate(num_tokens),
        name=name,
    )(*scalars, x, cos_sin_cache, *weights)


@functools.partial(
    jax.jit,
    static_argnames=("inverse", "name"),
    donate_argnames=("x",),
)
def rope(
    x: jax.Array,  # [num_tokens, head_dim] | [num_tokens, num_heads, head_dim]
    positions: jax.Array,  # [num_tokens] int
    cos_sin_cache: jax.Array,  # [max_position, rotary_dim] float32
    *,
    inverse: bool = False,
    name: str = "rope",
) -> jax.Array:
    """Applies DeepSeek-V4 RoPE to the trailing ``rotary_dim`` channels of ``x``.

    Args:
      x: ``[num_tokens, head_dim]`` or ``[num_tokens, num_heads, head_dim]``.
      positions: ``[num_tokens]``, the RoPE position of each token.
      cos_sin_cache: ``[max_position, rotary_dim]``, ``[cos | sin]`` packed side
        by side (``rotary_dim // 2`` columns each), as built by
        ``DeepseekV4ScalingRotaryEmbedding``.
      inverse: negate ``sin``, i.e. apply the transposed rotation.
      name: kernel name.

    Returns:
      ``x`` with the trailing ``rotary_dim`` channels rotated, same shape and
      dtype. ``x`` is donated -- the kernel updates the buffer in place.
    """
    return _rope_call(
        x,
        positions,
        cos_sin_cache,
        inverse=inverse,
        quant_dtype=None,
        name=name,
    )


@functools.partial(
    jax.jit,
    static_argnames=("inverse", "name"),
    donate_argnames=("x",),
)
def rope_from_rows(
    x: jax.Array,  # [num_tokens, head_dim] | [num_tokens, num_heads, head_dim]
    rows: jax.Array,  # [num_tokens, rotary_dim] float32
    *,
    inverse: bool = False,
    name: str = "rope",
) -> jax.Array:
    """``rope`` with each token's ``[cos | sin]`` row given (``rows[t]`` =
    ``cos_sin_cache[positions[t]]``, gathered once per step by the caller)."""
    return _rope_call(x, None, rows, inverse=inverse, quant_dtype=None, name=name)


@functools.partial(
    jax.jit,
    static_argnames=("eps", "inverse", "name"),
    donate_argnames=("x",),
)
def qnorm_rope(
    x: jax.Array,  # [num_tokens, num_heads, head_dim] | [num_tokens, head_dim]
    positions: jax.Array,  # [num_tokens] int
    cos_sin_cache: jax.Array,  # [max_position, rotary_dim] float32
    *,
    eps: float = 1e-6,
    inverse: bool = False,
    name: str = "qnorm_rope",
) -> jax.Array:
    """Per-head RMSNorm (no weight) fused with DeepSeek-V4 RoPE."""
    assert x.ndim == 3
    assert positions.ndim == 1 and positions.shape[0] == x.shape[0]
    assert cos_sin_cache.ndim == 2

    num_tokens = x.shape[0]
    head_dim = x.shape[-1]
    rows_per_token = x.shape[1]
    rotary_dim = cos_sin_cache.shape[1]
    assert head_dim % LANE == 0
    assert rotary_dim % 2 == 0 and rotary_dim <= LANE
    tile_n = largest_divisor(num_tokens, cap=64)

    x_block_shape = (tile_n, rows_per_token, head_dim)
    kernel = functools.partial(
        _qnorm_rope_kernel,
        num_tiles=num_tokens // tile_n,
        tile_n=tile_n,
        x_block_shape=x_block_shape,
        rotary_dim=rotary_dim,
        eps=eps,
        inverse=inverse,
        in_dtype=x.dtype,
        cos_sin_dtype=cos_sin_cache.dtype,
    )

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),  # x
            pl.BlockSpec(memory_space=pltpu.HBM),  # cos_sin_cache
        ),
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
    )

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid_spec=grid_spec,
        input_output_aliases={1: 0},  # x (after the scalar prefetch) -> out
        compiler_params=_compiler_params(num_tokens, x_block_shape, x.dtype),
        cost_estimate=_cost_estimate(num_tokens),
        name=name,
    )(positions, x, cos_sin_cache)


@functools.partial(
    jax.jit, static_argnames=("inverse", "quant_dtype", "power_of_two", "name")
)
def rope_quant(
    x: jax.Array,  # [num_tokens, head_dim] | [num_tokens, num_heads, head_dim]
    positions: jax.Array,  # [num_tokens] int
    cos_sin_cache: jax.Array,  # [max_position, rotary_dim] float32
    *,
    inverse: bool = False,
    quant_dtype: jnp.dtype = jnp.float8_e4m3fn,
    power_of_two: bool = False,
    row_weights: jax.Array | None = None,
    name: str = "rope_quant",
) -> tuple[jax.Array, jax.Array]:
    """RoPE fused with per-row dynamic quantization of the rotated values.

    Same rotation as ``rope``, but the result is quantized to ``quant_dtype``
    inside the kernel. ``power_of_two`` preserves input-dtype rounding after
    rotation, then uses the V4.1 Indexer E4M3 power-of-two scale contract.
    ``row_weights`` (``x.shape[:-1]``) returns ``row_weights * scale`` (in
    FP32) in place of the scale, saving the caller an XLA op over it.
    """
    return _rope_call(
        x,
        positions,
        cos_sin_cache,
        inverse=inverse,
        quant_dtype=quant_dtype,
        power_of_two=power_of_two,
        row_weights=row_weights,
        name=name,
    )


@functools.partial(
    jax.jit,
    static_argnames=("inverse", "quant_dtype", "power_of_two", "hbm_outputs", "name"),
)
def rope_quant_from_rows(
    x: jax.Array,  # [num_tokens, head_dim] | [num_tokens, num_heads, head_dim]
    rows: jax.Array,  # [num_tokens, rotary_dim] float32
    *,
    inverse: bool = False,
    quant_dtype: jnp.dtype = jnp.float8_e4m3fn,
    power_of_two: bool = False,
    row_weights: jax.Array | None = None,
    hbm_outputs: bool = False,
    name: str = "rope_quant",
) -> tuple[jax.Array, jax.Array]:
    """``rope_quant`` with each token's ``[cos | sin]`` row given (see
    ``rope_from_rows``). ``hbm_outputs`` pins both outputs to HBM, for a
    consumer that reads them from there."""
    return _rope_call(
        x,
        None,
        rows,
        inverse=inverse,
        quant_dtype=quant_dtype,
        power_of_two=power_of_two,
        row_weights=row_weights,
        hbm_outputs=hbm_outputs,
        name=name,
    )
