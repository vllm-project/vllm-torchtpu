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

import functools
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.layers.core.quantization import dtype_max
from vllm_torchtpu.utils import largest_divisor

# Native lane/sublane counts; the roped channels are the tail of the last lane block.
LANE = 128
SUBLANE = 8

DEFAULT_VMEM_LIMIT_BYTES = 100 * 1024 * 1024


def _select_tile_n(num_tokens: int, *, cap: int, align_sublane: bool) -> int:
    """Pick token tile size dividing ``num_tokens`` (at most ``cap``).

    For 2D multi-head inputs, dim 0 is the sublane-tiled axis so multi-tile
    slicing requires ``tile_n`` to be a multiple of ``SUBLANE`` (8). Callers
    fall back to the 3D path when ``num_tokens > cap`` is not divisible by 8.
    """
    if align_sublane and num_tokens > cap:
        assert num_tokens % SUBLANE == 0
        return largest_divisor(num_tokens // SUBLANE, cap=cap // SUBLANE) * SUBLANE
    return largest_divisor(num_tokens, cap=cap)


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
    quant_dtype: jax.typing.DTypeLike | None,
    head_dim: int,
    reshape_heads: bool = False,
) -> None:
    """Process one ``(tile_n, [num_heads,] LANE)`` chunk.

    Without ``quant_dtype`` the rotation is written back into ``x_ref`` in place.
    With it, the rotated chunk is quantized along the lanes and written to the
    ``(q_ref, scale_ref)`` outputs instead.
    """
    x = x_ref[...].astype(jnp.float32)
    if reshape_heads:
        x = x.reshape(x.shape[0], -1, head_dim)
    cos, sin = _cos_sin_lanes(cos_sin_ref[...], rotary_dim=rotary_dim, inverse=inverse)
    if x.ndim == 3:  # [tokens, heads, lanes]: cos/sin are per token
        cos = cos[:, None, :]
        sin = sin[:, None, :]

    rotated = _rotate_gptj(x)
    y = x * cos + rotated * sin

    if quant_dtype is None:
        x_ref[...] = y.astype(out_dtype)
        return

    q_ref, scale_ref = out_refs
    qmax = dtype_max(quant_dtype)
    # One scale per row, i.e. over the whole ``LANE``-wide channel axis.
    abs_max = jnp.max(jnp.abs(y), axis=-1, keepdims=True)
    scale = abs_max / qmax
    scale_inv = jnp.where(abs_max == 0.0, 0.0, 1.0 / scale)
    q_ref[...] = (y * scale_inv).astype(quant_dtype)
    scale_ref[...] = scale.reshape(scale_ref.shape)


def _kernel(
    # HBM inputs
    x_hbm_ref: jax.Ref,
    cos_sin_hbm_ref: jax.Ref,
    # HBM outputs: (out,) aliased onto x_hbm_ref, or (q, scales) when quantizing
    *out_hbm_refs: jax.Ref,
    num_tiles: int,
    tile_n: int,
    in_block_shape: tuple[int, ...],
    out_block_shape: tuple[int, ...],
    scale_block_shape: tuple[int, ...],
    head_dim: int,
    lane_block: int,
    rotary_dim: int,
    inverse: bool,
    in_dtype: jnp.dtype,
    out_dtype: jnp.dtype,
    cos_sin_dtype: jnp.dtype,
    quant_dtype: jax.typing.DTypeLike | None,
    reshape_heads: bool = False,
) -> None:
    def in_index_map(i):
        if len(in_block_shape) == 3:
            return (i, 0, lane_block)
        return (i, lane_block if quant_dtype is None else 0)

    in_spec = pl.BlockSpec(
        block_shape=in_block_shape, memory_space=pltpu.VMEM, index_map=in_index_map
    )

    cos_sin_spec = pl.BlockSpec(
        block_shape=(tile_n, rotary_dim),
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i, 0),
    )
    cos_sin_alloc = pltpu.BufferedRef.input(cos_sin_spec, cos_sin_dtype, buffer_count=2)

    if quant_dtype is None:
        del x_hbm_ref  # aliased to the output; read/written through the latter.
        (out_hbm_ref,) = out_hbm_refs
        x_ref_args = (out_hbm_ref,)
        out_ref_args = ()
        out_specs = []
        # input_output since we only update the last rope_dim channels in place.
        x_alloc = pltpu.BufferedRef.input_output(in_spec, out_dtype, buffer_count=2)
        out_allocs = ()
    else:
        q_hbm_ref, scale_hbm_ref = out_hbm_refs
        x_ref_args = (x_hbm_ref,)
        out_ref_args = (q_hbm_ref, scale_hbm_ref)
        out_index_map = (
            (lambda i: (i, 0, 0)) if len(out_block_shape) == 3 else (lambda i: (i, 0))
        )
        q_spec = pl.BlockSpec(
            block_shape=out_block_shape,
            memory_space=pltpu.VMEM,
            index_map=out_index_map,
        )
        scale_index_map = (
            (lambda i: (i, 0)) if len(scale_block_shape) == 2 else (lambda i: (i,))
        )
        scale_spec = pl.BlockSpec(
            block_shape=scale_block_shape,
            memory_space=pltpu.VMEM,
            index_map=scale_index_map,
        )
        out_specs = [q_spec, scale_spec]
        x_alloc = pltpu.BufferedRef.input(in_spec, in_dtype, buffer_count=2)
        out_allocs = (
            pltpu.BufferedRef.output(q_spec, quant_dtype, buffer_count=2),
            pltpu.BufferedRef.output(scale_spec, jnp.float32, buffer_count=2),
        )

    pipeline = pltpu.emit_pipeline(
        functools.partial(
            _rope_body,
            rotary_dim=rotary_dim,
            inverse=inverse,
            out_dtype=out_dtype,
            quant_dtype=quant_dtype,
            head_dim=head_dim,
            reshape_heads=reshape_heads,
        ),
        grid=(num_tiles,),
        in_specs=[in_spec, cos_sin_spec],
        out_specs=out_specs,
    )

    @pl.with_scoped(allocations=(x_alloc, cos_sin_alloc, *out_allocs))
    def _run(allocations):
        pipeline(
            *x_ref_args,
            cos_sin_hbm_ref,
            *out_ref_args,
            allocations=allocations,
        )

    _run()


def _qnorm_rope_body(
    x_ref: jax.Ref,
    cos_sin_ref: jax.Ref,
    out_ref: jax.Ref,
    *,
    head_dim: int,
    rotary_dim: int,
    eps: float,
    inverse: bool,
    out_dtype: jnp.dtype,
) -> None:
    """Process one token block: per-head RMSNorm (no weight) over head_dim then RoPE."""
    x = x_ref[...]
    if x.ndim == 2:
        x = x.reshape(x.shape[0], -1, head_dim)
    out = _qnorm_rope_values(
        x, cos_sin_ref[...], rotary_dim=rotary_dim, eps=eps, inverse=inverse
    ).astype(out_dtype)
    out_ref[...] = out


def _qnorm_rope_values(x, cos_sin, *, rotary_dim: int, eps: float, inverse: bool):
    """Per-head RMSNorm, then RoPE on the last lane block; heads independent."""
    x = x.astype(jnp.float32)
    rms = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
    y = x * rms

    # Only the last lane block holds roped channels; the rest of the row passes
    # through with nothing but the norm applied.
    tail = y[..., -LANE:]
    cos, sin = _cos_sin_lanes(cos_sin, rotary_dim=rotary_dim, inverse=inverse)
    assert tail.ndim == 3
    cos = cos[:, None, :]
    sin = sin[:, None, :]
    roped = tail * cos + _rotate_gptj(tail) * sin
    return jnp.concatenate([y[..., :-LANE], roped], axis=-1)


def _qnorm_rope_pair_body(
    current_heads_ref: jax.Ref,
    neighbor_heads_ref: jax.Ref,
    cos_sin_ref: jax.Ref,
    out_ref: jax.Ref,
    *,
    current_head_start: jax.Array,
    neighbor_head_start: jax.Array,
    rotary_dim: int,
    eps: float,
    out_dtype: jnp.dtype,
) -> None:
    """One ``(tile_n, num_heads, head_dim)`` output chunk from the two half-head
    inputs: the same per-head values ``_qnorm_rope_body`` computes."""
    cos_sin = cos_sin_ref[...]
    kw = dict(rotary_dim=rotary_dim, eps=eps, inverse=False)
    half = current_heads_ref.shape[1]
    out_ref[:, pl.ds(current_head_start, half), :] = _qnorm_rope_values(
        current_heads_ref[...], cos_sin, **kw
    ).astype(out_dtype)
    out_ref[:, pl.ds(neighbor_head_start, half), :] = _qnorm_rope_values(
        neighbor_heads_ref[...], cos_sin, **kw
    ).astype(out_dtype)


def _qnorm_rope_kernel(
    # HBM inputs
    x_hbm_ref: jax.Ref,
    cos_sin_hbm_ref: jax.Ref,
    # HBM output
    out_hbm_ref: jax.Ref,
    *,
    num_tiles: int,
    tile_n: int,
    in_block_shape: tuple[int, ...],
    out_block_shape: tuple[int, ...],
    head_dim: int,
    rotary_dim: int,
    eps: float,
    inverse: bool,
    in_dtype: jnp.dtype,
    cos_sin_dtype: jnp.dtype,
) -> None:
    in_index_map = (
        (lambda i: (i, 0, 0)) if len(in_block_shape) == 3 else (lambda i: (i, 0))
    )
    in_spec = pl.BlockSpec(
        block_shape=in_block_shape,
        memory_space=pltpu.VMEM,
        index_map=in_index_map,
    )
    out_spec = pl.BlockSpec(
        block_shape=out_block_shape,
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i, 0, 0),
    )
    cos_sin_spec = pl.BlockSpec(
        block_shape=(tile_n, rotary_dim),
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i, 0),
    )
    cos_sin_alloc = pltpu.BufferedRef.input(cos_sin_spec, cos_sin_dtype, buffer_count=2)

    pipeline = pltpu.emit_pipeline(
        functools.partial(
            _qnorm_rope_body,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            eps=eps,
            inverse=inverse,
            out_dtype=in_dtype,
        ),
        grid=(num_tiles,),
        in_specs=[in_spec, cos_sin_spec],
        out_specs=[out_spec],
    )
    allocations = (
        pltpu.BufferedRef.input(in_spec, in_dtype, buffer_count=2),
        cos_sin_alloc,
        pltpu.BufferedRef.output(out_spec, in_dtype, buffer_count=2),
    )

    @pl.with_scoped(allocations=allocations)
    def _run(allocations):
        pipeline(
            x_hbm_ref,
            cos_sin_hbm_ref,
            out_hbm_ref,
            allocations=allocations,
        )

    _run()


def _rope_call(
    x: jax.Array,
    cos_sin: jax.Array,
    *,
    inverse: bool,
    quant_dtype: jax.typing.DTypeLike | None,
    name: str,
    head_dim: int | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Builds the ``pallas_call``; see the public wrappers for the contract."""
    if x.ndim not in (2, 3):
        raise ValueError(f"x must be rank 2 or 3, got {x.shape}")
    assert cos_sin.ndim == 2 and cos_sin.shape[0] == x.shape[0]

    num_tokens = x.shape[0]
    rotary_dim = cos_sin.shape[1]

    # Fall back to the 3D path when a 2D multi-head input has num_tokens > 128
    # not divisible by SUBLANE (8), so custom serving buckets never fail.
    if x.ndim == 2 and quant_dtype is not None and head_dim is not None:
        if x.shape[1] % head_dim != 0:
            raise ValueError(
                f"channels {x.shape[1]} must be divisible by head_dim {head_dim}"
            )
        if num_tokens > 128 and num_tokens % SUBLANE != 0:
            x = x.reshape(num_tokens, x.shape[1] // head_dim, head_dim)

    is_2d_multihead = x.ndim == 2 and quant_dtype is not None and head_dim is not None
    tile_n = _select_tile_n(num_tokens, cap=128, align_sublane=is_2d_multihead)
    assert num_tokens % tile_n == 0

    if x.ndim == 3:
        if head_dim is not None and head_dim != x.shape[-1]:
            raise ValueError(
                f"head_dim={head_dim} does not match 3D x.shape[-1]={x.shape[-1]}"
            )
        resolved_head_dim = int(x.shape[-1])
        rows_per_token = x.shape[1]
        in_block_shape: tuple[int, ...] = (tile_n, rows_per_token, LANE)
        out_block_shape: tuple[int, ...] = in_block_shape
        scale_block_shape: tuple[int, ...] = (tile_n, rows_per_token)
        # Last lane block holds the roped channels.
        lane_block = resolved_head_dim // LANE - 1
        if quant_dtype is None:
            out_shape: Any = jax.ShapeDtypeStruct(x.shape, x.dtype)
            out_specs: Any = pl.BlockSpec(memory_space=pltpu.HBM)
            input_output_aliases = {0: 0}
        else:
            out_shape = (
                jax.ShapeDtypeStruct(x.shape, quant_dtype),
                jax.ShapeDtypeStruct(x.shape[:-1], jnp.float32),
            )
            out_specs = (
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            )
            input_output_aliases = {}
    else:
        if quant_dtype is None:
            assert head_dim is None
            resolved_head_dim = int(x.shape[-1])
            in_block_shape = (tile_n, LANE)
            out_block_shape = in_block_shape
            scale_block_shape = ()
            # Last lane block holds the roped channels.
            lane_block = resolved_head_dim // LANE - 1
            out_shape = jax.ShapeDtypeStruct(x.shape, x.dtype)
            out_specs = pl.BlockSpec(memory_space=pltpu.HBM)
            input_output_aliases = {0: 0}
        elif head_dim is None:
            # Single-head 2D input: preserve the [T, LANE] -> ([T, LANE], [T]) contract.
            resolved_head_dim = int(x.shape[-1])
            in_block_shape = (tile_n, LANE)
            out_block_shape = in_block_shape
            scale_block_shape = (tile_n,)
            lane_block = 0
            out_shape = (
                jax.ShapeDtypeStruct(x.shape, quant_dtype),
                jax.ShapeDtypeStruct((num_tokens,), jnp.float32),
            )
            out_specs = (
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            )
            input_output_aliases = {}
        else:
            # Multi-head 2D input [T, H * head_dim]: reshape in VMEM to 3D.
            resolved_head_dim = head_dim
            rows_per_token = x.shape[1] // resolved_head_dim
            in_block_shape = (tile_n, x.shape[1])
            out_block_shape = (tile_n, rows_per_token, resolved_head_dim)
            scale_block_shape = (tile_n, rows_per_token)
            lane_block = 0
            out_shape = (
                jax.ShapeDtypeStruct(
                    (num_tokens, rows_per_token, resolved_head_dim), quant_dtype
                ),
                jax.ShapeDtypeStruct((num_tokens, rows_per_token), jnp.float32),
            )
            out_specs = (
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            )
            input_output_aliases = {}

    assert resolved_head_dim % LANE == 0
    assert rotary_dim % 2 == 0 and rotary_dim <= LANE
    # Quantization reduces per-head abs_max over the LANE-wide rotated block
    # (the indexer's head_dim is exactly LANE), so head_dim must match LANE.
    if quant_dtype is not None and resolved_head_dim != LANE:
        raise ValueError(
            f"quantization requires head_dim == {LANE}, got {resolved_head_dim}"
        )
    # 1D f32 scale DMA requires inner slice divisible by 512 bytes (128 * 4B).
    if len(scale_block_shape) == 1 and tile_n % LANE != 0:
        raise ValueError(
            f"2D single-head rope_quant requires num_tokens divisible "
            f"by {LANE}, got {num_tokens}"
        )

    kernel = functools.partial(
        _kernel,
        num_tiles=num_tokens // tile_n,
        tile_n=tile_n,
        in_block_shape=in_block_shape,
        out_block_shape=out_block_shape,
        scale_block_shape=scale_block_shape,
        head_dim=resolved_head_dim,
        lane_block=lane_block,
        rotary_dim=rotary_dim,
        inverse=inverse,
        in_dtype=x.dtype,
        out_dtype=x.dtype,
        cos_sin_dtype=cos_sin.dtype,
        quant_dtype=quant_dtype,
        reshape_heads=is_2d_multihead,
    )

    grid_spec = pl.GridSpec(
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),  # x
            pl.BlockSpec(memory_space=pltpu.HBM),  # cos_sin
        ),
        out_specs=out_specs,
    )

    return pl.pallas_call(
        kernel,
        out_shape=out_shape,
        grid_spec=grid_spec,
        input_output_aliases=input_output_aliases,
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=DEFAULT_VMEM_LIMIT_BYTES,
            disable_bounds_checks=True,
        ),
        name=name,
    )(x, cos_sin)


@functools.partial(
    jax.jit,
    static_argnames=("inverse", "name"),
    donate_argnames=("x",),
)
def rope(
    x: jax.Array,  # [num_tokens, head_dim] | [num_tokens, num_heads, head_dim]
    cos_sin: jax.Array,  # [num_tokens, rotary_dim] float32
    *,
    inverse: bool = False,
    name: str = "rope",
) -> jax.Array:
    """Applies DeepSeek-V4 RoPE to the trailing ``rotary_dim`` channels of ``x``.

    Args:
      x: ``[num_tokens, head_dim]`` or ``[num_tokens, num_heads, head_dim]``.
      cos_sin: ``[num_tokens, rotary_dim]``, per-token ``[cos | sin]`` rows packed
        side by side (``rotary_dim // 2`` columns each).
      inverse: negate ``sin``, i.e. apply the transposed rotation.
      name: kernel name.

    Returns:
      ``x`` with the trailing ``rotary_dim`` channels rotated, same shape and
      dtype. ``x`` is donated -- the kernel updates the buffer in place.
    """
    return cast(
        jax.Array,
        _rope_call(
            x,
            cos_sin,
            inverse=inverse,
            quant_dtype=None,
            name=name,
        ),
    )


# Cannot use donate_argnames=("x",) here because 2D [T, H * D] inputs have a
# different rank than the 3D [T, H, D] output (JAX warns and ignores
# shape-mismatched donation).
@functools.partial(
    jax.jit,
    static_argnames=("eps", "inverse", "name", "head_dim"),
)
def qnorm_rope(
    x: jax.Array,  # [T, H, D] or [T, H * D]
    cos_sin: jax.Array,  # [num_tokens, rotary_dim] float32
    *,
    eps: float = 1e-6,
    inverse: bool = False,
    name: str = "qnorm_rope",
    head_dim: int | None = None,
) -> jax.Array:
    """Per-head RMSNorm (no weight) fused with DeepSeek-V4 RoPE.

    Accepts either 3D ``[T, H, D]`` or 2D ``[T, H * D]`` (with ``head_dim=D``),
    always returning 3D ``[T, H, D]``.
    """
    assert x.ndim in (2, 3)
    assert cos_sin.ndim == 2 and cos_sin.shape[0] == x.shape[0]

    num_tokens = x.shape[0]
    rotary_dim = cos_sin.shape[1]

    if x.ndim == 2:
        if head_dim is None:
            raise ValueError("head_dim is required for 2D qnorm_rope input")
        if x.shape[1] % head_dim != 0:
            raise ValueError(
                f"channels {x.shape[1]} must be divisible by head_dim {head_dim}"
            )
        # Fall back to the 3D path when num_tokens > 64 is not divisible by
        # SUBLANE (8), so custom serving buckets never fail.
        if num_tokens > 64 and num_tokens % SUBLANE != 0:
            x = x.reshape(num_tokens, x.shape[1] // head_dim, head_dim)

    tile_n = _select_tile_n(num_tokens, cap=64, align_sublane=(x.ndim == 2))

    if x.ndim == 3:
        if head_dim is not None and head_dim != x.shape[-1]:
            raise ValueError(
                f"head_dim={head_dim} does not match 3D x.shape[-1]={x.shape[-1]}"
            )
        resolved_head_dim = int(x.shape[-1])
        rows_per_token = x.shape[1]
        in_block_shape: tuple[int, ...] = (tile_n, rows_per_token, resolved_head_dim)
        out_block_shape: tuple[int, ...] = in_block_shape
        out_shape = jax.ShapeDtypeStruct(x.shape, x.dtype)
        input_output_aliases = {0: 0}
    else:
        assert head_dim is not None
        resolved_head_dim = head_dim
        rows_per_token = x.shape[1] // resolved_head_dim
        in_block_shape = (tile_n, x.shape[1])
        out_block_shape = (tile_n, rows_per_token, resolved_head_dim)
        out_shape = jax.ShapeDtypeStruct(
            (num_tokens, rows_per_token, resolved_head_dim), x.dtype
        )
        input_output_aliases = {}

    assert resolved_head_dim % LANE == 0
    assert rotary_dim % 2 == 0 and rotary_dim <= LANE

    kernel = functools.partial(
        _qnorm_rope_kernel,
        num_tiles=num_tokens // tile_n,
        tile_n=tile_n,
        in_block_shape=in_block_shape,
        out_block_shape=out_block_shape,
        head_dim=resolved_head_dim,
        rotary_dim=rotary_dim,
        eps=eps,
        inverse=inverse,
        in_dtype=x.dtype,
        cos_sin_dtype=cos_sin.dtype,
    )

    grid_spec = pl.GridSpec(
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),  # x
            pl.BlockSpec(memory_space=pltpu.HBM),  # cos_sin
        ),
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
    )

    return pl.pallas_call(
        kernel,
        out_shape=out_shape,
        grid_spec=grid_spec,
        input_output_aliases=input_output_aliases,
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=DEFAULT_VMEM_LIMIT_BYTES,
            disable_bounds_checks=True,
        ),
        name=name,
    )(x, cos_sin)


def _qnorm_rope_pair_kernel(
    chiplet_index_ref: jax.Ref,  # SMEM int32 [1]: the current chiplet's index (0 or 1)
    current_heads_hbm_ref: jax.Ref,
    neighbor_heads_hbm_ref: jax.Ref,
    cos_sin_hbm_ref: jax.Ref,
    out_hbm_ref: jax.Ref,
    *,
    num_tiles: int,
    tile_n: int,
    half: int,
    head_dim: int,
    rotary_dim: int,
    eps: float,
    in_dtype: jnp.dtype,
    cos_sin_dtype: jnp.dtype,
) -> None:
    # Runtime data, so both chiplets of a pair compile the same program.
    chiplet_index = chiplet_index_ref[0]
    current_first_tile = chiplet_index * num_tiles  # the current chiplet's rows
    current_head_start = pl.multiple_of(chiplet_index * half, half)
    neighbor_head_start = pl.multiple_of((1 - chiplet_index) * half, half)
    current_heads_spec = pl.BlockSpec(
        block_shape=(tile_n, half, head_dim),
        memory_space=pltpu.VMEM,
        index_map=lambda i: (current_first_tile + i, 0, 0),
    )
    neighbor_heads_spec = pl.BlockSpec(
        block_shape=(tile_n, half, head_dim),
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i, 0, 0),
    )
    out_spec = pl.BlockSpec(
        block_shape=(tile_n, 2 * half, head_dim),
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i, 0, 0),
    )
    cos_sin_spec = pl.BlockSpec(
        block_shape=(tile_n, rotary_dim),
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i, 0),
    )
    pipeline = pltpu.emit_pipeline(
        functools.partial(
            _qnorm_rope_pair_body,
            current_head_start=current_head_start,
            neighbor_head_start=neighbor_head_start,
            rotary_dim=rotary_dim,
            eps=eps,
            out_dtype=in_dtype,
        ),
        grid=(num_tiles,),
        in_specs=[current_heads_spec, neighbor_heads_spec, cos_sin_spec],
        out_specs=[out_spec],
    )
    allocations = (
        pltpu.BufferedRef.input(current_heads_spec, in_dtype, buffer_count=2),
        pltpu.BufferedRef.input(neighbor_heads_spec, in_dtype, buffer_count=2),
        pltpu.BufferedRef.input(cos_sin_spec, cos_sin_dtype, buffer_count=2),
        pltpu.BufferedRef.output(out_spec, in_dtype, buffer_count=2),
    )

    @pl.with_scoped(allocations=allocations)
    def _run(allocations):
        pipeline(
            current_heads_hbm_ref,
            neighbor_heads_hbm_ref,
            cos_sin_hbm_ref,
            out_hbm_ref,
            allocations=allocations,
        )

    _run()


@functools.partial(jax.jit, static_argnames=("eps", "name"))
def qnorm_rope_pair(
    current_heads: jax.Array,  # [2T, half, head_dim]: both chiplets' tokens
    neighbor_heads: jax.Array,  # [T, half, head_dim]: the current chiplet's tokens
    cos_sin: jax.Array,  # [T, rotary_dim] float32: the current chiplet's tokens
    chiplet_index: jax.Array,  # int32 [1]: the current chiplet's index (0 or 1)
    *,
    eps: float = 1e-6,
    name: str = "qnorm_rope_pair",
) -> jax.Array:
    """``qnorm_rope`` of the current chiplet's tokens over all heads, read from
    the two half-head blocks in place.

    ``current_heads`` holds the current chiplet's half of the heads for both
    chiplets' tokens (chiplet 0's rows, then chiplet 1's); ``neighbor_heads``
    holds the neighboring chiplet's half for the current chiplet's tokens.
    Returns ``[T, 2 * half, head_dim]``, bit-identical to ``qnorm_rope`` of the
    concatenated q, without building it.
    """
    assert cos_sin.ndim == 2
    num_tokens = cos_sin.shape[0]
    _, half, head_dim = current_heads.shape
    assert current_heads.shape == (2 * num_tokens, half, head_dim)
    assert neighbor_heads.shape == (num_tokens, half, head_dim)
    assert chiplet_index.shape == (1,)
    assert head_dim % LANE == 0
    rotary_dim = cos_sin.shape[1]
    assert rotary_dim % 2 == 0 and rotary_dim <= LANE
    tile_n = largest_divisor(num_tokens, cap=64)
    num_tiles = num_tokens // tile_n
    kernel = functools.partial(
        _qnorm_rope_pair_kernel,
        num_tiles=num_tiles,
        tile_n=tile_n,
        half=half,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        eps=eps,
        in_dtype=current_heads.dtype,
        cos_sin_dtype=cos_sin.dtype,
    )
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        # The kernel DMAs its tiles itself, so the inputs may stay wherever XLA
        # placed them.
        in_specs=(
            pl.BlockSpec(memory_space=pl.ANY),  # current_heads
            pl.BlockSpec(memory_space=pl.ANY),  # neighbor_heads
            pl.BlockSpec(memory_space=pl.ANY),  # cos_sin
        ),
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(
            (num_tokens, 2 * half, head_dim), current_heads.dtype
        ),
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=DEFAULT_VMEM_LIMIT_BYTES,
            disable_bounds_checks=True,
        ),
        name=name,
    )(
        jnp.asarray(chiplet_index, jnp.int32),
        current_heads,
        neighbor_heads,
        cos_sin,
    )


@functools.partial(
    jax.jit, static_argnames=("inverse", "quant_dtype", "name", "head_dim")
)
def rope_quant(
    x: jax.Array,  # [T, D], [T, H, D], or [T, H * D] (with head_dim=D)
    cos_sin: jax.Array,  # [num_tokens, rotary_dim] float32
    *,
    inverse: bool = False,
    quant_dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
    name: str = "rope_quant",
    head_dim: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """RoPE fused with per-row dynamic quantization of the rotated values.

    Same rotation as ``rope``, but the result is quantized to ``quant_dtype``
    inside the kernel. When ``x`` is 2D ``[T, H * head_dim]`` and ``head_dim``
    is provided, the kernel reshapes in VMEM and returns 3D quantized queries
    ``[T, H, head_dim]`` and ``[T, H]`` scales. When ``x`` is 2D ``[T, LANE]``
    and ``head_dim`` is ``None``, it preserves the 2D ``([T, LANE], [T])``
    single-head contract.
    """
    return cast(
        tuple[jax.Array, jax.Array],
        _rope_call(
            x,
            cos_sin,
            inverse=inverse,
            quant_dtype=quant_dtype,
            name=name,
            head_dim=head_dim,
        ),
    )
