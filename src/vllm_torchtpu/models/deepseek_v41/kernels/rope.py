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
"""DeepSeek-V4.1 Pallas in-place trailing-channel GPT-J RoPE kernel."""

# Forked from src/vllm_torchtpu/kernels/deepseek_v4/rope.py at vllm-torchtpu
# main 8942ae2d985004594808d01772a4b1894b876db5 (adapted for DeepSeek-V4.1
# trailing-channel RoPE in #3597).

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LANE = 128


def _default_vmem_limit_bytes() -> int:
    return int(pltpu.get_tpu_info().vmem_capacity_bytes) * 3 // 4


def largest_divisor(value: int, cap: int) -> int:
    """Return the largest divisor of ``value`` that does not exceed ``cap``."""
    for candidate in range(min(value, cap), 0, -1):
        if value % candidate == 0:
            return candidate
    return 1


def _lane_gather(operand: jax.Array, indices: jax.Array) -> jax.Array:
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


def cos_sin_lanes(
    cos_sin: jax.Array, *, rotary_dim: int, inverse: bool
) -> tuple[jax.Array, jax.Array]:
    """Expand packed ``[cos | sin]`` rows to ``LANE`` with identity NoPE lanes."""
    half = rotary_dim // 2
    channel = jnp.arange(LANE) - (LANE - rotary_dim)
    is_rot = channel >= 0
    # Avoid OOB lane gather on NoPE lanes before masking with jnp.where.
    freq = jnp.maximum(channel, 0) // 2

    cos = _lane_gather(cos_sin, freq)
    sin = _lane_gather(cos_sin, half + freq)
    if inverse:
        sin = -sin
    return jnp.where(is_rot, cos, 1.0), jnp.where(is_rot, sin, 0.0)


def rotate_gptj(x: jax.Array) -> jax.Array:
    """Compute interleaved GPT-J partner rotation ``[-x1, x0, ...]`` over ``LANE``."""
    lane = jnp.arange(LANE)
    sign = jnp.where(lane % 2 == 0, -1.0, 1.0).astype(jnp.float32)
    return _lane_gather(x, lane ^ 1) * sign


def _rope_body(
    x_ref: jax.Ref,
    cos_sin_ref: jax.Ref,
    *,
    rotary_dim: int,
    inverse: bool,
    out_dtype: jnp.dtype,
) -> None:
    x = x_ref[...].astype(jnp.float32)
    cos, sin = cos_sin_lanes(cos_sin_ref[...], rotary_dim=rotary_dim, inverse=inverse)
    if x.ndim == 3:
        cos = cos[:, None, :]
        sin = sin[:, None, :]
    x_ref[...] = (x * cos + rotate_gptj(x) * sin).astype(out_dtype)


def _rope_kernel(
    x_hbm_ref: jax.Ref,
    cos_sin_hbm_ref: jax.Ref,
    out_hbm_ref: jax.Ref,
    *,
    num_tiles: int,
    tile_n: int,
    x_block_shape: tuple[int, ...],
    lane_block: int,
    rotary_dim: int,
    inverse: bool,
    out_dtype: jnp.dtype,
    cos_sin_dtype: jnp.dtype,
) -> None:
    # Avoid reading x_hbm_ref separately: it is aliased in place to out_hbm_ref.
    del x_hbm_ref

    def x_index_map(i: int) -> tuple[int, ...]:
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
    cos_sin_alloc = pltpu.BufferedRef.input(cos_sin_spec, cos_sin_dtype, buffer_count=2)
    x_alloc = pltpu.BufferedRef.input_output(x_spec, out_dtype, buffer_count=2)

    pipeline = pltpu.emit_pipeline(
        functools.partial(
            _rope_body,
            rotary_dim=rotary_dim,
            inverse=inverse,
            out_dtype=out_dtype,
        ),
        grid=(num_tiles,),
        in_specs=[x_spec, cos_sin_spec],
        out_specs=[],
    )

    @pl.with_scoped(allocations=(x_alloc, cos_sin_alloc))
    def _run(allocations: tuple[pltpu.BufferedRef, pltpu.BufferedRef]) -> None:
        pipeline(out_hbm_ref, cos_sin_hbm_ref, allocations=allocations)

    _run()


@functools.partial(
    jax.jit,
    static_argnames=("inverse", "name", "interpret"),
    donate_argnames=("x",),
)
def rope(
    x: jax.Array,
    cos_sin: jax.Array,
    *,
    inverse: bool = False,
    name: str = "rope",
    interpret: bool = False,
) -> jax.Array:
    """Apply GPT-J RoPE in place to the trailing ``rotary_dim`` channels of ``x``.

    Expects ``x: (T, D)`` or ``(T, H, D)`` with ``D % 128 == 0`` and
    ``cos_sin: f32[T, rotary_dim]``, the per-token ``[cos | sin]`` rows packed
    side by side (``rotary_dim // 2`` columns each).
    """
    if x.ndim not in (2, 3):
        raise ValueError(f"x must be rank 2 or 3, got {x.shape}")
    assert cos_sin.ndim == 2 and cos_sin.shape[0] == x.shape[0], (
        f"cos_sin must be per-token [T, rotary_dim] rows, got {cos_sin.shape}"
    )

    num_tokens = x.shape[0]
    head_dim = x.shape[-1]
    rows_per_token = x.shape[1] if x.ndim == 3 else 1
    rotary_dim = cos_sin.shape[1]

    assert head_dim % LANE == 0
    assert rotary_dim % 2 == 0 and rotary_dim <= LANE

    tile_n = largest_divisor(num_tokens, cap=128)
    assert num_tokens % tile_n == 0

    x_block_shape = (tile_n, rows_per_token, LANE) if x.ndim == 3 else (tile_n, LANE)
    kernel = functools.partial(
        _rope_kernel,
        num_tiles=num_tokens // tile_n,
        tile_n=tile_n,
        x_block_shape=x_block_shape,
        lane_block=head_dim // LANE - 1,
        rotary_dim=rotary_dim,
        inverse=inverse,
        out_dtype=x.dtype,
        cos_sin_dtype=cos_sin.dtype,
    )

    grid_spec = pl.GridSpec(
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ),
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
    )

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid_spec=grid_spec,
        input_output_aliases={0: 0},
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=_default_vmem_limit_bytes(),
            disable_bounds_checks=True,
        ),
        name=name,
        interpret=interpret,
    )(x, cos_sin)


__all__ = [
    "LANE",
    "cos_sin_lanes",
    "largest_divisor",
    "rope",
    "rotate_gptj",
]
