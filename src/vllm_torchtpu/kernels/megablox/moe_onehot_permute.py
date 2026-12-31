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
"""Blockwise one-hot MoE permute on the TensorCore.

`out[i] = hidden[token_indices_sorted[i]]` for the valid prefix
`i < valid_count`, the inverse of `moe_onehot_unpermute`. The hidden states
stay in VMEM; each block of `_ROUTE_BLOCK_SIZE` routes multiplies a 0/1
`[tokens, routes]` selector (contracted over tokens) by them, which copies
the rows exactly. Only the blocks of the valid prefix are computed and
written: the work grows with the routes this shard keeps, not with the
route capacity. As with SparseCore's `ragged_gather_v2`, rows past the
prefix are left unwritten.

The hidden states must be finite: the selector contracts over every token,
so `0 * NaN` would spread a non-finite value down its column, to every
route's row. `fused_moe_gmm` zeros non-finite hidden states before its
one-hot permutes for that reason.
"""

import functools
import operator

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Routes per grid step, and the VMEM left for Mosaic's own workspace beyond
# the explicit buffers: those of `moe_onehot_unpermute`, the inverse kernel.
# The limit the buffers are checked against is 0.9 of the chip's VMEM.
from vllm_torchtpu.kernels.megablox.moe_onehot_unpermute import (
    _ROUTE_BLOCK_SIZE,
    _VMEM_WORKSPACE_MARGIN_BYTES,
)


def _explicit_vmem_bytes(route_capacity: int, hidden_size: int, num_tokens: int) -> int:
    """Size of the explicitly allocated VMEM buffers used by the kernel."""
    hidden = num_tokens * hidden_size * 2
    double_buffered_routes = 2 * _ROUTE_BLOCK_SIZE * hidden_size * 2
    route_metadata = route_capacity * 4
    return hidden + double_buffered_routes + route_metadata


def can_use_blockwise_onehot_permute(
    hidden_states: jax.Array,
    token_indices_sorted: jax.Array,
    valid_count: jax.Array,
) -> bool:
    """Return whether this shape satisfies the kernel's constraints on this
    device. False on a host with no TPU (and no TPU abstract device), which
    has no chip to size the kernel for."""
    if not pltpu.is_tpu_device():
        return False
    if hidden_states.ndim != 2 or hidden_states.dtype != jnp.bfloat16:
        return False
    num_tokens, hidden_size = hidden_states.shape
    if token_indices_sorted.ndim != 1 or token_indices_sorted.dtype != jnp.int32:
        return False
    if valid_count.shape != (1,) or valid_count.dtype != jnp.int32:
        return False
    (route_capacity,) = token_indices_sorted.shape
    if route_capacity % _ROUTE_BLOCK_SIZE:
        return False
    tpu_info = pltpu.get_tpu_info()
    if hidden_size % tpu_info.mxu_column_size:
        return False
    if num_tokens % tpu_info.get_sublane_tiling(hidden_states.dtype):
        return False
    vmem_limit_bytes = int(tpu_info.vmem_capacity_bytes * 0.9)
    required_vmem_bytes = (
        _explicit_vmem_bytes(route_capacity, hidden_size, num_tokens)
        + _VMEM_WORKSPACE_MARGIN_BYTES
    )
    return required_vmem_bytes <= vmem_limit_bytes


def _pipeline_body(
    out_ref: jax.Array,
    *,
    token_indices_sorted_ref: jax.Array,
    hidden_ref: jax.Array,
    valid_count: jax.Array,
    num_tokens: int,
) -> None:
    """Gather one block of routes from the VMEM hidden states."""
    block_id = pl.program_id(0)
    route_start = pl.multiple_of(block_id * _ROUTE_BLOCK_SIZE, _ROUTE_BLOCK_SIZE)
    token_ids = token_indices_sorted_ref[pl.ds(route_start, _ROUTE_BLOCK_SIZE)]
    route_lanes = jnp.arange(_ROUTE_BLOCK_SIZE, dtype=jnp.int32)
    # An id outside [0, num_tokens) matches no row of the selector.
    token_ids = jnp.where(route_start + route_lanes < valid_count, token_ids, -1)
    owner_ids = lax.broadcasted_iota(jnp.int32, (num_tokens, _ROUTE_BLOCK_SIZE), 0)
    selector = (owner_ids == token_ids[None, :]).astype(jnp.bfloat16)

    mxu_size = pltpu.get_tpu_info().mxu_column_size
    for n_start in range(0, out_ref.shape[-1], mxu_size):
        n_end = n_start + mxu_size
        rows = lax.dot_general(
            selector,
            hidden_ref[:, n_start:n_end],
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        out_ref[:, n_start:n_end] = rows.astype(out_ref.dtype)


def _kernel(
    # Scalar prefetch
    valid_count_ref: jax.Array,
    # In
    token_indices_sorted_ref: jax.Array,
    hidden_ref: jax.Array,
    # Out
    out_hbm_ref: jax.Array,
    *,
    route_capacity: int,
    hidden_size: int,
    num_tokens: int,
) -> None:
    valid_count = jnp.clip(valid_count_ref[0], 0, route_capacity)
    # One all-masked block when nothing is valid keeps the grid non-empty.
    num_route_blocks = jnp.maximum(1, pl.cdiv(valid_count, _ROUTE_BLOCK_SIZE))
    pipeline_fn = pltpu.emit_pipeline(
        functools.partial(
            _pipeline_body,
            token_indices_sorted_ref=token_indices_sorted_ref,
            hidden_ref=hidden_ref,
            valid_count=valid_count,
            num_tokens=num_tokens,
        ),
        grid=(num_route_blocks,),
        in_specs=(),
        out_specs=(
            pl.BlockSpec(
                (_ROUTE_BLOCK_SIZE, hidden_size),
                lambda block_id: (block_id, 0),
                memory_space=pltpu.VMEM,
            ),
        ),
        dimension_semantics=("arbitrary",),
    )
    pipeline_fn(out_hbm_ref)


@jax.jit
def blockwise_onehot_permute(
    hidden_states: jax.Array,
    token_indices_sorted: jax.Array,
    valid_count: jax.Array,
) -> jax.Array:
    """`[route_capacity, hidden]` rows of `hidden_states` in route order.

    Args:
        hidden_states: `[num_tokens, hidden]` bf16, finite.
        token_indices_sorted: `[route_capacity]` int32 source token of each
            route, in expert-sorted order.
        valid_count: `[1]` int32 number of valid routes (a prefix).

    Rows from `valid_count` up to the next block boundary are zero; later rows
    are not written.
    """
    if not can_use_blockwise_onehot_permute(
        hidden_states, token_indices_sorted, valid_count
    ):
        raise ValueError(
            "blockwise one-hot permute does not support the requested dtype, "
            "shape, alignment, or VMEM requirement; got "
            f"{(hidden_states.shape, hidden_states.dtype, token_indices_sorted.shape)}"
        )
    num_tokens, hidden_size = hidden_states.shape
    route_capacity = operator.index(token_indices_sorted.shape[0])
    vmem_limit_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9)
    return pl.pallas_call(
        functools.partial(
            _kernel,
            route_capacity=route_capacity,
            hidden_size=hidden_size,
            num_tokens=num_tokens,
        ),
        out_shape=jax.ShapeDtypeStruct((route_capacity, hidden_size), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.VMEM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        name=(
            f"blockwise_onehot_permute-r_{route_capacity}"
            f"-h_{hidden_size}-t_{num_tokens}-rb_{_ROUTE_BLOCK_SIZE}"
        ),
    )(valid_count, token_indices_sorted, hidden_states)
