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
"""PyTorch-to-JAX bridge for packing per-request PLE state in a KV pool."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas

from vllm_torchtpu.models.qwen4_exp.adapter.cache_key import hashed_op_name
from vllm_torchtpu.models.qwen4_exp.kernels import ple_state as ple_state_kernel


def read_ple_state(
    *,
    pool: torch.Tensor,
    block_ids: torch.Tensor,
    block_size: int,
    is_lbhnc: bool,
    window_shape: tuple[int, int],
    window_dtype: torch.dtype,
    context_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reads each request's (conv_window, ngram_context) from ``pool``."""
    ppb = ple_state_kernel.pages_per_block(
        pool_shape=pool.shape, block_size=block_size, is_lbhnc=is_lbhnc
    )
    return _read_ple_state_op(
        pool,
        block_ids.to(torch.int32),
        ppb,
        window_shape[0],
        window_shape[1],
        str(window_dtype).removeprefix("torch."),
        context_len,
    )


def write_ple_state(
    *,
    pool: torch.Tensor,
    block_ids: torch.Tensor,
    ends: torch.Tensor,
    conv_input: torch.Tensor,
    prev_windows: torch.Tensor,
    token_ids: torch.Tensor,
    prev_context: torch.Tensor,
    query_start_loc: torch.Tensor,
    block_size: int,
    is_lbhnc: bool,
) -> None:
    """Writes valid PLE checkpoint entries into ``pool`` in place."""
    ppb = ple_state_kernel.pages_per_block(
        pool_shape=pool.shape, block_size=block_size, is_lbhnc=is_lbhnc
    )
    new_pool = _write_ple_state_op(
        pool,
        block_ids.to(torch.int32),
        ends.to(torch.int32),
        conv_input,
        prev_windows,
        token_ids.to(torch.int32),
        prev_context.to(torch.int32),
        query_start_loc.to(torch.int32),
        ppb,
    )
    # Donation plus copy_ is aliased in place by XLA, as for pooled GDN.
    pool.copy_(new_pool)


@pallas.jax_op(hashed_op_name("pallas::qwen4_exp_ple_state_read", ple_state_kernel))
def _read_ple_state_op(
    pool: jax.Array,
    block_ids: jax.Array,
    pages_per_block: int,
    window_rows: int,
    window_channels: int,
    window_dtype: str,
    context_len: int,
) -> tuple[jax.Array, jax.Array]:
    return ple_state_kernel.read_states(
        pool=pool,
        block_ids=block_ids,
        pages_per_block=pages_per_block,
        window_shape=(window_rows, window_channels),
        window_dtype=jnp.dtype(window_dtype),
        context_len=context_len,
    )


@_read_ple_state_op.register_fake
def _(
    pool: torch.Tensor,
    block_ids: torch.Tensor,
    pages_per_block: int,
    window_rows: int,
    window_channels: int,
    window_dtype: str,
    context_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del pages_per_block
    dtype = getattr(torch, window_dtype)
    return (
        pool.new_empty((block_ids.shape[0], window_rows, window_channels), dtype=dtype),
        pool.new_empty((block_ids.shape[0], context_len), dtype=torch.int32),
    )


@pallas.jax_op(
    hashed_op_name("pallas::qwen4_exp_ple_state_write", ple_state_kernel),
    donate_argnums=(0,),
)
def _write_ple_state_op(
    pool: jax.Array,
    block_ids: jax.Array,
    ends: jax.Array,
    conv_input: jax.Array,
    prev_windows: jax.Array,
    token_ids: jax.Array,
    prev_context: jax.Array,
    query_start_loc: jax.Array,
    pages_per_block: int,
) -> jax.Array:
    return ple_state_kernel.write_states(
        pool=pool,
        block_ids=block_ids,
        ends=ends,
        conv_input=conv_input,
        prev_windows=prev_windows,
        token_ids=token_ids,
        prev_context=prev_context,
        query_start_loc=query_start_loc,
        pages_per_block=pages_per_block,
    )


@_write_ple_state_op.register_fake
def _(
    pool: torch.Tensor,
    block_ids: torch.Tensor,
    ends: torch.Tensor,
    conv_input: torch.Tensor,
    prev_windows: torch.Tensor,
    token_ids: torch.Tensor,
    prev_context: torch.Tensor,
    query_start_loc: torch.Tensor,
    pages_per_block: int,
) -> torch.Tensor:
    del block_ids, ends, conv_input, prev_windows
    del token_ids, prev_context, query_start_loc, pages_per_block
    return torch.empty_like(pool)
