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
"""Block-sparse plan builder for range-masked fork attention (JAX).

Every query token ``q_idx in [0, T)`` carries four range endpoints
``ranges[:, q_idx] = (lo1, hi1, lo2, hi2)`` defining two visible key spans:
``[lo1, hi1)`` (shared prefix) and ``[lo2, hi2)`` (query's own branch).
A key ``k_idx`` is visible iff ``(lo1 <= k_idx < hi1) or (lo2 <= k_idx < hi2)``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.math_utils import align_to

NEG_INF = -1.0e30
DEFAULT_BLOCK_Q = 512
DEFAULT_BLOCK_K = 512


def validate_block_sizes(block_q: int, block_k: int) -> None:
    """Validate TPU Mosaic tile sizes (multiples of 128, >= 128)."""
    if block_q < 128 or block_q % 128 != 0:
        raise ValueError(f"block_q must be a multiple of 128 and >= 128, got {block_q}")
    if block_k < 128 or block_k % 128 != 0:
        raise ValueError(f"block_k must be a multiple of 128 and >= 128, got {block_k}")


def build_block_sparse_plan_jax(
    ranges: jax.Array,
    seq_len: int | None = None,
    block_q: int = DEFAULT_BLOCK_Q,
    block_k: int = DEFAULT_BLOCK_K,
) -> tuple[jax.Array, jax.Array]:
    """Compute exact block-sparse SMEM metadata ``(blk_mask, k_idx)`` in JAX."""
    validate_block_sizes(block_q, block_k)
    width = int(ranges.shape[1])
    real_len = width if seq_len is None else int(seq_len)
    tp_q = align_to(width, block_q)
    pad_q = tp_q - width
    tp_k = align_to(width, block_k)
    nq = tp_q // block_q
    nk = tp_k // block_k

    ranges_i32 = ranges.astype(jnp.int32)
    ranges_p = jnp.pad(ranges_i32, ((0, 0), (0, pad_q))) if pad_q else ranges_i32

    r_blk = ranges_p.reshape(4, nq, block_q)
    lo1_b = r_blk[0][:, :, None]
    hi1_b = r_blk[1][:, :, None]
    lo2_b = r_blk[2][:, :, None]
    hi2_b = r_blk[3][:, :, None]

    k0 = (jnp.arange(nk, dtype=jnp.int32) * block_k)[None, None, :]
    k1 = k0 + block_k
    has_any = ((hi1_b > lo1_b) & (lo1_b < k1) & (hi1_b > k0)) | (
        (hi2_b > lo2_b) & (lo2_b < k1) & (hi2_b > k0)
    )
    has_all = (k1 <= real_len) & (
        ((lo1_b <= k0) & (hi1_b >= k1)) | ((lo2_b <= k0) & (hi2_b >= k1))
    )
    blk_mask = jnp.where(
        jnp.all(has_all, axis=1), 2, jnp.where(jnp.any(has_any, axis=1), 1, 0)
    ).astype(jnp.int32)

    k_ar = jnp.broadcast_to(jnp.arange(nk, dtype=jnp.int32)[None, :], (nq, nk))
    first_active = jnp.argmax(blk_mask > 0, axis=-1, keepdims=True).astype(jnp.int32)
    prev_active = lax.associative_scan(
        jnp.maximum, jnp.where(blk_mask > 0, k_ar, -1), axis=-1
    )
    k_idx = jnp.where(prev_active >= 0, prev_active, first_active).astype(jnp.int32)
    return blk_mask, k_idx
