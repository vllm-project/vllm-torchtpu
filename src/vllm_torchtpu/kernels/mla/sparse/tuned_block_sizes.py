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
"""Static tuning rules for SparseCore MLA."""

import jax
import jax.numpy as jnp

# Eight 128-token slots allow the producer and Bank A to share KV by reshape.
# Limit the TC batch within a slot to fit independent QK dots (see below).
_PREFILL_BLOCKS = {
    # (tokens, heads, NOPE, ROPE, topk): (gather chunk, TC batch)
    (1024, 64, 512, 64, 2048): (128, 8),
}


def unified_prefill_blocks(
    q_nope: jax.Array | jax.ShapeDtypeStruct,
    q_pe: jax.Array | jax.ShapeDtypeStruct,
    topk_shape: tuple[int, ...],
) -> dict[str, int]:
    """Shared split-Q tuning for unified gather and gathered KV reuse."""
    if (
        q_nope.ndim != 3
        or q_pe.ndim != 3
        or q_nope.dtype != jnp.bfloat16
        or q_pe.dtype != q_nope.dtype
        or q_pe.shape[:2] != q_nope.shape[:2]
        or len(topk_shape) != 2
        or topk_shape[0] != q_nope.shape[0]
    ):
        return {}
    tokens, heads, nope = q_nope.shape
    blocks = _PREFILL_BLOCKS.get((tokens, heads, nope, q_pe.shape[-1], topk_shape[1]))
    if blocks is None:
        return {}
    chunk, batch = blocks
    return {
        "gather_and_attention_chunk_size": chunk,
        "attention_kernel_batch_size": batch,
    }


def supports_independent_qk(
    *, batch_size: int, topk: int, num_q_heads: int, head_dim: int, q_bytes: int
) -> bool:
    """Bound QK runahead for split-Q, NOPE-only PV on a TPU7x TensorCore."""
    # B8 K2048 H64 BF16: double-buffered KV/Q/O/LSE <= 22.3 MiB, plus
    # B*H*(2*K+512)*4 for QK/P/PV (9 MiB) and unpacked KV/Q (10.625 MiB).
    # Leave at least 16 of 64 MiB for alignment and compiler temporaries.
    return (
        batch_size <= 8
        and topk <= 2048
        and num_q_heads <= 64
        and head_dim == 640
        and q_bytes <= 2
    )
