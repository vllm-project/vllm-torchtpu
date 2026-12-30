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
"""Thin ``pallas.jax_op`` custom-op bridges for DeepSeek-V4.1 sparse MLA + SWA."""

import jax
import torch
from torch_tpu._internal import pallas

from vllm_torchtpu.models.deepseek_v41.kernels.sparse_mla import (
    gather_sparse_fp8_kv,
    sparse_mla_swa_attention,
    swa_attention,
)
from vllm_torchtpu.models.deepseek_v41.kernels.sparse_mla.kernel import (
    ROPE_TOKENS_PER_ROW,
    ROW_WORDS,
)


def _fold_pool_3d(pool: jax.Array, page_rows: int, *, name: str) -> jax.Array:
    # Fold 2D or 3D root pools into [num_pages, page_rows, width] inside the
    # JAX bridge instead of requiring callers to reshape before custom-op entry.
    # Preserve pool.shape[-1] so malformed last dimensions fail kernel checks.
    if pool.ndim == 3 and pool.shape[1] == page_rows:
        return pool
    if pool.ndim not in (2, 3):
        return pool
    total_rows = pool.shape[0] if pool.ndim == 2 else pool.shape[0] * pool.shape[1]
    if total_rows % page_rows != 0:
        raise ValueError(
            f"{name} total rows ({total_rows}) must be divisible by "
            f"page_rows ({page_rows})."
        )
    return pool.reshape(total_rows // page_rows, page_rows, pool.shape[-1])


def _gather_sparse_fp8_kv_jax(
    kv_pool: jax.Array,
    rope_pool: jax.Array,
    topk_indices: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    page_size: int,
) -> tuple[jax.Array, jax.Array]:
    if page_size > 0 and page_size % ROPE_TOKENS_PER_ROW == 0:
        kv_pool = _fold_pool_3d(kv_pool, page_size, name="kv_pool")
        rope_pool = _fold_pool_3d(
            rope_pool,
            page_size // ROPE_TOKENS_PER_ROW,
            name="rope_pool",
        )
    return gather_sparse_fp8_kv(
        kv_pool,
        rope_pool,
        topk_indices,
        block_tables,
        cu_q_lens,
        page_size=page_size,
    )


def _sparse_mla_swa_attention_jax(
    q: jax.Array,
    gathered_nope: jax.Array,
    gathered_rope: jax.Array,
    topk_indices: jax.Array,
    attention_sinks: jax.Array,
    seq_lens: jax.Array,
    cu_q_lens: jax.Array,
    sm_scale: float,
    swa_window: int,
    swa_kv: jax.Array | None,
    kv_compress_ratio: int,
    swa_min_pos: jax.Array | None,
    is_causal: bool,
) -> jax.Array:
    return sparse_mla_swa_attention(
        q,
        gathered_nope,
        gathered_rope,
        topk_indices,
        attention_sinks,
        seq_lens,
        cu_q_lens,
        sm_scale=sm_scale,
        swa_window=swa_window,
        swa_kv=swa_kv,
        kv_compress_ratio=kv_compress_ratio,
        swa_min_pos=swa_min_pos,
        is_causal=is_causal,
    )


def _swa_attention_jax(
    q: jax.Array,
    swa_kv: jax.Array,
    attention_sinks: jax.Array,
    seq_lens: jax.Array,
    cu_q_lens: jax.Array,
    sm_scale: float,
    swa_window: int,
    swa_min_pos: jax.Array | None,
    is_causal: bool,
) -> jax.Array:
    return swa_attention(
        q,
        swa_kv,
        attention_sinks,
        seq_lens,
        cu_q_lens,
        sm_scale=sm_scale,
        swa_window=swa_window,
        swa_min_pos=swa_min_pos,
        is_causal=is_causal,
    )


_gather_sparse_fp8_kv_op = pallas.jax_op(
    "pallas::dsv41_gather_sparse_fp8_kv",
    _gather_sparse_fp8_kv_jax,
)


@_gather_sparse_fp8_kv_op.register_fake
def _fake_gather_sparse_fp8_kv(
    kv_pool: torch.Tensor,
    rope_pool: torch.Tensor,
    topk_indices: torch.Tensor,
    block_tables: torch.Tensor,
    cu_q_lens: torch.Tensor,
    page_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del block_tables, cu_q_lens, page_size
    tokens, topk = topk_indices.shape
    return (
        kv_pool.new_empty((tokens, topk, ROW_WORDS), dtype=torch.int32),
        rope_pool.new_empty(
            (tokens, topk // ROPE_TOKENS_PER_ROW, ROW_WORDS), dtype=torch.int32
        ),
    )


_sparse_mla_swa_attention_op = pallas.jax_op(
    "pallas::dsv41_sparse_mla_swa_attention",
    _sparse_mla_swa_attention_jax,
)


@_sparse_mla_swa_attention_op.register_fake
def _fake_sparse_mla_swa_attention(
    q: torch.Tensor,
    gathered_nope: torch.Tensor,
    gathered_rope: torch.Tensor,
    topk_indices: torch.Tensor,
    attention_sinks: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_q_lens: torch.Tensor,
    sm_scale: float,
    swa_window: int,
    swa_kv: torch.Tensor | None,
    kv_compress_ratio: int,
    swa_min_pos: torch.Tensor | None,
    is_causal: bool,
) -> torch.Tensor:
    del gathered_nope, gathered_rope, topk_indices, attention_sinks, seq_lens
    del cu_q_lens, sm_scale, swa_window, swa_kv, kv_compress_ratio
    del swa_min_pos, is_causal
    return q.new_empty(q.shape, dtype=torch.bfloat16)


_swa_attention_op = pallas.jax_op(
    "pallas::dsv41_swa_attention",
    _swa_attention_jax,
)


@_swa_attention_op.register_fake
def _fake_swa_attention(
    q: torch.Tensor,
    swa_kv: torch.Tensor,
    attention_sinks: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_q_lens: torch.Tensor,
    sm_scale: float,
    swa_window: int,
    swa_min_pos: torch.Tensor | None,
    is_causal: bool,
) -> torch.Tensor:
    del swa_kv, attention_sinks, seq_lens, cu_q_lens
    del sm_scale, swa_window, swa_min_pos, is_causal
    return q.new_empty(q.shape, dtype=torch.bfloat16)


def _validate_is_causal(is_causal: bool) -> None:
    # Avoid delegating to torch's bool custom-op schema: it silently coerces int
    # values (e.g. 1) to True before upstream kernel validation runs.
    if not isinstance(is_causal, bool):
        raise TypeError(f"Expected is_causal bool, got {type(is_causal).__name__}.")


def dsv41_gather_sparse_fp8_kv(
    kv_pool: torch.Tensor,
    rope_pool: torch.Tensor,
    topk_indices: torch.Tensor,
    block_tables: torch.Tensor,
    cu_q_lens: torch.Tensor,
    page_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather single-bank paged FP8 NoPE rows and packed BF16 RoPE quarters.

    Reads ``kv_pool: int32[P, page_size, 128]`` and
    ``rope_pool: int32[P, page_size // 4, 128]`` (or 2D ``[R, 128]`` /
    page-divisible 3D root pools folded inside the JAX bridge;
    ``page_size % 4 == 0``) via ``topk_indices: int32[T, K]`` (``K % 4 == 0``).
    """
    return _gather_sparse_fp8_kv_op(
        kv_pool,
        rope_pool,
        topk_indices,
        block_tables,
        cu_q_lens,
        int(page_size),
    )


def dsv41_sparse_mla_swa_attention(
    q: torch.Tensor,
    gathered_nope: torch.Tensor,
    gathered_rope: torch.Tensor,
    topk_indices: torch.Tensor,
    attention_sinks: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_q_lens: torch.Tensor,
    sm_scale: float,
    swa_window: int = 0,
    swa_kv: torch.Tensor | None = None,
    kv_compress_ratio: int = 1,
    swa_min_pos: torch.Tensor | None = None,
    is_causal: bool = True,
) -> torch.Tensor:
    """Compute fused Sparse MLA + SWA + sink online softmax attention.

    Consumes ``q: bf16[T, H, 512]``, ``gathered_nope: int32[T, K, 128]``,
    ``gathered_rope: int32[T, K // 4, 128]`` (``K > 0``), and optional ``swa_kv``
    (``(T, W, 512)`` with ``W >= 1``, or ``(N, 512)``). Requires strict SWA
    pairing: ``swa_kv is None`` needs ``swa_window == 0`` and
    ``swa_min_pos is None``; ``swa_kv is not None`` needs ``swa_window >= 1``.
    """
    _validate_is_causal(is_causal)
    return _sparse_mla_swa_attention_op(
        q,
        gathered_nope,
        gathered_rope,
        topk_indices,
        attention_sinks,
        seq_lens,
        cu_q_lens,
        float(sm_scale),
        int(swa_window),
        swa_kv,
        int(kv_compress_ratio),
        swa_min_pos,
        is_causal,
    )


def dsv41_swa_attention(
    q: torch.Tensor,
    swa_kv: torch.Tensor,
    attention_sinks: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_q_lens: torch.Tensor,
    sm_scale: float,
    swa_window: int,
    swa_min_pos: torch.Tensor | None = None,
    is_causal: bool = True,
) -> torch.Tensor:
    """Compute standalone SWA + sink online softmax attention ``bf16[T, H, 512]``.

    Consumes ``q: bf16[T, H, 512]`` and ``swa_kv`` (``(T, W, 512)`` or
    ``(N, 512)``) with ``swa_window >= 1``.
    """
    _validate_is_causal(is_causal)
    return _swa_attention_op(
        q,
        swa_kv,
        attention_sinks,
        seq_lens,
        cu_q_lens,
        float(sm_scale),
        int(swa_window),
        swa_min_pos,
        is_causal,
    )


__all__ = [
    "dsv41_gather_sparse_fp8_kv",
    "dsv41_sparse_mla_swa_attention",
    "dsv41_swa_attention",
]
