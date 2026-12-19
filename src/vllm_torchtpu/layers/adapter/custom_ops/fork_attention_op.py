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
"""Thin TorchTPU ``pallas.jax_op`` bridge for block-sparse fork attention."""

from __future__ import annotations

from collections.abc import Callable

import jax
import torch

from vllm_torchtpu.kernels.fork_attention.kernel import (
    pallas_fork_attention_jax,
    select_fork_attention_block_sizes,
)
from vllm_torchtpu.kernels.fork_attention.plan import (
    DEFAULT_BLOCK_K,
    DEFAULT_BLOCK_Q,
    validate_block_sizes,
)
from vllm_torchtpu.layers.adapter.custom_ops.mamba_op_utils import (
    get_shared_mamba_jax_op,
)
from vllm_torchtpu.layers.adapter.fork_attention_ref import fork_attention_ref


def _resolve_block_sizes(
    hq: int,
    hkv: int,
    head_dim: int,
    elem_bytes: int,
    block_q: int | None,
    block_k: int | None,
    *,
    seq_len: int | None = None,
    use_tpu_vmem_budget: bool,
) -> tuple[int, int]:
    if hq <= 0 or hkv <= 0 or hq % hkv != 0:
        raise ValueError(
            f"hq ({hq}) must be > 0 and divisible by hkv ({hkv}) with hkv > 0"
        )
    if head_dim <= 0:
        raise ValueError(f"head_dim must be > 0, got {head_dim}")
    if elem_bytes <= 0:
        raise ValueError(f"elem_bytes must be > 0, got {elem_bytes}")
    if block_q is None and block_k is None:
        if use_tpu_vmem_budget:
            return select_fork_attention_block_sizes(
                groups=hq // hkv,
                head_dim=head_dim,
                elem_bytes=elem_bytes,
                seq_len=seq_len,
            )
        return DEFAULT_BLOCK_Q, DEFAULT_BLOCK_K
    bq = DEFAULT_BLOCK_Q if block_q is None else int(block_q)
    bk = DEFAULT_BLOCK_K if block_k is None else int(block_k)
    validate_block_sizes(bq, bk)
    return bq, bk


def get_fork_attention_op(
    hq: int,
    hkv: int,
    head_dim: int,
    scaling: float,
    *,
    block_q: int | None = None,
    block_k: int | None = None,
    mask_invalid_v: bool = False,
    elem_bytes: int = 2,
    seq_len: int | None = None,
) -> Callable[..., torch.Tensor]:
    """Return a cached rank-local TPU ``pallas.jax_op`` for fork attention."""
    bq, bk = _resolve_block_sizes(
        hq,
        hkv,
        head_dim,
        elem_bytes,
        block_q,
        block_k,
        seq_len=seq_len,
        use_tpu_vmem_budget=True,
    )
    exact_scaling = float(scaling)
    mask_v = bool(mask_invalid_v)

    def _wrapped(
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        ranges: jax.Array,
    ) -> jax.Array:
        return pallas_fork_attention_jax(
            q,
            k,
            v,
            ranges,
            scaling=exact_scaling,
            block_q=bq,
            block_k=bk,
            mask_invalid_v=mask_v,
        )

    return get_shared_mamba_jax_op(
        "vllm_fork_attn_mosaic",
        (exact_scaling, bq, bk, mask_v),
        _wrapped,
        (hq, head_dim),
        donate_argnums=(),
    )


def fork_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ranges: torch.Tensor,
    scaling: float,
    *,
    block_q: int | None = None,
    block_k: int | None = None,
    mask_invalid_v: bool = False,
    tpu_op: Callable[..., torch.Tensor] | None = None,
) -> torch.Tensor:
    """Range-masked fork attention on a packed stream (TPU Pallas or CPU ref).

    Shapes & dtypes:
      - ``q``: ``[T, Hq, D]``, ``k``/``v``: ``[T, Hkv, D]`` (``bfloat16`` or
        ``float32`` on TPU), ``ranges``: ``[4, T]`` integer ``(lo1, hi1, lo2, hi2)``.
      - Returns ``[T, Hq, D]`` in ``q.dtype``.
      - Optional ``tpu_op`` reuses a pre-resolved op from ``get_fork_attention_op``.
    """
    if q.device.type == "tpu":
        op = tpu_op or get_fork_attention_op(
            int(q.shape[1]),
            int(k.shape[1]),
            int(q.shape[2]),
            scaling,
            block_q=block_q,
            block_k=block_k,
            mask_invalid_v=mask_invalid_v,
            elem_bytes=q.element_size(),
            seq_len=int(q.shape[0]),
        )
        return op(q, k, v, ranges)
    if q.device.type != "cpu":
        raise ValueError(
            f"fork_attention supports only 'tpu' and 'cpu' devices, got {q.device}"
        )

    _, bk = _resolve_block_sizes(
        int(q.shape[1]),
        int(k.shape[1]),
        int(q.shape[2]),
        q.element_size(),
        block_q,
        block_k,
        use_tpu_vmem_budget=False,
    )
    return fork_attention_ref(
        q,
        k,
        v,
        ranges,
        scaling,
        k_block=bk,
        mask_invalid_v=mask_invalid_v,
    )
