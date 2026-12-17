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
"""PyTorch bridges for Qwen4Exp QSA (query-selected sparse attention).

``qsa_attention`` runs the plain-XLA kernel in ``kernels/qsa.py``.
``tokamax_qsa_attention`` runs tokamax's fused ``qsa_attention`` op, which also
writes the main KV pool and keeps compact indexer caches.
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import jax
import torch
from torch.tpu import pallas

from vllm_torchtpu.models.qwen4_exp.adapter.cache_key import hashed_op_name
from vllm_torchtpu.models.qwen4_exp.kernels import qsa as qsa_kernel

if TYPE_CHECKING:
    from collections.abc import Callable

    TokamaxQsaOp = Callable[
        ..., tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ]

# Positions of the buffers ``_qsa_op`` donates. ``main_pool`` sits right before
# them and is only read, so it must never be donated.
INDEX_POOL_ARGNUM = 9
RAW_RING_ARGNUM = 10

_MAIN_POOL_NDIM = 5
_INDEX_POOL_NDIM = 4
_RAW_RING_NDIM = 3
_TOKAMAX_OP_NAME = "qsa_attention"


def qsa_attention(
    *,
    q: torch.Tensor,
    index_q: torch.Tensor,
    raw_keys: torch.Tensor,
    dense_out: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_tables: torch.Tensor,
    main_pool: torch.Tensor,
    index_pool: torch.Tensor,
    raw_ring: torch.Tensor,
    index_cos_sin: torch.Tensor,
    pooled_cos_sin: torch.Tensor,
    k_norm_weight: torch.Tensor,
    kv_scales: torch.Tensor,
    num_kv_heads: int,
    compress_ratio: int,
    topk_blocks: int,
    scale: float,
    norm_eps: float,
    raw_ring_indices: torch.Tensor | None = None,
    index_block_tables: torch.Tensor | None = None,
    token_batch: int = qsa_kernel.SPARSE_TOKEN_BATCH,
) -> torch.Tensor:
    """Runs sparse QSA attention and updates the indexer cache in place.

    ``index_pool`` is ``bfloat16[num_index_pages, blocks_per_index_page // 2,
    2, index_head_dim]`` and ``raw_ring`` is ``bfloat16[num_ring_slots,
    ring_size, index_head_dim]``; both are donated and written back.
    ``raw_ring_indices`` is the ``int32[num_reqs]`` ring slot of each request
    (``None``: slot ``r`` for request ``r``). ``index_block_tables`` are the
    page tables of ``index_pool`` (``None``: it shares ``block_tables``).
    """
    out, new_index_pool, new_raw_ring = _qsa_op(
        q,
        index_q,
        raw_keys,
        dense_out,
        positions.to(torch.int32),
        query_start_loc.to(torch.int32),
        seq_lens.to(torch.int32),
        block_tables.to(torch.int32),
        main_pool,
        index_pool,
        raw_ring,
        index_cos_sin,
        pooled_cos_sin,
        k_norm_weight,
        kv_scales,
        None if raw_ring_indices is None else raw_ring_indices.to(torch.int32),
        None if index_block_tables is None else index_block_tables.to(torch.int32),
        num_kv_heads,
        compress_ratio,
        topk_blocks,
        scale,
        norm_eps,
        token_batch,
    )
    # Donation plus copy_ is aliased in place by XLA.
    index_pool.copy_(new_index_pool)
    raw_ring.copy_(new_raw_ring)
    return out


def load_tokamax_qsa_op() -> TokamaxQsaOp | None:
    """Returns tokamax's PyTorch ``qsa_attention`` op, or None if absent.

    Callers resolve it once at layer init so torch.compile never traces a cold
    import. None when tokamax is not installed or its wheel predates the op.
    """
    if importlib.util.find_spec("tokamax") is None:
        return None
    # Lazy import keeps tokamax's TPU op registration out of module import.
    from tokamax.experimental.torch_tpu import ops as tokamax_ops  # noqa: PLC0415

    op = vars(tokamax_ops).get(_TOKAMAX_OP_NAME)
    return None if op is None else cast("TokamaxQsaOp", op)


@dataclass(frozen=True, kw_only=True)
class TokamaxQsaStatics:
    """Static (compile-time) arguments of tokamax ``qsa_attention``.

    ``prefill_group_size`` is never derived from tensor shapes: decode-only
    callers pass 1 explicitly, everything else keeps grouping.
    """

    compress_ratio: int
    topk_blocks: int
    rope_dim: int
    rope_theta: float
    scale: float
    norm_eps: float
    prefill_group_size: int = 16


def _is_positive_finite(scale: float | None) -> bool:
    return isinstance(scale, float) and math.isfinite(scale) and scale > 0.0


def _validate_pool_layouts(
    main_pool: torch.Tensor, index_pool: torch.Tensor, raw_ring: torch.Tensor
) -> None:
    """Ranks, dtypes and contiguity of the three donated pools."""
    if main_pool.ndim != _MAIN_POOL_NDIM or not main_pool.is_contiguous():
        raise NotImplementedError(
            "tokamax QSA needs a contiguous 5D main KV pool, got "
            f"{tuple(main_pool.shape)} (contiguous={main_pool.is_contiguous()})."
        )
    for name, pool, ndim in (
        ("index_pool", index_pool, _INDEX_POOL_NDIM),
        ("raw_ring", raw_ring, _RAW_RING_NDIM),
    ):
        if (
            pool.ndim != ndim
            or pool.dtype != torch.bfloat16
            or not pool.is_contiguous()
        ):
            raise NotImplementedError(
                f"tokamax QSA needs a contiguous {ndim}D bfloat16 {name}, got "
                f"{pool.dtype}{list(pool.shape)} "
                f"(contiguous={pool.is_contiguous()})."
            )


def _validate_page_geometry(
    main_pool: torch.Tensor,
    index_pool: torch.Tensor,
    *,
    compress_ratio: int,
    shared_index_tables: bool,
) -> None:
    """Main/index page fit, as tokamax ``QsaConfig`` checks it.

    Shared block tables need one even-sized index page per main page with
    ``page_size // compress_ratio`` compressed keys; decoupled index tables
    only need whole compressed blocks per main page.
    """
    main_pages, page_size = main_pool.shape[0], main_pool.shape[1]
    index_pages, blocks_per_page = index_pool.shape[0], 2 * index_pool.shape[1]
    if compress_ratio <= 0 or page_size % compress_ratio != 0:
        raise NotImplementedError(
            f"tokamax QSA needs a main KV page size that is a multiple of "
            f"compress_ratio={compress_ratio}, got {page_size}."
        )
    if not shared_index_tables:
        return
    if (
        page_size % (2 * compress_ratio) != 0
        or index_pages < main_pages
        or blocks_per_page != page_size // compress_ratio
    ):
        raise NotImplementedError(
            "tokamax QSA needs, for an index_pool sharing the main block "
            f"tables, a page size that is a multiple of {2 * compress_ratio}, "
            f"at least {main_pages} index pages and "
            f"{page_size // compress_ratio} blocks per index page; got page "
            f"size {page_size}, {index_pages} pages, {blocks_per_page} blocks."
        )


def _validate_scales(
    main_pool: torch.Tensor, k_scale: float | None, v_scale: float | None
) -> None:
    """Positive finite float scales for 8-bit pools, None otherwise."""
    if main_pool.element_size() == 1:
        if not (_is_positive_finite(k_scale) and _is_positive_finite(v_scale)):
            raise ValueError(
                "An 8-bit main KV pool needs positive finite float k_scale and "
                f"v_scale, got {k_scale!r} and {v_scale!r}."
            )
    elif k_scale is not None or v_scale is not None:
        raise ValueError(
            f"A {main_pool.dtype} main KV pool takes no KV scales, got "
            f"{k_scale!r} and {v_scale!r}."
        )


def validate_tokamax_qsa_inputs(
    *,
    main_pool: torch.Tensor,
    index_pool: torch.Tensor,
    raw_ring: torch.Tensor,
    statics: TokamaxQsaStatics,
    k_scale: float | None,
    v_scale: float | None,
    shared_index_tables: bool = True,
) -> None:
    """Checks runtime pool geometry and KV scales against the tokamax contract."""
    _validate_pool_layouts(main_pool, index_pool, raw_ring)
    _validate_page_geometry(
        main_pool,
        index_pool,
        compress_ratio=statics.compress_ratio,
        shared_index_tables=shared_index_tables,
    )
    _validate_scales(main_pool, k_scale, v_scale)
    if statics.prefill_group_size < 1:
        raise ValueError(
            f"prefill_group_size must be >= 1, got {statics.prefill_group_size}."
        )


def _as_int32(tensor: torch.Tensor | None) -> torch.Tensor | None:
    return None if tensor is None else tensor.to(torch.int32)


def tokamax_qsa_attention(
    op: TokamaxQsaOp,
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    main_pool: torch.Tensor,
    index_pool: torch.Tensor,
    raw_ring: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    block_tables: torch.Tensor,
    distribution: torch.Tensor | None,
    index_norm_weight: torch.Tensor | None,
    index_block_tables: torch.Tensor | None,
    raw_ring_indices: torch.Tensor | None,
    statics: TokamaxQsaStatics,
    k_scale: float | None,
    v_scale: float | None,
) -> torch.Tensor:
    """Runs tokamax ``qsa_attention`` and updates the three pools in place.

    ``q``/``k`` carry RoPE; ``index_q``/``index_k`` do not (tokamax applies
    it). Returns the attention output before output gating. The op donates
    ``main_pool``, ``index_pool`` and ``raw_ring``; copying the results back is
    aliased in place by XLA.
    """
    validate_tokamax_qsa_inputs(
        main_pool=main_pool,
        index_pool=index_pool,
        raw_ring=raw_ring,
        statics=statics,
        k_scale=k_scale,
        v_scale=v_scale,
        shared_index_tables=index_block_tables is None,
    )
    out, new_main_pool, new_index_pool, new_raw_ring = op(
        q,
        k,
        v,
        index_q,
        index_k,
        main_pool,
        index_pool,
        raw_ring,
        seq_lens.to(torch.int32),
        query_start_loc.to(torch.int32),
        block_tables.to(torch.int32),
        _as_int32(distribution),
        None,  # index_weights: tokamax defaults to index_head_dim**-0.5.
        index_norm_weight,
        _as_int32(index_block_tables),
        _as_int32(raw_ring_indices),
        compress_ratio=statics.compress_ratio,
        topk_blocks=statics.topk_blocks,
        rope_dim=statics.rope_dim,
        rope_theta=statics.rope_theta,
        scale=statics.scale,
        norm_eps=statics.norm_eps,
        prefill_group_size=statics.prefill_group_size,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    main_pool.copy_(new_main_pool)
    index_pool.copy_(new_index_pool)
    raw_ring.copy_(new_raw_ring)
    return out


@pallas.jax_op(
    hashed_op_name("pallas::qwen4_exp_qsa", qsa_kernel),
    donate_argnums=(INDEX_POOL_ARGNUM, RAW_RING_ARGNUM),
)
def _qsa_op(
    q: jax.Array,
    index_q: jax.Array,
    raw_keys: jax.Array,
    dense_out: jax.Array,
    positions: jax.Array,
    query_start_loc: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    main_pool: jax.Array,
    index_pool: jax.Array,
    raw_ring: jax.Array,
    index_cos_sin: jax.Array,
    pooled_cos_sin: jax.Array,
    k_norm_weight: jax.Array,
    kv_scales: jax.Array,
    raw_ring_indices: jax.Array | None,
    index_block_tables: jax.Array | None,
    num_kv_heads: int,
    compress_ratio: int,
    topk_blocks: int,
    scale: float,
    norm_eps: float,
    token_batch: int = qsa_kernel.SPARSE_TOKEN_BATCH,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    return qsa_kernel.qsa_attention(
        q=q,
        index_q=index_q,
        raw_keys=raw_keys,
        dense_out=dense_out,
        positions=positions,
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        block_tables=block_tables,
        main_pool=main_pool,
        index_pool=index_pool,
        raw_ring=raw_ring,
        index_cos_sin=index_cos_sin,
        pooled_cos_sin=pooled_cos_sin,
        k_norm_weight=k_norm_weight,
        kv_scales=kv_scales,
        num_kv_heads=num_kv_heads,
        compress_ratio=compress_ratio,
        topk_blocks=topk_blocks,
        scale=scale,
        norm_eps=norm_eps,
        raw_ring_indices=raw_ring_indices,
        index_block_tables=index_block_tables,
        token_batch=token_batch,
    )


@_qsa_op.register_fake
def _(
    q: torch.Tensor,
    index_q: torch.Tensor,
    raw_keys: torch.Tensor,
    dense_out: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_tables: torch.Tensor,
    main_pool: torch.Tensor,
    index_pool: torch.Tensor,
    raw_ring: torch.Tensor,
    index_cos_sin: torch.Tensor,
    pooled_cos_sin: torch.Tensor,
    k_norm_weight: torch.Tensor,
    kv_scales: torch.Tensor,
    raw_ring_indices: torch.Tensor | None,
    index_block_tables: torch.Tensor | None,
    num_kv_heads: int,
    compress_ratio: int,
    topk_blocks: int,
    scale: float,
    norm_eps: float,
    token_batch: int = qsa_kernel.SPARSE_TOKEN_BATCH,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del q, index_q, raw_keys, positions, query_start_loc, seq_lens, block_tables
    del main_pool, index_cos_sin, pooled_cos_sin, k_norm_weight, kv_scales
    del raw_ring_indices, index_block_tables
    del num_kv_heads, compress_ratio, topk_blocks, scale, norm_eps, token_batch
    return (
        torch.empty_like(dense_out),
        torch.empty_like(index_pool),
        torch.empty_like(raw_ring),
    )
