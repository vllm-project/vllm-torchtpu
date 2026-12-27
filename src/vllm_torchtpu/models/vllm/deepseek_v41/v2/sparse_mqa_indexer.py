# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Torch entry points for the packed FP8 indexer, in request-major query order."""

from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import torch
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.cache import (
    PAGE_RECORDS,
    PAGE_ROWS,
    PackedFP8Layout,
    read_fp8_records,
    write_fp8_records,
)

from .index_candidates import (
    can_gather_candidate_keys,
    prepare_candidate_keys,
    select_from_prepared_candidates,
    select_indices_and_blocks,
)

if TYPE_CHECKING:
    from vllm.models.deepseek_v41.attention import DeepseekV4IndexerCache

    from .indexer_cache import PackedFP8IndexCacheRows

_ops: dict[str, Any] = {}


class SparseMQAIndexer(torch.nn.Module):
    """Score full or candidate context after the model writes the K cache."""

    def __init__(
        self,
        k_cache: "DeepseekV4IndexerCache",
        topk_tokens: int,
        candidate_blocks: torch.Tensor | None,
        candidate_block_size: int,
        *,
        candidate_source_layer: int | None,
        candidate_write: bool = False,
    ) -> None:
        super().__init__()
        self.k_cache = k_cache
        self.topk_tokens = topk_tokens
        self.candidate_blocks = candidate_blocks
        self.candidate_block_size = candidate_block_size
        self.candidate_source_layer = candidate_source_layer
        self.candidate_write = candidate_write

    def forward(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        cache: "PackedFP8IndexCacheRows",
        page_table: torch.Tensor,
        lengths: torch.Tensor,
        requests: torch.Tensor,
        *,
        candidates: torch.Tensor,
        batch_max: torch.Tensor,
        unordered: bool,
        score_width: int,
        stage_cache: dict[Any, Any] | None,
        query_start_loc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rows follow ascending request IDs; any padding follows the last request."""
        topk = self.topk_tokens
        block_size = max(1, self.candidate_block_size)
        sparse_logits = self.candidate_blocks is not None and not self.candidate_write
        if (
            sparse_logits
            and stage_cache is not None
            and q.shape[0] > 0
            and candidates.shape[1] > 0
            and can_gather_candidate_keys(block_size, candidates.shape[1], score_width)
        ):
            assert self.candidate_source_layer is not None
            key = (
                "packed_fp8_candidate_keys",
                self.k_cache.prefix,
                stage_cache.get(("candidate_index_version", self.k_cache.prefix), 0),
                self.candidate_source_layer,
                stage_cache.get(
                    ("candidate_publication", self.candidate_source_layer), 0
                ),
                # This cache lives within one batch. Hashing its symbolic row count
                # would force Dynamo to specialize the dynamic token dimension.
                candidates.shape[1],
                block_size,
                score_width,
                topk,
                cache.layout,
            )
            gathered_candidates = stage_cache.get(key)
            if gathered_candidates is None:
                gathered_candidates = _ops["prepare_candidates"](
                    cache.banks,
                    page_table.int(),
                    candidates.int(),
                    requests.int(),
                    batch_max.reshape(1).int(),
                    cache._layout_args(),
                    block_size,
                    score_width,
                    topk,
                )
                stage_cache[key] = gathered_candidates
            selected = _ops["select_prepared"](
                q,
                weights,
                lengths.flatten().int(),
                gathered_candidates,
                topk,
                block_size,
                unordered,
                score_width,
            )
            return selected, candidates
        if query_start_loc is None:
            # Padding requests (-1) trail the batch and count as the last request.
            last = page_table.shape[0] - 1
            owners = torch.where(requests >= 0, requests.clamp(max=last), last)
            bounds = torch.arange(last + 2, device=requests.device, dtype=owners.dtype)
            query_start_loc = (owners[:, None] < bounds).sum(0)
        selected, published = _ops["select"](
            q,
            cache.banks,
            page_table.int(),
            weights,
            lengths.flatten().int(),
            candidates.int(),
            requests.int(),
            batch_max.reshape(1).int(),
            query_start_loc.int(),
            cache._layout_args(),
            topk,
            block_size,
            self.candidate_write,
            sparse_logits,
            unordered,
            score_width,
        )
        return selected, published


def register_indexer_ops() -> None:
    """Register once during model construction, before tracing forward."""
    if _ops:
        return

    def fake_query(q, positions, cos_sin, weights):
        return torch.empty_like(q, dtype=torch.float8_e4m3fn), torch.empty_like(
            weights, dtype=torch.float32
        )

    def fake_write(banks, records, keys, after, layout):
        return tuple(torch.empty_like(bank) for bank in banks)

    def fake_read(banks, records, layout):
        return banks[0].new_empty((records.numel(), 128), dtype=torch.bfloat16)

    def fake_select(
        q,
        banks,
        page_table,
        weights,
        lengths,
        candidates,
        requests,
        batch_max,
        query_start_loc,
        layout_args,
        topk,
        block_size,
        candidate_write,
        sparse_logits,
        unordered,
        score_width,
    ):
        return q.new_empty(
            (q.shape[0], min(topk, score_width)), dtype=torch.int32
        ), torch.empty_like(candidates)

    def fake_prepare(
        banks, page_table, candidates, requests, batch_max, layout, block, width, topk
    ):
        tokens, count = candidates.shape
        key_pages = (2 * count * block + PAGE_RECORDS - 1) // PAGE_RECORDS
        return (
            banks[0].new_empty((tokens * key_pages * PAGE_ROWS, 128)),
            candidates.new_empty(candidates.shape),
            requests.new_empty((tokens + 1,)),
            requests.new_empty((tokens,), dtype=torch.bool),
            requests.new_empty((tokens, 2), dtype=torch.int32),
        )

    def fake_prepared(
        q,
        weights,
        lengths,
        gathered_candidates,
        topk,
        candidate_block_size,
        unordered,
        context_width,
    ):
        return q.new_empty((q.shape[0], min(topk, context_width)), dtype=torch.int32)

    def fake_color_input_hbm(x):
        return torch.empty_like(x)

    def fake_pin_router_inputs(x, w, h_space, w_space, min_rows):
        return torch.empty_like(x), torch.empty_like(w)

    from torch_tpu._internal import pallas

    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import get_pallas_op_mesh

    definitions = (
        ("quantize_query", _quantize_query, fake_query, ()),
        ("write", _write_index_k, fake_write, (0,)),
        ("read", _read_index_k, fake_read, ()),
        ("select", select_indices_and_blocks, fake_select, ()),
        ("prepare_candidates", _prepare_candidates, fake_prepare, ()),
        ("select_prepared", select_from_prepared_candidates, fake_prepared, ()),
        ("color_input_hbm", _color_input_hbm, fake_color_input_hbm, ()),
        ("pin_router_inputs", _pin_router_inputs, fake_pin_router_inputs, ()),
    )
    mesh = get_pallas_op_mesh()
    registered = {}
    for name, function, fake, donate in definitions:
        op = pallas.jax_op(
            f"pallas::dsv41_packed_fp8_{name}",
            function,
            donate_argnums=donate,
            mesh=mesh,
        )
        op.register_fake(fake)
        registered[name] = op
    _ops.update(registered)


def _quantize_query(
    q: jax.Array,
    positions: jax.Array,
    cos_sin: jax.Array,
    weights: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    from vllm_torchtpu.kernels.deepseek_v4.rope import rope_quant

    values, scales = rope_quant(q, positions, cos_sin, power_of_two=True)
    return values, weights.astype(jnp.float32) * scales


def _write_index_k(
    banks: tuple[jax.Array, ...],
    records: jax.Array,
    keys: jax.Array,
    after: jax.Array,
    layout: tuple[int, ...],
) -> tuple[jax.Array, ...]:
    banks, _ = jax.lax.optimization_barrier((banks, after))
    return write_fp8_records(banks, records, keys, PackedFP8Layout(*layout))


def _prepare_candidates(
    banks: tuple[jax.Array, ...],
    page_table: jax.Array,
    candidates: jax.Array,
    requests: jax.Array,
    batch_max: jax.Array,
    layout: tuple[int, ...],
    block: int,
    width: int,
    topk: int,
) -> tuple[jax.Array, ...]:
    skip = jnp.minimum(batch_max.max(), width) <= topk
    return prepare_candidate_keys(
        banks, page_table, candidates, requests, layout, block, width, skip=skip
    )


def _read_index_k(
    banks: tuple[jax.Array, ...],
    records: jax.Array,
    layout: tuple[int, ...],
) -> jax.Array:
    return read_fp8_records(banks, records, PackedFP8Layout(*layout))


def _coloring_sync_copy_kernel(x_ref: Any, y_ref: Any) -> None:
    pltpu.sync_copy(x_ref, y_ref)


# NOTE: _color_input_hbm / _color_input_vmem emit XLA V0 `xla_coloring_hint`
# markers meant only as immediate operands to a downstream consumer (e.g. a
# matmul) with XLA MSA enabled (the TPU default). They are NOT standalone
# identity kernels:
# - Returning a hint directly as a module or tuple root bypasses XLA's
#   entry-parameter root copy pass (which runs before MSA strips the marker),
#   leaving an uncopied root buffer.
# - With MSA disabled, the unstripped sync_copy body is not valid for every
#   memory-space pair (e.g. VMEM->VMEM local DMA is unsupported on TPU v7x).
def _color_input_hbm(x: jax.Array) -> jax.Array:
    """Emit an XLA memory coloring hint placing ``x`` in HBM for its consumer."""
    with xla_metadata.set_xla_metadata(xla_coloring_hint=True):
        return pl.pallas_call(
            _coloring_sync_copy_kernel,
            out_shape=pltpu.HBM(x.shape, x.dtype),
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        )(x)


def _color_input_vmem(x: jax.Array) -> jax.Array:
    """Emit an XLA memory coloring hint placing ``x`` in VMEM for its consumer."""
    with xla_metadata.set_xla_metadata(xla_coloring_hint=True):
        return pl.pallas_call(
            _coloring_sync_copy_kernel,
            out_shape=pltpu.VMEM(x.shape, x.dtype),
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        )(x)


def _pin_router_inputs(
    x: jax.Array,
    w: jax.Array,
    h_space: int,
    w_space: int,
    min_rows: int,
) -> tuple[jax.Array, jax.Array]:
    """Emit numbering-independent XLA coloring hints for encoder router GEMMs.

    ``h_space`` / ``w_space``: ``-1`` leaves uncolored, ``0`` hints HBM, ``1``
    hints VMEM. ``min_rows`` is checked on the concrete JAX bucket shape so
    decode buckets stay an identity no-op.
    """
    if x.ndim != 2 or w.ndim != 2 or x.shape[0] < min_rows:
        return x, w
    if x.shape[0] % 8 == 0 and x.shape[1] % 128 == 0:
        if h_space == 0:
            x = _color_input_hbm(x)
        elif h_space == 1:
            x = _color_input_vmem(x)
    if w.shape[0] % 8 == 0 and w.shape[1] % 128 == 0:
        if w_space == 0:
            w = _color_input_hbm(w)
        elif w_space == 1:
            w = _color_input_vmem(w)
    return x, w
