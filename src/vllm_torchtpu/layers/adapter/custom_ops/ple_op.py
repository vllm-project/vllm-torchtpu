# SPDX-License-Identifier: Apache-2.0
"""Torch boundaries for encoded PLE embedding lookup."""

import functools
import zlib

import jax
import torch
from torch_tpu._internal import pallas

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.qwen4_exp.ple import (
    decode_embeddings,
    head_embed_rows,
    head_window,
    ngram_ids_kernel,
    resident_lookup_raw,
    short_conv,
)
from vllm_torchtpu.kernels.qwen4_exp.ple_gate import normalized_gate_dot
from vllm_torchtpu.kernels.qwen4_exp.pool import (
    pooled_ple_uniform,
    pooled_short_conv,
    pooled_short_conv_speculative,
    pooled_short_conv_uniform,
    write_prefill_checkpoint,
)


@functools.cache
def build_raw_lookup_op(
    local_rows: int,
    head_dim: int,
    chunk_tokens: int = 8,
    owned_pct: int = 0,
    head_rows: tuple[tuple[int, int], ...] | None = None,
    ngram: tuple | None = None,
):
    """The shard's first row is the int32[1] operand ``vocab_start``, not part
    of the op: a rank-specific op name or constant would make every TP rank
    trace a different graph (TPU_PRECOMPILE_PEER_REPLAY could not share it).
    ``chunk_tokens``: tokens per gather (VLLM_TPU_PLE_LOOKUP_CHUNK_TOKENS).
    ``head_rows``: each id column's row range (see ``resident_lookup_raw``).
    ``ngram``: ``ngram_ids_kernel``'s keyword arguments as a tuple of items; the
    op then takes ``(table, input_ids, query_start_loc, ngram_context,
    vocab_start)`` and hashes the ids itself (-1 from ``query_start_loc[-1]``
    on, as ``_lookup_ids`` masks them).
    """

    def rows(table, ids, vocab_start, first_head=None):
        return resident_lookup_raw(
            table,
            ids,
            vocab_start,
            local_rows=local_rows,
            head_dim=head_dim,
            chunk_tokens=chunk_tokens,
            owned_pct=owned_pct,
            head_rows=head_rows,
            first_head=first_head,
        )

    # jax_op reads the operand types from the annotations.
    def lookup(table: jax.Array, ids: jax.Array, vocab_start: jax.Array) -> jax.Array:
        return rows(table, ids, vocab_start)

    def hashed(
        table: jax.Array,
        input_ids: jax.Array,
        starts: jax.Array,
        context: jax.Array,
        vocab_start: jax.Array,
    ) -> jax.Array:
        window = head_window(head_rows, local_rows)
        if window is None:
            ids = ngram_ids_kernel(input_ids, starts, context, **dict(ngram))
            return rows(table, ids, vocab_start)
        ids, first = ngram_ids_kernel(
            input_ids,
            starts,
            context,
            **dict(ngram),
            vocab_start=vocab_start,
            window=window,
        )
        return rows(table, ids, vocab_start, first[0])

    suffix = "" if chunk_tokens == 8 else f"_c{chunk_tokens}"
    if owned_pct:
        suffix += f"_own{owned_pct}"
    if head_rows is not None:
        suffix += f"_heads{zlib.crc32(repr(head_rows).encode()):08x}"
    if ngram is not None:
        suffix += f"_ngram{zlib.crc32(repr(ngram).encode()):08x}"
    op = pallas.jax_op(
        f"qwen4_exp::ple_raw_lookup_{local_rows}_{head_dim}{suffix}",
        lookup if ngram is None else hashed,
    )

    if ngram is None:

        @op.register_fake
        def fake(table, ids, vocab_start):
            dtype = torch.int16 if table.dtype == torch.int16 else torch.int8
            return table.new_empty((ids.shape[0], ids.shape[1] * head_dim), dtype=dtype)

    else:
        heads = len(dict(ngram)["vocab_sizes"])

        @op.register_fake
        def fake(table, input_ids, starts, context, vocab_start):
            dtype = torch.int16 if table.dtype == torch.int16 else torch.int8
            return table.new_empty((input_ids.shape[0], heads * head_dim), dtype=dtype)

    return op


@functools.cache
def build_head_embed_rows_op(
    local_rows: int,
    head_dim: int,
    head_rows: tuple[tuple[int, int], ...],
    ngram: tuple,
):
    """``head_embed_rows`` as one op: ``(table, embedding, input_ids,
    query_start_loc, ngram_context, vocab_start, *bounds)`` -> the masked
    token-embedding rows and the hashed lookup op's raw rows (``build_raw_lookup_op``
    with ``ngram``). ``vocab_start`` (int32 [1]) and the five int32 scalars
    ``bounds`` (``get_masked_input_and_mask``'s arguments after the ids, the
    embedding's buffers) are operands for the reason ``build_raw_lookup_op``
    gives."""
    window = head_window(head_rows, local_rows)
    assert window is not None, head_rows
    heads = len(head_rows)

    # jax_op reads the operand types from the annotations.
    def rows(
        table: jax.Array,
        embedding: jax.Array,
        input_ids: jax.Array,
        starts: jax.Array,
        context: jax.Array,
        vocab_start: jax.Array,
        org_start: jax.Array,
        org_end: jax.Array,
        org_padding: jax.Array,
        added_start: jax.Array,
        added_end: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        bounds = (vocab_start, org_start, org_end, org_padding, added_start, added_end)
        return head_embed_rows(
            table,
            embedding,
            input_ids,
            starts,
            context.T,
            jax.numpy.concatenate([b.reshape(1) for b in bounds]),
            **dict(ngram),
            local_rows=local_rows,
            head_dim=head_dim,
            window=window,
        )

    op = pallas.jax_op(
        f"qwen4_exp::ple_head_embed_rows_{local_rows}_{head_dim}"
        f"_heads{zlib.crc32(repr(head_rows).encode()):08x}"
        f"_ngram{zlib.crc32(repr(ngram).encode()):08x}",
        rows,
    )

    @op.register_fake
    def fake(table, embedding, input_ids, starts, context, vocab_start, *bounds):
        tokens = input_ids.shape[0]
        return (
            embedding.new_empty((tokens, embedding.shape[1])),
            table.new_empty((tokens, heads * head_dim), dtype=torch.int8),
        )

    return op


@functools.cache
def build_decode_op():
    def fn(raw_embeddings: jax.Array, scale: jax.Array) -> jax.Array:
        return decode_embeddings(raw_embeddings, scale)

    op = pallas.jax_op("qwen4_exp::ple_decode", fn)

    @op.register_fake
    def fake(raw_embeddings, scale):
        return torch.empty_like(raw_embeddings, dtype=torch.bfloat16)

    return op


@functools.cache
def build_short_conv_op(dilation: int):
    def fn(
        x: jax.Array,
        weight: jax.Array,
        history: jax.Array,
        starts: jax.Array,
        slots: jax.Array,
        initial: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        output, updated = short_conv(
            x, weight, history, starts, slots, initial, dilation=dilation
        )
        return updated, output

    op = pallas.jax_op(f"qwen4_exp::ple_short_conv_{dilation}", fn, donate_argnums=(2,))

    @op.register_fake
    def fake(x, weight, history, starts, slots, initial):
        return torch.empty_like(history), torch.empty_like(x)

    def run(x, weight, history, starts, slots, initial):
        updated, output = op(x, weight, history, starts, slots, initial)
        history.copy_(updated)
        return output

    return run


@functools.cache
def build_pooled_short_conv_op(dilation, state_len):
    fn = functools.partial(pooled_short_conv, dilation=dilation, state_len=state_len)
    op = pallas.jax_op(
        f"qwen4_exp::pooled_short_conv_{dilation}_{state_len}", fn, donate_argnums=(2,)
    )

    @op.register_fake
    def fake(x, weight, pool, starts, ids, initial):
        return torch.empty_like(pool), torch.empty_like(x)

    def run(x, weight, pool, starts, ids, initial):
        updated, output = op(x, weight, pool, starts, ids, initial)
        pool.copy_(updated)
        return output

    return run


@functools.cache
def build_pooled_speculative_short_conv_op(dilation, state_len):
    """Pooled PLE history with per-verify-position checkpoint blocks."""
    fn = functools.partial(
        pooled_short_conv_speculative, dilation=dilation, state_len=state_len
    )
    op = pallas.jax_op(
        f"qwen4_exp::pooled_spec_short_conv_{dilation}_{state_len}",
        fn,
        donate_argnums=(2,),
    )

    @op.register_fake
    def fake(x, weight, pool, starts, ids, initial, read_ids, ckpt_ids, windowed):
        return torch.empty_like(pool), torch.empty_like(x)

    def run(x, weight, pool, starts, ids, initial, read_ids, ckpt_ids, windowed):
        updated, output = op(
            x, weight, pool, starts, ids, initial, read_ids, ckpt_ids, windowed
        )
        pool.copy_(updated)
        return output

    return run


@functools.cache
def build_pooled_uniform_short_conv_op(dilation, state_len):
    """The speculative op of uniform verify steps (``pooled_short_conv_uniform``):
    returns the conv output and the int32 row-keep mask."""
    fn = functools.partial(
        pooled_short_conv_uniform, dilation=dilation, state_len=state_len
    )
    op = pallas.jax_op(
        f"qwen4_exp::pooled_uniform_short_conv_{dilation}_{state_len}",
        fn,
        donate_argnums=(2,),
    )

    @op.register_fake
    def fake(x, weight, pool, starts, ids, initial, read_ids, ckpt_ids, windowed):
        kept = x.new_empty((x.shape[0],), dtype=torch.int32)
        return torch.empty_like(pool), torch.empty_like(x), kept

    def run(x, weight, pool, starts, ids, initial, read_ids, ckpt_ids, windowed):
        updated, output, kept = op(
            x, weight, pool, starts, ids, initial, read_ids, ckpt_ids, windowed
        )
        pool.copy_(updated)
        return output, kept

    return run


@functools.cache
def build_pooled_ple_uniform_op(dilation: int, state_len: int, eps: float):
    """The PLE layer of a uniform verify step after its projections, one op
    (``pooled_ple_uniform``): returns ``hidden`` plus the layer's output."""
    fn = functools.partial(
        pooled_ple_uniform, eps=eps, dilation=dilation, state_len=state_len
    )
    op = pallas.jax_op(
        f"qwen4_exp::pooled_ple_uniform_{dilation}_{state_len}"
        f"_eps{zlib.crc32(repr(eps).encode()):08x}",
        fn,
        donate_argnums=(8,),
    )

    @op.register_fake
    def fake(hidden, key, key_inv, value, kw, qw, nw, cw, pool, *metadata):
        return torch.empty_like(pool), torch.empty_like(hidden)

    def run(hidden, key, key_inv, value, kw, qw, nw, cw, pool, *metadata):
        updated, out = op(hidden, key, key_inv, value, kw, qw, nw, cw, pool, *metadata)
        pool.copy_(updated)
        return out

    return run


@functools.cache
def build_pooled_prefill_checkpoint_op(state_len):
    """Pooled PLE history at internal prefill checkpoints (tail fold)."""
    fn = functools.partial(write_prefill_checkpoint, state_len=state_len)
    op = pallas.jax_op(
        f"qwen4_exp::pooled_prefill_ckpt_{state_len}", fn, donate_argnums=(0,)
    )

    @op.register_fake
    def fake(pool, x, starts, offsets, ids):
        return torch.empty_like(pool)

    def run(pool, x, starts, offsets, ids):
        pool.copy_(op(pool, x, starts, offsets, ids))

    return run


@functools.cache
def build_normalized_gate_dot_op(streams: int):
    """Fused per-stream RMS-normalized key . query gate dot, BF16 [T, S]."""

    def fn(
        key: jax.Array,
        query: jax.Array,
        key_inv: jax.Array,
        query_inv: jax.Array,
        key_weight: jax.Array,
        query_weight: jax.Array,
    ) -> jax.Array:
        return normalized_gate_dot(
            key, query, key_inv, query_inv, key_weight, query_weight, streams=streams
        )

    op = pallas.jax_op(f"qwen4_exp::ple_gate_dot_s{streams}", fn)

    @op.register_fake
    def fake(key, query, key_inv, query_inv, key_weight, query_weight):
        return key.new_empty((key.shape[0], streams), dtype=torch.bfloat16)

    @op.register_kernel("cpu")
    def cpu(key, query, key_inv, query_inv, key_weight, query_weight):
        raise NotImplementedError("The fused PLE gate requires TPU tensors")

    return op


def inverse_rms(raw, norm, streams: int, hidden: int):
    """FP32 [T, streams] inverse RMS of each stream of ``raw`` (``norm``'s eps)."""
    grouped = raw.float().unflatten(-1, (streams, hidden))
    return torch.rsqrt(grouped.square().mean(dim=-1) + norm.variance_epsilon)


def build_normalized_gate_dot_dispatch(streams: int, hidden: int):
    """PLE gate dot ``[T, S, 1]``, chosen when the layer is constructed.

    Default: the Torch path (two grouped RMS norms, BF16 products, FP32 sum).
    VLLM_TPU_PLE_FUSED_GATE: one Pallas kernel applies the norm weights,
    multiplies and reduces per stream without materializing the normalized
    key and query; only the per-stream inverse RMS is computed outside.
    """
    if not envs.VLLM_TPU_PLE_FUSED_GATE:

        def dot(key, query, norm_key, norm_query):
            key = norm_key(key).unflatten(-1, (streams, hidden))
            query = norm_query(query).unflatten(-1, (streams, hidden))
            # As in upstream's gate kernel, the products are rounded to the
            # activation dtype and then summed in fp32.
            return (key * query).float().sum(dim=-1, keepdim=True).to(key.dtype)

        return dot

    native = build_normalized_gate_dot_op(streams)

    def dispatch(key, query, norm_key, norm_query):
        return native(
            key,
            query,
            inverse_rms(key, norm_key, streams, hidden),
            inverse_rms(query, norm_query, streams, hidden),
            norm_key.weight,
            norm_query.weight,
        ).unsqueeze(-1)

    return dispatch
