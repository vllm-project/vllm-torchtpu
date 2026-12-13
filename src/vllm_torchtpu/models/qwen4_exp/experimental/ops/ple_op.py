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

# Provenance: copied from src/vllm_torchtpu/layers/adapter/custom_ops/ple_op.py at
# 5e8bbc8ff07b16beb8b08920ebe5a5a29a294d65.
#   Owned by models/qwen4_exp from this copy on.
"""Torch boundaries for encoded PLE embedding lookup."""

import functools

import jax
import torch
from torch_tpu._internal import pallas

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen4_exp.experimental import envs
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.ple import (
    decode_embeddings,
    resident_lookup_raw,
    short_conv,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.ple_dma_lookup import (
    ple_dma_lookup_raw,
    ple_dma_lookup_supported,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.ple_fused import (
    pooled_fused_ple_kq,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.pool import (
    pooled_short_conv,
    pooled_short_conv_cs,
    pooled_short_conv_speculative,
    pooled_short_conv_speculative_cs,
    write_prefill_checkpoint,
)

from ..kernels.ple_gate import normalized_gate_dot

logger = init_logger(__name__)
_LOOKUP_RECORDED: set[tuple[int, int, int, int]] = set()


def _record_lookup(tokens: int, chunk: int, chunk_tokens: int, min_rows: int) -> None:
    """Trace-time engagement record of a non-default PLE lookup."""
    key = (tokens, chunk, chunk_tokens, min_rows)
    if key in _LOOKUP_RECORDED:
        return
    _LOOKUP_RECORDED.add(key)
    width = min(chunk, -(-tokens // 8) * 8) if tokens else 0
    logger.info(
        "PLE lookup traced for %d tokens: %d gather(s) of %d tokens "
        "(VLLM_TPU_PLE_LOOKUP_CHUNK_TOKENS=%d, VLLM_TPU_PLE_LOOKUP_CHUNK_MIN_ROWS=%d)",
        tokens,
        -(-tokens // width) if width else 0,
        width,
        chunk_tokens,
        min_rows,
    )


@functools.cache
def build_raw_lookup_op(
    local_rows: int,
    head_dim: int,
    chunk_tokens: int = 8,
    owned_pct: int = 0,
    skip_empty: bool = False,
    min_rows: int = 0,
    fast_dma: bool = False,
):
    """The shard's first row is the int32[1] operand ``vocab_start``, not part
    of the op: a rank-specific op name or constant would make every TP rank
    trace a different graph (TPU_PRECOMPILE_PEER_REPLAY could not share it).
    ``chunk_tokens``: tokens per gather (VLLM_TPU_PLE_LOOKUP_CHUNK_TOKENS).
    ``min_rows`` (VLLM_TPU_PLE_LOOKUP_CHUNK_MIN_ROWS): lookups below this token
    count keep the default 8-token gathers.
    """
    gated = bool(min_rows) and chunk_tokens != 8

    def fn(table: jax.Array, ids: jax.Array, vocab_start: jax.Array) -> jax.Array:
        if fast_dma and ple_dma_lookup_supported(table, ids, head_dim=head_dim):
            return ple_dma_lookup_raw(
                table,
                ids,
                vocab_start,
                local_rows=local_rows,
                head_dim=head_dim,
            )
        chunk = 8 if gated and ids.shape[0] < min_rows else chunk_tokens
        if chunk_tokens != 8:
            _record_lookup(int(ids.shape[0]), chunk, chunk_tokens, min_rows)
        return resident_lookup_raw(
            table,
            ids,
            vocab_start,
            local_rows=local_rows,
            head_dim=head_dim,
            chunk_tokens=chunk,
            owned_pct=owned_pct,
            skip_empty=skip_empty,
        )

    suffix = "" if chunk_tokens == 8 else f"_c{chunk_tokens}"
    if owned_pct:
        suffix += f"_own{owned_pct}"
    if skip_empty:
        suffix += "_skip"
    if gated:
        suffix += f"_m{min_rows}"
    if fast_dma:
        suffix += "_fdma"
    op = pallas.jax_op(f"qwen4_exp::ple_raw_lookup_{local_rows}_{head_dim}{suffix}", fn)

    @op.register_fake
    def fake(table, ids, vocab_start):
        dtype = torch.int16 if table.dtype == torch.int16 else torch.int8
        return table.new_empty((ids.shape[0], ids.shape[1] * head_dim), dtype=dtype)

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
def build_pooled_short_conv_op(dilation, state_len, past_matmul=False):
    """``past_matmul``: history taps by one-hot matmul (VLLM_TPU_PLE_CONV_ONEHOT)."""
    fn = functools.partial(
        pooled_short_conv,
        dilation=dilation,
        state_len=state_len,
        past_matmul=past_matmul,
    )
    suffix = "_1h" if past_matmul else ""
    if envs.VLLM_TPU_PLE_WINDOW_RING:
        suffix += "_wring"
    if envs.VLLM_TPU_PLE_SPEC_RING_FOLD:
        suffix += "_srf"
    op = pallas.jax_op(
        f"qwen4_exp::pooled_short_conv_{dilation}_{state_len}{suffix}",
        fn,
        donate_argnums=(2,),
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
def build_pooled_speculative_short_conv_op(dilation, state_len, bounded=0, fold=False):
    """Pooled PLE history with per-verify-position checkpoint blocks.

    ``bounded`` (VLLM_TPU_PLE_DECODE_BOUNDED): uniform-window bounded op.
    ``fold`` (VLLM_TPU_PLE_D14_FOLD, with ``bounded``): fused conv + checkpoints.
    """
    fn = functools.partial(
        pooled_short_conv_speculative, dilation=dilation, state_len=state_len
    )
    suffix = ""
    if bounded:
        fn = functools.partial(fn, bounded=int(bounded))
        suffix = f"_bnd{int(bounded)}"
        if fold:
            fn = functools.partial(fn, fold=True)
            suffix += "_fold"
    if envs.VLLM_TPU_PLE_WINDOW_RING:
        suffix += "_wring"
    if envs.VLLM_TPU_PLE_SPEC_RING_FOLD:
        suffix += "_srf"
    op = pallas.jax_op(
        f"qwen4_exp::pooled_spec_short_conv_{dilation}_{state_len}{suffix}",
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
def build_pooled_fused_ple_op(
    streams,
    hidden,
    eps,
    dilation,
    state_len,
    token_tile,
    tap_mode,
    norm_mode="sum",
    precision="torch",
    weights_kn=False,
):
    """Prefill PLE after the lookup on the unified pool (VLLM_TPU_PLE_FUSED)."""
    fn = functools.partial(
        pooled_fused_ple_kq,
        streams=streams,
        hidden=hidden,
        eps=eps,
        dilation=dilation,
        state_len=state_len,
        token_tile=token_tile,
        tap_mode=tap_mode,
        norm_mode=norm_mode,
        precision=precision,
        weights_kn=weights_kn,
    )
    op = pallas.jax_op(
        f"qwen4_exp::pooled_fused_ple_{streams}x{hidden}_{dilation}_{state_len}"
        f"_m{token_tile}_{tap_mode}{'' if norm_mode == 'sum' else '_n' + norm_mode}"
        f"{'_xp' if precision == 'xla' else ''}{'_kn' if weights_kn else ''}",
        fn,
        donate_argnums=(8,),
    )

    @op.register_fake
    def fake(
        h, e, key_w, value_w, wk, wq, wc, conv_w, pool, starts, ids, initial, valid
    ):
        return torch.empty_like(pool), torch.empty_like(h)

    def run(
        h, e, key_w, value_w, wk, wq, wc, conv_w, pool, starts, ids, initial, valid
    ):
        updated, output = op(
            h, e, key_w, value_w, wk, wq, wc, conv_w, pool, starts, ids, initial, valid
        )
        pool.copy_(updated)
        return output

    return run


@functools.cache
def build_pooled_short_conv_cs_op(dilation, state_len, streams, split):
    """Channel-sharded pooled PLE conv over one HC stream per TP rank."""
    fn = functools.partial(
        pooled_short_conv_cs,
        dilation=dilation,
        state_len=state_len,
        streams=streams,
        split=split,
    )
    op = pallas.jax_op(
        f"qwen4_exp::pooled_short_conv_cs{streams}x{split}_{dilation}_{state_len}",
        fn,
        donate_argnums=(2,),
    )

    @op.register_fake
    def fake(x, weight, pool, starts, ids, initial, rank):
        piece = x.new_empty((x.shape[0], x.shape[1] // (streams * split)))
        return torch.empty_like(pool), piece

    def run(x, weight, pool, starts, ids, initial, rank):
        updated, piece = op(x, weight, pool, starts, ids, initial, rank)
        pool.copy_(updated)
        return piece

    return run


@functools.cache
def build_pooled_speculative_short_conv_cs_op(dilation, state_len, streams, split):
    """Channel-sharded speculative pooled PLE conv over one HC stream per TP rank."""
    fn = functools.partial(
        pooled_short_conv_speculative_cs,
        dilation=dilation,
        state_len=state_len,
        streams=streams,
        split=split,
    )
    op = pallas.jax_op(
        f"qwen4_exp::pooled_spec_short_conv_cs{streams}x{split}_{dilation}_{state_len}",
        fn,
        donate_argnums=(2,),
    )

    @op.register_fake
    def fake(x, weight, pool, starts, ids, initial, read_ids, ckpt_ids, windowed, rank):
        piece = x.new_empty((x.shape[0], x.shape[1] // (streams * split)))
        return torch.empty_like(pool), piece

    def run(x, weight, pool, starts, ids, initial, read_ids, ckpt_ids, windowed, rank):
        updated, piece = op(
            x, weight, pool, starts, ids, initial, read_ids, ckpt_ids, windowed, rank
        )
        pool.copy_(updated)
        return piece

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

    def inverse_rms(raw, norm):
        grouped = raw.float().unflatten(-1, (streams, hidden))
        return torch.rsqrt(grouped.square().mean(dim=-1) + norm.variance_epsilon)

    def dispatch(key, query, norm_key, norm_query):
        return native(
            key,
            query,
            inverse_rms(key, norm_key),
            inverse_rms(query, norm_query),
            norm_key.weight,
            norm_query.weight,
        ).unsqueeze(-1)

    return dispatch
