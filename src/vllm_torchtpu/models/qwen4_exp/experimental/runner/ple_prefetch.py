# SPDX-License-Identifier: Apache-2.0
"""Host PLE rows gathered from host token ids before the forward is dispatched
(VLLM_TPU_PLE_HOST_PREFETCH).

With the PLE table offloaded to the host, the first pipeline stage hashes a
step's n-gram ids on the device, copies them back, gathers the table rows on
the host and uploads them in the middle of the forward
(``models/qwen4_exp/experimental/ple_offload.py``). The ids copy waits behind
the previous forward on the device's in-order stream, so the worker thread
blocks until that forward ends, and the layers after the PLE layer are
dispatched only after the gather and upload: the device idles for that host
time every step, and any host time the worker spends before the forward lands
on the device too.

A prefill-only step's input ids are prompt tokens the host already holds, so
the ids follow from the host token store alone. ``PLEHostPrefetch.prepare``
hashes them with the same arithmetic as ``ple.ngram_ids`` (integer products,
XOR and remainders, so the values are exact), gathers the rows into the
table's pinned buffers and starts their upload before the step's input
staging fence is recorded; ``host_lookup_start`` and ``host_lookup_finish``
then hand the uploaded rows to the PLE layer without touching the host. A
step whose inputs the host does not hold (substituted async tokens, draft
rows, a split token layout) keeps the device path.

``VLLM_TPU_PLE_HOST_PREFETCH_CHECK=N`` compares the first N prefetched id
tensors with the device's ids (one blocking copy each); a mismatch drops that
step's rows and turns the prefetch off for the rest of the run.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from vllm_torchtpu import envs as shared_envs  # experimental-env-read: ple prefetch
from vllm_torchtpu.logger import init_logger

from .. import ple_offload
from ..pooled_ple import Qwen4ExpPooledPLE

logger = init_logger(__name__)


def ngram_ids_host(
    tokens: np.ndarray,
    context: np.ndarray,
    request: np.ndarray,
    chunk_pos: np.ndarray,
    multipliers: np.ndarray,
    vocab_sizes: np.ndarray,
    offsets: np.ndarray,
    *,
    eos_token_id: int,
    heads_per_ngram: int,
) -> np.ndarray:
    """``ple.ngram_ids`` on host arrays: table rows for every head of every
    token, shape [num_tokens, heads], int64."""
    tokens = tokens.astype(np.int64, copy=False)
    context = context.astype(np.int64, copy=False)
    multipliers = multipliers.astype(np.int64, copy=False)
    vocab_sizes = vocab_sizes.astype(np.int64, copy=False)
    offsets = offsets.astype(np.int64, copy=False)
    num_tokens = tokens.shape[0]
    context_len = context.shape[-1]
    crossed = np.zeros(num_tokens, dtype=bool)
    mixed = tokens * multipliers[0]
    blocks = []
    for shift in range(1, context_len + 1):
        from_step = np.zeros(num_tokens, dtype=np.int64)
        from_step[shift:] = tokens[: num_tokens - shift]
        from_context = context[
            request, np.clip(context_len - shift + chunk_pos, 0, context_len - 1)
        ]
        token = np.where(chunk_pos >= shift, from_step, from_context)
        token = np.where(crossed, eos_token_id, token)
        crossed |= token == eos_token_id
        mixed = np.bitwise_xor(mixed, token * multipliers[shift])
        heads = slice((shift - 1) * heads_per_ngram, shift * heads_per_ngram)
        blocks.append(np.remainder(mixed[:, None], vocab_sizes[heads]) + offsets[heads])
    return np.concatenate(blocks, axis=-1)


def step_lookup_ids(
    token_ids: np.ndarray,
    row_start: int,
    query_start_loc: np.ndarray,
    seq_lens: np.ndarray,
    input_ids: np.ndarray,
    num_tokens: int,
    multipliers: np.ndarray,
    vocab_sizes: np.ndarray,
    offsets: np.ndarray,
    *,
    eos_token_id: int,
    ngram_size: int,
    heads_per_ngram: int,
) -> np.ndarray:
    """The int32 ids ``Qwen4ExpPooledPLE._lookup_ids`` computes on the device
    for one forward, from host state: ``token_ids`` is the input batch's token
    store, the step's requests are its rows ``row_start + i`` with chunks at
    ``query_start_loc`` and lengths ``seq_lens`` after the chunk, and
    ``input_ids`` holds the chunk tokens. Rows from the last chunk token to
    ``num_tokens`` are -1."""
    num_reqs = query_start_loc.shape[0] - 1
    starts = query_start_loc.astype(np.int64)
    query_lens = starts[1:] - starts[:-1]
    total = int(starts[-1])
    context_lens = seq_lens[:num_reqs].astype(np.int64) - query_lens
    columns = context_lens[:, None] + np.arange(1 - ngram_size, 0, dtype=np.int64)
    rows = np.arange(row_start, row_start + num_reqs)
    gathered = token_ids[rows[:, None], np.clip(columns, 0, None)].astype(np.int64)
    context = np.where(columns >= 0, gathered, eos_token_id)
    request = np.repeat(np.arange(num_reqs, dtype=np.int64), query_lens)
    chunk_pos = np.arange(total, dtype=np.int64) - starts[request]
    ids = np.full((num_tokens, (ngram_size - 1) * heads_per_ngram), -1, dtype=np.int32)
    if total:
        ids[:total] = ngram_ids_host(
            input_ids[:total],
            context,
            request,
            chunk_pos,
            multipliers,
            vocab_sizes,
            offsets,
            eos_token_id=eos_token_id,
            heads_per_ngram=heads_per_ngram,
        )
    return ids


class PLEHostPrefetch:
    """The host PLE layer of this pipeline stage and the host copies of its
    hash constants; ``prepare`` runs once per forward on the first stage."""

    def __init__(self, ple: Any):
        e = ple.ple_embedding
        self.ple = ple
        self.prefix = ple.prefix
        self.table = e.ngram_embedding
        self.ngram_size = int(e.ngram_size)
        self.heads_per_ngram = int(e.heads_per_ngram)
        self.eos_token_id = int(e.eos_token_id)
        self.embedding_dim = int(self.table.embedding_dim) * (
            (self.ngram_size - 1) * self.heads_per_ngram
        )
        self.fp8 = self.table.storage_dtype == torch.float8_e4m3fn
        self._consts: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.prepared = 0
        self.skipped = 0

    @classmethod
    def find(cls, vllm_config: Any) -> PLEHostPrefetch | None:
        """The prefetch for the one host-offloaded PLE layer this stage holds,
        or None (knob off, no such layer, or one the prefetch does not cover)."""
        if not shared_envs.VLLM_TPU_PLE_HOST_PREFETCH:  # experimental-env-read: opt-in
            return None
        layers = [
            m
            for m in vllm_config.compilation_config.static_forward_context.values()
            if isinstance(m, Qwen4ExpPooledPLE) and m.cpu_offload
        ]
        if len(layers) != 1:
            logger.info(
                "VLLM_TPU_PLE_HOST_PREFETCH: %d host PLE layers on this stage; off",
                len(layers),
            )
            return None
        ple = layers[0]
        if getattr(ple.parallel, "across_dp", False):
            logger.warning(
                "VLLM_TPU_PLE_HOST_PREFETCH: the PLE ids gather across DP; off"
            )
            return None
        prefetch = cls(ple)
        check_steps = (
            shared_envs.VLLM_TPU_PLE_HOST_PREFETCH_CHECK  # experimental-env-read: check
        )
        logger.info(
            "VLLM_TPU_PLE_HOST_PREFETCH: %s rows gathered from host token ids "
            "before dispatch (check %d)",
            prefetch.prefix,
            check_steps,
        )
        return prefetch

    def _constants(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._consts is None:
            e = self.ple.ple_embedding
            self._consts = tuple(
                t.detach().to("cpu").numpy().astype(np.int64)
                for t in (
                    e.layer_multipliers,
                    e.ngram_heads_vocab_sizes,
                    e.ngram_heads_offsets,
                )
            )
        return self._consts

    def prepare(
        self, runner: Any, start_index: int, num_reqs: int, num_tokens: int, device: Any
    ) -> None:
        """Hashes, gathers and starts uploading this forward's rows, and
        offers them to the PLE layer's lookup ops."""
        multipliers, vocab_sizes, offsets = self._constants()
        ids = step_lookup_ids(
            runner.input_batch.token_ids_cpu,
            start_index,
            runner.query_start_loc_np[: num_reqs + 1],
            runner.seq_lens_np,
            runner.input_ids_cpu.numpy(),
            num_tokens,
            multipliers,
            vocab_sizes,
            offsets,
            eos_token_id=self.eos_token_id,
            ngram_size=self.ngram_size,
            heads_per_ngram=self.heads_per_ngram,
        )
        table = self.table
        start = table.shard_indices.org_vocab_start_index
        end = table.shard_indices.org_vocab_end_index
        dtype = np.int16 if table.storage_dtype == torch.bfloat16 else np.uint8
        raw = table._lookup_into_buffer(ids.reshape(-1), start, end, dtype)
        if table.storage_dtype != torch.bfloat16:
            raw = raw.view(torch.int8)
        rows = raw.reshape(num_tokens, self.embedding_dim).to(
            device, non_blocking=raw.is_pinned()
        )
        ple_offload.offer_prefetch(self.prefix, rows, ids)
        self.prepared += 1
