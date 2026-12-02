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
"""Greedy steps sampled from the vocabulary-parallel argmax.

With ``TPU_GREEDY_TOP_TOKENS``, a step whose requests are all greedy, ask for
no logprobs and carry no grammar takes vLLM's
``LogitsProcessor.get_top_tokens``: each rank argmaxes its slice of the LM
head and only the (value, index) pairs are exchanged, so the full logits are
never gathered. Ties resolve to the lowest token id, the same as
``torch.argmax`` over the full logits: the local max keeps the first index of
its slice and the cross-rank argmax keeps the first rank, which owns the
lower ids.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.lora.layers import LogitsProcessorWithLoRA
from vllm.model_executor.layers.logits_processor import LogitsProcessor

from vllm_torchtpu.layers.adapter import dp_vocab_parallel
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    from vllm_torchtpu.runner import min_tokens as min_tokens_mask
    from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import (
        CachedRequestState,
        InputBatch,
    )

logger = init_logger(__name__)

# Sentinel returned by build_shared_stop_mask when active rows in one chunk
# require distinct stop-token sets (falls back to per-row stop-id masking).
HETEROGENEOUS_STOPS = object()


def resolve_head_owner(model: torch.nn.Module, dp_lockstep: bool) -> torch.nn.Module:
    """The module holding ``lm_head`` and its ``logits_processor``.

    Qwen3.5's wrapper keeps both on ``language_model``. Raises when the model
    cannot be served by the vocabulary-parallel argmax.
    """
    compute_logits = getattr(type(model), "compute_logits", None)
    if getattr(compute_logits, "__module__", "").startswith("vllm_torchtpu."):
        raise NotImplementedError(
            f"TPU_GREEDY_TOP_TOKENS: {type(model).__name__} computes its logits "
            "in a TPU-specific compute_logits that get_top_tokens does not "
            "reproduce; unset TPU_GREEDY_TOP_TOKENS for this model."
        )
    for module in model.modules():
        processor = getattr(module, "logits_processor", None)
        head = getattr(module, "lm_head", None)
        # vLLM's LoRA wrappers forward attribute lookups to the layer they
        # wrap, so checking the instance would find the base layer's
        # get_top_tokens and drop the wrapper's change to the logits. Checking
        # the class makes such a wrapper fail here; top_tokens handles the
        # LoRA one.
        has_top_tokens = isinstance(processor, LogitsProcessorWithLoRA) or hasattr(
            type(processor), "get_top_tokens"
        )
        if has_top_tokens and hasattr(head, "shard_indices"):
            break
    else:
        raise NotImplementedError(
            f"TPU_GREEDY_TOP_TOKENS: {type(model).__name__} has no module with "
            "an lm_head and a logits_processor.get_top_tokens; unset "
            "TPU_GREEDY_TOP_TOKENS for this model."
        )
    assert processor is not None and head is not None
    if processor.scale <= 0.0:
        raise NotImplementedError(
            "TPU_GREEDY_TOP_TOKENS: the argmax reduction needs a positive "
            f"logit scale, got {processor.scale}; unset TPU_GREEDY_TOP_TOKENS."
        )
    if dp_lockstep and head.tp_size > 1:
        # An idle engine issues the full-logits collective in lockstep with
        # its busy peers, which would be waiting in the pair exchange.
        raise NotImplementedError(
            "TPU_GREEDY_TOP_TOKENS with expert-parallel data parallelism and a "
            "tensor-parallel LM head is not supported; unset "
            "TPU_GREEDY_TOP_TOKENS or use tensor parallelism alone."
        )
    return module


def top_tokens(owner: torch.nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """The greedy token of each row, ``[rows, 1]`` int64 like
    ``torch.argmax(logits, dim=-1, keepdim=True)``."""
    processor = cast(
        "LogitsProcessor | LogitsProcessorWithLoRA", owner.logits_processor
    )
    head = cast("VocabParallelEmbedding", owner.lm_head)
    if isinstance(processor, LogitsProcessorWithLoRA):
        # The LoRA wrapper has no get_top_tokens, so the call would reach the
        # base layer and drop the lm_head LoRA delta. Take the argmax of the
        # wrapper's logits, which include the delta.
        return torch.argmax(processor(head, hidden_states), dim=-1, keepdim=True)
    tokens = processor.get_top_tokens(head, hidden_states)
    return tokens.to(torch.int64).view(-1, 1)


def supports_masked_top_tokens(owner: torch.nn.Module) -> bool:
    """Whether ``owner`` can apply ``min_tokens`` stop masks on local vocab
    shards before the greedy (value, index) all-gather."""
    processor = getattr(owner, "logits_processor", None)
    head = getattr(owner, "lm_head", None)
    if processor is None or head is None or not hasattr(head, "shard_indices"):
        return False
    if isinstance(processor, LogitsProcessorWithLoRA):
        return False
    if getattr(head, dp_vocab_parallel.DP_VOCAB_ATTR, False):
        return False
    if type(processor) is not LogitsProcessor:
        return False
    if getattr(head.shard_indices, "num_added_elements", 0) > 0:
        return False
    if processor.scale <= 0.0:
        return False
    soft_cap = getattr(processor, "soft_cap", None)
    return not (soft_cap is not None and soft_cap <= 0.0)


def shard_vocab_size(owner: torch.nn.Module) -> int:
    """Column count of one rank's local LM-head logit slice."""
    head = cast("VocabParallelEmbedding", owner.lm_head)
    per_part = getattr(head, "num_embeddings_per_partition", None)
    if per_part is not None:
        return int(per_part)
    return int(head.weight.shape[0])


def _shard_bounds(
    head: VocabParallelEmbedding,
) -> tuple[torch.Tensor | int, torch.Tensor | int]:
    """Local ``(vocab_start, num_padding)`` matching distributed_sampling.py."""
    vocab_start = getattr(head, "org_vocab_start_index", None)
    num_padding = getattr(head, "num_org_vocab_padding", None)
    if isinstance(vocab_start, torch.Tensor) and isinstance(num_padding, torch.Tensor):
        return vocab_start.to(torch.int32), num_padding.to(torch.int32)
    return (
        int(head.shard_indices.org_vocab_start_index),
        int(head.shard_indices.num_org_vocab_padding),
    )


def build_shared_stop_mask(
    state: min_tokens_mask.MinTokensState,
    rows: min_tokens_mask.StateRows,
    num_rows: int,
) -> tuple[np.ndarray, tuple[int, ...]] | object | None:
    """Fast host-side mask builder for a chunk whose masked rows share one
    stop-token set (the standard EOS case).

    Returns ``None`` if no row is still below ``min_tokens``,
    ``(row_masked [num_rows, 1] bool, stop_ids)`` when all active rows share
    identical ``stop_ids``, or ``HETEROGENEOUS_STOPS`` when multiple distinct
    stop-token sets are active in the same chunk.
    """
    shared_ids: tuple[int, ...] | None = None
    starts: list[int] = []
    lengths: list[int] = []
    for batch_index, (first, ahead, count) in rows.items():
        min_toks, num_output, stop_ids, structured = state[batch_index]
        n = min(count, min_toks - num_output - ahead)
        if n <= 0:
            continue
        assert not structured, (
            "masked greedy top_tokens cannot run with structured_outputs"
        )
        if shared_ids is None:
            shared_ids = stop_ids
        elif stop_ids != shared_ids:
            return HETEROGENEOUS_STOPS
        starts.append(first)
        lengths.append(n)
    if shared_ids is None:
        return None
    row_masked = np.zeros((num_rows, 1), dtype=np.bool_)
    for first, n in zip(starts, lengths, strict=True):
        row_masked[first : first + n, 0] = True
    return row_masked, shared_ids


def build_shard_stop_mask(
    owner: torch.nn.Module, stop_ids: Sequence[int]
) -> np.ndarray:
    """Static ``[1, shard_vocab]`` bool mask marking in-shard stop columns."""
    head = cast("VocabParallelEmbedding", owner.lm_head)
    shard_vocab = shard_vocab_size(owner)
    vocab_start = int(head.shard_indices.org_vocab_start_index)
    num_padding = int(head.shard_indices.num_org_vocab_padding)
    valid_width = max(0, shard_vocab - num_padding)
    mask = np.zeros((1, shard_vocab), dtype=np.bool_)
    for sid in stop_ids:
        local = int(sid) - vocab_start
        if 0 <= local < valid_width:
            mask[0, local] = True
    return mask


def _project_shard_logits(
    owner: torch.nn.Module, hidden_states: torch.Tensor
) -> tuple[
    VocabParallelEmbedding, torch.Tensor, torch.Tensor | int, torch.Tensor | int
]:
    processor = cast("LogitsProcessor", owner.logits_processor)
    head = cast("VocabParallelEmbedding", owner.lm_head)
    bias = getattr(head, "bias", None)
    logits = processor(head, hidden_states, bias, skip_gather=True)
    assert logits is not None
    vocab_start, num_padding = _shard_bounds(head)
    return head, logits, vocab_start, num_padding


def _reduce_shard_top_tokens(
    head: VocabParallelEmbedding,
    logits: torch.Tensor,
    vocab_start: torch.Tensor | int,
) -> torch.Tensor:
    """Cross-shard greedy argmax matching full-vocab ``torch.argmax`` ties."""
    shard_max, shard_argmax = torch.max(logits, dim=-1, keepdim=True)
    global_idx = shard_argmax.to(torch.int32) + vocab_start
    tp_size = int(head.tp_size)
    if tp_size == 1:
        return global_idx.to(torch.int64)
    pair = torch.cat(
        [shard_max.to(torch.float32).view(torch.int32), global_idx], dim=-1
    )
    gathered = tensor_model_parallel_all_gather(pair, dim=-1).reshape(
        logits.shape[0], tp_size, 2
    )
    all_max = gathered[:, :, 0].view(torch.float32)
    all_idx = gathered[:, :, 1]
    winner = torch.argmax(all_max, dim=-1, keepdim=True)
    cols = torch.arange(tp_size, dtype=winner.dtype, device=winner.device)
    picked = torch.where(
        cols.unsqueeze(0) == winner, all_idx, torch.zeros_like(all_idx)
    )
    return picked.sum(dim=-1, keepdim=True, dtype=torch.int32).to(torch.int64)


def shared_masked_top_tokens(
    owner: torch.nn.Module,
    hidden_states: torch.Tensor,
    row_masked: torch.Tensor,
    col_is_stop: torch.Tensor,
) -> torch.Tensor:
    """Fused shard-local LM head + padding & 1-D shared-stop mask + argmax.

    Keeping ``col_is_stop`` as ``[1, shard_vocab]`` bool (121 KiB at TP=2)
    stays inside XLA's fused dot+max epilogue with zero scatter race and
    supports any number of stop IDs in a single pass.
    """
    head, logits, vocab_start, num_padding = _project_shard_logits(owner, hidden_states)
    shard_vocab = logits.shape[-1]
    cols = torch.arange(shard_vocab, dtype=torch.int32, device=logits.device)
    invalid = (cols.unsqueeze(0) >= shard_vocab - num_padding) | (
        row_masked & col_is_stop
    )
    neg_inf = logits.new_full((), float("-inf"))
    logits = torch.where(invalid, neg_inf, logits)
    return _reduce_shard_top_tokens(head, logits, vocab_start)


def shard_logits_for_greedy(
    owner: torch.nn.Module, hidden_states: torch.Tensor
) -> torch.Tensor:
    """Shard-local LM head logits with trailing vocab padding set to -inf."""
    _, logits, _, num_padding = _project_shard_logits(owner, hidden_states)
    shard_vocab = logits.shape[-1]
    cols = torch.arange(shard_vocab, dtype=torch.int32, device=logits.device)
    neg_inf = logits.new_full((), float("-inf"))
    return torch.where(cols.unsqueeze(0) < shard_vocab - num_padding, logits, neg_inf)


def mask_shard_stop_tokens(
    owner: torch.nn.Module, logits: torch.Tensor, stop_ids: torch.Tensor
) -> torch.Tensor:
    """Collision-free per-row shard-local stop masking via unrolled compare.

    Avoids the scatter duplicate-index-0 hazard when a row mixes an in-shard
    local column 0 stop with an out-of-shard stop ID.
    """
    head = cast("VocabParallelEmbedding", owner.lm_head)
    vocab_start, num_padding = _shard_bounds(head)
    shard_vocab = logits.shape[-1]
    valid_width = shard_vocab - num_padding
    cols = torch.arange(shard_vocab, dtype=torch.int32, device=logits.device).unsqueeze(
        0
    )
    local_id = stop_ids - vocab_start
    in_shard = (stop_ids >= 0) & (local_id >= 0) & (local_id < valid_width)
    masked_id = torch.where(in_shard, local_id, -1)
    invalid = cols == masked_id[:, 0:1]
    for k in range(1, stop_ids.shape[1]):
        invalid = invalid | (cols == masked_id[:, k : k + 1])
    return torch.where(invalid, logits.new_full((), float("-inf")), logits)


def reduce_shard_top_tokens(
    owner: torch.nn.Module, logits: torch.Tensor
) -> torch.Tensor:
    """Cross-shard greedy argmax on pre-masked shard logits."""
    head = cast("VocabParallelEmbedding", owner.lm_head)
    vocab_start, _ = _shard_bounds(head)
    return _reduce_shard_top_tokens(head, logits, vocab_start)


def masked_top_tokens(
    owner: torch.nn.Module, hidden_states: torch.Tensor, stop_ids: torch.Tensor
) -> torch.Tensor:
    """Per-row stop-masked greedy top tokens for heterogeneous stop sets."""
    logits = shard_logits_for_greedy(owner, hidden_states)
    logits = mask_shard_stop_tokens(owner, logits, stop_ids)
    return reduce_shard_top_tokens(owner, logits)


def log_step_path(is_spec_step: bool, req_ids: Sequence[str | None]) -> None:
    """Logs, once per path, that a step's tokens came from the top tokens.

    Steps holding only the runner's synthetic warmup requests (ids
    ``__..__``) are skipped, so the line marks served traffic.
    """
    if all(req_id is None or req_id.startswith("__") for req_id in req_ids):
        return
    if is_spec_step:
        logger.info_once(
            "TPU_GREEDY_TOP_TOKENS: a speculative verify step took the top tokens"
        )
    else:
        logger.info_once(
            "TPU_GREEDY_TOP_TOKENS: a non-speculative step took the top tokens"
        )


def step_eligible(
    input_batch: InputBatch, requests: Mapping[str, CachedRequestState]
) -> bool:
    """Whether the step's tokens are fully determined by the top tokens:
    every request greedy, no logprobs and no grammar, which needs the full
    logits to mask."""
    if not input_batch.all_greedy or input_batch.max_num_logprobs is not None:
        return False
    for req_id in input_batch.req_ids:
        if req_id is None:
            continue
        params = requests[req_id].sampling_params
        if params is not None and params.structured_outputs is not None:
            logger.warning_once(
                "TPU_GREEDY_TOP_TOKENS: steps with a structured-output request "
                "gather the full logits"
            )
            return False
    return True
