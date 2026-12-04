# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_DRAFT_VOCAB_K: the Qwen4Exp MTP draft scores only K target-vocab rows.

The draft borrows the target's vocab-parallel lm_head (248320 rows). With K > 0 the
draft gets its own head over the K most frequent target tokens (a frequency ranking
shipped as `assets/draft_vocab_rank.u32.gz`, or VLLM_TPU_DRAFT_VOCAB_MAP), split
evenly over the TP ranks (K / tp rows each, gathered from the target shards once at
load), plus `draft_vocab_map` (int32 [K], draft row -> target id). The greedy draft
pick (`shard_argmax.greedy_draft_token`) takes the vocab-shard argmax over the K rows
and maps the winner to its target id, so every draft token is a valid target id.
Stacks with VLLM_TPU_DRAFT_LMHEAD_FP8 (the FP8 copy is then of the K-row head).

NOT bitwise, by design: a target token outside the K rows can never be drafted, so
the real acceptance length can drop by up to that token mass. Target verify and
rejection sampling are unchanged (the output distribution is unchanged); the target
lm_head module, weight and logits are untouched. The megakernel draft step
(VLLM_TPU_MK_DRAFT) keeps the full bf16 head (`draft_lm_head.bf16_lm_head`) unless
VLLM_TPU_MK_DRAFT_HEAD_VOCAB packs the K-row head (`truncated_lm_head`).

The ranking asset: token counts of the Qwen3.8 tokenizer over benchmark-independent
public text (see `assets/README.md`); added/special tokens are ranked first.
"""

from __future__ import annotations

import copy
import gzip
import os
from typing import Any

import numpy as np
import torch
from torch import nn

from vllm_torchtpu import envs

ASSET = os.path.join(os.path.dirname(__file__), "assets", "draft_vocab_rank.u32.gz")


def load_rank(path: str = "") -> np.ndarray:
    """Target ids, most frequent first (uint32 little-endian, gzip)."""
    with gzip.open(path or ASSET, "rb") as f:
        return np.frombuffer(f.read(), dtype="<u4").astype(np.int64)


def kept_ids(k: int, vocab: int, tp: int, path: str = "") -> np.ndarray:
    """The draft's K target ids, ascending: the first K ranked ids below `vocab`."""
    if k <= 0 or k % tp:
        raise ValueError(f"VLLM_TPU_DRAFT_VOCAB_K={k} must be a positive multiple of tp={tp}")
    rank = load_rank(path)
    rank = rank[rank < vocab]
    if len(np.unique(rank)) != len(rank):
        raise ValueError("draft vocab ranking has duplicate ids")
    if k > len(rank):
        raise ValueError(f"VLLM_TPU_DRAFT_VOCAB_K={k} exceeds the ranking ({len(rank)} ids)")
    return np.sort(rank[:k])


def _full_head_rows(head: nn.Module, rows: torch.Tensor) -> torch.Tensor:
    """`rows` of the full target head weight on this rank: all-gather the vocab shards
    once (load time) and select."""
    weight = head.weight.detach()
    if getattr(head, "tp_size", 1) > 1:
        from vllm.distributed import tensor_model_parallel_all_gather

        weight = tensor_model_parallel_all_gather(weight, dim=0)
    return torch.index_select(weight, 0, rows.to(weight.device)).contiguous()


class _BF16HeadMethod:
    def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None):
        return torch.nn.functional.linear(x, layer.weight, bias)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        del layer


class TruncatedDraftLMHead(nn.Module):
    """K-row vocab-parallel head: rank r holds draft rows [r * K/tp, (r + 1) * K/tp)."""

    def __init__(self, head: nn.Module, kept: np.ndarray) -> None:
        super().__init__()
        tp, rank = int(getattr(head, "tp_size", 1)), int(getattr(head, "tp_rank", 0))
        k = len(kept)
        local = k // tp
        self.tp_size, self.tp_rank = tp, rank
        self.org_vocab_size = self.org_vocab_size_padded = k
        self.num_embeddings = self.num_embeddings_padded = k
        self.num_embeddings_per_partition, self.embedding_dim = local, head.embedding_dim
        self.bias = None
        rows = torch.as_tensor(kept[rank * local:(rank + 1) * local], dtype=torch.int64)
        with torch.no_grad():
            self.weight = nn.Parameter(_full_head_rows(head, rows), requires_grad=False)
        self.quant_method = _BF16HeadMethod()


def maybe_truncate_draft_vocab(draft: Any) -> bool:
    """With VLLM_TPU_DRAFT_VOCAB_K > 0, bind a K-row head, a K-wide logits processor
    and `draft_vocab_map` on the draft; the borrowed head stays `draft.bf16_lm_head`.
    Returns whether it bound. The borrowed head object and weight are not modified."""
    k = envs.VLLM_TPU_DRAFT_VOCAB_K
    if k <= 0:
        return False
    if getattr(draft, "draft_vocab_map", None) is not None:
        return True
    # Every stock greedy draft pick goes through greedy_draft_token, which maps the
    # pick on both its vocab-shard and its full-logits branch (the step-0 carry
    # routes there whenever `draft_vocab_map` is bound).
    head = draft.lm_head
    lp = draft.logits_processor
    kept = kept_ids(k, int(lp.org_vocab_size), int(getattr(head, "tp_size", 1)),
                    envs.VLLM_TPU_DRAFT_VOCAB_MAP)
    trunc = TruncatedDraftLMHead(head, kept)
    sub = copy.copy(lp)
    sub.vocab_size = sub.org_vocab_size = k
    object.__setattr__(draft, "bf16_lm_head", head)
    if envs.VLLM_TPU_MK_DRAFT_HEAD_VOCAB:
        # The K-row bf16 head for the megakernel draft's packer, which releases it
        # (VLLM_TPU_DRAFT_LMHEAD_FP8 may replace `lm_head` below); not a submodule.
        object.__setattr__(draft, "truncated_head", trunc)
    draft._modules["lm_head"] = trunc
    draft._modules["logits_processor"] = sub
    draft.register_buffer(
        "draft_vocab_map",
        torch.as_tensor(kept, dtype=torch.int32, device=trunc.weight.device),
        persistent=False,
    )
    return True


def truncated_lm_head(draft: Any) -> nn.Module | None:
    """The draft's K-row bf16 head (VLLM_TPU_DRAFT_VOCAB_K), or None when unbound."""
    return getattr(draft, "truncated_head", None)
