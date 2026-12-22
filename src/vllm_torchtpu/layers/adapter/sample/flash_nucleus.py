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
"""Device-side FlashNucleus sampling from the LM head.

The kernel samples each row from its top-k / top-p distribution without
materializing ``[rows, vocab]`` logits. This module decides which LM heads it
can stand in for and feeds it from the runner's per-row sampling tensors.
"""

from __future__ import annotations

import dataclasses
from enum import StrEnum
from typing import TYPE_CHECKING, NamedTuple, cast

import jax.numpy as jnp
import torch
from jax.typing import DTypeLike
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)
from vllm.v1.outputs import LogprobsTensors

from vllm_torchtpu.kernels.flash_nucleus import FlashNucleusConfig, num_candidates
from vllm_torchtpu.kernels.flash_nucleus.pallas_kernel import is_pallas_supported
from vllm_torchtpu.layers.adapter.custom_ops import flash_nucleus_op
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR

if TYPE_CHECKING:
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

_LOGIT_DTYPES: dict[torch.dtype, DTypeLike] = {
    torch.bfloat16: jnp.bfloat16,
    torch.float32: jnp.float32,
}
# Two uniforms carry the high and low 16 bits of each of the two seed words.
_SEED_COLUMNS = 4
# Candidates the sampler needs per unit of top_k for its single pass to pay
# off. A top-k row is sampled in the single pass only while no vector lane
# holds more than k_lane of its top-k tokens, which becomes unlikely well
# before top_k reaches the candidate count. Measured end to end on v6e: faster
# than full logits up to this ratio, slower from about 5.
_CANDIDATES_PER_TOP_K = 6.4


class FlashNucleusMode(StrEnum):
    """Marks a chunk the runner samples with FlashNucleus."""

    CANDIDATES = "flash_nucleus_candidates"


@dataclasses.dataclass(frozen=True)
class FlashNucleusHead:
    """An LM head FlashNucleus can sample from."""

    hidden_dtype: torch.dtype
    config: FlashNucleusConfig

    @property
    def num_candidates(self) -> int:
        """Candidates the sampler draws from, one uniform each."""
        return num_candidates(self.config.k_lane)

    @property
    def max_top_k(self) -> int:
        """Largest top-k worth sampling here; above it most rows fall back."""
        return int(self.num_candidates / _CANDIDATES_PER_TOP_K)


class FlashNucleusSample(NamedTuple):
    token_ids: torch.Tensor  # [rows, 1] int64
    # Of the sampled token alone, under softmax(logits / T) with T = 1 for
    # greedy rows. Ranks are exact only for rows that set need_rank.
    logprobs: LogprobsTensors


def resolve_head(
    owner: torch.nn.Module, hidden_dtype: torch.dtype
) -> FlashNucleusHead | str:
    """Describes ``owner.lm_head`` for the sampler, or says why it cannot.

    The sampler reproduces ``owner.logits_processor(owner.lm_head, hidden)``
    for a plain matmul head that is not tensor-parallel and that the Pallas
    kernel supports.

    Args:
      owner: Module holding ``lm_head`` and its ``logits_processor``.
      hidden_dtype: Dtype of the hidden states the head receives.

    Returns:
      The head description, or the reason the head is not supported.
    """
    processor = cast("LogitsProcessor", owner.logits_processor)
    head = owner.lm_head
    if not isinstance(head, ParallelLMHead):
        return f"lm_head is a {type(head).__name__}, not a ParallelLMHead"
    if not isinstance(
        head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
    ):
        return f"lm_head is quantized ({type(head.quant_method).__name__})"
    if head.bias is not None:
        return "lm_head has a bias"
    if head.tp_size > 1:
        return f"lm_head is tensor-parallel (tp_size {head.tp_size})"
    if processor.org_vocab_size != head.org_vocab_size:
        return (
            f"logits_processor keeps {processor.org_vocab_size} tokens of an "
            f"lm_head with {head.org_vocab_size}"
        )
    weight = head.weight
    transposed = getattr(head, WEIGHT_FLIPPED_ATTR, False)
    shard_vocab = head.num_embeddings_per_partition
    vocab_dim = 1 if transposed else 0
    if weight.shape[vocab_dim] != shard_vocab:
        return (
            f"lm_head weight {tuple(weight.shape)} does not hold "
            f"{shard_vocab} tokens along dim {vocab_dim}"
        )
    if processor.scale <= 0.0:
        return f"non-positive logit scale {processor.scale}"
    if processor.soft_cap is not None and processor.soft_cap <= 0.0:
        return f"non-positive soft_cap {processor.soft_cap}"
    head_dtype = processor.head_dtype
    logit_dtype = hidden_dtype
    if head_dtype is not None and head_dtype != hidden_dtype:
        # LogitsProcessor then casts the hidden states and the weight to
        # head_dtype, which it can only do to a [vocab, hidden] weight. A
        # cast up to float32 is exact, and the kernel accumulates in float32
        # anyway, so it takes the operands as they are.
        if head_dtype != torch.float32:
            return f"head_dtype {head_dtype} with {hidden_dtype} hidden states"
        if transposed:
            return f"head_dtype {head_dtype} with a [hidden, vocab] lm_head weight"
        if weight.dtype not in _LOGIT_DTYPES:
            return f"unsupported lm_head weight dtype {weight.dtype}"
        if hidden_dtype not in _LOGIT_DTYPES:
            return f"unsupported hidden-state dtype {hidden_dtype}"
        logit_dtype = head_dtype
    elif hidden_dtype != weight.dtype:
        return f"{hidden_dtype} hidden states with a {weight.dtype} lm_head weight"
    if logit_dtype not in _LOGIT_DTYPES:
        return f"unsupported logits dtype {logit_dtype}"
    hidden_size = weight.shape[1 - vocab_dim]
    if not is_pallas_supported(
        _LOGIT_DTYPES[hidden_dtype], _LOGIT_DTYPES[weight.dtype], hidden_size
    ):
        return (
            f"the kernel does not support {hidden_dtype} hidden states of size "
            f"{hidden_size} with a {weight.dtype} lm_head weight"
        )
    return FlashNucleusHead(
        hidden_dtype=hidden_dtype,
        config=FlashNucleusConfig(
            weight_transposed=transposed,
            logit_dtype=_LOGIT_DTYPES[logit_dtype],
            scale=processor.scale,
            soft_cap=processor.soft_cap,
        ),
    )


def build_op(head: FlashNucleusHead) -> None:
    """Registers the head's op; call once at model load."""
    flash_nucleus_op.build_op(head.config)


def rng_width(head: FlashNucleusHead) -> int:
    """Per-row width of the float32 uniform draw ``sample`` consumes."""
    return head.num_candidates + _SEED_COLUMNS


def _seed_word(u_high: torch.Tensor, u_low: torch.Tensor) -> torch.Tensor:
    """32 random bits as int32 from two uniforms in ``[0, 1)``."""
    high = (u_high * 65536.0).to(torch.int32)
    low = (u_low * 65536.0).to(torch.int32)
    return (high << 16) | low


def sample(
    owner: torch.nn.Module,
    head: FlashNucleusHead,
    hidden_states: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    u: torch.Tensor,
    need_rank: torch.Tensor,
) -> FlashNucleusSample:
    """Samples one token per row of ``hidden_states`` from ``owner.lm_head``.

    Args:
      owner: The module ``head`` was resolved from.
      head: ``resolve_head(owner, hidden_states.dtype)``, with its op built.
      hidden_states: ``[rows, hidden]`` final hidden states.
      temperatures: ``[rows]`` float32; ``<= SAMPLING_EPS`` is greedy.
      top_k: ``[rows]`` int32; ``<= 0`` or ``>= vocab`` disables top-k.
      top_p: ``[rows]`` float32; ``>= 1`` disables top-p.
      u: ``[rows, rng_width(head)]`` float32 uniforms in ``[0, 1)``.
      need_rank: ``[rows]`` bool; rows whose rank must be exact.
    """
    assert hidden_states.dtype == head.hidden_dtype, (
        f"lm_head was admitted for {head.hidden_dtype} hidden states, got "
        f"{hidden_states.dtype}"
    )
    lm_head = cast(ParallelLMHead, owner.lm_head)
    vocab_start = cast(torch.Tensor, lm_head.org_vocab_start_index)
    num_padding = cast(torch.Tensor, lm_head.num_org_vocab_padding)
    seeds = u[:, head.num_candidates :]
    tokens, log_probs, ranks = flash_nucleus_op.flash_nucleus_op(
        head.config,
        x=hidden_states,
        weight=cast(torch.Tensor, lm_head.weight),
        temperatures=temperatures,
        top_k=top_k,
        top_p=top_p,
        seed0=_seed_word(seeds[:, 0], seeds[:, 1]),
        seed1=_seed_word(seeds[:, 2], seeds[:, 3]),
        need_rank=need_rank,
        u_cand=u[:, : head.num_candidates],
        vocab_start=vocab_start.to(torch.int32).reshape(1),
        num_padding=num_padding.to(torch.int32).reshape(1),
    )
    return FlashNucleusSample(
        token_ids=tokens.to(torch.int64).unsqueeze(1),
        logprobs=LogprobsTensors(
            logprob_token_ids=tokens.unsqueeze(1),
            logprobs=log_probs.unsqueeze(1),
            selected_token_ranks=ranks,
        ),
    )
