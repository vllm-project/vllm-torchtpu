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
"""The vocab-parallel LM head stored hidden-major, and its fused row top-1.

``runner.utils.relayout_lm_heads`` stores an LM head shard ``[shard, hidden]``
as ``[hidden, padded_width(shard)]`` (zero columns past the shard) and gives
it ``HiddenMajorLMHeadMethod``, whose projection is ``x @ weight`` cut back to
the shard width, so every ``LogitsProcessor`` path sees the same logits shape.

``shard_top1`` replaces ``processor(head, h, skip_gather=True)`` followed by a
padding mask and ``torch.max(dim=-1)`` with ``kernels/lm_head_top1.py`` when
``supports`` admits the call: a hidden-major head under a plain bf16
``LogitsProcessor`` projection (no scale, soft cap, bias or separate head
dtype) at a row count the kernel takes: above ``XLA_MAX_ROWS`` rows for the
verify path, and for an MTP draft head at every row count up to the
head's ``draft_top1_rows`` (``draft_head_takes_kernel``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import jax
import torch
from torch.tpu import pallas
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)

from vllm_torchtpu.kernels import lm_head_top1 as kernel

if TYPE_CHECKING:
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )


class HiddenMajorLMHeadMethod(UnquantizedEmbeddingMethod):
    """LM head whose weight is stored ``[hidden, padded_width(shard)]``.

    ``draft_top1_rows``: the largest row count an MTP draft head of it runs
    at, when the kernel takes that many rows (and so every smaller count),
    else 0: the draft's per-bucket programs hand buckets between traces only
    when their inputs are used in one order, so all of its buckets take one
    path (``runner.utils.relayout_lm_heads`` sets it)."""

    def __init__(self, draft_top1_rows: int = 0) -> None:
        super().__init__()
        self.draft_top1_rows = draft_top1_rows

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shard = cast(int, layer.num_embeddings_per_partition)
        logits = torch.matmul(x, cast(torch.Tensor, layer.weight))[..., :shard]
        return logits if bias is None else logits + bias

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("a hidden-major LM head is not an embedding table")


def _logits_top1(
    valid: jax.Array, x: jax.Array, w: jax.Array, n: int
) -> tuple[jax.Array, ...]:
    return kernel.lm_head_top1(valid, x, w, n, True)


def _top1(
    valid: jax.Array, x: jax.Array, w: jax.Array, n: int
) -> tuple[jax.Array, ...]:
    return kernel.lm_head_top1(valid, x, w, n, False)


def _fake_top1(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows = x.shape[0]
    return (
        torch.empty((rows, 1), dtype=torch.float32, device=x.device),
        torch.empty((rows, 1), dtype=torch.int32, device=x.device),
    )


def _fake_logits_top1(
    valid: torch.Tensor, x: torch.Tensor, w: torch.Tensor, n: int
) -> tuple[torch.Tensor, ...]:
    del valid, w
    logits = torch.empty((x.shape[0], n), dtype=x.dtype, device=x.device)
    return (logits, *_fake_top1(x))


# Registered at import, not lazily: both call sites run inside compiled
# forwards, where Dynamo cannot trace a lock-guarded registration.
_logits_top1_op = pallas.jax_op("pallas::lm_head_logits_top1", _logits_top1)
_logits_top1_op.register_fake(_fake_logits_top1)
_top1_op = pallas.jax_op("pallas::lm_head_top1", _top1)
_top1_op.register_fake(lambda valid, x, w, n: _fake_top1(x))


# Up to this many rows XLA's dot on the hidden-major head (with its separate
# row max) is the faster form, which the verify path takes: on one
# TensorCore with an [8192, 7808] shard it measured 1.3-1.4 us under the
# kernel at 64 rows and 18-21 us over it at 128.
# The crossover is shape-dependent; other shards have not been measured.
XLA_MAX_ROWS = 64


def is_plain_projection(processor: object, dtype: torch.dtype) -> bool:
    """Whether ``processor`` projects through ``quant_method.apply`` unchanged:
    vLLM's ``LogitsProcessor`` itself, with no scale, soft cap or input
    logits (wrappers such as LoRA's are not one), whose ``head_dtype`` is
    ``dtype`` or unset: another one makes ``_apply_head`` call ``F.linear``
    on the weight itself."""
    if not isinstance(processor, LogitsProcessor):
        return False
    proc: Any = processor
    cls: Any = type(processor)
    return (
        cls._get_logits is LogitsProcessor._get_logits
        and cls._apply_head is LogitsProcessor._apply_head
        and cls.forward is LogitsProcessor.forward
        and not proc.logits_as_input
        and proc.scale == 1.0
        and proc.soft_cap is None
        and proc.head_dtype in (None, dtype)
    )


def supports(
    processor: object,
    head: VocabParallelEmbedding,
    hidden_states: torch.Tensor,
    xla_max_rows: int = XLA_MAX_ROWS,
    with_logits: bool = True,
) -> bool:
    """Whether ``processor(head, hidden_states)`` is the bf16 matmul the
    kernel computes, on a hidden-major head, at a shape it takes, above
    ``xla_max_rows`` rows."""
    if not (
        isinstance(head.quant_method, HiddenMajorLMHeadMethod)
        and is_plain_projection(processor, hidden_states.dtype)
    ):
        return False
    processor = cast(LogitsProcessor, processor)
    weight = cast(torch.Tensor, head.weight)
    return (
        hidden_states.device.type == "tpu"
        and hidden_states.shape[0] > xla_max_rows
        and getattr(head, "bias", None) is None
        and hidden_states.dim() == 2
        and hidden_states.dtype == torch.bfloat16
        and weight.dtype == hidden_states.dtype
        and weight.shape[0] == hidden_states.shape[1]
        and kernel.supports(
            hidden_states.shape[0],
            weight.shape[0],
            cast(int, head.num_embeddings_per_partition),
            with_logits,
        )
    )


def draft_head_takes_kernel(
    processor: object, head: VocabParallelEmbedding, hidden_states: torch.Tensor
) -> bool:
    """Whether a greedy (draft) head call takes the kernel: at every row
    count up to the head's ``draft_top1_rows``, never above it, so one draft
    model's buckets all take the same path."""
    method = head.quant_method
    return (
        isinstance(method, HiddenMajorLMHeadMethod)
        and hidden_states.shape[0] <= method.draft_top1_rows
        and supports(processor, head, hidden_states, xla_max_rows=0, with_logits=False)
    )


def shard_top1(
    head: VocabParallelEmbedding,
    hidden_states: torch.Tensor,
    valid: torch.Tensor,
    with_logits: bool,
) -> tuple[torch.Tensor, ...]:
    """The shard's row top-1 over its first ``valid`` columns.

    Returns ``(logits, max, argmax)`` with ``with_logits`` (logits ``[rows,
    shard]`` bf16 with padding at -inf), else ``(max, argmax)``: ``max`` f32
    ``[rows, 1]`` holding a bf16 value and ``argmax`` int32 ``[rows, 1]``, the
    first shard-local column attaining it, as ``torch.max(dim=-1,
    keepdim=True)`` over the bf16 logits.
    """
    valid = valid.to(torch.int32).reshape(1)
    op = _logits_top1_op if with_logits else _top1_op
    shard = cast(int, head.num_embeddings_per_partition)
    return tuple(op(valid, hidden_states, head.weight, shard))
