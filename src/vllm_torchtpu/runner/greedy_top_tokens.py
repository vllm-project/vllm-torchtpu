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

import torch
from vllm.lora.layers import LogitsProcessorWithLoRA
from vllm.model_executor.layers.logits_processor import LogitsProcessor

from vllm_torchtpu.layers.adapter import dp_vocab_parallel
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import token_id_logprobs

if TYPE_CHECKING:
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import (
        CachedRequestState,
        InputBatch,
    )

logger = init_logger(__name__)


class _LogitsProbe(torch.nn.Module):
    """Sentinel logits_processor used to verify passthrough ``compute_logits``."""

    def __init__(self, expected_head: torch.nn.Module) -> None:
        super().__init__()
        self.expected_head = expected_head
        self.sentinel_in = object()
        self.sentinel_out = object()
        self.calls = 0
        self.matched = False

    def forward(
        self,
        lm_head: torch.nn.Module,
        hidden_states: object,
        embedding_bias: torch.Tensor | None = None,
    ) -> object:
        expected_bias = getattr(self.expected_head, "bias", None)
        self.calls += 1
        self.matched = (
            lm_head is self.expected_head
            and hidden_states is self.sentinel_in
            and embedding_bias is expected_bias
        )
        return self.sentinel_out


def _verify_passthrough_compute_logits(
    model: torch.nn.Module, owner: torch.nn.Module
) -> bool:
    """True when ``model.compute_logits`` is absent or passes straight through
    ``owner.logits_processor(owner.lm_head, hidden_states, lm_head.bias)``."""
    compute_logits = getattr(model, "compute_logits", None)
    if not callable(compute_logits):
        return True
    probe = _LogitsProbe(cast(torch.nn.Module, owner.lm_head))
    orig_processor = owner.logits_processor
    owner.logits_processor = probe
    try:
        out = compute_logits(probe.sentinel_in)
    except Exception:
        # Non-passthrough compute_logits inspect tensor attrs/ops on the
        # object() sentinels and raise; fail closed to NotImplementedError.
        out = None
    finally:
        owner.logits_processor = orig_processor
    return probe.calls == 1 and probe.matched and out is probe.sentinel_out


def find_passthrough_head_owner(
    model: torch.nn.Module,
) -> tuple[torch.nn.Module | None, str | None]:
    """``(owner, None)`` for the module holding ``lm_head`` and its
    ``logits_processor``, or ``(None, reason)`` when the model cannot be
    served by the vocabulary-parallel argmax.

    Qwen3.5's wrapper keeps both on ``language_model``. A model is refused
    when ``compute_logits`` performs pre- or post-processing beyond
    ``logits_processor(lm_head, hidden_states, lm_head.bias)``. Also called
    from ``runner/distributed_sampling.py``, so ``TPU_GREEDY_TOP_TOKENS`` and
    ``tpu_vocab_parallel_sampling`` admit the same models.
    """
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
        return None, (
            f"{type(model).__name__} has no module with an lm_head and a "
            "logits_processor.get_top_tokens"
        )
    assert processor is not None and head is not None
    if processor.scale <= 0.0:
        return None, f"non-positive logit scale {processor.scale}"
    if not _verify_passthrough_compute_logits(model, module):
        return None, (
            f"{type(model).__name__}.compute_logits performs custom pre- or "
            "post-processing beyond "
            "logits_processor(lm_head, hidden_states, lm_head.bias)"
        )
    return module, None


def resolve_head_owner(model: torch.nn.Module, dp_lockstep: bool) -> torch.nn.Module:
    """The module holding ``lm_head`` and its ``logits_processor``.

    Raises when ``find_passthrough_head_owner`` refuses the model, or under
    expert-parallel data parallelism with a tensor-parallel LM head.
    """
    owner, reason = find_passthrough_head_owner(model)
    if owner is None:
        raise NotImplementedError(
            f"TPU_GREEDY_TOP_TOKENS: {reason}; unset TPU_GREEDY_TOP_TOKENS "
            "for this model."
        )
    head = cast("VocabParallelEmbedding", owner.lm_head)
    if dp_lockstep and head.tp_size > 1:
        # An idle engine issues the full-logits collective in lockstep with
        # its busy peers, which would be waiting in the pair exchange.
        raise NotImplementedError(
            "TPU_GREEDY_TOP_TOKENS with expert-parallel data parallelism and a "
            "tensor-parallel LM head is not supported; unset "
            "TPU_GREEDY_TOP_TOKENS or use tensor parallelism alone."
        )
    return owner


def _sharded_greedy_sd_ineligible_reason(
    model: torch.nn.Module,
    dp_lockstep: bool,
    vocab_size: int,
    *,
    speculative: bool,
) -> tuple[torch.nn.Module | None, str | None]:
    if speculative:
        return None, "speculative decoding uses the full-logits rejection sampler"
    if dp_lockstep:
        return None, "expert-parallel data parallelism is enabled"
    owner, reason = find_passthrough_head_owner(model)
    if owner is None:
        return None, reason
    processor = owner.logits_processor
    head = cast("VocabParallelEmbedding", owner.lm_head)
    if (
        getattr(head, dp_vocab_parallel.DP_VOCAB_ATTR, False)
        or getattr(head, "parallel_group", None) is not None
    ):
        return (
            None,
            "lm_head is sharded over a custom or EP group (TPU_DP_VOCAB_PARALLEL)",
        )
    if getattr(head.shard_indices, "num_added_elements", None) != 0:
        return None, "lm_head has added vocabulary elements"
    if isinstance(processor, LogitsProcessorWithLoRA):
        return None, "LoRA-wrapped LogitsProcessor requires the full-logits LoRA delta"
    if type(processor) not in (LogitsProcessor, dp_vocab_parallel.TpuLogitsProcessor):
        return None, f"unsupported logits processor {type(processor).__name__}"
    processor = cast(LogitsProcessor, processor)
    if processor.logits_as_input:
        return None, "logits_as_input=True requires full logits"
    if processor.soft_cap is not None and processor.soft_cap <= 0.0:
        return None, f"non-positive soft_cap={processor.soft_cap}"
    vocab_start_buf = getattr(head, "org_vocab_start_index", None)
    num_pad_buf = getattr(head, "num_org_vocab_padding", None)
    if not isinstance(vocab_start_buf, torch.Tensor) or not isinstance(
        num_pad_buf, torch.Tensor
    ):
        return None, "lm_head shard bounds are not registered as buffers"
    shard_vocab = int(getattr(head, "num_embeddings_per_partition", 0))
    if shard_vocab <= 0 or shard_vocab % 32 != 0:
        return None, f"shard_vocab ({shard_vocab}) is not a positive multiple of 32"
    padded_start = int(
        getattr(
            head.shard_indices,
            "padded_org_vocab_start_index",
            head.shard_indices.org_vocab_start_index,
        )
    )
    if padded_start % 32 != 0:
        return (
            None,
            f"padded_org_vocab_start_index ({padded_start}) is not a multiple of 32",
        )
    head_org_vocab = getattr(head, "org_vocab_size", None)
    if head_org_vocab is None or int(head_org_vocab) != vocab_size:
        return (
            None,
            (
                f"lm_head.org_vocab_size ({head_org_vocab}) "
                f"!= runner vocab_size ({vocab_size})"
            ),
        )
    if int(processor.org_vocab_size) != vocab_size:
        return (
            None,
            (
                f"logits_processor.org_vocab_size ({processor.org_vocab_size}) "
                f"!= runner vocab_size ({vocab_size})"
            ),
        )
    return owner, None


def resolve_sharded_greedy_sd_owner(
    model: torch.nn.Module,
    dp_lockstep: bool,
    vocab_size: int,
    *,
    speculative: bool = False,
) -> torch.nn.Module | None:
    """Resolves the LM head owner for TP-sharded greedy structured decoding,
    returning ``None`` when ineligible so structured steps fall back cleanly
    to full-logits masking."""
    owner, reason = _sharded_greedy_sd_ineligible_reason(
        model, dp_lockstep, vocab_size, speculative=speculative
    )
    if reason is not None:
        logger.info_once(
            "TPU_GREEDY_TOP_TOKENS: sharded structured decoding disabled (%s); "
            "structured steps will gather full logits.",
            reason,
        )
        return None
    return owner


def top_tokens(owner: torch.nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """The greedy token of each row, ``[rows, 1]`` int64 like
    ``torch.argmax(logits, dim=-1, keepdim=True)``."""
    processor = cast(
        "LogitsProcessor | LogitsProcessorWithLoRA", owner.logits_processor
    )
    head = cast("VocabParallelEmbedding", owner.lm_head)
    bias = getattr(head, "bias", None)
    if isinstance(processor, LogitsProcessorWithLoRA):
        # The LoRA wrapper has no get_top_tokens, so the call would reach the
        # base layer and drop the lm_head LoRA delta. Take the argmax of the
        # wrapper's logits, which include the delta.
        return torch.argmax(processor(head, hidden_states, bias), dim=-1, keepdim=True)
    tokens = processor.get_top_tokens(head, hidden_states, bias)
    return tokens.to(torch.int64).view(-1, 1)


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


def log_sharded_sd_path(req_ids: Sequence[str | None]) -> None:
    """Logs once when served traffic takes the sharded structured-output path."""
    if all(req_id is None or req_id.startswith("__") for req_id in req_ids):
        return
    logger.info_once(
        "TPU_GREEDY_TOP_TOKENS: a structured-output step took the sharded "
        "vocab-parallel path"
    )


def step_eligible(
    input_batch: InputBatch,
    requests: Mapping[str, CachedRequestState],
    *,
    warn_on_structured_output: bool = True,
) -> bool:
    """Whether the step's tokens are fully determined by the top tokens:
    every request greedy, no logprobs and no grammar, which needs the full
    logits to mask."""
    if (
        not input_batch.all_greedy
        or input_batch.max_num_logprobs is not None
        or token_id_logprobs.has_active(input_batch.logprob_token_ids)
    ):
        return False
    for req_id in input_batch.req_ids:
        if req_id is None:
            continue
        params = requests[req_id].sampling_params
        if params is not None and params.structured_outputs is not None:
            if warn_on_structured_output:
                logger.warning_once(
                    "TPU_GREEDY_TOP_TOKENS: steps with a structured-output request "
                    "gather the full logits"
                )
            return False
    return True


def step_eligible_sharded_sd(
    input_batch: InputBatch, requests: Mapping[str, CachedRequestState]
) -> bool:
    """Whether a step is eligible for TP-sharded greedy structured decoding:
    every request greedy, no logprobs, and at least one request carrying a
    structured-output grammar."""
    if (
        not input_batch.all_greedy
        or input_batch.max_num_logprobs is not None
        or token_id_logprobs.has_active(input_batch.logprob_token_ids)
    ):
        return False
    for req_id in input_batch.req_ids:
        if req_id is None:
            continue
        params = requests[req_id].sampling_params
        if params is not None and params.structured_outputs is not None:
            return True
    return False
