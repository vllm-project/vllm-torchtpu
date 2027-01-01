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
``LogitsProcessor.get_top_tokens`` (or ``distributed_sampling.greedy_tokens``
when the model masks static ``_suppress_token_ids``): each rank argmaxes its
slice of the LM head and only the (value, index) pairs are exchanged, so the
full logits are never gathered. Ties resolve to the lowest token id, the same
as ``torch.argmax`` over the full logits: the local max keeps the first index
of its slice and the cross-rank argmax keeps the first rank, which owns the
lower ids.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, cast

import torch
from vllm.lora.layers import LogitsProcessorWithLoRA

from vllm_torchtpu.layers.adapter.sample import (
    distributed_sampling as distributed_sampling_ops,
)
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


_MISSING = object()


class _LogitsProbe(torch.nn.Module):
    """Sentinel logits_processor used to verify passthrough ``compute_logits``."""

    def __init__(
        self, expected_head: torch.nn.Module, sentinel_out: object = _MISSING
    ) -> None:
        super().__init__()
        self.expected_head = expected_head
        self.sentinel_in = object()
        self.sentinel_out = object() if sentinel_out is _MISSING else sentinel_out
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


def _extract_suppress_token_ids(
    model: torch.nn.Module, org_vocab_size: int
) -> tuple[int, ...] | None:
    """Returns deduplicated static ``_suppress_token_ids`` from ``model``.

    Returns ``()`` when absent/empty, or ``None`` if malformed or out of range.
    """
    raw = getattr(model, "_suppress_token_ids", None)
    if raw is None:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes):
        return None
    if not raw:
        return ()
    cleaned: list[int] = []
    for tid in raw:
        if isinstance(tid, bool) or not isinstance(tid, int):
            return None
        if tid < 0 or tid >= org_vocab_size:
            return None
        cleaned.append(tid)
    return tuple(dict.fromkeys(cleaned))


def _run_logits_probe(
    compute_logits: object,
    owner: torch.nn.Module,
    sentinel_out: object = _MISSING,
) -> tuple[_LogitsProbe, object]:
    probe = _LogitsProbe(cast(torch.nn.Module, owner.lm_head), sentinel_out)
    orig_processor = owner.logits_processor
    owner.logits_processor = probe
    try:
        out = cast(object, compute_logits(probe.sentinel_in))  # type: ignore[operator]
    except Exception:
        # Non-passthrough compute_logits inspect tensor attrs/ops on the
        # object() sentinels and raise; fail closed to NotImplementedError.
        out = None
    finally:
        owner.logits_processor = orig_processor
    return probe, out


def _verify_passthrough_compute_logits(
    model: torch.nn.Module,
    owner: torch.nn.Module,
    org_vocab_size: int,
    suppress_ids: tuple[int, ...] = (),
) -> tuple[bool, tuple[int, ...]]:
    """Checks whether ``model.compute_logits`` is absent, passes straight
    through ``owner.logits_processor(owner.lm_head, hidden_states, lm_head.bias)``,
    or only fills static ``suppress_ids`` to ``-inf`` afterwards.

    Returns ``(ok, verified_suppress_ids)``.
    """
    compute_logits = getattr(model, "compute_logits", None)
    if not callable(compute_logits):
        return True, ()
    # Snapshot any device-index cache before probing: even the failing sentinel
    # probe can initialize ``_suppress_token_ids_cache = {}`` before raising on
    # ``sentinel_out.device``.
    orig_cache = getattr(model, "_suppress_token_ids_cache", _MISSING)
    orig_cache_copy = dict(orig_cache) if isinstance(orig_cache, dict) else None
    try:
        probe, out = _run_logits_probe(compute_logits, owner)
        if probe.calls == 1 and probe.matched and out is probe.sentinel_out:
            return True, ()
        if not suppress_ids:
            return False, ()

        # Verify compute_logits does nothing besides masking suppress_ids to
        # -inf across the full vocabulary width and a wide value range.
        probe_logits = torch.linspace(
            -1e4, 1e4, org_vocab_size, dtype=torch.float32
        ).unsqueeze(0)
        expected = probe_logits.clone()
        expected[:, list(suppress_ids)] = float("-inf")
        probe, out = _run_logits_probe(compute_logits, owner, sentinel_out=probe_logits)
    finally:
        if orig_cache is _MISSING:
            if hasattr(model, "_suppress_token_ids_cache"):
                delattr(model, "_suppress_token_ids_cache")
        elif orig_cache_copy is not None and isinstance(orig_cache, dict):
            orig_cache.clear()
            orig_cache.update(orig_cache_copy)
            model._suppress_token_ids_cache = orig_cache  # type: ignore[assignment]
        else:
            model._suppress_token_ids_cache = orig_cache  # type: ignore[assignment]
    if probe.calls != 1 or not probe.matched or not isinstance(out, torch.Tensor):
        return False, ()
    out_tensor = cast(torch.Tensor, out)
    ok = out_tensor.shape == expected.shape and torch.equal(out_tensor, expected)
    return ok, suppress_ids if ok else ()


def find_passthrough_head_owner(
    model: torch.nn.Module,
) -> tuple[torch.nn.Module | None, str | None]:
    """``(owner, None)`` for the module holding ``lm_head`` and its
    ``logits_processor``, or ``(None, reason)`` when the model cannot be
    served by the vocabulary-parallel argmax.

    Qwen3.5's wrapper keeps both on ``language_model``. A model is admitted
    when ``compute_logits`` returns ``logits_processor(lm_head, hidden_states,
    lm_head.bias)`` unchanged or only masks static ``_suppress_token_ids`` to
    ``-inf``; non-positive ``soft_cap``, invalid ``_suppress_token_ids``, or
    any other custom pre-/post-processing is refused. Also called from
    ``runner/distributed_sampling.py``, so ``TPU_GREEDY_TOP_TOKENS`` and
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
    # LogitsProcessorWithLoRA forwards attributes dynamically via __getattr__.
    soft_cap = getattr(processor, "soft_cap", None)
    if isinstance(soft_cap, int | float) and soft_cap <= 0.0:
        return None, f"non-positive soft_cap={soft_cap}"
    raw_vocab = getattr(processor, "org_vocab_size", 0)
    org_vocab_size = raw_vocab if isinstance(raw_vocab, int) else 0
    suppress_ids = _extract_suppress_token_ids(model, org_vocab_size)
    if suppress_ids is None:
        return None, (
            f"{type(model).__name__}._suppress_token_ids contains invalid or "
            f"out-of-range token ids for vocab size {org_vocab_size}"
        )
    ok, verified_suppress = _verify_passthrough_compute_logits(
        model, module, org_vocab_size, suppress_ids
    )
    if not ok:
        return None, (
            f"{type(model).__name__}.compute_logits performs custom pre- or "
            "post-processing beyond "
            "logits_processor(lm_head, hidden_states, lm_head.bias)"
        )
    if verified_suppress and not isinstance(processor, LogitsProcessorWithLoRA):
        if processor.logits_as_input:
            return (
                None,
                "logits_as_input=True with suppress_tokens requires full logits",
            )
        if getattr(head.shard_indices, "num_added_elements", 0) > 0:
            return None, "lm_head with added vocabulary elements and suppress_tokens"
        if getattr(head, "parallel_group", None) is not None:
            return None, "lm_head with custom parallel_group and suppress_tokens"
        if not isinstance(
            getattr(head, "org_vocab_start_index", None), torch.Tensor
        ) or not isinstance(getattr(head, "num_org_vocab_padding", None), torch.Tensor):
            return None, "lm_head shard bounds are not registered as buffers"
    if verified_suppress:
        setattr(
            module,
            distributed_sampling_ops.SUPPRESS_TOKEN_IDS_ATTR,
            verified_suppress,
        )
    elif hasattr(module, distributed_sampling_ops.SUPPRESS_TOKEN_IDS_ATTR):
        delattr(module, distributed_sampling_ops.SUPPRESS_TOKEN_IDS_ATTR)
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


def top_tokens(owner: torch.nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """The greedy token of each row, ``[rows, 1]`` int64 like
    ``torch.argmax(logits, dim=-1, keepdim=True)``."""
    processor = cast(
        "LogitsProcessor | LogitsProcessorWithLoRA", owner.logits_processor
    )
    head = cast("VocabParallelEmbedding", owner.lm_head)
    bias = getattr(head, "bias", None)
    suppress_ids = distributed_sampling_ops.get_suppress_token_ids(owner)
    if isinstance(processor, LogitsProcessorWithLoRA):
        # The LoRA wrapper has no get_top_tokens, so the call would reach the
        # base layer and drop the lm_head LoRA delta. Take the argmax of the
        # wrapper's logits, which include the delta.
        logits = processor(head, hidden_states, bias)
        if suppress_ids:
            idx = torch.tensor(suppress_ids, dtype=torch.long, device=logits.device)
            logits = logits.index_fill(-1, idx, float("-inf"))
        return torch.argmax(logits, dim=-1, keepdim=True)
    if suppress_ids:
        return distributed_sampling_ops.greedy_tokens(owner, hidden_states)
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


def step_eligible(
    input_batch: InputBatch, requests: Mapping[str, CachedRequestState]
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
            logger.warning_once(
                "TPU_GREEDY_TOP_TOKENS: steps with a structured-output request "
                "gather the full logits"
            )
            return False
    return True
