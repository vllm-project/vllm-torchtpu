# SPDX-License-Identifier: Apache-2.0
"""Skips host copies of computed prompt tokens on decode ``InputBatch`` admission.

Upstream ``InputBatch.add_request`` copies all ``num_prompt_tokens`` elements of
``request.prompt_token_ids`` (a Python ``list[int]``) into the NumPy row
``token_ids_cpu[req_index, :num_prompt_tokens]`` and marks ``is_token_ids``. On
a disaggregated decode worker serving long contexts, converting every prompt
token from a Python ``int`` on the host delays device dispatch for the step
that admits the request; ``swap_states`` and ``condense`` also copy
``:num_tokens`` across ``token_ids_cpu`` and ``is_token_ids``.

When ``VLLM_TPU_DECODE_SKIP_PROMPT_COPY=1`` (default off), requests whose
already-computed KV prefix exceeds ``TAIL_KEEP_TOKENS`` and that carry no
sampling penalties, prompt logprobs, prompt embeddings, or host-context
speculative proposers skip copying ``[0, copy_start)`` into ``token_ids_cpu`` /
``is_token_ids``, populating only ``[copy_start, num_prompt_tokens)`` plus any
output tokens:

* ``num_prompt_tokens[req_index]`` and ``num_tokens_no_spec[req_index]`` keep
  their exact full-context values.
* ``batch_update_builder.added`` still receives the original
  ``request.prompt_token_ids`` list reference for logit processors.
* ``swap_states`` and ``condense`` move only the copied part
  ``[unmaterialized_prefix_len, active_token_count)`` of each slot.
* If a penalized request or a token-ID-reading logit processor later joins the
  batch and triggers ``_make_prompt_token_ids_cpu_tensor()``, the skipped
  prefixes of the active batch are filled in before the tensor is built.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.config.speculative import SpeculativeConfig
    from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

# Already-computed prompt positions still copied below
# ``request.num_computed_tokens``, as a margin: the forward reads token ids only
# from ``num_computed_tokens`` on, so the positions below this margin are never
# read on the decode path.
TAIL_KEEP_TOKENS = 64

logger = init_logger(__name__)

_STATE_ATTR = "_tpu_skip_prompt_copy_state"
_HOST_CONTEXT_SPEC_METHODS = frozenset({"ngram", "ngram_gpu", "suffix", "custom_class"})


def spec_method_eligible(speculative_config: SpeculativeConfig | None) -> bool:
    """Whether speculative decoding does not read computed ``token_ids_cpu`` rows."""
    if speculative_config is None:
        return True
    return speculative_config.method not in _HOST_CONTEXT_SPEC_METHODS


def recomputes_failed_kv_loads(kv_transfer_config: KVTransferConfig | None) -> bool:
    """Whether a failed KV load is recomputed from the request's token ids.

    The scheduler then lowers ``num_computed_tokens`` of a request that stays
    in the batch, and the forward reads the skipped prompt positions.
    """
    return (
        kv_transfer_config is not None
        and kv_transfer_config.kv_load_failure_policy == "recompute"
    )


def _request_has_penalties_or_prompt_readers(request: CachedRequestState) -> bool:
    sp = request.sampling_params
    if sp is None:
        return True
    if (
        sp.frequency_penalty != 0.0
        or sp.presence_penalty != 0.0
        or sp.repetition_penalty != 1.0
    ):
        return True
    return sp.prompt_logprobs is not None


@dataclass
class _LazyPromptCopyState:
    max_num_reqs: int
    unmaterialized_prefix_len: np.ndarray = field(init=False)
    lazy_prompt_token_ids: list[list[int] | None] = field(init=False)

    def __post_init__(self) -> None:
        self.unmaterialized_prefix_len = np.zeros(self.max_num_reqs, dtype=np.int32)
        self.lazy_prompt_token_ids = [None] * self.max_num_reqs

    def clear_row(self, req_index: int) -> None:
        if 0 <= req_index < self.max_num_reqs:
            self.unmaterialized_prefix_len[req_index] = 0
            self.lazy_prompt_token_ids[req_index] = None

    def clear_all(self) -> None:
        self.unmaterialized_prefix_len.fill(0)
        for i in range(self.max_num_reqs):
            self.lazy_prompt_token_ids[i] = None

    def materialize_row(self, input_batch: InputBatch, req_index: int) -> None:
        unmat = int(self.unmaterialized_prefix_len[req_index])
        if unmat <= 0:
            return
        prompt_ids = self.lazy_prompt_token_ids[req_index]
        assert prompt_ids is not None, (
            f"Missing lazy prompt_token_ids for unmaterialized slot {req_index}"
        )
        input_batch.token_ids_cpu[req_index, :unmat] = prompt_ids[:unmat]
        input_batch.is_token_ids[req_index, :unmat] = True
        self.unmaterialized_prefix_len[req_index] = 0
        self.lazy_prompt_token_ids[req_index] = None

    def materialize_all(self, input_batch: InputBatch) -> None:
        num_reqs = input_batch.num_reqs
        for req_index in range(num_reqs):
            if self.unmaterialized_prefix_len[req_index] > 0:
                self.materialize_row(input_batch, req_index)


def _predict_condense_moves(
    num_reqs: int, removed_desc: list[int]
) -> list[tuple[int, int]]:
    """Predict ``(src, dst)`` unidirectional moves performed by ``condense()``.

    Follows the move order of ``InputBatch.condense`` in
    ``vllm/v1/worker/gpu_input_batch.py`` (vLLM v0.29.0).
    """
    if not removed_desc or num_reqs == 0:
        return []
    removed_set = set(removed_desc)
    last_req_index = num_reqs + len(removed_desc) - 1
    moves: list[tuple[int, int]] = []
    for empty_index in reversed(removed_desc):
        while last_req_index in removed_set:
            last_req_index -= 1
        if empty_index >= last_req_index:
            break
        moves.append((last_req_index, empty_index))
        last_req_index -= 1
    return moves


def install_decode_skip_prompt_copy(
    input_batch: InputBatch,
    *,
    speculative_config: SpeculativeConfig | None = None,
    kv_transfer_config: KVTransferConfig | None = None,
) -> bool:
    """Install prompt-prefix copy skipping on ``input_batch`` when enabled.

    Returns ``True`` when the wrapper is active on ``input_batch``, ``False``
    when ``VLLM_TPU_DECODE_SKIP_PROMPT_COPY`` is off or the configuration
    requires full host prompt token copies.
    """
    if not envs.VLLM_TPU_DECODE_SKIP_PROMPT_COPY:
        return False
    if recomputes_failed_kv_loads(kv_transfer_config):
        logger.warning_once(
            "VLLM_TPU_DECODE_SKIP_PROMPT_COPY is ignored with "
            "kv_load_failure_policy='recompute': recomputing a failed KV load "
            "reads the prompt token ids the skip leaves uncopied"
        )
        return False
    if input_batch.is_pooling_model or not spec_method_eligible(speculative_config):
        return False
    if getattr(input_batch, _STATE_ATTR, None) is not None:
        return True

    state = _LazyPromptCopyState(max_num_reqs=input_batch.max_num_reqs)
    orig_add_request = input_batch.add_request
    orig_remove_request = input_batch.remove_request
    orig_swap_states = input_batch.swap_states
    orig_condense = input_batch.condense
    orig_get_active_token_count = input_batch._get_active_token_count
    orig_make_prompt_tensor = input_batch._make_prompt_token_ids_cpu_tensor

    def _can_skip_for_request(request: CachedRequestState) -> int:
        """Return ``copy_start > 0`` when skipping ``[0, copy_start)`` is safe."""
        prompt_ids = request.prompt_token_ids
        if (
            prompt_ids is None
            or request.prompt_embeds is not None
            or request.prompt_is_token_ids is not None
            or request.in_progress_prompt_logprobs_cpu is not None
        ):
            return 0
        if _request_has_penalties_or_prompt_readers(request):
            return 0
        num_reqs = input_batch.num_reqs
        if not input_batch.no_penalties or bool(
            input_batch.logits_processing_needs_token_ids[:num_reqs].any()
        ):
            return 0
        num_prompt = len(prompt_ids)
        num_computed = int(request.num_computed_tokens)
        if num_computed <= TAIL_KEEP_TOKENS or num_prompt <= TAIL_KEEP_TOKENS:
            return 0
        return max(0, min(num_prompt, num_computed - TAIL_KEEP_TOKENS))

    def guarded_add_request(request: CachedRequestState) -> int:
        copy_start = _can_skip_for_request(request)
        if copy_start <= 0:
            req_index = orig_add_request(request)
            state.clear_row(req_index)
            return req_index

        orig_prompt_ids = request.prompt_token_ids
        assert orig_prompt_ids is not None
        num_prompt_tokens = len(orig_prompt_ids)
        out_ids = request.output_token_ids
        saved_out = list(out_ids) if out_ids else None

        # Run upstream add_request with empty token slices so all metadata,
        # block tables, sampling parameters, generators, and LoRA mappings stay
        # identical without copying the computed prompt prefix into NumPy.
        request.prompt_token_ids = []
        if saved_out:
            out_ids.clear()
        try:
            req_index = orig_add_request(request)
        finally:
            request.prompt_token_ids = orig_prompt_ids
            if saved_out:
                out_ids.extend(saved_out)

        if request.sampling_params and input_batch.batch_update_builder.added:
            added_idx, sp_added, _, out_added = input_batch.batch_update_builder.added[
                -1
            ]
            if added_idx == req_index:
                input_batch.batch_update_builder.added[-1] = (
                    req_index,
                    sp_added,
                    orig_prompt_ids,
                    out_added,
                )

        end_idx = num_prompt_tokens + len(out_ids)
        input_batch.num_prompt_tokens[req_index] = num_prompt_tokens
        if copy_start < num_prompt_tokens:
            input_batch.token_ids_cpu[req_index, copy_start:num_prompt_tokens] = (
                orig_prompt_ids[copy_start:num_prompt_tokens]
            )
            input_batch.is_token_ids[req_index, copy_start:num_prompt_tokens] = True
        if out_ids:
            input_batch.token_ids_cpu[req_index, num_prompt_tokens:end_idx] = out_ids
            input_batch.is_token_ids[req_index, num_prompt_tokens:end_idx] = True
        input_batch.num_tokens_no_spec[req_index] = end_idx
        if input_batch.use_replayssm:
            input_batch.replayssm_decode_base[req_index] = end_idx

        state.unmaterialized_prefix_len[req_index] = copy_start
        state.lazy_prompt_token_ids[req_index] = orig_prompt_ids
        return req_index

    def guarded_remove_request(req_id: str) -> int | None:
        req_index = orig_remove_request(req_id)
        if req_index is not None:
            state.clear_row(req_index)
        return req_index

    def guarded_swap_states(i1: int, i2: int) -> None:
        u1 = int(state.unmaterialized_prefix_len[i1])
        u2 = int(state.unmaterialized_prefix_len[i2])
        if u1 == 0 and u2 == 0:
            orig_swap_states(i1, i2)
            return

        a1 = orig_get_active_token_count(i1)
        a2 = orig_get_active_token_count(i2)
        s1 = min(u1, a1)
        s2 = min(u2, a2)
        tok1 = input_batch.token_ids_cpu[i1, s1:a1].copy()
        is1 = input_batch.is_token_ids[i1, s1:a1].copy()
        tok2 = input_batch.token_ids_cpu[i2, s2:a2].copy()
        is2 = input_batch.is_token_ids[i2, s2:a2].copy()

        input_batch._get_active_token_count = lambda _idx: 0  # type: ignore[method-assign]
        try:
            orig_swap_states(i1, i2)
        finally:
            input_batch._get_active_token_count = orig_get_active_token_count  # type: ignore[method-assign]

        if s2 < a2:
            input_batch.token_ids_cpu[i1, s2:a2] = tok2
            input_batch.is_token_ids[i1, s2:a2] = is2
        if s1 < a1:
            input_batch.token_ids_cpu[i2, s1:a1] = tok1
            input_batch.is_token_ids[i2, s1:a1] = is1

        state.unmaterialized_prefix_len[i1], state.unmaterialized_prefix_len[i2] = (
            u2,
            u1,
        )
        state.lazy_prompt_token_ids[i1], state.lazy_prompt_token_ids[i2] = (
            state.lazy_prompt_token_ids[i2],
            state.lazy_prompt_token_ids[i1],
        )

    def guarded_condense() -> None:
        removed_desc = list(input_batch.batch_update_builder.removed)
        if not removed_desc:
            orig_condense()
            return
        num_reqs = input_batch.num_reqs
        if num_reqs == 0:
            orig_condense()
            state.clear_all()
            return

        moves = _predict_condense_moves(num_reqs, removed_desc)
        if not moves or all(
            state.unmaterialized_prefix_len[src] == 0 for src, _ in moves
        ):
            orig_condense()
            for src, dst in moves:
                state.clear_row(dst)
                state.clear_row(src)
            return

        saved: list[
            tuple[int, int, int, int, np.ndarray, np.ndarray, list[int] | None]
        ] = []
        for src, dst in moves:
            u_src = int(state.unmaterialized_prefix_len[src])
            a_src = orig_get_active_token_count(src)
            s_src = min(u_src, a_src)
            saved.append(
                (
                    src,
                    dst,
                    u_src,
                    a_src,
                    input_batch.token_ids_cpu[src, s_src:a_src].copy(),
                    input_batch.is_token_ids[src, s_src:a_src].copy(),
                    state.lazy_prompt_token_ids[src],
                )
            )

        input_batch._get_active_token_count = lambda _idx: 0  # type: ignore[method-assign]
        try:
            orig_condense()
        finally:
            input_batch._get_active_token_count = orig_get_active_token_count  # type: ignore[method-assign]

        for src, dst, u_src, a_src, tok_tail, is_tail, lazy_ids in saved:
            s_src = min(u_src, a_src)
            if s_src < a_src:
                input_batch.token_ids_cpu[dst, s_src:a_src] = tok_tail
                input_batch.is_token_ids[dst, s_src:a_src] = is_tail
            state.unmaterialized_prefix_len[dst] = u_src
            state.lazy_prompt_token_ids[dst] = lazy_ids
            state.clear_row(src)

    def guarded_make_prompt_token_ids_cpu_tensor() -> Any:
        state.materialize_all(input_batch)
        return orig_make_prompt_tensor()

    input_batch.add_request = guarded_add_request  # type: ignore[method-assign]
    input_batch.remove_request = guarded_remove_request  # type: ignore[method-assign]
    input_batch.swap_states = guarded_swap_states  # type: ignore[method-assign]
    input_batch.condense = guarded_condense  # type: ignore[method-assign]
    input_batch._make_prompt_token_ids_cpu_tensor = (  # type: ignore[method-assign]
        guarded_make_prompt_token_ids_cpu_tensor
    )
    setattr(input_batch, _STATE_ATTR, state)
    return True
