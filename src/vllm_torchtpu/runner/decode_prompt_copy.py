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
"""Skip historical prompt-token copies in decode ``InputBatch`` operations.

Upstream ``InputBatch.add_request`` copies all ``num_prompt_tokens`` elements of
``request.prompt_token_ids`` (a Python ``list[int]``) into the NumPy row
``token_ids_cpu[req_index, :num_prompt_tokens]`` and marks ``is_token_ids``. On
a disaggregated decode worker serving 150K-520K token contexts, unboxing half a
million Python ``int`` objects on the host takes ~6-17 ms and stalls device
dispatch; ``swap_states`` and ``condense`` also copy ``:num_tokens`` across
``token_ids_cpu`` and ``is_token_ids``.

When ``VLLM_TPU_DECODE_SKIP_PROMPT_COPY=1`` (default off), requests whose
already-computed KV prefix exceeds ``TAIL_KEEP_TOKENS`` and that carry no
sampling penalties, prompt logprobs, prompt embeddings, or host-context
speculative proposers skip copying ``[0, copy_start)`` into ``token_ids_cpu`` /
``is_token_ids``, populating only the ``[copy_start, num_prompt_tokens)`` tail
plus any output tokens:

* ``num_prompt_tokens[req_index]`` and ``num_tokens_no_spec[req_index]`` keep
  their exact full-context values.
* ``batch_update_builder.added`` still receives the original
  ``request.prompt_token_ids`` list reference for logit processors.
* ``swap_states`` and ``condense`` move only the materialized suffix
  ``[unmaterialized_prefix_len, active_token_count)`` of each slot.
* If a penalized request or a token-ID-reading logit processor later joins the
  batch and triggers ``_make_prompt_token_ids_cpu_tensor()``, any unmaterialized
  prefix in the active batch is populated lazily before building the tensor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config.speculative import SpeculativeConfig
    from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

logger = init_logger(__name__)

# Number of already-computed trailing prompt positions still written ahead of
# ``request.num_computed_tokens`` so boundary lookups around the last prompt
# token always see populated entries without touching the historical prefix.
TAIL_KEEP_TOKENS = 64

_STATE_ATTR = "_tpu_skip_prompt_copy_state"
_HOST_CONTEXT_SPEC_METHODS = frozenset({"ngram", "ngram_gpu", "suffix", "custom_class"})


def spec_method_eligible(speculative_config: SpeculativeConfig | None) -> bool:
    """Whether speculative decoding does not scan historical ``token_ids_cpu``."""
    if speculative_config is None:
        return True
    if speculative_config.method in _HOST_CONTEXT_SPEC_METHODS:
        return False
    return not bool(speculative_config.use_ngram_gpu())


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
        # Scan all tracked slots (not just :num_reqs) so active requests sitting
        # above num_reqs between remove_request() and condense() are covered.
        for req_index in np.flatnonzero(self.unmaterialized_prefix_len > 0):
            self.materialize_row(input_batch, int(req_index))

    def materialize_rolled_back_prefixes(self, input_batch: InputBatch) -> None:
        """Materialize uncopied prompt slices exposed by computed-token rollback.

        State updates such as sync KV-load failure recompute
        (``kv_load_failure_policy="recompute"``) can lower
        ``num_computed_tokens_cpu[i]`` in place without calling
        ``add_request()``. Whenever a slot's computed prefix drops below
        ``unmaterialized_prefix_len[i]``, populate ``[nc, unmat)`` from
        ``lazy_prompt_token_ids`` before the next forward step reads
        ``token_ids_cpu``.
        """
        unmat_indices = np.flatnonzero(self.unmaterialized_prefix_len > 0)
        if unmat_indices.size == 0:
            return
        num_computed_cpu = getattr(input_batch, "num_computed_tokens_cpu", None)
        if num_computed_cpu is None:
            return
        max_pos = input_batch.token_ids_cpu.shape[1]
        for req_index in unmat_indices:
            i = int(req_index)
            if i >= len(num_computed_cpu):
                continue
            unmat = int(self.unmaterialized_prefix_len[i])
            nc = max(0, int(num_computed_cpu[i]))
            if nc >= unmat:
                continue
            prompt_ids = self.lazy_prompt_token_ids[i]
            if prompt_ids is None:
                logger.warning_once(
                    "Missing lazy prompt_token_ids while materializing "
                    "rolled-back prefix for slot %d (nc=%d, unmat=%d).",
                    i,
                    nc,
                    unmat,
                )
                continue
            end = min(unmat, len(prompt_ids), max_pos)
            if nc < end:
                input_batch.token_ids_cpu[i, nc:end] = prompt_ids[nc:end]
                input_batch.is_token_ids[i, nc:end] = True
            self.unmaterialized_prefix_len[i] = nc
            if nc == 0:
                self.lazy_prompt_token_ids[i] = None


def materialize_rolled_back_prefixes(input_batch: InputBatch) -> None:
    """Materialize any uncopied prompt prefix exposed by a computed-token rollback."""
    state: _LazyPromptCopyState | None = getattr(input_batch, _STATE_ATTR, None)
    if state is not None:
        state.materialize_rolled_back_prefixes(input_batch)


def _predict_condense_moves(
    num_reqs: int, removed_desc: list[int]
) -> list[tuple[int, int]]:
    """Predict ``(src, dst)`` unidirectional moves performed by ``condense()``."""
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
) -> bool:
    """Install historical prompt-prefix copy skipping on ``input_batch``.

    Returns ``True`` when the wrapper is active on ``input_batch``, ``False``
    when ``VLLM_TPU_DECODE_SKIP_PROMPT_COPY`` is off or the model configuration
    requires full host prompt token copies.
    """
    if not envs.VLLM_TPU_DECODE_SKIP_PROMPT_COPY:
        return False
    if input_batch.is_pooling_model:
        logger.warning_once(
            "VLLM_TPU_DECODE_SKIP_PROMPT_COPY=1 has no effect on pooling models."
        )
        return False
    if not spec_method_eligible(speculative_config):
        assert speculative_config is not None
        logger.warning_once(
            "VLLM_TPU_DECODE_SKIP_PROMPT_COPY=1 disabled for host-context "
            "speculative decoding (method=%r, use_ngram_gpu=%s).",
            speculative_config.method,
            bool(speculative_config.use_ngram_gpu()),
        )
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
        if not envs.VLLM_TPU_DECODE_SKIP_PROMPT_COPY:
            return 0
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
        if not input_batch.no_penalties or any(
            input_batch.logits_processing_needs_token_ids[idx]
            for idx in input_batch.req_id_to_index.values()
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
        # identical without unboxing the historical prompt prefix into NumPy.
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
