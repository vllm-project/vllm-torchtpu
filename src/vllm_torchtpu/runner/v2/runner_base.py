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
"""The base of ``TPUModelRunnerV2``: Model Runner V2 request bookkeeping on
host-side state.

``TPUV2RunnerBase`` subclasses vLLM's V2 ``GPUModelRunner``. Requests are
added, updated and removed by V2's own ``add_requests``, ``update_requests``
and ``finish_requests``, on ``TPURequestState``, ``TPUBlockTables`` and
``TPUSamplingState``. A request keeps one row for its lifetime; the batch of a
step comes from V2's ``gather_batch_req_state``. V1's ``_update_states``,
``InputBatch`` and ``CachedRequestState`` are not used.

The in-tree V1 ``GPUModelRunner`` copy stays a base class for the pieces not
ported yet: its constructor sets the shared config attributes and input
buffers, and it holds the multimodal helpers.

V2's request state is the GPU classes' (``vllm/v1/worker/gpu/``), not the
standalone CPU runner's (``vllm/v1/worker/cpu/``): V2's ``GPUModelRunner``
methods and the vLLM-Omni V2 runners read the GPU attribute layout
(``req_states.prefill_len.np``, ``total_len.gpu``, ...).
"""

import dataclasses

import numpy as np
import torch
from vllm.config import VllmConfig
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu.lora_utils import LoraState
from vllm.v1.worker.gpu.model_runner import GPUModelRunner as GPUModelRunnerV2

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.v2.batch_view import BatchView, RequestRecord
from vllm_torchtpu.runner.v2.block_tables import TPUBlockTables
from vllm_torchtpu.runner.v2.model_state import (
    NoDraftTokens,
    PromptLogprobRequests,
    TPUModelState,
)
from vllm_torchtpu.runner.v2.request_state import TPURequestState
from vllm_torchtpu.runner.v2.row_view import BatchRows
from vllm_torchtpu.runner.v2.sampling_state import TPUSamplingState
from vllm_torchtpu.runner.vllm_v1.worker.gpu_model_runner import (
    GPUModelRunner as GPUModelRunnerV1,
)

logger = init_logger(__name__)


def _unsupported_features(vllm_config: VllmConfig) -> list[str]:
    """The configured features the V2 TPU runner cannot run yet."""
    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config
    checks = {
        "speculative decoding": vllm_config.speculative_config is not None,
        "pooling models": model_config.runner_type == "pooling",
        "multimodal inputs": model_config.supports_multimodal_inputs,
        "prompt embeddings": model_config.enable_prompt_embeds,
        "LoRA": vllm_config.lora_config is not None,
        "pipeline parallelism": parallel_config.pipeline_parallel_size > 1,
        "data parallelism": parallel_config.data_parallel_size > 1,
        "prefill context parallelism": (
            parallel_config.prefill_context_parallel_size > 1
        ),
        "decode context parallelism": (
            parallel_config.decode_context_parallel_size > 1
        ),
        "KV transfer connectors": vllm_config.kv_transfer_config is not None,
    }
    return [feature for feature, configured in checks.items() if configured]


class TPUV2RunnerBase(GPUModelRunnerV2, GPUModelRunnerV1):
    """What ``TPUModelRunner``'s step code gets from its base, on V2 state.

    ``TPUModelRunner`` reaches its base class through ``super()`` in
    ``__init__`` and ``_update_states``; this class answers both with V2
    request state.

    V2's ``GPUModelRunner`` comes before the V1 copy in the bases, so a method
    both define resolves to V2. The V2 methods in use are the request
    bookkeeping (``finish_requests``, ``add_requests``, ``update_requests``,
    ``_remove_request``, ``gather_batch_req_state``) and the queries
    ``get_model``, ``get_supported_tasks``, ``reset_mm_cache``,
    ``reset_encoder_cache`` and ``release_late_interaction_query_cache``.
    V2's step methods (``prepare_inputs``, ``sample``, ...) need its
    device-side state and are not reachable: ``TPUModelRunner`` defines the
    step.
    """

    # V2 declares these with its device-side types.
    # pyrefly: ignore[bad-override-mutable-attribute]
    req_states: TPURequestState
    # pyrefly: ignore[bad-override-mutable-attribute]
    sampler: TPUSamplingState
    # pyrefly: ignore[bad-override-mutable-attribute]
    block_tables: TPUBlockTables
    # pyrefly: ignore[bad-override-mutable-attribute]
    model_state: TPUModelState
    # pyrefly: ignore[bad-override-mutable-attribute]
    requests: dict[str, RequestRecord]
    # pyrefly: ignore[bad-override-mutable-attribute]
    input_batch: BatchView
    # pyrefly: ignore[bad-override-mutable-attribute]
    prompt_logprobs_worker: PromptLogprobRequests
    # pyrefly: ignore[bad-override-mutable-attribute]
    draft_tokens_handler: NoDraftTokens
    # V1 keeps a dict of encoder outputs here, V2 an `EncoderCache`; this
    # runner has no multimodal inputs.
    # pyrefly: ignore[bad-override-mutable-attribute]
    encoder_cache: None
    # V2 and the V1 copy declare different types for it.
    # pyrefly: ignore[bad-override-mutable-attribute]
    kv_cache_dtype: torch.dtype

    # V2 exposes these two as properties of its EPLB controller, which this
    # runner does not build; the V1 constructor assigns them as attributes.
    eplb_state = None
    eep_eplb_suppressed = False

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        unsupported = _unsupported_features(vllm_config)
        if unsupported:
            raise NotImplementedError(
                "TPUModelRunnerV2 does not support: "
                f"{', '.join(unsupported)}. Use the default TPUWorker."
            )
        # Shared config attributes and input buffers. V2's own constructor
        # cannot run on TPU: it creates CUDA streams and Triton-backed state.
        GPUModelRunnerV1.__init__(self, vllm_config, device)
        # V2's `update_requests` copies prefix-cache blocks in the KV caches
        # and in these tensors; TPU has no ReplaySSM tensors.
        self.replayssm_block_copy_tensors: list[torch.Tensor] = []
        self._init_request_state()
        logger.info("TPUModelRunnerV2: request state on Model Runner V2 interfaces")

    def _init_request_state(self) -> None:
        """Build the V2 request state and the objects V2's bookkeeping calls."""
        vocab_size = self.model_config.get_vocab_size()
        self.req_states = TPURequestState(
            max_num_reqs=self.max_num_reqs,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=self.max_num_tokens,
            vocab_size=vocab_size,
        )
        self.sampler = TPUSamplingState(self.max_num_reqs, vocab_size)
        self.lora_state = LoraState(self.max_num_reqs)
        self.num_prompt_logprobs: dict[str, int] = {}
        self.prompt_logprobs_worker = PromptLogprobRequests(
            self.num_prompt_logprobs, self.req_states
        )
        self.draft_tokens_handler = NoDraftTokens()
        self.requests = {}
        self._batch_rows = BatchRows()
        # Sized again by `_reinitialize_block_tables` once the KV cache groups
        # are known.
        self._set_block_tables(
            TPUBlockTables([], [], self.max_num_reqs, [], self._batch_rows)
        )

        # The V2 request bookkeeping reads these; none applies to the
        # features this runner supports.
        self.encoder_cache = None
        self.pooling_runner = None
        self.speculator = None
        self.adaptive_verification = None
        self.pp_handler = None
        self.use_pp = False
        self.is_last_pp_rank = True
        # One new token per decode step: no speculative decoding.
        self.decode_query_len = 1

    def _set_block_tables(self, block_tables: TPUBlockTables) -> None:
        self.block_tables = block_tables
        self.input_batch = BatchView(
            self.req_states,
            self.sampler,
            block_tables,
            self._batch_rows,
            self.requests,
        )

    def _remove_request(self, req_id: str) -> bool:
        row = self.req_states.req_id_to_index.get(req_id)
        removed = super()._remove_request(req_id)
        self.requests.pop(req_id, None)
        if row is not None:
            self.sampler.remove_request(row)
        return removed

    def add_requests(self, scheduler_output: SchedulerOutput) -> None:
        super().add_requests(scheduler_output)
        for new_req_data in scheduler_output.scheduled_new_reqs:
            prompt_len = new_req_data.prompt_len
            # A request resumed after preemption is re-sent with its generated
            # tokens after the prompt. Copied: in-process engines share the
            # scheduler's list.
            self.requests[new_req_data.req_id] = RequestRecord(
                req_id=new_req_data.req_id,
                prompt_token_ids=new_req_data.prompt_token_ids,
                sampling_params=new_req_data.sampling_params,
                num_prompt_tokens=prompt_len,
                num_computed_tokens=new_req_data.num_computed_tokens,
                output_token_ids=list(new_req_data.prefill_token_ids[prompt_len:]),
            )

    def _update_request_records(self, scheduler_output: SchedulerOutput) -> None:
        """Bring the records of the running requests in line with the scheduler."""
        req_data = scheduler_output.scheduled_cached_reqs
        req_states = self.req_states
        for req_id, num_computed_tokens, num_output_tokens in zip(
            req_data.req_ids, req_data.num_computed_tokens, req_data.num_output_tokens
        ):
            record = self.requests[req_id]
            record.num_computed_tokens = num_computed_tokens
            if num_output_tokens < len(record.output_token_ids):
                # The scheduler discarded output tokens (a failed KV load).
                del record.output_token_ids[num_output_tokens:]
                row = req_states.req_id_to_index[req_id]
                req_states.total_len_np[row] = (
                    record.num_prompt_tokens + num_output_tokens
                )

    def _bind_batch(self, scheduler_output: SchedulerOutput) -> None:
        """Point ``input_batch`` at the requests scheduled in this step."""
        if not scheduler_output.num_scheduled_tokens:
            self.input_batch.bind([], np.empty(0, dtype=np.intp))
            return
        batch_state, _ = self.gather_batch_req_state(scheduler_output, dummy_run=False)
        assert batch_state is not None
        req_ids = batch_state.req_ids
        rows = batch_state.idx_mapping_np
        req_states = self.req_states

        # V1 ordered a batch as: decode, one-token prefill continuation,
        # longer prefill continuation, first prefill chunk. The TPU attention
        # metadata is validated with that order, so keep it until the step
        # code is ported; requests keep V2's order inside each region.
        num_computed = req_states.num_computed_tokens_np[rows]
        is_decode_sized = (
            batch_state.num_scheduled_tokens <= self.reorder_batch_threshold
        )
        is_prefilling = num_computed < req_states.prompt_len.np[rows]
        regions = np.where(
            num_computed == 0, 3, np.where(is_decode_sized, is_prefilling, 2)
        )
        if (regions[1:] < regions[:-1]).any():
            order = np.argsort(regions, kind="stable")
            req_ids = [req_ids[i] for i in order]
            rows = rows[order]

        # The step code writes a sampled token into a request's row only while
        # the request is in the batch, and into its record always. A request
        # that sat out a step takes its tokens from the record again.
        prev_batch = self.input_batch.req_id_to_index
        for req_id, row in zip(req_ids, rows.tolist()):
            if req_id in prev_batch:
                continue
            record = self.requests[req_id]
            start = record.num_prompt_tokens
            end = start + len(record.output_token_ids)
            req_states.all_token_ids_np[row, start:end] = record.output_token_ids
            req_states.total_len_np[row] = end

        self.input_batch.bind(req_ids, rows)

    def _update_states(self, scheduler_output: SchedulerOutput) -> None:
        if scheduler_output.new_block_ids_to_zero:
            # TPU needs no zeroing of new blocks; see
            # `TPUModelRunner._update_states`.
            scheduler_output = dataclasses.replace(
                scheduler_output, new_block_ids_to_zero=None
            )
        self.finish_requests(scheduler_output)
        self.add_requests(scheduler_output)
        self.update_requests(scheduler_output)
        self._update_request_records(scheduler_output)
        self._bind_batch(scheduler_output)
