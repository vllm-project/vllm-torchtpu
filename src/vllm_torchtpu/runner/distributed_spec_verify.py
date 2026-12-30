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
"""Runner-side precompile and dispatch for vocab-parallel speculative verify."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm_torchtpu.layers.adapter.sample import (
    distributed_sampling as distributed_sampling_ops,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import candidate_sampling, distributed_sampling
from vllm_torchtpu.runner.speculative_decoding_manager import SpecDecodeMetadata
from vllm_torchtpu.runner.utils import VOCAB_PARALLEL_SAMPLING_KEY
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
    from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import InputBatch

logger = init_logger(__name__)

# Speculative verify modes served by this module. TOPK_TOPP (1 <= top_k <= 100)
# verify chunks are served by runner/candidate_sampling.py instead.
VERIFY_MODES = (
    distributed_sampling_ops.DistributedSamplingMode.PURE_TEMP,
    distributed_sampling_ops.DistributedSamplingMode.SEARCH_TOPP,
    distributed_sampling_ops.DistributedSamplingMode.SEARCH_TOPK_TOPP,
)


def select_verify_chunk_mode(
    input_batch: InputBatch, start: int, end: int, vocab_size: int
) -> distributed_sampling_ops.DistributedSamplingMode | None:
    """Picks the sharded spec-verify mode for requests ``[start, end)``, or None."""
    mode = distributed_sampling.select_chunk_mode(input_batch, start, end, vocab_size)
    return mode if mode in VERIFY_MODES else None


def chunk_eligible(runner: TPUModelRunner) -> bool:
    """Whether verify chunks on ``runner`` can use vocab-parallel verification."""
    reason = candidate_sampling.verify_ineligible_reason(runner)
    if reason is not None:
        logger.info_once(
            "%s: speculative verify skips vocab-parallel verify: %s",
            VOCAB_PARALLEL_SAMPLING_KEY,
            reason,
        )
        return False
    return True


def precompile(runner: TPUModelRunner) -> None:
    """Warms distributed spec-verify graphs unrotated across TP ranks."""
    if (
        runner._distributed_sampling_owner is None
        or runner.speculative_config is None
        or runner._mtp_prefill_only
        or not chunk_eligible(runner)
    ):
        return
    hsize = runner.model_config.get_hidden_size()
    device = runner.device

    def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=device)

    # Keep the sweep unrotated: verify_distributed_spec executes TP collectives,
    # so every TP rank must warm each bucket in identical order.
    with runner._precompile_timed("distributed_spec_verify"):
        for num_tokens, num_reqs in runner._spec_verify_warm_pairs():
            target_logits_indices = zeros((num_tokens,), torch.int32)
            md = SpecDecodeMetadata(
                draft_token_ids=zeros((num_tokens,), torch.int32),
                draft_lengths=zeros((num_reqs,), torch.int32),
                draft_lengths_cpu=np.zeros(num_reqs, dtype=np.int32),
                target_logits_indices=target_logits_indices,
                bonus_logits_indices=zeros((num_reqs,), torch.int32),
                final_logits_indices=target_logits_indices,
                segment_ids=zeros((num_tokens,), torch.int64),
                group_indices=zeros((num_tokens,), torch.int32),
            )
            dummy_hidden = zeros((num_tokens, hsize), runner._hidden_states_dtype)
            for verify_mode in VERIFY_MODES:
                out = sample_spec_verify(
                    runner,
                    dummy_hidden,
                    md,
                    verify_mode,
                    0,
                    0,
                    runner._get_sampling_generator(),
                )
                synchronize_tensors(out)


def sample_spec_verify(
    runner: TPUModelRunner,
    sample_hidden_states: torch.Tensor,
    md: SpecDecodeMetadata,
    mode: distributed_sampling_ops.DistributedSamplingMode,
    cur_start_idx: int,
    cur_end_idx: int,
    sampling_generator: torch.Generator | None,
) -> torch.Tensor:
    """Runs vocab-parallel speculative verification for one padded verify chunk."""
    assert runner._distributed_sampling_owner is not None
    assert runner.rejection_sampler is not None
    assert runner.speculative_config is not None
    assert md.draft_token_ids is not None
    assert mode in VERIFY_MODES, f"unexpected spec verify mode {mode}"
    if cur_end_idx > cur_start_idx and runner.input_batch.req_ids:
        distributed_sampling.log_step_path(mode, runner.input_batch.req_ids)
    temperatures, top_k, top_p = runner._build_padded_sampling_params(
        cur_start_idx,
        cur_end_idx,
        md.bonus_logits_indices,
        temp_dtype=torch.float32,
    )
    tp_size, shard_vocab = distributed_sampling.head_tp_and_shard_vocab(
        runner._distributed_sampling_owner
    )
    device = sample_hidden_states.device
    accept_u = torch.rand(
        md.draft_token_ids.shape,
        dtype=torch.float32,
        device=device,
        generator=sampling_generator,
    )
    sample_width = distributed_sampling_ops.rng_width(mode, tp_size, shard_vocab)
    sample_u = torch.rand(
        (md.bonus_logits_indices.shape[0], sample_width),
        dtype=torch.float32,
        device=device,
        generator=sampling_generator,
    )
    return runner.verify_distributed_spec(
        sample_hidden_states,
        md.draft_token_ids,
        md.draft_lengths,
        md.target_logits_indices,
        md.bonus_logits_indices,
        md.segment_ids,
        md.group_indices,
        runner.speculative_config.num_speculative_tokens,
        temperatures,
        top_k,
        top_p,
        accept_u,
        sample_u,
        mode=mode,
        synthetic_conditional_rates=(
            runner.rejection_sampler.synthetic_conditional_rates
        ),
        synthetic_mode=runner.rejection_sampler.synthetic_mode,
    )
