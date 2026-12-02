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

import torch

from vllm_torchtpu.layers.adapter.sample import (
    distributed_sampling as distributed_sampling_ops,
)
from vllm_torchtpu.runner import distributed_sampling
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm_torchtpu.runner.speculative_decoding_manager import SpecDecodeMetadata
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def resolve_spec_verify_mode(
    mode: distributed_sampling_ops.DistributedSamplingMode,
) -> distributed_sampling_ops.DistributedSamplingMode:
    """Maps a chunk sampling mode to one of ``SPEC_VERIFY_MODES``."""
    if mode is distributed_sampling_ops.DistributedSamplingMode.MIXED:
        return distributed_sampling_ops.DistributedSamplingMode.TOPP_GENERAL
    if mode not in distributed_sampling_ops.SPEC_VERIFY_MODES:
        raise ValueError(f"Unsupported distributed spec-verify mode: {mode!r}")
    return mode


def max_verify_logits_len(
    num_tokens_paddings: list[int],
    max_num_reqs: int,
    max_draft_tokens: int,
) -> int:
    """Rounded-up token padding bucket covering ``max_num_reqs * (K + 1)``."""
    # Avoid import cycle with tpu_runner.
    from vllm_torchtpu.runner.tpu_runner import _get_padded_token_len

    return _get_padded_token_len(
        num_tokens_paddings,
        min(max_num_reqs * (max_draft_tokens + 1), num_tokens_paddings[-1]),
    )


def spec_verify_bucket_pairs(runner: TPUModelRunner) -> list[tuple[int, int]]:
    """Reachable ``(padded_logits_length, padded_num_reqs)`` verify pairs."""
    assert runner.speculative_config is not None
    max_logits_len = max_verify_logits_len(
        runner.num_tokens_paddings,
        runner.max_num_reqs,
        runner.speculative_config.num_speculative_tokens,
    )
    pairs: list[tuple[int, int]] = []
    for num_tokens in runner.num_tokens_paddings:
        if num_tokens > max_logits_len:
            break
        for num_reqs in runner.num_reqs_paddings:
            if not runner._spec_verify_bucket_reachable(num_tokens, num_reqs):
                continue
            pairs.append((num_tokens, num_reqs))
            if num_reqs >= min(num_tokens, runner.max_num_reqs):
                break
    return pairs


def precompile_select_verify_hidden_states(
    runner: TPUModelRunner,
    dummy_hidden: torch.Tensor,
    num_tokens: int,
    seen_lens: set[int],
) -> None:
    """Warms ``select_sample_hidden_states`` at spec-verify index lengths."""
    if runner.speculative_config is None or runner._mtp_prefill_only:
        return
    max_verify_len = max_verify_logits_len(
        runner.num_tokens_paddings,
        runner.max_num_reqs,
        runner.speculative_config.num_speculative_tokens,
    )
    verify_cap = min(max_verify_len, num_tokens)
    for verify_len in runner.num_tokens_paddings:
        if verify_len > verify_cap:
            break
        if verify_len in seen_lens:
            continue
        indices = torch.zeros(verify_len, dtype=torch.int32, device=runner.device)
        out = runner.select_sample_hidden_states(dummy_hidden, indices)
        synchronize_tensors(out)


def precompile(runner: TPUModelRunner) -> None:
    """Warms distributed spec-verify graphs unrotated across TP ranks."""
    if (
        runner._distributed_sampling_owner is None
        or runner.speculative_config is None
        or runner._mtp_prefill_only
    ):
        return
    assert runner.rejection_sampler is not None
    max_draft_tokens = runner.speculative_config.num_speculative_tokens
    pairs = spec_verify_bucket_pairs(runner)

    hsize = runner.model_config.get_hidden_size()
    tp_size, shard_vocab = distributed_sampling.head_tp_and_shard_vocab(
        runner._distributed_sampling_owner
    )
    mode_widths = tuple(
        (m, distributed_sampling_ops.rng_width(m, tp_size, shard_vocab))
        for m in distributed_sampling_ops.SPEC_VERIFY_MODES
    )
    device = runner.device
    synth_rates = runner.rejection_sampler.synthetic_conditional_rates
    synth_mode = runner.rejection_sampler.synthetic_mode

    # Keep the sweep unrotated: verify_distributed_spec executes TP collectives,
    # so every TP rank must warm each bucket in identical order.
    with runner._precompile_timed("distributed_spec_verify"):
        token_inputs: tuple[torch.Tensor, ...] = ()
        for num_tokens, num_reqs in pairs:
            if not token_inputs or token_inputs[0].shape[0] != num_tokens:
                token_inputs = (
                    torch.zeros(
                        (num_tokens, hsize),
                        dtype=runner._hidden_states_dtype,
                        device=device,
                    ),
                    torch.zeros(num_tokens, dtype=torch.int32, device=device),
                    torch.zeros(num_tokens, dtype=torch.int32, device=device),
                    torch.zeros(num_tokens, dtype=torch.int64, device=device),
                    torch.zeros(num_tokens, dtype=torch.int32, device=device),
                    torch.rand(num_tokens, dtype=torch.float32, device=device),
                )
            dummy_hidden, draft_ids, target_idx, seg_ids, grp_idx, accept_u = (
                token_inputs
            )
            draft_lens = torch.zeros(num_reqs, dtype=torch.int32, device=device)
            bonus_idx = torch.zeros(num_reqs, dtype=torch.int32, device=device)
            temps = torch.ones((num_reqs, 1), dtype=torch.float32, device=device)
            top_k = torch.full((num_reqs, 1), 64, dtype=torch.int32, device=device)
            top_p = torch.full((num_reqs, 1), 0.95, dtype=torch.float32, device=device)
            for verify_mode, u_width in mode_widths:
                sample_u = torch.rand(
                    (num_reqs, u_width), dtype=torch.float32, device=device
                )
                out = runner.verify_distributed_spec(
                    dummy_hidden,
                    draft_ids,
                    draft_lens,
                    target_idx,
                    bonus_idx,
                    seg_ids,
                    grp_idx,
                    max_draft_tokens,
                    temps,
                    top_k,
                    top_p,
                    accept_u,
                    sample_u,
                    mode=verify_mode,
                    synthetic_conditional_rates=synth_rates,
                    synthetic_mode=synth_mode,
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
    verify_mode = resolve_spec_verify_mode(mode)
    device = sample_hidden_states.device
    accept_u = torch.rand(
        md.draft_token_ids.shape,
        dtype=torch.float32,
        device=device,
        generator=sampling_generator,
    )
    sample_width = distributed_sampling_ops.rng_width(verify_mode, tp_size, shard_vocab)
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
        mode=verify_mode,
        synthetic_conditional_rates=(
            runner.rejection_sampler.synthetic_conditional_rates
        ),
        synthetic_mode=runner.rejection_sampler.synthetic_mode,
    )
