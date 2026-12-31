# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""The TPU runner's sampler and logprobs math as plain functions.

`TPUModelRunner.sample_from_logits` and its logprobs gathers
delegate here, so another compiled program can trace the same math
without a runner.
"""

import torch
from vllm.v1.outputs import LogprobsTensors

from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    SAMPLING_EPS,
    apply_top_k_top_p,
    gumbel_noise_from_uniform,
)


def apply_temperature(logits: torch.Tensor, temperatures: torch.Tensor) -> torch.Tensor:
    safe_temperatures = torch.where(temperatures == 0.0, 1.0, temperatures)
    # Divide in float32 and round once to the logits dtype. Compiled TPU
    # programs do not all round a bfloat16 division the same way, and at a
    # top-k cut one bfloat16 ulp decides whether two logits tie.
    quotient = logits.to(torch.float32) / safe_temperatures.to(torch.float32)
    return quotient.to(logits.dtype)


def sample_from_logits_impl(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    u: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    *,
    all_greedy: bool,
    topk_candidates: int,
    apply_topk_topp: bool,
) -> torch.Tensor:
    """One token id per row of `logits` [rows, vocab], as int64 [rows, 1].

    A row with temperature <= SAMPLING_EPS takes the argmax; the others take
    the Gumbel-max sample of the (top-k / top-p masked) tempered logits, with
    `u` the uniforms, one per logit.
    """
    if all_greedy:
        return torch.argmax(logits, dim=-1, keepdim=True)
    is_greedy = temperatures <= SAMPLING_EPS
    scaled_logits = apply_temperature(logits, temperatures)
    if apply_topk_topp:
        masked_logits = apply_top_k_top_p(scaled_logits, top_k, top_p, topk_candidates)
    else:
        # No request sets top-k/top-p: skip the two vocabulary searches
        # (separate graph, warmed in the precompile).
        masked_logits = scaled_logits
    noisy_logits = masked_logits + gumbel_noise_from_uniform(u)
    final_logits = torch.where(is_greedy, logits, noisy_logits)
    return torch.argmax(final_logits, dim=-1, keepdim=True)


def gather_logprobs_impl(
    logits: torch.Tensor,
    sampled_tokens: torch.Tensor,
    *,
    max_logprobs: int = 0,
    include_topk: bool = True,
    target_token_ids: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    use_custom: torch.Tensor | None = None,
) -> LogprobsTensors:
    """Gather exact FP32 logprobs for sampled tokens plus top-k and/or custom IDs.

    Shared implementation behind `TPUModelRunner.gather_logprobs`,
    `gather_logprobs_for_token_ids`, `gather_logprobs_with_token_ids`, and
    `gather_sampled_token_logprobs`.
    `include_topk`, `max_logprobs`, and the presence of `target_token_ids` are
    static compile-time switches inside each `@torch.compile(fullgraph=True)`
    wrapper. Accepts flat 1D (`stage_chunk_inputs`) or 2D custom-ID inputs and
    reshapes inside XLA.
    """
    num_rows = logits.shape[0]
    token_ids = sampled_tokens.reshape(num_rows, 1).to(torch.int64)
    token_logits = logits.gather(-1, token_ids)
    token_ranks = (logits >= token_logits).sum(dim=-1, dtype=torch.int32)
    # Normalize in FP32: a BF16 logsumexp/subtraction can round the selected
    # token's logprob to 0.0 and make the top-k probabilities sum to > 1.
    # Only the [N, 1] normalizer is materialized in FP32; the upcast feeds
    # straight into the reduction and the FP32 subtraction is done on the
    # gathered [N, k] values rather than on a full-vocab log_softmax.
    log_normalizers = torch.logsumexp(logits.to(torch.float32), dim=-1, keepdim=True)

    if target_token_ids is None:
        token_logprobs = token_logits.to(torch.float32) - log_normalizers
        if include_topk and max_logprobs > 0:
            topk_logits, topk_indices = torch.topk(logits, max_logprobs, dim=-1)
            topk_logprobs = topk_logits.to(torch.float32) - log_normalizers
            all_ids = torch.cat((token_ids, topk_indices), dim=1)
            all_logprobs = torch.cat((token_logprobs, topk_logprobs), dim=1)
        else:
            all_ids = token_ids
            all_logprobs = token_logprobs
    else:
        assert valid_mask is not None
        custom_ids = target_token_ids.reshape(num_rows, -1).to(torch.int64)
        valid_mask_2d = valid_mask.reshape(num_rows, -1)
        width = custom_ids.shape[1]
        if include_topk and max_logprobs > 0:
            assert use_custom is not None
            use_custom_2d = use_custom.reshape(num_rows, 1)
            _, topk_indices = torch.topk(logits, min(max_logprobs, width), dim=-1)
            if topk_indices.shape[1] < width:
                pad = torch.zeros(
                    (num_rows, width - topk_indices.shape[1]),
                    dtype=topk_indices.dtype,
                    device=logits.device,
                )
                topk_indices = torch.cat((topk_indices, pad), dim=1)
            col_ids = torch.where(use_custom_2d, custom_ids, topk_indices)
        else:
            col_ids = custom_ids

        all_ids = torch.cat((token_ids, col_ids), dim=1)
        all_logits = logits.gather(-1, all_ids)
        all_logprobs = all_logits.to(torch.float32) - log_normalizers
        all_logprobs = torch.where(
            valid_mask_2d, all_logprobs, torch.full_like(all_logprobs, float("-inf"))
        )

    return LogprobsTensors(
        logprob_token_ids=all_ids.to(torch.int32),
        logprobs=all_logprobs,
        selected_token_ranks=token_ranks,
    )
