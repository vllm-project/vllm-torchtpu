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
"""Runner helpers for EP-sharded non-greedy candidate sampling.

Keeps per-step eligibility checks, per-row sampling parameter builders, neutral
idle-rank tensors, and compiled draft-row scattering out of ``tpu_runner.py``
(mirroring ``runner/greedy_top_tokens.py``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm_torchtpu.compilation.helper_cache import helper_compile
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import PLACEHOLDER_TOKEN_ID
from vllm_torchtpu.runner import token_id_logprobs

if TYPE_CHECKING:
    from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import (
        CachedRequestState,
        InputBatch,
    )


def step_eligible(
    input_batch: InputBatch,
    requests: Mapping[str, CachedRequestState],
    *,
    has_owner: bool,
    has_min_tokens_or_rep_pen: bool,
    thinking_budget_active: bool,
    has_custom_verify_hooks: bool,
) -> bool:
    """Whether this DP rank can run EP-sharded exact non-greedy sampling.

    Any feature that needs full-vocab logits before picking a token (logprobs,
    token-id logprobs, min_tokens, repetition penalty, thinking budget,
    structured outputs, or custom model verify hooks) forces the entire EP
    group to fall back to ``compute_selected_logits`` via
    ``_dp_coordinated_step``.
    """
    if not has_owner:
        return False
    if input_batch.max_num_logprobs is not None or token_id_logprobs.has_active(
        input_batch.logprob_token_ids
    ):
        return False
    if has_min_tokens_or_rep_pen or thinking_budget_active or has_custom_verify_hooks:
        return False
    for req_id in input_batch.req_ids:
        if req_id is None:
            continue
        params = requests[req_id].sampling_params
        if params is not None and params.structured_outputs is not None:
            return False
    return True


def build_plain_row_sampling_params(
    input_batch: InputBatch,
    cur_start_idx: int,
    cur_end_idx: int,
    vocab_size: int,
    target_rows: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-row ``(temps, top_k, top_p)`` of shape ``[target_rows]`` with
    neutral greedy padding ``(0.0, 0, 1.0)`` past active requests."""
    num_active = cur_end_idx - cur_start_idx
    temps_cpu = torch.zeros(target_rows, dtype=torch.float32)
    top_k_cpu = torch.zeros(target_rows, dtype=torch.int32)
    top_p_cpu = torch.ones(target_rows, dtype=torch.float32)
    if num_active > 0:
        temps_cpu[:num_active].copy_(
            input_batch.temperature_cpu_tensor[cur_start_idx:cur_end_idx]
        )
        active_k = input_batch.top_k_cpu_tensor[cur_start_idx:cur_end_idx]
        top_k_cpu[:num_active].copy_(
            torch.where(
                active_k >= vocab_size,
                torch.zeros_like(active_k),
                active_k,
            )
        )
        top_p_cpu[:num_active].copy_(
            input_batch.top_p_cpu_tensor[cur_start_idx:cur_end_idx]
        )
    return (
        temps_cpu.to(device, non_blocking=True),
        top_k_cpu.to(device, non_blocking=True),
        top_p_cpu.to(device, non_blocking=True),
    )


def build_spec_row_sampling_params(
    input_batch: InputBatch,
    cur_start_idx: int,
    cur_end_idx: int,
    draft_lengths_cpu: np.ndarray,
    vocab_size: int,
    target_rows: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-logits-row ``(temps, top_k, top_p)`` of shape ``[target_rows]`` for
    a spec-verify chunk, repeating each request's params across its
    ``draft_length + 1`` rows and padding the tail with greedy neutral
    ``(0.0, 0, 1.0)``."""
    num_active = cur_end_idx - cur_start_idx
    temps_cpu = torch.zeros(target_rows, dtype=torch.float32)
    top_k_cpu = torch.zeros(target_rows, dtype=torch.int32)
    top_p_cpu = torch.ones(target_rows, dtype=torch.float32)
    if num_active > 0:
        counts = draft_lengths_cpu[:num_active] + 1
        total_active = int(counts.sum())
        if total_active > 0:
            req_temps = input_batch.temperature_cpu[cur_start_idx:cur_end_idx]
            req_k = input_batch.top_k_cpu[cur_start_idx:cur_end_idx]
            req_k = np.where(req_k >= vocab_size, 0, req_k)
            req_p = input_batch.top_p_cpu[cur_start_idx:cur_end_idx]
            temps_cpu[:total_active].copy_(
                torch.from_numpy(np.repeat(req_temps, counts))
            )
            top_k_cpu[:total_active].copy_(
                torch.from_numpy(np.repeat(req_k, counts).astype(np.int32))
            )
            top_p_cpu[:total_active].copy_(torch.from_numpy(np.repeat(req_p, counts)))
    return (
        temps_cpu.to(device, non_blocking=True),
        top_k_cpu.to(device, non_blocking=True),
        top_p_cpu.to(device, non_blocking=True),
    )


def idle_sample_tensors(
    cache: dict[int, tuple[torch.Tensor, ...]],
    rows: int,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    """Cached neutral greedy inputs ``(temps, top_k, top_p, row_drafts, seed)``
    so idle DP ranks join EP candidate sampling collectives without triggering
    a fallback."""
    cached = cache.get(rows)
    if cached is None:
        cached = (
            torch.zeros(rows, dtype=torch.float32).to(device),
            torch.zeros(rows, dtype=torch.int32).to(device),
            torch.ones(rows, dtype=torch.float32).to(device),
            torch.full((rows,), PLACEHOLDER_TOKEN_ID, dtype=torch.int32).to(device),
            torch.zeros(2, dtype=torch.float32).to(device),
        )
        cache[rows] = cached
    return cached


def precompile_row_sizes(
    num_tokens: int,
    max_num_reqs: int,
    num_reqs_paddings: Sequence[int],
    spec_logits_sizes: Sequence[int],
) -> list[int]:
    """All ``num_rows`` buckets reachable for a ``num_tokens`` forward bucket."""
    cap = min(num_tokens, max_num_reqs)
    req_sizes = [r for r in num_reqs_paddings if r <= cap]
    if not req_sizes or req_sizes[-1] < cap:
        for r in num_reqs_paddings:
            if r >= cap:
                if r not in req_sizes:
                    req_sizes.append(r)
                break
    return sorted(set(req_sizes) | {s for s in spec_logits_sizes if s <= num_tokens})


@helper_compile("scatter_row_draft_ids")
def scatter_row_draft_ids(
    draft_token_ids: torch.Tensor,
    target_logits_indices: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
) -> torch.Tensor:
    """Maps declared draft slots to their verify logits rows; bonus and
    padding rows hold ``PLACEHOLDER_TOKEN_ID`` (-1)."""
    num_rows = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    device = draft_token_ids.device
    batch_indices = torch.arange(batch_size, device=device).unsqueeze(1)
    match_mask = segment_ids.unsqueeze(0) == batch_indices
    draft_limits = num_draft_tokens.to(group_indices.dtype).unsqueeze(1)
    valid_slot_mask = torch.any(
        match_mask & (group_indices.unsqueeze(0) < draft_limits), dim=0
    )
    row_drafts = torch.full(
        (num_rows + 1,), PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=device
    )
    target_idx = target_logits_indices.to(torch.int64)
    scatter_rows = torch.where(
        valid_slot_mask,
        target_idx,
        torch.full_like(target_idx, num_rows),
    )
    row_drafts[scatter_rows] = draft_token_ids.to(torch.int32)
    return row_drafts[:num_rows]
