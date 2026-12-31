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
"""Helpers for per-request explicit `SamplingParams.logprob_token_ids` on TPU."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from vllm.sampling_params import MAX_LOGPROB_TOKEN_IDS
from vllm.v1.outputs import LogprobsTensors

from vllm_torchtpu.layers.core.attention_metadata import (
    stage_h2d_upload,
    zeros_h2d_source,
)
from vllm_torchtpu.utils import synchronize_tensors

# Covers common label-scoring sets (<= 32 IDs) and default max_logprobs=20 in
# one compact bucket before stepping up to MAX_LOGPROB_TOKEN_IDS (128).
DEFAULT_TOKEN_ID_LOGPROB_BUCKET = 32


@dataclass(frozen=True)
class StepPlan:
    """Per-step dispatch plan for `logprob_token_ids` logprob gathering."""

    width: int = 0
    include_topk: bool = False
    max_cols: int | None = None


def has_active(logprob_token_ids: Mapping[str, Sequence[int]]) -> bool:
    """Return whether any request specifies a non-empty `logprob_token_ids` list."""
    return any(logprob_token_ids.values())


def step_reports_logprobs(
    input_batch: Any,
    *,
    allow_sampled_raw: bool = False,
    logprobs_mode: str = "raw_logprobs",
) -> bool:
    """Return whether any request in the batch requests logprobs."""
    if has_active(input_batch.logprob_token_ids):
        return True
    max_num = input_batch.max_num_logprobs
    if max_num is None:
        return False
    return not (allow_sampled_raw and max_num == 0 and logprobs_mode == "raw_logprobs")


def static_widths(max_logprobs: int) -> tuple[int, ...]:
    """Return the deduplicated static column widths compiled for `logprob_token_ids`.

    Covers at most two widths (`max(max_logprobs, 32)` and
    `max(MAX_LOGPROB_TOKEN_IDS, max_logprobs)`) so XLA does not recompile per
    label-set length.
    """
    small = max(max_logprobs, DEFAULT_TOKEN_ID_LOGPROB_BUCKET)
    large = max(MAX_LOGPROB_TOKEN_IDS, max_logprobs)
    return (small,) if small == large else (small, large)


def _plain_step_plan(input_batch: Any) -> StepPlan:
    max_num = input_batch.max_num_logprobs
    if max_num is None or max_num < 0:
        return StepPlan()
    return StepPlan(max_cols=1 + max_num)


def plan_step(
    input_batch: Any,
    max_logprobs: int,
    bucket_fn: Callable[[list[int], int], int],
) -> StepPlan:
    """Compute compiled width, top-k switch, and host column cap for one step.

    Validates upfront (before sampling or H2D staging) that `--max-logprobs -1`
    is not mixed with non-custom `logprobs > 0` requests alongside
    `logprob_token_ids`. Skips top-k when every active request uses
    `logprob_token_ids` (including when a custom request also sets
    `logprobs=len(logprob_token_ids)`).
    """
    if not has_active(input_batch.logprob_token_ids):
        return _plain_step_plan(input_batch)

    active_req_ids = input_batch.req_ids[: input_batch.num_reqs]
    max_requested_ids = 0
    non_custom_max_topk = 0
    for req_id in active_req_ids:
        if req_id is None:
            continue
        custom = input_batch.logprob_token_ids.get(req_id)
        if custom:
            max_requested_ids = max(max_requested_ids, len(custom))
        else:
            req_lp = input_batch.num_logprobs.get(req_id, 0)
            if req_lp > non_custom_max_topk:
                non_custom_max_topk = req_lp

    if max_requested_ids == 0:
        return _plain_step_plan(input_batch)

    if max_logprobs < 0 and non_custom_max_topk > 0:
        raise NotImplementedError(
            "Mixing top-k logprobs (`logprobs > 0`) with `logprob_token_ids` "
            "is not supported when `max_logprobs < 0`. Set a non-negative "
            "`--max-logprobs` or avoid mixing `logprobs > 0` with "
            "`logprob_token_ids`."
        )

    width = bucket_fn(list(static_widths(max_logprobs)), max_requested_ids)
    include_topk = non_custom_max_topk > 0 and max_logprobs > 0
    max_topk_cols = min(non_custom_max_topk, max_logprobs) if include_topk else 0
    max_cols = 1 + max(max_requested_ids, max_topk_cols)
    return StepPlan(width=width, include_topk=include_topk, max_cols=max_cols)


def fill_chunk_inputs(
    target_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    use_custom: torch.Tensor | None,
    req_ids: Sequence[str | None],
    logprob_token_ids: Mapping[str, Sequence[int]],
    *,
    num_reqs: int,
    max_logprobs: int,
    include_topk: bool,
    row_starts: np.ndarray | None = None,
    row_counts: np.ndarray | None = None,
) -> None:
    """Fill pre-zeroed host buffers in place for a chunk with `logprob_token_ids`.

    Args:
        target_ids: `[padded_rows, width]` zeroed int32 host tensor.
        valid_mask: `[padded_rows, 1 + width]` zeroed bool host tensor. Column 0
            (sampled token) is marked valid for all rows; columns `1..width` mark
            valid requested or top-k slots.
        use_custom: Optional `[padded_rows, 1]` zeroed bool host tensor marking
            rows that take `target_ids` instead of top-k (needed when
            `include_topk` is True).
    """
    assert (row_starts is None) == (row_counts is None), (
        "row_starts and row_counts must either both be provided or both be None"
    )
    padded_rows, width = target_ids.shape
    target_np = target_ids.numpy()
    valid_np = valid_mask.numpy()
    valid_np[:, 0] = True
    custom_np = use_custom.numpy() if use_custom is not None else None

    topk_cols = min(max_logprobs, width) if include_topk and max_logprobs > 0 else 0

    for local_i in range(num_reqs):
        req_id = req_ids[local_i]
        if row_starts is not None and row_counts is not None:
            r0 = int(row_starts[local_i])
            r1 = r0 + int(row_counts[local_i])
        else:
            r0 = local_i
            r1 = local_i + 1
        assert 0 <= r0 <= r1 <= padded_rows, (r0, r1, padded_rows)
        custom = logprob_token_ids.get(req_id) if req_id is not None else None
        if custom:
            k = len(custom)
            target_np[r0:r1, :k] = np.asarray(custom, dtype=np.int32)
            valid_np[r0:r1, 1 : 1 + k] = True
            if custom_np is not None:
                custom_np[r0:r1, 0] = True
        elif topk_cols > 0:
            valid_np[r0:r1, 1 : 1 + topk_cols] = True


def stage_chunk_inputs(
    runner: Any,
    req_ids: Sequence[str | None],
    logprob_token_ids: Mapping[str, Sequence[int]],
    *,
    num_reqs: int,
    padded_rows: int,
    width: int,
    max_logprobs: int,
    include_topk: bool,
    row_starts: np.ndarray | None = None,
    row_counts: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fill recycled staging buffers in place and upload them as flat 1D tensors.

    Returns 1D device tensors directly from `stage_h2d_upload` without eager
    device-side `.view(...)` so `torch_tpu` does not emit per-step
    `tt_jit_as_strided` programs; the compiled gather graphs reshape inside XLA.
    """
    # Keep the registered 1D buffer handles intact for `stage_h2d_upload` recycling.
    target_ids_buf = zeros_h2d_source(runner, padded_rows * width, dtype=torch.int32)
    valid_mask_buf = zeros_h2d_source(
        runner, padded_rows * (1 + width), dtype=torch.bool
    )
    use_custom_buf = (
        zeros_h2d_source(runner, padded_rows, dtype=torch.bool)
        if include_topk
        else None
    )

    fill_chunk_inputs(
        target_ids_buf.view(padded_rows, width),
        valid_mask_buf.view(padded_rows, 1 + width),
        use_custom_buf.view(padded_rows, 1) if use_custom_buf is not None else None,
        req_ids,
        logprob_token_ids,
        num_reqs=num_reqs,
        max_logprobs=max_logprobs,
        include_topk=include_topk,
        row_starts=row_starts,
        row_counts=row_counts,
    )

    # Stay 1D on device to avoid eager as_strided/reshape materialization.
    target_ids_dev = stage_h2d_upload(runner, target_ids_buf)
    valid_mask_dev = stage_h2d_upload(runner, valid_mask_buf)
    use_custom_dev = (
        stage_h2d_upload(runner, use_custom_buf) if use_custom_buf is not None else None
    )
    return target_ids_dev, valid_mask_dev, use_custom_dev


def gather_chunk_logprobs(
    runner: Any,
    logits: torch.Tensor,
    sampled_tokens: torch.Tensor,
    *,
    cur_start_idx: int,
    num_reqs: int,
    plan: StepPlan,
    row_starts: np.ndarray | None = None,
    row_counts: np.ndarray | None = None,
) -> LogprobsTensors:
    """Dispatch a chunk's logprobs to the matching compiled graph.

    With `plan.width == 0`, chooses `gather_sampled_token_logprobs`
    (`max_num_logprobs == 0` and `model_config.max_logprobs > 0`) or
    `gather_logprobs`; else `gather_logprobs_for_token_ids`
    (`not plan.include_topk`) or `gather_logprobs_with_token_ids`.
    """
    if plan.width == 0:
        if (
            runner.input_batch.max_num_logprobs == 0
            and runner.model_config.max_logprobs > 0
        ):
            return runner.gather_sampled_token_logprobs(logits, sampled_tokens)
        return runner.gather_logprobs(logits, sampled_tokens)
    chunk_req_ids = runner.input_batch.req_ids[cur_start_idx : cur_start_idx + num_reqs]
    target_ids_tpu, valid_mask_tpu, use_custom_tpu = stage_chunk_inputs(
        runner,
        chunk_req_ids,
        runner.input_batch.logprob_token_ids,
        num_reqs=num_reqs,
        padded_rows=logits.shape[0],
        width=plan.width,
        max_logprobs=runner.model_config.max_logprobs,
        include_topk=plan.include_topk,
        row_starts=row_starts,
        row_counts=row_counts,
    )
    if not plan.include_topk:
        return runner.gather_logprobs_for_token_ids(
            logits, sampled_tokens, target_ids_tpu, valid_mask_tpu
        )
    assert use_custom_tpu is not None
    return runner.gather_logprobs_with_token_ids(
        logits,
        sampled_tokens,
        target_ids_tpu,
        valid_mask_tpu,
        use_custom_tpu,
    )


def precompile_for_rows(
    runner: Any,
    dummy_logits: torch.Tensor,
    dummy_tokens: torch.Tensor,
    widths: tuple[int, ...],
    *,
    sync_fn: Callable[[Any], None] = synchronize_tensors,
) -> None:
    """Warm `logprob_token_ids` gather graphs for one row-count bucket.

    Allocates flat 1D dummy inputs matching the shapes returned by
    `stage_chunk_inputs` (`stage_h2d_upload`) so warmup and runtime signatures
    are identical. Skips warming `gather_logprobs_with_token_ids` when
    `model_config.max_logprobs <= 0`.
    """
    num_rows = dummy_logits.shape[0]
    warm_mixed = runner.model_config.max_logprobs > 0
    dummy_use_custom = (
        torch.zeros((num_rows,), dtype=torch.bool, device=runner.device)
        if warm_mixed
        else None
    )
    for width in widths:
        dummy_ids = torch.zeros(
            (num_rows * width,), dtype=torch.int32, device=runner.device
        )
        dummy_valid = torch.ones(
            (num_rows * (1 + width),), dtype=torch.bool, device=runner.device
        )
        out = runner.gather_logprobs_for_token_ids(
            dummy_logits, dummy_tokens, dummy_ids, dummy_valid
        )
        sync_fn(out.logprobs)
        if warm_mixed:
            assert dummy_use_custom is not None
            out_mixed = runner.gather_logprobs_with_token_ids(
                dummy_logits,
                dummy_tokens,
                dummy_ids,
                dummy_valid,
                dummy_use_custom,
            )
            sync_fn(out_mixed.logprobs)


def gather_logprobs(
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
    `gather_logprobs_for_token_ids`, and `gather_logprobs_with_token_ids`.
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
