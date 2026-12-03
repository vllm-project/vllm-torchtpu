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
"""Async spec-decode step glue behind default-off `SharedFeatures` fields.

`TPUModelRunner` calls these with itself as `runner`:

* `assemble_spec_tail` (`spec_tail_compiled`): a one-chunk verified step's
  substitution source and rejected count in one compiled program
  (`spec_tail`, or `spec_tail_columns` for a drafter's `DraftColumns`),
  warmed by `precompile_spec_tail`.
* `substitute_fresh_ids` (`subst_fresh_ids`, `subst_extract_fused`): fast
  token substitution's 1:1 steady-decode source as one compiled slice,
  optionally with the verified-draft gather, warmed by
  `precompile_subst_fresh_ids`.
* `stage_seed_copies_late` (`seed_copies_late`): the chunk's mamba seed
  copies, read-offset resets and staging fence right before the forward.

With every field off the runner never calls them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm_torchtpu import model_features
from vllm_torchtpu.compilation import direct_dispatch
from vllm_torchtpu.compilation.owned_args import static_shape_args_owned
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.utils import DraftColumns, fit_rows
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

logger = init_logger(__name__)


def spec_tail(
    next_tokens, drafts, draft_lengths, rows, num_reqs, bound, park_rows=None
):
    """One async-spec step's substitution source, padded to `bound`, and its
    per-request rejected count: `assemble_spec_next_tokens`,
    `compute_num_rejected`, the row fits and the source pad in one function
    (`SharedFeatures.spec_tail_compiled`). With `park_rows` the rejected count
    comes out zero-padded to the length `_park_async_spec_source` parks, so
    that park pads nothing in an eager program of its own."""
    from vllm_torchtpu.runner.tpu_runner_async_output import (
        assemble_spec_next_tokens,
        compute_num_rejected,
    )

    src = assemble_spec_next_tokens(next_tokens, fit_rows(drafts, rows), num_reqs)
    num_rejected = compute_num_rejected(next_tokens, fit_rows(draft_lengths, rows))
    if src.shape[0] < bound:
        src = torch.nn.functional.pad(src, (0, bound - src.shape[0]))
    if park_rows is not None and num_rejected.shape[0] < park_rows:
        num_rejected = torch.nn.functional.pad(
            num_rejected, (0, park_rows - num_rejected.shape[0])
        )
    return src, num_rejected


def _bucketed_drafter(runner: TPUModelRunner) -> DFlashProposer | None:
    """The runner's drafter when it keeps the sampler's padded draft rows
    (`DFlashProposer.bucketed_drafts`; DFlash and DSpark), else None (an
    exact-count drafter such as Eagle3 / MTP, or no drafter)."""
    drafter = runner.drafter
    if isinstance(drafter, DFlashProposer) and drafter.bucketed_drafts:
        return drafter
    return None


def is_identity_substitution(
    num_tokens: int, cur_input_indices: np.ndarray, pre_next_tokens_indices: np.ndarray
) -> bool:
    """Fast token substitution's 1:1 steady-decode case: input slot i takes
    token i of the previous step's source, for every one of the `num_tokens`
    input ids. Both the eager slice
    (`TPUModelRunner._apply_async_token_substitution`, fast path 1) and
    `substitute_fresh_ids` test it here."""
    identity = np.arange(num_tokens, dtype=np.int32)
    return (
        len(cur_input_indices) == num_tokens
        and np.array_equal(cur_input_indices, identity)
        and np.array_equal(pre_next_tokens_indices, identity)
    )


def subst_prefix_impl(next_tokens: torch.Tensor, num_tokens: int, dtype: torch.dtype):
    """Fast token substitution's 1:1 steady-decode source,
    `next_tokens.flatten()[:num_tokens]`, as its own buffer
    (`SharedFeatures.subst_fresh_ids`). The eager slice is a view of the
    previous step's padded source, and torch_tpu re-materializes that view
    with an `execute_as_strided` program before every compiled consumer of the
    input ids (step inputs, target forward, draft). `clone` keeps the output
    from aliasing the input."""
    return next_tokens.reshape(-1)[:num_tokens].to(dtype).clone()


def subst_prefix_extract_impl(
    next_tokens: torch.Tensor,
    num_tokens: int,
    dtype: torch.dtype,
    logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
):
    """`subst_prefix_impl` plus the verified draft tokens
    `extract_draft_token_ids` gathers from the substituted ids, in one
    program instead of two (`SharedFeatures.subst_extract_fused`; same
    integer gathers)."""
    ids = next_tokens.reshape(-1)[:num_tokens].to(dtype)
    drafts = ids.index_select(
        0, logits_indices.index_select(0, target_logits_indices + 1)
    )
    return ids.clone(), drafts


def spec_tail_columns(next_tokens, draft_lengths, num_reqs, bound, park_rows, *columns):
    """`spec_tail` of one chunk's exact-count drafts given as the drafter's
    K token columns (`DraftColumns`, top-level arguments so that
    `static_shape_args_owned` sees them): stacked and cut to `num_reqs` rows in
    this program instead of by eager ops before it."""
    drafts = torch.stack(columns, dim=1)[:num_reqs]
    return spec_tail(
        next_tokens, drafts, draft_lengths, num_reqs, num_reqs, bound, park_rows
    )


# SharedFeatures.direct_dispatch: direct calls of the compiled graphs once
# their inputs repeat (compilation/direct_dispatch.py).
spec_tail_compiled = static_shape_args_owned(direct_dispatch.tpu_compile(spec_tail))
spec_tail_columns_compiled = static_shape_args_owned(
    direct_dispatch.tpu_compile(spec_tail_columns)
)
subst_prefix_compiled = static_shape_args_owned(
    direct_dispatch.tpu_compile(subst_prefix_impl)
)
subst_prefix_extract_compiled = static_shape_args_owned(
    direct_dispatch.tpu_compile(subst_prefix_extract_impl)
)


def assemble_spec_tail(
    runner: TPUModelRunner,
    drafts: torch.Tensor | list[torch.Tensor],
    next_tokens_per_chunk,
    state,
) -> tuple[list[torch.Tensor], dict[int, int], torch.Tensor, dict[int, int]] | None:
    """`TPUModelRunner._assemble_async_spec_substitution`'s result from the
    compiled tail (`SharedFeatures.spec_tail_compiled`), or None when the
    step takes the per-chunk assembly (feature off, more than one chunk, or
    adaptive verification's trimmed drafts)."""
    md0 = (
        state.spec_decode_metadata_list[0] if len(next_tokens_per_chunk) == 1 else None
    )
    if not (
        model_features.current().spec_tail_compiled
        and md0 is not None
        and runner.speculative_config is not None
        and runner._adaptive_verification is None
    ):
        return None
    columns = None
    if isinstance(drafts, DraftColumns):
        if drafts.columns[0].shape[0] in runner._spec_tail_column_rows:
            columns = drafts.columns
        else:
            drafts = drafts.stacked()
    # Bucketed drafters keep the sampler's padded rows (an exact-count slice
    # would compile a program per request count); others keep exact rows.
    bucketed = _bucketed_drafter(runner) is not None
    # Steady decode (one chunk, drafts verified): build the source and
    # rejected count in one program, with the source already padded to the
    # bound `sample_tokens` would pad it to.
    nt_chunk = next_tokens_per_chunk[0]
    num_reqs = state.num_reqs_list[0]
    on_tpu = nt_chunk.device.type == "tpu"
    bound = runner.max_num_reqs * (1 + runner.speculative_config.num_speculative_tokens)
    # The rejected count at the length `_park_async_spec_source` parks, so
    # that it pads nothing eagerly.
    park_rows = runner._async_spec_source_rows()
    if columns is not None:
        spec_tail_columns_fn = (
            spec_tail_columns_compiled if on_tpu else spec_tail_columns
        )
        src, num_rejected = spec_tail_columns_fn(
            nt_chunk, md0.draft_lengths, num_reqs, bound, park_rows, *columns
        )
    else:
        spec_tail_fn = spec_tail_compiled if on_tpu else spec_tail
        # One chunk: pass the drafter's tensor itself, the base tensor that
        # `precompile_spec_tail` warms. An exact-count drafter returns exactly
        # `[num_reqs, K]`, so `_drafts_per_chunk`'s `drafts[0:num_reqs]` would
        # be a same-shape view, and torch_tpu runs an extra `as_strided`
        # program for a view that enters a compiled function.
        src, num_rejected = spec_tail_fn(
            nt_chunk,
            drafts[0] if isinstance(drafts, list) else drafts,
            md0.draft_lengths,
            nt_chunk.shape[0] if bucketed else num_reqs,
            None if bucketed else num_reqs,
            bound,
            park_rows,
        )
    return (
        [src],
        {r: r for r in range(num_reqs)},
        num_rejected,
        {r: int(md0.draft_lengths_cpu[r]) for r in range(num_reqs)},
    )


def substitute_fresh_ids(
    runner: TPUModelRunner,
    input_ids: torch.Tensor,
    token_in_tpu_cur_input_indices: np.ndarray,
    token_in_tpu_pre_next_tokens_indices: np.ndarray,
    extract_indices: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor | None:
    """`SharedFeatures.subst_fresh_ids`: fast token substitution's 1:1
    steady-decode source as one compiled slice, with the verified drafts
    gathered in the same program when execute_model passes the step's
    `(final_logits_indices, target_logits_indices)` as `extract_indices`
    (`SharedFeatures.subst_extract_fused`; the drafts land in
    `runner._subst_extract_out`). None for every other step, which takes the
    shared substitution."""
    n = len(input_ids)
    pre = runner._pre_async_results
    if not (
        runner._fast_token_substitution
        # The source `precompile_subst_fresh_ids` warms: what an async
        # drafter parks.
        and runner._is_async_drafter
        and pre is not None
        and pre.next_tokens_tpu is not None
        and pre.next_tokens_tpu.device.type == "tpu"
        and pre.next_tokens_tpu.numel() >= n
        and is_identity_substitution(
            n, token_in_tpu_cur_input_indices, token_in_tpu_pre_next_tokens_indices
        )
    ):
        return None
    next_src = pre.next_tokens_tpu
    logger.info_once(
        "subst_fresh_ids: steady-decode input ids from one compiled slice "
        "of the parked source"
    )
    req = extract_indices
    if req is not None and req[0].shape[0] == n and req[1].shape[0] == n:
        ids, drafts = subst_prefix_extract_compiled(next_src, n, input_ids.dtype, *req)
        runner._subst_extract_out = drafts
        logger.info_once(
            "subst_extract_fused: input ids and verified drafts from one "
            "compiled program"
        )
        return ids
    return subst_prefix_compiled(next_src, n, input_ids.dtype)


def fused_extract_indices(
    runner: TPUModelRunner, spec_decode_metadata, num_substituted: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The `extract_indices` execute_model passes to the substitution
    (`SharedFeatures.subst_extract_fused`): the step's
    `(final_logits_indices, target_logits_indices)` for an async verify chunk
    with substituted ids, else None. Clears the previous chunk's
    `runner._subst_extract_out`."""
    runner._subst_extract_out = None
    if not (
        model_features.current().subst_extract_fused
        and runner.scheduler_config.async_scheduling
        and spec_decode_metadata is not None
        and num_substituted > 0
    ):
        return None
    return (
        spec_decode_metadata.final_logits_indices,
        spec_decode_metadata.target_logits_indices,
    )


def take_fused_drafts(runner: TPUModelRunner, spec_decode_metadata) -> bool:
    """Set `spec_decode_metadata.draft_token_ids` to the drafts the
    substitution program gathered (`SharedFeatures.subst_extract_fused`).
    False when it gathered none: execute_model then runs the shared
    `compiled_extract_draft_token_ids`."""
    drafts = runner._subst_extract_out
    if drafts is None:
        return False
    spec_decode_metadata.draft_token_ids = drafts
    runner._subst_extract_out = None
    return True


def stage_seed_copies_late(
    runner: TPUModelRunner,
    scheduler_output: SchedulerOutput,
    start_index: int,
    num_reqs: int,
) -> None:
    """`SharedFeatures.seed_copies_late`: the chunk's mamba seed copies,
    read-offset resets and input-staging fence, issued right before the
    forward.

    Near a mamba block edge `_collect_mamba_state_seed_copies` waits for the
    previous step's sampled-token copy, which lands only once that step has
    run; everything enqueued after the wait then reaches an idle device.
    Issuing the substitution, the draft gather and the step inputs first lets
    the device run them during the wait. None of them reads the mamba state,
    the read offsets or the collector's host state, and collect -> flush ->
    reset keep their relative order, so the forward sees the same inputs. The
    fence moves with the uploads it has to cover.
    """
    logger.info_once(
        "seed_copies_late: mamba seed copies and read-offset resets are "
        "staged right before the forward"
    )
    runner._collect_mamba_state_seed_copies(scheduler_output, start_index, num_reqs)
    runner._flush_mamba_state_seed_copies()
    runner._reset_read_offsets_for_new_requests(start_index, num_reqs)
    runner._record_input_staging_fence()


def precompile_subst_fresh_ids(runner: TPUModelRunner) -> None:
    """Warm `subst_fresh_ids` (and `subst_extract_fused`) for the bounded
    stride-(1+K) source the async drafter parks (`_park_async_spec_source`), in
    the sampler's dtypes. Runs from `_precompile_substitute_placeholder_token`
    (KV-cache initialization), next to the shared substitution's warm-up.

    `substitute_fresh_ids` runs only under fast token substitution (main's
    `VLLM_TPU_FAST_TOKEN_SUBSTITUTION`, whose eager slice it replaces) and
    with an async drafter; otherwise nothing is warmed, and without fast token
    substitution a warning says that the field has no effect."""
    if not runner._fast_token_substitution:
        logger.warning_once(
            "subst_fresh_ids is on but VLLM_TPU_FAST_TOKEN_SUBSTITUTION is "
            "off: steady-decode substitution keeps the shared path"
        )
        return
    if not runner._is_async_drafter:
        return
    assert runner.speculative_config is not None
    # The length `_park_async_spec_source` pads the parked source to: more
    # than max_num_reqs rows once a step can hold several chunks.
    span = runner._async_spec_source_rows() * (
        1 + runner.speculative_config.num_speculative_tokens
    )
    extract = model_features.current().subst_extract_fused
    with runner._precompile_timed("subst_fresh_ids"):
        for num_tokens in runner.num_tokens_paddings:
            if num_tokens > span:
                break
            # A verify step has at least two logits rows (the gather reads
            # `target_logits_indices + 1`), so a 1-token bucket never fuses.
            index_pair = None
            if extract and num_tokens >= 2:
                # Steady verify: both index vectors are the padded logits
                # length, = num_tokens here. Two separate tensors, as a served
                # step passes (`final_logits_indices`, `target_logits_indices`):
                # one tensor passed twice makes Dynamo guard on the two
                # arguments being the same object, which no served step matches.
                index_pair = (
                    torch.zeros(num_tokens, dtype=torch.int32).to(runner.device),
                    torch.zeros(num_tokens, dtype=torch.int32).to(runner.device),
                )
            for src_dtype in (torch.int32, torch.int64):
                src = torch.zeros(span, dtype=src_dtype).to(runner.device)
                synchronize_tensors(subst_prefix_compiled(src, num_tokens, torch.int32))
                if index_pair is not None:
                    synchronize_tensors(
                        list(
                            subst_prefix_extract_compiled(
                                src, num_tokens, torch.int32, *index_pair
                            )
                        )
                    )


def precompile_spec_tail(runner: TPUModelRunner) -> None:
    """Compile the one-chunk spec tail (`SharedFeatures.spec_tail_compiled`)
    for every live request count, with the drafts a served step passes:
    exact-count int32 drafts, or a bucketed drafter's own int64 row buckets
    (`DFlashProposer.draft_row_buckets`), so serving never compiles it. Only
    a worker that drafts and verifies runs the tail: `_is_async_drafter`
    (the last pipeline stage) and not a prefill-only MTP worker, which
    never takes a decode or verify step."""
    from vllm_torchtpu.runner.tpu_runner import _get_padded_num_reqs_with_upper_limit
    from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer

    if not (
        runner.device.type == "tpu"
        and runner.speculative_config
        and runner.scheduler_config.async_scheduling
        and runner._is_async_drafter
        and not runner._mtp_prefill_only
    ):
        return
    k = runner.speculative_config.num_speculative_tokens
    bound = runner.max_num_reqs * (1 + k)
    park_rows = runner._async_spec_source_rows()
    drafter = _bucketed_drafter(runner)
    # Draft-column lengths of a drafter that returns `DraftColumns`: one
    # per request capacity its draft rows take.
    column_rows = (
        {
            n
            for n in (runner.num_reqs_max_model_len, runner.num_reqs_most_model_len)
            if n
        }
        if drafter is None
        and isinstance(runner.drafter, Eagle3Proposer)
        and runner.drafter.returns_draft_columns
        else set()
    )
    with runner._precompile_timed("async-spec substitution tail"):
        for num_reqs in range(1, runner.max_num_reqs + 1):
            rows = _get_padded_num_reqs_with_upper_limit(num_reqs, runner.max_num_reqs)
            next_tokens = torch.full((rows, k + 1), -1, dtype=torch.int32).to(
                runner.device
            )
            draft_lengths = torch.zeros(rows, dtype=torch.int32).to(runner.device)
            if drafter is not None:
                # The drafter's argmax output at its own row bucket.
                drafts_list = [
                    torch.zeros((draft_rows, k), dtype=torch.int64).to(runner.device)
                    for draft_rows in drafter.draft_row_buckets(num_reqs)
                ]
            else:
                drafts_list = [
                    torch.zeros((num_reqs, k), dtype=torch.int32).to(runner.device)
                ]
            for drafts in drafts_list:
                synchronize_tensors(
                    spec_tail_compiled(
                        next_tokens,
                        drafts,
                        draft_lengths,
                        rows if drafter is not None else num_reqs,
                        None if drafter is not None else num_reqs,
                        bound,
                        park_rows,
                    )
                )
            for capacity in column_rows:
                if num_reqs > capacity:
                    continue
                columns = tuple(
                    torch.zeros(capacity, dtype=torch.int32).to(runner.device)
                    for _ in range(k)
                )
                synchronize_tensors(
                    spec_tail_columns_compiled(
                        next_tokens,
                        draft_lengths,
                        num_reqs,
                        bound,
                        park_rows,
                        *columns,
                    )
                )
    if column_rows:
        runner._spec_tail_column_rows = frozenset(column_rows)
