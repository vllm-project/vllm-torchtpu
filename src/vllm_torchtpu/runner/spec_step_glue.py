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
  (`spec_tail`), warmed by `precompile_spec_tail`.

With every field off the runner never calls them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm_torchtpu import model_features
from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.compilation.owned_args import static_shape_args_owned
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.utils import fit_rows
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def spec_tail(next_tokens, drafts, draft_lengths, rows, num_reqs, bound):
    """One async-spec step's substitution source, padded to `bound`, and its
    per-request rejected count: `assemble_spec_next_tokens`,
    `compute_num_rejected`, the row fits and the source pad in one function
    (`SharedFeatures.spec_tail_compiled`)."""
    from vllm_torchtpu.runner.tpu_runner_async_output import (
        assemble_spec_next_tokens,
        compute_num_rejected,
    )

    src = assemble_spec_next_tokens(next_tokens, fit_rows(drafts, rows), num_reqs)
    num_rejected = compute_num_rejected(next_tokens, fit_rows(draft_lengths, rows))
    if src.shape[0] < bound:
        src = torch.nn.functional.pad(src, (0, bound - src.shape[0]))
    return src, num_rejected


def _bucketed_drafter(runner: TPUModelRunner) -> DFlashProposer | None:
    """The runner's drafter when it keeps the sampler's padded draft rows
    (`DFlashProposer.bucketed_drafts`; DFlash and DSpark), else None (an
    exact-count drafter such as Eagle3 / MTP, or no drafter)."""
    drafter = runner.drafter
    if isinstance(drafter, DFlashProposer) and drafter.bucketed_drafts:
        return drafter
    return None


def _spec_tail_bound(runner: TPUModelRunner) -> int:
    """Async-spec source length `_park_async_spec_source` pads to."""
    assert runner.speculative_config is not None
    return runner._async_spec_source_rows() * (
        1 + runner.speculative_config.num_speculative_tokens
    )


spec_tail_compiled = static_shape_args_owned(tpu_compile(spec_tail))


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
    # Bucketed drafters keep the sampler's padded rows (an exact-count slice
    # would compile a program per request count); others keep exact rows.
    bucketed = _bucketed_drafter(runner) is not None
    # Steady decode (one chunk, drafts verified): build the source and
    # rejected count in one program, with the source already padded to the
    # bound `sample_tokens` would pad it to.
    nt_chunk = next_tokens_per_chunk[0]
    num_reqs = state.num_reqs_list[0]
    on_tpu = nt_chunk.device.type == "tpu"
    bound = _spec_tail_bound(runner)
    spec_tail_fn = spec_tail_compiled if on_tpu else spec_tail
    # One chunk: pass the drafter's tensor itself, the base tensor that
    # `precompile_spec_tail` warms. An exact-count drafter returns exactly
    # `[num_reqs, K]`, so `_drafts_per_chunk`'s `drafts[0:num_reqs]` would be a
    # same-shape view, and torch_tpu runs an extra `as_strided` program for a
    # view that enters a compiled function.
    src, num_rejected = spec_tail_fn(
        nt_chunk,
        drafts[0] if isinstance(drafts, list) else drafts,
        md0.draft_lengths,
        nt_chunk.shape[0] if bucketed else num_reqs,
        None if bucketed else num_reqs,
        bound,
    )
    return (
        [src],
        {r: r for r in range(num_reqs)},
        num_rejected,
        {r: int(md0.draft_lengths_cpu[r]) for r in range(num_reqs)},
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

    if not (
        runner.device.type == "tpu"
        and runner.speculative_config
        and runner.scheduler_config.async_scheduling
        and runner._is_async_drafter
        and not runner._mtp_prefill_only
        and runner._adaptive_verification is None
    ):
        return
    k = runner.speculative_config.num_speculative_tokens
    bound = _spec_tail_bound(runner)
    drafter = _bucketed_drafter(runner)
    max_chunk_reqs = min(runner.max_num_reqs, max(runner._chunk_request_capacities()))
    with runner._precompile_timed("async-spec substitution tail"):
        for num_reqs in range(1, max_chunk_reqs + 1):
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
                    )
                )
