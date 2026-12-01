# Copyright 2025 Google LLC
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
"""Module-level pieces of the served reference's runner changes, used by
`runner.MiniMaxM3Runner`: the synthetic-verify sampler variants, fixed-shape
sampling-metadata copies, the fused async spec glue programs and host-only
stage timing."""

from typing import Any

import torch

from vllm_torchtpu.runner.stage_timing import RunnerStageTiming
from vllm_torchtpu.runner.tpu_runner_async_output import (
    assemble_spec_next_tokens,
    compute_num_rejected,
    extract_draft_token_ids,
)

# The sampler variants of the synthetic one-row verify, in warm-up order: a
# step picks one from its requests' sampling params
# (`_sampler_topk_candidates`, `_sampler_applies_topk_topp`,
# `_sampler_applies_top_k`), and each is its own compiled program.
SAMPLER_VARIANTS = ("full", "no_topk_topp", "top_p", "topk_candidates")

# Fewest request rows per rank for which the synthetic verify splits them.
# The split saves 1 - 1/tp of the sampler's passes over [rows, vocab] and
# costs an all-to-all plus a token all-gather (~10 us each). Each of the
# top-p bisection's 31 passes is launch-bound up to ~16 rows (tpu7x, TP8
# MiniMax-M3 twins: 1.7 us per pass at 8 and 16 rows, 2.0 us on a single
# row), so splitting 8 or 16 rows lost (+24 / +19 us) and 48 or 64 won
# (-450 / -630 us); 4 rows per rank sits between.
SYNTHETIC_ROW_SPLIT_MIN_ROWS = 4


def sampler_variant_name(
    topk_candidates: int, apply_topk_topp: bool, apply_top_k: bool
) -> str:
    """The SAMPLER_VARIANTS name of a sampler call's static arguments."""
    if topk_candidates:
        return "topk_candidates"
    if not apply_topk_topp:
        return "no_topk_topp"
    if not apply_top_k:
        return "top_p"
    return "full"


def default_sampler_variant(
    defaults: dict[str, Any], vocab_size: int, candidate_blocks: int
) -> str:
    """The sampler variant a batch of requests that all keep the default
    sampling params ``defaults`` (ModelConfig.get_diff_sampling_param) picks,
    with speculative decoding on. Mirrors SamplingParams (greedy drops top-k
    and top-p), InputBatch.add_request (top-k is set only for
    0 < top_k < vocab_size, top-p for top_p < 1) and the runner's three
    variant choices."""
    temperature = defaults.get("temperature", 1.0)
    top_k = defaults.get("top_k") or 0
    top_p = defaults.get("top_p", 1.0)
    if temperature is not None and temperature < 1e-5:
        return "no_topk_topp"
    has_top_k = 0 < top_k < vocab_size
    has_top_p = top_p is not None and top_p < 1
    if not has_top_k:
        return "top_p" if has_top_p else "no_topk_topp"
    if candidate_blocks and 1 <= top_k <= candidate_blocks // 2:
        return "topk_candidates"
    return "full"


def _fixed_shape_copy_slice(
    from_tensor: torch.Tensor, to_tensor: torch.Tensor, length: int
) -> torch.Tensor:
    """vLLM's `copy_slice` for a device target: copy the whole staging
    tensor, not its first `length` rows, and return the same `[:length]`
    view. The rows past `length` are never read, so every read value is
    the one `copy_slice` writes."""
    if to_tensor.device.type == "cpu" or from_tensor.shape != to_tensor.shape:
        from vllm_torchtpu.runner.vllm_v1.utils import copy_slice

        return copy_slice(from_tensor, to_tensor, length)
    to_tensor.copy_(from_tensor, non_blocking=True)
    return to_tensor[:length]


def install_fixed_shape_sampling_copies() -> None:
    """Route the in-tree InputBatch's sampling-metadata uploads
    (`_make_sampling_metadata`: temperature, top_p, top_k, penalties)
    through `_fixed_shape_copy_slice` (TPU_SAMPLING_METADATA_FIXED_SHAPE_COPIES).

    Upstream writes `device[:num_reqs].copy_(cpu[:num_reqs])`, an in-place
    write into a view whose length is the live request count. On TPU each
    new count compiles an eager `copy_ + as_strided_inverse` program, so a
    served run compiled one per request count after warmup (c48: 48, c64:
    64), each mid-serving. A full-length copy is one program."""
    from vllm_torchtpu.runner.vllm_v1.worker import gpu_input_batch

    gpu_input_batch.copy_slice = _fixed_shape_copy_slice


def _fit_rows(t: torch.Tensor, rows: int) -> torch.Tensor:
    """`t` with its leading dim sliced or zero-padded to ``rows``."""
    n = t.shape[0]
    if n == rows:
        return t
    if n > rows:
        return t[:rows]
    pad = [0] * (2 * (t.dim() - 1)) + [0, rows - n]
    return torch.nn.functional.pad(t, pad)


def _spec_substitution_glue_impl(
    next_tokens: torch.Tensor,
    drafts: torch.Tensor,
    num_draft: torch.Tensor,
    rows: int,
    num_reqs: int | None,
    src_len: int,
    rejected_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One chunk's async spec substitution source and rejected count, as the
    eager `fit_rows` + `assemble_spec_next_tokens` + `compute_num_rejected`
    sequence computes them, with the source zero-padded to ``src_len`` and the
    rejected count zero-padded to ``rejected_len`` (neither tail is read)."""
    src = assemble_spec_next_tokens(next_tokens, _fit_rows(drafts, rows), num_reqs)
    if src.shape[0] < src_len:
        src = torch.nn.functional.pad(src, (0, src_len - src.shape[0]))
    num_rejected = compute_num_rejected(next_tokens, _fit_rows(num_draft, rows))
    if num_rejected.shape[0] < rejected_len:
        num_rejected = torch.nn.functional.pad(
            num_rejected, (0, rejected_len - num_rejected.shape[0])
        )
    return src, num_rejected


# TPU_SPEC_GLUE_FUSION: the substitution source and rejected count in one program.
spec_substitution_glue = torch.compile(backend="tpu", fullgraph=True, dynamic=False)(
    _spec_substitution_glue_impl
)


def _substitute_and_extract_drafts(
    next_tokens: torch.Tensor,
    input_ids: torch.Tensor,
    logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The identity case of the async token substitution (``input_ids`` are
    the first rows of the parked source) followed by
    `extract_draft_token_ids` on the result. ``input_ids`` gives only the
    length and dtype."""
    ids = next_tokens.flatten()[: input_ids.shape[0]].to(input_ids.dtype)
    return ids, extract_draft_token_ids(ids, logits_indices, target_logits_indices)


# TPU_SPEC_SUBST_EXTRACT_FUSION: substitution and draft extraction in one program.
substitute_and_extract_drafts = torch.compile(
    backend="tpu", fullgraph=True, dynamic=False
)(_substitute_and_extract_drafts)


class HostOnlyStageTiming(RunnerStageTiming):
    """TPU_HOST_STAGE_TIMING_HOST_ONLY: `stage` times the host only, with no
    TpuEvent pair per stage."""

    def stage(self, stage: str):  # type: ignore[override]
        return self.host_stage(stage)
