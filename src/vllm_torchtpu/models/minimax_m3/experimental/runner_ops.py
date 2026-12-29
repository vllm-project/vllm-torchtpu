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
`runner.MiniMaxM3Hooks`: the synthetic-verify sampler variants and the TP row
split threshold."""

from typing import Any

# The sampler variants of the synthetic one-row verify, in warm-up order: a
# step picks one from its requests' sampling params
# (`_sampler_topk_candidates`, `_sampler_applies_topk_topp`,
# `MiniMaxM3Hooks.sampler_applies_top_k`), and each is its own compiled program.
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
    with speculative decoding on. SamplingParams decides greedy (which drops
    top-k and top-p), InputBatch.add_request sets top-k only for
    0 < top_k < vocab_size (else the row holds vocab_size) and top-p for
    top_p < 1, and the runner's own gates (`select_topk_candidates`,
    `should_apply_top_k_top_p`) pick the variant."""
    import torch
    from vllm.sampling_params import SamplingParams, SamplingType

    from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
        select_topk_candidates,
        should_apply_top_k_top_p,
    )

    temperature = defaults.get("temperature")
    top_k = defaults.get("top_k") or 0
    top_p = defaults.get("top_p", 1.0)
    if temperature is not None:
        greedy = SamplingParams(temperature=temperature).sampling_type
        if greedy == SamplingType.GREEDY:
            return sampler_variant_name(0, False, False)
    has_top_k = 0 < top_k < vocab_size
    has_top_p = top_p is not None and top_p < 1
    candidates = select_topk_candidates(
        torch.tensor([top_k if has_top_k else vocab_size]), candidate_blocks, False
    )
    return sampler_variant_name(
        candidates, should_apply_top_k_top_p(not has_top_k, not has_top_p), has_top_k
    )
