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
"""Which token buckets the speculative-decoding warm-ups run the draft at.

Pure functions of the engine's configuration (token buckets, scheduler limits
and the context-parallel split), used by ``TPUModelRunner``'s spec warm-ups.
"""

import bisect
from collections.abc import Sequence

from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.pcp_layout import (
    pcp_local_token_counts,
)


def _padded(paddings: Sequence[int], num_tokens: int) -> int:
    index = bisect.bisect_left(paddings, num_tokens)
    assert index < len(paddings), (num_tokens, paddings)
    return int(paddings[index])


def prompt_buckets(
    paddings: Sequence[int], num_speculative_tokens: int, max_model_len: int
) -> list[tuple[int, int]]:
    """(index, token bucket) pairs of the one-request prompt sweep: the bucket
    of a one-request decode step (1 + K tokens) first, which every request's
    decode steps run, then the rest ascending."""
    order = [(i, int(p)) for i, p in enumerate(paddings)]
    decode = _padded(paddings, 1 + num_speculative_tokens)
    if decode <= max_model_len:
        order.insert(0, order.pop([p for _, p in order].index(decode)))
    return order


def token_bucket_below(bucket: int, paddings: Sequence[int]) -> int:
    """The largest token bucket below `bucket`, 0 below the smallest."""
    return max((int(size) for size in paddings if size < bucket), default=0)


def step_total(
    bucket: int,
    paddings: Sequence[int],
    max_num_batched_tokens: int,
    max_num_seqs: int,
    max_model_len: int,
) -> int | None:
    """The most tokens one step's prompts can schedule that still pad to
    `bucket`, or None when no step reaches it (each of at most max_num_seqs
    prompts holds at most max_model_len - 1 tokens)."""
    total = min(bucket, max_num_batched_tokens, max_num_seqs * (max_model_len - 1))
    return total if total > token_bucket_below(bucket, paddings) else None


def rank_step_tokens(num_tokens: int, pcp_size: int, interleave: int) -> int:
    """The most tokens one rank holds of a step of `num_tokens` tokens: the
    sequence layout planner deals them from rank 0 in `interleave` chunks
    (pcp_local_token_counts), so rank 0 holds the most."""
    return int(pcp_local_token_counts([num_tokens], pcp_size, interleave).max())


def longest_prompt_for_rank_bucket(
    bucket: int, longest: int, pcp_size: int, interleave: int
) -> int:
    """The longest prompt of at most `longest` tokens that puts at most
    `bucket` tokens on any rank. A rank's share never shrinks as the prompt
    grows, so a bisection between `bucket` and `bucket * pcp_size` finds it."""
    lo, hi = min(bucket, longest), min(bucket * pcp_size, longest)
    if lo == hi or rank_step_tokens(hi, pcp_size, interleave) <= bucket:
        return hi
    while lo < hi - 1:
        mid = (lo + hi) // 2
        if rank_step_tokens(mid, pcp_size, interleave) <= bucket:
            lo = mid
        else:
            hi = mid
    return lo


def draft_bucket_reachable(
    bucket: int,
    max_rank_tokens: int,
    paddings: Sequence[int],
    max_num_batched_tokens: int,
    max_num_seqs: int,
    max_model_len: int,
) -> bool:
    """Whether a live step can run the draft at `bucket` on a rank that holds
    at most `max_rank_tokens` of a step; above max_model_len only a step of
    several prompts fills a bucket (step_total)."""
    if token_bucket_below(bucket, paddings) >= max_rank_tokens:
        return False
    return (
        bucket <= max_model_len
        or step_total(
            bucket, paddings, max_num_batched_tokens, max_num_seqs, max_model_len
        )
        is not None
    )
