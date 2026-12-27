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
"""Binary search over float32 bits.

Includes fast algorithms for top-k masking and top-p masking on probability
distributions.
"""

from collections.abc import Callable, Sequence

import torch

MASKED_LOGIT_VALUE = -1e12
SAMPLING_EPS = 1e-5
# 128 matches the native TPU (8, 128) vector tile / 128-element lane width
# and evenly divides standard padded vocabs (e.g. 248,320 = 1,940 * 128;
# 152,064 = 1,188 * 128; 128,256 = 1,002 * 128), ensuring per-block amax
# and gathers run without tail padding. At 64 blocks, candidate bisection
# evaluates 8,192 logits instead of 248,320.
CANDIDATE_BLOCK = 128


def _int32_bsearch(
    batch_shape: Sequence[int],
    predicate: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Batched binary search over int32 values.

    For each element of the batch, search for the largest int32 (closest to
    positive infinity) for which the predicate is False. If the predicate is
    always True, returns the minimum int32 value.

    Args:
      batch_shape: Shape of the search that we're batching over.
      predicate: the query we're searching for. For every batch element, this is
        required to be a monotonic function from int32 to bool. In other words,
        the predicate must return False for all numbers <= some threshold and
        then return True for all numbers > that threshold. The threshold may be
        different for different elements of the batch.
      device: device to allocate the search state on.

    Returns:
      For each element of the batch, the largest int32 for which the predicate
      returns False. Shape: batch_shape.
    """
    current_bits = torch.zeros(batch_shape, dtype=torch.int32, device=device)
    zero = torch.zeros_like(current_bits)
    sign_bit = torch.full_like(current_bits, -(1 << 31))

    # bit 31 is special, because it compares in the opposite order of all other
    # bits.
    current_bits = current_bits | torch.where(predicate(current_bits), sign_bit, zero)

    for i in range(31):
        bit = 1 << (30 - i)
        bit_t = torch.full_like(current_bits, bit)
        midpoint = current_bits | bit
        current_bits = current_bits | torch.where(predicate(midpoint), zero, bit_t)
    return current_bits


def _monotonic_int32_to_float32_bit_pattern(x: torch.Tensor) -> torch.Tensor:
    """Converts an int32 to a float32 bit pattern with consistent ordering.

    This function is the unique function that is monotonic with respect to the
    floating point total order, see
    https://en.wikipedia.org/wiki/IEEE_754#Total-ordering_predicate. Note that
    this function returns an int32, not a float32. For the function that returns
    float32, see `_monotonic_int32_to_float32`.

    Args:
      x: int32.

    Returns:
      int32 bit pattern of a float32 number.
    """
    non_sign_bits = torch.full_like(x, (1 << 31) - 1)
    zero = torch.zeros_like(x)
    # See
    # https://stackoverflow.com/questions/20097380/iee-754-total-order-in-standard-c11
    # for the relationship between int32 order and f32 total order, including
    # the "xor trick".

    # Flip the sort order for numbers where the sign bit is set. On int32,
    # the bit pattern with sign bit set and all other bits clear is the most
    # negative bit pattern (it's int32::MIN), whereas on float32 it's the least
    # negative bit pattern (it's -0.0). Flipping all the non-sign bits makes the
    # int32 sort order consistent with the float32 sort order.
    return x ^ torch.where(x < 0, non_sign_bits, zero)


def _monotonic_int32_to_float32(x: torch.Tensor) -> torch.Tensor:
    """Converts an int32 to a float32 with consistent ordering.

    This function is the unique function that is monotonic with respect to the
    floating point total order, see
    https://en.wikipedia.org/wiki/IEEE_754#Total-ordering_predicate.

    Args:
      x: int32.

    Returns:
      float32 number with consistent ordering.
    """
    return _monotonic_int32_to_float32_bit_pattern(x).view(torch.float32)


def _float32_bsearch(
    batch_shape: Sequence[int],
    predicate: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Binary search on finite float32 numbers.

    For each element of the batch, this function searches for the largest finite
    non-NaN float32 for which the predicate is False.

    Args:
      batch_shape: Shape of the search that we're batching over.
      predicate: the query we're searching for. This is required to be monotonic
        with respect to the floating point order, i.e. it must be False for all
        numbers <= a threshold, and then True for all numbers > the threshold.
        The threshold may be different for different elements of the batch.
      device: device to allocate the search state on.

    Returns:
      For each element of the batch, the largest float32 for which the predicate
      returns False. Shape: f32[batch_shape].
    """

    def int32_predicate(x: torch.Tensor) -> torch.Tensor:
        exponent_bits = torch.full_like(x, (1 << 31) - (1 << 23))
        x = _monotonic_int32_to_float32_bit_pattern(x)
        is_finite = (x & exponent_bits) != exponent_bits

        # Non-finite numbers (infinity and NaN) are at the very extremes of the
        # int32 range, i.e. they include int32::MAX and int32::MIN, plus the
        # numbers adjacent to them. For the nonfinite numbers touching
        # int32::MIN, we arrange for them to return False from the predicate,
        # and for the nonfinite numbers touching int32::MAX, we arrange for them
        # to return True from the predicate. x>=0 is an easy way to achieve
        # that.
        predicate_on_nonfinite = x >= 0
        return torch.where(
            is_finite, predicate(x.view(torch.float32)), predicate_on_nonfinite
        )

    # We search over bit patterns, which requires bit shifting and ordering of
    # bit patterns. This is natively supported on int32 but not on float32.
    result = _int32_bsearch(batch_shape, int32_predicate, device)
    return _monotonic_int32_to_float32(result)


def _topk_kept_mask(logits: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Boolean mask of logits retained by top-k (including ties at the cutoff)."""
    k = k.squeeze(-1)

    def predicate(threshold: torch.Tensor) -> torch.Tensor:
        # Search negated logits so the predicate is monotonic increasing.
        neg_threshold = (-threshold).unsqueeze(-1)
        count_gt = torch.sum((logits > neg_threshold).to(torch.int32), dim=-1)
        return count_gt >= k

    cutoff = -_float32_bsearch(logits.shape[:-1], predicate, logits.device)
    return logits >= cutoff.unsqueeze(-1)


def topk_mask(
    logits: torch.Tensor, k: torch.Tensor, replace_val: float = MASKED_LOGIT_VALUE
) -> torch.Tensor:
    """Sets everything to replace_val, except the top k values per batch element.

    Sharding considerations: this function does 32 reductions over the
    vocab_size axis of the input array. To avoid excessive latency from these
    reductions, you should ensure that the vocab_size axis is unsharded on input
    to this function. Prefer to shard the batch axes instead.

    Scratchpad memory considerations: this function is most efficient if the
    entire input array can fit in a fast memory tier. To help ensure this, you
    may wish to split the batch axes into microbatches and the microbatches in a
    sequential loop.

    Args:
      logits: Values before masking. [batch..., vocab_size]
      k: Number of values to keep per batch element. In presence of ties, more
        than k values might be returned. [batch..., 1]
      replace_val: For the masked values of logits, what to overwrite them with.

    Returns:
      masked version of logits. [batch..., vocab_size]
    """
    replace_tensor = torch.full_like(logits, replace_val)
    return torch.where(_topk_kept_mask(logits, k), logits, replace_tensor)


def _prob_radix_threshold(
    probs: torch.Tensor, p: torch.Tensor, bits_per_step: int = 2
) -> torch.Tensor:
    """Exact threshold search over finite probabilities in ``[0.0, 1.0]``.

    Returns the largest IEEE-754 float32 threshold in ``[0.0, 2.0)`` whose
    retained probability mass ``sum(probs[probs >= threshold])`` is ``>= p``
    (or ``0.0`` if even the full row sums below ``p``). Because non-negative
    finite float32 bit patterns are already strictly order-preserving in
    ``[0x00000000, 0x3FFFFFFF]`` and ``bfloat16`` values have zero low-16 bits,
    searching ``bits_per_step`` bits per pass cuts full-vocab reductions from
    32 to 15 (f32) / 7 (bf16) at ``bits_per_step=2`` with bit-identical masks.
    """
    zero_val = torch.zeros_like(probs)
    current = torch.zeros(probs.shape[:-1], dtype=torch.int32, device=probs.device)
    low_bit = 16 if probs.dtype == torch.bfloat16 else 0
    num_trials = (1 << bits_per_step) - 1

    shift = 30
    while shift > low_bit:
        step = min(bits_per_step, shift - low_bit)
        shift -= step
        trials = (1 << step) - 1 if step != bits_per_step else num_trials
        best_digit = torch.zeros_like(current)
        for d in range(1, trials + 1):
            trial = (current | (d << shift)).view(torch.float32).unsqueeze(-1)
            mass = torch.sum(torch.where(probs >= trial, probs, zero_val), dim=-1)
            best_digit = best_digit + (mass >= p).to(torch.int32)
        current = current | (best_digit << shift)
    return current.view(torch.float32)


def topp_mask(
    logits: torch.Tensor, p: torch.Tensor, replace_val: float = MASKED_LOGIT_VALUE
) -> torch.Tensor:
    """Applies top-p masking to logits.

    Masks logits down to the smallest set of choices, such that the total
    probability mass is >= p. Values in this set are left as they are. All other
    values are set with `replace_val`.

    Args:
      logits: Logits before masking. [batch..., vocab_size]
      p: Minimum probability mass requested. [batch..., 1]
      replace_val: For the masked values of logits, what to overwrite them with.

    Returns:
      masked version of logits. [batch..., vocab_size]
    """
    p = p.squeeze(-1)
    probs = torch.softmax(logits, dim=-1)
    threshold = _prob_radix_threshold(probs, p).unsqueeze(-1)
    replace_tensor = torch.full_like(logits, replace_val)
    return torch.where(probs >= threshold, logits, replace_tensor)


def apply_top_k_top_p(
    logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    topk_candidates: int = 0,
    *,
    apply_top_k: bool = True,
    apply_top_p: bool = True,
) -> torch.Tensor:
    if not apply_top_k and not apply_top_p:
        return logits
    if topk_candidates > 0:
        return apply_top_k_top_p_candidates(
            logits, top_k, top_p, topk_candidates, apply_top_p=apply_top_p
        )
    masked_logits = logits
    if apply_top_k:
        should_apply_topk = (top_k > 0).expand(-1, logits.shape[-1])
        topk_masked = topk_mask(logits, top_k, MASKED_LOGIT_VALUE)
        masked_logits = torch.where(should_apply_topk, topk_masked, logits)

    if apply_top_p:
        should_apply_topp = (top_p < 1.0).expand(-1, masked_logits.shape[-1])
        topp_masked = topp_mask(masked_logits, top_p, MASKED_LOGIT_VALUE)
        masked_logits = torch.where(should_apply_topp, topp_masked, masked_logits)
    return masked_logits


def apply_top_k_top_p_probs_and_mask(
    logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    topk_candidates: int = 0,
    *,
    apply_top_k: bool = True,
    apply_top_p: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes normalized probabilities and exact kept mask in one softmax.

    Avoids the redundant second full-vocab ``softmax`` that ``topp_mask`` +
    ``softmax(masked_logits)`` would otherwise execute on the rejection path,
    and returns the boolean kept mask so callers can sample in log-space
    without float32 FTZ underflow on peaked distributions.
    """
    if topk_candidates > 0 and (apply_top_k or apply_top_p):
        masked = apply_top_k_top_p_candidates(
            logits, top_k, top_p, topk_candidates, apply_top_p=apply_top_p
        )
        kept = (masked > MASKED_LOGIT_VALUE) & torch.isfinite(masked)
        any_kept = kept.any(dim=-1, keepdim=True)
        safe_masked = torch.where(any_kept, masked, torch.zeros_like(masked))
        probs = torch.where(
            any_kept, torch.softmax(safe_masked, dim=-1), torch.zeros_like(masked)
        )
        return probs, kept

    kept = torch.isfinite(logits)
    masked_logits = logits
    if apply_top_k:
        should_apply_topk = (top_k > 0).expand(-1, logits.shape[-1])
        topk_kept = _topk_kept_mask(logits, top_k)
        kept = torch.where(should_apply_topk, kept & topk_kept, kept)
        masked_logits = torch.where(
            should_apply_topk & ~topk_kept,
            torch.full_like(logits, MASKED_LOGIT_VALUE),
            logits,
        )

    any_kept = kept.any(dim=-1, keepdim=True)
    safe_logits = torch.where(any_kept, masked_logits, torch.zeros_like(masked_logits))
    probs = torch.where(
        any_kept, torch.softmax(safe_logits, dim=-1), torch.zeros_like(masked_logits)
    )
    if not apply_top_p:
        return probs, kept

    threshold = _prob_radix_threshold(probs, top_p.squeeze(-1)).unsqueeze(-1)
    topp_kept = (probs >= threshold) | (top_p >= 1.0)
    kept = kept & topp_kept
    kept_probs = torch.where(kept, probs, torch.zeros_like(probs))
    denom = kept_probs.sum(dim=-1, keepdim=True)
    tiny = torch.finfo(probs.dtype).tiny
    norm_probs = torch.where(denom > 0, kept_probs / denom.clamp(min=tiny), probs)
    return norm_probs, kept


def apply_top_k_top_p_probs(
    logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    topk_candidates: int = 0,
    *,
    apply_top_k: bool = True,
    apply_top_p: bool = True,
) -> torch.Tensor:
    """Computes normalized probabilities after top-k / top-p in one softmax."""
    probs, _ = apply_top_k_top_p_probs_and_mask(
        logits,
        top_k,
        top_p,
        topk_candidates,
        apply_top_k=apply_top_k,
        apply_top_p=apply_top_p,
    )
    return probs


def apply_top_k_top_p_candidates(
    logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    num_blocks: int,
    *,
    apply_top_p: bool = True,
) -> torch.Tensor:
    """Applies top-k then top-p using only the blocks with the largest maxima.

    Splits the vocab into blocks of CANDIDATE_BLOCK logits, runs
    `apply_top_k_top_p` on the `num_blocks` blocks with the largest maxima,
    and masks the full row below the smallest kept logit. Matches
    `apply_top_k_top_p` unless more than `num_blocks - k + 1` logits tie at
    the k-th largest value; float32 sums run in a different order, so a top-p
    boundary within rounding can flip. Caller must ensure active rows have
    1 <= top_k <= num_blocks // 2; rows with top_k <= 0 (padded slots) are
    returned unmasked.

    Args:
      logits: [batch, vocab_size], vocab_size a multiple of CANDIDATE_BLOCK.
      top_k: [batch, 1] integer.
      top_p: [batch, 1] float.
      num_blocks: Candidate blocks, at most vocab_size // CANDIDATE_BLOCK.
      apply_top_p: Whether any request sets top_p < 1.0.

    Returns:
      Masked logits. [batch, vocab_size]
    """
    if (
        not torch.compiler.is_compiling()
        and top_p is not None
        and bool(((top_k <= 0) & (top_p < 1.0)).any())
    ):
        raise ValueError(
            "apply_top_k_top_p_candidates needs top_k >= 1 on every row; "
            "rows with top_k <= 0 would skip top_p. Use apply_top_k_top_p."
        )
    rows, vocab_size = logits.shape
    blocks = logits.reshape(rows, vocab_size // CANDIDATE_BLOCK, CANDIDATE_BLOCK)
    block_max = blocks.amax(dim=-1)
    block_ids = torch.topk(block_max, num_blocks, dim=-1, sorted=False).indices
    candidates = torch.gather(
        blocks, 1, block_ids.unsqueeze(-1).expand(-1, -1, CANDIDATE_BLOCK)
    ).reshape(rows, num_blocks * CANDIDATE_BLOCK)
    kept = (
        apply_top_k_top_p(candidates, top_k, top_p, apply_top_p=apply_top_p)
        > MASKED_LOGIT_VALUE
    )
    inf = torch.full_like(candidates, float("inf"))
    cutoff = torch.where(kept, candidates, inf).amin(dim=-1, keepdim=True)
    masked = torch.where(
        logits >= cutoff, logits, torch.full_like(logits, MASKED_LOGIT_VALUE)
    )
    return torch.where(top_k > 0, masked, logits)


def topk_candidate_blocks(num_blocks: int, vocab_size: int) -> int:
    """`num_blocks` (TPU_SAMPLER_TOPK_CANDIDATES) if the vocabulary splits
    into at least that many whole CANDIDATE_BLOCKs, else 0."""
    if (
        num_blocks <= 0
        or vocab_size % CANDIDATE_BLOCK != 0
        or num_blocks > vocab_size // CANDIDATE_BLOCK
    ):
        return 0
    return num_blocks


def select_topk_candidates(
    top_k: torch.Tensor, num_blocks: int, grammar_mask: bool
) -> int:
    """Candidate blocks for sampling the rows with these `top_k` values, or 0.

    Candidates match the full-vocab result only when every row keeps
    1 <= top_k <= num_blocks // 2 and no grammar mask applies. With
    `num_blocks` from `topk_candidate_blocks`, a row that does not set top-k
    (it holds vocab_size, as vLLM's InputBatch stores it) never qualifies.
    """
    if num_blocks == 0 or grammar_mask:
        return 0
    if not bool(((top_k >= 1) & (top_k <= num_blocks // 2)).all()):
        return 0
    return num_blocks


def top_k_top_p_flags(no_top_k: bool, no_top_p: bool) -> tuple[bool, bool]:
    """Returns ``(apply_top_k, apply_top_p)`` for the running requests.

    Splitting the two switches lets top-p-only steps (``top_k=-1, top_p<1``)
    skip ``topk_mask``'s 32 full-vocab reductions, and top-k-only steps skip
    ``topp_mask``, while keeping bit-exact output.
    """
    return (not no_top_k, not no_top_p)


def should_apply_top_k_top_p(no_top_k: bool, no_top_p: bool) -> bool:
    """False when no request sets top-k or top-p."""
    return not (no_top_k and no_top_p)


def random_sampler_variants(num_blocks: int) -> list[tuple[int, bool, bool]]:
    """The ``(topk_candidates, apply_top_k, apply_top_p)`` graphs of the random
    sampling path, for ``num_blocks`` from ``topk_candidate_blocks``.

    ``select_topk_candidates`` and ``top_k_top_p_flags`` pick one of them per
    step, and the runner's precompiles warm each one. Candidates require
    ``top_k`` on every row, so they only run with ``apply_top_k=True``.
    """
    variants = [
        (0, True, True),
        (0, False, True),
        (0, True, False),
        (0, False, False),
    ]
    if num_blocks:
        variants.append((num_blocks, True, True))
        variants.append((num_blocks, True, False))
    return variants


def gumbel_noise_from_uniform(u: torch.Tensor) -> torch.Tensor:
    """Transforms Uniform(0, 1) draws into standard Gumbel(0, 1) variates."""
    finfo = torch.finfo(u.dtype)
    u_clamped = torch.clamp(u, min=finfo.tiny, max=1.0 - finfo.eps)
    return -torch.log(-torch.log(u_clamped))
