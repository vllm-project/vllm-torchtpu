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
import os

import torch

MASKED_LOGIT_VALUE = -1e12
SAMPLING_EPS = 1e-5
_VALID_RADIX_BITS = frozenset({1, 2, 3, 4, 5})
_ONE_F32_BITS = 0x3F800000
_MAX_F32_BITS = 0x7F7FFFFF


def _radix_bits() -> int:
    """Radix width (bits resolved per reduction pass) for top-k/top-p search.

    Controlled by ``TPU_TOPK_TOPP_RADIX_BITS`` (1, 2, 3, or 4; default 1 keeps
    the original 32-step binary search). ``3`` resolves 3 bits/pass (7 masked
    reductions fused over one HBM load -> 10 passes for top-p, 11 for top-k);
    ``4`` resolves 4 bits/pass (8 passes each). All modes are IEEE-754 float32
    bit-exact with ``1``.
    """
    raw = os.environ.get("TPU_TOPK_TOPP_RADIX_BITS", "1").strip()
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"TPU_TOPK_TOPP_RADIX_BITS={raw!r}: expected one of "
            f"{sorted(_VALID_RADIX_BITS)}."
        ) from exc
    if val not in _VALID_RADIX_BITS:
        raise ValueError(
            f"TPU_TOPK_TOPP_RADIX_BITS={val}: expected one of "
            f"{sorted(_VALID_RADIX_BITS)}."
        )
    return val


def _radix_schedule(num_bits: int, radix: int) -> list[tuple[int, int]]:
    """Descending ``(shift, width)`` pairs partitioning ``[num_bits-1 .. 0]``."""
    out: list[tuple[int, int]] = []
    rem = num_bits
    while rem > 0:
        w = min(radix, rem)
        rem -= w
        out.append((rem, w))
    return out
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


def _int32_radix_bsearch(
    batch_shape: Sequence[int],
    predicate: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
    radix: int,
) -> torch.Tensor:
    """Bit-exact multi-bit radix equivalent of ``_int32_bsearch``.

    Evaluates ``(2^w - 1)`` candidate midpoints per iteration in parallel so
    XLA can multi-output-fuse all comparisons against a single HBM read of the
    logits tensor. Uses bitwise OR on cleared low bits to stay overflow-free in
    signed ``int32``.
    """
    if radix == 1:
        return _int32_bsearch(batch_shape, predicate, device)
    current_bits = torch.zeros(batch_shape, dtype=torch.int32, device=device)
    zero = torch.zeros_like(current_bits)
    sign_bit = torch.full_like(current_bits, -(1 << 31))
    current_bits = current_bits | torch.where(predicate(current_bits), sign_bit, zero)

    for shift, width in _radix_schedule(31, radix):
        num_cands = (1 << width) - 1
        # Evaluate all candidates from the same `current_bits` so XLA sees
        # independent reductions sharing the identical [batch, vocab] input.
        ok_flags = [
            (~predicate(current_bits | (m << shift))).to(torch.int32)
            for m in range(1, num_cands + 1)
        ]
        best_digit = ok_flags[0]
        for flag in ok_flags[1:]:
            best_digit = best_digit + flag
        current_bits = current_bits | (best_digit << shift)
    return current_bits


def _prob_radix_bsearch(
    probs: torch.Tensor,
    p: torch.Tensor,
    zero_val: torch.Tensor,
    radix: int,
) -> torch.Tensor:
    """Bit-exact float32 radix search for ``topp_mask`` over ``[0.0, 1.0]``.

    ``probs`` is a softmax output in ``[0, 1]``, whose IEEE-754 ``int32`` bit
    patterns lie monotonically in ``[0, 0x3F800000]`` (30 bits, never negative
    and never NaN/Inf). Resolves ``radix`` bits per pass so XLA reads ``probs``
    ``ceil(30 / radix)`` times instead of 32 (e.g. 10 for ``radix=3``, 8 for
    ``radix=4``).
    """
    batch_shape = probs.shape[:-1]
    device = probs.device
    current_bits = torch.zeros(batch_shape, dtype=torch.int32, device=device)
    for shift, width in _radix_schedule(30, radix):
        max_m = min((1 << width) - 1, _ONE_F32_BITS >> shift)
        if max_m <= 0:
            continue
        ok_flags = []
        for m in range(1, max_m + 1):
            cand_bits = current_bits | (m << shift)
            in_range = cand_bits <= _ONE_F32_BITS
            safe_bits = cand_bits.clamp(max=_ONE_F32_BITS)
            threshold = safe_bits.view(torch.float32).unsqueeze(-1)
            mass = torch.sum(
                torch.where(probs >= threshold, probs, zero_val),
                dim=-1,
            )
            ok_flags.append((in_range & (mass >= p)).to(torch.int32))
        best_digit = ok_flags[0]
        for flag in ok_flags[1:]:
            best_digit = best_digit + flag
        current_bits = current_bits | (best_digit << shift)
    # Match _float32_bsearch on degenerate p <= 0 (where mass >= p for all
    # finite float32, returning FLT_MAX so probs >= FLT_MAX masks everything).
    max_f32 = torch.full_like(current_bits, _MAX_F32_BITS)
    result_bits = torch.where(p <= 0.0, max_f32, current_bits)
    return result_bits.view(torch.float32)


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
    radix = _radix_bits()
    result = _int32_radix_bsearch(batch_shape, int32_predicate, device, radix)
    return _monotonic_int32_to_float32(result)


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
    k = k.squeeze(-1)

    def predicate(threshold: torch.Tensor) -> torch.Tensor:
        # Search negated logits so the predicate is monotonic increasing.
        neg_threshold = (-threshold).unsqueeze(-1)
        count_gt = torch.sum((logits > neg_threshold).to(torch.int32), dim=-1)
        return count_gt >= k

    cutoff = -_float32_bsearch(logits.shape[:-1], predicate, logits.device)
    cutoff = cutoff.unsqueeze(-1)
    replace_tensor = torch.full_like(logits, replace_val)
    return torch.where(logits >= cutoff, logits, replace_tensor)


def topp_mask(
    logits: torch.Tensor, p: torch.Tensor, replace_val: float = MASKED_LOGIT_VALUE
) -> torch.Tensor:
    """Applies top-p masking to logits.

    Masks logits down to the smallest set of choices, such that the total
    probability mass is >= p. Values in this set are left as they are. All other
    values are set with `replace_val`.

    Sharding considerations: this function does 33 reductions over the
    vocab_size axis of the input array. To avoid excessive latency from these
    reductions, you should ensure that the vocab_size axis is unsharded on input
    to this function. Prefer to shard the batch axes instead.

    Scratchpad memory considerations: this function is most efficient if the
    entire input array can fit in a fast memory tier. To help ensure this, you
    may wish to split the batch axes into microbatches and the microbatches in a
    sequential loop.

    Args:
      logits: Logits before masking. [batch..., vocab_size]
      p: Minimum probability mass requested. [batch..., 1]
      replace_val: For the masked values of logits, what to overwrite them with.

    Returns:
      masked version of logits. [batch..., vocab_size]
    """
    p = p.squeeze(-1)
    probs = torch.softmax(logits, dim=-1)
    zero_val = torch.zeros_like(probs)
    replace_tensor = torch.full_like(logits, replace_val)

    radix = _radix_bits()
    if radix > 1:
        threshold = _prob_radix_bsearch(probs, p, zero_val, radix)
    else:
        def predicate(threshold: torch.Tensor) -> torch.Tensor:
            threshold = threshold.unsqueeze(-1)
            probability_mass = torch.sum(
                torch.where(probs >= threshold, probs, zero_val),
                dim=-1,
            )
            return probability_mass < p

        threshold = _float32_bsearch(logits.shape[:-1], predicate, logits.device)
    threshold = threshold.unsqueeze(-1)
    return torch.where(probs >= threshold, logits, replace_tensor)


def apply_top_k_top_p(
    logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    topk_candidates: int = 0,
    apply_topk: bool = True,
    apply_topp: bool = True,
) -> torch.Tensor:
    if topk_candidates > 0:
        return apply_top_k_top_p_candidates(logits, top_k, top_p, topk_candidates)
    masked_logits = logits
    if apply_topk:
        should_apply_topk = (top_k > 0).expand(-1, masked_logits.shape[-1])
        topk_masked = topk_mask(masked_logits, top_k, MASKED_LOGIT_VALUE)
        masked_logits = torch.where(should_apply_topk, topk_masked, masked_logits)
    if apply_topp:
        should_apply_topp = (top_p < 1.0).expand(-1, masked_logits.shape[-1])
        topp_masked = topp_mask(masked_logits, top_p, MASKED_LOGIT_VALUE)
        masked_logits = torch.where(should_apply_topp, topp_masked, masked_logits)
    return masked_logits


def apply_top_k_top_p_candidates(
    logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    num_blocks: int,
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
    kept = apply_top_k_top_p(candidates, top_k, top_p) > MASKED_LOGIT_VALUE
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


def should_apply_top_k_top_p(no_top_k: bool, no_top_p: bool) -> bool:
    """False when no request sets top-k or top-p.

    Skipping `apply_top_k_top_p` is then bit-exact: every row reaches the
    sampler with top_k == 0 and top_p == 1.0, where its `torch.where` calls
    return the unmasked logits unchanged.
    """
    return not (no_top_k and no_top_p)


def random_sampler_variants(num_blocks: int) -> list[tuple[int, bool]]:
    """The (topk_candidates, apply_topk_topp) graphs of the random sampling
    path, for `num_blocks` from `topk_candidate_blocks`.

    `select_topk_candidates` and `should_apply_top_k_top_p` pick one of them
    per step, and the runner's precompiles warm each one. Candidates need
    top-k on every row, so they never run without top-k/top-p.
    """
    variants = [(0, True), (0, False)]
    if num_blocks:
        variants.append((num_blocks, True))
    return variants


def gumbel_noise_from_uniform(u: torch.Tensor) -> torch.Tensor:
    """Transforms Uniform(0, 1) draws into standard Gumbel(0, 1) variates."""
    finfo = torch.finfo(u.dtype)
    u_clamped = torch.clamp(u, min=finfo.tiny, max=1.0 - finfo.eps)
    return -torch.log(-torch.log(u_clamped))


def _sharded_radix_bits() -> int:
    """Radix width for vocab-parallel top-k/top-p search (default >= 4).

    Uses ``TPU_SHARDED_TOPP_RADIX_BITS`` when set; otherwise ``max(_radix_bits(), 4)``
    so vocab-parallel radix search packs candidate masses into 8 all-reduces
    (radix=4) or 6 all-reduces (radix=5) instead of 30 single-bit collectives.
    """
    raw = os.environ.get("TPU_SHARDED_TOPP_RADIX_BITS", "").strip()
    if raw:
        try:
            val = int(raw)
        except ValueError as exc:
            raise ValueError(
                f"TPU_SHARDED_TOPP_RADIX_BITS={raw!r}: expected one of "
                f"{sorted(_VALID_RADIX_BITS)}."
            ) from exc
        if val not in _VALID_RADIX_BITS:
            raise ValueError(
                f"TPU_SHARDED_TOPP_RADIX_BITS={val}: expected one of "
                f"{sorted(_VALID_RADIX_BITS)}."
            )
        return val
    return max(_radix_bits(), 4)


def _default_tp_all_reduce_sum(x: torch.Tensor) -> torch.Tensor:
    from vllm.distributed.communication_op import tensor_model_parallel_all_reduce

    return tensor_model_parallel_all_reduce(x)


def _default_tp_all_gather(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    from vllm.distributed.communication_op import tensor_model_parallel_all_gather

    return tensor_model_parallel_all_gather(x, dim=dim)


def _sharded_fast_coll() -> bool:
    """Opt-in fast collectives for vocab-parallel top-p/argmax (default off).

    When ``TPU_SHARDED_TOPP_FAST_COLL=1``:
      1. ``sharded_top_k_top_p_probs`` reuses the global max already gathered by
         ``sharded_argmax_with_ids`` inside ``sharded_softmax`` when
         ``apply_topk=False`` (eliminating 1 collective per verify call; 0-ULP
         exact because division by ``temperature + eps > 0`` is monotonic).
      2. When a runtime ``rank_mask`` (``bool[1, tp_size, 1]``) is supplied,
         ``sharded_argmax_with_ids`` exchanges ``(max_f32, global_id_f32)`` via
         masked ``all_reduce_sum`` instead of ``all_gather`` (halves collective
         latency on 16c/TP=32 while keeping exact lowest-ID tie breaking for all
         vocabs ``<= 2^24``).
    """
    return os.environ.get("TPU_SHARDED_TOPP_FAST_COLL", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _sharded_argmax_and_max(
    local_scores: torch.Tensor,
    vocab_start: torch.Tensor,
    tp_size: int,
    *,
    fast_coll: bool | None = None,
    rank_mask: torch.Tensor | None = None,
    all_reduce_sum: Callable[[torch.Tensor], torch.Tensor] | None = None,
    all_gather: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact vocab-parallel argmax (lowest global ID on ties) + global max."""
    ar = _default_tp_all_reduce_sum if all_reduce_sum is None else all_reduce_sum
    ag = _default_tp_all_gather if all_gather is None else all_gather
    use_fast = _sharded_fast_coll() if fast_coll is None else bool(fast_coll)
    scores_f32 = local_scores.to(torch.float32)
    shard_max, shard_rel = torch.max(scores_f32, dim=-1, keepdim=True)
    shard_gid = shard_rel.to(torch.int32) + vocab_start.to(torch.int32)
    if use_fast and rank_mask is not None:
        pair_f32 = torch.cat([shard_max, shard_gid.to(torch.float32)], dim=-1)
        zero = torch.zeros((), dtype=torch.float32, device=pair_f32.device)
        local_buf = torch.where(rank_mask, pair_f32.unsqueeze(1), zero)
        gathered = ar(local_buf)
        all_max = gathered[..., 0]
        all_gid = gathered[..., 1].to(torch.int32)
    else:
        pair = torch.cat([shard_max.view(torch.int32), shard_gid], dim=-1)
        gathered = ag(pair, -1).view(pair.shape[0], tp_size, 2)
        all_max = gathered[..., 0].view(torch.float32)
        all_gid = gathered[..., 1]
    best_rank = torch.argmax(all_max, dim=-1, keepdim=True)
    best_gid = torch.gather(all_gid, -1, best_rank).squeeze(-1)
    global_max = torch.gather(all_max, -1, best_rank)
    return best_gid, global_max


def sharded_argmax_with_ids(
    local_scores: torch.Tensor,
    vocab_start: torch.Tensor,
    tp_size: int,
    *,
    fast_coll: bool | None = None,
    rank_mask: torch.Tensor | None = None,
    all_reduce_sum: Callable[[torch.Tensor], torch.Tensor] | None = None,
    all_gather: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact vocab-parallel argmax with lowest-global-ID tie breaking.

    Exchanges one ``(max, global_id)`` pair per rank via ``all_gather`` (or
    masked ``all_reduce_sum`` when ``TPU_SHARDED_TOPP_FAST_COLL=1`` and a
    runtime ``rank_mask`` is supplied). Because shards are ordered by ascending
    ``vocab_start``, ``torch.argmax(all_max, dim=-1)`` breaks cross-shard ties
    identically to full-vocab ``torch.argmax``.
    """
    best_gid, _ = _sharded_argmax_and_max(
        local_scores,
        vocab_start,
        tp_size,
        fast_coll=fast_coll,
        rank_mask=rank_mask,
        all_reduce_sum=all_reduce_sum,
        all_gather=all_gather,
    )
    return best_gid


def sharded_softmax(
    local_logits_f32: torch.Tensor,
    *,
    all_reduce_sum: Callable[[torch.Tensor], torch.Tensor] | None = None,
    all_gather: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
    precomputed_global_max: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact vocab-parallel softmax over ``f32[B, V_shard]`` logits.

    Uses ``all_gather`` on ``f32[B, 1]`` shard maxima (or reuses
    ``precomputed_global_max`` when provided) and one ``all_reduce_sum`` on
    ``f32[B, 1]`` shard normalizers. Padding columns marked ``-inf`` receive
    exact ``0.0`` probability.
    """
    ar = _default_tp_all_reduce_sum if all_reduce_sum is None else all_reduce_sum
    ag = _default_tp_all_gather if all_gather is None else all_gather
    if precomputed_global_max is not None:
        global_max = precomputed_global_max
    else:
        local_max = local_logits_f32.max(dim=-1, keepdim=True).values
        all_max = ag(local_max, -1)
        global_max = all_max.max(dim=-1, keepdim=True).values
    safe_gmax = torch.where(
        torch.isfinite(global_max), global_max, torch.zeros_like(global_max)
    )
    local_exp = torch.exp(local_logits_f32 - safe_gmax)
    local_sum = local_exp.sum(dim=-1, keepdim=True)
    global_sum = ar(local_sum)
    return local_exp / global_sum.clamp(min=torch.finfo(torch.float32).tiny)


def sharded_prob_radix_bsearch(
    local_probs: torch.Tensor,
    p: torch.Tensor,
    zero_val: torch.Tensor,
    radix: int,
    *,
    all_reduce_sum: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Bit-exact vocab-parallel float32 radix search for ``top_p`` over ``[0, 1]``.

    Packs all ``(2^w - 1)`` candidate probability masses into a single
    ``f32[B, max_m]`` ``all_reduce_sum`` per radix pass (8 tiny collectives at
    ``radix=4``, 6 at ``radix=5``, 10 at ``radix=3``) so the full ``[B, V]``
    distribution is never gathered across TP ranks.
    """
    ar = _default_tp_all_reduce_sum if all_reduce_sum is None else all_reduce_sum
    batch_shape = local_probs.shape[:-1]
    device = local_probs.device
    current_bits = torch.zeros(batch_shape, dtype=torch.int32, device=device)

    for shift, width in _radix_schedule(30, radix):
        max_m = min((1 << width) - 1, _ONE_F32_BITS >> shift)
        if max_m <= 0:
            continue
        in_ranges: list[torch.Tensor] = []
        local_masses: list[torch.Tensor] = []
        for m in range(1, max_m + 1):
            cand_bits = current_bits | (m << shift)
            in_ranges.append(cand_bits <= _ONE_F32_BITS)
            safe_bits = cand_bits.clamp(max=_ONE_F32_BITS)
            threshold = safe_bits.view(torch.float32).unsqueeze(-1)
            local_masses.append(
                torch.sum(
                    torch.where(local_probs >= threshold, local_probs, zero_val),
                    dim=-1,
                )
            )
        global_masses = ar(torch.stack(local_masses, dim=-1))
        ok_flags = [
            (in_ranges[m - 1] & (global_masses[..., m - 1] >= p)).to(torch.int32)
            for m in range(1, max_m + 1)
        ]
        best_digit = ok_flags[0]
        for flag in ok_flags[1:]:
            best_digit = best_digit + flag
        current_bits = current_bits | (best_digit << shift)
    max_f32 = torch.full_like(current_bits, _MAX_F32_BITS)
    result_bits = torch.where(p <= 0.0, max_f32, current_bits)
    return result_bits.view(torch.float32)


def sharded_topk_mask(
    local_logits: torch.Tensor,
    k: torch.Tensor,
    replace_val: float = MASKED_LOGIT_VALUE,
    *,
    radix: int | None = None,
    all_reduce_sum: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Bit-exact vocab-parallel ``topk_mask`` via packed multi-bit radix search.

    Counts per-shard elements strictly exceeding each candidate threshold in
    ``float32`` (exact for all integer counts ``<= 2^24 = 16,777,216``) and
    reduces all ``(2^w - 1)`` candidates per pass in one ``all_reduce_sum``.
    Preserves ``-inf`` vocab-padding columns.
    """
    ar = _default_tp_all_reduce_sum if all_reduce_sum is None else all_reduce_sum
    r = _sharded_radix_bits() if radix is None else radix
    k_f32 = k.squeeze(-1).to(torch.float32)
    batch_shape = local_logits.shape[:-1]
    device = local_logits.device
    current_bits = torch.zeros(batch_shape, dtype=torch.int32, device=device)
    zero_bits = torch.zeros_like(current_bits)
    sign_bit = torch.full_like(current_bits, -(1 << 31))
    exponent_bits = torch.full_like(current_bits, (1 << 31) - (1 << 23))

    # Sign bit pass (bit 31): cand = 0 corresponds to float32 +0.0 (finite).
    local_cnt0 = (local_logits > -0.0).to(torch.float32).sum(dim=-1, keepdim=True)
    global_cnt0 = ar(local_cnt0).squeeze(-1)
    current_bits = current_bits | torch.where(global_cnt0 >= k_f32, sign_bit, zero_bits)

    for shift, width in _radix_schedule(31, r):
        num_cands = (1 << width) - 1
        fp_bits_list: list[torch.Tensor] = []
        is_finite_list: list[torch.Tensor] = []
        local_cnts: list[torch.Tensor] = []
        for m in range(1, num_cands + 1):
            cand = current_bits | (m << shift)
            fp_bits = _monotonic_int32_to_float32_bit_pattern(cand)
            is_finite = (fp_bits & exponent_bits) != exponent_bits
            safe_fp = torch.where(is_finite, fp_bits, zero_bits)
            neg_thresh = (-safe_fp.view(torch.float32)).unsqueeze(-1)
            local_cnts.append(
                (local_logits > neg_thresh).to(torch.float32).sum(dim=-1)
            )
            fp_bits_list.append(fp_bits)
            is_finite_list.append(is_finite)
        global_cnts = ar(torch.stack(local_cnts, dim=-1))
        ok_flags: list[torch.Tensor] = []
        for m in range(1, num_cands + 1):
            pred = torch.where(
                is_finite_list[m - 1],
                global_cnts[..., m - 1] >= k_f32,
                fp_bits_list[m - 1] >= 0,
            )
            ok_flags.append((~pred).to(torch.int32))
        best_digit = ok_flags[0]
        for flag in ok_flags[1:]:
            best_digit = best_digit + flag
        current_bits = current_bits | (best_digit << shift)

    cutoff = -_monotonic_int32_to_float32(current_bits).unsqueeze(-1)
    replace_tensor = torch.full_like(local_logits, replace_val)
    masked = torch.where(local_logits >= cutoff, local_logits, replace_tensor)
    return torch.where(torch.isneginf(local_logits), local_logits, masked)


def sharded_top_k_top_p_probs(
    local_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    vocab_start: torch.Tensor,
    tp_size: int,
    *,
    temperature_eps: float = 1e-9,
    apply_topk: bool = True,
    apply_topp: bool = True,
    radix: int | None = None,
    rank_mask: torch.Tensor | None = None,
    fast_coll: bool | None = None,
    all_reduce_sum: Callable[[torch.Tensor], torch.Tensor] | None = None,
    all_gather: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact vocab-parallel temperature + top-k + top-p probabilities & argmax.

    Args:
      local_logits: ``[B, V_shard]`` shard logits with vocab padding already
        masked to ``-inf``.
      temperatures: ``[B, 1]`` per-row temperatures.
      top_k: ``[B, 1]`` integer top-k limits (``<= 0`` disables per row).
      top_p: ``[B, 1]`` float top-p thresholds (``>= 1.0`` disables per row).
      vocab_start: ``int32`` device scalar holding this rank's starting global
        vocab ID (rank-invariant XLA input).
      tp_size: Tensor-parallel world size.
      rank_mask: Optional runtime ``bool[1, tp_size, 1]`` mask for this rank
        enabling masked ``all_reduce_sum`` argmax when ``fast_coll`` is on.
      fast_coll: Override ``TPU_SHARDED_TOPP_FAST_COLL`` (default env flag).

    Returns:
      ``(local_target_probs [B, V_shard] float32, greedy_ids [B] int32)``.
    """
    ar = _default_tp_all_reduce_sum if all_reduce_sum is None else all_reduce_sum
    ag = _default_tp_all_gather if all_gather is None else all_gather
    use_fast = _sharded_fast_coll() if fast_coll is None else bool(fast_coll)
    greedy_ids, global_max_raw = _sharded_argmax_and_max(
        local_logits,
        vocab_start,
        tp_size,
        fast_coll=use_fast,
        rank_mask=rank_mask,
        all_reduce_sum=ar,
        all_gather=ag,
    )
    denom = temperatures.to(torch.float32) + temperature_eps
    scaled_logits = local_logits.to(torch.float32) / denom
    is_pad = torch.isneginf(scaled_logits)
    masked_logits = scaled_logits
    if apply_topk:
        should_apply_topk = (top_k > 0).expand(-1, masked_logits.shape[-1])
        topk_masked = sharded_topk_mask(
            masked_logits,
            top_k,
            MASKED_LOGIT_VALUE,
            radix=radix,
            all_reduce_sum=ar,
        )
        masked_logits = torch.where(should_apply_topk, topk_masked, masked_logits)
        masked_logits = torch.where(is_pad, scaled_logits, masked_logits)
    precomputed_gmax = (global_max_raw / denom) if (use_fast and not apply_topk) else None
    local_probs = sharded_softmax(
        masked_logits,
        all_reduce_sum=ar,
        all_gather=ag,
        precomputed_global_max=precomputed_gmax,
    )
    if apply_topp:
        p = top_p.squeeze(-1).to(torch.float32)
        zero_val = torch.zeros_like(local_probs)
        r = _sharded_radix_bits() if radix is None else radix
        threshold = sharded_prob_radix_bsearch(
            local_probs, p, zero_val, r, all_reduce_sum=ar
        )
        kept = torch.where(local_probs >= threshold.unsqueeze(-1), local_probs, zero_val)
        kept_sum = ar(kept.sum(dim=-1, keepdim=True))
        tiny = torch.finfo(torch.float32).tiny
        topp_probs = torch.where(
            kept_sum > 0.0, kept / kept_sum.clamp(min=tiny), local_probs
        )
        should_apply_topp = top_p < 1.0
        local_probs = torch.where(should_apply_topp, topp_probs, local_probs)
    return local_probs, greedy_ids
