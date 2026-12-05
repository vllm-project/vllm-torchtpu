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
"""Quaternary (4-way) bit-sliced search for top-k and top-p masking.

Includes fast, exact algorithms for top-k masking and top-p masking on
probability distributions.
"""

from collections.abc import Callable

import torch

MASKED_LOGIT_VALUE = -1e12
SAMPLING_EPS = 1e-5
# 128 matches the native TPU (8, 128) vector tile / 128-element lane width
# and evenly divides standard padded vocabs (e.g. 248,320 = 1,940 * 128;
# 152,064 = 1,188 * 128; 128,256 = 1,002 * 128), ensuring per-block amax
# and gathers run without tail padding. At 64 blocks, candidate bisection
# evaluates 8,192 logits instead of 248,320.
CANDIDATE_BLOCK = 128


def monotonic_int_keys(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Maps floating-point values to order-preserving signed integer keys.

    Canonicalizes ``-0.0`` to ``+0.0`` so equal zero values share one key, then
    applies the IEEE-754 sign-magnitude XOR transform so signed integer order
    matches floating-point order. ``bfloat16`` inputs use exact 16-bit
    ``int16`` keys (8 quaternary rounds); ``float32`` and ``float16`` inputs
    use exact 32-bit ``int32`` keys (16 quaternary rounds; wider dtypes such
    as ``float64`` are rounded via ``.to(torch.float32)``).

    Returns:
      ``(keys, total_bits)`` where ``keys`` has shape ``x.shape`` and
      ``total_bits`` is ``16`` or ``32``.
    """
    zero = torch.zeros((), dtype=x.dtype, device=x.device)
    canon = torch.where(x == 0.0, zero, x)
    if canon.dtype == torch.bfloat16:
        bits = canon.view(torch.int16)
        flip = torch.tensor(
            torch.iinfo(torch.int16).max, dtype=torch.int16, device=bits.device
        )
        z = torch.zeros((), dtype=torch.int16, device=bits.device)
        return bits ^ torch.where(bits < 0, flip, z), 16
    bits32 = canon.to(torch.float32).view(torch.int32)
    flip32 = torch.tensor(
        torch.iinfo(torch.int32).max, dtype=torch.int32, device=bits32.device
    )
    z32 = torch.zeros((), dtype=torch.int32, device=bits32.device)
    return bits32 ^ torch.where(bits32 < 0, flip32, z32), 32


def quaternary_search_keys(
    key_dtype: torch.dtype,
    total_bits: int,
    device: torch.device,
    quarter_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Bit-sliced 4-way search over signed ``total_bits``-bit integer keys.

    Resolves 2 bits per round (``total_bits // 2`` rounds total). On each round,
    ``quarter_fn(q1, q2, q3)`` receives the three quarter thresholds and must
    return an ``int32`` tensor with values in ``{0, 1, 2, 3}`` giving how many
    of ``(q1, q2, q3)`` satisfy the monotone predicate.
    """
    num_rounds = total_bits // 2
    # Round 0 splits [-2^(B-1), 2^(B-1)-1] into four exact quarters using
    # signed constants so intermediate int32 values never overflow.
    shift0 = total_bits - 2
    j0 = quarter_fn(
        torch.tensor((-1) << shift0, dtype=key_dtype, device=device),
        torch.zeros((), dtype=key_dtype, device=device),
        torch.tensor(1 << shift0, dtype=key_dtype, device=device),
    )
    prefix = (j0 - 2) << shift0

    for r in range(1, num_rounds):
        shift = total_bits - 2 * (r + 1)
        j = quarter_fn(
            (prefix | (1 << shift)).to(key_dtype).unsqueeze(-1),
            (prefix | (2 << shift)).to(key_dtype).unsqueeze(-1),
            (prefix | (3 << shift)).to(key_dtype).unsqueeze(-1),
        )
        prefix = prefix | (j << shift)

    return prefix.to(key_dtype)


def _4way_count_search(
    keys: torch.Tensor,
    k: torch.Tensor,
    total_bits: int,
) -> torch.Tensor:
    """Bit-sliced 4-way search over signed integer keys by threshold count.

    Finds the largest signed ``theta`` per row such that
    ``count(keys >= theta) >= k`` (or ``min_key`` if fewer than ``k`` entries
    exist; ``max_key`` if ``k <= 0``). Resolves 2 bits per pass using 3 fused
    comparisons per HBM scan: 8 passes for 16-bit keys, 16 passes for 32-bit.
    """

    def _quarter(q1: torch.Tensor, q2: torch.Tensor, q3: torch.Tensor) -> torch.Tensor:
        # Pass dtype=torch.int32 explicitly so TPU VPU avoids emulated int64 sum.
        c1 = (keys >= q1).to(torch.int32).sum(dim=-1, dtype=torch.int32)
        c2 = (keys >= q2).to(torch.int32).sum(dim=-1, dtype=torch.int32)
        c3 = (keys >= q3).to(torch.int32).sum(dim=-1, dtype=torch.int32)
        return (
            (c1 >= k).to(torch.int32)
            + (c2 >= k).to(torch.int32)
            + (c3 >= k).to(torch.int32)
        )

    return quaternary_search_keys(keys.dtype, total_bits, keys.device, _quarter)


def _4way_prob_search(probs: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Bit-sliced 4-way search over probabilities in ``[0, 1]``.

    Finds the largest probability threshold ``theta`` per row such that
    ``sum(probs[probs >= theta]) >= p`` (or ``0.0`` when total probability mass
    is below ``p``). Every probability in ``[0, 1]`` has non-negative bit
    pattern below ``2^14`` (``bfloat16``: ``0x3F80 < 0x4000``) or ``2^30``
    (``float32``: ``0x3F800000 < 0x40000000``), so 7 rounds (``bfloat16``) or
    15 rounds (``float32``) of 2 bits/round are bit-exact and every
    intermediate probe stays finite in ``[0, 2)``.
    """
    is_bf16 = probs.dtype == torch.bfloat16
    total_bits = 14 if is_bf16 else 30
    zero = torch.zeros((), dtype=probs.dtype, device=probs.device)
    prefix = torch.zeros(probs.shape[:-1], dtype=torch.int32, device=probs.device)

    def _bits_to_prob(bits: torch.Tensor) -> torch.Tensor:
        if is_bf16:
            return bits.to(torch.int16).view(torch.bfloat16)
        return bits.view(torch.float32)

    for r in range(total_bits // 2):
        shift = total_bits - 2 * (r + 1)
        q1 = _bits_to_prob(prefix | (1 << shift)).unsqueeze(-1)
        q2 = _bits_to_prob(prefix | (2 << shift)).unsqueeze(-1)
        q3 = _bits_to_prob(prefix | (3 << shift)).unsqueeze(-1)
        m1 = torch.where(probs >= q1, probs, zero).sum(dim=-1)
        m2 = torch.where(probs >= q2, probs, zero).sum(dim=-1)
        m3 = torch.where(probs >= q3, probs, zero).sum(dim=-1)
        j = (
            (m1 >= p).to(torch.int32)
            + (m2 >= p).to(torch.int32)
            + (m3 >= p).to(torch.int32)
        )
        prefix = prefix | (j << shift)

    return _bits_to_prob(prefix)


def topk_mask(
    logits: torch.Tensor, k: torch.Tensor, replace_val: float = MASKED_LOGIT_VALUE
) -> torch.Tensor:
    """Sets everything to replace_val, except the top k values per batch element.

    Sharding considerations: this function does 8 (bfloat16) or 16 (float32)
    quaternary rounds (3 reductions per round) over the vocab_size axis of
    the input array. To avoid excessive latency from these reductions, ensure
    that the vocab_size axis is unsharded on input to this function. Prefer to
    shard the batch axes instead.

    Args:
      logits: Values before masking. [batch..., vocab_size]
      k: Number of values to keep per batch element. In presence of ties, more
        than k values might be returned. [batch..., 1]
      replace_val: For the masked values of logits, what to overwrite them with.

    Returns:
      masked version of logits. [batch..., vocab_size]
    """
    k_s = k.squeeze(-1).to(torch.int32)
    keys, total_bits = monotonic_int_keys(logits)
    # Exclude -inf and NaN while keeping finite values and +inf.
    valid = logits > float("-inf")
    min_key = torch.tensor(
        torch.iinfo(keys.dtype).min, dtype=keys.dtype, device=keys.device
    )
    keys_valid = torch.where(valid, keys, min_key)
    theta = _4way_count_search(keys_valid, k_s, total_bits).unsqueeze(-1)
    replace_tensor = torch.full(
        (), replace_val, dtype=logits.dtype, device=logits.device
    )
    return torch.where(valid & (keys_valid >= theta), logits, replace_tensor)


def topp_mask(
    logits: torch.Tensor, p: torch.Tensor, replace_val: float = MASKED_LOGIT_VALUE
) -> torch.Tensor:
    """Applies top-p masking to logits.

    Masks logits down to the smallest set of choices, such that the total
    probability mass is >= p. Values in this set are left as they are. All other
    values are set with `replace_val`.

    Sharding considerations: this function does softmax plus 7 (bfloat16) or
    15 (float32) quaternary rounds (3 reductions per round) over the
    vocab_size axis. Ensure that the vocab_size axis is unsharded on input to
    this function.

    Args:
      logits: Logits before masking. [batch..., vocab_size]
      p: Minimum probability mass requested. [batch..., 1]
      replace_val: For the masked values of logits, what to overwrite them with.

    Returns:
      masked version of logits. [batch..., vocab_size]
    """
    p_s = p.squeeze(-1)
    probs = torch.softmax(logits, dim=-1)
    threshold = _4way_prob_search(probs, p_s).unsqueeze(-1)
    replace_tensor = torch.full(
        (), replace_val, dtype=logits.dtype, device=logits.device
    )
    return torch.where(probs >= threshold, logits, replace_tensor)


def apply_top_k_top_p(
    logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    topk_candidates: int = 0,
) -> torch.Tensor:
    if topk_candidates > 0:
        return apply_top_k_top_p_candidates(logits, top_k, top_p, topk_candidates)
    should_apply_topk = (top_k > 0).expand(-1, logits.shape[-1])
    topk_masked = topk_mask(logits, top_k, MASKED_LOGIT_VALUE)
    masked_logits = torch.where(should_apply_topk, topk_masked, logits)

    should_apply_topp = (top_p < 1.0).expand(-1, masked_logits.shape[-1])
    topp_masked = topp_mask(masked_logits, top_p, MASKED_LOGIT_VALUE)
    return torch.where(should_apply_topp, topp_masked, masked_logits)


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
