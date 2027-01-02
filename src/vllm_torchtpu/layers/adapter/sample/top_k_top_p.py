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
"""Top-k and top-p masking by quaternary (4-way) search over float bits.

Each search round probes three thresholds in one pass over the vocabulary and
resolves two bits of the cutoff: 8 rounds for top-k and 7 for top-p on
``bfloat16``, 16 and 15 on ``float32``.
"""

from collections.abc import Callable

import torch

MASKED_LOGIT_VALUE = -1e12
SAMPLING_EPS = 1e-5
# 128 matches the native TPU (8, 128) vector tile / 128-element lane width
# and evenly divides standard padded vocabs (e.g. 248,320 = 1,940 * 128;
# 152,064 = 1,188 * 128; 128,256 = 1,002 * 128), ensuring per-block amax
# and gathers run without tail padding. At 64 blocks, the candidate search
# evaluates 8,192 logits instead of 248,320.
CANDIDATE_BLOCK = 128


def monotonic_int_keys(x: torch.Tensor) -> torch.Tensor:
    """Maps floats to signed integer keys with the same ordering.

    ``-0.0`` and ``+0.0`` share one key. ``bfloat16`` maps to ``int16``; every
    other dtype is converted to ``float32`` and maps to ``int32``.
    """
    if x.dtype == torch.bfloat16:
        bits = x.contiguous().view(torch.int16)
        neg_zero = -(1 << 15)
    else:
        bits = x.to(torch.float32).contiguous().view(torch.int32)
        neg_zero = -(1 << 31)
    # Canonicalize -0.0 in integer space so OpenXLA AlgebraicSimplifier cannot
    # fold away float canonicalization.
    bits = torch.where(bits == neg_zero, 0, bits)
    # IEEE-754 is sign-magnitude: flipping the magnitude bits of negative
    # values makes two's-complement order match float order.
    magnitude_mask = torch.iinfo(bits.dtype).max
    return torch.where(bits < 0, bits ^ magnitude_mask, bits)


def quaternary_search(
    key_dtype: torch.dtype,
    device: torch.device,
    count_passing: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    magnitude_bits: int | None = None,
) -> torch.Tensor:
    """Finds the largest key satisfying a monotone predicate, 2 bits per round.

    Args:
      key_dtype: Signed integer dtype of the keys.
      device: Device for the probe thresholds.
      count_passing: Receives three ascending thresholds (scalars in the first
        round, ``[batch, 1]`` afterwards) and returns per row how many of them
        satisfy the predicate, as ``int32`` in ``{0, 1, 2, 3}``. The predicate
        must hold for every key up to some cutoff and fail above it.
      magnitude_bits: Restricts the search to ``[0, 2**magnitude_bits)``. By
        default the whole signed range of ``key_dtype`` is searched.

    Returns:
      ``[batch]`` keys in ``key_dtype``; the smallest searched key for rows
      where no probe passes.
    """
    signed = magnitude_bits is None
    num_bits = torch.iinfo(key_dtype).bits if signed else magnitude_bits
    assert num_bits % 2 == 0 and num_bits <= torch.iinfo(key_dtype).bits

    # A signed search starts two quarters below zero. Probing -2^shift, 0 and
    # 2^shift directly keeps every intermediate value inside int32.
    first_quarter = -2 if signed else 0
    shift = num_bits - 2
    probes = [
        torch.full((), (first_quarter + i) << shift, dtype=key_dtype, device=device)
        for i in (1, 2, 3)
    ]
    prefix = (count_passing(*probes) + first_quarter) << shift
    for shift in range(num_bits - 4, -1, -2):
        probes = [
            (prefix | (i << shift)).to(key_dtype).unsqueeze(-1) for i in (1, 2, 3)
        ]
        prefix = prefix | (count_passing(*probes) << shift)
    return prefix.to(key_dtype)


def _num_passing(
    pass1: torch.Tensor, pass2: torch.Tensor, pass3: torch.Tensor
) -> torch.Tensor:
    return pass1.to(torch.int32) + pass2.to(torch.int32) + pass3.to(torch.int32)


def _kth_largest_key(keys: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Largest ``theta`` per row with ``count(keys >= theta) >= k``.

    Rows with fewer than ``k`` keys return the minimum key.
    """

    def has_k_at_or_above(probe: torch.Tensor) -> torch.Tensor:
        # torch.sum promotes to int64 unless told otherwise; counts fit int32.
        return (keys >= probe).sum(dim=-1, dtype=torch.int32) >= k

    def count_passing(
        q1: torch.Tensor, q2: torch.Tensor, q3: torch.Tensor
    ) -> torch.Tensor:
        return _num_passing(
            has_k_at_or_above(q1), has_k_at_or_above(q2), has_k_at_or_above(q3)
        )

    return quaternary_search(keys.dtype, keys.device, count_passing)


def _kth_largest_key_sorted(keys: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Largest ``theta`` per row with ``count(keys >= theta) >= k`` via ``torch.topk``.

    Bitwise identical to ``_kth_largest_key`` on every boundary (``k <= 0``, ``k > w``).
    """
    w = keys.shape[-1]
    desc = torch.topk(keys.to(torch.int32), w, dim=-1, largest=True, sorted=True).values
    idx = (k.to(torch.int64) - 1).clamp(min=0, max=w - 1).unsqueeze(-1)
    v = torch.gather(desc, -1, idx).squeeze(-1).to(keys.dtype)
    hi = torch.iinfo(keys.dtype).max
    lo = torch.iinfo(keys.dtype).min
    return torch.where(k <= 0, hi, torch.where(k > w, lo, v))


def _nucleus_threshold(probs: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Largest ``theta`` per row with ``sum(probs[probs >= theta]) >= p``.

    Rows whose total mass is below ``p`` return ``0.0``. A probability is at
    most ``1.0``, whose bit pattern (``0x3F80`` in ``bfloat16``,
    ``0x3F800000`` in ``float32``) lies below ``2**14`` / ``2**30``, so the
    search covers only that many magnitude bits.
    """
    if probs.dtype == torch.bfloat16:
        key_dtype, float_dtype, magnitude_bits = torch.int16, torch.bfloat16, 14
    else:
        key_dtype, float_dtype, magnitude_bits = torch.int32, torch.float32, 30
    zero = torch.zeros((), dtype=probs.dtype, device=probs.device)

    def has_mass_at_or_above(probe: torch.Tensor) -> torch.Tensor:
        threshold = probe.view(float_dtype)
        return torch.where(probs >= threshold, probs, zero).sum(dim=-1) >= p

    def count_passing(
        q1: torch.Tensor, q2: torch.Tensor, q3: torch.Tensor
    ) -> torch.Tensor:
        return _num_passing(
            has_mass_at_or_above(q1),
            has_mass_at_or_above(q2),
            has_mass_at_or_above(q3),
        )

    return quaternary_search(
        key_dtype, probs.device, count_passing, magnitude_bits=magnitude_bits
    ).view(float_dtype)


def topk_mask(
    logits: torch.Tensor,
    k: torch.Tensor,
    replace_val: float = MASKED_LOGIT_VALUE,
    *,
    sorted_cutoff: bool = False,
) -> torch.Tensor:
    """Sets everything to replace_val, except the top k values per batch element.

    Sharding considerations: every search round reduces over the vocab_size
    axis, so keep that axis unsharded on input and shard the batch axes
    instead.

    Args:
      logits: Values before masking. [batch..., vocab_size]
      k: Number of values to keep per batch element. In presence of ties, more
        than k values might be returned. [batch..., 1]
      replace_val: For the masked values of logits, what to overwrite them with.
      sorted_cutoff: When True, compute the k-th key via a single descending
        ``torch.topk`` instead of quaternary search (bitwise identical).

    Returns:
      masked version of logits. [batch..., vocab_size]
    """
    keys = monotonic_int_keys(logits)
    # -inf and NaN never count towards k and are always masked.
    valid = logits > float("-inf")
    keys = torch.where(valid, keys, torch.iinfo(keys.dtype).min)
    k_i32 = k.squeeze(-1).to(torch.int32)
    if sorted_cutoff:
        theta = _kth_largest_key_sorted(keys, k_i32).unsqueeze(-1)
    else:
        theta = _kth_largest_key(keys, k_i32).unsqueeze(-1)
    replace_tensor = torch.full(
        (), replace_val, dtype=logits.dtype, device=logits.device
    )
    return torch.where(valid & (keys >= theta), logits, replace_tensor)


def topp_mask(
    logits: torch.Tensor, p: torch.Tensor, replace_val: float = MASKED_LOGIT_VALUE
) -> torch.Tensor:
    """Applies top-p masking to logits.

    Masks logits down to the smallest set of choices, such that the total
    probability mass is >= p. Values in this set are left as they are. All other
    values are set with `replace_val`.

    Sharding considerations: the softmax and every search round reduce over
    the vocab_size axis, so keep that axis unsharded on input.

    Args:
      logits: Logits before masking. [batch..., vocab_size]
      p: Minimum probability mass requested. [batch..., 1]
      replace_val: For the masked values of logits, what to overwrite them with.

    Returns:
      masked version of logits. [batch..., vocab_size]
    """
    probs = torch.softmax(logits, dim=-1)
    threshold = _nucleus_threshold(probs, p.squeeze(-1)).unsqueeze(-1)
    replace_tensor = torch.full(
        (), replace_val, dtype=logits.dtype, device=logits.device
    )
    return torch.where(probs >= threshold, logits, replace_tensor)


def apply_top_k_top_p(
    logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    topk_candidates: int = 0,
    *,
    sorted_cutoff: bool = False,
) -> torch.Tensor:
    if topk_candidates > 0:
        return apply_top_k_top_p_candidates(logits, top_k, top_p, topk_candidates)
    should_apply_topk = (top_k > 0).expand(-1, logits.shape[-1])
    topk_masked = topk_mask(
        logits, top_k, MASKED_LOGIT_VALUE, sorted_cutoff=sorted_cutoff
    )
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
    # TODO(https://github.com/google-pytorch/torch_tpu/issues/7812): remove the
    # clamp and -inf restore once compiled TPU topk+gather handles -inf blocks.
    floor = torch.finfo(logits.dtype).min
    blocks = logits.reshape(
        rows, vocab_size // CANDIDATE_BLOCK, CANDIDATE_BLOCK
    ).clamp_min(floor)
    block_max = blocks.amax(dim=-1)
    block_ids = torch.topk(block_max, num_blocks, dim=-1, sorted=False).indices
    candidates = torch.gather(
        blocks, 1, block_ids.unsqueeze(-1).expand(-1, -1, CANDIDATE_BLOCK)
    ).reshape(rows, num_blocks * CANDIDATE_BLOCK)
    candidates = torch.where(
        candidates != floor, candidates, torch.full_like(candidates, float("-inf"))
    )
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


def apply_temperature_fp32(
    logits: torch.Tensor, temperatures: torch.Tensor
) -> torch.Tensor:
    """Scale logits by temperatures in float32, leaving greedy rows at scale 1."""
    temps = temperatures.to(torch.float32)
    safe = torch.where(temps <= SAMPLING_EPS, 1.0, temps)
    return logits.to(torch.float32) / safe


def sample_masked(
    logits: torch.Tensor,
    scaled_logits: torch.Tensor,
    temperatures: torch.Tensor,
    u: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    topk_candidates: int,
    apply_topk_topp: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a mixed greedy/random batch with Gumbel-max and return masked logits."""
    if apply_topk_topp:
        masked_logits = apply_top_k_top_p(scaled_logits, top_k, top_p, topk_candidates)
    else:
        masked_logits = scaled_logits
    noisy_logits = masked_logits + gumbel_noise_from_uniform(u)
    is_greedy = temperatures <= SAMPLING_EPS
    final_logits = torch.where(is_greedy, logits.to(noisy_logits.dtype), noisy_logits)
    return torch.argmax(final_logits, dim=-1, keepdim=True), masked_logits
