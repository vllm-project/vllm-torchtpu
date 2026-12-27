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

import math
from collections.abc import Callable, Sequence

import torch

MASKED_LOGIT_VALUE = -1e12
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
    low_bits: int = 0,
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
      low_bits: with ``mask = 2**low_bits - 1`` and ``x`` any int32 whose low
        ``low_bits`` bits are zero: when the predicate is constant on
        ``(x, x | mask]`` for ``x >= 0`` and on ``[x, x | mask)`` for
        ``x < 0``, the low bits are decided by one call at ``x | mask``
        instead of ``low_bits`` calls (same result).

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

    for i in range(31 - low_bits):
        bit = 1 << (30 - i)
        bit_t = torch.full_like(current_bits, bit)
        midpoint = current_bits | bit
        current_bits = current_bits | torch.where(predicate(midpoint), zero, bit_t)
    if low_bits:
        # The predicate is False at `current`. For current >= 0 it is
        # constant on (current, current | mask]: the bit-by-bit steps set
        # every low bit or none. For current < 0 it is False on
        # [current, current | mask) and only the last key can be True: they
        # set every low bit, or all but bit 0.
        mask_t = torch.full_like(current_bits, (1 << low_bits) - 1)
        true_low = torch.where(current_bits < 0, mask_t - 1, zero)
        current_bits = current_bits | torch.where(
            predicate(current_bits | mask_t), true_low, mask_t
        )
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
    low_bits: int = 0,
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
    result = _int32_bsearch(batch_shape, int32_predicate, device, low_bits)
    return _monotonic_int32_to_float32(result)


def _bf16_low_bits(values: torch.Tensor) -> int:
    """TPU_SAMPLER_TOPP_BF16_COARSE: 16 when the searched predicate only
    compares the float32 threshold with bfloat16 ``values``.

    Such a predicate changes only at bfloat16 values, whose float32 patterns
    have 16 zero low bits: 17 predicate calls over the vocabulary instead of
    32, the same threshold for every input."""
    from vllm_torchtpu import envs

    if values.dtype == torch.bfloat16 and envs.TPU_SAMPLER_TOPP_BF16_COARSE:
        return 16
    return 0


# Three probes per pass cost about one while the rows fit one 8-sublane
# tile; with more rows the pass is VALU-bound and three probes cost more
# than the passes they save (f32, 12-28 rows, served v7x image).
_THREE_PROBE_MAX_ROWS = 8
_FLOAT32_MAX_BITS = 0x7F7FFFFF
_NEG_INF_BITS = -0x800000  # 0xFF800000


def _probability_threshold(
    probs: torch.Tensor,
    mass_below_p: Callable[[torch.Tensor], torch.Tensor],
    p: torch.Tensor,
    probes: int,
) -> torch.Tensor:
    """`_float32_bsearch(probs.shape[:-1], mass_below_p)` bit for bit, with
    fewer reductions over the vocabulary (TPU_SAMPLER_TOPP_SEARCH_PROBES).

    ``mass_below_p(t)`` is `topp_mask`'s predicate: the mass of ``probs``
    at or above ``t`` (float32 ``[rows]``) is below ``p``. Every call is that
    predicate, the same reduction of the same values; the search skips calls
    whose answer is known:

    - ``probs`` are softmax outputs, in ``[0, 2)``: at any ``t >= 2`` the
      mass is 0 (the predicate is ``0 < p``), and any ``t < 0`` selects what
      ``t = 0`` selects (the predicate is the first call's). So the search
      runs over ``[0, 2)``, 30 bits, after the call at ``t = 0``.
    - On bfloat16 ``probs`` the predicate changes only at bfloat16 values,
      whose float32 patterns end in 16 zero bits: the largest ``x`` with
      those bits clear and the predicate False is followed by the next
      bfloat16 value, where it is True, and every key between selects what
      that value selects. So the 16 low bits stay clear (14 calls, not 30).
    - ``probes=3`` decides two bits per step from three calls that depend
      only on the bits above them (one pass over the vocabulary for XLA to
      fuse, instead of two dependent passes), on at most
      `_THREE_PROBE_MAX_ROWS` rows; the count of False answers is the two
      bits. The bisection evaluates two of the three thresholds, the
      third (``cur | lo`` or ``cur | hi | lo``, whichever it skips) only has
      to agree with them by monotonicity: each mass is the previous one with
      some terms zeroed, which holds as long as the three reductions keep one
      summation order (rounded addition of non-negative terms is monotone).
    """
    if probes not in (1, 3):
        raise ValueError(f"probes must be 1 or 3, got {probes}")
    rows = probs.shape[:-1]
    device = probs.device
    three = probes == 3 and math.prod(rows) <= _THREE_PROBE_MAX_ROWS

    def pred(bits: torch.Tensor) -> torch.Tensor:
        return mass_below_p(bits.view(torch.float32))

    zero = torch.zeros(rows, dtype=torch.int32, device=device)
    below_at_zero = pred(zero)
    low_bits = 16 if probs.dtype == torch.bfloat16 else 0
    # Rows below p at 0 end at -inf whatever the search finds, so starting
    # them elsewhere changes no result; it makes every later call depend on
    # this one. Otherwise XLA defers this reduction into the last pass, and
    # a fused pass of four reductions sums in another order (f32, 32 rows:
    # the last two bits differed at exact-boundary p).
    cur = torch.where(below_at_zero, torch.full_like(zero, 1 << 29), zero)
    bit = 29
    while bit >= low_bits:
        if three and bit > low_bits:
            hi = torch.full_like(cur, 1 << bit)
            lo = torch.full_like(cur, 1 << (bit - 1))
            false_count = (
                (~pred(cur | lo)).to(torch.int32)
                + (~pred(cur | hi)).to(torch.int32)
                + (~pred(cur | hi | lo)).to(torch.int32)
            )
            cur = cur | (false_count << (bit - 1))
            bit -= 2
        else:
            step = torch.full_like(cur, 1 << bit)
            cur = cur | torch.where(pred(cur | step), zero, step)
            bit -= 1
    # The full search: below p already at t = 0 means below p at every
    # finite t, and it ends at -inf; never below p under 2.0 (p <= 0 or NaN)
    # means never below p at any finite t, and it ends at float32 max.
    neg_inf = torch.full_like(cur, _NEG_INF_BITS)
    f32_max = torch.full_like(cur, _FLOAT32_MAX_BITS)
    cur = torch.where(below_at_zero, neg_inf, torch.where(p > 0, cur, f32_max))
    return cur.view(torch.float32)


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

    cutoff = -_float32_bsearch(
        logits.shape[:-1], predicate, logits.device, _bf16_low_bits(logits)
    )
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
    replace_tensor = torch.full_like(logits, replace_val)
    threshold = _topp_threshold(logits, probs, p).unsqueeze(-1)
    return torch.where(probs >= threshold, logits, replace_tensor)


def _topp_threshold(
    logits: torch.Tensor, probs: torch.Tensor, p: torch.Tensor
) -> torch.Tensor:
    """`topp_mask`'s threshold per row of ``probs = softmax(logits)``.

    TPU_SAMPLER_TOPP_ROW_CHUNK: over blocks of that many rows when it
    divides the row count, each from its own softmax (the docstring's
    microbatching), so a block's probabilities stay in fast memory through
    the search; at 64 verify rows the f32 probabilities (51 MB) spill to HBM
    and every search pass re-reads them.
    A row's softmax and masses are the same reductions at either row count
    while XLA keeps their per-row order (checked on TPU at 32 vs 64 rows).
    """
    chunk = topp_row_chunk()
    rows = probs.shape[0]
    # Equal blocks only: a shorter last block would search at another row
    # count, which XLA may reduce in another order. f32 only: 64 rows of bf16
    # probabilities stay in VMEM, and blocks just add a softmax (289 -> 322 us).
    if (
        chunk
        and probs.dim() == 2
        and probs.dtype == torch.float32
        and rows > chunk
        and rows % chunk == 0
    ):
        if probs.device.type == "tpu" and _row_chunk_fence is None:
            raise RuntimeError("TPU_SAMPLER_TOPP_ROW_CHUNK needs arm_topp_row_chunks()")
        thresholds: list[torch.Tensor] = []
        for lo in range(0, rows, chunk):
            src = logits
            if thresholds and _row_chunk_fence is not None:
                # One block at a time: XLA would otherwise interleave the
                # blocks' searches and keep every block's probabilities live.
                # The fenced threshold replaces the original so the barrier
                # stays in the graph (torch.cat consumes it).
                thresholds[-1], src = _row_chunk_fence(thresholds[-1], logits)
            block = torch.softmax(src[lo : lo + chunk], dim=-1)
            thresholds.append(_rows_threshold(block, p[lo : lo + chunk]))
        return torch.cat(thresholds)
    return _rows_threshold(probs, p)


_row_chunk_fence = None


# Model opt-in (`set_topp_search`): 0 leaves TPU_SAMPLER_TOPP_ROW_CHUNK /
# TPU_SAMPLER_TOPP_SEARCH_PROBES in effect.
_TOPP_ROW_CHUNK = 0
_TOPP_SEARCH_PROBES = 0


def set_topp_search(row_chunk: int = 0, search_probes: int = 0) -> None:
    """Model opt-in (call at model build, before the runner arms the sampler):
    the top-p threshold search's row chunk and probes; 0 leaves the env var."""
    global _TOPP_ROW_CHUNK, _TOPP_SEARCH_PROBES
    _TOPP_ROW_CHUNK = max(0, int(row_chunk))
    _TOPP_SEARCH_PROBES = max(0, int(search_probes))


def topp_row_chunk() -> int:
    """`set_topp_search`'s row chunk, else TPU_SAMPLER_TOPP_ROW_CHUNK."""
    from vllm_torchtpu import envs

    return _TOPP_ROW_CHUNK or envs.TPU_SAMPLER_TOPP_ROW_CHUNK


def topp_search_probes() -> int:
    """`set_topp_search`'s probes, else TPU_SAMPLER_TOPP_SEARCH_PROBES."""
    from vllm_torchtpu import envs

    return _TOPP_SEARCH_PROBES or envs.TPU_SAMPLER_TOPP_SEARCH_PROBES


def arm_topp_row_chunks() -> None:
    """Build TPU_SAMPLER_TOPP_ROW_CHUNK's fence op eagerly, before any
    sampler graph traces (Dynamo cannot build a jax_op inside a trace)."""
    global _row_chunk_fence
    if _row_chunk_fence is None:
        from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
            optimization_barrier_pair_op,
        )

        _row_chunk_fence = optimization_barrier_pair_op()


def _rows_threshold(probs: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    zero_val = torch.zeros_like(probs)

    def predicate(threshold: torch.Tensor) -> torch.Tensor:
        threshold = threshold.unsqueeze(-1)
        probability_mass = torch.sum(
            torch.where(probs >= threshold, probs, zero_val),
            dim=-1,
        )
        return probability_mass < p

    probes = topp_search_probes()
    if _topp_kernel_applies(probs):
        return _topp_kernel_threshold(probs, p)
    if _topp_vmem_applies(probs):
        return _topp_vmem_op(probs, p.to(torch.float32))
    if probes:
        return _probability_threshold(probs, predicate, p, probes)
    return _float32_bsearch(
        probs.shape[:-1], predicate, probs.device, _bf16_low_bits(probs)
    )


_topp_vmem_op = None


def arm_topp_vmem_kernel() -> bool:
    """Register the TPU_SAMPLER_TOPP_VMEM_KERNEL op eagerly, before any
    sampler graph traces. Returns whether it is armed."""
    global _topp_vmem_op
    from vllm_torchtpu import envs

    if not (envs.TPU_SAMPLER_TOPP_VMEM_KERNEL and envs.TPU_SAMPLER_TOPP_BF16_COARSE):
        return False
    if _topp_vmem_op is not None:
        return True
    from torch_tpu._internal import pallas

    from vllm_torchtpu.layers.adapter.sample.topp_vmem import vmem_threshold
    from vllm_torchtpu.logger import init_logger

    op = pallas.jax_op("pallas::topp_vmem_threshold", vmem_threshold)
    op.register_fake(
        lambda probs, p: probs.new_empty(probs.shape[:1], dtype=torch.float32)
    )
    _topp_vmem_op = op
    init_logger(__name__).info(
        "TPU_SAMPLER_TOPP_VMEM_KERNEL: bf16 top-p threshold search in one "
        "Pallas call (XLA reduce order, same threshold)."
    )
    return True


def _topp_vmem_applies(probs: torch.Tensor) -> bool:
    """The armed TPU_SAMPLER_TOPP_VMEM_KERNEL op, on a TPU bf16
    ``[rows, vocab]`` COARSE search whose XLA reduce order is known."""
    if _topp_vmem_op is None:
        return False
    from vllm_torchtpu.layers.adapter.sample.topp_vmem import (
        SERVE_ROWS,
        xla_order_known,
    )

    return (
        probs.device.type == "tpu"
        and probs.dim() == 2
        and _bf16_low_bits(probs) == 16
        and probs.shape[0] in SERVE_ROWS
        and xla_order_known(probs.shape[0], probs.shape[1])
    )


_topp_threshold_op = None


def topp_candidate_tiers() -> tuple[int, ...]:
    """TPU_SAMPLER_TOPP_CANDIDATES as a tuple of block counts."""
    from vllm_torchtpu import envs

    raw = envs.TPU_SAMPLER_TOPP_CANDIDATES.strip()
    if not raw:
        return ()
    tiers = tuple(int(x) for x in raw.split(",") if x.strip())
    if any(t <= 0 for t in tiers) or list(tiers) != sorted(tiers):
        raise ValueError(
            f"TPU_SAMPLER_TOPP_CANDIDATES={raw!r}: increasing positive block counts"
        )
    return tiers


def arm_topp_kernel() -> bool:
    """Register the TPU_SAMPLER_TOPP_CANDIDATES op eagerly, before any
    sampler graph traces. Returns whether it is armed."""
    global _topp_threshold_op
    tiers = topp_candidate_tiers()
    if not tiers:
        return False
    if _topp_threshold_op is not None:
        return True
    import jax
    from torch_tpu._internal import pallas

    from vllm_torchtpu.layers.adapter.sample.topp_candidates import topp_threshold
    from vllm_torchtpu.logger import init_logger

    def fn(probs: jax.Array, p: jax.Array) -> jax.Array:
        return topp_threshold(probs, p, tiers)

    op = pallas.jax_op("pallas::topp_threshold_candidates", fn)
    op.register_fake(
        lambda probs, p: probs.new_empty(probs.shape[:1], dtype=torch.float32)
    )
    _topp_threshold_op = op
    init_logger(__name__).info(
        "TPU_SAMPLER_TOPP_CANDIDATES: top-p threshold from candidate tiers "
        "of %s 128-logit blocks, full bisection as the fallback.",
        ",".join(map(str, tiers)),
    )
    return True


def _topp_kernel_applies(probs: torch.Tensor) -> bool:
    """The armed TPU_SAMPLER_TOPP_CANDIDATES op, on a TPU ``[rows, vocab]``
    probability matrix whose vocab is a whole number of 128-lane tiles."""
    return (
        _topp_threshold_op is not None
        and probs.device.type == "tpu"
        and probs.dim() == 2
        and probs.shape[-1] % CANDIDATE_BLOCK == 0
    )


def _topp_kernel_threshold(probs: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """``topp_mask``'s bisection result (float32 ``[rows]``) from the
    candidate tiers (topp_candidates.py). Rows with ``p >= 1`` get an
    unspecified value; `apply_top_k_top_p` does not apply top-p to them."""
    assert _topp_threshold_op is not None
    return _topp_threshold_op(probs.to(torch.float32), p.to(torch.float32))


# `apply_top_k_top_p` on more rows than this runs in row pieces of at most
# this many rows (`arm_mask_row_chunk`); 0: whole.
_MASK_ROW_CHUNK = 0
# The pair optimization barrier that orders the pieces (built when armed on
# TPU; building a jax_op inside a traced graph fails).
_PIECE_BARRIER: list = [None]


def arm_mask_row_chunk(rows: int) -> None:
    """Run `apply_top_k_top_p` on matrices of more than ``rows`` rows as equal
    row pieces of at most ``rows`` rows, one after the other (0: whole).

    Its bisections reduce the f32 ``[rows, vocab]`` matrix ~32 times; when
    that matrix does not fit VMEM, XLA keeps it in HBM and every reduction
    reads it from there (64 rows of a 200,064 vocab: 51 MB). A piece that
    fits stays in VMEM. Each row's mask depends only on that row, so the
    result is the same. Call outside any traced graph (model load)."""
    global _MASK_ROW_CHUNK
    _MASK_ROW_CHUNK = max(0, int(rows))
    if _MASK_ROW_CHUNK and _PIECE_BARRIER[0] is None:
        try:
            from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
                optimization_barrier_pair_op,
            )

            _PIECE_BARRIER[0] = optimization_barrier_pair_op()
        except ImportError:  # no torch_tpu (CPU tests): pieces stay unordered
            pass


def _mask_row_pieces(rows: int) -> list[int]:
    """Row counts of `apply_top_k_top_p`'s pieces: whole up to
    `_MASK_ROW_CHUNK`, else the fewest equal pieces of at most that many rows
    when they are whole sublane tiles (64 rows at 48: 2 x 32), else pieces of
    `_MASK_ROW_CHUNK` rows and the rest."""
    chunk = _MASK_ROW_CHUNK
    if not chunk or rows <= chunk:
        return [rows]
    count = -(-rows // chunk)
    if rows % count == 0 and (rows // count) % 8 == 0:
        return [rows // count] * count
    return [chunk] * (rows // chunk) + ([rows % chunk] if rows % chunk else [])


def apply_top_k_top_p(
    logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    topk_candidates: int = 0,
    apply_top_k: bool = True,
) -> torch.Tensor:
    """Masks logits to the top-k values, then to the top-p mass.

    Rows with top_k <= 0 skip top-k and rows with top_p >= 1 skip top-p.
    `apply_top_k=False` drops the top-k bisection (32 reductions over the
    vocabulary) from the graph; the caller passes it only when every row has
    top_k <= 0, where the bisection's result is discarded anyway.
    With `arm_mask_row_chunk` a matrix of more rows runs in row pieces, in
    order (same values).
    """
    rows = logits.shape[0] if logits.dim() == 2 else None
    pieces = (
        _mask_row_pieces(rows)
        if type(rows) is int
        and all(t is None or t.shape[0] == rows for t in (top_k, top_p))
        else [rows]
    )
    if len(pieces) > 1:
        outs: list[torch.Tensor] = []
        start = 0
        for size in pieces:
            piece = logits[start : start + size]
            if outs and _PIECE_BARRIER[0] is not None and piece.device.type == "tpu":
                # This piece starts once the previous one is done, so only
                # one piece's f32 matrices are live at a time.
                outs[-1], piece = _PIECE_BARRIER[0](outs[-1], piece)
            outs.append(
                _apply_top_k_top_p_whole(
                    piece,
                    None if top_k is None else top_k[start : start + size],
                    None if top_p is None else top_p[start : start + size],
                    topk_candidates,
                    apply_top_k,
                )
            )
            start += size
        return torch.cat(outs, dim=0)
    return _apply_top_k_top_p_whole(
        logits, top_k, top_p, topk_candidates, apply_top_k
    )


def _apply_top_k_top_p_whole(
    logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    topk_candidates: int,
    apply_top_k: bool,
) -> torch.Tensor:
    """`apply_top_k_top_p` on all of ``logits`` at once."""
    if topk_candidates > 0:
        return apply_top_k_top_p_candidates(logits, top_k, top_p, topk_candidates)
    if apply_top_k:
        should_apply_topk = (top_k > 0).expand(-1, logits.shape[-1])
        topk_masked = topk_mask(logits, top_k, MASKED_LOGIT_VALUE)
        masked_logits = torch.where(should_apply_topk, topk_masked, logits)
    else:
        masked_logits = logits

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
