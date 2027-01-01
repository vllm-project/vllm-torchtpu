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
        ``low_bits`` bits are zero: when ``predicate(INT32_MIN)`` is False and
        the predicate is constant on ``(x, x | mask]`` for ``x >= 0`` and on
        ``[x, x | mask)`` for ``x < 0``, the low bits are decided by one call
        at ``x | mask`` instead of ``low_bits`` calls (same result).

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


# The bfloat16 total order as int32 keys u in [0, 2**16): u < 2**15 are the
# negative patterns (u = 0 is the most negative NaN, 2**15 - 1 is -0.0), the
# rest the positive ones. Keys outside [-inf, +inf] are clamped to it.
_BF16_KEYS_NEG_INF = 0x007F
_BF16_KEYS_POS_INF = 0xFF80


def _bf16_key_value(u: torch.Tensor) -> torch.Tensor:
    """The bfloat16 value of order key ``u`` (int32), as float32."""
    u = u.clamp(_BF16_KEYS_NEG_INF, _BF16_KEYS_POS_INF)
    negative = u < (1 << 15)
    magnitude = torch.where(negative, (1 << 15) - 1 - u, u - (1 << 15))
    value = (magnitude << 16).view(torch.float32)
    return torch.where(negative, -value, value)


def _logit_threshold(
    probs: torch.Tensor,
    order: torch.Tensor,
    mass_below_p: Callable[[torch.Tensor], torch.Tensor],
    p: torch.Tensor,
    probes: int,
) -> torch.Tensor:
    """A threshold whose `topp_mask` mask ``probs >= t`` is the one of
    `_float32_bsearch(probs.shape[:-1], mass_below_p)`, searched over the 2**16
    bfloat16 values of ``order`` instead of the float32 bits of ``probs``
    (TPU_SAMPLER_TOPP_LOGIT_SEARCH).

    ``probs`` must be one non-decreasing function of ``order`` per row (the
    softmax of bfloat16 logits scaled by a positive temperature, with or
    without top-k's masking of the smallest), and ``mass_below_p(mask)`` is
    `topp_mask`'s predicate on the kept set ``mask``: the mass of ``probs``
    where it holds is below ``p``. Every kept set ``{probs >= t}`` the
    bisection tests is then a set ``{order >= v}`` for a bfloat16 ``v``, and
    the reduction is the same one over the same values, so the search finds
    the largest such ``v`` whose mass is not below ``p`` in 16 steps instead
    of 30. The bisection's threshold is the smallest probability it keeps,
    which keeps every element of that probability, also those under ``v``:
    the result is that minimum over ``{order >= v}`` (one more pass, a min,
    whatever its order). Rows below ``p`` at every ``v`` get the minimum of
    the row and keep all of it, as the bisection's -inf does; rows with
    ``p <= 0`` or NaN get float32 max, as the bisection does.
    ``probes=3`` decides two bits per pass on at most `_THREE_PROBE_MAX_ROWS`
    rows (`_probability_threshold`).
    """
    if probes not in (1, 3):
        raise ValueError(f"probes must be 1 or 3, got {probes}")
    if order.dtype != torch.bfloat16:
        raise ValueError(f"the order must be bfloat16, got {order.dtype}")
    rows = probs.shape[:-1]
    three = probes == 3 and math.prod(rows) <= _THREE_PROBE_MAX_ROWS

    def kept(u: torch.Tensor) -> torch.Tensor:
        return order >= _bf16_key_value(u).to(order.dtype).unsqueeze(-1)

    def pred(u: torch.Tensor) -> torch.Tensor:
        return mass_below_p(kept(u))

    cur = torch.zeros(rows, dtype=torch.int32, device=probs.device)
    zero = torch.zeros_like(cur)
    bit = 15
    while bit >= 0:
        if three and bit > 0:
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
    inf = torch.full_like(probs, float("inf"))
    smallest_kept = torch.where(kept(cur), probs, inf).amin(dim=-1)
    f32_max = torch.full_like(smallest_kept, torch.finfo(torch.float32).max)
    return torch.where(p > 0, smallest_kept, f32_max)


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
    logits: torch.Tensor,
    p: torch.Tensor,
    replace_val: float = MASKED_LOGIT_VALUE,
    order: torch.Tensor | None = None,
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
      order: Optional bfloat16 values of which logits are a non-decreasing
        function per row (`_logit_threshold`). [batch..., vocab_size]

    Returns:
      masked version of logits. [batch..., vocab_size]
    """
    p = p.squeeze(-1)
    probs = torch.softmax(logits, dim=-1)
    replace_tensor = torch.full_like(logits, replace_val)
    threshold = _topp_threshold(logits, probs, p, order).unsqueeze(-1)
    return torch.where(probs >= threshold, logits, replace_tensor)


def _topp_threshold(
    logits: torch.Tensor,
    probs: torch.Tensor,
    p: torch.Tensor,
    order: torch.Tensor | None = None,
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
    from vllm_torchtpu import envs

    chunk = envs.TPU_SAMPLER_TOPP_ROW_CHUNK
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
            # No order: beside a block's f32 probabilities it moves the search
            # out of VMEM (two 32-row blocks of 200064: 407 -> 555 us).
            thresholds.append(_rows_threshold(block, p[lo : lo + chunk]))
        return torch.cat(thresholds)
    return _rows_threshold(probs, p, order)


_row_chunk_fence = None


def arm_topp_row_chunks() -> None:
    """Build TPU_SAMPLER_TOPP_ROW_CHUNK's fence op eagerly, before any
    sampler graph traces (Dynamo cannot build a jax_op inside a trace)."""
    global _row_chunk_fence
    if _row_chunk_fence is None:
        from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
            optimization_barrier_pair_op,
        )

        _row_chunk_fence = optimization_barrier_pair_op()


def _rows_threshold(
    probs: torch.Tensor, p: torch.Tensor, order: torch.Tensor | None = None
) -> torch.Tensor:
    from vllm_torchtpu import envs

    zero_val = torch.zeros_like(probs)

    def mass_below_p(kept: torch.Tensor) -> torch.Tensor:
        probability_mass = torch.sum(torch.where(kept, probs, zero_val), dim=-1)
        return probability_mass < p

    def predicate(threshold: torch.Tensor) -> torch.Tensor:
        return mass_below_p(probs >= threshold.unsqueeze(-1))

    probes = envs.TPU_SAMPLER_TOPP_SEARCH_PROBES
    if _topp_kernel_applies(probs):
        return _topp_kernel_threshold(probs, p)
    if _topp_vmem_applies(probs):
        assert _topp_vmem_op is not None
        return _topp_vmem_op(probs, p.to(torch.float32))
    if order is not None and envs.TPU_SAMPLER_TOPP_LOGIT_SEARCH:
        return _logit_threshold(probs, order, mass_below_p, p, probes or 1)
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

    if not envs.TPU_SAMPLER_TOPP_VMEM_KERNEL:
        return False
    from vllm_torchtpu.logger import init_logger

    if not envs.TPU_SAMPLER_TOPP_BF16_COARSE:
        init_logger(__name__).warning(
            "TPU_SAMPLER_TOPP_VMEM_KERNEL requires TPU_SAMPLER_TOPP_BF16_COARSE=1; "
            "keeping XLA top-p search."
        )
        return False
    if _topp_vmem_op is not None:
        return True
    import jax
    from torch_tpu._internal import pallas

    from vllm_torchtpu.kernels import topp_vmem

    if not topp_vmem.is_supported_tpu_chip():
        init_logger(__name__).warning(
            "TPU_SAMPLER_TOPP_VMEM_KERNEL: XLA reduce-order table is verified "
            "only on TPU v7x; keeping XLA top-p search."
        )
        return False

    def fn(probs: jax.Array, p: jax.Array) -> jax.Array:
        return topp_vmem.vmem_threshold(probs, p)

    op = pallas.jax_op("pallas::topp_vmem_threshold", fn)
    op.register_fake(
        lambda probs, p: probs.new_empty(probs.shape[:1], dtype=torch.float32)
    )
    _topp_vmem_op = op
    init_logger(__name__).info(
        "TPU_SAMPLER_TOPP_VMEM_KERNEL: bf16 top-p threshold search in one "
        "Pallas call (TPU v7x XLA reduce order, same threshold)."
    )
    return True


def _topp_vmem_applies(probs: torch.Tensor) -> bool:
    """The armed TPU_SAMPLER_TOPP_VMEM_KERNEL op, on a TPU bf16
    ``[rows, vocab]`` COARSE search whose XLA reduce order is known."""
    if _topp_vmem_op is None:
        return False
    from vllm_torchtpu.kernels.topp_vmem import (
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


def apply_top_k_top_p(
    logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    topk_candidates: int = 0,
    apply_top_k: bool = True,
    order: torch.Tensor | None = None,
) -> torch.Tensor:
    """Masks logits to the top-k values, then to the top-p mass.

    Rows with top_k <= 0 skip top-k and rows with top_p >= 1 skip top-p.
    `apply_top_k=False` drops the top-k bisection (32 reductions over the
    vocabulary) from the graph; the caller passes it only when every row has
    top_k <= 0, where the bisection's result is discarded anyway. `order`:
    see `topp_mask` (top-k keeps a top set of logits, so the masked logits
    stay a non-decreasing function of it).
    """
    if topk_candidates > 0:
        return apply_top_k_top_p_candidates(logits, top_k, top_p, topk_candidates)
    if apply_top_k:
        should_apply_topk = (top_k > 0).expand(-1, logits.shape[-1])
        topk_masked = topk_mask(logits, top_k, MASKED_LOGIT_VALUE)
        masked_logits = torch.where(should_apply_topk, topk_masked, logits)
    else:
        masked_logits = logits

    should_apply_topp = (top_p < 1.0).expand(-1, masked_logits.shape[-1])
    topp_masked = topp_mask(masked_logits, top_p, MASKED_LOGIT_VALUE, order)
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
