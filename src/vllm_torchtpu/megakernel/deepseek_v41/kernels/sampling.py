# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Temperature sampling inside the head: upstream vLLM's counter-based draws.

A sampled row draws its token by Gumbel-max over the vocab-sharded logits,
``argmax_v(logit_v / T + g(seed, position, v))``, with upstream vLLM's noise
(``v1/worker/gpu/sample/gumbel.py``): ``g`` is ``-log(-log(1 - u))`` of the
uniform ``u`` of ``murmur3_hash32(seed, position, v)``, the ``log(1 - u)``
taken by a series below 0.25 so the winning tail keeps the 32-bit
resolution. The noise of a token depends on its vocabulary id, not on the
rank holding it, so every rank's shard draws its part of one noise vector
and the head's ``(max, id)`` exchange picks the sample. A seed and a
position fix the draw: a seeded request is reproducible.

The per-row inputs of the head (:func:`row_table`) are one ``[rows, 128]``
int32 table: lane 0 ``1 / T`` (FP32 bits; 0 = greedy), lane 1 the noise key
(:func:`noise_key`, the hash state after the seed and the position), lane 2
the token excluded from the draw (-1: none; a DSpark row's rejected draft:
the residual of a one-hot draft is the target with that token removed),
lane 3 the acceptance uniform (FP32 bits; <= 0: no test). In a head that
tests (``HeadSpec.tests``: DSpark with real acceptance) a row with an
acceptance uniform takes its excluded token when ``log p_T(token) > log u``
(upstream's probability-ratio test of a one-hot draft). A step's
``sample_mode`` is 1 when any of its rows samples (the host knows), else 0:
the head's greedy loop.

Every function works on int32 arrays with wrapping arithmetic (the uint32
hash bits), in XLA and in a Pallas TPU kernel.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import lax

F32, I32, U32 = jnp.float32, jnp.int32, jnp.uint32
LANES = 128
# Lanes of the head's per-row table.
INV_T, KEY, EXCLUDE, ACCEPT_U = 0, 1, 2, 3
# The head's tile loops: greedy (a step of greedy rows: ``sample_mode`` 0),
# sampled, sampled with the acceptance statistics (a testing head).
GREEDY, SAMPLED, TESTED = 0, 1, 2
# murmur3 constants as int32 (two's complement of the uint32 values).
_C1 = np.int32(0xCC9E2D51 - (1 << 32))
_C2 = np.int32(0x1B873593)
_C3 = np.int32(0xE6546B64 - (1 << 32))
_F1 = np.int32(0x85EBCA6B - (1 << 32))
_F2 = np.int32(0xC2B2AE35 - (1 << 32))
_HI = np.float32(1.52587890625e-05)  # 2**-16
_LO = np.float32(2.3283064365386963e-10)  # 2**-32
_ONE_MINUS_FLOOR = np.float32(5.960464477539063e-08)  # 2**-24


def _srl(x, shift: int):
    return lax.shift_right_logical(x, jnp.full_like(x, shift))


def _rotl(x, shift: int):
    return (x << shift) | _srl(x, 32 - shift)


def _mix(h, key):
    key = _rotl(key * _C1, 15) * _C2
    return _rotl(h ^ key, 13) * np.int32(5) + _C3


def _fmix(h):
    h = (h ^ _srl(h, 16)) * _F1
    h = (h ^ _srl(h, 13)) * _F2
    return h ^ _srl(h, 16)


def noise_key(seed_lo, seed_hi, position):
    """The hash state after a request's seed (two 32-bit words) and a row's
    position (``murmur3_hash32``'s prefix, domain 0), int32."""
    seed_lo, seed_hi, position = (
        jnp.asarray(x).astype(I32) for x in (seed_lo, seed_hi, position)
    )
    h = _mix(jnp.zeros_like(seed_lo), seed_lo)
    h = _mix(h, seed_hi)
    return _mix(h, position)


def uniform(key, token):
    """``murmur3_uniform32``: the (0, 1) uniform of ``token`` (int32 ids)
    under ``key`` (:func:`noise_key`)."""
    h = _fmix(_mix(key, token) ^ np.int32(16))
    high = _srl(h, 16).astype(F32)
    low = (h & np.int32(0xFFFF)).astype(F32)
    return high * _HI + (low + np.float32(0.5)) * _LO


def gumbel(key, token):
    """Upstream's FP32 Gumbel noise ``-log(-log(1 - u))`` of ``token``."""
    u = uniform(key, token)
    series = np.float32(1.0 / 8.0)
    for degree in range(7, 0, -1):
        series = np.float32(1.0 / degree) + u * series
    log_complement = jnp.where(
        u < np.float32(0.25),
        -u * series,
        jnp.log(jnp.maximum(np.float32(1.0) - u, _ONE_MINUS_FLOOR)),
    )
    return -jnp.log(-log_complement)


def _umulhi(a, b):
    """High 32 bits of the uint32 products ``a * b``."""
    a_lo, a_hi = a & 0xFFFF, a >> 16
    b_lo, b_hi = b & 0xFFFF, b >> 16
    low, middle_a, middle_b = a_lo * b_lo, a_hi * b_lo, a_lo * b_hi
    carry = (low >> 16) + (middle_a & 0xFFFF) + (middle_b & 0xFFFF)
    return a_hi * b_hi + (middle_a >> 16) + (middle_b >> 16) + (carry >> 16)


def philox_uniform(seed_lo, seed_hi, offset):
    """Triton's ``tl.rand(seed, offset)`` clamped above zero (upstream's
    ``tl_rand32(seed, offset, includes_zero=False)``, its acceptance
    uniform), FP32. XLA only (uint32 arithmetic)."""
    k0 = jnp.asarray(seed_lo).astype(U32)
    k1 = jnp.asarray(seed_hi).astype(U32)
    c0 = jnp.asarray(offset).astype(U32)
    c0, k0, k1 = jnp.broadcast_arrays(c0, k0, k1)
    c1 = c2 = c3 = jnp.zeros_like(c0)
    round_a, round_b = U32(0xD2511F53), U32(0xCD9E8D57)
    for _ in range(10):
        old_c0, old_c2 = c0, c2
        c0 = _umulhi(round_b, old_c2) ^ c1 ^ k0
        c2 = _umulhi(round_a, old_c0) ^ c3 ^ k1
        c1, c3 = round_b * old_c2, round_a * old_c0
        k0, k1 = k0 + U32(0x9E3779B9), k1 + U32(0xBB67AE85)
    bits = lax.bitcast_convert_type(c0, I32)
    bits = jnp.where(bits < 0, -bits - 1, bits)
    smallest = np.float32(4.6566127342e-10)
    return jnp.maximum(bits.astype(F32) * smallest, smallest)


def request_lanes(sampling, requests: int) -> np.ndarray:
    """Host side: ``[requests, 4]`` int32 per request slot (the op's
    sampling operand): ``1 / T`` as FP32 bits (0 = greedy), the seed's low
    and high words, 0. ``sampling``: ``(temperature, seed)`` per live
    request (temperature <= 0: greedy); the rest of the slots are greedy."""
    out = np.zeros((requests, 4), np.int32)
    for b, (temperature, seed) in enumerate(sampling):
        if temperature <= 0:
            continue
        out[b, INV_T] = np.float32(1.0 / float(temperature)).view(np.int32)
        bits = int(seed) & ((1 << 64) - 1)
        out[b, 1] = np.uint32(bits & 0xFFFFFFFF).view(np.int32)
        out[b, 2] = np.uint32(bits >> 32).view(np.int32)
    return out


def row_table(inv_t_bits, key, exclude, accept_u, rows: int):
    """The head's ``[rows, 128]`` int32 table from per-row int32 / FP32
    vectors; rows past theirs are zero (greedy: a greedy row reads no other
    lane)."""
    accept_bits = lax.bitcast_convert_type(jnp.asarray(accept_u, F32), I32)
    columns = jnp.stack(
        [jnp.asarray(c, I32) for c in (inv_t_bits, key, exclude, accept_bits)],
        axis=1,
    )
    return jnp.pad(columns, ((0, rows - columns.shape[0]), (0, LANES - 4)))
