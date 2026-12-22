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
"""Types and primitives shared by the FlashNucleus kernels."""

from __future__ import annotations

import dataclasses
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.typing import DTypeLike

LANE_WIDTH = 128
# Candidates kept per lane. Frequency-ordered vocabularies put common tokens
# at nearby ids, so several of a row's top tokens can share a lane.
DEFAULT_K_LANE = 4
SAMPLING_EPS = 1e-5
INT32_MAX = int(jnp.iinfo(jnp.int32).max)
# Stands in for "no logit". Finite, so the online softmax can subtract two of
# them and get 0 rather than NaN.
MASKED_LOGIT = -1e30

_THREEFRY_ROTATIONS = (13, 15, 26, 6, 17, 29, 16, 24)
_THREEFRY_PARITY = 0x1BD11BDA
_THREEFRY_ROUNDS = 20


@dataclasses.dataclass(frozen=True)
class FlashNucleusConfig:
    """Static description of an LM head, fixed when the kernel is traced.

    Attributes:
      weight_transposed: The weight is ``[hidden, vocab]`` instead of
        ``[vocab, hidden]``.
      logit_dtype: Dtype the reference LM head produces logits in. Logits are
        accumulated in float32 and rounded to this dtype.
      scale: Multiplier applied to the logits.
      soft_cap: If set, logits are squashed to ``soft_cap * tanh(z / soft_cap)``
        before scaling.
      k_lane: Candidates kept per vector lane.
    """

    weight_transposed: bool
    logit_dtype: DTypeLike
    scale: float = 1.0
    soft_cap: float | None = None
    k_lane: int = DEFAULT_K_LANE

    def __post_init__(self) -> None:
        assert self.k_lane >= 1, f"k_lane must be >= 1, got {self.k_lane}"
        assert self.scale > 0.0, f"scale must be > 0, got {self.scale}"
        assert self.soft_cap is None or self.soft_cap > 0.0, (
            f"soft_cap must be > 0, got {self.soft_cap}"
        )


class SamplingParams(NamedTuple):
    """Per-row sampling parameters, each ``[batch]``."""

    temperatures: jax.Array  # float32; <= SAMPLING_EPS means greedy
    top_k: jax.Array  # int32; <= 0 or >= vocab size disables top-k
    top_p: jax.Array  # float32; >= 1 disables top-p
    seed0: jax.Array  # uint32
    seed1: jax.Array  # uint32
    need_rank: jax.Array  # bool; the row's rank must be exact


class ShardMonoid(NamedTuple):
    """Summary of each row's logits after one pass over the LM head.

    Every token whose logit is greater than ``theta`` appears among the
    candidates; ``theta`` is the largest logit that was dropped.
    """

    max_logit: jax.Array  # [batch] float32
    sum_exp: jax.Array  # [batch] float32, sum of exp((logit - max_logit) / T)
    theta: jax.Array  # [batch] float32
    greedy_id: jax.Array  # [batch] int32, lowest id attaining max_logit
    cand_logits: jax.Array  # [batch, candidates] float32
    cand_ids: jax.Array  # [batch, candidates] int32, -1 for empty slots


class Sample(NamedTuple):
    """Sampled token per row, each field ``[batch]``.

    ``certified`` is False for the rows that were resampled from full logits
    because the single pass could not prove its draw exact.
    """

    tokens: jax.Array  # int32
    log_probs: jax.Array  # float32, log softmax(logits / T)[token]
    # int32, count of logits >= the token's logit. Exact where ``need_rank``
    # is set; elsewhere it may miss dropped logits and is a lower bound.
    ranks: jax.Array
    certified: jax.Array  # bool


def inverse_temperature(temperatures: jax.Array) -> jax.Array:
    """``1 / T`` per row, and 1 for greedy rows."""
    is_greedy = temperatures <= SAMPLING_EPS
    return jnp.where(is_greedy, jnp.float32(1.0), jnp.float32(1.0) / temperatures)


def num_candidates(k_lane: int = DEFAULT_K_LANE) -> int:
    """Candidates per row the sampler draws from: ``k_lane`` of every lane."""
    return k_lane * LANE_WIDTH


def threefry_uniform(
    seed0: jax.Array, seed1: jax.Array, counter0: jax.Array, counter1: jax.Array
) -> jax.Array:
    """Threefry-2x32-20 keyed by the seeds; float32 uniform in ``[0, 1)``."""

    def rotate_left(x: jax.Array, bits: int) -> jax.Array:
        return (x << jnp.uint32(bits)) | (x >> jnp.uint32(32 - bits))

    k0 = seed0.astype(jnp.uint32)
    k1 = seed1.astype(jnp.uint32)
    keys = (k0, k1, k0 ^ k1 ^ jnp.uint32(_THREEFRY_PARITY))
    x0 = counter0.astype(jnp.uint32) + k0
    x1 = counter1.astype(jnp.uint32) + k1
    for r in range(_THREEFRY_ROUNDS):
        x0 = x0 + x1
        x1 = rotate_left(x1, _THREEFRY_ROTATIONS[r % 8]) ^ x0
        if r % 4 == 3:
            injection = r // 4 + 1
            x0 = x0 + keys[injection % 3]
            x1 = x1 + keys[(injection + 1) % 3] + jnp.uint32(injection)
    # The top 23 bits become the mantissa of a float in [1, 2).
    mantissa = (x0 >> jnp.uint32(9)) | jnp.uint32(0x3F800000)
    return lax.bitcast_convert_type(mantissa, jnp.float32) - jnp.float32(1.0)


def gumbel_noise(uniform: jax.Array) -> jax.Array:
    """Standard Gumbel variates from float32 uniforms in ``[0, 1)``."""
    u = jnp.maximum(uniform, jnp.finfo(jnp.float32).tiny)
    return -jnp.log(-jnp.log(u))


def round_to_dtype(z: jax.Array, dtype: DTypeLike) -> jax.Array:
    """Rounds float32 ``z`` to the values representable in ``dtype``.

    XLA folds ``z.astype(dtype).astype(float32)`` away; ``reduce_precision``
    is the op it keeps.
    """
    info = jnp.finfo(dtype)
    if info.bits >= 32:
        return z
    return lax.reduce_precision(z, exponent_bits=info.nexp, mantissa_bits=info.nmant)


def lm_head_matmul(
    x: jax.Array, weight: jax.Array, *, weight_transposed: bool
) -> jax.Array:
    """LM-head logits accumulated in float32.

    ``x @ weight.T`` for a ``[vocab, hidden]`` weight, ``x @ weight`` for a
    transposed ``[hidden, vocab]`` one.
    """
    dims = (((1,), (0,)), ((), ())) if weight_transposed else (((1,), (1,)), ((), ()))
    if x.dtype == jnp.float32 or weight.dtype == jnp.float32:
        # The default MXU precision truncates float32 operands to bfloat16.
        return lax.dot_general(
            x.astype(jnp.float32),
            weight.astype(jnp.float32),
            dims,
            precision=lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
    return lax.dot_general(x, weight, dims, preferred_element_type=jnp.float32)


def project_logits(
    x: jax.Array, weight: jax.Array, config: FlashNucleusConfig
) -> jax.Array:
    """LM-head logits as float32 values representable in ``logit_dtype``."""
    z = lm_head_matmul(x, weight, weight_transposed=config.weight_transposed)
    return postprocess_logits(z, config)


def postprocess_logits(z: jax.Array, config: FlashNucleusConfig) -> jax.Array:
    """Rounds float32 matmul output to ``logit_dtype``; applies soft-cap and scale.

    Reproduces bit for bit what vLLM's ``LogitsProcessor``
    (``z / cap``, ``tanh``, ``* cap``, ``* scale``, each in the logits dtype)
    evaluates to once compiled for TPU: the division by a constant becomes a
    multiplication by its rounded reciprocal, and consecutive multiplications
    by constants fold into one.
    """
    dtype = jnp.dtype(config.logit_dtype)

    def constant(value: float) -> float:
        return float(np.asarray(value, dtype=dtype))

    z = round_to_dtype(z, dtype)
    gain = constant(config.scale)
    if config.soft_cap is not None:
        cap = constant(config.soft_cap)
        z = round_to_dtype(z * jnp.float32(constant(1.0 / cap)), dtype)
        z = round_to_dtype(jnp.tanh(z), dtype)
        gain = constant(cap * gain)
    if gain != 1.0:
        z = round_to_dtype(z * jnp.float32(gain), dtype)
    return z
