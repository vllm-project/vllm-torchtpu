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
"""Sampling from a ``ShardMonoid`` with a per-row exactness certificate."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.flash_nucleus.common import (
    MASKED_LOGIT,
    SAMPLING_EPS,
    SamplingParams,
    ShardMonoid,
    gumbel_noise,
)

# Float32 slack between the certified mass and top_p. A row whose candidates
# hold less than top_p + margin of the mass goes to the exact fallback.
CERT_PROB_MARGIN = 1e-5


class CertifiedSample(NamedTuple):
    """Single-pass results; rows with ``certified`` False hold placeholders."""

    tokens: jax.Array  # [batch] int32
    log_probs: jax.Array  # [batch] float32
    ranks: jax.Array  # [batch] int32
    certified: jax.Array  # [batch] bool, the token is an exact sample
    rank_exact: jax.Array  # [batch] bool, the rank is exact


def sample_certified(
    monoid: ShardMonoid,
    params: SamplingParams,
    inv_temp: jax.Array,
    u_cand: jax.Array,
    vocab_size: jax.Array,
) -> CertifiedSample:
    """Samples each row from its candidates and reports which rows are exact.

    Let ``C`` be the candidates with logit above ``monoid.theta``. No token
    outside ``C`` has a logit above ``theta``, so ``C`` is exactly the set of
    tokens ranked ahead of everything that was dropped. A row is certified
    when its sampling support provably lies inside ``C``:

    - greedy: always (the monoid carries the global argmax);
    - top-k, with or without top-p: ``|C| >= top_k``, since the k-th largest
      logit and anything tied with it are then in ``C``;
    - top-p alone: ``C`` holds at least ``top_p`` of the probability mass;
    - pure temperature (no top-k, no top-p): never.

    Certification depends only on the logits and the parameters, never on
    the random draw, so sending the other rows to a fallback that draws afresh
    does not bias the result.

    Args:
      monoid: Monoid of the whole vocabulary.
      params: Per-row sampling parameters.
      inv_temp: ``[batch]`` inverse temperatures.
      u_cand: ``[batch, >= candidates]`` float32 uniforms in ``[0, 1)``.
      vocab_size: Number of real tokens in the vocabulary.
    """
    batch, num_cands = monoid.cand_logits.shape
    assert u_cand.shape[1] >= num_cands, (
        f"u_cand has {u_cand.shape[1]} columns for {num_cands} candidates"
    )
    rows = jnp.arange(batch)

    neg_logits, ids = lax.sort_key_val(
        -monoid.cand_logits, monoid.cand_ids, dimension=-1, is_stable=True
    )
    logits = -neg_logits
    theta = monoid.theta
    in_c = (logits > theta[:, None]) & (ids >= 0)
    nothing_dropped = theta <= MASKED_LOGIT
    # (logit - max) / T: the log of each candidate's unnormalized probability.
    shifted = (logits - monoid.max_logit[:, None]) * inv_temp[:, None]

    is_greedy = params.temperatures <= SAMPLING_EPS
    has_top_k = (params.top_k > 0) & (params.top_k < vocab_size)
    has_top_p = params.top_p < 1.0

    kth_logit = logits[rows, jnp.clip(params.top_k - 1, 0, num_cands - 1)]
    keep = in_c & (~has_top_k[:, None] | (logits >= kth_logit[:, None]))
    kept_exp = jnp.where(keep, jnp.exp(shifted), jnp.float32(0.0))
    kept_mass = jnp.sum(kept_exp, axis=-1)

    # Top-k renormalizes over the kept tokens before top-p applies; top-p
    # alone uses the global normalizer.
    normalizer = jnp.where(has_top_k, kept_mass, monoid.sum_exp)
    # An uncertified row can keep nothing; avoid 0 / 0 in its placeholder.
    normalizer = jnp.maximum(normalizer, jnp.finfo(jnp.float32).tiny)
    probs = kept_exp / normalizer[:, None]
    reaches_p = jnp.cumsum(probs, axis=-1) >= params.top_p[:, None]
    cutoff_prob = jnp.where(
        jnp.any(reaches_p, axis=-1),
        probs[rows, jnp.argmax(reaches_p, axis=-1)],
        jnp.float32(0.0),
    )
    keep = keep & (~has_top_p[:, None] | (probs >= cutoff_prob[:, None]))

    certified_top_k = nothing_dropped | (jnp.sum(in_c, axis=-1) >= params.top_k)
    certified_top_p = nothing_dropped | (
        kept_mass >= (params.top_p + CERT_PROB_MARGIN) * monoid.sum_exp
    )
    certified = is_greedy | jnp.where(
        has_top_k, certified_top_k, has_top_p & certified_top_p
    )

    choice = jnp.argmax(
        jnp.where(keep, shifted, -jnp.inf) + gumbel_noise(u_cand[:, :num_cands]),
        axis=-1,
    )
    tokens = ids[rows, choice]
    token_logits = logits[rows, choice]
    tokens = jnp.where(is_greedy, monoid.greedy_id, tokens)
    token_logits = jnp.where(is_greedy, monoid.max_logit, token_logits)

    log_probs = (token_logits - monoid.max_logit) * inv_temp - jnp.log(monoid.sum_exp)
    # Every token at or above token_logits is in C when token_logits > theta.
    ranks = jnp.sum(in_c & (logits >= token_logits[:, None]), axis=-1)
    rank_exact = nothing_dropped | (token_logits > theta)
    return CertifiedSample(
        tokens=tokens.astype(jnp.int32),
        log_probs=log_probs,
        ranks=ranks.astype(jnp.int32),
        certified=certified,
        rank_exact=rank_exact,
    )
