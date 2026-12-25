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
"""Shard monoid computed by XLA from materialized shard logits.

The reference implementation: the Pallas kernel is tested against it, and
``flash_nucleus_sample`` uses it off TPU.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.flash_nucleus.common import (
    INT32_MAX,
    LANE_WIDTH,
    MASKED_LOGIT,
    ShardMonoid,
)


def shard_monoid_xla(
    logits: jax.Array,
    inv_temp: jax.Array,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    *,
    k_lane: int,
) -> ShardMonoid:
    """Reduces ``[batch, shard_vocab]`` float32 logits to a ``ShardMonoid``.

    Token ``j`` belongs to lane ``j % LANE_WIDTH``. Each lane keeps its
    ``k_lane`` largest logits as candidates; ``theta`` is the largest logit any
    lane dropped.

    Args:
      logits: Shard logits; the last ``num_padding`` columns are padding.
      inv_temp: ``[batch]`` inverse temperatures.
      vocab_start: Global token id of column 0.
      num_padding: Number of trailing padding columns.
      k_lane: Candidates kept per lane.
    """
    batch, shard_vocab = logits.shape
    vocab_start = vocab_start.astype(jnp.int32).reshape(())
    num_tokens = jnp.int32(shard_vocab) - num_padding.astype(jnp.int32).reshape(())
    columns = jnp.arange(shard_vocab, dtype=jnp.int32)
    is_token = columns < num_tokens
    has_token = num_tokens > 0
    z = jnp.where(is_token, logits, jnp.float32(MASKED_LOGIT))

    max_logit = jnp.max(z, axis=-1)
    exp_terms = jnp.exp((z - max_logit[:, None]) * inv_temp[:, None])
    sum_exp = jnp.sum(jnp.where(is_token, exp_terms, jnp.float32(0.0)), axis=-1)
    greedy_id = jnp.where(
        has_token, jnp.argmax(z, axis=-1).astype(jnp.int32) + vocab_start, INT32_MAX
    )

    # [batch, lane, stripe], with enough stripes for top_k to return one
    # dropped value per lane.
    num_stripes = max(-(-shard_vocab // LANE_WIDTH), k_lane + 1)
    lanes = jnp.pad(
        z,
        ((0, 0), (0, num_stripes * LANE_WIDTH - shard_vocab)),
        constant_values=MASKED_LOGIT,
    ).reshape(batch, num_stripes, LANE_WIDTH)
    top_logits, top_stripes = lax.top_k(lanes.transpose(0, 2, 1), k_lane + 1)
    cand_logits = top_logits[:, :, :k_lane].reshape(batch, LANE_WIDTH * k_lane)
    lane_ids = jnp.arange(LANE_WIDTH, dtype=jnp.int32)[None, :, None]
    cand_columns = top_stripes[:, :, :k_lane].astype(jnp.int32) * LANE_WIDTH + lane_ids
    cand_ids = jnp.where(
        cand_logits > MASKED_LOGIT,
        cand_columns.reshape(batch, LANE_WIDTH * k_lane) + vocab_start,
        -1,
    )
    theta = jnp.max(top_logits[:, :, k_lane], axis=-1)

    return ShardMonoid(
        max_logit=max_logit,
        sum_exp=sum_exp,
        theta=theta,
        greedy_id=greedy_id,
        cand_logits=cand_logits,
        cand_ids=cand_ids,
    )
