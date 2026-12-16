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
"""FlashNucleus: sample from an LM head without materializing all logits.

One pass over the LM head reduces each row's logits to a small monoid: the
softmax normalizer, the argmax, and the largest few logits of every vector
lane together with a bound ``theta`` on everything that was dropped. The
sampler then draws from the candidates above ``theta`` and certifies, per row,
that this is an exact draw from the top-k / top-p distribution. Rows it cannot
certify, which need a wide or flat distribution, are recomputed from full
logits a few rows at a time.

The LM head must hold the whole vocabulary: a tensor-parallel head is not
supported. On TPU the pass is a Pallas kernel fused with the LM-head matmul,
which needs a head ``is_pallas_supported`` accepts.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.flash_nucleus.common import (
    FlashNucleusConfig,
    Sample,
    SamplingParams,
    ShardMonoid,
    inverse_temperature,
    project_logits,
)
from vllm_torchtpu.kernels.flash_nucleus.fallback import exact_fallback
from vllm_torchtpu.kernels.flash_nucleus.pallas_kernel import shard_monoid_pallas
from vllm_torchtpu.kernels.flash_nucleus.sampler import sample_certified
from vllm_torchtpu.kernels.flash_nucleus.xla_monoid import shard_monoid_xla


def _shard_monoid(
    x: jax.Array,
    weight: jax.Array,
    inv_temp: jax.Array,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    config: FlashNucleusConfig,
) -> ShardMonoid:
    """Reduces the logits with the Pallas kernel on TPU, with XLA elsewhere."""
    if jax.default_backend() == "tpu":
        return shard_monoid_pallas(
            x, weight, inv_temp, vocab_start, num_padding, config=config
        )
    return shard_monoid_xla(
        project_logits(x, weight, config),
        inv_temp,
        vocab_start,
        num_padding,
        k_lane=config.k_lane,
    )


def flash_nucleus_sample(
    x: jax.Array,
    weight: jax.Array,
    params: SamplingParams,
    u_cand: jax.Array,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    *,
    config: FlashNucleusConfig,
) -> Sample:
    """Samples one token per row from ``softmax(lm_head(x) / T)`` under top-k / top-p.

    A row at pure temperature (no top-k, ``top_p >= 1``) is exact but slow: it
    is always recomputed from full logits.

    Args:
      x: ``[batch, hidden]`` final hidden states.
      weight: LM-head weight, ``[vocab, hidden]`` (or transposed, see
        ``config``).
      params: Per-row sampling parameters.
      u_cand: ``[batch, >= num_candidates(k_lane)]`` float32 uniforms in
        ``[0, 1)``.
      vocab_start: Scalar token id of the first row of ``weight``.
      num_padding: Scalar count of padding rows at the end of ``weight``.
      config: Static description of the head.
    """
    inv_temp = inverse_temperature(params.temperatures)
    num_rows = weight.shape[1] if config.weight_transposed else weight.shape[0]
    vocab_size = num_rows - num_padding.astype(jnp.int32).reshape(())
    monoid = _shard_monoid(x, weight, inv_temp, vocab_start, num_padding, config)
    fast = sample_certified(monoid, params, inv_temp, u_cand, vocab_size)
    needs_fallback = ~fast.certified | (params.need_rank & ~fast.rank_exact)
    tokens, log_probs, ranks = lax.cond(
        jnp.any(needs_fallback),
        lambda: exact_fallback(
            x,
            weight,
            params,
            inv_temp,
            fast,
            needs_fallback,
            vocab_start,
            num_padding,
            vocab_size,
            config=config,
        ),
        lambda: (fast.tokens, fast.log_probs, fast.ranks),
    )
    return Sample(
        tokens=tokens, log_probs=log_probs, ranks=ranks, certified=fast.certified
    )
