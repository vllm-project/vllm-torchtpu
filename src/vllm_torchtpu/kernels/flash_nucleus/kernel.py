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
"""FlashNucleus: certified single-pass LM-head sampler.

The XLA monoid backend computes the full logits once and reduces each row's
logits to a small monoid: the softmax normalizer, the argmax, and the largest
few logits of every vector lane together with a bound ``theta`` on everything
that was dropped. The sampler then draws from the candidates above ``theta``
and certifies, per row, that this is an exact draw from the top-k / top-p
distribution. Rows it cannot certify, which need a wide or flat distribution,
are recomputed from full logits a few rows at a time.

The LM head must hold the whole vocabulary: a tensor-parallel head is not
supported. On TPU the pass is a Pallas kernel fused with the LM-head matmul
when ``is_pallas_supported`` accepts the head; unsupported TPU heads and other
backends fall back to the XLA monoid.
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
from vllm_torchtpu.kernels.flash_nucleus.pallas_kernel import (
    is_pallas_supported,
    shard_monoid_pallas,
)
from vllm_torchtpu.kernels.flash_nucleus.sampler import sample_certified
from vllm_torchtpu.kernels.flash_nucleus.xla_monoid import shard_monoid_xla
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def _shard_monoid(
    x: jax.Array,
    weight: jax.Array,
    inv_temp: jax.Array,
    num_padding: jax.Array,
    config: FlashNucleusConfig,
) -> ShardMonoid:
    """Reduces the logits with Pallas on TPU when supported, with XLA elsewhere."""
    if jax.default_backend() == "tpu":
        if is_pallas_supported(x.dtype, weight.dtype, x.shape[1]):
            return shard_monoid_pallas(x, weight, inv_temp, num_padding, config=config)
        logger.warning_once(
            "FlashNucleus Pallas backend does not support x_dtype=%s, "
            "weight_dtype=%s, hidden_size=%d; falling back to XLA monoid.",
            x.dtype,
            weight.dtype,
            x.shape[1],
        )
    return shard_monoid_xla(
        project_logits(x, weight, config),
        inv_temp,
        num_padding,
        k_lane=config.k_lane,
    )


def flash_nucleus_sample(
    x: jax.Array,
    weight: jax.Array,
    params: SamplingParams,
    u_cand: jax.Array,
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
      num_padding: Scalar count of padding rows at the end of ``weight``.
      config: Static description of the head.
    """
    inv_temp = inverse_temperature(params.temperatures)
    num_rows = weight.shape[1] if config.weight_transposed else weight.shape[0]
    vocab_size = num_rows - num_padding.astype(jnp.int32).reshape(())
    monoid = _shard_monoid(x, weight, inv_temp, num_padding, config)
    fast = sample_certified(monoid, params, inv_temp, u_cand, vocab_size)
    needs_fallback = ~fast.certified
    tokens, log_probs = lax.cond(
        jnp.any(needs_fallback),
        lambda: exact_fallback(
            x,
            weight,
            params,
            inv_temp,
            fast,
            needs_fallback,
            num_padding,
            vocab_size,
            config=config,
        ),
        lambda: (fast.tokens, fast.log_probs),
    )
    return Sample(tokens=tokens, log_probs=log_probs, certified=fast.certified)
