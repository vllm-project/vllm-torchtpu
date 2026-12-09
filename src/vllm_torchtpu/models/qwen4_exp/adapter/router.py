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
"""PyTorch-to-JAX bridge of the Qwen4Exp MoE router to tokamax's router top-k."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import torch
from tokamax._src.ops.router_topk import api as router_topk_api
from torch.tpu import pallas

from vllm_torchtpu.models.qwen4_exp.adapter.cache_key import hashed_op_name

assert router_topk_api.__file__ is not None
_LOGITS_RANK = 2
_OP_NAME = hashed_op_name(
    "pallas::qwen4_exp_router_topk",
    Path(router_topk_api.__file__).parent,
)


def _softmax_topk_jax(router_logits: jax.Array, k: int) -> tuple[jax.Array, jax.Array]:
    """Computes float32 softmax and selects top ``k`` experts via tokamax."""
    scores = jax.nn.softmax(router_logits.astype(jnp.float32), axis=-1)
    return router_topk_api.router_topk(scores, k)


def softmax_topk(
    router_logits: torch.Tensor, *, k: int, renormalize: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Selects the top-k experts of each token by softmax score, without a sort.

    ``torch.topk`` lowers to a sort of every expert. tokamax's router top-k
    instead runs k max-and-mask passes. It gives the same experts, except that
    ties go to the lowest expert id.

    Args:
      router_logits: [tokens, experts] router logits.
      k: Experts per token.
      renormalize: Whether a token's weights are scaled to sum to one.

    Returns:
      float32 weights and int32 expert ids, both [tokens, k].

    Raises:
      ValueError: If ``router_logits`` is not rank 2, ``tokens < 1``, or ``k`` is
        out of bounds.
    """
    if router_logits.ndim != _LOGITS_RANK:
        raise ValueError(
            f"softmax_topk expects [tokens, experts], got {router_logits.shape}"
        )
    tokens, num_experts = router_logits.shape
    # Under torch.compile and FakeTensorMode, dims can be symbolic SymInts;
    # check values only when they are concrete ints.
    if isinstance(tokens, int) and tokens < 1:
        raise ValueError(f"softmax_topk expects tokens >= 1, got {tokens}")
    if k < 1 or (isinstance(num_experts, int) and k > num_experts):
        raise ValueError(f"k must be in [1, num_experts={num_experts}], got {k}")
    weights, ids = _softmax_topk_op(router_logits, k)
    if renormalize:
        weights = weights / torch.clamp(weights.sum(dim=-1, keepdim=True), min=1e-20)
    return weights, ids


@pallas.jax_op(_OP_NAME)
def _softmax_topk_op(router_logits: jax.Array, k: int) -> tuple[jax.Array, jax.Array]:
    return _softmax_topk_jax(router_logits, k)


@_softmax_topk_op.register_fake
def _(router_logits: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = router_logits.shape[0]
    return (
        router_logits.new_empty((tokens, k), dtype=torch.float32),
        router_logits.new_empty((tokens, k), dtype=torch.int32),
    )
