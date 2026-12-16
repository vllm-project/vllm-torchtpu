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
"""TorchTPU bridge for the FlashNucleus sampling kernel.

``build_op`` registers the op at model load, since a jax op cannot be built
while ``torch.compile`` traces; ``flash_nucleus_op`` calls it from the graph.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import torch
from jax import lax
from torch_tpu._internal import pallas

from vllm_torchtpu.kernels.flash_nucleus import (
    FlashNucleusConfig,
    SamplingParams,
    flash_nucleus_sample,
)

_ops: dict[FlashNucleusConfig, Any] = {}


def _sample_fn(config: FlashNucleusConfig):
    """``flash_nucleus_sample`` over flat operands."""

    # torch_tpu reads the operand types from these annotations.
    def sample(
        x: jax.Array,
        weight: jax.Array,
        temperatures: jax.Array,
        top_k: jax.Array,
        top_p: jax.Array,
        seed0: jax.Array,
        seed1: jax.Array,
        need_rank: jax.Array,
        u_cand: jax.Array,
        vocab_start: jax.Array,
        num_padding: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        params = SamplingParams(
            temperatures=temperatures,
            top_k=top_k,
            top_p=top_p,
            # torch has no uint32; the seeds arrive as int32 bit patterns.
            seed0=lax.bitcast_convert_type(seed0, jnp.uint32),
            seed1=lax.bitcast_convert_type(seed1, jnp.uint32),
            need_rank=need_rank,
        )
        out = flash_nucleus_sample(
            x, weight, params, u_cand, vocab_start, num_padding, config=config
        )
        return out.tokens, out.log_probs, out.ranks

    return sample


def _fake_outputs(x: torch.Tensor, *_: torch.Tensor) -> tuple[torch.Tensor, ...]:
    rows = x.shape[0]
    return (
        torch.empty((rows,), device=x.device, dtype=torch.int32),
        torch.empty((rows,), device=x.device, dtype=torch.float32),
        torch.empty((rows,), device=x.device, dtype=torch.int32),
    )


def build_op(config: FlashNucleusConfig) -> None:
    """Registers the op for ``config``."""
    if config in _ops:
        return
    op = pallas.jax_op(f"pallas::flash_nucleus_{len(_ops)}", _sample_fn(config))
    op.register_fake(_fake_outputs)
    _ops[config] = op


def flash_nucleus_op(
    config: FlashNucleusConfig,
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    seed0: torch.Tensor,
    seed1: torch.Tensor,
    need_rank: torch.Tensor,
    u_cand: torch.Tensor,
    vocab_start: torch.Tensor,
    num_padding: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Calls the op built by ``build_op(config)``.

    Args:
      config: Static description of the head.
      x: ``[rows, hidden]`` hidden states.
      weight: The LM-head weight.
      temperatures: ``[rows]`` float32.
      top_k: ``[rows]`` int32.
      top_p: ``[rows]`` float32.
      seed0: ``[rows]`` int32 bit pattern of a 32-bit seed.
      seed1: ``[rows]`` int32 bit pattern of a 32-bit seed.
      need_rank: ``[rows]`` bool.
      u_cand: ``[rows, num_candidates(config.k_lane)]`` float32 uniforms.
      vocab_start: ``[1]`` int32 token id of the weight's first row.
      num_padding: ``[1]`` int32 padding rows at the end of the weight.

    Returns:
      ``(tokens int32, log_probs float32, ranks int32)``, each ``[rows]``.
    """
    return _ops[config](
        x,
        weight,
        temperatures,
        top_k,
        top_p,
        seed0,
        seed1,
        need_rank,
        u_cand,
        vocab_start,
        num_padding,
    )
