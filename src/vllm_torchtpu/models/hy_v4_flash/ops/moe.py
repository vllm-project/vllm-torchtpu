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
"""The ops of Hy4-Flash's latent MoE: the sigmoid routing and the routed
FP8 experts of small steps (`model.py`).
"""

from __future__ import annotations

import functools

import jax
import torch
from torch.tpu import pallas

from vllm_torchtpu.kernels import moe_dense_expert_w8 as dense_moe_kernel
from vllm_torchtpu.kernels import sigmoid_topk_router as router_kernel


@functools.cache
def router_op(topk: int, renormalize: bool, scale: float):
    """The sigmoid routing op (`kernels/sigmoid_topk_router.py`); it takes the
    stack of the layers' correction biases and the layer's index in it."""
    key = f"pallas::sigmoid_topk_router_k{topk}_r{int(renormalize)}_s{scale:.6g}"
    key = key.replace(".", "p").replace("-", "m").replace("+", "")

    def run(
        logits: jax.Array, bias: jax.Array, index: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return router_kernel.sigmoid_topk_router(
            logits, bias, index, topk=topk, renormalize=renormalize, scale=scale
        )

    op = pallas.jax_op(key, run)

    def fake(logits, bias, index):
        rows = logits.shape[0]
        return (
            logits.new_empty((rows, topk)),
            logits.new_empty((rows, topk), dtype=torch.int32),
        )

    op.register_fake(fake)
    return op


@functools.cache
def dense_moe_op(swiglu_limit: float | None, global_experts: int):
    """The dense-expert MoE op (`kernels/moe_dense_expert_w8.py`) for a model
    of `global_experts` routed experts."""
    key = f"pallas::dense_expert_moe_w8_n{global_experts}"
    if swiglu_limit is not None:
        key += f"_l{swiglu_limit:g}".replace(".", "p").replace("-", "m")

    def run(
        x: jax.Array,
        ids: jax.Array,
        weights: jax.Array,
        live: jax.Array,
        start: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        s1: jax.Array,
        s2: jax.Array,
    ) -> jax.Array:
        return dense_moe_kernel.dense_expert_moe_w8(
            x,
            ids,
            weights,
            live,
            start.reshape(1),
            w1,
            w2,
            s1,
            s2,
            swiglu_limit=swiglu_limit,
            global_experts=global_experts,
        )

    op = pallas.jax_op(key, run)
    op.register_fake(
        lambda x, ids, weights, live, start, w1, w2, s1, s2: (torch.empty_like(x))
    )
    return op
