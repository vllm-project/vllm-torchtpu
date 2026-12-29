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
"""The ops of Hy4-Flash's dense layers: the token embedding, the SwiGLU
MLPs, the bias-free linears and the lm_head (`model.py`).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas

from vllm_torchtpu.kernels import dense_matmul as dense_matmul_kernel
from vllm_torchtpu.kernels import swiglu_mlp as swiglu_mlp_kernel
from vllm_torchtpu.kernels import vocab_embedding as vocab_embedding_kernel


@functools.cache
def vocab_embedding_op():
    """The embedding shard's lookup op (`kernels/vocab_embedding.py`)."""

    def run(ids: jax.Array, table: jax.Array, bounds: jax.Array) -> jax.Array:
        return vocab_embedding_kernel.vocab_embedding(ids, table, bounds)

    op = pallas.jax_op("pallas::vocab_embedding", run)
    op.register_fake(
        lambda ids, table, bounds: table.new_empty((ids.shape[0], table.shape[1]))
    )
    return op


@functools.cache
def swiglu_mlp_op():
    """The fused SwiGLU MLP op (`kernels/swiglu_mlp.py`)."""

    def run(x: jax.Array, w_gate_up: jax.Array, w_down: jax.Array) -> jax.Array:
        return swiglu_mlp_kernel.swiglu_mlp(x, w_gate_up, w_down)

    op = pallas.jax_op("pallas::swiglu_mlp", run)
    op.register_fake(lambda x, w_gate_up, w_down: torch.empty_like(x))
    return op


@functools.cache
def shared_expert_op(full: bool):
    """A latent MoE layer's shared expert (`kernels/swiglu_mlp.py`) from both
    of its weight sets, this rank's TP slices and the full weights, running
    on the `full` ones or the slices. Every trace passes both sets in one
    order, so the token-count branches read the same inputs
    (`shape_variants`)."""

    def run(
        x: jax.Array,
        gate_up: jax.Array,
        down: jax.Array,
        gate_up_full: jax.Array,
        down_full: jax.Array,
    ) -> jax.Array:
        if full:
            return swiglu_mlp_kernel.swiglu_mlp(x, gate_up_full, down_full)
        return swiglu_mlp_kernel.swiglu_mlp(x, gate_up, down)

    op = pallas.jax_op(f"pallas::swiglu_mlp_shared_{'full' if full else 'tp'}", run)
    op.register_fake(lambda x, *weights: torch.empty_like(x))
    return op


@functools.cache
def dense_matmul_op(out_dtype: torch.dtype):
    """A bias-free bf16 linear's op (`kernels/dense_matmul.py`), with an
    `out_dtype` result."""
    jax_dtype = {torch.bfloat16: jnp.bfloat16, torch.float32: jnp.float32}[out_dtype]

    def run(x: jax.Array, w: jax.Array) -> jax.Array:
        return dense_matmul_kernel.dense_matmul(x, w, out_dtype=jax_dtype)

    name = str(out_dtype).removeprefix("torch.")
    op = pallas.jax_op(f"pallas::dense_matmul_{name}", run)
    op.register_fake(
        lambda x, w: x.new_empty((x.shape[0], w.shape[0]), dtype=out_dtype)
    )
    return op


@functools.cache
def dense_matmul_add_op():
    """A bias-free bf16 linear plus a bf16 addend in one kernel
    (`kernels/dense_matmul.py`), rounded as a separate bf16 add would."""

    def run(x: jax.Array, w: jax.Array, addend: jax.Array) -> jax.Array:
        return dense_matmul_kernel.dense_matmul(x, w, addend)

    op = pallas.jax_op("pallas::dense_matmul_add", run)
    op.register_fake(lambda x, w, addend: torch.empty_like(addend))
    return op


@functools.cache
def streamed_matmul_op():
    """The lm_head's logits op (`kernels/dense_matmul.py`)."""

    def run(x: jax.Array, w: jax.Array) -> jax.Array:
        return dense_matmul_kernel.streamed_dense_matmul(x, w)

    op = pallas.jax_op("pallas::streamed_dense_matmul", run)
    op.register_fake(lambda x, w: x.new_empty((x.shape[0], w.shape[0])))
    return op
