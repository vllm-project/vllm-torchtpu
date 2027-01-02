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
"""The op of the DFly drafter's int8 lm_head passes (`dfly.py`)."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas

from vllm_torchtpu.kernels import int8_top_tokens


@functools.cache
def int8_top_tokens_op(valid: int, with_sum: bool = False, with_second: bool = False):
    """`[rows, 2]` f32: each row's largest logit of an int8 lm_head shard and
    its shard index (`kernels/int8_top_tokens.py`); with `with_sum`, `[rows,
    3]` with the shard's softmax denominator relative to that logit; with
    `with_second` too, `[rows, 5]` with the shard's runner-up logit and
    index."""
    assert with_sum or not with_second, "the runner-up rides with the sum"

    def run(x: jax.Array, wq: jax.Array, scale: jax.Array) -> jax.Array:
        val, idx, *rest = int8_top_tokens.int8_top_tokens(
            x, wq, scale, valid=valid, with_sum=with_sum, with_second=with_second
        )
        if with_second:
            total, val2, idx2 = rest
            rest = [total, val2, idx2.astype(jnp.float32)]
        return jnp.concatenate([val, idx.astype(jnp.float32), *rest], axis=1)

    width = 5 if with_second else 3 if with_sum else 2
    name = f"pallas::int8_top_tokens_v{valid}" + ("_sum" if with_sum else "")
    name += "_second" if with_second else ""
    op = pallas.jax_op(name, run)
    op.register_fake(
        lambda x, wq, scale: x.new_empty((x.shape[0], width), dtype=torch.float32)
    )
    return op
