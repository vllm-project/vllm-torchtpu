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
"""In-bounds row-gather JAX custom ops used by speculative decode helpers."""

import functools

import jax


@functools.cache
def spec_row_gather_op():
    """`spec_gather_bonus_and_target_logits` as one JAX op with in-bounds indices."""
    from torch_tpu._internal import pallas

    def _gather(
        logits: jax.Array, bonus_idx: jax.Array, target_idx: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return logits[bonus_idx], logits[target_idx]

    op = pallas.jax_op("pallas::spec_row_gather_in_bounds", _gather)

    def _fake(logits, bonus_idx, target_idx):
        return (
            logits.new_empty((bonus_idx.shape[0], logits.shape[1])),
            logits.new_empty((target_idx.shape[0], logits.shape[1])),
        )

    op.register_fake(_fake)
    return op


@functools.cache
def build_row_gather_op():
    """Build ``x[idx]`` as one JAX op with in-bounds row indices."""
    from torch_tpu._internal import pallas

    def _gather(x: jax.Array, idx: jax.Array) -> jax.Array:
        return x[idx]

    op = pallas.jax_op("pallas::row_gather_in_bounds", _gather)
    op.register_fake(lambda x, idx: x.new_empty((idx.shape[0], *x.shape[1:])))
    return op
