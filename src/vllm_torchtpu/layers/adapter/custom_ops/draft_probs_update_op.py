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
"""Donating write of one draft chunk's q into the DSpark q buffer."""

import jax
import torch
from torch.tpu import pallas

from vllm_torchtpu.compilation.helper_cache import helper_compile


# A JAX op so the q buffer can be donated and updated in place, as the LoRA
# slot write (lora_slot_update_op) does. An eager write into a slice of the
# buffer runs as its own program with no input/output alias, which allocates
# a second buffer and copies all of it, and it builds the offset in as a
# constant, so each start row would compile its own program.
def _compute_draft_probs_update(
    buffer: jax.Array, rows: jax.Array, start: jax.Array
) -> jax.Array:
    # buffer: the q buffer [max_num_reqs + max_draft_rows, K, vocab].
    # rows: one chunk's q [rows, K, vocab], rows <= max_draft_rows.
    # start: [1] int32, the buffer row the chunk's first row goes to.
    return jax.lax.dynamic_update_slice_in_dim(buffer, rows, start[0], axis=0)


_draft_probs_update_op = pallas.jax_op(
    "pallas::dspark_draft_probs_update",
    _compute_draft_probs_update,
    donate_argnums=(0,),
)
_draft_probs_update_op.register_fake(
    lambda buffer, rows, start: torch.empty_like(buffer)
)


@helper_compile("write_draft_probs_rows")
def _write_draft_probs_rows(
    buffer: torch.Tensor, rows: torch.Tensor, start: torch.Tensor
) -> None:
    # XLA aliases the result to the donated buffer, so no second copy is made.
    buffer.copy_(_draft_probs_update_op(buffer, rows, start))


def write_draft_probs_rows(
    buffer: torch.Tensor, rows: torch.Tensor, start: torch.Tensor
) -> None:
    """Writes `rows` `[n, K, vocab]` to `buffer[start : start + n]` in place.

    One program per shape of `rows`, whatever `start`. `start` is a `[1]`
    int32 on the buffer's device; dynamic_update_slice clamps it so the rows
    fit, so a start past `len(buffer) - n` overwrites earlier rows without an
    error.
    """
    # torch.compile guards on grad mode; entering no_grad here gives every
    # caller the same trace, so the precompiled program is the one a step runs.
    with torch.no_grad():
        _write_draft_probs_rows(buffer, rows, start)
