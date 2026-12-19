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
"""In-graph counter-based uniform draws for vocab-parallel spec verify.

Callers select this path by passing ``draws=(counter, vocab, counter_uniform_at)``
to ``vp_verify`` or ``vp_verify_fb``. The verify program then computes only the
uniform entries it reads (at merged candidate IDs plus any fallback rows) from
a device int32 counter using ``counter_uniform_at(counter, idx)``, which equals
``counter_uniform((n,), counter)[idx]`` bit for bit.

Element indices lay out the three verify draws in disjoint regions matching the
eager draw order (bonus, accept, recover):

    bonus   (row r, token j): r * V + j                (r < B, j < V)
    accept  (slot t)        : B * V + t                (t < T_a)
    recover (row t, token j): B * V + T_a + t * V + j  (t < T, j < V)
"""

import torch

from vllm_torchtpu.layers.adapter.sample.counter_uniform import (
    counter_uniform,
    initial_counter,
)
from vllm_torchtpu.layers.adapter.sample.counter_uniform import (
    counter_uniform_at as counter_uniform_at,
)

# Distinct salt so the VPS counter stream stays disjoint from plain counter draws.
_VPS_SALT = 0x56505352  # "VPSR"
_INT32_SPAN = 1 << 31


def vps_initial_counter(seed: int) -> int:
    """The VPS counter's start value for a model seed (int32)."""
    return initial_counter((int(seed) ^ _VPS_SALT) & 0xFFFFFFFF)


def layout(
    num_bonus: int, num_accept: int, num_target: int, vocab: int
) -> tuple[int, int, int]:
    """Return ``(accept_base, recover_base, total_elements)`` for one call."""
    total = (num_bonus + num_target) * vocab + num_accept
    if total >= _INT32_SPAN:
        raise ValueError(
            f"VPS in-graph RNG: {num_bonus} bonus + {num_target} target rows x "
            f"vocab {vocab} + {num_accept} accept slots = {total} elements, "
            "exceeds int32 range"
        )
    return num_bonus * vocab, num_bonus * vocab + num_accept, total


def full_draws(
    counter: torch.Tensor,
    num_bonus: int,
    accept_shape: tuple[int, ...],
    num_target: int,
    vocab: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Materialize the three full arrays ``(bonus [B, V], accept, recover [T, V])``
    equivalent to ``counter_uniform_at`` over ``layout`` (reference / tests)."""
    na = 1
    for d in accept_shape:
        na *= d
    a0, r0, total = layout(num_bonus, na, num_target, vocab)
    u = counter_uniform((total,), counter)
    return (
        u[:a0].view(num_bonus, vocab),
        u[a0:r0].view(accept_shape),
        u[r0:].view(num_target, vocab),
    )
