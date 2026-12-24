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
"""Torch entry point for the shared expert's fused gate_up + SwiGLU-OAI on
an SP step's gathered e4m3 row words (`kernels.shared_gate_up`)."""

import functools
from collections.abc import Callable

import jax
import torch
from torch_tpu._internal import pallas

from vllm_torchtpu.models.minimax_m3.kernels import shared_gate_up


@functools.cache
def get_words_gate_up_act_op(
    limit: float, alpha: float, beta: float
) -> Callable[..., torch.Tensor]:
    """`shared_gate_up.gate_up_act` as a torch op, built once per activation
    from module ``__init__`` (as `ops.sp_norm.get_add_norm_quant_op`)."""

    def _jax(
        words: jax.Array, row_scale: jax.Array, w: jax.Array, w_scale: jax.Array
    ) -> jax.Array:
        return shared_gate_up.gate_up_act(
            words, row_scale, w, w_scale, limit=limit, alpha=alpha, beta=beta
        )

    name = "pallas::minimax_m3_shared_colwords_gate_up_act_"
    name += f"{limit!r}_{alpha!r}_{beta!r}"
    op = pallas.jax_op(name.replace(".", "p").replace("-", "m"), _jax)
    op.register_fake(
        lambda words, row_scale, w, w_scale: row_scale.new_empty(
            (
                row_scale.shape[0],
                w.shape[-1] // 2 * (w.shape[0] if w.dim() == 3 else 1),
            ),
            dtype=torch.bfloat16,
        )
    )
    return op
