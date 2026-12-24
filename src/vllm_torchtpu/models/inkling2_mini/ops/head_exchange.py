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
"""The ends of a sequence-parallel step's attention exchange.

``q_send`` builds the q all-to-all's send buffer in one kernel
(``kernels/q_send.py``). ``gated_head_output`` is the gated output projection,
on the head outputs as the all-to-all returns them: ``[size, rows, d]``, block
``r`` the heads rank ``r`` owns. Contracting over (block, column) takes the
blocks where they landed; stacking them into ``[rows, size * d]`` first costs a
copy per block."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas

from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.models.inkling2_mini.kernels import q_send as q_send_kernel


def q_send_applies(
    x: torch.Tensor, weight: torch.Tensor, size: int, head_dim: int
) -> bool:
    """Whether ``q_send`` takes bf16 ``x`` ``[rows, hidden]`` and the ``[in,
    out]`` ``weight``; decided from static shapes, so every rank decides
    alike."""
    rows, hidden = x.shape
    return (
        x.device.type == "tpu"
        and shape_variants.can_branch_on_token_count()
        and x.dtype == weight.dtype == torch.bfloat16
        and weight.shape[0] == hidden
        and weight.shape[1] % size == 0
        and q_send_kernel.supports(rows, hidden, weight.shape[1] // size, head_dim)
    )


def q_send(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    size: int,
    qk_clip: float,
) -> torch.Tensor:
    """The q send buffer ``[size, rows, width]`` of ``x`` ``[rows, hidden]``:
    block ``d`` the l2-clipped heads rank ``d`` owns, ``l2_clip(x @ weight
    viewed by head, qk_clip, scale)`` rounded once to ``x``'s dtype.
    ``weight`` is ``[hidden, heads * head_dim]`` (``[in, out]``), ``scale``
    the ``[heads, head_dim]`` ``q_scale``."""
    return _q_send_op(x, weight, scale, size, qk_clip)


@pallas.jax_op("pallas::inkling2_mini_q_send")
def _q_send_op(
    x: jax.Array, weight: jax.Array, scale: jax.Array, size: int, qk_clip: float
) -> jax.Array:
    return q_send_kernel.q_send(x, weight, scale, size=size, qk_clip=qk_clip)


@_q_send_op.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    size: int,
    qk_clip: float,
) -> torch.Tensor:
    return x.new_empty((size, x.shape[0], weight.shape[1] // size))


def gated_head_output_jax(
    heads: jax.Array, gate: jax.Array, weight: jax.Array, flipped: int
) -> jax.Array:
    """``gated_head_output`` on JAX arrays."""
    size, rows, width = heads.shape
    gate = gate.reshape(rows, size, width).transpose(1, 0, 2)
    gated = heads.astype(jnp.float32) * jax.nn.sigmoid(gate.astype(jnp.float32))
    gated = gated.astype(heads.dtype)
    if flipped:  # [size * width, hidden]
        spec, weight = "rsd,rdh->sh", weight.reshape(size, width, -1)
    else:  # [hidden, size * width]
        spec, weight = "rsd,hrd->sh", weight.reshape(-1, size, width)
    out = jnp.einsum(spec, gated, weight, preferred_element_type=jnp.float32)
    return out.astype(heads.dtype)


_gated_output_op = pallas.jax_op(
    "pallas::inkling2_mini_gated_head_output", gated_head_output_jax
)


def _fake_gated_output(
    heads: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, flipped: int
) -> torch.Tensor:
    hidden = weight.shape[1] if flipped else weight.shape[0]
    return heads.new_empty((heads.shape[1], hidden))


_gated_output_op.register_fake(_fake_gated_output)


def gated_head_output(
    heads: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, flipped: bool
) -> torch.Tensor:
    """``(cat(heads.unbind(0), -1) * sigmoid(gate)) @ W``: ``heads`` ``[size,
    rows, d]``, ``gate`` ``[rows, size * d]``, ``weight`` the output
    projection's, ``[size * d, hidden]`` when ``flipped`` (``[in, out]``),
    else ``[hidden, size * d]``. The product rounds to ``heads``' dtype once,
    after an fp32 accumulation, as the linear's matmul does."""
    return _gated_output_op(heads, gate, weight, int(flipped))
