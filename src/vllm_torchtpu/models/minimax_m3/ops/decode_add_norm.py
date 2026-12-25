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
"""Torch entry point for the decode residual add + Gemma RMSNorm kernel
(TPU_MINIMAX_M3_DECODE_ADD_NORM)."""

import functools
from collections.abc import Callable

import jax
import torch
from torch_tpu._internal import pallas

import vllm_torchtpu.envs as envs
from vllm_torchtpu.models.minimax_m3.kernels import decode_add_norm


def _fake(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor):
    return torch.empty_like(x), torch.empty_like(x)


@functools.cache
def get_decode_add_norm_op(
    eps: float,
) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """`decode_add_norm.add_norm` as a torch op, built once per eps from module
    ``__init__`` (torch_tpu cannot create a jax_op inside a traced forward)."""
    res_hbm = envs.TPU_MINIMAX_M3_DECODE_ADD_NORM_RES_HBM

    def _jax(
        x: jax.Array, residual: jax.Array, weight: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return decode_add_norm.add_norm(
            x, residual, weight, eps=eps, residual_to_hbm=res_hbm
        )

    name = f"pallas::minimax_m3_decode_add_norm_e{eps!r}{'_hbm' if res_hbm else ''}"
    op = pallas.jax_op(name.replace(".", "p").replace("-", "m"), _jax)
    op.register_fake(_fake)
    return op


@functools.cache
def _ranges(spec: str) -> dict[str, tuple[int, int]]:
    return decode_add_norm.parse_spec(spec)


def validate_spec() -> None:
    """Raise on a malformed TPU_MINIMAX_M3_DECODE_ADD_NORM: at startup, not in
    a trace."""
    _ranges(envs.TPU_MINIMAX_M3_DECODE_ADD_NORM)


def applies(norm_name: str, rows: int, hidden: int) -> bool:
    """Whether TPU_MINIMAX_M3_DECODE_ADD_NORM (``name``: the decoder layer's
    ``input_layernorm`` / ``post_attention_layernorm``) runs ``norm_name``
    through the kernel at a ``rows``-token step. Only range comparisons on the
    traced ``rows``; the kernel checks the row tiling of each bucket it gets."""
    span = _ranges(envs.TPU_MINIMAX_M3_DECODE_ADD_NORM).get(norm_name)
    return (
        span is not None
        and hidden % decode_add_norm.LANE_CHUNK == 0
        and span[0] <= rows <= span[1]
    )
