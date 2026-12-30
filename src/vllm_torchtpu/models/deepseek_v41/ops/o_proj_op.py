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
"""DeepSeek-V4.1 Pallas custom-op bridge for fused reverse-RoPE ``wo_a`` projection."""

import functools
from collections.abc import Callable
from typing import Any, cast

import jax
import torch
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.models.deepseek_v41.kernels.o_projection import (
    fused_reverse_rope_wo_a_projection,
)
from vllm_torchtpu.models.deepseek_v41.ops._mesh_op import (
    get_mesh_jax_op,
)

_MODEL_AXIS_NAME = "model"
_WO_A_PROJ_OP_PREFIX = "pallas::dsv41_reverse_rope_wo_a"
_O_PROJ_INPUT_PARTITION_SPECS = (P(None, _MODEL_AXIS_NAME, None), P(), P(), P())
_o_proj_op_cache: dict[str, Any] = {}


def _reverse_rope_wo_a_jax(
    x: jax.Array,
    cos_sin: jax.Array,
    wo_a: jax.Array,
    wo_a_scale: jax.Array,
    *,
    head_dim: int,
) -> jax.Array:
    return fused_reverse_rope_wo_a_projection(
        x,
        cos_sin,
        wo_a,
        wo_a_scale.reshape(-1),
        head_dim=head_dim,
        inverse=True,
        quantize_activations=True,
    )


def _fake_reverse_rope_wo_a(
    x: torch.Tensor,
    cos_sin: torch.Tensor,
    wo_a: torch.Tensor,
    wo_a_scale: torch.Tensor,
) -> torch.Tensor:
    del cos_sin, wo_a_scale
    # Returns intermediate z: (T, G_loc * o_lora_rank) consumed by wo_b.
    return torch.empty((x.shape[0], wo_a.shape[-1]), dtype=x.dtype, device=x.device)


def get_o_proj_op(
    head_dim: int,
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    """Return cached ``pallas::dsv41_reverse_rope_wo_a`` op for ``head_dim``.

    Call outside ``torch.compile`` (or on a warm cache hit inside ``torch.compile``)
    while ``VllmModelWrapperContext`` is active.
    """
    dim = int(head_dim)
    return cast(
        Callable[
            [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor
        ],
        get_mesh_jax_op(
            _o_proj_op_cache,
            f"{_WO_A_PROJ_OP_PREFIX}_d{dim}",
            functools.partial(_reverse_rope_wo_a_jax, head_dim=dim),
            _fake_reverse_rope_wo_a,
            input_partition_specs=_O_PROJ_INPUT_PARTITION_SPECS,
        ),
    )


__all__ = ["get_o_proj_op"]
