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
"""DeepSeek-V4.1 Pallas custom-op bridge for mHC post-mix recombination."""

from collections.abc import Callable
from typing import Any, cast

import jax
import torch
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.experimental.deepseek_v41.mhc import mhc_post
from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v41._mesh_op import (
    get_mesh_jax_op,
)

_MHC_POST_OP_NAME = "pallas::dsv41_mhc_post"
_MHC_POST_INPUT_PARTITION_SPECS = (P(), P(), P(), P())
_mhc_post_op_cache: dict[str, Any] = {}


def _mhc_post_jax(
    x: jax.Array,
    residual: jax.Array,
    post_layer_mix: jax.Array,
    comb_res_mix: jax.Array,
) -> jax.Array:
    return mhc_post(x, residual, post_layer_mix, comb_res_mix)


def _fake_mhc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> torch.Tensor:
    return residual.new_empty(residual.shape)


def get_mhc_post_op() -> Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor
]:
    """Return cached ``pallas::dsv41_mhc_post`` op for mHC residual recombination.

    Recombines ``x: bf16[..., D]`` into ``residual: bf16[..., M, D]`` using
    ``post_layer_mix: f32[..., M, 1]`` and ``comb_res_mix: f32[..., M, M]``.
    Call outside ``torch.compile`` while ``VllmModelWrapperContext`` is active.
    """
    return cast(
        Callable[
            [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor
        ],
        get_mesh_jax_op(
            _mhc_post_op_cache,
            _MHC_POST_OP_NAME,
            _mhc_post_jax,
            _fake_mhc_post,
            input_partition_specs=_MHC_POST_INPUT_PARTITION_SPECS,
        ),
    )


__all__ = ["get_mhc_post_op"]
