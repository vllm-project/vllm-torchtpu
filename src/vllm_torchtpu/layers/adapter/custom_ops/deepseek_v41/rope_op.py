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
"""DeepSeek-V4.1 Pallas custom-op bridge for trailing-channel KV/Q RoPE."""

from collections.abc import Callable
from typing import Any, cast

import jax
import torch
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.experimental.deepseek_v41.rope import rope
from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v41._mesh_op import (
    get_mesh_jax_op,
)

_KV_ROPE_OP_NAME = "pallas::dsv41_kv_rope"
_KV_ROPE_INPUT_PARTITION_SPECS = (P(), P())
_kv_rope_op_cache: dict[str, Any] = {}


def _kv_rope_jax(
    inputs: jax.Array,
    cos_sin: jax.Array,
) -> jax.Array:
    return rope(inputs, cos_sin)


def _fake_kv_rope(
    inputs: torch.Tensor,
    cos_sin: torch.Tensor,
) -> torch.Tensor:
    del cos_sin
    return inputs.new_empty(inputs.shape)


def get_kv_rope_op() -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Return cached ``pallas::dsv41_kv_rope`` op for trailing-channel RoPE.

    Shapes: ``inputs=(T, D)`` or ``(T, H, D)`` bf16 with ``D % 128 == 0``,
    ``cos_sin=(T, rotary_dim)`` f32 per-token ``[cos | sin]`` rows.
    Call outside ``torch.compile`` while ``VllmModelWrapperContext`` is active.
    """
    return cast(
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        get_mesh_jax_op(
            _kv_rope_op_cache,
            _KV_ROPE_OP_NAME,
            _kv_rope_jax,
            _fake_kv_rope,
            input_partition_specs=_KV_ROPE_INPUT_PARTITION_SPECS,
        ),
    )


__all__ = ["get_kv_rope_op"]
