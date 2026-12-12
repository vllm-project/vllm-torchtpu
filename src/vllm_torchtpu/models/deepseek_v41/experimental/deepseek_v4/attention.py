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
# Copied from src/vllm_torchtpu/models/vllm/deepseek_v4/attention.py
# at commit e1f83adb291c56d5a862f172a9c0ff88d3c03039
# (the code the DeepSeek-V4.1 agentx server was measured with). Temporary copy:
# graduation merges it back into
# src/vllm_torchtpu/models/vllm/deepseek_v4/attention.py.
# Only the DeepseekTPUAttentionMixin members V4.1 calls are kept; they run on
# this track's copies of the V4 RoPE and o-projection kernels.
"""DeepSeek-V4 key RoPE and fused o-projection ops for the V4.1 attention."""

from __future__ import annotations

import functools
from typing import Any, cast

import jax
import torch
from jax.sharding import PartitionSpec as P
from torch.tpu import pallas

from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    get_pallas_op_mesh,
)

from ..kernels.deepseek_v4 import rope as rope_kernel
from ..kernels.deepseek_v4.o_projection import (
    fused_reverse_rope_wo_a_projection,
)

_pallas_op_cache: dict[str, Any] = {}


# Module-level so `pallas.jax_op` can trace and register them as torch ops.
def _rope_jax(
    x: jax.Array,
    positions: jax.Array,
    cos_sin_cache: jax.Array,
) -> jax.Array:
    """RoPE over the trailing `rotary_dim` channels of `x`."""
    return rope_kernel.rope(x, positions, cos_sin_cache)


def _o_proj_jax(
    x: jax.Array,
    positions: jax.Array,
    cos_sin_cache: jax.Array,
    wo_a: jax.Array,
    wo_a_scale: jax.Array,
    *,
    head_dim: int,
) -> jax.Array:
    """Inverse RoPE fused into the per-group `wo_a` projection."""
    return fused_reverse_rope_wo_a_projection(
        x,
        positions,
        cos_sin_cache,
        wo_a,
        wo_a_scale.reshape(-1),
        head_dim=head_dim,
        inverse=True,
        quantize_activations=True,
    )


def _fake_rope(x, positions, cos_sin_cache, *args, **kwargs):
    """Abstract implementation for PyTorch Dynamo graph tracing."""
    return torch.empty_like(x)


def _fake_o_proj(x, positions, cos_sin_cache, wo_a, wo_a_scale, *args, **kwargs):
    """Abstract implementation for PyTorch Dynamo graph tracing."""
    return torch.empty((x.shape[0], wo_a.shape[-1]), dtype=x.dtype, device=x.device)


class DeepseekTPUAttentionMixin:
    """Key RoPE and output projection ops over an upstream attention's weights."""

    # The upstream attention class owns these weights and dimensions.
    prefix: str
    head_dim: int
    n_local_heads: int
    n_local_groups: int
    o_lora_rank: int
    wo_a: Any
    rotary_emb: Any

    @property
    def kv_rope_op(self):
        """The RoPE op for the decoupled key states, built lazily."""
        op = self.__dict__.get("_kv_rope_op_instance")
        if op is not None:
            return op

        op_name = "pallas::deepseek_v41_kv_rope"
        op = _pallas_op_cache.get(op_name)
        if op is None:
            op = pallas.jax_op(
                op_name,
                _rope_jax,
                mesh=get_pallas_op_mesh(),
                input_partition_specs=cast(
                    tuple[tuple[str, ...], ...],
                    (
                        P(),  # kv
                        P(),  # positions
                        P(),  # cos_sin_cache
                    ),
                ),
            )
            op.register_fake(_fake_rope)
            _pallas_op_cache[op_name] = op
        object.__setattr__(self, "_kv_rope_op_instance", op)
        return op

    @property
    def o_proj_op(self):
        """The fused inverse-RoPE + `wo_a` projection op, built lazily."""
        op = self.__dict__.get("_o_proj_op_instance")
        if op is not None:
            return op

        self._assert_o_proj_supported()
        head_dim = int(self.head_dim)
        op_name = f"pallas::deepseek_v41_o_proj_d{head_dim}"
        op = _pallas_op_cache.get(op_name)
        if op is None:
            op = pallas.jax_op(
                op_name,
                functools.partial(_o_proj_jax, head_dim=head_dim),
                mesh=get_pallas_op_mesh(),
                input_partition_specs=cast(
                    tuple[tuple[str, ...], ...],
                    (
                        P(None, "model", None),  # o
                        P(),  # positions
                        P(),  # cos_sin_cache
                        P(),  # wo_a
                        P(),  # wo_a_scale
                    ),
                ),
            )
            op.register_fake(_fake_o_proj)
            _pallas_op_cache[op_name] = op
        object.__setattr__(self, "_o_proj_op_instance", op)
        return op

    def process_weights_after_loading(self) -> None:
        """Store `wo_a` in the layout the fused o-projection kernel wants,
        which is (self.n_local_heads * self.head_dim // self.n_local_groups,
                  self.n_local_groups * self.o_lora_rank).
        """
        weight = cast(torch.Tensor, self.wo_a.weight)
        transposed = (
            self.n_local_heads * self.head_dim // self.n_local_groups,
            self.n_local_groups * self.o_lora_rank,
        )
        if tuple(weight.shape) == transposed:
            # Already done -- a reload path can run this hook twice.
            return
        assert tuple(weight.shape) == transposed[::-1], (
            f"{self.prefix}.wo_a: expected the linear to hold "
            f"{list(transposed[::-1])}, got {list(weight.shape)}."
        )

        out = torch.empty(transposed, dtype=weight.dtype, device=weight.device)
        out.copy_(weight.data.t())
        self.wo_a.weight = torch.nn.Parameter(out, requires_grad=False)

    def _assert_o_proj_supported(self) -> None:
        """Check what the fused `wo_a` kernel requires.

        The kernel is the only `wo_a` path, so an unmet condition is a
        configuration error.
        """
        weight = cast(torch.Tensor, self.wo_a.weight)
        scale = getattr(self.wo_a, "weight_scale", None)

        # Both MXU operands are fp8: the kernel quantizes the activations
        # itself and multiplies them against the fp8 `wo_a`. A different
        # runtime weight dtype (REQUANTIZE_WEIGHT_DTYPE) has nothing to run on.
        assert weight.dtype == torch.float8_e4m3fn, (
            f"{self.prefix}.wo_a: the fused o-projection kernel needs an "
            f"fp8_e4m3fn weight, got {weight.dtype}. Check "
            "REQUANTIZE_WEIGHT_DTYPE and that the checkpoint is fp8."
        )

        # Per-output-channel scales only. The blockwise requantization path
        # (ENABLE_QUANTIZED_MATMUL_KERNEL + REQUANTIZE_BLOCK_SIZE) reshapes
        # this to [n_in_blocks, 1, n_out], which the kernel cannot consume.
        assert (
            scale is not None
            and scale.ndim == 1
            and scale.shape[0] == (weight.shape[-1])
        ), (
            f"{self.prefix}.wo_a: the fused o-projection kernel needs a "
            f"per-channel weight_scale of shape [{weight.shape[-1]}], got "
            f"{None if scale is None else list(scale.shape)}. Unset "
            "REQUANTIZE_BLOCK_SIZE."
        )

        # `wo_a` is applied per group, and the kernel assumes one group's
        # heads fill exactly one sublane.
        assert self.n_local_heads % self.n_local_groups == 0
        heads_per_group = self.n_local_heads // self.n_local_groups
        assert heads_per_group == 8, (
            f"{self.prefix}.wo_a: the fused o-projection kernel assumes 8 "
            f"heads per group, got {heads_per_group}."
        )

        # Lane/rotation constraints of the kernel and its cos/sin gather.
        assert self.head_dim % 128 == 0, (
            f"{self.prefix}.wo_a: head_dim {self.head_dim} is not a multiple "
            "of the 128-lane width."
        )
        rotary_dim = self.rotary_emb.cos_sin_cache.shape[-1]
        assert rotary_dim % 2 == 0 and rotary_dim <= 128, (
            f"{self.prefix}.wo_a: rotary_dim {rotary_dim} must be even and at most 128."
        )
