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
# Provenance: model-owned copy of
#   src/vllm_torchtpu/layers/adapter/fused_moe.py
#   (reference at 2da662afb2f6a7). Qwen3.8 changes: scoped to the non-EP grouped
#   MoE Torch/JAX custom-op bridge, driven by an explicit hashable
#   ``NonepMoEConfig`` (no global ``envs`` reads inside the kernel package),
#   with its own ``pallas::qwen4_exp_nonep_fused_moe_*`` op namespace.
"""Torch/JAX bridge for the model-owned non-EP fused MoE GMM path."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from torch_tpu._internal import pallas

if TYPE_CHECKING:
    import jax.typing as jt

from .fused_moe_gmm import fused_moe_func, resolve_onehot_permute_threshold
from .ragged_gather_reduce_v3 import normalize_dense_mode


@dataclasses.dataclass(frozen=True)
class NonepMoEConfig:
    """Explicit static configuration for the model-owned non-EP MoE path.

    Defaults match the stock ``layers/core/fused_moe_gmm.py`` path so all
    non-EP optimizations are opt-in and hashable in the custom-op cache key.
    """

    permute: str = "sorts"
    gather: str = "xla"
    dispatch_chunks: int = 1
    chunk0_experts: int = 0
    route_bounds: bool = False
    gmm_bucket: int = 0
    gmm_experts_per_visit: int = 1
    fused_mlp: bool = False
    combine_packed: bool = False
    combine_presorted: bool = False
    combine_tc_share: float = 0.0
    sc_combine_dense: str = ""
    use_sparse_core: bool = True
    onehot_permute_threshold: int | None = None
    dense_expert_threshold: int = 0

    def __post_init__(self) -> None:
        permute = self.permute.lower()
        gather = self.gather.lower()
        sc_combine_dense = normalize_dense_mode(self.sc_combine_dense)
        object.__setattr__(self, "permute", permute)
        object.__setattr__(self, "gather", gather)
        object.__setattr__(self, "sc_combine_dense", sc_combine_dense)

        if permute not in ("sorts", "packed_onehot"):
            raise ValueError(
                f"permute={permute!r}: expected 'sorts' or 'packed_onehot'"
            )
        if gather not in ("xla", "sc_padded", "sc_fp8"):
            raise ValueError(
                f"gather={gather!r}: expected 'xla', 'sc_padded', or 'sc_fp8'"
            )
        if self.dispatch_chunks < 1:
            raise ValueError(f"dispatch_chunks={self.dispatch_chunks}: must be >= 1")
        visit = max(2, self.gmm_experts_per_visit)
        if self.chunk0_experts < 0 or self.chunk0_experts % visit:
            raise ValueError(
                f"chunk0_experts={self.chunk0_experts}: must be a multiple of "
                f"{visit} and >= 0"
            )
        if self.gmm_bucket < 0:
            raise ValueError(f"gmm_bucket={self.gmm_bucket}: must be >= 0")
        if self.gmm_experts_per_visit not in (1, 2, 4):
            raise ValueError(
                f"gmm_experts_per_visit={self.gmm_experts_per_visit}: expected 1, 2 or 4"
            )
        if not 0.0 <= self.combine_tc_share < 1.0:
            raise ValueError(
                f"combine_tc_share={self.combine_tc_share}: expected [0, 1)"
            )
        if self.dense_expert_threshold < 0:
            raise ValueError(
                f"dense_expert_threshold={self.dense_expert_threshold}: must be >= 0"
            )

    @property
    def enabled(self) -> bool:
        """True when any non-EP MoE or SparseCore combine knob is non-default."""
        return (
            self.permute != "sorts"
            or self.gather != "xla"
            or self.dispatch_chunks != 1
            or self.gmm_bucket != 0
            or self.gmm_experts_per_visit != 1
            or self.fused_mlp
            or self.combine_packed
            or self.combine_presorted
            or bool(self.sc_combine_dense)
        )


_DEFAULT_CONFIG = NonepMoEConfig()
_kernel_instance_counter = 0
_fused_moe_kernel_cache: dict[
    tuple[
        int,
        str,
        bool,
        jt.DTypeLike | None,
        bool,
        bool,
        bool,
        bool,
        NonepMoEConfig,
    ],
    Callable[..., torch.Tensor],
] = {}


def _allocate_kernel_instance_id() -> int:
    global _kernel_instance_counter
    kernel_instance_id = _kernel_instance_counter
    _kernel_instance_counter += 1
    return kernel_instance_id


def _build_fused_moe_custom_op(
    *,
    topk: int,
    activation: str,
    use_ep: bool,
    skip_padded_tokens: bool,
    rhs_quant_dtype: jt.DTypeLike | None = None,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    config: NonepMoEConfig = _DEFAULT_CONFIG,
) -> Callable[..., torch.Tensor]:
    kernel_instance_id = _allocate_kernel_instance_id()
    op_name = f"pallas::qwen4_exp_nonep_fused_moe_{kernel_instance_id}"

    wrapped_fn = functools.partial(
        fused_moe_func,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=config.use_sparse_core,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(
            config.onehot_permute_threshold
        ),
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        nonep_permute=config.permute,
        nonep_gather=config.gather,
        nonep_dispatch_chunks=config.dispatch_chunks,
        nonep_gmm_experts_per_visit=config.gmm_experts_per_visit,
        nonep_combine_packed=config.combine_packed,
        nonep_gmm_bucket=config.gmm_bucket,
        nonep_fused_mlp=config.fused_mlp,
        combine_presorted=config.combine_presorted,
        sc_combine_dense=config.sc_combine_dense,
        dense_expert_threshold=config.dense_expert_threshold,
        nonep_combine_tc_share=config.combine_tc_share,
        nonep_route_bounds=config.route_bounds,
        nonep_chunk0_experts=config.chunk0_experts,
    )

    fused_moe_kernel_impl = pallas.jax_op(op_name, wrapped_fn)

    def _fake_fused_moe(
        hidden_states: torch.Tensor, *args: object, **kwargs: object
    ) -> torch.Tensor:
        if return_rows:
            num_tokens, hidden_size = hidden_states.shape
            return hidden_states.new_empty((num_tokens, topk, hidden_size))
        return torch.empty_like(hidden_states)

    fused_moe_kernel_impl.register_fake(_fake_fused_moe)
    return fused_moe_kernel_impl


def _get_fused_moe_custom_op(
    *,
    topk: int,
    activation: str,
    use_ep: bool,
    rhs_quant_dtype: jt.DTypeLike | None = None,
    skip_padded_tokens: bool,
    has_row_info: bool,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    config: NonepMoEConfig = _DEFAULT_CONFIG,
) -> Callable[..., torch.Tensor]:
    cache_key = (
        topk,
        activation,
        use_ep,
        rhs_quant_dtype,
        skip_padded_tokens,
        topk_weights_float32,
        has_row_info,
        return_rows,
        config,
    )
    kernel = _fused_moe_kernel_cache.get(cache_key)
    if kernel is None:
        kernel = _build_fused_moe_custom_op(
            topk=topk,
            activation=activation,
            use_ep=use_ep,
            rhs_quant_dtype=rhs_quant_dtype,
            skip_padded_tokens=skip_padded_tokens,
            topk_weights_float32=topk_weights_float32,
            return_rows=return_rows,
            config=config,
        )
        _fused_moe_kernel_cache[cache_key] = kernel
    return kernel


def prebuild_fused_moe_kernel(
    *,
    topk: int,
    activation: str,
    use_ep: bool = False,
    rhs_quant_dtype: jt.DTypeLike | None = None,
    skip_padded_tokens: bool = False,
    topk_weights_float32: bool = False,
    has_row_info: bool = False,
    return_rows: bool = False,
    config: NonepMoEConfig | None = None,
) -> None:
    """Prebuild and cache the model-owned non-EP MoE custom op before tracing."""
    cfg = _DEFAULT_CONFIG if config is None else config
    _get_fused_moe_custom_op(
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        has_row_info=has_row_info,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        config=cfg,
    )


def fused_moe_gmm(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    experts_start: torch.Tensor | None,
    topk: int,
    activation: str,
    rhs_quant_dtype: jt.DTypeLike | None = None,
    skip_padded_tokens: bool = False,
    topk_weights_float32: bool = False,
    row_info: torch.Tensor | None = None,
    return_rows: bool = False,
    config: NonepMoEConfig | None = None,
) -> torch.Tensor:
    """Run the model-owned non-EP grouped MoE forward pass."""
    cfg = _DEFAULT_CONFIG if config is None else config
    use_ep = experts_start is not None
    fused_moe = _get_fused_moe_custom_op(
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        has_row_info=row_info is not None,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        config=cfg,
    )
    if experts_start is None:
        experts_start = torch.zeros((), dtype=torch.int32, device=hidden_states.device)
    return fused_moe(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        w1_bias,
        w2_bias,
        topk_weights,
        topk_ids,
        experts_start,
        row_info,
    )
