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
"""TorchTPU binding for shifted mHC with fused input RMS."""

from typing import Any, cast

import jax
import jax.numpy as jnp
import torch

from ..kernels.mhc import shifted_post_pre_rms

_post_pre_rms_op = None

# Per-setup options: the model plan's values, pushed through `configure`; the
# reference defaults until then. Keys are the plan feature names.
_OPTIONS = {
    "TPU_DEEPSEEK_V41_MHC_SHIFTED_T16": True,
    "TPU_DEEPSEEK_V41_MHC_EARLY_PREP": True,
    "TPU_DEEPSEEK_V41_MHC_RESIDENT_GATES": True,
}


def configure(**options) -> None:
    """Set this module's per-setup options (keys of ``_OPTIONS``)."""
    unknown = set(options) - set(_OPTIONS)
    if unknown:
        raise ValueError(f"unknown options: {sorted(unknown)}")
    _OPTIONS.update(options)


def _post_pre_rms_jax(
    x: jax.Array,
    flat: jax.Array,
    post: jax.Array,
    comb: jax.Array,
    weight: jax.Array,
    scale: jax.Array,
    base: jax.Array,
    pre: jax.Array,
    norm_weight: jax.Array,
    rms_eps: float,
    pre_eps: float,
    sinkhorn_eps: float,
    post_multiplier: float,
    repeats: int,
    norm_eps: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    tokens, mult = pre.shape
    dim = flat.shape[1] // mult
    if not shifted_post_pre_rms.is_supported_shape(tokens, mult, dim) or (
        tokens % 32 and not _OPTIONS["TPU_DEEPSEEK_V41_MHC_SHIFTED_T16"]
    ):
        from ..common.mhc import delayed_post_pre_flat_jax

        residual, next_post, next_comb, value, next_pre = delayed_post_pre_flat_jax(
            x,
            flat,
            post,
            comb,
            weight,
            scale,
            base,
            pre,
            rms_eps,
            pre_eps,
            sinkhorn_eps,
            post_multiplier,
            repeats,
        )
        normalized = value.astype(jnp.float32) * jax.lax.rsqrt(
            jnp.mean(jnp.square(value.astype(jnp.float32)), axis=-1, keepdims=True)
            + norm_eps
        )
        value = (normalized * norm_weight.astype(jnp.float32)).astype(value.dtype)
        return residual, next_post, next_comb, value, next_pre
    return shifted_post_pre_rms.shifted_post_pre_rms(
        x.reshape(flat.shape[0], -1).astype(flat.dtype),
        flat,
        post,
        comb,
        weight,
        scale,
        base,
        pre,
        rms_eps=rms_eps,
        hc_pre_eps=pre_eps,
        hc_sinkhorn_eps=sinkhorn_eps,
        hc_post_mult_value=post_multiplier,
        sinkhorn_repeat=repeats,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        **_gate_layout(),
    )


def _gate_layout() -> dict:
    layout: dict = {"early_prep": _OPTIONS["TPU_DEEPSEEK_V41_MHC_EARLY_PREP"]}
    if _OPTIONS["TPU_DEEPSEEK_V41_MHC_RESIDENT_GATES"]:
        layout["unpadded_gates"] = True
        layout["gate_input_mode"] = shifted_post_pre_rms.GateInputMode.COMPILER
    return layout


def initialize_shifted_mhc() -> None:
    global _post_pre_rms_op
    if _post_pre_rms_op is not None:
        return
    from jax.sharding import PartitionSpec as P
    from torch.tpu import pallas

    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        get_pallas_op_mesh,
    )

    _post_pre_rms_op = pallas.jax_op(
        "pallas::deepseek_v41_v2_shifted_post_pre_rms",
        _post_pre_rms_jax,
        mesh=get_pallas_op_mesh(),
        input_partition_specs=cast(
            tuple[tuple[str, ...], ...], (P(),) * 9 + (None,) * 6
        ),
    )

    def fake(x, flat, post, comb, weight, scale, base, pre, *args):
        tokens, mult = pre.shape
        return (
            torch.empty_like(flat),
            scale.new_empty((tokens, mult, 1)),
            scale.new_empty((tokens, mult, mult)),
            flat.new_empty((tokens, flat.shape[1] // mult)),
            scale.new_empty((tokens, mult)),
        )

    _post_pre_rms_op.register_fake(fake)


def get_shifted_post_pre_rms_op() -> Any:
    assert _post_pre_rms_op is not None
    return _post_pre_rms_op
