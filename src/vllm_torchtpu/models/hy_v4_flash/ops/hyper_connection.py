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
"""The op of Hy4-Flash's iHC residual streams (`model.HCLayer`, the head)."""

from __future__ import annotations

import functools
from typing import Any

import jax
import torch
from torch.tpu import pallas

from vllm_torchtpu.models.hy_v4_flash.config import HYV4FlashTextConfig
from vllm_torchtpu.models.hy_v4_flash.kernels import hc as hc_kernel

_HC_OPS: dict[str, Any] = {}


def hc_op(config: HYV4FlashTextConfig, add: bool):
    """The fused iHC op (`models/hy_v4_flash/kernels/hc.py`), with or without adding
    the previous block's RMS-normalized output to the streams first. It takes
    the stacks of the layers' scales, biases and norm weights and the layer's
    indices in them (`param_bank.stacked_entries`)."""
    key = f"pallas::hy_v4_flash_hc_{'add_mix' if add else 'mix'}"
    op = _HC_OPS.get(key)
    if op is not None:
        return op
    hc = config.hc_mult
    mix = functools.partial(
        hc_kernel.hc_mix,
        hc_rms_eps=float(config.rms_norm_eps),
        hc_eps=float(config.hc_eps),
        magnitude=float(config.hc_magnitude),
        norm_eps=float(config.rms_norm_eps),
    )
    if add:

        def run(
            hidden: jax.Array,
            out: jax.Array,
            post: jax.Array,
            out_weight: jax.Array,
            hc_fn: jax.Array,
            hc_scale: jax.Array,
            hc_base: jax.Array,
            weight: jax.Array,
            indices: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            return mix(
                hidden,
                out,
                post,
                hc_fn,
                hc_scale,
                hc_base,
                weight,
                indices,
                out_norm_weight=out_weight,
                out_norm_eps=float(config.rms_norm_eps),
            )

        def fake(hidden, out, post, *args):
            # `hidden` may be the one embedding stream `[T, d]`.
            return (
                hidden.new_empty((hidden.shape[0], hc * out.shape[1])),
                torch.empty_like(out),
                torch.empty_like(post),
            )

    else:

        def run(
            hidden: jax.Array,
            hc_fn: jax.Array,
            hc_scale: jax.Array,
            hc_base: jax.Array,
            weight: jax.Array,
            indices: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            _, x, post = mix(
                hidden, None, None, hc_fn, hc_scale, hc_base, weight, indices
            )
            return x, post

        def fake(hidden, hc_fn, *args):
            tokens = hidden.shape[0]
            return (
                hidden.new_empty((tokens, hc_fn.shape[1] // hc)),
                hidden.new_empty((tokens, hc), dtype=torch.float32),
            )

    op = pallas.jax_op(key, run)
    op.register_fake(fake)
    _HC_OPS[key] = op
    return op
