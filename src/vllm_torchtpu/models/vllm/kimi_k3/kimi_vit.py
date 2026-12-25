# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""TPU adaptations for the upstream Kimi-K3 MoonViT implementation."""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from vllm.model_executor.models.kimi_k25_vit import (
    MoonVision3dPatchEmbed,
    MoonViT3dPretrainedModel,
)

from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors


def _materialized(tensor: torch.Tensor) -> torch.Tensor | None:
    """A copy of `tensor` in a device program of its own, or None when there
    is nothing to bound.

    Only eager TPU execution needs the copy. Inside a torch.compile'd graph
    (the MMEncoderManager budget-cudagraph path, see mm_encoder_manager.py)
    there is no lazy reordering -- the compiler sequences the whole traced
    program -- and the native sync call itself is a Dynamo-unsupported pybind
    extension ("Attempted to call function marked as skipped"), fatal under
    fullgraph=True. Skip it while tracing/compiling.
    """
    if tensor.device.type != "tpu" or torch.compiler.is_compiling():
        return None
    materialized = fresh_buffer(tensor)
    synchronize_tensors(materialized)
    return materialized


def _materialize_vision_qkv(
    module: nn.Module,
    inputs: tuple[torch.Tensor, ...],
    output: tuple[torch.Tensor, torch.Tensor | None],
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Bound the lazy graph before K3 reshapes and rotates projected QKV, so
    torch_tpu's lazy dispatch cannot reorder the reshape/rotate ahead of the
    projection."""
    del module, inputs
    qkv = _materialized(output[0])
    if qkv is None:
        return None
    return qkv, output[1]


# TODO(https://github.com/google-pytorch/torch_tpu/issues/7249): remove
# this hook once the TPU compiler builds the eager patch projection fused with
# the table's bilinear resize on the 162x104 and 306x216 grids, which
# test_vision_tower_runs_eagerly_on_grids_that_aborted_the_compiler checks.
def _materialize_pos_embeds(
    module: MoonVision3dPatchEmbed,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    """Pass the patch embedding its interpolated position table as
    `pos_embeds`, in a device program of its own.

    Eager execution would otherwise fuse the bilinear resize of the table into
    the patch projection's convolution, and for some grids (162x104 and
    306x216 among them) the TPU compiler aborts the process with
    "TransformWindow: split of a padded window dim is not supported". Encoder
    replay passes `pos_embeds` itself, built by
    `prepare_encoder_cudagraph_metadata` with `get_pos_embeds` and added inside
    the replayed program, so the hook leaves that call alone.
    """
    if kwargs.get("pos_embeds") is not None:
        return None
    grid_thws = args[1] if len(args) > 1 else kwargs["grid_thws"]
    pos_embeds = module.pos_emb.get_pos_embeds(grid_thws)
    materialized = _materialized(pos_embeds)
    if materialized is not None:
        pos_embeds = materialized
    return args, {**kwargs, "pos_embeds": pos_embeds}


class KimiK3MoonViT3dPretrainedModel(MoonViT3dPretrainedModel):
    """Upstream K3 MoonViT with TPU-safe compilation boundaries."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        for block in self.encoder.blocks:
            cast(nn.Module, block.wqkv).register_forward_hook(_materialize_vision_qkv)
        self.patch_embed.register_forward_pre_hook(
            _materialize_pos_embeds, with_kwargs=True
        )
