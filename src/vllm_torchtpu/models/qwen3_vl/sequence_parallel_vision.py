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
"""Sequence-parallel Qwen3-VL vision tower.

The TP tower replicates every patch row on all ranks: each block all-reduces
the [patches, hidden] activation twice and repeats the elementwise work on
every rank. Here each rank runs upstream's tower forward on its 1/tp of the
rows, with each TP linear a `SequenceParallelLinear` that also holds the other
ranks' shards: attention's two all-to-alls move 1/tp of the bytes of TP's two
all-reduces at any number of patches, so every tower call runs this way. Row
blocks of whole merge groups keep the patch mergers local; their output is
all-gathered once. Each rank holds TP times its shard of the tower's linears,
(TP - 1) more than TP, taken from the KV cache.

Opt in with ``--additional-config '{"tpu_sequence_parallel_vision": true}'``.
"""

from typing import TYPE_CHECKING, Any, Optional, cast

import torch
import torch.nn.functional as F
from torch import nn

from vllm_torchtpu import additional_config_flags, additional_config_sections
from vllm_torchtpu.distributed.sequence_parallel import (
    SequenceParallelLinear,
    replace_linears,
)
from vllm_torchtpu.layers.adapter import dense_sequence_parallel
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import align_to

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig
    from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer

logger = init_logger(__name__)

_UPSTREAM_FORWARD = None


# TODO(https://github.com/vllm-project/vllm/issues/74642):
# delete this patch once vLLM lets a model class choose Qwen3-VL's vision
# tower class, and register the tower subclass instead.
def maybe_patch_qwen3_vl_sequence_parallel_vision(
    model_config: Optional["ModelConfig"] = None,
    vllm_config: Optional["VllmConfig"] = None,
) -> bool | None:
    """Run the Qwen3-VL vision tower on each rank's rows.

    Startup has already rejected the configs this does not support.
    """
    global _UPSTREAM_FORWARD
    if (
        not additional_config_flags.additional_config_bool(
            vllm_config, additional_config_sections.SEQUENCE_PARALLEL_VISION_KEY
        )
        or model_config is None
        or model_config.architecture
        not in additional_config_flags.SEQUENCE_PARALLEL_VISION_ARCHITECTURES
    ):
        return False
    from vllm.model_executor.models import qwen3_vl

    if _UPSTREAM_FORWARD is None:
        _UPSTREAM_FORWARD = qwen3_vl.Qwen3_VisionTransformer.forward
        qwen3_vl.Qwen3_VisionTransformer.forward = _tower_forward
        logger.info("Applied TPU patch: Qwen3-VL sequence-parallel vision tower.")
    return None


def _tower_forward(
    self,
    x: torch.Tensor,
    grid_thw: torch.Tensor | list[list[int]],
    *,
    encoder_metadata: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    sp = getattr(self, "sequence_parallel", None)
    if sp is not None:
        return sp(self, x, grid_thw, encoder_metadata)
    assert _UPSTREAM_FORWARD is not None  # Set before this forward is installed.
    return _UPSTREAM_FORWARD(self, x, grid_thw, encoder_metadata=encoder_metadata)


def install(model: nn.Module) -> None:
    """Put the loaded tower's TP linears on sequence parallel."""
    from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer

    towers = [m for m in model.modules() if isinstance(m, Qwen3_VisionTransformer)]
    if len(towers) != 1:
        # E.g. --limit-mm-per-prompt with every modality at 0 skips the tower.
        raise ValueError(
            f"{additional_config_sections.SEQUENCE_PARALLEL_VISION_KEY} needs the "
            f"model's one vision tower; it has {len(towers)}."
        )
    (tower,) = towers
    tower.sequence_parallel = SequenceParallelVision(tower)
    replicas = [
        m.rest for m in tower.modules() if isinstance(m, SequenceParallelLinear)
    ]
    logger.info(
        "Sequence-parallel vision tower: %.2f GiB of replicated weights per rank.",
        sum(r.numel() * r.element_size() for r in replicas) / 2**30,
    )


class SequenceParallelVision(nn.Module):
    """Upstream's tower forward on this rank's rows, gathered at the end."""

    def __init__(self, tower: "Qwen3_VisionTransformer") -> None:
        from vllm.model_executor.models.qwen2_5_vl import Qwen2_5_VisionAttention

        super().__init__()
        self.exchange = replace_linears(tower, Qwen2_5_VisionAttention)
        # Row blocks of whole merge groups, so the patch mergers stay local.
        self.row_multiple = self.exchange.world * tower.spatial_merge_unit

    def forward(
        self,
        tower: "Qwen3_VisionTransformer",
        x: torch.Tensor,
        grid_thw: torch.Tensor | list[list[int]],
        metadata: dict[str, Any] | None,
    ) -> torch.Tensor:
        if metadata is None:
            grid = grid_thw if isinstance(grid_thw, list) else grid_thw.tolist()
            metadata = cast("dict[str, Any]", tower.prepare_encoder_metadata(grid))
        exchange, num_patches = self.exchange, x.shape[0]
        padded = align_to(num_patches, self.row_multiple)

        def pad(t: torch.Tensor) -> torch.Tensor:
            return F.pad(t, (0, 0, 0, padded - num_patches))

        def own_rows(t: torch.Tensor) -> torch.Tensor:
            return dense_sequence_parallel.slice_token_shard(
                pad(t), padded, exchange.rank, exchange.world
            )

        # Attention runs on every row, so it reads the padded rotary tables;
        # padding rows lie past the last `cu_seqlens` entry, a segment of their
        # own, and never touch real rows.
        rows_metadata = dict(
            metadata,
            pos_embeds=own_rows(metadata["pos_embeds"]),
            rotary_pos_emb_cos=pad(metadata["rotary_pos_emb_cos"]),
            rotary_pos_emb_sin=pad(metadata["rotary_pos_emb_sin"]),
        )
        assert _UPSTREAM_FORWARD is not None
        merged = exchange.run(
            _UPSTREAM_FORWARD,
            tower,
            own_rows(x.to(tower.device)),
            grid_thw,
            encoder_metadata=rows_metadata,
        )
        return dense_sequence_parallel.all_gather_tokens(
            merged, num_patches // tower.spatial_merge_unit
        )
