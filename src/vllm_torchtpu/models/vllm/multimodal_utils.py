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
"""Static-shape placement of multimodal embeddings into token embeddings."""

import torch
from vllm.model_executor.models.utils import _flatten_embeddings
from vllm.multimodal.inputs import NestedTensors


class StaticBucketedMMEmbeddings(list[torch.Tensor]):
    """Unsliced multimodal tensors carrying static-shape merge descriptors.

    Each group is `(tensors, indices_cpu, mask_cpu)` where `tensors` is a
    power-of-2 length list of identically shaped `[L, H]` encoder outputs
    (padded with distinct zero tensors when needed), `indices_cpu` is a
    padded-length `int64[P]` gather index tensor into `torch.cat(tensors, dim=0)`,
    and `mask_cpu` is a padded-length `bool[P]` mask selecting rows to overwrite.
    """

    def __init__(
        self,
        groups: list[tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]],
    ) -> None:
        super().__init__([t for tensors, _, _ in groups for t in tensors])
        self.groups = groups


def merge_multimodal_embeddings(
    inputs_embeds: torch.Tensor,
    multimodal_embeddings: NestedTensors | StaticBucketedMMEmbeddings | None,
    is_multimodal: torch.Tensor | None,
) -> torch.Tensor:
    """Write multimodal embeddings into the placeholder rows of `inputs_embeds`.

    `_patch_vllm_merge_multimodal_embeddings` installs this over vLLM's
    `_merge_multimodal_embeddings`. `masked_scatter` and boolean indexing lower
    to data-dependent shapes on TPU, so each row gathers its embedding statically
    and `torch.where` selects it.

    - `inputs_embeds` is `[num_tokens, hidden]` and `is_multimodal` has
      `num_tokens` entries.
    - When `multimodal_embeddings` is a `StaticBucketedMMEmbeddings` produced
      by the runner for chunked prefill, each group concatenates unsliced
      encoder outputs to a power-of-2 count and gathers directly with
      precomputed static-length indices/masks, avoiding live XLA recompiles at
      arbitrary chunk boundaries.
    - For regular `NestedTensors` (including bucket-padded outputs produced by
      `EncoderEmbeds.gather`), indexing stays on device with `cumsum` + `clamp`
      + `torch.where` and no host read, so the gather and merge remain fused
      even when `mm_embeds.shape[0]` is padded to `num_tokens`.
    - Returns `inputs_embeds` when there is nothing to merge and a new tensor
      otherwise; vLLM's version writes into `inputs_embeds`.
    """
    if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
        return inputs_embeds
    if is_multimodal is None:
        raise ValueError("is_multimodal is required when merging multimodal embeddings")

    if isinstance(multimodal_embeddings, StaticBucketedMMEmbeddings):
        if not multimodal_embeddings.groups:
            return inputs_embeds
        if inputs_embeds.dim() != 2 or is_multimodal.numel() != inputs_embeds.shape[0]:
            raise ValueError(
                "Expected [num_tokens, hidden] embeddings and num_tokens mask entries, "
                f"got embeddings of shape {tuple(inputs_embeds.shape)} and "
                f"{is_multimodal.numel()} mask entries"
            )
        out = inputs_embeds
        for tensors, idx_cpu, mask_cpu in multimodal_embeddings.groups:
            if (
                idx_cpu.numel() != inputs_embeds.shape[0]
                or mask_cpu.numel() != inputs_embeds.shape[0]
            ):
                raise ValueError(
                    "Expected static multimodal group indices and mask of length "
                    f"{inputs_embeds.shape[0]}, got {idx_cpu.numel()} and "
                    f"{mask_cpu.numel()}"
                )
            packed = tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=0)
            if packed.device != out.device or packed.dtype != out.dtype:
                packed = packed.to(device=out.device, dtype=out.dtype)
            idx = idx_cpu.to(device=out.device)
            mask = mask_cpu.reshape(-1, 1).to(device=out.device, dtype=torch.bool)
            gathered = packed.index_select(0, idx)
            out = torch.where(mask, gathered, out)
        return out

    mm_embeds = _flatten_embeddings(multimodal_embeddings)
    if mm_embeds.numel() == 0:
        return inputs_embeds
    if inputs_embeds.dim() != 2 or is_multimodal.numel() != inputs_embeds.shape[0]:
        raise ValueError(
            "Expected [num_tokens, hidden] embeddings and num_tokens mask entries, "
            f"got embeddings of shape {tuple(inputs_embeds.shape)} and "
            f"{is_multimodal.numel()} mask entries"
        )

    mm_embeds = mm_embeds.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
    mask = is_multimodal if is_multimodal.ndim == 1 else is_multimodal.reshape(-1)
    if mask.device != inputs_embeds.device or mask.dtype != torch.bool:
        mask = mask.to(device=inputs_embeds.device, dtype=torch.bool)
    idx = torch.cumsum(mask, dim=0, dtype=torch.int32) - 1
    idx = torch.clamp(idx, 0, mm_embeds.shape[0] - 1)
    gathered = mm_embeds[idx]
    return torch.where(mask.unsqueeze(-1), gathered, inputs_embeds)
