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

import contextlib
import contextvars
from collections.abc import Iterator, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from vllm.model_executor.models.utils import _flatten_embeddings
from vllm.multimodal.inputs import NestedTensors

_valid_rows: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "valid_multimodal_rows", default=None
)


@contextlib.contextmanager
def padded_embeddings(valid_rows: int | None) -> Iterator[None]:
    """Merges in this block read only the first `valid_rows` multimodal rows;
    the rest pad them to a token bucket (`EncoderEmbeds.gather`). None: every
    row is an embedding.

    The model's `embed_input_ids` takes vLLM's signature, which carries no row
    count, and may merge several times (Qwen3-VL's deepstack).
    """
    token = _valid_rows.set(valid_rows)
    try:
        yield
    finally:
        _valid_rows.reset(token)


def pad_mm_embeddings_for_bucket(
    mm_inputs: Sequence[Any],
    padded_num_tokens: int,
) -> tuple[list[torch.Tensor], int] | None:
    """Pad plain 2D multimodal embedding tensors to `(padded_num_tokens, hidden)`.

    Shields the `embed_input_ids` graph (`VocabParallelEmbedding` TP collective
    + `index_select` + `torch.where`) from dynamic `N_mm` shapes when plain 2D
    multimodal embeddings are merged eagerly into token embeddings.

    Returns `([padded_tensor], valid_rows)` when all entries are 2D tensors on
    the same device with matching hidden dimension and
    `0 < valid_rows <= padded_num_tokens`. Returns `None` otherwise so zero-row,
    mismatched, or exotic inputs fall through unchanged.
    """
    if not mm_inputs or padded_num_tokens <= 0:
        return None
    tensors: list[torch.Tensor] = []
    hidden: int | None = None
    device: torch.device | None = None
    for item in mm_inputs:
        if not isinstance(item, torch.Tensor):
            return None
        if item.ndim != 2:
            return None
        if hidden is None:
            hidden = int(item.shape[1])
            device = item.device
        elif int(item.shape[1]) != hidden or item.device != device:
            return None
        tensors.append(item)
    flat = tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=0)
    valid_rows = int(flat.shape[0])
    if valid_rows <= 0 or valid_rows > padded_num_tokens:
        return None
    if valid_rows < padded_num_tokens:
        padded = F.pad(flat, (0, 0, 0, padded_num_tokens - valid_rows))
    else:
        padded = flat
    return [padded], valid_rows


def merge_multimodal_embeddings(
    inputs_embeds: torch.Tensor,
    multimodal_embeddings: NestedTensors | None,
    is_multimodal: torch.Tensor | None,
) -> torch.Tensor:
    """Write multimodal embeddings into the placeholder rows of `inputs_embeds`.

    `_patch_vllm_merge_multimodal_embeddings` installs this over vLLM's
    `_merge_multimodal_embeddings`. `masked_scatter` and boolean indexing lower
    to data-dependent shapes on TPU, so each row gathers its embedding with
    `index_select` on a prefix sum of the mask and `where` selects it.

    - `inputs_embeds` is `[num_tokens, hidden]` and `is_multimodal` has
      `num_tokens` entries.
    - The count check and the prefix sum read the mask on the host. Pass a host
      mask, as the runner does; a device mask costs a device read.
    - Returns `inputs_embeds` when there is nothing to merge and a new tensor
      otherwise; vLLM's version writes into `inputs_embeds`.
    - Raises `ValueError` if the mask is missing, if the shapes do not match, or
      if the number of embeddings (the valid rows inside `padded_embeddings`)
      differs from the number of placeholders.
    - Call it eagerly: the host reads cannot be traced into a compiled graph.
    """
    if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
        return inputs_embeds
    if is_multimodal is None:
        raise ValueError("is_multimodal is required when merging multimodal embeddings")

    mm_embeds = _flatten_embeddings(multimodal_embeddings).to(
        device=inputs_embeds.device, dtype=inputs_embeds.dtype
    )
    mask_cpu = is_multimodal.detach().reshape(-1).to(device="cpu", dtype=torch.bool)
    if inputs_embeds.dim() != 2 or mask_cpu.numel() != inputs_embeds.shape[0]:
        raise ValueError(
            "Expected [num_tokens, hidden] embeddings and num_tokens mask entries, "
            f"got embeddings of shape {tuple(inputs_embeds.shape)} and "
            f"{mask_cpu.numel()} mask entries"
        )
    expected = int(mask_cpu.sum().item())
    valid_rows = _valid_rows.get()
    if valid_rows is not None and not 0 <= valid_rows <= mm_embeds.shape[0]:
        raise ValueError(
            f"padded_embeddings valid_rows ({valid_rows}) out of range for "
            f"{mm_embeds.shape[0]} multimodal rows"
        )
    actual = mm_embeds.shape[0] if valid_rows is None else valid_rows
    if actual != expected:
        raise ValueError(
            f"Attempted to assign {actual} multimodal tokens to {expected} placeholders"
        )
    if actual == 0:
        return inputs_embeds

    media_indices_cpu = mask_cpu.to(torch.int64).cumsum(0).sub_(1)
    media_indices_cpu.clamp_(min=0)
    media_indices = media_indices_cpu.to(device=inputs_embeds.device)
    aligned_media = mm_embeds.index_select(0, media_indices)
    mask = is_multimodal.reshape(-1, 1).to(
        device=inputs_embeds.device, dtype=torch.bool
    )
    return torch.where(mask, aligned_media, inputs_embeds)
