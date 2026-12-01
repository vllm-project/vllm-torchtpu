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

from collections import OrderedDict
from dataclasses import dataclass, field

import torch
from vllm.forward_context import get_forward_context, is_forward_context_available

from vllm_torchtpu import envs

_padding_state: "TokenPaddingState | None" = None


_MAX_DEVICE_MASKS = 64


@dataclass
class TokenPaddingState:
    """Track token padding."""

    local_padding_mask: torch.Tensor
    # Recently used masks already on the device, by (valid, padded) rows.
    # Decode steps repeat a handful of these, so the mask is refreshed with an
    # async device copy instead of a synchronous host-to-device one.
    _device_masks: OrderedDict[tuple[int, int], torch.Tensor] = field(
        default_factory=OrderedDict, repr=False
    )

    @classmethod
    def create(cls, max_local_tokens: int, device) -> "TokenPaddingState":
        local_padding_mask = torch.zeros(
            max_local_tokens, dtype=torch.bool, device=device
        )
        return cls(local_padding_mask=local_padding_mask)

    def update(self, local_valid_tokens: int, local_padded_tokens: int) -> None:
        """Write this rank's token padding mask."""
        key = (local_valid_tokens, local_padded_tokens)
        device_mask = self._device_masks.get(key)
        if device_mask is not None:
            self._device_masks.move_to_end(key)
            self.local_padding_mask.copy_(device_mask)
            return
        host = torch.zeros(self.local_padding_mask.shape[0], dtype=torch.bool)
        host[local_valid_tokens:local_padded_tokens] = True
        # Synchronous copy since the host tensor is temporary.
        self.local_padding_mask.copy_(host)
        self._device_masks[key] = self.local_padding_mask.clone()
        if len(self._device_masks) > _MAX_DEVICE_MASKS:
            self._device_masks.popitem(last=False)

    def get_local_padding_mask(self, num_tokens: int) -> torch.Tensor:
        return self.local_padding_mask[:num_tokens]


def set_padding_state(state: "TokenPaddingState | None") -> None:
    global _padding_state
    _padding_state = state


def mark_padding(num_valid_tokens: int, num_padded_tokens: int) -> None:
    """Describe the rows of the next forward: [num_valid_tokens,
    num_padded_tokens) are padding. A no-op when no padding state is set.

    The mask is shared by every forward on this rank, so a forward whose rows
    differ from the target step's (a drafter) must call this before it runs.
    """
    if _padding_state is not None:
        _padding_state.update(num_valid_tokens, num_padded_tokens)


def _current_attn_metadata(context) -> object | None:
    """The attention metadata of the ubatch this forward belongs to."""
    attn_metadata = getattr(context, "attn_metadata", None)
    if isinstance(attn_metadata, (list, tuple)):
        # DBO splits a step into micro-batches; each carries its own metadata.
        from vllm.forward_context import dbo_current_ubatch_id

        ubatch = dbo_current_ubatch_id()
        if ubatch >= len(attn_metadata):
            return None
        attn_metadata = attn_metadata[ubatch]
    if not isinstance(attn_metadata, dict) or not attn_metadata:
        return None
    return next(iter(attn_metadata.values()))


def _stage_padding_rows(stage_metadata, num_rows: int):
    """`[num_rows]` mask derived in-graph from the stage's own metadata.

    `query_start_loc[-1]` is this stage's real row count: the runner pads
    request slots past `num_reqs` with that value, CED sets the last replay
    bound to the kept rows, and a dummy step carries zeros. `input_positions`
    holds one entry per stage row, so it also proves the mask describes
    `num_rows` rows rather than a differently shaped caller.
    """
    query_start_loc = getattr(stage_metadata, "query_start_loc", None)
    positions = getattr(stage_metadata, "input_positions", None)
    if query_start_loc is None or positions is None:
        return None
    if query_start_loc.numel() < 2 or query_start_loc.device != positions.device:
        return None
    if query_start_loc.dtype not in (torch.int32, torch.int64):
        return None
    position_rows = positions.shape[-1] if positions.ndim > 1 else positions.shape[0]
    if position_rows != num_rows:
        # Sequence-parallel callers shard rows (`num_rows == pos_rows / sp`);
        # their prefix is not the mask of these rows, so do not derive one.
        return None
    rows = torch.arange(
        num_rows, dtype=query_start_loc.dtype, device=query_start_loc.device
    )
    return rows >= query_start_loc[-1]


def local_padding_rows(num_rows: int) -> torch.Tensor | None:
    """This rank's `[num_rows]` padding mask, or None when rows are all real.

    With `TPU_MOE_SKIP_PADDED_TOKENS=0` there is no mask at all. Otherwise the
    stage's metadata derives one in-graph from the device-resident
    `query_start_loc[-1]` (no host allocation, no H2D copy); a model that
    supplies an explicit mask wins, and the runner's persistent mask remains
    the fallback for callers without attention metadata.
    """
    if not envs.TPU_MOE_SKIP_PADDED_TOKENS:
        return None
    mask = None
    if is_forward_context_available():
        context = get_forward_context()
        stage_mask = context.additional_kwargs.get("token_padding_mask")
        if stage_mask is not None:
            return stage_mask if stage_mask.shape[0] == num_rows else None
        stage_metadata = _current_attn_metadata(context)
        if stage_metadata is not None:
            mask = _stage_padding_rows(stage_metadata, num_rows)
    if mask is None and _padding_state is not None:
        mask = _padding_state.get_local_padding_mask(num_rows)
    if mask is None or mask.shape[0] != num_rows:
        return None
    return mask


def zero_routing_weights_for_padding(
    topk_ids: torch.Tensor, topk_weights: torch.Tensor, is_local_tensor: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Set routing weights to 0 for padded tokens.

    A padded token keeps its selected expert ids but gets zero gate
    weight, which tells the fused MoE to skip the expert computation.

    Args:
        topk_ids: Selected expert IDs for each token.
        topk_weights: Routing weights for each token.
        is_local_tensor: Whether topk_ids and topk_weights are local tensors
            (i.e. not gathered across DP ranks). If True, skips DP all_gather.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: The (topk_ids, topk_weights) tensors
            with routing weights zeroed for padded tokens.
    """
    # A model may compact a sub-batch after the runner prepared its persistent
    # mask. Such a stage supplies a mask in its own routing-row layout; do not
    # reuse the enclosing batch's valid-token prefix for these rows.
    if not envs.TPU_MOE_SKIP_PADDED_TOKENS:
        return topk_ids, topk_weights
    if is_forward_context_available():
        stage_mask = get_forward_context().additional_kwargs.get("token_padding_mask")
        if stage_mask is not None:
            return topk_ids, topk_weights.masked_fill(stage_mask[:, None], 0)
    if _padding_state is None:
        return topk_ids, topk_weights
    num_tokens = topk_ids.shape[0]
    if is_local_tensor:
        is_padding = _padding_state.get_local_padding_mask(num_tokens)
    else:
        from vllm.distributed.parallel_state import get_dp_group

        dp_group = get_dp_group()
        dp_size = dp_group.world_size
        if dp_size > 1:
            local_padding = _padding_state.get_local_padding_mask(num_tokens // dp_size)
            # TPU collectives may not support bool, so encode the mask as int8.
            gathered_padding = dp_group.all_gather(local_padding.to(torch.int8), dim=0)
            is_padding = gathered_padding.ne(0)
        else:
            is_padding = _padding_state.get_local_padding_mask(num_tokens)
    topk_weights = torch.where(
        is_padding[:, None], torch.zeros_like(topk_weights), topk_weights
    )
    return topk_ids, topk_weights
