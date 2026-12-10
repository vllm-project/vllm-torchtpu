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

from dataclasses import dataclass, field

import torch
from vllm.distributed import parallel_state as _parallel_state

from vllm_torchtpu.distributed import pcp as _pcp

_padding_state: "TokenPaddingState | None" = None


@dataclass
class TokenPaddingState:
    """Track token padding."""

    local_padding_mask: torch.Tensor
    # This rank's valid-token count as a 1-element int32 device tensor, read by
    # every MoE layer; allocated and updated only with track_valid_tokens=True.
    local_valid_tokens: torch.Tensor | None = None
    # Sequence-parallel MoE only: this rank's TP rank as a 1-element int64
    # device tensor, and the TP group size. The mask covers the DP rank's whole
    # step and TP rank r owns rows [r * n, (r + 1) * n) of it.
    sequence_parallel_rank: torch.Tensor | None = None
    sequence_parallel_size: int = 1
    # Padded row range and valid-token count last written (None: unwritten),
    # so unchanged calls skip redundant host-to-device copies.
    _written: tuple[int, int] | None = field(default=None, init=False, repr=False)
    _written_valid_tokens: int | None = field(default=None, init=False, repr=False)

    @classmethod
    def create(
        cls,
        max_local_tokens: int,
        device,
        *,
        track_valid_tokens: bool = False,
        sequence_parallel_rank: int | None = None,
        sequence_parallel_size: int = 1,
    ) -> "TokenPaddingState":
        local_padding_mask = torch.zeros(
            max_local_tokens, dtype=torch.bool, device=device
        )
        local_valid_tokens = (
            torch.zeros(1, dtype=torch.int32, device=device)
            if track_valid_tokens
            else None
        )
        rank = (
            None
            if sequence_parallel_rank is None
            else torch.tensor(
                [sequence_parallel_rank], dtype=torch.int64, device=device
            )
        )
        return cls(
            local_padding_mask=local_padding_mask,
            local_valid_tokens=local_valid_tokens,
            sequence_parallel_rank=rank,
            sequence_parallel_size=sequence_parallel_size,
        )

    def update(self, local_valid_tokens: int, local_padded_tokens: int) -> None:
        """Write this rank's token padding mask (and valid count if enabled).

        Args:
            local_valid_tokens: Leading valid row count for the upcoming step.
            local_padded_tokens: Total padded row count for the upcoming step.

        Raises:
            ValueError: If either count is negative, ``local_valid_tokens``
                exceeds ``local_padded_tokens``, or ``local_padded_tokens``
                exceeds the allocated mask capacity.
        """
        max_tokens = self.local_padding_mask.shape[0]
        if local_valid_tokens < 0 or local_padded_tokens < 0:
            msg = (
                "TokenPaddingState.update requires non-negative counts, got "
                f"local_valid_tokens={local_valid_tokens}, "
                f"local_padded_tokens={local_padded_tokens}"
            )
            raise ValueError(msg)
        if local_padded_tokens > max_tokens:
            msg = (
                f"local_padded_tokens ({local_padded_tokens}) exceeds padding "
                f"mask capacity ({max_tokens})"
            )
            raise ValueError(msg)
        if local_valid_tokens > local_padded_tokens:
            msg = (
                f"local_valid_tokens ({local_valid_tokens}) exceeds "
                f"local_padded_tokens ({local_padded_tokens})"
            )
            raise ValueError(msg)
        padded_rows = (
            (0, 0)
            if local_valid_tokens == local_padded_tokens
            else (local_valid_tokens, local_padded_tokens)
        )
        if self._written != padded_rows:
            host = torch.zeros(max_tokens, dtype=torch.bool)
            host[local_valid_tokens:local_padded_tokens] = True
            # Synchronous copy since the host tensor is temporary.
            self.local_padding_mask.copy_(host)
            self._written = padded_rows
        if (
            self.local_valid_tokens is not None
            and self._written_valid_tokens != local_valid_tokens
        ):
            self.local_valid_tokens.copy_(
                torch.tensor([local_valid_tokens], dtype=torch.int32)
            )
            self._written_valid_tokens = local_valid_tokens

    def get_local_padding_mask(self, num_tokens: int) -> torch.Tensor:
        return self.local_padding_mask[:num_tokens]


def set_padding_state(state: "TokenPaddingState | None") -> None:
    global _padding_state
    _padding_state = state


def get_local_valid_tokens() -> torch.Tensor | None:
    """Return this rank's 1-element int32 valid-row count tensor, or None."""
    if _padding_state is None:
        return None
    return _padding_state.local_valid_tokens


def mark_padding(num_valid_tokens: int, num_padded_tokens: int) -> None:
    """Describe the rows of the next forward: [num_valid_tokens,
    num_padded_tokens) are padding. A no-op when no padding state is set.

    The mask is shared by every forward on this rank, so a forward whose rows
    differ from the target step's (a drafter) must call this before it runs.
    """
    if _padding_state is not None:
        _padding_state.update(num_valid_tokens, num_padded_tokens)


def _local_padding_mask(
    state: TokenPaddingState, num_tokens: int, is_sequence_parallel: bool
) -> torch.Tensor:
    """The padding mask of this rank's `num_tokens` local rows.

    Under sequence-parallel MoE the rows are this TP rank's shard of the step.
    The shard is selected with the rank as a device tensor, not a Python int,
    so every TP rank traces the same graph.
    """
    if not is_sequence_parallel:
        return state.get_local_padding_mask(num_tokens)
    if state.sequence_parallel_rank is None:
        raise ValueError(
            "Sequence-parallel MoE needs a TokenPaddingState created with "
            "sequence_parallel_rank."
        )
    tp_size = state.sequence_parallel_size
    mask_len = state.local_padding_mask.shape[0]
    if mask_len < tp_size * num_tokens:
        raise ValueError(
            f"Sequence-parallel MoE padding mask length ({mask_len}) cannot "
            f"cover tp_size ({tp_size}) * num_tokens ({num_tokens})."
        )
    shards = state.local_padding_mask[: tp_size * num_tokens].reshape(
        tp_size, num_tokens
    )
    return shards.index_select(0, state.sequence_parallel_rank)[0]


def _padding_rows(
    num_rows: int,
    *,
    is_local_tensor: bool,
    is_sequence_parallel: bool,
) -> torch.Tensor | None:
    """Return boolean mask marking padded rows among ``num_rows``, or None.

    Args:
        num_rows: Number of routing rows to mask.
        is_local_tensor: Whether rows are rank-local (skipping DP/PCP gather).
        is_sequence_parallel: Whether local rows are this TP rank's SP shard.

    Returns:
        Boolean tensor of shape ``[num_rows]`` where True marks padding, or
        None if no ``TokenPaddingState`` is active.
    """
    if _padding_state is None:
        return None
    if is_local_tensor:
        return _local_padding_mask(_padding_state, num_rows, is_sequence_parallel)
    dp_group = _parallel_state.get_dp_group()
    pcp_group = _pcp.get_pcp_group()
    dp_size = int(dp_group.world_size) if dp_group is not None else 1
    pcp_size = int(pcp_group.world_size) if pcp_group is not None else 1
    if dp_size > 1 or pcp_size > 1:
        local_padding = _padding_state.get_local_padding_mask(
            num_rows // (dp_size * pcp_size)
        ).to(torch.int8)
        # TPU collectives may not support bool, so encode the mask as int8.
        if dp_group is not None and dp_size > 1:
            local_padding = dp_group.all_gather(local_padding, dim=0)
        if pcp_group is not None and pcp_size > 1:
            local_padding = pcp_group.all_gather(local_padding, dim=0)
        return local_padding.ne(0)
    return _padding_state.get_local_padding_mask(num_rows)


def zero_routing_weights_for_padding(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    is_local_tensor: bool = False,
    is_sequence_parallel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Set routing weights to 0 for padded tokens.

    A padded token keeps its selected expert ids but gets zero gate
    weight, which tells the fused MoE to skip the expert computation.

    Args:
        topk_ids: Selected expert IDs for each token.
        topk_weights: Routing weights for each token.
        is_local_tensor: Whether topk_ids and topk_weights are local tensors
            (i.e. not yet gathered across ranks). If True, skips DP/PCP
            all_gather, and under sequence-parallel MoE slices this TP rank's
            shard of ``local_padding_mask``.
        is_sequence_parallel: Whether the enclosing MoE layer is token-sharded
            across the TP group (sequence parallel).

    Returns:
        tuple[torch.Tensor, torch.Tensor]: The (topk_ids, topk_weights) tensors
            with routing weights zeroed for padded tokens.
    """
    is_padding = _padding_rows(
        topk_ids.shape[0],
        is_local_tensor=is_local_tensor,
        is_sequence_parallel=is_sequence_parallel,
    )
    if is_padding is None:
        return topk_ids, topk_weights
    topk_weights = torch.where(
        is_padding[:, None], torch.zeros_like(topk_weights), topk_weights
    )
    return topk_ids, topk_weights


def drop_padded_routes(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    is_local_tensor: bool = False,
    is_sequence_parallel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Leave padded tokens unrouted by setting expert ID -1 and weight 0.

    Args:
        topk_ids: Selected expert IDs for each token.
        topk_weights: Routing weights for each token.
        is_local_tensor: Whether inputs are local to this rank.
        is_sequence_parallel: Whether local rows are a TP sequence-parallel shard.

    Returns:
        Tuple ``(topk_ids, topk_weights)`` with padded rows masked to ``(-1, 0)``.
    """
    is_padding = _padding_rows(
        topk_ids.shape[0],
        is_local_tensor=is_local_tensor,
        is_sequence_parallel=is_sequence_parallel,
    )
    if is_padding is None:
        return topk_ids, topk_weights
    rows = is_padding[:, None]
    topk_ids = torch.where(rows, torch.full_like(topk_ids, -1), topk_ids)
    topk_weights = torch.where(rows, torch.zeros_like(topk_weights), topk_weights)
    return topk_ids, topk_weights


def mask_router_logits_for_padding(
    router_logits: torch.Tensor, is_sequence_parallel: bool = False
) -> torch.Tensor:
    """Replace padded rows of local router_logits with NaN.

    Used by the fused EP MoE path (`fused_moe_ep`), which takes this rank's
    local tokens and performs top-k routing inside the JAX program. A row of
    NaNs produces non-finite routing scores under every scoring function
    (softmax, sigmoid, sqrtsoftplus), causing `fused_ep_moe_v2` to mark the
    row as unrouted (`topk_weights = 0.0`, `topk_idx = e_total`) so it is
    skipped by the routing histogram, slab scatters, cross-chip DMAs, and
    expert matmuls.

    `is_sequence_parallel` says the rows are this TP rank's shard of the step
    (a sequence-parallel MoE layer).
    """
    if _padding_state is None:
        return router_logits
    is_padding = _local_padding_mask(
        _padding_state, router_logits.shape[0], is_sequence_parallel
    )
    return torch.where(is_padding[:, None], float("nan"), router_logits)
