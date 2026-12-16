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

_padding_state: "TokenPaddingState | None" = None


def pack_token_counts(valid: int, padded: int) -> int:
    """(valid, padded) as one int32, padded in the high 15 bits and valid in
    the low 16, each saturated: a Pallas kernel takes a 1-element operand as
    a scalar, while a 2-element one costs it a copy into SMEM per call
    (0.55 us measured)."""
    return (min(padded, 0x7FFF) << 16) | min(valid, 0xFFFF)


@dataclass
class TokenPaddingState:
    """Track token padding."""

    local_padding_mask: torch.Tensor
    # This rank's valid-token count as a 1-element int32 device tensor, read by
    # every MoE layer; allocated and updated only with track_valid_tokens=True.
    local_valid_tokens: torch.Tensor | None = None
    # This rank's (valid, padded) token counts packed by pack_token_counts
    # into a 1-element int32 device tensor, read by the low-latency TP
    # all-reduce; allocated and updated only with track_token_counts=True.
    local_token_counts: torch.Tensor | None = None
    # Sequence-parallel MoE only: this rank's TP rank as a 1-element int64
    # device tensor, and the TP group size. The mask covers the DP rank's whole
    # step and TP rank r owns rows [r * n, (r + 1) * n) of it.
    sequence_parallel_rank: torch.Tensor | None = None
    sequence_parallel_size: int = 1
    # (valid, padded) of the last write: the mask and count are functions of
    # it, so an unchanged step (every steady decode step) skips the copies.
    _written: tuple[int, int] | None = field(default=None, repr=False)

    @classmethod
    def create(
        cls,
        max_local_tokens: int,
        device,
        *,
        track_valid_tokens: bool = False,
        track_token_counts: bool = False,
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
        local_token_counts = (
            torch.zeros(1, dtype=torch.int32, device=device)
            if track_token_counts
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
            local_token_counts=local_token_counts,
            sequence_parallel_rank=rank,
            sequence_parallel_size=sequence_parallel_size,
        )

    def update(self, local_valid_tokens: int, local_padded_tokens: int) -> None:
        """Write this rank's token padding mask (and counts if enabled)."""
        if self._written == (local_valid_tokens, local_padded_tokens):
            return
        host = torch.zeros(self.local_padding_mask.shape[0], dtype=torch.bool)
        host[local_valid_tokens:local_padded_tokens] = True
        # Synchronous copy since the host tensor is temporary.
        self.local_padding_mask.copy_(host)
        if self.local_valid_tokens is not None:
            self.local_valid_tokens.copy_(
                torch.tensor([local_valid_tokens], dtype=torch.int32)
            )
        if self.local_token_counts is not None:
            self.local_token_counts.copy_(
                torch.tensor(
                    [pack_token_counts(local_valid_tokens, local_padded_tokens)],
                    dtype=torch.int32,
                )
            )
        self._written = (local_valid_tokens, local_padded_tokens)

    def clear_token_counts(self) -> None:
        """Write counts whose padded 0 matches no partial, until the next
        update (which writes again)."""
        if self.local_token_counts is not None:
            self.local_token_counts.zero_()
            self._written = None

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


def get_local_token_counts() -> torch.Tensor | None:
    """Return this rank's 1-element int32 packed (valid, padded) token counts
    tensor (pack_token_counts), or None."""
    if _padding_state is None:
        return None
    return _padding_state.local_token_counts


def clear_token_counts() -> None:
    """For forwards whose rows the stored counts do not describe (an encoder,
    a multi-chunk draft): see TokenPaddingState.clear_token_counts. A no-op
    without a padding state."""
    if _padding_state is not None:
        _padding_state.clear_token_counts()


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
    if _padding_state is None:
        return topk_ids, topk_weights
    num_tokens = topk_ids.shape[0]
    if is_local_tensor:
        is_padding = _local_padding_mask(
            _padding_state, num_tokens, is_sequence_parallel
        )
    else:
        from vllm.distributed.parallel_state import get_dp_group

        from vllm_torchtpu.distributed.pcp import get_pcp_group

        dp_group = get_dp_group()
        pcp_group = get_pcp_group()
        dp_size = int(dp_group.world_size) if dp_group is not None else 1
        pcp_size = int(pcp_group.world_size) if pcp_group is not None else 1
        if dp_size > 1 or pcp_size > 1:
            local_padding = _padding_state.get_local_padding_mask(
                num_tokens // (dp_size * pcp_size)
            ).to(torch.int8)
            # TPU collectives may not support bool, so encode the mask as int8.
            if dp_group is not None and dp_size > 1:
                local_padding = dp_group.all_gather(local_padding, dim=0)
            if pcp_group is not None and pcp_size > 1:
                local_padding = pcp_group.all_gather(local_padding, dim=0)
            is_padding = local_padding.ne(0)
        else:
            is_padding = _padding_state.get_local_padding_mask(num_tokens)
    topk_weights = torch.where(
        is_padding[:, None], torch.zeros_like(topk_weights), topk_weights
    )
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
