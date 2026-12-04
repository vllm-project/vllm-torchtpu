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

import contextlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import torch

_padding_state: "TokenPaddingState | _RowSubsetPadding | None" = None
# Rows past the largest bucket (see `TokenPaddingState.create`). One row would
# keep `[:num_tokens]` inside the buffer; a whole 128-row block (one TPU lane
# tile) keeps the buffer length a multiple of 128 whenever the largest bucket
# is, since `pallas::moe_tp_decode` takes the whole buffer as an operand.
_SPARE_ROWS = 128


# TODO(DRZDONG): move this state onto vLLM's `ForwardContext.is_padding` (the
# runner slices that buffer before the forward and the compile marks dim 0
# dynamic), which also drops the spare rows; done when the MoE layers read the
# mask from the forward context.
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
    # The largest step, in rows. `create` adds spare rows past it; a state
    # built with the constructor has none (0: the whole mask).
    max_local_tokens: int = 0

    # SharedFeatures.token_padding_reuse: skip an update that would rewrite
    # the mask with the rows it already holds. Only `update` writes the mask.
    reuse: bool = False
    _written: tuple[int, int] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.max_local_tokens:
            self.max_local_tokens = self.local_padding_mask.shape[0]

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
        # `_SPARE_ROWS` past the largest bucket: get_local_padding_mask()
        # then never slices the whole buffer, so Dynamo guards the token count
        # from above only. Slicing the full buffer at the largest bucket made
        # it guard num_tokens >= max and specialize the dynamic dim when that
        # bucket is also the profile-run size (--max-num-batched-tokens 4096).
        local_padding_mask = torch.zeros(
            max_local_tokens + _SPARE_ROWS, dtype=torch.bool, device=device
        )
        local_valid_tokens = (
            torch.zeros(1, dtype=torch.int32, device=device)
            if track_valid_tokens
            else None
        )
        from vllm_torchtpu import model_features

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
            max_local_tokens=max_local_tokens,
            reuse=model_features.current().token_padding_reuse,
        )

    def update(self, local_valid_tokens: int, local_padded_tokens: int) -> None:
        """Write this rank's token padding mask (and valid count if enabled)."""
        if local_padded_tokens > self.max_local_tokens:
            # The runner sizes the state for its largest step (drafter
            # included): a longer one would spill into the spare rows.
            raise ValueError(
                f"Token padding step of {local_padded_tokens} rows exceeds the "
                f"largest step ({self.max_local_tokens})."
            )
        key = (local_valid_tokens, local_padded_tokens)
        if self.reuse and key == self._written:
            return
        host = torch.zeros(self.local_padding_mask.shape[0], dtype=torch.bool)
        host[local_valid_tokens:local_padded_tokens] = True
        # Synchronous copy since the host tensor is temporary.
        self.local_padding_mask.copy_(host)
        if self.local_valid_tokens is not None:
            self.local_valid_tokens.copy_(
                torch.tensor([local_valid_tokens], dtype=torch.int32)
            )
        self._written = key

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


class _RowSubsetPadding:
    """A TokenPaddingState's mask seen through a row selection, read lazily so
    a forward that never reads the mask does not trace it. Its mask has the
    subset's rows only, not the base state's allocated length."""

    def __init__(
        self, base: TokenPaddingState, select: Callable[[torch.Tensor], torch.Tensor]
    ) -> None:
        self._base, self._select = base, select

    @property
    def local_padding_mask(self) -> torch.Tensor:
        return self._select(self._base.local_padding_mask)

    @property
    def local_valid_tokens(self) -> torch.Tensor | None:
        return self._base.local_valid_tokens

    def get_local_padding_mask(self, num_tokens: int) -> torch.Tensor:
        return self.local_padding_mask[:num_tokens]

    def update(self, local_valid_tokens: int, local_padded_tokens: int) -> None:
        self._base.update(local_valid_tokens, local_padded_tokens)


@contextlib.contextmanager
def padding_of_rows(select: Callable[[torch.Tensor], torch.Tensor]) -> Iterator[None]:
    """Inside, a forward over a reordering or subset of the step's rows sees
    those rows' padding: ``select`` maps the step's per-row mask to the rows'
    mask, in their order (traced, so it may index the device mask). A model
    whose layers see the step's rows reordered (e.g. sequence-parallel row
    pieces) wraps that part of its forward in it."""
    global _padding_state
    saved = _padding_state
    if isinstance(saved, TokenPaddingState):
        _padding_state = _RowSubsetPadding(saved, select)
    try:
        yield
    finally:
        _padding_state = saved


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
    # The spare rows past the largest bucket are not step rows.
    mask_len = state.max_local_tokens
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
