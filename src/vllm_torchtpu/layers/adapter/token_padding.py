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


# TODO(DRZDONG): move this state onto vLLM's `ForwardContext.is_padding` (the
# runner slices that buffer before the forward and the compile marks dim 0
# dynamic), and replace `padding_of_rows`'s save/replace/restore of the module
# global with `override_forward_context`; done when the MoE layers read the
# mask from the forward context.
@dataclass
class TokenPaddingState:
    """Track token padding."""

    local_padding_mask: torch.Tensor
    # Sequence-parallel MoE only: this rank's TP rank as a 1-element int64
    # device tensor, and the TP group size. The mask covers the DP rank's whole
    # step and TP rank r owns rows [r * n, (r + 1) * n) of it.
    sequence_parallel_rank: torch.Tensor | None = None
    sequence_parallel_size: int = 1
    retain_host: Callable[[torch.Tensor], None] | None = None
    # Padded row range last written (None: unwritten), so unchanged calls
    # skip redundant host-to-device copies.
    _written: tuple[int, int] | None = field(default=None, init=False, repr=False)

    @classmethod
    def create(
        cls,
        max_local_tokens: int,
        device,
        *,
        sequence_parallel_rank: int | None = None,
        sequence_parallel_size: int = 1,
        retain_host: Callable[[torch.Tensor], None] | None = None,
    ) -> "TokenPaddingState":
        local_padding_mask = torch.zeros(
            max_local_tokens, dtype=torch.bool, device=device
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
            sequence_parallel_rank=rank,
            sequence_parallel_size=sequence_parallel_size,
            retain_host=retain_host,
        )

    def update(self, local_valid_tokens: int, local_padded_tokens: int) -> None:
        """Write this rank's token padding mask without blocking the stream.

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
            if self.retain_host is not None:
                self.retain_host(host)
            self.local_padding_mask.copy_(host, non_blocking=True)
            self._written = padded_rows

    def get_local_padding_mask(self, num_tokens: int) -> torch.Tensor:
        return self.local_padding_mask[:num_tokens]


def set_padding_state(state: "TokenPaddingState | None") -> None:
    global _padding_state
    _padding_state = state


class _RowSubsetPadding:
    """A TokenPaddingState's mask seen through a row selection, read lazily so
    a forward that never reads the mask does not trace it. Its mask has the
    subset's rows only, not the base state's allocated length. A nested
    selection maps the rows of the enclosing one."""

    def __init__(
        self,
        base: "TokenPaddingState | _RowSubsetPadding",
        select: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        self._base, self._select = base, select

    @property
    def local_padding_mask(self) -> torch.Tensor:
        return self._select(self._base.local_padding_mask)

    def get_local_padding_mask(self, num_tokens: int) -> torch.Tensor:
        return self.local_padding_mask[:num_tokens]

    def update(self, local_valid_tokens: int, local_padded_tokens: int) -> None:
        self._base.update(local_valid_tokens, local_padded_tokens)


@contextlib.contextmanager
def padding_of_rows(select: Callable[[torch.Tensor], torch.Tensor]) -> Iterator[None]:
    """Inside, a forward over a reordering or subset of the step's rows sees
    those rows' padding: ``select`` maps the step's per-row mask to the rows'
    mask, in their order (traced, so it may index the device mask). A model
    whose layers see the step's rows reordered (e.g. row pieces of a
    non-MoE sequence-parallel part) wraps that part of its forward in it.

    Limits:
      - ``select`` gets the whole mask buffer, which is at least as long as
        the largest step, not the step's ``num_tokens`` rows. It must pick
        rows by index; a ``select`` that reshapes its input maps rows past the
        step.
      - A sequence-parallel MoE layer inside raises ``NotImplementedError``:
        its TP shard is a slice of the step's rows in step order, which a
        selection does not have.
    """
    global _padding_state
    saved = _padding_state
    if saved is not None:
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
    state: "TokenPaddingState | _RowSubsetPadding",
    num_tokens: int,
    is_sequence_parallel: bool,
) -> torch.Tensor:
    """The padding mask of this rank's `num_tokens` local rows.

    Under sequence-parallel MoE the rows are this TP rank's shard of the step.
    The shard is selected with the rank as a device tensor, not a Python int,
    so every TP rank traces the same graph.
    """
    if not is_sequence_parallel:
        return state.get_local_padding_mask(num_tokens)
    if isinstance(state, _RowSubsetPadding):
        # This rank's shard is a slice of the step's rows in step order; a
        # selection has no such shard.
        raise NotImplementedError(
            "Sequence-parallel MoE inside padding_of_rows is not supported."
        )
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


def get_padding_mask_for_tokens(
    num_tokens: int,
    *,
    is_local_tensor: bool = False,
    is_sequence_parallel: bool = False,
) -> torch.Tensor | None:
    """Return a 1-D bool padding mask (True = padded) for ``num_tokens`` rows.

    Returns ``None`` when no padding state is active. When ``is_local_tensor``
    is True, skips DP/PCP all_gather (and under sequence-parallel MoE slices
    this TP rank's shard of ``local_padding_mask``). Otherwise gathers the
    local mask across DP and PCP when either group has more than one rank.
    """
    if _padding_state is None:
        return None
    if is_sequence_parallel and isinstance(_padding_state, _RowSubsetPadding):
        # Raise for gathered rows too: a selection has no TP shard to gather.
        raise NotImplementedError(
            "Sequence-parallel MoE inside padding_of_rows is not supported."
        )
    if is_local_tensor:
        return _local_padding_mask(_padding_state, num_tokens, is_sequence_parallel)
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
        return local_padding.ne(0)
    return _padding_state.get_local_padding_mask(num_tokens)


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
    is_padding = get_padding_mask_for_tokens(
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
    is_padding = get_padding_mask_for_tokens(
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
