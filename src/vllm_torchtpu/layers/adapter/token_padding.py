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

from vllm_torchtpu.bounded_cache import BoundedCache

# Entries of the padding state's device caches; the oldest is evicted first.
MASK_CACHE_SIZE = 128
VALID_CACHE_SIZE = 256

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
    # This rank's valid-token count as a 1-element int32 device tensor, read by
    # every MoE layer; allocated and updated only with track_valid_tokens=True.
    local_valid_tokens: torch.Tensor | None = None
    # Sequence-parallel MoE only: this rank's TP rank as a 1-element int64
    # device tensor, and the TP group size. The mask covers the DP rank's whole
    # step and TP rank r owns rows [r * n, (r + 1) * n) of it.
    sequence_parallel_rank: torch.Tensor | None = None
    sequence_parallel_size: int = 1
    # (valid, padded) counts the mask was last written for.
    _last_counts: tuple[int, int] | None = field(default=None, init=False)
    _mask_has_true: bool = field(default=True, init=False)
    _zero_mask_dev: torch.Tensor | None = field(default=None, init=False, repr=False)
    _mask_cache: BoundedCache[tuple[int, int], torch.Tensor] = field(
        default_factory=lambda: BoundedCache(MASK_CACHE_SIZE), init=False, repr=False
    )
    _valid_cache: BoundedCache[int, torch.Tensor] = field(
        default_factory=lambda: BoundedCache(VALID_CACHE_SIZE),
        init=False,
        repr=False,
    )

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
        """Write this rank's token padding mask (and valid count if enabled)
        if its counts changed.

        Caches device-resident mask and valid-count tensors per
        ``(local_valid_tokens, local_padded_tokens)`` and skips rewriting
        ``local_padding_mask`` when transitioning between unpadded sizes, so
        repeated mixed-step transitions avoid host-to-device copies. A count
        pair uploads synchronously when it is not cached; a full cache evicts
        its oldest entry to admit it. Every tensor is built on the host and
        uploaded, so the only device ops are uploads and copies.
        """
        valid = int(local_valid_tokens)
        padded = int(local_padded_tokens)
        counts = (valid, padded)
        if counts == self._last_counts:
            return
        self._last_counts = counts
        dev = self.local_padding_mask.device
        need_true = valid < padded
        if need_true:
            mask_dev = self._mask_cache.get(counts)
            if mask_dev is None:
                host = torch.zeros(self.local_padding_mask.shape[0], dtype=torch.bool)
                host[valid:padded] = True
                mask_dev = host.to(device=dev)
                self._mask_cache.put(counts, mask_dev)
            self.local_padding_mask.copy_(mask_dev)
            self._mask_has_true = True
        elif self._mask_has_true:
            if self._zero_mask_dev is None:
                # Uploaded like the cached masks. On TPU a device op such as
                # zeros_like is a program of its own, compiled at the first
                # unpadded step after a padded one, after warmup.
                self._zero_mask_dev = torch.zeros(
                    self.local_padding_mask.shape, dtype=torch.bool
                ).to(device=dev)
            self.local_padding_mask.copy_(self._zero_mask_dev)
            self._mask_has_true = False
        if self.local_valid_tokens is not None:
            valid_dev = self._valid_cache.get(valid)
            if valid_dev is None:
                valid_dev = torch.tensor([valid], dtype=torch.int32, device=dev)
                self._valid_cache.put(valid, valid_dev)
            self.local_valid_tokens.copy_(valid_dev)

    def get_local_padding_mask(self, num_tokens: int) -> torch.Tensor:
        return self.local_padding_mask[:num_tokens]

    def get_local_valid_tokens(self) -> torch.Tensor | None:
        """This engine's valid-token count for the step."""
        return self.local_valid_tokens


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

    @property
    def local_valid_tokens(self) -> torch.Tensor | None:
        if self._base.local_valid_tokens is None:
            return None
        # The count says rows [0, count) are valid: a selection of rows in
        # another order has no such prefix.
        raise NotImplementedError(
            "padding_of_rows: the valid-row count (TPU_MOE_SKIP_PADDED_TOKENS "
            "on an unquantized MoE) cannot describe a row selection."
        )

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


def _retain_rank(state: TokenPaddingState, mask: torch.Tensor) -> torch.Tensor:
    """``mask``, unchanged, with a read of the state's TP rank, for a
    replicated step: the model branches on the row threshold, so the two step
    forms are separate traces, the sliced one reads the rank to select its
    shard, and the warmup hands a bucket over only between traces that lift
    the same buffers (as ``small_all_reduce_op.retain``). A read whose result
    is dead would be eliminated, so it rides on the mask: ``rank.ne(rank)``
    is all False."""
    from vllm_torchtpu.compilation import shape_variants

    rank = state.sequence_parallel_rank
    if rank is None or not shape_variants.in_warmup():
        return mask
    return mask | rank.ne(rank)


def _local_padding_mask(
    state: "TokenPaddingState | _RowSubsetPadding",
    num_tokens: int,
    is_sequence_parallel: bool,
) -> torch.Tensor:
    """The padding mask of this rank's `num_tokens` local rows.

    Under sequence-parallel MoE the rows are this TP rank's shard of the step,
    unless the step runs replicated (below the layout's row threshold,
    `sequence_parallel.rows_are_replicated`): then every rank holds every row.
    The shard is selected with the rank as a device tensor, not a Python int,
    so every TP rank traces the same graph.

    In the warmup a replicated step reads the rank too, without using it
    (`_retain_rank`).
    """
    if not is_sequence_parallel:
        return state.get_local_padding_mask(num_tokens)
    if isinstance(state, _RowSubsetPadding):
        # This rank's shard is a slice of the step's rows in step order; a
        # selection has no such shard.
        raise NotImplementedError(
            "Sequence-parallel MoE inside padding_of_rows is not supported."
        )
    from vllm_torchtpu.layers.adapter import sequence_parallel

    if sequence_parallel.rows_are_replicated(is_sequence_parallel):
        return _retain_rank(state, state.get_local_padding_mask(num_tokens))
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


def valid_tokens_for(
    num_tokens: int, is_sequence_parallel: bool = False
) -> torch.Tensor | None:
    """The valid-row count of this rank's `num_tokens` local rows, as a
    1-element int32 device tensor, or None when no count is tracked.

    Under sequence-parallel MoE the rows are TP rank r's shard of the step,
    rows [r * n, (r + 1) * n) (`_local_padding_mask`), so the count is the
    step's count less r * n, clamped to [0, n]. The rank is a device tensor,
    so every TP rank traces the same graph.
    """
    if _padding_state is None or _padding_state.local_valid_tokens is None:
        return None
    valid = _padding_state.local_valid_tokens
    if not is_sequence_parallel:
        return valid
    if isinstance(_padding_state, _RowSubsetPadding):
        # This rank's shard is a slice of the step's rows in step order; a
        # selection has no such shard.
        raise NotImplementedError(
            "Sequence-parallel MoE inside padding_of_rows is not supported."
        )
    rank = _padding_state.sequence_parallel_rank
    if rank is None:
        raise ValueError(
            "Sequence-parallel MoE needs a TokenPaddingState created with "
            "sequence_parallel_rank."
        )
    return (valid - rank.to(valid.dtype) * num_tokens).clamp(0, num_tokens)


def retain_padding_graph_input(output: torch.Tensor) -> torch.Tensor:
    """Keep the padding-state buffer in every shape-specialized MoE graph."""
    if _padding_state is None:
        return output
    value = _padding_state.local_padding_mask.reshape(-1)[0].to(output.dtype)
    return output + (value - value)


def padding_mask_for(
    num_tokens: int, is_local_tensor: bool = False, is_sequence_parallel: bool = False
) -> torch.Tensor | None:
    """Returns the padded-row mask for a [num_tokens, ...] tensor.

    None when no padding state is set. Unless the tensor is local, the
    rank-local masks are all-gathered over DP, then over PCP, matching the
    row order of a tensor gathered the same way. A local tensor of a
    sequence-parallel MoE layer is this TP rank's shard of the step.
    """
    if _padding_state is None:
        return None
    if is_local_tensor:
        return _local_padding_mask(_padding_state, num_tokens, is_sequence_parallel)
    from vllm.distributed.parallel_state import get_dp_group

    from vllm_torchtpu.distributed.pcp import get_pcp_group

    dp_group = get_dp_group()
    pcp_group = get_pcp_group()
    dp_size = int(dp_group.world_size) if dp_group is not None else 1
    pcp_size = int(pcp_group.world_size) if pcp_group is not None else 1
    if dp_size == 1 and pcp_size == 1:
        return _padding_state.get_local_padding_mask(num_tokens)
    local_padding = _padding_state.get_local_padding_mask(
        num_tokens // (dp_size * pcp_size)
    ).to(torch.int8)
    # TPU collectives may not support bool, so encode the mask as int8.
    if dp_group is not None and dp_size > 1:
        local_padding = dp_group.all_gather(local_padding, dim=0)
    if pcp_group is not None and pcp_size > 1:
        local_padding = pcp_group.all_gather(local_padding, dim=0)
    return local_padding.ne(0)


@contextlib.contextmanager
def use_padding_state(state: "TokenPaddingState | None"):
    """Temporarily bind `_padding_state` for a separately compiled loop graph."""
    global _padding_state
    prev = _padding_state
    _padding_state = state
    try:
        yield
    finally:
        _padding_state = prev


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
    if is_sequence_parallel and isinstance(_padding_state, _RowSubsetPadding):
        # Raise for gathered rows too: a selection has no TP shard to gather.
        raise NotImplementedError(
            "Sequence-parallel MoE inside padding_of_rows is not supported."
        )
    is_padding = padding_mask_for(
        topk_ids.shape[0], is_local_tensor, is_sequence_parallel
    )
    if is_padding is None:
        return topk_ids, topk_weights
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
