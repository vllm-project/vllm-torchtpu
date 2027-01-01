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
from typing import Any

import torch

from vllm_torchtpu import envs
from vllm_torchtpu.additional_config_flags import (
    MOE_DEVICE_PADDING_MASK_KEY,
    additional_config_bool,
    moe_routing_counts_dir,
)
from vllm_torchtpu.compilation.decorators import tpu_compile

_padding_state: "TokenPaddingState | _RowSubsetPadding | None" = None


# TODO(DRZDONG): `use_device_qsl_mask=True` already routes the padding mask
# through vLLM's `ForwardContext.is_padding`; move the host-uploaded fallback
# onto `ForwardContext.is_padding`, and replace `padding_of_rows`'s
# save/replace/restore of the module global with `override_forward_context`.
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
    # Derive ForwardContext.is_padding on-device from
    # attn_metadata.query_start_loc[-1] for non-PCP steps instead of uploading
    # local_padding_mask each step.
    use_device_qsl_mask: bool = False
    # Cached leaf all-zero query_start_loc device tensors keyed by
    # (shape, dtype, device) so non-profiling _dummy_run / idle steps feed the
    # same input signature into the compiled mask helper without H2D copies.
    _zero_qsl_cache: dict[
        tuple[tuple[int, ...], torch.dtype, torch.device], torch.Tensor
    ] = field(default_factory=dict, init=False, repr=False)
    # The padded row range last written (None: not written yet): only
    # `update` writes the mask, so a repeat of that range writes nothing.
    _written: tuple[int, int] | None = field(default=None, init=False, repr=False)

    def zero_qsl_like(self, qsl: torch.Tensor) -> torch.Tensor:
        """Return a cached zero leaf device tensor matching `qsl`'s shape/dtype."""
        key = (tuple(qsl.shape), qsl.dtype, qsl.device)
        cached = self._zero_qsl_cache.get(key)
        if cached is None:
            cached = torch.zeros(qsl.shape, dtype=qsl.dtype).to(qsl.device)
            self._zero_qsl_cache[key] = cached
        return cached

    @classmethod
    def create(
        cls,
        max_local_tokens: int,
        device,
        *,
        sequence_parallel_rank: int | None = None,
        sequence_parallel_size: int = 1,
        retain_host: Callable[[torch.Tensor], None] | None = None,
        use_device_qsl_mask: bool = False,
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
            use_device_qsl_mask=use_device_qsl_mask,
        )

    def update(self, local_valid_tokens: int, local_padded_tokens: int) -> None:
        """Write this rank's token padding mask without blocking the stream."""
        if self.use_device_qsl_mask:
            return
        padded_rows = (local_valid_tokens, local_padded_tokens)
        if local_valid_tokens >= local_padded_tokens:
            padded_rows = (0, 0)
        if self._written == padded_rows:
            return
        self._written = padded_rows
        host = torch.zeros(self.local_padding_mask.shape[0], dtype=torch.bool)
        host[local_valid_tokens:local_padded_tokens] = True
        if self.retain_host is not None:
            self.retain_host(host)
        self.local_padding_mask.copy_(host, non_blocking=True)

    def get_local_padding_mask(self, num_tokens: int) -> torch.Tensor:
        return _base_mask(self)[:num_tokens]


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
    def use_device_qsl_mask(self) -> bool:
        return self._base.use_device_qsl_mask

    @property
    def local_padding_mask(self) -> torch.Tensor:
        return _base_mask(self)

    def get_local_padding_mask(self, num_tokens: int) -> torch.Tensor:
        return _base_mask(self)[:num_tokens]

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


def require_prefix_padding_state(caller: str) -> TokenPaddingState:
    """Return the active ``TokenPaddingState`` for a reader that treats the
    padding mask as an unpadded prefix (followed by a padded suffix).

    Raises ``AssertionError`` when no padding state is active and
    ``NotImplementedError`` inside ``padding_of_rows`` (a row selection is not
    a prefix).
    """
    state = _padding_state
    assert state is not None, f"{caller} needs a padding state"
    if not isinstance(state, TokenPaddingState):
        raise NotImplementedError(f"{caller} inside padding_of_rows is not supported.")
    return state


def local_valid_count(num_tokens: int) -> torch.Tensor:
    """The rows before this rank's padding among its first ``num_tokens``, as
    int32 [1]: the mask marks a suffix of the rows (``TokenPaddingState.update``).

    Limits:
      - Needs an active ``TokenPaddingState`` (raises ``AssertionError`` when
        unset and ``NotImplementedError`` inside ``padding_of_rows``).
      - The result is a prefix length only when ``num_tokens`` does not exceed
        the ``local_padded_tokens`` passed to the last ``update()`` (rows past
        that are False, so e.g. after ``update(5, 8)``, ``local_valid_count(12)``
        returns 9).
      - Not for sequence-parallel shards: the mask covers the whole step, so
        every TP rank would get rank 0's count.
    """
    state = require_prefix_padding_state("local_valid_count")
    padding = state.get_local_padding_mask(num_tokens)
    return (num_tokens - padding.sum(dtype=torch.int32)).reshape(1)


def _device_padding_mask_from_qsl_impl(
    query_start_loc: torch.Tensor, num_tokens: int
) -> torch.Tensor:
    return (
        torch.arange(
            num_tokens,
            device=query_start_loc.device,
            dtype=query_start_loc.dtype,
        )
        >= query_start_loc[-1]
    )


_device_padding_mask_from_qsl_compiled = tpu_compile(_device_padding_mask_from_qsl_impl)


def uses_device_qsl_mask(state: Any) -> bool:
    """Whether `state` derives `ForwardContext.is_padding` on-device."""
    return (
        isinstance(state, (TokenPaddingState, _RowSubsetPadding))
        and state.use_device_qsl_mask
    )


def should_create_padding_state(
    vllm_config: Any, *, uses_mxfp4_moe: bool = False
) -> bool:
    """Whether `TPUModelRunner.load_model` creates a `TokenPaddingState`."""
    return bool(
        envs.TPU_MOE_SKIP_PADDED_TOKENS
        or uses_mxfp4_moe
        or moe_routing_counts_dir(vllm_config)
    )


def device_qsl_mask_enabled(vllm_config: Any) -> bool:
    """Whether `vllm_config` activates `TokenPaddingState(use_device_qsl_mask=True)`.

    Uses the same config-only activation predicate as
    `TPUModelRunner.load_model` so callers that initialize before
    `TokenPaddingState` is created (such as
    `Eagle3Proposer._resolve_draft_rows`) agree with the runner. Does not cover
    the model-dependent MoE exchange trigger
    (`tpu_moe_exchange.skip_padded_tokens`), which `load_model` checks after
    loading the model and drafter.
    """
    return bool(
        additional_config_bool(vllm_config, MOE_DEVICE_PADDING_MASK_KEY)
        and should_create_padding_state(vllm_config)
    )


def _extract_non_pcp_qsl(
    attn_metadata: Any, *, fallback_qsl: torch.Tensor | None = None
) -> torch.Tensor:
    from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata

    meta: AttentionMetadata | None = None
    if isinstance(attn_metadata, AttentionMetadata):
        meta = attn_metadata
    elif isinstance(attn_metadata, dict):
        for candidate in attn_metadata.values():
            if (
                isinstance(candidate, AttentionMetadata)
                and candidate.query_start_loc is not None
            ):
                meta = candidate
                break

    if meta is not None:
        if meta.pcp_metadata is not None or meta.use_pcp_streaming:
            raise NotImplementedError(
                "tpu_moe_device_padding_mask is only supported on non-PCP "
                "steps (not prefill context parallelism)."
            )
        qsl = meta.query_start_loc
    elif fallback_qsl is not None:
        qsl = fallback_qsl
    else:
        raise RuntimeError(
            "tpu_moe_device_padding_mask requires AttentionMetadata with "
            "query_start_loc."
        )

    if not isinstance(qsl, torch.Tensor) or qsl.numel() == 0:
        raise RuntimeError(
            "tpu_moe_device_padding_mask requires a non-empty Tensor query_start_loc."
        )
    return qsl


def build_device_padding_mask(
    attn_metadata: Any,
    num_tokens: int,
    *,
    state: "TokenPaddingState | _RowSubsetPadding | None" = None,
    query_start_loc: torch.Tensor | None = None,
    all_padded: bool = False,
) -> torch.Tensor | None:
    """Build bool `ForwardContext.is_padding` [num_tokens] on-device from
    `query_start_loc[-1]` when `state.use_device_qsl_mask` is enabled."""
    if not uses_device_qsl_mask(state):
        return None
    base: Any = state
    while isinstance(base, _RowSubsetPadding):
        base = base._base
    qsl = _extract_non_pcp_qsl(attn_metadata, fallback_qsl=query_start_loc)
    if all_padded:
        qsl = base.zero_qsl_like(qsl)
    fn = (
        _device_padding_mask_from_qsl_compiled
        if qsl.device.type == "tpu" and not torch.compiler.is_compiling()
        else _device_padding_mask_from_qsl_impl
    )
    return fn(qsl, num_tokens)


def _forward_context_is_padding() -> torch.Tensor:
    from vllm.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )

    if not is_forward_context_available():
        raise RuntimeError(
            "use_device_qsl_mask=True requires an active ForwardContext with "
            "is_padding."
        )
    is_padding = get_forward_context().is_padding
    if is_padding is None:
        raise RuntimeError(
            "use_device_qsl_mask=True requires ForwardContext.is_padding "
            "to be populated."
        )
    return is_padding


def _base_mask(state: "TokenPaddingState | _RowSubsetPadding") -> torch.Tensor:
    if isinstance(state, _RowSubsetPadding):
        return state._select(_base_mask(state._base))
    if state.use_device_qsl_mask:
        return _forward_context_is_padding()
    return state.local_padding_mask


def _validated_sp_rank(
    state: TokenPaddingState,
    num_tokens: int,
    mask_len: int | Any,
) -> torch.Tensor:
    if state.sequence_parallel_rank is None:
        raise ValueError(
            "Sequence-parallel MoE needs a TokenPaddingState created with "
            "sequence_parallel_rank."
        )
    if mask_len < state.sequence_parallel_size * num_tokens:
        raise ValueError(
            f"Sequence-parallel MoE padding mask length ({mask_len}) cannot "
            f"cover tp_size ({state.sequence_parallel_size}) * "
            f"num_tokens ({num_tokens})."
        )
    return state.sequence_parallel_rank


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
    if isinstance(state, _RowSubsetPadding):
        if is_sequence_parallel:
            # This rank's shard is a slice of the step's rows in step order; a
            # selection has no such shard.
            raise NotImplementedError(
                "Sequence-parallel MoE inside padding_of_rows is not supported."
            )
        return state.get_local_padding_mask(num_tokens)
    mask = _base_mask(state)
    if not is_sequence_parallel:
        return mask[:num_tokens]
    sp_rank = _validated_sp_rank(state, num_tokens, mask.shape[0])
    tp_size = state.sequence_parallel_size
    shards = mask[: tp_size * num_tokens].reshape(tp_size, num_tokens)
    return shards.index_select(0, sp_rank)[0]


def get_padding_mask_for_tokens(
    num_tokens: int,
    *,
    is_local_tensor: bool = False,
    is_sequence_parallel: bool = False,
) -> torch.Tensor | None:
    """Return a 1-D bool padding mask (True = padded) for ``num_tokens`` rows.

    Returns ``None`` when no padding state is active. When ``is_local_tensor``
    is True, skips DP/PCP all_gather (and under sequence-parallel MoE slices
    this TP rank's shard of the step mask). Otherwise gathers the local mask
    across DP and PCP when either group has more than one rank.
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
        local_padding = _local_padding_mask(
            _padding_state, num_tokens // (dp_size * pcp_size), False
        ).to(torch.int8)
        # TPU collectives may not support bool, so encode the mask as int8.
        if dp_group is not None and dp_size > 1:
            local_padding = dp_group.all_gather(local_padding, dim=0)
        if pcp_group is not None and pcp_size > 1:
            local_padding = pcp_group.all_gather(local_padding, dim=0)
        return local_padding.ne(0)
    return _local_padding_mask(_padding_state, num_tokens, False)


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
