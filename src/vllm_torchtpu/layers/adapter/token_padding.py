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
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import torch

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_padding_state: "TokenPaddingState | _RowSubsetPadding | None" = None
_SPARE_ROWS = 128


@dataclass
class TokenPaddingState:
    """Track token padding."""

    local_padding_mask: torch.Tensor
    # TPU_HOST_TOKEN_PADDING_REUSE: keep the device masks of the last
    # `REUSED_MASKS` (valid, padded) row splits and point `local_padding_mask`
    # at the one a step needs, instead of a synchronous host-to-device write
    # per change (a spec-decode step alternates the target's and the
    # drafter's split); the buffer `create` allocates then only serves the
    # forwards before the first update. Only `update` changes the mask.
    reuse: bool = False
    _masks: "OrderedDict[tuple[int, int], torch.Tensor]" = field(
        default_factory=OrderedDict, repr=False
    )

    REUSED_MASKS = 8

    @classmethod
    def create(cls, max_local_tokens: int, device) -> "TokenPaddingState":
        from vllm_torchtpu import envs

        # One spare block past the largest bucket: get_local_padding_mask()
        # then never slices the whole buffer, so Dynamo guards the token count
        # from above only. Slicing the full buffer at the largest bucket made
        # it guard num_tokens >= max and specialize the dynamic dim when that
        # bucket is also the profile-run size (--max-num-batched-tokens 4096).
        local_padding_mask = torch.zeros(
            max_local_tokens + _SPARE_ROWS, dtype=torch.bool, device=device
        )
        reuse = bool(envs.TPU_HOST_TOKEN_PADDING_REUSE)
        if reuse:
            logger.info_once(
                "TPU_HOST_TOKEN_PADDING_REUSE=1: keeping the device token-padding "
                "masks of the last %d (valid, padded) splits",
                cls.REUSED_MASKS,
            )
        return cls(local_padding_mask=local_padding_mask, reuse=reuse)

    def update(self, local_valid_tokens: int, local_padded_tokens: int) -> None:
        """Write this rank's token padding mask."""
        key = (local_valid_tokens, local_padded_tokens)
        mask = self._masks.pop(key, None) if self.reuse else None
        if mask is None:
            host = torch.zeros(self.local_padding_mask.shape[0], dtype=torch.bool)
            host[local_valid_tokens:local_padded_tokens] = True
            if not self.reuse:
                # Synchronous copy since the host tensor is temporary.
                self.local_padding_mask.copy_(host)
                return
            # A new tensor rather than a write into one a queued forward may
            # still read.
            mask = host.to(self.local_padding_mask.device)
            if len(self._masks) >= self.REUSED_MASKS:
                self._masks.popitem(last=False)
        self._masks[key] = mask
        self.local_padding_mask = mask

    def get_local_padding_mask(self, num_tokens: int) -> torch.Tensor:
        return self.local_padding_mask[:num_tokens]


def set_padding_state(state: "TokenPaddingState | None") -> None:
    global _padding_state
    _padding_state = state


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

    def get_local_padding_mask(self, num_tokens: int) -> torch.Tensor:
        return self.local_padding_mask[:num_tokens]

    def update(self, local_valid_tokens: int, local_padded_tokens: int) -> None:
        self._base.update(local_valid_tokens, local_padded_tokens)


@contextlib.contextmanager
def padding_of_rows(select: Callable[[torch.Tensor], torch.Tensor]) -> Iterator[None]:
    """Inside, a forward over a reordering or subset of the step's rows sees
    those rows' padding: ``select`` maps the step's per-row mask to the rows'
    mask, in their order (traced, so it may index the device mask). Used by
    the MiniMax-M3 SP row pieces (TPU_MINIMAX_M3_SP_FFN_PIECES), whose FFN
    sees the gathered rows piece-major."""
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


def local_padding_mask(num_tokens: int) -> torch.Tensor | None:
    """This rank's padded-row mask for a forward of ``num_tokens`` rows, or
    None when no padding state is set."""
    if _padding_state is None:
        return None
    return _padding_state.get_local_padding_mask(num_tokens)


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
    if _padding_state is None:
        return topk_ids, topk_weights
    num_tokens = topk_ids.shape[0]
    if is_local_tensor:
        is_padding = _padding_state.get_local_padding_mask(num_tokens)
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


def routing_padding_covered() -> bool:
    """Whether `routing_padding_mask` covers `zero_routing_weights_for_padding`
    without touching any traced tensor (True with no padding state or single
    DP/PCP rank; False under DP/PCP, whose mask is all-gathered)."""
    if _padding_state is None:
        return True
    from vllm.distributed.parallel_state import get_dp_group

    from vllm_torchtpu.distributed.pcp import get_pcp_group

    dp_group = get_dp_group()
    pcp_group = get_pcp_group()
    dp_size = int(dp_group.world_size) if dp_group is not None else 1
    pcp_size = int(pcp_group.world_size) if pcp_group is not None else 1
    return dp_size <= 1 and pcp_size <= 1


def routing_padding_mask(num_tokens: int) -> tuple[torch.Tensor | None, bool]:
    """``(is_padding, covered)`` for a kernel that zeroes the padded rows'
    routing weights itself (TPU_MOE_ROUTE_GLUE_KERNEL): the local bool mask
    ``[num_tokens]`` and whether applying it replaces
    `zero_routing_weights_for_padding` (True with no padding state: nothing
    to zero; False under DP/PCP, whose mask is all-gathered there)."""
    if _padding_state is None:
        return None, True
    if not routing_padding_covered():
        return None, False
    return _padding_state.get_local_padding_mask(num_tokens), True


def mask_router_logits_for_padding(router_logits: torch.Tensor) -> torch.Tensor:
    """Replace padded rows of local router_logits with NaN.

    Used by the fused EP MoE path (`fused_moe_ep`), which takes this rank's
    local tokens and performs top-k routing inside the JAX program. A row of
    NaNs produces non-finite routing scores under every scoring function
    (softmax, sigmoid, sqrtsoftplus), causing `fused_ep_moe_v2` to mark the
    row as unrouted (`topk_weights = 0.0`, `topk_idx = e_total`) so it is
    skipped by the routing histogram, slab scatters, cross-chip DMAs, and
    expert matmuls.
    """
    if _padding_state is None:
        return router_logits
    is_padding = _padding_state.get_local_padding_mask(router_logits.shape[0])
    return torch.where(is_padding[:, None], float("nan"), router_logits)
