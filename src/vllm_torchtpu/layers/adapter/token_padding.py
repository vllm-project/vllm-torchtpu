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

from collections.abc import Callable
from dataclasses import dataclass

import torch

from vllm_torchtpu import envs

_padding_state: "TokenPaddingState | None" = None

# VLLM_TPU_PREFLAT_FWD_ARGS: per-key masks are kept for steps of at most this
# many padded rows (the decode and verify buckets), at most this many keys.
PREFLAT_MAX_PADDED_TOKENS = 64
PREFLAT_MAX_MASKS = 128


@dataclass
class TokenPaddingState:
    """Track token padding."""

    local_padding_mask: torch.Tensor

    @classmethod
    def create(cls, max_local_tokens: int, device) -> "TokenPaddingState":
        # FUSED_MOE_DECODE_KERNEL_PADDING_MASK: one row past the largest token
        # bucket. Slicing the mask by the token count bounds that count by the
        # mask's length in the trace; a length equal to the largest bucket B,
        # next to a ``tokens >= B`` gate, pins the trace at B to the constant B
        # (compilation/shape_variants.py).
        if envs.FUSED_MOE_DECODE_KERNEL_PADDING_MASK:
            max_local_tokens += 1
        local_padding_mask = torch.zeros(
            max_local_tokens, dtype=torch.bool, device=device
        )
        return cls(local_padding_mask=local_padding_mask)

    def update(self, local_valid_tokens: int, local_padded_tokens: int) -> None:
        """Write this rank's token padding mask."""
        key = (local_valid_tokens, local_padded_tokens)
        if envs.VLLM_TPU_PREFLAT_FWD_ARGS and self._preflat_swap(key):
            return
        if "_preflat_base" in self.__dict__:
            self._preflat_restore()
        if envs.VLLM_TPU_TOKEN_PADDING_REUSE:
            # The mask only ever changes here, so the same rows as the last
            # write leave it exact: skip the synchronous H2D.
            if self.__dict__.get("_last_key") == key:
                return
            self._last_key = key
        host = torch.zeros(self.local_padding_mask.shape[0], dtype=torch.bool)
        host[local_valid_tokens:local_padded_tokens] = True
        # Non-blocking: since torch_tpu 0.3.0 a blocking host-to-device copy
        # waits for the forward still in flight, stalling every decode step,
        # while a non-blocking one keeps its source alive until the transfer
        # completes, so a temporary is safe. Writing on the device instead
        # (zero_, a slice fill) would compile a program per padding length.
        self.local_padding_mask.copy_(host, non_blocking=True)
        if "_preflat_base" in self.__dict__:
            self._preflat_base_key = key

    def update_from_device(
        self,
        local_valid_tokens: int,
        local_padded_tokens: int,
        device_mask: Callable[[], torch.Tensor],
    ) -> None:
        """update(), but the mask comes from ``device_mask()`` (a cached device
        tensor of the same shape, e.g. Eagle3Proposer._device_constant) rather
        than a host build and a synchronous H2D. Keeps the REUSE and PREFLAT
        bookkeeping update() keeps (VLLM_TPU_MTP_DRAFT_PADDING_MASK)."""
        key = (local_valid_tokens, local_padded_tokens)
        if envs.VLLM_TPU_PREFLAT_FWD_ARGS and self._preflat_swap(key):
            return
        if "_preflat_base" in self.__dict__:
            self._preflat_restore()
        if envs.VLLM_TPU_TOKEN_PADDING_REUSE:
            if self.__dict__.get("_last_key") == key:
                return
            self._last_key = key
        self.local_padding_mask.copy_(device_mask())
        if "_preflat_base" in self.__dict__:
            self._preflat_base_key = key

    def _preflat_swap(self, key: tuple[int, int]) -> bool:
        """VLLM_TPU_PREFLAT_FWD_ARGS: point the mask at an owned device buffer
        built once for `key` (same shape, dtype and values as a write of
        `key` into the original buffer) instead of rebuilding a host mask and
        copying it synchronously. No device op runs, and a forward still in
        flight keeps reading the buffer it was given (nothing is written in
        place). False for keys past the cache bound (e.g. prefill row
        counts): the caller then writes the original buffer as before."""
        valid, padded = key
        if padded > PREFLAT_MAX_PADDED_TOKENS:
            return False
        d = self.__dict__
        if "_preflat_base" not in d:
            self._preflat_base = self.local_padding_mask
            # Unknown contents: the first fallback write must not be skipped.
            self._preflat_base_key = None
            self._preflat_masks: dict = {}
        if d.get("_preflat_key") == key and self.local_padding_mask is not (
            self._preflat_base
        ):
            return True
        masks = self._preflat_masks
        entry = masks.get(key)
        if entry is None:
            base = self._preflat_base
            host = torch.zeros(base.shape[0], dtype=torch.bool)
            host[valid:padded] = True
            # The cache keeps `host` alive, so the non-blocking upload never
            # reads freed memory, and nothing ever writes either tensor.
            entry = (host.to(base.device, non_blocking=True), host)
            if len(masks) >= PREFLAT_MAX_MASKS:
                masks.pop(next(iter(masks)))
            masks[key] = entry
        self.local_padding_mask = entry[0]
        self._preflat_key = key
        return True

    def _preflat_restore(self) -> None:
        """Back to the original buffer for a write past the cache bound (or
        the flag turned off). The REUSE skip may only trust the key that
        buffer itself last held."""
        if self.local_padding_mask is not self._preflat_base:
            self.local_padding_mask = self._preflat_base
            self._preflat_key = None
            self._last_key = self._preflat_base_key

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


def local_valid_count(num_tokens: int) -> torch.Tensor:
    """The rows before this rank's padding among its first `num_tokens`, as
    int32 [1]: the mask marks a suffix of the rows (TokenPaddingState.update).
    Needs a padding state (FUSED_MOE_DECODE_KERNEL_PADDING_MASK)."""
    assert _padding_state is not None, "local_valid_count needs a padding state"
    padding = _padding_state.get_local_padding_mask(num_tokens)
    return (num_tokens - padding.sum(dtype=torch.int32)).reshape(1)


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
