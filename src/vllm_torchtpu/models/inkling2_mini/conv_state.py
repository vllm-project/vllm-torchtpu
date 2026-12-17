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
"""Per-request short-convolution state of one Inkling2 decoder layer visit."""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.models.inkling2_mini.ops import sconv


class ConvStream:
    """The four short convolutions of a layer, in pool channel order.

    Plain ints, not an IntEnum: torch 2.13's Dynamo recurses on
    ``IntEnum.__index__`` when one indexes a tuple in traced code."""

    KEY = 0
    VALUE = 1
    ATTN_OUT = 2
    MLP_OUT = 3


def conv_state_shape(
    *, kv_channels: int, hidden_size: int, kernel_size: int
) -> tuple[int, int]:
    """One slot: the last ``kernel_size - 1`` inputs of every stream, with
    channels ``[key | value | attention output | MoE output]``, in an even
    number of rows (a spare last row when ``kernel_size - 1`` is odd).

    bf16 packs rows in pairs. With an odd row count the pool's default TPU
    layout makes the slot axis the second-minor one, which the step kernel
    cannot take, so XLA relayouts the whole pool before and after each
    layer's convs; an even count keeps the row-major layout the kernel takes.
    """
    rows = kernel_size - 1
    return rows + rows % 2, 2 * kv_channels + 2 * hidden_size


def runtime_metadata(layer_name: str) -> AttentionMetadata | None:
    """This step's TPU metadata of ``layer_name``; None outside a forward
    with metadata (e.g. the profile run)."""
    if not is_forward_context_available():
        return None
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):
        return None
    layer_metadata = metadata[layer_name]
    if not isinstance(layer_metadata, AttentionMetadata):
        raise TypeError(f"{layer_name} received incompatible attention metadata")
    return layer_metadata


def _row_block_metadata(
    query_start_loc: torch.Tensor, seq_lens: torch.Tensor, start: int, rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(query_start_loc, seq_lens)`` of the step's token rows
    ``[start, start + rows)`` as a step of its own: each request keeps the
    rows it has in the block, its earlier rows become context and its later
    rows are dropped."""
    block_start_loc = (query_start_loc - start).clamp(0, rows)
    rows_after = (query_start_loc - (start + rows)).clamp(min=0).diff()
    return block_start_loc, seq_lens - rows_after


class Inkling2ConvState(nn.Module, MambaBase):
    """Holds a layer's conv states in a runner-slot pool and runs its convs.

    A mamba-style layer of type LINEAR, so on the compact layout the TPU runner
    gives it one ``conv_state_shape`` slot per running request
    (``AttentionMetadata.mamba_state_indices``) and no scheduler blocks.
    The states are inputs of bf16 activations, so bf16 storage is exact.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        *,
        kv_channels: int,
        hidden_size: int,
        kernel_size: int,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.state_shape = conv_state_shape(
            kv_channels=kv_channels, hidden_size=hidden_size, kernel_size=kernel_size
        )
        self.state_dtype = vllm_config.model_config.dtype
        widths = (kv_channels, kv_channels, hidden_size, hidden_size)
        self.channel_offsets = tuple(sum(widths[:i]) for i in range(len(widths)))
        self.kv_cache: tuple[torch.Tensor, ...] = ()
        context = vllm_config.compilation_config.static_forward_context
        if prefix in context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        context[prefix] = self

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.LINEAR

    def get_state_shape(self) -> tuple[tuple[int, int]]:
        return (self.state_shape,)

    def get_state_dtype(self) -> tuple[torch.dtype]:
        return (self.state_dtype,)

    def conv(
        self,
        x: torch.Tensor,
        taps: torch.Tensor,
        stream: int,
        dyn_taps: torch.Tensor | None = None,
        *,
        row_start: int | None = None,
    ) -> torch.Tensor:
        """``stream``'s causal short conv of ``x`` ``[T, C]`` (taps ``[K, C]``
        by lag, plus per-token ``dyn_taps`` ``[T, heads, K]``), carrying the
        state across steps. With ``row_start``, ``x`` holds the step's token
        rows from ``row_start`` on, run as a step of their own
        (``_row_block_metadata``)."""
        metadata = runtime_metadata(self.prefix)
        if metadata is None or not self.kv_cache or self.kv_cache[0].numel() == 0:
            # Profile run: no state pool yet.
            return x
        assert metadata.mamba_state_indices is not None
        query_start_loc, seq_lens = metadata.query_start_loc, metadata.seq_lens
        if row_start is not None:
            query_start_loc, seq_lens = _row_block_metadata(
                query_start_loc, seq_lens, row_start, x.shape[0]
            )
        return sconv.inkling2_short_conv(
            x,
            self.kv_cache[0],
            taps,
            dyn_taps=dyn_taps,
            state_indices=metadata.mamba_state_indices,
            query_start_loc=query_start_loc,
            request_distribution=metadata.request_distribution,
            seq_lens=seq_lens,
            chan_offset=self.channel_offsets[stream],
        )

    def conv_rows(
        self, parts: Sequence[torch.Tensor], taps: torch.Tensor, stream: int
    ) -> list[torch.Tensor]:
        """``conv`` of a step's ``x`` given as consecutive row blocks, one call
        per block in order, so a block's output does not wait for the inputs
        of later blocks. A request cut by a block boundary continues from the
        state rows the previous block's call wrote, which hold the same inputs
        the unsplit call reads. Assumes active requests own distinct slots, as
        the runner gives them."""
        if len(parts) == 1:
            return [self.conv(parts[0], taps, stream)]
        starts = itertools.accumulate((x.shape[0] for x in parts[:-1]), initial=0)
        return [
            self.conv(x, taps, stream, row_start=start)
            for x, start in zip(parts, starts, strict=True)
        ]

    def conv_pair(
        self,
        xs: tuple[torch.Tensor, torch.Tensor],
        taps: tuple[torch.Tensor, torch.Tensor],
        stream: int,
        dyn_taps: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``conv`` of streams ``stream`` and ``stream + 1`` (adjacent pool
        channels) in one op."""
        metadata = runtime_metadata(self.prefix)
        if metadata is None or not self.kv_cache or self.kv_cache[0].numel() == 0:
            # Profile run: no state pool yet.
            return xs
        assert metadata.mamba_state_indices is not None
        assert self.channel_offsets[stream + 1] == (
            self.channel_offsets[stream] + xs[0].shape[-1]
        )
        return sconv.inkling2_short_conv_pair(
            xs,
            self.kv_cache[0],
            taps,
            dyn_taps=dyn_taps,
            state_indices=metadata.mamba_state_indices,
            query_start_loc=metadata.query_start_loc,
            request_distribution=metadata.request_distribution,
            seq_lens=metadata.seq_lens,
            chan_offset=self.channel_offsets[stream],
        )
