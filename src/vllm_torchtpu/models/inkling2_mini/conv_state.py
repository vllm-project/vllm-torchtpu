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

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import (
    tensor_model_parallel_all_reduce,
    tensor_model_parallel_reduce_scatter,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.models.inkling2_mini.ops import sconv


class ConvStream:
    """The four short convolutions of a layer, in pool channel order (the key
    and value convs run as one call over both).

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
    channels ``[key | value | attention output | MoE output]``."""
    return kernel_size - 1, 2 * kv_channels + 2 * hidden_size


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


class Inkling2ConvState(nn.Module, MambaBase):
    """Holds a layer's conv states in a runner-slot pool and runs its convs.

    A mamba-style layer of type LINEAR, so on the compact layout the TPU runner
    gives it one ``[kernel_size - 1, channels]`` slot per running request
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
    ) -> torch.Tensor:
        """``stream``'s causal short conv of ``x`` ``[T, C]`` (taps ``[K, C]``
        by lag, plus per-token ``dyn_taps`` ``[T, heads, K]``), carrying the
        state across steps."""
        metadata = runtime_metadata(self.prefix)
        if metadata is None or not self.kv_cache or self.kv_cache[0].numel() == 0:
            # Profile run: no state pool yet.
            return x
        assert metadata.mamba_state_indices is not None
        return sconv.inkling2_short_conv(
            x,
            self.kv_cache[0],
            taps,
            dyn_taps=dyn_taps,
            state_indices=metadata.mamba_state_indices,
            query_start_loc=metadata.query_start_loc,
            request_distribution=metadata.request_distribution,
            seq_lens=metadata.seq_lens,
            chan_offset=self.channel_offsets[stream],
        )

    def conv_token_shard(
        self,
        partial: torch.Tensor,
        taps: torch.Tensor,
        stream: int,
        tp_rank: torch.Tensor,
        tp_size: int,
    ) -> torch.Tensor:
        """``conv`` of a static-tap stream whose input is the sum over the TP
        ranks of ``partial`` ``[T, C]``, on this rank's token shard ``[T /
        tp_size, C]`` of a sequence-parallel step (``tp_rank`` a 1-element
        int32 tensor). Beside the reduce-scatter of the shard, a small
        all-reduce of a few partial rows per request brings each shard the
        rows its first lags read from the previous shard and every rank the
        requests' next states; it depends only on ``partial``, so it can run
        while the reduce-scatter is in flight."""
        x_shard = tensor_model_parallel_reduce_scatter(partial, 0)
        metadata = runtime_metadata(self.prefix)
        if metadata is None or not self.kv_cache or self.kv_cache[0].numel() == 0:
            return x_shard
        # Its own sum of the partials: the halo and state rows may round
        # differently from the same rows of the reduce-scattered shard.
        exchanged = tensor_model_parallel_all_reduce(
            sconv.inkling2_exchange_rows(
                partial,
                query_start_loc=metadata.query_start_loc,
                request_distribution=metadata.request_distribution,
                tp_size=tp_size,
                history=taps.shape[0] - 1,
            )
        )
        return self._sharded_conv(
            x_shard, exchanged, taps, stream, tp_rank, tp_size, metadata
        )

    def conv_rows(
        self,
        x_shard: torch.Tensor,
        taps: torch.Tensor,
        stream: int,
        tp_rank: torch.Tensor,
        tp_size: int,
    ) -> torch.Tensor:
        """``conv`` of a static-tap stream on this rank's token shard ``[T /
        tp_size, C]`` of a sequence-parallel step, given complete rows: a
        small all-reduce of the rows each rank owns brings every shard its
        halo and every rank the requests' next states."""
        metadata = runtime_metadata(self.prefix)
        if metadata is None or not self.kv_cache or self.kv_cache[0].numel() == 0:
            return x_shard
        exchanged = tensor_model_parallel_all_reduce(
            sconv.inkling2_shard_exchange_rows(
                x_shard,
                query_start_loc=metadata.query_start_loc,
                request_distribution=metadata.request_distribution,
                rank=tp_rank,
                tp_size=tp_size,
                history=taps.shape[0] - 1,
            )
        )
        return self._sharded_conv(
            x_shard, exchanged, taps, stream, tp_rank, tp_size, metadata
        )

    def _sharded_conv(
        self,
        x_shard: torch.Tensor,
        exchanged: torch.Tensor,
        taps: torch.Tensor,
        stream: int,
        tp_rank: torch.Tensor,
        tp_size: int,
        metadata: AttentionMetadata,
    ) -> torch.Tensor:
        assert metadata.mamba_state_indices is not None
        return sconv.inkling2_sharded_short_conv(
            x_shard,
            exchanged,
            self.kv_cache[0],
            taps,
            state_indices=metadata.mamba_state_indices,
            query_start_loc=metadata.query_start_loc,
            request_distribution=metadata.request_distribution,
            seq_lens=metadata.seq_lens,
            rank=tp_rank,
            tp_size=tp_size,
            chan_offset=self.channel_offsets[stream],
        )
