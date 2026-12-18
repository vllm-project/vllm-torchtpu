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
"""Streaming host-staged INT8/FP8 weight loader for TPU v6e.

Allocates dense linear weights on ``device="meta"`` during model init, quantizes
each incoming CPU checkpoint shard in FP32 as soon as it arrives, and uploads
only the compact canonical ``(k, n)`` quantized weight + ``float32`` scale to
TPU HBM once all shards of a layer have arrived. Reduces peak load-time HBM on
Qwen3-VL-32B at TP=2 from ~32.5 GiB (OOM on 31.25 GiB v6e) to ~18.4 GiB.
"""

from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.model_executor.utils import replace_parameter

from vllm_torchtpu.layers.adapter.linear_common import (
    KEEP_VLLM_LAYOUT_ATTR,
    WEIGHT_FLIPPED_ATTR,
)
from vllm_torchtpu.layers.core.quantization import quantize_tensor
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

logger = init_logger(__name__)


def _format_scale(
    weight_scale: torch.Tensor, *, blockwise_kernel: bool
) -> torch.Tensor:
    """Match ``fp8._format_linear_scale_for_runtime`` layout."""
    if blockwise_kernel:
        # [n_out, n_in_blocks] -> [1, n_in_blocks, 1, n_out]
        return weight_scale.transpose(0, 1).unsqueeze(0).unsqueeze(2).contiguous()
    return weight_scale.reshape(-1).contiguous()


class StreamingQuantWeightParameter(ModelWeightParameter):
    """Meta-backed weight parameter that quantizes CPU shards on arrival and
    uploads the finalized canonical ``(k, n)`` quantized weight once per layer.
    """

    def __new__(cls, data: torch.Tensor, **kwargs: Any):
        del kwargs
        return super().__new__(cls, data=data, requires_grad=False)

    def __init__(
        self,
        data: torch.Tensor,
        *,
        layer: nn.Module,
        requant_dtype: torch.dtype,
        requant_dtype_name: str,
        requant_block_size: int | None,
        blockwise_kernel: bool,
        target_device: torch.device,
        tp_rank: int,
        tp_size: int,
        input_dim: int = 1,
        output_dim: int = 0,
        weight_loader: Callable,
    ):
        super().__init__(
            data=data,
            input_dim=input_dim,
            output_dim=output_dim,
            weight_loader=weight_loader,
        )
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self._stream_layer = layer
        self._requant_dtype = requant_dtype
        self._requant_dtype_name = requant_dtype_name
        self._requant_block_size = requant_block_size
        self._blockwise_kernel = blockwise_kernel
        self._target_device = target_device
        self._total_n_out = int(data.shape[0])
        self._k_local = int(data.shape[1])
        self._staged_shards: dict[int, tuple[int, torch.Tensor, torch.Tensor]] = {}
        self._flushed = False

    def _quantize_and_stage_shard(
        self, shard_offset: int, local_bf16_shard: torch.Tensor
    ) -> None:
        if self._flushed:
            raise RuntimeError(
                f"Received extra shard after streaming flush completed on "
                f"{getattr(self._stream_layer, 'prefix', '')}."
            )
        shard_size = int(local_bf16_shard.shape[0])
        if int(local_bf16_shard.shape[1]) != self._k_local:
            raise ValueError(
                f"Expected K_local={self._k_local}, got {tuple(local_bf16_shard.shape)}"
            )
        if shard_offset in self._staged_shards:
            raise RuntimeError(f"Duplicate shard_offset={shard_offset}")

        block_size = self._requant_block_size
        if block_size is not None and self._k_local < block_size:
            block_size = None
        w_q, w_s = quantize_tensor(
            local_bf16_shard.to(device="cpu", dtype=torch.float32),
            quant_dtype=self._requant_dtype,
            axis=-1,
            block_size=block_size,
        )
        self._staged_shards[shard_offset] = (
            shard_size,
            w_q.contiguous(),
            w_s.contiguous(),
        )
        self._maybe_flush()

    def _is_complete(self) -> bool:
        cursor = 0
        for off in sorted(self._staged_shards):
            if off != cursor:
                return False
            cursor += self._staged_shards[off][0]
        return cursor == self._total_n_out

    def _maybe_flush(self) -> None:
        if not self._is_complete():
            return
        ordered = [self._staged_shards[off] for off in sorted(self._staged_shards)]
        self._staged_shards.clear()
        if len(ordered) == 1:
            w_q, w_s = ordered[0][1], ordered[0][2]
        else:
            w_q = torch.cat([x[1] for x in ordered], dim=0)
            w_s = torch.cat([x[2] for x in ordered], dim=0)

        block_size = self._requant_block_size
        blockwise = self._blockwise_kernel
        if block_size is not None and self._k_local < block_size:
            block_size = None
            blockwise = False
        w_s = _format_scale(w_s, blockwise_kernel=blockwise)

        layer = self._stream_layer
        keep_vllm_layout = getattr(layer, KEEP_VLLM_LAYOUT_ATTR, False)
        if not keep_vllm_layout:
            w_q = w_q.transpose(0, 1).contiguous()
        else:
            w_q = w_q.contiguous()

        w_dev = w_q.to(self._target_device)
        s_dev = w_s.to(self._target_device)
        if self._target_device.type == "tpu":
            w_dev = fresh_buffer(w_dev)
            s_dev = fresh_buffer(s_dev)

        replace_parameter(layer, "weight", nn.Parameter(w_dev, requires_grad=False))
        replace_parameter(
            layer, "weight_scale", nn.Parameter(s_dev, requires_grad=False)
        )
        if not keep_vllm_layout:
            setattr(layer, WEIGHT_FLIPPED_ATTR, True)
        if hasattr(layer, "weight_scale_inv"):
            delattr(layer, "weight_scale_inv")
        layer.weight_block_size = (
            (1, self._k_local) if block_size is None else block_size
        )
        layer._already_called_process_weights_after_loading = True
        if hasattr(layer, "_tpu_online_fp8_processed"):
            layer._tpu_online_fp8_processed = True
        self._flushed = True
        if self._target_device.type == "tpu":
            synchronize_tensors([layer.weight, layer.weight_scale])

        scale_desc = "per-channel" if block_size is None else str(block_size)
        logger.info_once(
            "Streaming host-staged weight quantized & uploaded: "
            f"shape={list(layer.weight.shape)}, "
            f"weight_dtype={self._requant_dtype_name}, "
            f"scale={list(layer.weight_scale.shape)}, "
            f"requant_block_size={scale_desc}"
        )

    def load_column_parallel_weight(self, loaded_weight: torch.Tensor):
        shard_size = self._total_n_out
        if not getattr(self, "is_sharded_weight", False):
            loaded_weight = loaded_weight.narrow(
                self.output_dim, self.tp_rank * shard_size, shard_size
            )
        self._quantize_and_stage_shard(0, loaded_weight)

    def load_merged_column_weight(self, loaded_weight: torch.Tensor, **kwargs: Any):
        shard_offset: int = kwargs["shard_offset"]
        shard_size: int = kwargs["shard_size"]
        if not getattr(self, "is_sharded_weight", False):
            loaded_weight = loaded_weight.narrow(
                self.output_dim, self.tp_rank * shard_size, shard_size
            )
        self._quantize_and_stage_shard(shard_offset, loaded_weight)

    def load_qkv_weight(self, loaded_weight: torch.Tensor, **kwargs: Any):
        shard_offset: int = kwargs["shard_offset"]
        shard_size: int = kwargs["shard_size"]
        shard_id: str = kwargs["shard_id"]
        num_heads: int = kwargs["num_heads"]
        shard_rank = self.tp_rank if shard_id == "q" else self.tp_rank // num_heads
        if not getattr(self, "is_sharded_weight", False):
            loaded_weight = loaded_weight.narrow(
                self.output_dim, shard_rank * shard_size, shard_size
            )
        self._quantize_and_stage_shard(shard_offset, loaded_weight)

    def load_row_parallel_weight(self, loaded_weight: torch.Tensor):
        shard_size = self._k_local
        if not getattr(self, "is_sharded_weight", False):
            loaded_weight = loaded_weight.narrow(
                self.input_dim, self.tp_rank * shard_size, shard_size
            )
        self._quantize_and_stage_shard(0, loaded_weight)

    def flush_dummy_if_unloaded(self) -> None:
        if self._flushed:
            return
        if self._staged_shards:
            raise RuntimeError(
                f"Incomplete streaming load for layer "
                f"{getattr(self._stream_layer, 'prefix', '')}: "
                f"received offsets {sorted(self._staged_shards)} for "
                f"total_n_out={self._total_n_out}"
            )
        dummy_bf16 = torch.zeros(
            (self._total_n_out, self._k_local), dtype=torch.bfloat16, device="cpu"
        )
        self._quantize_and_stage_shard(0, dummy_bf16)


def make_replicated_streaming_loader(param: StreamingQuantWeightParameter) -> Callable:
    def _loader(p: nn.Parameter, loaded_weight: torch.Tensor):
        assert isinstance(p, StreamingQuantWeightParameter)
        p._quantize_and_stage_shard(0, loaded_weight)

    return _loader
