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
"""Shared MLA projection helpers and explicit gathered-KV dataflow handles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class GkvSlotHandle:
    """Explicit handle to one persistent PP4 ping-pong gathered-KV HBM slot.

    All tensors live in persistent HBM buffers allocated once per middle stage
    (PP1/PP2). ``to_flat()`` / ``from_flat()`` convert at the
    ``@support_torch_compile`` boundary so TorchDynamo traces a flat tuple of
    device tensors while Python dataflow inside the backbone stays typed with
    zero ``layer.__dict__`` mutations.
    """

    nope_chunks: tuple[torch.Tensor, ...]
    rope_chunks: tuple[torch.Tensor, ...]
    kv_lens: torch.Tensor
    chunk_cap: int

    @property
    def num_chunks(self) -> int:
        return len(self.nope_chunks)

    def to_flat(self) -> tuple[torch.Tensor, ...]:
        return (*self.nope_chunks, *self.rope_chunks, self.kv_lens)

    @classmethod
    def from_flat(
        cls,
        flat: tuple[torch.Tensor, ...],
        *,
        num_local_layers: int,
    ) -> GkvSlotHandle:
        num_chunks = (len(flat) - 1) // 2
        if num_chunks <= 0 or len(flat) != 2 * num_chunks + 1:
            raise ValueError(
                f"Malformed flat GkvSlotHandle tuple of length {len(flat)}"
            )
        nope = flat[:num_chunks]
        rope = flat[num_chunks : 2 * num_chunks]
        kv_lens = flat[-1]
        if num_local_layers <= 0:
            raise ValueError(
                f"num_local_layers must be positive, got {num_local_layers}"
            )
        chunk_cap = nope[0].shape[0] // num_local_layers
        return cls(
            nope_chunks=nope,
            rope_chunks=rope,
            kv_lens=kv_lens,
            chunk_cap=chunk_cap,
        )


@dataclass(frozen=True)
class EphemeralGkv:
    """In-graph SSA gathered KV handed from a Cycle-0 layer to its Cycle-1 twin.

    For ``dcp_size > 1``, ``nope`` and ``rope`` are single rank-local tensors
    (``[T, topk, 128]`` and ``[T, topk // 4, 128]``). For ``dcp_size == 1``,
    ``nope`` and ``rope`` are 8-slot tuples packed for zero-copy chunk alignment
    (``[T, topk // 8, 128]`` and ``[T, topk // 32, 128]``).
    """

    nope: torch.Tensor | tuple[torch.Tensor, ...]
    rope: torch.Tensor | tuple[torch.Tensor, ...]
    kv_lens: torch.Tensor


def empty_cache_probe_output(
    layer: Any,
    q_nope: torch.Tensor,
    output: torch.Tensor | None,
) -> torch.Tensor:
    """Match ``PallasMLAttentionBackendImpl.forward`` during profile_run probing."""
    if output is None:
        template = q_nope.flatten(1)[:, :1].expand(
            -1, layer.num_heads * layer.v_head_dim
        )
        return torch.ones_like(template)
    output.fill_(1)
    return output


def project_q_nope(
    layer: Any,
    q_nope: torch.Tensor,
    *,
    use_qrep: bool = False,
) -> torch.Tensor:
    """Project ``q_nope`` into latent space via ``W_UK_T``."""
    input_dtype = q_nope.dtype
    q_nope_t = q_nope.transpose(0, 1)
    w_uk_t_raw = layer.W_UK_T_dcp_qrep if use_qrep else layer.W_UK_T
    assert w_uk_t_raw is not None
    w_uk_t_scale = (
        getattr(layer, "W_UK_T_dcp_qrep_scale", None)
        if use_qrep
        else getattr(layer, "W_UK_T_scale", None)
    )
    w_uk_t = (
        w_uk_t_raw.to(q_nope_t.dtype)
        if w_uk_t_raw.dtype != q_nope_t.dtype
        else w_uk_t_raw
    )
    ql_nope = torch.bmm(q_nope_t, w_uk_t)
    if w_uk_t_scale is not None:
        ql_nope = ql_nope * w_uk_t_scale
    return ql_nope.transpose(0, 1).to(input_dtype)


def project_out(
    layer: Any,
    outputs: torch.Tensor,
    input_dtype: torch.dtype,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project latent attention outputs through ``W_UV`` back to ``v_head_dim``."""
    outputs_t = outputs.reshape(-1, layer.num_heads, layer.kv_lora_rank).transpose(0, 1)
    w_uv = (
        layer.W_UV.to(outputs_t.dtype)
        if layer.W_UV.dtype != outputs_t.dtype
        else layer.W_UV
    )
    out_proj = torch.bmm(outputs_t, w_uv)
    if hasattr(layer, "W_UV_scale"):
        out_proj = out_proj * layer.W_UV_scale
    result = (
        out_proj.transpose(0, 1)
        .to(input_dtype)
        .reshape(-1, layer.num_heads * layer.v_head_dim)
    )
    if output is not None and result is not output:
        output.copy_(result)
    return result
