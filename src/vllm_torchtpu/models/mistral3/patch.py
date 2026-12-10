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
"""Mistral 3: overlap the large-bucket residual all-reduces with compute.

On a large token bucket each decoder layer's two residual all-reduces
(`o_proj`, `down_proj`) are offloaded to the SparseCore while the TensorCore
waits on them with no independent work. Every op of the layer except the
attention kernel is per token, so the layer here runs those ops on
`_NUM_CHUNKS` row chunks: chunk i's all-reduce has chunk i+1's matmuls, or the
next sublayer of chunk i-1, to run beside it. Each row's arithmetic is
unchanged.

`_attention_output` is adapted from upstream vLLM
`vllm/model_executor/models/mistral.py` (`MistralAttention.forward` at
`v0.34.0`), stopping before `o_proj`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.model_executor.models.mistral import MistralAttention, MistralDecoderLayer

from vllm_torchtpu import env_override, envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)

_orig_layer_forward = MistralDecoderLayer.forward

_NUM_CHUNKS = 2
_SC_ALL_REDUCE_MIN_BYTES_FLAG = (
    "--xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes"
)


def _sc_all_reduce_offload_min_bytes() -> int | None:
    """The SparseCore all-reduce offload threshold libtpu gets (`env_override.py`
    sets it per chip family), or None when it is not set."""
    value = env_override.libtpu_flag_value(_SC_ALL_REDUCE_MIN_BYTES_FLAG)
    return int(value) if value else None


def _use_chunked_overlap(layer: MistralDecoderLayer, hidden: torch.Tensor) -> bool:
    """Whether to chunk this bucket: each chunk's all-reduce must still be
    offloaded to the SparseCore (one below the threshold runs on the
    TensorCore and blocks it, so chunking would hide nothing), and every chunk
    must take the same FP8 matmul path as the whole bucket."""
    min_bytes = _sc_all_reduce_offload_min_bytes()
    if (
        min_bytes is None
        or layer.self_attn.o_proj.tp_size <= 1
        or not shape_variants.can_branch_on_token_count()
    ):
        return False
    num_tokens = hidden.shape[0]
    chunk_rows = num_tokens // _NUM_CHUNKS
    # The FP8 linear method's own w8a16_max_rows is read from this same env var
    # (quantization/configs.py); a per-layer value would need reading here.
    w8a16_max_rows = envs.TPU_FP8_LINEAR_W8A16_MAX_ROWS
    return (
        num_tokens % _NUM_CHUNKS == 0
        and chunk_rows * hidden.shape[-1] * hidden.element_size() >= min_bytes
        and not chunk_rows <= w8a16_max_rows < num_tokens
    )


def _row_chunks(x: torch.Tensor, num_chunks: int) -> tuple[torch.Tensor, ...]:
    # The last chunk takes the rest of the rows, so concatenating the chunks
    # gives back x's own symbolic row count.
    size = x.shape[0] // num_chunks
    starts = [i * size for i in range(num_chunks)]
    ends = [*starts[1:], x.shape[0]]
    return tuple(x.narrow(0, a, b - a) for a, b in zip(starts, ends, strict=True))


def _attention_output(
    attn: MistralAttention, positions: torch.Tensor, qkv: torch.Tensor
) -> torch.Tensor:
    q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
    q, k = attn.rotary_emb(positions, q, k)
    if attn.do_llama_4_scaling:
        attn_scale = attn._get_llama_4_attn_scale(positions)
        q = (q * attn_scale).to(q.dtype)
    return attn.attn(q, k, v)


def _chunked_forward(
    layer: MistralDecoderLayer,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    num_chunks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The upstream layer with its per-token ops on `num_chunks` row chunks.

    Every bucket runs this, one chunk where chunking does not pay: the traces
    of one model must lift the same graph inputs, in the same order, for
    shape_variants to hand buckets between them, and one code path for every
    bucket guarantees that where the upstream forward beside it would not.
    """
    attn = layer.self_attn
    # Per-chunk ops do not tie these row counts to one symbol the way the
    # upstream forward's whole-tensor ops do.
    num_tokens = hidden_states.shape[0]
    if residual is not None:
        torch._check(residual.shape[0] == num_tokens)
    hidden_chunks = _row_chunks(hidden_states, num_chunks)
    residual_chunks = (
        hidden_chunks if residual is None else _row_chunks(residual, num_chunks)
    )
    qkv_chunks = []
    residuals = []
    for h, r in zip(hidden_chunks, residual_chunks, strict=True):
        if residual is None:
            h = layer.input_layernorm(h)
        else:
            h, r = layer.input_layernorm(h, r)
        qkv_chunks.append(attn.qkv_proj(h)[0])
        residuals.append(r)
    torch._check(positions.shape[0] == num_tokens)
    attn_out = _attention_output(attn, positions, torch.cat(qkv_chunks))

    outputs = []
    for i, a in enumerate(_row_chunks(attn_out, num_chunks)):
        h, residuals[i] = layer.post_attention_layernorm(
            attn.o_proj(a)[0], residuals[i]
        )
        outputs.append(layer.mlp(h))
    return torch.cat(outputs), torch.cat(residuals)


def _forward(
    self: MistralDecoderLayer,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    t_cond: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if self.ada_rms_norm_t_cond is not None:
        return _orig_layer_forward(self, positions, hidden_states, residual, t_cond)
    num_chunks = _NUM_CHUNKS if _use_chunked_overlap(self, hidden_states) else 1
    return _chunked_forward(self, positions, hidden_states, residual, num_chunks)


def maybe_patch_mistral3(model_config: ModelConfig | None = None) -> bool | None:
    """Patches `MistralDecoderLayer.forward` for Mistral 3 text models."""
    if model_config is None or model_config.hf_text_config.model_type != "ministral3":
        return False
    MistralDecoderLayer.forward = _forward
    logger.info("Applied TPU patch: Mistral 3 chunked residual all-reduce overlap.")
    return None
