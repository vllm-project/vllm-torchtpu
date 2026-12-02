# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
#
# Adapted from vllm v0.34.0 vllm/model_executor/models/qwen3_dflash2.py
"""TPU-traceable DFlash2 drafter layers: grouped conv and candidate selector.

Reproduces the FP32 math and rounding points of upstream's Triton kernels
(``_dflash2_grouped_conv_kernel`` and ``_dflash2_score_edges_kernel``) rather
than upstream's lower-precision PyTorch fallbacks.
"""

import torch
import torch.nn.functional as F
from torch import nn
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.models import qwen3_dflash2 as upstream_dflash2
from vllm.model_executor.models.utils import maybe_prefix


def _round_to_dtype_fp32(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Rounds ``x`` to ``dtype`` and returns the rounded values in FP32."""
    return x.to(dtype).float()


def grouped_conv(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """Block-local causal grouped 1D convolution in FP32, rounded once.

    Reproduces ``_dflash2_grouped_conv_kernel`` (not the BF16 CPU fallback):
    bit-exact vs the unfused kernel; CUDA's fused multiply-add can differ in
    rare cancellation cases. Rows are uniform blocks of ``block_size``; tap
    ``t`` is zeroed where ``(row % block_size) < t`` so requests never bleed
    across blocks.

    Args:
        x: ``[T, C]`` activations.
        delta: ``[T, taps, C // group_size]`` per-token group kernel deltas.
        base: ``[taps, C]`` static kernel weights.
        block_size: Tokens per request block (``1 + num_speculative_tokens``).
        group_size: Channels sharing each ``delta`` coefficient.

    Returns:
        Convolved activations ``[T, C]`` in ``x.dtype``.
    """
    num_rows, num_channels = x.shape
    taps = base.shape[0]
    num_groups, rem = divmod(num_channels, group_size)
    assert taps > 0, taps
    assert rem == 0, (num_channels, group_size)
    assert block_size > 0, block_size
    assert base.shape == (taps, num_channels), (base.shape, taps, num_channels)
    assert delta.shape == (num_rows, taps, num_groups), (
        delta.shape,
        (num_rows, taps, num_groups),
    )

    x_fp32 = x.unflatten(-1, (num_groups, group_size)).float()
    base_fp32 = base.unflatten(-1, (num_groups, group_size)).float()
    delta_fp32 = delta.float().unsqueeze(-1)

    acc = (base_fp32[0] + delta_fp32[:, 0]) * x_fp32
    if taps > 1:
        positions = torch.arange(num_rows, device=x.device) % block_size
        for tap in range(1, taps):
            valid = (positions >= tap)[:, None, None]
            coeff = base_fp32[tap] + delta_fp32[:, tap]
            shifted = F.pad(x_fp32, (0, 0, 0, 0, tap, 0))[:-tap]
            acc = torch.where(valid, acc + coeff * shifted, acc)
    return acc.flatten(-2).to(x.dtype)


class DFlashGroupedConv(upstream_dflash2.DFlashGroupedConv):
    """Per-token grouped causal convolution around a DFlash2 sublayer."""

    def _convolve(
        self, hidden_states: torch.Tensor, delta: torch.Tensor, side: int
    ) -> torch.Tensor:
        return grouped_conv(
            hidden_states,
            delta,
            self.base_kernel[side],
            self.block_size,
            self.group_size,
        )


def score_edges(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
) -> torch.Tensor:
    """Selector edge scores between consecutive steps' candidates.

    ``edges[r, s, p, c] = unary[r, s, c] + <pred(p) * hidden[r, s], succ(c)>``,
    where the predecessor of step 0 is the clamped anchor and of step ``s > 0``
    is candidate ``p`` of step ``s - 1``. Reproduces ``_dflash2_score_edges_kernel``:
    the predecessor-hidden product is rounded to ``successor_table.dtype``, and
    the matmul accumulates in FP32 without rounding before adding ``unary_logits``.

    Args:
        predecessor_table: ``[V, rank]`` BF16 predecessor codebook.
        successor_table: ``[V, rank]`` BF16 successor codebook.
        candidate_ids: ``[R, N, top_k]`` candidate token ids per step.
        unary_logits: ``[R, N, top_k]`` candidate logits.
        hidden: ``[R, N, rank]`` drafter states projected to the codebook rank.
        anchor_token_ids: ``[R]`` anchor token per request.

    Returns:
        FP32 edge scores ``[R, N, top_k (predecessor), top_k (candidate)]``.
    """
    num_reqs, steps, top_k = candidate_ids.shape
    assert steps > 0, steps
    assert predecessor_table.ndim == 2, predecessor_table.shape
    assert successor_table.shape == predecessor_table.shape, (
        successor_table.shape,
        predecessor_table.shape,
    )
    rank = predecessor_table.shape[1]
    assert unary_logits.shape == candidate_ids.shape, (
        unary_logits.shape,
        candidate_ids.shape,
    )
    assert hidden.shape == (num_reqs, steps, rank), (
        hidden.shape,
        (num_reqs, steps, rank),
    )
    assert anchor_token_ids.shape == (num_reqs,), (
        anchor_token_ids.shape,
        (num_reqs,),
    )

    # Chunked-prefill requests can anchor on a prompt token past the draft vocab.
    clamped_anchors = anchor_token_ids.clamp(0, predecessor_table.shape[0] - 1).to(
        candidate_ids.dtype
    )
    predecessor_ids = torch.cat(
        (
            clamped_anchors[:, None, None].expand(num_reqs, 1, top_k),
            candidate_ids[:, :-1],
        ),
        dim=1,
    )
    weighted = _round_to_dtype_fp32(
        predecessor_table[predecessor_ids].float() * hidden.float()[:, :, None],
        successor_table.dtype,
    )
    successors = successor_table[candidate_ids].float()
    # With BF16 codebooks both operands hold BF16 values, so TPU matmul is
    # exact before FP32 accum.
    edges = weighted @ successors.transpose(-1, -2)
    return unary_logits.float()[:, :, None] + edges


class CandidateSelector(nn.Module):
    """Low-rank bilinear edge scorer for DFlash2 candidate selection.

    Does not subclass upstream because upstream's ``@support_torch_compile``
    rewrites the class; ``top_k`` is kept for callers such as
    ``compute_candidates``.
    """

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        rank: int,
        top_k: int,
        params_dtype: torch.dtype,
        prefix: str,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.predecessor_codebook = nn.Parameter(
            torch.empty(vocab_size, rank, dtype=params_dtype),
            requires_grad=False,
        )
        self.successor_codebook = nn.Parameter(
            torch.empty(vocab_size, rank, dtype=params_dtype),
            requires_grad=False,
        )
        self.hidden_projection = ReplicatedLinear(
            hidden_size,
            rank,
            bias=False,
            params_dtype=params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "hidden_projection"),
            return_bias=False,
        )

    def forward(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """FP32 edge scores ``[requests, steps, top_k (predecessor), top_k]``."""
        return score_edges(
            self.predecessor_codebook,
            self.successor_codebook,
            candidate_ids,
            unary_logits,
            self.hidden_projection(hidden_states),
            anchor_token_ids,
        )
