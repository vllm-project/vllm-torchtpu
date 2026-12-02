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
"""Device-side FlashNucleus sampling adapter for single- and multi-rank LM heads.

Supports greedy, top-p-only (without top-k), top-k + top-p, pure-temperature,
and mixed chunks in a single compiled TPU op. On ``TP > 1``, logits stay
sharded across TP without a full-vocab all-gather; when a shard's
``[B, V_shard]`` float32 logits reach ``4x`` per-core VMEM and
``V_shard % 512 == 0``, the fused Pallas kernel also avoids materializing
``[B, V_shard]`` logits in HBM. Uncertified rows execute an exact on-device
micro-batched ``lax.scan`` + ``lax.cond`` fallback (<= 8 rows/chunk),
preserving exactness under async scheduling with zero host sync.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING, cast

import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)

from vllm_torchtpu.kernels.flash_nucleus import (
    DEFAULT_K_LANE,
    LANE_WIDTH,
    tpu_vmem_capacity_bytes,
)
from vllm_torchtpu.layers.adapter.custom_ops import flash_nucleus_op
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR

if TYPE_CHECKING:
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

# Switch from fused XLA monoid to zero-HBM Pallas when [B, V_shard] fp32 logits
# reach 4x per-core VMEM (e.g. 128 MiB on 32 MiB VMEM, 256 MiB on 64 MiB VMEM)
# AND V_shard supports wide >=512-column DMA tiles (narrow b_v=128 tiles
# under-utilize MXU/DMA pipelines compared to fused XLA).
_VMEM_SPILL_FRACTION = 4.0
_PALLAS_MIN_BV = 512
_FP32_HEAD_INPUT_DTYPES = (torch.bfloat16, torch.float32)


class FlashNucleusMode(StrEnum):
    FAST = "flash_nucleus"
    PURE_TEMP = "flash_nucleus_pure"


@dataclass(frozen=True)
class FlashNucleusHeadSpec:
    """Static metadata derived from an eligible ``(lm_head, logits_processor)``."""

    tp_size: int
    shard_vocab: int
    hidden_size: int
    weight_transposed: bool
    use_pallas: bool
    can_use_direct_weight: bool
    scale: float
    soft_cap: float | None
    keep_fp32_logits: bool = False
    k_lane: int = DEFAULT_K_LANE
    vmem_spill_threshold_bytes: int = 0
    ops_prebuilt: bool = False
    ops_prebuilt_reason: str | None = None

    @property
    def local_candidates(self) -> int:
        return self.k_lane * LANE_WIDTH

    @property
    def send_candidates(self) -> int:
        if self.tp_size <= 1:
            return min(self.shard_vocab, self.local_candidates)
        # Keep >= 128 candidates/shard so top_k <= 100 remains strictly above
        # theta_cert even when common tokens skew onto shard 0.
        target = max(128, 512 // self.tp_size)
        return min(self.shard_vocab, self.local_candidates, target)

    @property
    def merged_candidates(self) -> int:
        return self.tp_size * self.send_candidates


def _is_unquantized_head(head: VocabParallelEmbedding) -> bool:
    """True when ``head.quant_method`` performs a plain unquantized matmul."""
    quant_method = getattr(head, "quant_method", None)
    return isinstance(
        quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
    )


def inspect_head_spec(
    owner: torch.nn.Module,
    *,
    k_lane: int = DEFAULT_K_LANE,
    hidden_dtype: torch.dtype | None = None,
) -> FlashNucleusHeadSpec:
    """Derives the FlashNucleus execution contract from ``owner``'s weights."""
    processor = cast("LogitsProcessor", owner.logits_processor)
    head = cast("VocabParallelEmbedding", owner.lm_head)
    weight = cast(torch.Tensor, head.weight)
    tp_size = int(head.tp_size)
    shard_vocab = int(head.num_embeddings_per_partition)
    flipped = bool(getattr(head, WEIGHT_FLIPPED_ATTR, False))
    has_bias = getattr(head, "bias", None) is not None
    head_dtype = processor.head_dtype
    if head_dtype is None:
        dtype_compatible = (
            hidden_dtype is None
            or hidden_dtype == weight.dtype
            or (
                hidden_dtype in _FP32_HEAD_INPUT_DTYPES
                and weight.dtype in _FP32_HEAD_INPUT_DTYPES
            )
        )
    elif head_dtype == torch.float32:
        # Matches upstream LogitsProcessor._apply_head for fp32 head_dtype while
        # keeping bf16 weights un-copied in HBM and retaining fp32 accumulation.
        dtype_compatible = weight.dtype in _FP32_HEAD_INPUT_DTYPES and (
            hidden_dtype is None or hidden_dtype in _FP32_HEAD_INPUT_DTYPES
        )
    else:
        dtype_compatible = head_dtype == weight.dtype and (
            hidden_dtype is None or head_dtype == hidden_dtype
        )
    keep_fp32_logits = (
        head_dtype == torch.float32
        or weight.dtype == torch.float32
        or hidden_dtype == torch.float32
    )
    can_use_direct_weight = (
        _is_unquantized_head(head) and not has_bias and dtype_compatible
    )

    if can_use_direct_weight:
        if flipped:
            hidden_size = int(weight.shape[0])
            assert int(weight.shape[1]) == shard_vocab, (
                f"Expected transposed lm_head weight ({hidden_size}, {shard_vocab}), "
                f"got {tuple(weight.shape)}"
            )
        else:
            assert int(weight.shape[0]) == shard_vocab, (
                f"Expected lm_head weight ({shard_vocab}, H), got {tuple(weight.shape)}"
            )
            hidden_size = int(weight.shape[1])
    else:
        hidden_size = int(weight.shape[0] if flipped else weight.shape[1])

    use_pallas = (
        can_use_direct_weight
        and shard_vocab % _PALLAS_MIN_BV == 0
        and flash_nucleus_op.is_pallas_head_supported(
            hidden_size,
            shard_vocab,
            weight.dtype,
            x_dtype=hidden_dtype,
            has_bias=has_bias,
        )
    )
    vmem_spill_threshold = (
        int(tpu_vmem_capacity_bytes() * _VMEM_SPILL_FRACTION)
        if weight.device.type == "tpu"
        else 0
    )
    return FlashNucleusHeadSpec(
        tp_size=tp_size,
        shard_vocab=shard_vocab,
        hidden_size=hidden_size,
        weight_transposed=flipped,
        use_pallas=use_pallas,
        can_use_direct_weight=can_use_direct_weight,
        scale=float(processor.scale),
        soft_cap=None if processor.soft_cap is None else float(processor.soft_cap),
        keep_fp32_logits=keep_fp32_logits,
        k_lane=k_lane,
        vmem_spill_threshold_bytes=vmem_spill_threshold,
        ops_prebuilt=False,
        ops_prebuilt_reason=None,
    )


def prebuild_for_owner(
    owner: torch.nn.Module,
    *,
    k_lane: int = DEFAULT_K_LANE,
    hidden_dtype: torch.dtype | None = None,
) -> FlashNucleusHeadSpec:
    """Inspects ``owner`` and eagerly prebuilds its TPU custom-op handles."""
    spec = inspect_head_spec(owner, k_lane=k_lane, hidden_dtype=hidden_dtype)
    weight = cast(torch.Tensor, cast("VocabParallelEmbedding", owner.lm_head).weight)
    if weight.device.type != "tpu":
        return replace(
            spec,
            ops_prebuilt=False,
            ops_prebuilt_reason=f"lm_head weight is on {weight.device.type}, not TPU",
        )
    ops_prebuilt, reason = flash_nucleus_op.prebuild_flash_nucleus_ops(
        tp_size=spec.tp_size,
        k_send=spec.send_candidates,
        weight_transposed=spec.weight_transposed,
        keep_fp32_logits=spec.keep_fp32_logits,
        k_lane=spec.k_lane,
        scale=spec.scale,
        soft_cap=spec.soft_cap,
        use_pallas=spec.use_pallas,
        can_use_direct_weight=spec.can_use_direct_weight,
        vmem_spill_threshold_bytes=spec.vmem_spill_threshold_bytes,
    )
    return replace(spec, ops_prebuilt=ops_prebuilt, ops_prebuilt_reason=reason)


def rng_cand_width(spec: FlashNucleusHeadSpec) -> int:
    """Number of uniform floats per row needed to sample from candidates."""
    if spec.tp_size <= 1:
        return spec.local_candidates
    return spec.merged_candidates


def sample_flash_nucleus_outputs(
    owner: torch.nn.Module,
    spec: FlashNucleusHeadSpec,
    hidden_states: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    u_cand: torch.Tensor,
    seed0: torch.Tensor,
    seed1: torch.Tensor,
    *,
    with_gumbel: bool = False,
    need_rank: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs single-pass FlashNucleus sampling with log-probs and ranks.

    Returns ``(tokens_i64 [B, 1], tokens_i32 [B, 1], log_probs [B, 1] float32,
    ranks [B] int32)``. Returning both token dtypes from the compiled region
    avoids an eager cast outside ``torch.compile`` when building
    ``LogprobsTensors``.
    """
    assert spec.ops_prebuilt, (
        "sample_flash_nucleus requires prebuilt FlashNucleus TPU custom ops"
    )
    head = cast("VocabParallelEmbedding", owner.lm_head)
    weight = cast(torch.Tensor, head.weight)
    vocab_start = cast(torch.Tensor, head.org_vocab_start_index)
    num_padding = cast(torch.Tensor, head.num_org_vocab_padding)

    t_1d = temperatures.squeeze(-1).to(torch.float32)
    k_1d = top_k.squeeze(-1).to(torch.int32)
    p_1d = top_p.squeeze(-1).to(torch.float32)

    if spec.tp_size == 1:
        tok_i32, _, log_probs, ranks = flash_nucleus_op.flash_nucleus_single_shard_op(
            hidden_states,
            weight,
            t_1d,
            k_1d,
            p_1d,
            u_cand[:, : spec.local_candidates],
            seed0,
            seed1,
            num_padding,
            weight_transposed=spec.weight_transposed,
            keep_fp32_logits=spec.keep_fp32_logits,
            use_pallas=spec.use_pallas,
            vmem_spill_threshold_bytes=spec.vmem_spill_threshold_bytes,
            k_lane=spec.k_lane,
            scale=spec.scale,
            soft_cap=spec.soft_cap,
            with_gumbel=with_gumbel,
            need_rank=need_rank,
        )
    else:
        tok_i32, _, log_probs, ranks = flash_nucleus_op.flash_nucleus_tp_exact_op(
            hidden_states,
            weight,
            t_1d,
            k_1d,
            p_1d,
            u_cand[:, : spec.merged_candidates],
            seed0,
            seed1,
            vocab_start,
            num_padding,
            tp_size=spec.tp_size,
            k_send=spec.send_candidates,
            weight_transposed=spec.weight_transposed,
            keep_fp32_logits=spec.keep_fp32_logits,
            use_pallas=spec.use_pallas,
            vmem_spill_threshold_bytes=spec.vmem_spill_threshold_bytes,
            k_lane=spec.k_lane,
            scale=spec.scale,
            soft_cap=spec.soft_cap,
            with_gumbel=with_gumbel,
            need_rank=need_rank,
        )
    return (
        tok_i32.to(torch.int64).unsqueeze(1),
        tok_i32.unsqueeze(1),
        log_probs.unsqueeze(1),
        ranks,
    )


def sample_flash_nucleus_with_logprobs(
    owner: torch.nn.Module,
    spec: FlashNucleusHeadSpec,
    hidden_states: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    u_cand: torch.Tensor,
    seed0: torch.Tensor,
    seed1: torch.Tensor,
    *,
    with_gumbel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Runs single-pass FlashNucleus sampling and returns sampled log-probs.

    Returns ``(selected_tokens [B, 1] int64, sampled_logprobs [B, 1] float32)``,
    where each log-prob equals unfiltered ``log_softmax(logits / T, dim=-1)[tok]``
    over the full valid vocabulary (using ``T = 1.0`` for greedy rows). This
    matches vLLM's unscaled ``raw_logprobs`` when ``T == 1.0`` or greedy.
    """
    tokens_i64, _, log_probs, _ = sample_flash_nucleus_outputs(
        owner,
        spec,
        hidden_states,
        temperatures,
        top_k,
        top_p,
        u_cand,
        seed0,
        seed1,
        with_gumbel=with_gumbel,
    )
    return tokens_i64, log_probs


def sample_flash_nucleus(
    owner: torch.nn.Module,
    spec: FlashNucleusHeadSpec,
    hidden_states: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    u_cand: torch.Tensor,
    seed0: torch.Tensor,
    seed1: torch.Tensor,
    *,
    with_gumbel: bool = False,
) -> torch.Tensor:
    """Runs single-pass FlashNucleus sampling on ``owner``'s LM-head shard(s).

    Returns ``selected_tokens [B, 1] int64``.
    """
    tokens, _ = sample_flash_nucleus_with_logprobs(
        owner,
        spec,
        hidden_states,
        temperatures,
        top_k,
        top_p,
        u_cand,
        seed0,
        seed1,
        with_gumbel=with_gumbel,
    )
    return tokens
