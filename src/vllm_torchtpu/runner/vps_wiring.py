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
"""Wiring helpers for vocab-parallel speculative-decode verify (VPS).

Resolves whether a model's target LM head is eligible for vocab-parallel
verification, computes fallback row bucket sizes for active requests whose
``top_k`` falls outside ``[1, VP_KC]``, and reads VPS configuration knobs from
``vllm_torchtpu.envs``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from vllm_torchtpu import envs

FALLBACK_BUCKETS = (4, 8, 16, 32, 64)


def verify_enabled() -> bool:
    return bool(envs.VLLM_TPU_VPS_VERIFY)


def stats_every() -> int:
    """VPS_FALLBACK log period in VPS chunks (0 disables periodic logging)."""
    return int(envs.VLLM_TPU_VPS_STATS_EVERY)


def fallback_max() -> int:
    return int(envs.VLLM_TPU_VPS_FALLBACK_ROWS)


def cand_draws() -> bool:
    v = str(envs.VLLM_TPU_VPS_DRAWS).strip().lower()
    if v in ("", "full", "vpbx"):
        return False
    if v in ("candidate", "vpb"):
        return True
    raise ValueError(
        f"Invalid value '{v}' for VLLM_TPU_VPS_DRAWS: use full or candidate."
    )


def fallback_path() -> bool:
    """Whether VPS chunks run ``vp_verify_fb`` (fallback or candidate draws)."""
    return fallback_max() > 0 or cand_draws()


def verify_fuse() -> bool:
    """VLLM_TPU_HXS_VERIFY_FUSE: packed glue gathers in ``vp_verify_fb``."""
    return envs.VLLM_TPU_HXS_VERIFY_FUSE == "1"


VERIFY_FUSE_ENGAGED = (
    "VLLM_TPU_HXS_VERIFY_FUSE engaged: VPS verify uses packed candidate-row "
    "and per-row parameter gathers with int32 flag math and accept-length sums"
)


def range_rows(
    top_k: torch.Tensor,
    temperatures: torch.Tensor,
    vocab_size: int,
    kc: int,
    rows_per_req: int,
) -> int:
    """Upper bound on fallback rows for active non-greedy requests whose
    ``top_k`` is outside ``[1, kc]`` (unset ``top_k >= vocab_size`` -> 0)."""
    k = torch.where(top_k >= vocab_size, torch.zeros_like(top_k), top_k)
    live = temperatures.to(torch.float32) != 0
    return int((live & ~((k >= 1) & (k <= kc))).sum()) * rows_per_req


def fallback_slots(need_rows: int, max_rows: int) -> int | None:
    """Static fallback row bucket ``F``: 0 when none needed, smallest bucket in
    ``FALLBACK_BUCKETS`` fitting ``need_rows`` (capped at ``max_rows``), or None
    when ``need_rows > max_rows`` (chunk keeps the full-logits verify path)."""
    if need_rows == 0:
        return 0
    if need_rows > max_rows:
        return None
    for b in FALLBACK_BUCKETS:
        if need_rows <= b <= max_rows:
            return b
    return max_rows


def fallback_variants(max_rows: int) -> list[int]:
    """Every static fallback row count ``fallback_slots`` can return (for warmup)."""
    out = {fallback_slots(0, max_rows)}
    for need in range(1, max_rows + 1):
        out.add(fallback_slots(need, max_rows))
    return sorted(v for v in out if v is not None)


@dataclass(frozen=True)
class VpsHead:
    """Target LM head descriptor resolved once at model load."""

    processor: Any
    head: Any
    shard_offset: int
    shard_width: int
    full_vocab: int
    tp_size: int


def resolve_vps_head(
    model: torch.nn.Module,
    block: int,
    kc: int,
    dp_lockstep: bool = False,
) -> tuple[VpsHead | None, str]:
    """Return ``(VpsHead, "")`` when the model can run VPS verify, else
    ``(None, reason)``.

    Refused under expert-parallel DP lockstep (an idle engine issues the
    full-logits collective in lockstep with busy peers). Requires ``kc + 1``
    whole blocks of ``block`` per shard to support the fallback sentinel, and
    uniform unpadded shards across all TP ranks so every rank reaches the same
    decision.
    """
    from vllm.lora.layers import LogitsProcessorWithLoRA

    from vllm_torchtpu.runner.greedy_top_tokens import find_passthrough_head_owner

    if dp_lockstep:
        return (
            None,
            (
                "expert-parallel DP lockstep "
                "(an idle engine issues the full-logits collective)"
            ),
        )
    owner, reason = find_passthrough_head_owner(model)
    if owner is None:
        return None, reason or "no eligible lm_head and logits_processor"
    processor = owner.logits_processor
    head = owner.lm_head
    if isinstance(processor, LogitsProcessorWithLoRA):
        return None, "LogitsProcessorWithLoRA is not supported by VPS"
    if getattr(processor, "logits_as_input", False):
        return None, "logits_as_input"
    if (
        getattr(processor, "soft_cap", None) is not None
        or getattr(processor, "scale", 1.0) != 1.0
    ):
        return None, "the logits processor applies a soft cap or a scale"
    si = head.shard_indices
    tp = int(getattr(head, "tp_size", 1))
    org_vocab_size = int(processor.org_vocab_size)
    padded_vocab_size = int(getattr(processor, "vocab_size", org_vocab_size))
    width = int(si.org_vocab_end_index - si.org_vocab_start_index)
    if tp < 2:
        return None, "the LM head is not tensor-parallel"
    if (
        int(getattr(si, "num_org_vocab_padding", 0)) != 0
        or int(getattr(si, "num_added_elements", 0)) != 0
        or padded_vocab_size != org_vocab_size
        or org_vocab_size % tp != 0
        or org_vocab_size != tp * width
    ):
        return None, "the vocab shards carry padding or added tokens"
    if width % block or width // block < kc + 1:
        return (
            None,
            f"shard width {width} is not >= {kc + 1} whole blocks of {block}",
        )
    return (
        VpsHead(
            processor,
            head,
            int(si.org_vocab_start_index),
            width,
            org_vocab_size,
            tp,
        ),
        "",
    )


def step_eligible(input_batch: Any, requests: Mapping[str, Any]) -> bool:
    """Whether this step's verify chunks may run vocabulary-parallel:
    non-greedy, no logprobs, and no structured outputs."""
    if input_batch.all_greedy or input_batch.max_num_logprobs is not None:
        return False
    for req_id in input_batch.req_ids:
        if req_id is None:
            continue
        params = requests[req_id].sampling_params
        if params is not None and params.structured_outputs is not None:
            return False
    return True


def local_logits(vh: VpsHead, hidden: torch.Tensor) -> torch.Tensor:
    """Compute the rank's vocab shard of target logits ``[rows, shard_width]``."""
    return vh.processor._get_logits(
        hidden, vh.head, getattr(vh.head, "bias", None), skip_gather=True
    )
