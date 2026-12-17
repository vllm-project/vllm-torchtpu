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
"""Runner-side staging and per-layer opt-in for mm_prefix bidirectional spans.

Models such as Gemma 3 and Gemma 4 attend bidirectionally within each image or
video soft-token span while keeping text tokens causal. This module resolves
the model's mm_prefix settings, opts eligible batched-RPA layers into reading
`AttentionMetadata.mm_prefix_ranges`, and stages per-step spans into a static
`[target_num_reqs, max_ranges, 2]` int32 tensor so compiled graphs keep a fixed
op signature across prefill and decode steps.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.attention.backends.utils import compute_mm_prefix_ranges

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig

    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackendImpl

logger = init_logger(__name__)


@dataclass(frozen=True)
class MmPrefixConfig:
    """Resolved per-model settings for bidirectional image/video attention."""

    max_ranges: int
    sliding_window: int | None
    clamp_sliding_window: bool
    span_pad: int
    sliding_layers_only: bool


def resolve_config(
    model: Any,
    model_config: ModelConfig,
) -> MmPrefixConfig | None:
    """Returns resolved mm_prefix settings, or None when mm_prefix is inactive."""
    max_ranges = envs.VLLM_TPU_MM_PREFIX_MAX_RANGES
    if not (max_ranges and model_config.is_mm_prefix_lm):
        return None
    hf_text_config = model_config.hf_text_config
    clamp_sliding_window = bool(
        getattr(model, "mm_prefix_clamp_sliding_window", False)
        or getattr(hf_text_config, "mm_prefix_clamp_sliding_window", False)
    )
    span_pad = int(getattr(model, "mm_prefix_span_leading_pad_modulus", 0))
    # Gemma 4 with use_bidirectional_attention="vision" applies bidirectional
    # image/video attention only on sliding-attention layers; full-attention
    # layers stay causal (matching upstream _clear_mm_prefix_for_full_attn_layers).
    sliding_layers_only = (
        getattr(hf_text_config, "use_bidirectional_attention", None) == "vision"
    )
    return MmPrefixConfig(
        max_ranges=max_ranges,
        sliding_window=model_config.get_sliding_window(),
        clamp_sliding_window=clamp_sliding_window,
        span_pad=span_pad,
        sliding_layers_only=sliding_layers_only,
    )


def opt_in_layer(
    impl: PallasAttentionBackendImpl,
    attn_layer: Any,
    *,
    is_draft: bool,
    config: MmPrefixConfig | None,
) -> bool:
    """Opts `impl` into mm_prefix if eligible; returns whether enabled."""
    if config is None or not attn_layer.use_mm_prefix:
        return False
    if config.sliding_layers_only and impl.sliding_window is None:
        return False
    if is_draft:
        logger.warning_once(
            "Image and video tokens attend causally in speculative-decoding "
            "draft layers (mm_prefix is not enabled on draft models)."
        )
        return False
    reason = impl.mm_prefix_unsupported_reason()
    if reason is not None:
        logger.warning_once(
            "Image and video tokens attend causally instead of in both "
            "directions (mm_prefix): %s.",
            reason,
        )
        return False
    impl.use_mm_prefix = True
    return True


class MmPrefixRangeStager:
    """Stages per-step image/video spans into device tensors for batched RPA."""

    def __init__(
        self,
        max_num_reqs: int,
        config: MmPrefixConfig,
        device: torch.device | str,
    ) -> None:
        self.config = config
        self.device = device
        self._cpu_buf = torch.full(
            (max_num_reqs, config.max_ranges, 2),
            -1,
            dtype=torch.int32,
            device="cpu",
            pin_memory=PIN_MEMORY,
        )
        self._empty_by_bucket: dict[int, torch.Tensor] = {}

    def empty_ranges(self, num_reqs: int) -> torch.Tensor:
        """Returns cached span-free (-1) ranges for a request bucket of `num_reqs`."""
        ranges = self._empty_by_bucket.get(num_reqs)
        if ranges is None:
            ranges = torch.full(
                (num_reqs, self.config.max_ranges, 2), -1, dtype=torch.int32
            ).to(self.device)
            self._empty_by_bucket[num_reqs] = ranges
        return ranges

    def stage(
        self,
        *,
        start_index: int,
        num_scheduled_tokens_per_req: np.ndarray,
        target_num_reqs: int,
        req_ids: Sequence[str | None],
        requests: Mapping[str, Any],
        num_computed_tokens_cpu: np.ndarray,
        num_prompt_tokens: np.ndarray,
        seq_lens_np: np.ndarray,
        upload: Callable[[str, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Stages active image/video spans for this chunk and returns a device tensor.

        Decode, speculative-verify, and text-only steps reuse the cached
        span-free device tensor with no CPU fill or H2D transfer.
        """
        num_reqs = len(num_scheduled_tokens_per_req)
        computed = num_computed_tokens_cpu[start_index : start_index + num_reqs]
        prompt_lens = num_prompt_tokens[start_index : start_index + num_reqs]
        # Skip 1-token steps (no later key) and post-prompt decode/verify steps.
        rows = np.flatnonzero(
            (num_scheduled_tokens_per_req > 1) & (computed < prompt_lens)
        )
        if rows.size == 0:
            return self.empty_ranges(target_num_reqs)

        spans_per_row = compute_mm_prefix_ranges(
            [
                requests[cast(str, req_ids[start_index + row])].mm_features
                for row in rows
            ],
            sliding_window=self.config.sliding_window,
            clamp_sliding_window=self.config.clamp_sliding_window,
            span_pad=self.config.span_pad,
        )
        max_ranges = self.config.max_ranges
        active_rows: list[tuple[int, list[tuple[int, int]]]] = []
        for i, row in enumerate(rows):
            first = int(computed[row])
            end = int(seq_lens_np[row])
            # Spans wholly before or after this step's tokens change nothing.
            spans = sorted(s for s in spans_per_row[i] if s[1] >= first and s[0] < end)
            if not spans:
                continue
            if any(s[1] >= end for s in spans):
                logger.warning_once(
                    "An image or video span is split across prefill steps, so "
                    "its earlier tokens cannot attend to its later ones. Pass "
                    "--disable-chunked-mm-input."
                )
            if len(spans) > max_ranges:
                logger.warning_once(
                    "A request prefills more than %d image/video spans in one "
                    "step; the rest attend causally. Raise "
                    "VLLM_TPU_MM_PREFIX_MAX_RANGES.",
                    max_ranges,
                )
                spans = spans[:max_ranges]
            active_rows.append(
                (int(row), [(s_start, min(s_end, end - 1)) for s_start, s_end in spans])
            )

        if not active_rows:
            return self.empty_ranges(target_num_reqs)

        view = self._cpu_buf[:target_num_reqs]
        ranges = view.numpy()
        ranges.fill(-1)
        for row, spans in active_rows:
            for slot, span in enumerate(spans):
                ranges[row, slot] = span
        return upload("mm_prefix_ranges", view)
