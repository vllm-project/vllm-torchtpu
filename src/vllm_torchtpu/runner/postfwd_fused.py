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
"""Fused post-forward spec-decode preparation for async TPU runners.

Enabled at runner init via ``additional_config["tpu_postfwd_fused"] = True``.
Fuses deferred rejected-draft subtraction, async token substitution, and draft
extraction into one compiled program once a shape key is warmed; falls back to
separate compiled calls on unwarmed serving shapes.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.tpu_runner_async_output import (
    compiled_subtract_num_rejected_tokens,
    compiled_subtract_substitute_extract,
)

logger = init_logger(__name__)

STATS_EVERY = 5000


def subst_indices(
    runner: Any,
    input_len: int,
    cur_np: np.ndarray,
    pre_np: np.ndarray,
    pad_and_stage: Callable[
        [Any, int, np.ndarray, np.ndarray], tuple[torch.Tensor, torch.Tensor]
    ],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build padded device substitution indices cached by value."""
    key = (input_len, cur_np.tobytes(), pre_np.tobytes())
    cached = runner._postfwd_subst_cache
    if cached is not None and cached[0] == key:
        return cached[1], cached[2]
    cur_dev, pre_dev = pad_and_stage(runner, input_len, cur_np, pre_np)
    runner._postfwd_subst_cache = (key, cur_dev, pre_dev)
    return cur_dev, pre_dev


def prepare(
    runner: Any,
    seq_lens: torch.Tensor,
    pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    start_index: int,
    spec_decode_metadata: Any,
    subst_indices_pair: tuple[np.ndarray, np.ndarray],
    pad_and_stage: Callable[
        [Any, int, np.ndarray, np.ndarray], tuple[torch.Tensor, torch.Tensor]
    ],
    run_merged: (
        Callable[
            [tuple[Any, ...], Any],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
        ]
        | None
    ) = None,
) -> torch.Tensor:
    """Run deferred rejected-draft subtraction, substitution, and draft
    extraction as one compiled program; fall back to separate compiled
    calls if unwarmed during serving.
    """
    num_rejected, seq_idx, pos_idx = pending
    pre = runner._pre_async_results
    cur_np, pre_np = subst_indices_pair
    args = None
    key = None
    warm = runner._postfwd_warm_keys
    if (
        spec_decode_metadata is not None
        and len(cur_np) > 0
        and pre is not None
        and pre.next_tokens_tpu is not None
        and pre.next_tokens_tpu.dim() == 1
    ):
        input_len = int(runner.input_ids.shape[0])
        subst_spec = ((input_len,), torch.int32)
        key = (
            (tuple(seq_lens.shape), seq_lens.dtype),
            (tuple(runner.position_ids.shape), runner.position_ids.dtype),
            (tuple(num_rejected.shape), num_rejected.dtype),
            (tuple(seq_idx.shape), seq_idx.dtype),
            (tuple(pos_idx.shape), pos_idx.dtype),
            (tuple(runner.input_ids.shape), runner.input_ids.dtype),
            subst_spec,
            subst_spec,
            (tuple(pre.next_tokens_tpu.shape), pre.next_tokens_tpu.dtype),
            (
                tuple(spec_decode_metadata.final_logits_indices.shape),
                spec_decode_metadata.final_logits_indices.dtype,
            ),
            (
                tuple(spec_decode_metadata.target_logits_indices.shape),
                spec_decode_metadata.target_logits_indices.dtype,
            ),
        )
        if key in warm or not runner.warmup_done:
            cur_dev, pre_dev = subst_indices(
                runner, input_len, cur_np, pre_np, pad_and_stage
            )
            args = (
                seq_lens,
                runner.position_ids,
                num_rejected,
                seq_idx,
                pos_idx,
                runner.input_ids,
                cur_dev,
                pre_dev,
                pre.next_tokens_tpu,
                spec_decode_metadata.final_logits_indices,
                spec_decode_metadata.target_logits_indices,
            )
        else:
            logger.warning_once(
                "POSTFWD_FUSED: unwarmed serving shape key %s "
                "(%d warmed shapes); falling back to separate compiled calls.",
                key,
                len(warm),
            )
    stats = runner._postfwd_stats
    if args is None:
        stats[1] += 1
        seq_lens, runner.position_ids = compiled_subtract_num_rejected_tokens(
            seq_lens, runner.position_ids, num_rejected, seq_idx, pos_idx
        )
    else:
        assert key is not None
        merged = run_merged(args, key) if run_merged is not None else None
        seq_lens, runner.position_ids, input_ids, draft_token_ids = (
            merged
            if merged is not None
            else compiled_subtract_substitute_extract(*args)
        )
        warm.add(key)
        stats[0] += 1
        runner._postfwd_fused_out = (start_index, input_ids, draft_token_ids)
    n = stats[0] + stats[1]
    if n == 1 or n % STATS_EVERY == 0:
        logger.info(
            "POSTFWD_FUSED: %d fused, %d separate; %d warmed shapes",
            stats[0],
            stats[1],
            len(warm),
        )
    return seq_lens


def consume_handoff(
    runner: Any,
    start_index: int,
    spec_decode_metadata: Any,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Pop and return ``(input_ids, draft_token_ids)`` if a fused handoff
    matches ``start_index``, else ``None``."""
    postfwd_out = runner._postfwd_fused_out
    runner._postfwd_fused_out = None
    if (
        postfwd_out is not None
        and spec_decode_metadata is not None
        and postfwd_out[0] == start_index
    ):
        return postfwd_out[1], postfwd_out[2]
    return None
