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
"""Host staging helper for per-request trailing token lookback windows."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm_torchtpu import utils
from vllm_torchtpu.compilation.decorators import tpu_compile

if TYPE_CHECKING:
    from vllm.config.speculative import SpeculativeConfig

LOOKBACK_PAD_TOKEN_ID: int = -1


def fill_lookback_token_ids(
    staging_np: np.ndarray,
    input_batch: Any,
    num_reqs: int,
    *,
    start_index: int = 0,
    replay_starts: Sequence[int] | None = None,
) -> bool:
    """Fill ``staging_np`` (``int32[max_num_reqs, depth]``) with lookback IDs.

    Mirrors ``GPUModelRunner._prepare_lookback_token_ids`` from upstream vLLM
    v0.33.0 (``vllm/v1/worker/gpu_model_runner.py``), adapted for chunked TPU
    execution and bounded replay.

    Each active request row ``i`` (corresponding to batch row
    ``start_index + i``) receives the ``depth`` token IDs immediately preceding
    its current ``num_computed_tokens_cpu`` position in reverse offset order
    (column ``k`` holds position ``start - (k + 1)``), padded with
    ``LOOKBACK_PAD_TOKEN_ID`` (``-1``) outside ``[0, limit)``.

    ``limit`` is ``max(num_prompt_tokens, replay_start)`` on every step (with
    ``replay_starts`` supplied by ``BoundedReplayTracker.build_replay_starts``):
    positions below ``replay_start`` were not written by bounded replay and
    stay visible from host lookback even across multi-chunk replays, while
    generated positions at or above ``max(num_prompt_tokens, replay_start)``
    are filled with ``-1`` so the model reads them from device-side cache.

    Returns ``True`` if at least one staged entry is a valid token ID and
    ``False`` when the entire staging array is ``LOOKBACK_PAD_TOKEN_ID``.
    """
    if num_reqs <= 0:
        staging_np.fill(LOOKBACK_PAD_TOKEN_ID)
        return False
    depth = staging_np.shape[1]
    end_idx = start_index + num_reqs
    starts = input_batch.num_computed_tokens_cpu[start_index:end_idx, None]
    lookback_positions = starts - np.arange(1, depth + 1)
    limits = input_batch.num_prompt_tokens[start_index:end_idx, None]
    if replay_starts is not None:
        replay_arr = np.asarray(replay_starts[:num_reqs], dtype=limits.dtype)[:, None]
        limits = np.maximum(limits, replay_arr)
    valid_mask = (lookback_positions >= 0) & (lookback_positions < limits)
    staging_np.fill(LOOKBACK_PAD_TOKEN_ID)
    if not valid_mask.any():
        return False
    batch_rows = np.arange(start_index, end_idx)[:, None]
    gathered_token_ids = input_batch.token_ids_cpu[
        batch_rows, np.clip(lookback_positions, 0, None)
    ]
    staging_np[:num_reqs] = np.where(
        valid_mask, gathered_token_ids, LOOKBACK_PAD_TOKEN_ID
    )
    return True


def shift_lookback_token_ids(
    staged_lookback: torch.Tensor,
    depth: int,
    num_rejected: torch.Tensor,
    rejected_seq_idx: torch.Tensor,
) -> torch.Tensor:
    """Shift host-staged lookback windows on-device by per-request rejections.

    Under async speculative decoding, host ``num_computed_tokens_cpu`` advances
    optimistically assuming all ``K`` drafts were accepted, so column ``k`` of
    ``staged_lookback`` (shape ``[max_num_reqs, depth + K]``) holds position
    ``optimistic_start - (k + 1)``. When ``r`` drafts were actually rejected on
    the previous step, the real start position is ``optimistic_start - r``, so
    true lookback column ``k`` (``0 <= k < depth``) is at column ``k + r`` of
    ``staged_lookback``.

    Rows with ``rejected_seq_idx < 0`` (new requests or padded inactive rows)
    shift by ``0``. Any out-of-range shifted column is masked to
    ``LOOKBACK_PAD_TOKEN_ID``.
    """
    max_reqs, staged_width = staged_lookback.shape
    zero = num_rejected.new_zeros(())
    row_shift = torch.where(
        rejected_seq_idx >= 0,
        num_rejected[rejected_seq_idx.clamp(min=0)],
        zero,
    )
    if row_shift.shape[0] < max_reqs:
        row_shift = torch.nn.functional.pad(
            row_shift, (0, max_reqs - row_shift.shape[0])
        )
    elif row_shift.shape[0] > max_reqs:
        row_shift = row_shift[:max_reqs]
    col_offsets = torch.arange(depth, device=staged_lookback.device, dtype=torch.int64)
    raw_cols = row_shift.to(torch.int64).unsqueeze(1) + col_offsets.unsqueeze(0)
    in_bounds = (raw_cols >= 0) & (raw_cols < staged_width)
    gathered = torch.gather(
        staged_lookback, dim=1, index=raw_cols.clamp(0, staged_width - 1)
    )
    pad = staged_lookback.new_full((), LOOKBACK_PAD_TOKEN_ID)
    return torch.where(in_bounds, gathered, pad)


def slice_lookback_token_ids(
    staged_lookback: torch.Tensor,
    depth: int,
) -> torch.Tensor:
    """Return the leading ``depth`` columns of ``staged_lookback``."""
    return staged_lookback[:, :depth].contiguous()


# Compiled on TPU so async-spec lookback shift/slice each run as one cached
# program keyed on input shapes alone (warmed in `_precompile_async_spec_glue`,
# matching `compiled_subtract_num_rejected_tokens` in `tpu_runner_async_output`).
_shift_lookback_token_ids_tpu = tpu_compile(shift_lookback_token_ids)
_slice_lookback_token_ids_tpu = tpu_compile(slice_lookback_token_ids)


def compiled_shift_lookback_token_ids(
    staged_lookback: torch.Tensor,
    depth: int,
    num_rejected: torch.Tensor,
    rejected_seq_idx: torch.Tensor,
) -> torch.Tensor:
    """`shift_lookback_token_ids`, as one compiled program on TPU."""
    fn = (
        _shift_lookback_token_ids_tpu
        if staged_lookback.device.type == "tpu"
        else shift_lookback_token_ids
    )
    return fn(staged_lookback, depth, num_rejected, rejected_seq_idx)


def compiled_slice_lookback_token_ids(
    staged_lookback: torch.Tensor,
    depth: int,
) -> torch.Tensor:
    """`slice_lookback_token_ids`, as one compiled program on TPU."""
    fn = (
        _slice_lookback_token_ids_tpu
        if staged_lookback.device.type == "tpu"
        else slice_lookback_token_ids
    )
    return fn(staged_lookback, depth)


class TokenLookbackBuffer:
    """Reusable host staging and cached dummy buffers for token lookback.

    Allocates one CPU staging tensor of shape ``[max_num_reqs, depth + extra]``
    (where ``extra`` is ``num_speculative_tokens`` under async speculative
    decoding so :meth:`prepare` can shift each row on-device without a D2H sync)
    and one constant all-pad device tensor of shape ``[max_num_reqs, depth]``
    reused across dummy runs.

    Callers must wait on the runner's input staging fence before calling
    :meth:`prepare` and record the fence afterward before overwriting ``cpu``.
    """

    def __init__(
        self,
        *,
        max_num_reqs: int,
        depth: int,
        device: torch.device,
        extra_spec_cols: int = 0,
    ) -> None:
        self.depth = depth
        self.extra_spec_cols = extra_spec_cols
        self.device = device
        self.cpu = torch.full(
            (max_num_reqs, depth + extra_spec_cols),
            LOOKBACK_PAD_TOKEN_ID,
            dtype=torch.int32,
            device="cpu",
        )
        self.dummy = torch.full(
            (max_num_reqs, depth),
            LOOKBACK_PAD_TOKEN_ID,
            dtype=torch.int32,
            device=device,
        )
        self.current: torch.Tensor | None = None

    @classmethod
    def from_model(
        cls,
        model: Any,
        *,
        max_num_reqs: int,
        device: torch.device,
        async_scheduling: bool,
        speculative_config: SpeculativeConfig | None,
    ) -> TokenLookbackBuffer | None:
        if (
            not isinstance(model, utils.TokenLookbackModel)
            or model.token_lookback_depth <= 0
        ):
            return None
        extra_spec_cols = (
            int(speculative_config.num_speculative_tokens or 0)
            if (async_scheduling and speculative_config is not None)
            else 0
        )
        return cls(
            max_num_reqs=max_num_reqs,
            depth=model.token_lookback_depth,
            device=device,
            extra_spec_cols=extra_spec_cols,
        )

    def prepare(
        self,
        input_batch: Any,
        num_reqs: int,
        *,
        start_index: int = 0,
        replay_starts: Sequence[int] | None = None,
        num_rejected: torch.Tensor | None = None,
        rejected_seq_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        has_valid = fill_lookback_token_ids(
            self.cpu.numpy(),
            input_batch,
            num_reqs,
            start_index=start_index,
            replay_starts=replay_starts,
        )
        if not has_valid:
            self.current = self.dummy
            return self.current
        from vllm_torchtpu.runner import l6_fskip as _l6_fskip

        _l6_fskip.S.n += 1
        staged = self.cpu.to(self.device, non_blocking=True)
        if self.extra_spec_cols > 0:
            if rejected_seq_idx is not None and num_rejected is not None:
                self.current = compiled_shift_lookback_token_ids(
                    staged, self.depth, num_rejected, rejected_seq_idx
                )
            else:
                self.current = compiled_slice_lookback_token_ids(staged, self.depth)
        else:
            self.current = staged
        return self.current

    def prepare_dummy(self) -> torch.Tensor:
        self.current = self.dummy
        return self.current
