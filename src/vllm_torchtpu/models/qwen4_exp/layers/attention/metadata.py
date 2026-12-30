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
"""Per-step attention metadata that Qwen4Exp layers read."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

from vllm.forward_context import get_forward_context, is_forward_context_available

if TYPE_CHECKING:
    import torch


class StepAttnMetadata(Protocol):
    """Attention metadata fields that Qwen4Exp reads for one step."""

    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    block_tables: torch.Tensor
    request_distribution: torch.Tensor
    # int32 [num_reqs] raw-key ring slot of each request; None without sparse QSA.
    qsa_raw_ring_indices: torch.Tensor | None


def read_num_valid_tokens(layer_name: str) -> torch.Tensor | None:
    """Returns the step's real token count as a 1-element int32 tensor.

    The runner fills padded request slots with the last query_start_loc
    entry, so that entry counts the real tokens. This keeps the count a
    forward input instead of the process-global token_padding state.
    """
    if not is_forward_context_available():
        return None
    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict) or layer_name not in attn_metadata:
        return None
    metadata = cast("dict[str, StepAttnMetadata]", attn_metadata)[layer_name]
    return metadata.query_start_loc[-1:]
