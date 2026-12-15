# SPDX-FileCopyrightText: Copyright contributors to the tpu-inference project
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
# pyrefly: ignore-errors
"""Mamba slot accessors the megakernel reads (reference
``layers/core/attention_metadata.py`` ``mamba_state_of`` / ``mamba_ckpt_of``).

Copied unchanged: with the staged walk's stacked slots (``mamba_*_stack``,
VLLM_TPU_STAGED_WALK_STACKED) the row of the stack, else the group's own
``mamba_*_indices``.
"""

from typing import Any


def mamba_state_of(md: Any) -> Any:
    """`md.mamba_state_indices`, or its row of the staged walk's stack
    (VLLM_TPU_STAGED_WALK_STACKED). Call it inside the traced forward: vLLM's
    compiled forward resolves metadata attributes as graph inputs, so the
    stack enters whole and the row slice is an in-graph op (a slice taken
    outside would reach the program as a view of the larger buffer, which
    torch_tpu rejects with RuntimeProgramInputMismatch)."""
    stack = getattr(md, "mamba_state_stack", None)
    if stack is None:
        return getattr(md, "mamba_state_indices", None)
    return stack[md.mamba_stack_row]


def mamba_ckpt_of(md: Any) -> Any:
    """`md.mamba_ckpt_indices`, or its row of the stack; see `mamba_state_of`."""
    stack = getattr(md, "mamba_ckpt_stack", None)
    if stack is None:
        return getattr(md, "mamba_ckpt_indices", None)
    return stack[md.mamba_stack_row]
