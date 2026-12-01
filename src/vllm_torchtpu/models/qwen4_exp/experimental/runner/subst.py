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
"""Steady-decode token substitution programs of the served reference
(VLLM_TPU_SUBST_FRESH_IDS, VLLM_TPU_SUBST_EXTRACT_FUSED; the input program
runs the extract variant with VLLM_TPU_SUBST_IN_STEP_INPUTS). Same code as
the reference runner."""

import torch

from vllm_torchtpu.models.qwen4_exp.experimental.compilation.direct_dispatch import (
    tpu_compile as _tpu_compile,
)
from vllm_torchtpu.spec_decode.eagle3 import _static_shape_args


def _subst_prefix_impl(next_tokens: torch.Tensor, num_tokens: int, dtype: torch.dtype):
    """VLLM_TPU_SUBST_FRESH_IDS: fast token substitution's 1:1 steady-decode
    source, `next_tokens.flatten()[:num_tokens]`, as its own buffer. The eager
    slice is a view of the previous step's padded source, and torch_tpu
    re-materializes that view with an `execute_as_strided` program before
    every compiled consumer of the input ids (step inputs, target forward,
    draft). `clone` keeps the output from aliasing the input."""
    return next_tokens.reshape(-1)[:num_tokens].to(dtype).clone()


_subst_prefix_compiled = _static_shape_args(_tpu_compile(_subst_prefix_impl))


def _subst_prefix_extract_impl(
    next_tokens: torch.Tensor,
    num_tokens: int,
    dtype: torch.dtype,
    logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
):
    """VLLM_TPU_SUBST_EXTRACT_FUSED: `_subst_prefix_impl` plus the verified
    draft tokens `extract_draft_token_ids` gathers from the substituted ids,
    in one program instead of two (same integer gathers)."""
    ids = next_tokens.reshape(-1)[:num_tokens].to(dtype)
    drafts = ids.index_select(
        0, logits_indices.index_select(0, target_logits_indices + 1)
    )
    return ids.clone(), drafts


_subst_prefix_extract_compiled = _static_shape_args(
    _tpu_compile(_subst_prefix_extract_impl)
)


# VLLM_TPU_SUBST_STATIC_ARGS: the input ids reaching the async substitution can
