# Copyright 2025 Google LLC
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
"""The served reference's `apply_top_k_top_p`: the shared one plus
``apply_top_k=False``, which drops the top-k bisection when no request sets
top-k (the top-p-only sampler variant)."""

import torch

from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    MASKED_LOGIT_VALUE,
    topp_mask,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    apply_top_k_top_p as _apply_top_k_top_p,
)


def apply_top_k_top_p(
    logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    topk_candidates: int = 0,
    apply_top_k: bool = True,
) -> torch.Tensor:
    """Masks logits to the top-k values, then to the top-p mass.

    Rows with top_k <= 0 skip top-k and rows with top_p >= 1 skip top-p.
    `apply_top_k=False` drops the top-k bisection (32 reductions over the
    vocabulary) from the graph; the caller passes it only when every row has
    top_k <= 0, where the bisection's result is discarded anyway.
    """
    if topk_candidates > 0 or apply_top_k:
        return _apply_top_k_top_p(logits, top_k, top_p, topk_candidates)
    should_apply_topp = (top_p < 1.0).expand(-1, logits.shape[-1])
    topp_masked = topp_mask(logits, top_p, MASKED_LOGIT_VALUE)
    return torch.where(should_apply_topp, topp_masked, logits)
