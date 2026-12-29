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
"""Token sampling from logits, as the TPU runner samples.

The exporter lowers the TPU runner's sampler (`TPUModelRunner.sample_from_logits`
and `_apply_temperature`) into every artifact, so that an artifact samples as
vLLM does. This module is a copy of it, kept inside the experimental exporter;
`tests/experimental/export/test_sampler_parity.py` checks that the two agree.

A row with temperature <= `SAMPLING_EPS` takes the argmax. Other rows are
sampled with the Gumbel-max trick: divide the logits by the temperature,
optionally mask them to the top-k / top-p set by bisection
(`apply_top_k_top_p`), add Gumbel noise from `u`, and take the argmax. No step
sorts the vocabulary.

The candidate-block path (`apply_top_k_top_p_candidates`) is copied too, with
its blocks picked by a sort instead of `torch.topk`: TorchTPU lowers
`torch.topk` to `chlo.top_k`, which StableHLO's compatibility guarantees do not
cover, while an artifact must stay compilable by later PJRT plugins.
"""

import torch

from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    CANDIDATE_BLOCK,
    MASKED_LOGIT_VALUE,
    apply_top_k_top_p,
)

SAMPLING_EPS = 1e-5


def apply_temperature(logits: torch.Tensor, temperatures: torch.Tensor) -> torch.Tensor:
    """Divides logits by the temperature; a zero temperature divides by 1."""
    safe_temperatures = torch.where(temperatures == 0.0, 1.0, temperatures)
    return logits / safe_temperatures


def apply_top_k_top_p_candidates(
    logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    num_blocks: int,
    apply_top_p: bool = True,
) -> torch.Tensor:
    """The runner's `apply_top_k_top_p_candidates`, with the `num_blocks`
    blocks of largest maxima taken from a stable descending sort of the block
    maxima (`stablehlo.sort`, over V / CANDIDATE_BLOCK values per row) instead
    of `torch.topk` (`chlo.top_k`). The two pick the same blocks unless block
    maxima tie at the cut, and both match the full vocabulary under the same
    condition: no more than `num_blocks - k + 1` logits tie at the k-th value.

    Args:
      logits: [batch, vocab_size], vocab_size a multiple of CANDIDATE_BLOCK.
      top_k: [batch, 1]; active rows keep 1 <= top_k <= num_blocks // 2, rows
        with top_k <= 0 are returned unmasked.
      top_p: [batch, 1].
      num_blocks: candidate blocks, at most vocab_size // CANDIDATE_BLOCK.
    """
    rows, vocab_size = logits.shape
    blocks = logits.reshape(rows, vocab_size // CANDIDATE_BLOCK, CANDIDATE_BLOCK)
    block_max = blocks.amax(dim=-1)
    order = torch.sort(block_max, dim=-1, descending=True, stable=True).indices
    block_ids = order[:, :num_blocks]
    candidates = torch.gather(
        blocks, 1, block_ids.unsqueeze(-1).expand(-1, -1, CANDIDATE_BLOCK)
    ).reshape(rows, num_blocks * CANDIDATE_BLOCK)
    kept = (
        apply_top_k_top_p(candidates, top_k, top_p, apply_top_p=apply_top_p)
        > MASKED_LOGIT_VALUE
    )
    inf = torch.full_like(candidates, float("inf"))
    cutoff = torch.where(kept, candidates, inf).amin(dim=-1, keepdim=True)
    masked = torch.where(
        logits >= cutoff, logits, torch.full_like(logits, MASKED_LOGIT_VALUE)
    )
    return torch.where(top_k > 0, masked, logits)


def sample_from_logits(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    u: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    all_greedy: bool = False,
    topk_candidates: int = 0,
    apply_topk_topp: bool = True,
    apply_top_k: bool = True,
    apply_top_p: bool = True,
) -> torch.Tensor:
    """Samples one token id per row of logits[R, V]; returns [R, 1].

    Args:
      logits: [R, V].
      temperatures: [R, 1].
      u: uniform values in (0, 1) broadcastable to [R, V]: one per logit.
      top_k: [R, 1]; a row with top_k <= 0 keeps every token.
      top_p: [R, 1]; a row with top_p >= 1 keeps every token.
      all_greedy: every row takes the argmax.
      topk_candidates: candidate blocks for `apply_top_k_top_p_candidates`;
        0 masks over the full vocabulary.
      apply_topk_topp: False skips both top-k and top-p bisections.
      apply_top_k: False skips the top-k bisection.
      apply_top_p: False skips the top-p bisection.
    """
    if all_greedy:
        return torch.argmax(logits, dim=-1, keepdim=True)
    is_greedy = temperatures <= SAMPLING_EPS
    scaled_logits = apply_temperature(logits, temperatures)
    eff_top_k = apply_topk_topp and apply_top_k
    eff_top_p = apply_topk_topp and apply_top_p
    if eff_top_k and topk_candidates > 0:
        masked_logits = apply_top_k_top_p_candidates(
            scaled_logits, top_k, top_p, topk_candidates, apply_top_p=eff_top_p
        )
    elif eff_top_k or eff_top_p:
        masked_logits = apply_top_k_top_p(
            scaled_logits,
            top_k,
            top_p,
            apply_top_k=eff_top_k,
            apply_top_p=eff_top_p,
        )
    else:
        masked_logits = scaled_logits
    u_clamped = torch.clamp(
        u, min=torch.finfo(u.dtype).tiny, max=1.0 - torch.finfo(u.dtype).eps
    )
    gumbel_noise = -torch.log(-torch.log(u_clamped))
    noisy_logits = masked_logits + gumbel_noise
    final_logits = torch.where(is_greedy, logits, noisy_logits)
    return torch.argmax(final_logits, dim=-1, keepdim=True)
