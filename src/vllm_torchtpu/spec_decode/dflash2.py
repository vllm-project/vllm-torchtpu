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
"""Model-agnostic greedy DFlash2 proposer for TPU.

Follows upstream's ``DFlash2Speculator`` draft step
(``vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py``):
run the drafter backbone, compute top-k candidates per mask slot, score
transition edges with the candidate selector, and walk one candidate per
slot. Everything else (context K/V, input layout, buckets, precompile, DP
lockstep, async) is inherited from ``DFlashProposer``.
"""

from __future__ import annotations

from typing import Literal

import torch
from vllm.config import VllmConfig

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.spec_decode.dflash import DFlashProposer

DFLASH2_DRAFT_ARCHITECTURES = frozenset({"DFlash2DraftModel", "DFlash2BeamDraftModel"})

# Candidate-head architectures that share the DFlash method name but are not
# supported by this proposer (Ricursive needs a NoPE context-KV override;
# LiLiCorr uses a different speculator). Never fall back to DFlashProposer.
UNSUPPORTED_DFLASH2_ARCHITECTURES = frozenset(
    {"DFlash2RicursiveDraftModel", "LiLiCorrDraftModel"}
)


def selector_walk(
    edges: torch.Tensor,
    candidate_ids: torch.Tensor,
) -> torch.Tensor:
    """Greedy sequential walk over selector edges, one candidate per step.

    Follows upstream's ``_selector_walk_kernel``. Step 0 reads predecessor
    row 0 (every row holds the anchor score); step ``s > 0`` reads the row of
    the candidate chosen at ``s - 1``.

    Args:
        edges: FP32 ``[R, N, top_k, top_k]`` transition scores.
        candidate_ids: ``[R, N, top_k]`` candidate token IDs.

    Returns:
        Draft token IDs ``[R, N]`` in ``candidate_ids.dtype``.
    """
    num_reqs, num_steps, top_k = candidate_ids.shape
    assert edges.shape == (num_reqs, num_steps, top_k, top_k), edges.shape
    # Mirrors upstream's FP32 load in _selector_walk_kernel.
    edges = edges.float()
    previous = torch.zeros(num_reqs, 1, 1, dtype=torch.long, device=edges.device)
    tokens = []
    for step in range(num_steps):
        row = edges[:, step].gather(1, previous.expand(-1, 1, top_k)).squeeze(1)
        index = row.argmax(dim=-1, keepdim=True)
        tokens.append(candidate_ids[:, step].gather(1, index))
        previous = index[:, :, None]
    return torch.cat(tokens, dim=1)


def selector_bellman_walk(
    edges: torch.Tensor,
    candidate_ids: torch.Tensor,
) -> torch.Tensor:
    """Exact Bellman DP walk maximizing expected accepted draft length E[tau].

    Unlike ``selector_walk`` (greedy left-to-right) or Viterbi (which maximizes
    full-block joint probability and can sacrifice early-slot accuracy), this
    backward recursion directly maximizes expected prefix acceptance length:
    ``V[s, k] = 1 + max_{k'} P(x_{s+1} = k' | x_s = k) * V[s+1, k']``,
    where transition probabilities ``P`` are row-wise softmax over ``edges``.

    Reduces identically to ``selector_walk`` when ``num_steps == 1`` or when
    transitions are independent of the predecessor candidate. Fully static-shape
    and ``torch.compile(fullgraph=True)``-safe with zero host synchronization.

    Args:
        edges: FP32 ``[R, N, top_k, top_k]`` transition scores.
        candidate_ids: ``[R, N, top_k]`` candidate token IDs.

    Returns:
        Draft token IDs ``[R, N]`` in ``candidate_ids.dtype``.
    """
    num_reqs, num_steps, top_k = candidate_ids.shape
    assert edges.shape == (num_reqs, num_steps, top_k, top_k), edges.shape
    probs = torch.softmax(edges.float(), dim=-1)
    value = torch.ones((num_reqs, top_k), dtype=torch.float32, device=edges.device)
    next_indices: list[torch.Tensor] = []
    for step in range(num_steps - 1, 0, -1):
        expected_future, best_next = (probs[:, step] * value.unsqueeze(1)).max(dim=-1)
        value = 1.0 + expected_future
        next_indices.append(best_next)
    next_indices.reverse()
    # Step 0 reads predecessor row 0 (every row holds the anchor score).
    index = (probs[:, 0, 0] * value).argmax(dim=-1, keepdim=True)
    tokens = [candidate_ids[:, 0].gather(1, index)]
    for step in range(num_steps - 1):
        index = next_indices[step].gather(1, index)
        tokens.append(candidate_ids[:, step + 1].gather(1, index))
    return torch.cat(tokens, dim=1)


_VALID_WALK_MODES = frozenset({"greedy", "bellman"})


class DFlash2Proposer(DFlashProposer):
    """``DFlashProposer`` whose draft step ends in the candidate selector."""

    def __init__(
        self,
        runner,
        vllm_config: VllmConfig,
        *,
        walk_mode: Literal["greedy", "bellman"] = "greedy",
    ) -> None:
        if walk_mode not in _VALID_WALK_MODES:
            raise ValueError(
                f"Unsupported walk_mode {walk_mode!r}; expected one of "
                f"{sorted(_VALID_WALK_MODES)}."
            )
        self._walk_mode: Literal["greedy", "bellman"] = walk_mode
        super().__init__(runner, vllm_config)
        spec = self.speculative_config
        if spec.draft_sample_method != "greedy":
            # TODO(#3602): support probabilistic DFlash2 drafting.
            raise NotImplementedError(
                "DFlash2 on TPU only supports greedy drafting "
                f"(draft_sample_method='greedy'), got {spec.draft_sample_method!r}; "
                "set draft_sample_method='greedy'."
            )
        if spec.enable_adaptive_verification:
            # TODO(#3602): support adaptive verification for DFlash2.
            raise NotImplementedError(
                "DFlash2 on TPU does not support enable_adaptive_verification=True; "
                "disable enable_adaptive_verification."
            )

    def load_model(self, target_model) -> None:
        super().load_model(target_model)
        assert self.draft_model is not None
        if not hasattr(self.draft_model, "compute_candidates"):
            raise RuntimeError(
                "DFlash2 draft model lacks compute_candidates(); expected a "
                "DFlash2-family drafter."
            )
        if not (
            hasattr(self.draft_model, "model")
            and hasattr(self.draft_model.model, "candidate_selector")
            and hasattr(self.draft_model.model.candidate_selector, "top_k")
        ):
            raise RuntimeError(
                "DFlash2 draft model lacks model.candidate_selector.top_k; "
                "expected a DFlash2-family drafter."
            )

    def draft_step_hbm_bytes(self) -> int:
        """Peak transient HBM of one draft step at the largest draft bucket.

        ``profile_run`` runs only a target forward, so the KV-cache budget must
        leave this free before draft warmup runs.
        """
        assert self.draft_model is not None
        tokens = max(self.draft_forward_buckets())
        drafts = (
            tokens // self.block_size
        ) * self.speculative_config.num_speculative_tokens
        selector = self.draft_model.model.candidate_selector
        top_k = int(selector.top_k)
        rank = int(selector.predecessor_codebook.shape[1])
        vocab = self.draft_model.lm_head.num_embeddings_per_partition
        draft_tp = (
            1
            if self._draft_replicated
            else self.vllm_config.parallel_config.tensor_parallel_size
        )
        intermediate = (
            self.speculative_config.draft_model_config.hf_config.intermediate_size
            // draft_tp
        )
        model_dtype = self.vllm_config.model_config.dtype
        act_bytes = (
            model_dtype.itemsize
            if isinstance(model_dtype, torch.dtype)
            else torch.bfloat16.itemsize
        )
        fp32_bytes = torch.float32.itemsize
        return (
            drafts * vocab * act_bytes  # candidate-head logits
            + tokens * 2 * intermediate * act_bytes  # MLP gate_up activations
            + drafts * top_k * top_k * fp32_bytes  # FP32 selector edge scores
            + 2 * drafts * top_k * rank * fp32_bytes  # FP32 codebook gathers
        )

    @tpu_compile
    def _dflash_forward_and_sample(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.draft_model is not None
        hidden = self.draft_model.model(input_ids=input_ids, positions=positions)
        padded_num_reqs = hidden.shape[0] // block_size
        num_block_tokens = padded_num_reqs * block_size
        blocks = hidden[:num_block_tokens].view(padded_num_reqs, block_size, -1)
        # Mask slots (block offsets 1..N) predict drafts; slot 0 is the anchor.
        mask_hidden = blocks[:, 1:]
        candidate_ids, unary_logits = self.draft_model.compute_candidates(
            mask_hidden.flatten(0, 1)
        )
        candidate_ids = candidate_ids.view(padded_num_reqs, block_size - 1, -1)
        unary_logits = unary_logits.view_as(candidate_ids)
        anchor_ids = input_ids[:num_block_tokens].view(padded_num_reqs, block_size)[
            :, 0
        ]
        edges = self.draft_model.model.candidate_selector(
            candidate_ids, unary_logits, mask_hidden, anchor_ids
        )
        walk_fn = (
            selector_bellman_walk if self._walk_mode == "bellman" else selector_walk
        )
        draft_ids = walk_fn(edges, candidate_ids)
        return draft_ids, hidden
