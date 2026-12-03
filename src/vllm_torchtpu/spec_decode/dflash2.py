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

import torch
from vllm.config import VllmConfig

from vllm_torchtpu.compilation.helper_cache import helper_compile
from vllm_torchtpu.spec_decode.dflash import DFlashProposer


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


class DFlash2Proposer(DFlashProposer):
    """``DFlashProposer`` whose draft step ends in the candidate selector."""

    def __init__(self, runner, vllm_config: VllmConfig) -> None:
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
        for attr in ("compute_candidates", "candidate_head_hbm_bytes"):
            if not hasattr(self.draft_model, attr):
                raise RuntimeError(
                    f"DFlash2 draft model lacks {attr}(); expected a "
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
        leave this free before draft warmup runs. The drafter's
        ``candidate_head_hbm_bytes(drafts, head_bytes)`` must cover the
        candidate-head logits plus any top-k sort workspace.
        """
        assert self.draft_model is not None
        tokens = max(self.draft_forward_buckets())
        drafts = (
            tokens // self.block_size
        ) * self.speculative_config.num_speculative_tokens
        selector = self.draft_model.model.candidate_selector
        top_k = int(selector.top_k)
        rank = int(selector.predecessor_codebook.shape[1])
        draft_tp = (
            1
            if self._draft_replicated
            else self.vllm_config.parallel_config.tensor_parallel_size
        )
        intermediate = (
            self.speculative_config.draft_model_config.hf_config.intermediate_size
            // draft_tp
        )
        model_config = self.vllm_config.model_config
        act_bytes = (
            model_config.dtype.itemsize
            if isinstance(model_config.dtype, torch.dtype)
            else torch.bfloat16.itemsize
        )
        head_dtype = model_config.head_dtype
        head_bytes = (
            head_dtype.itemsize if isinstance(head_dtype, torch.dtype) else act_bytes
        )
        candidate_head_bytes = self.draft_model.candidate_head_hbm_bytes(
            drafts, head_bytes
        )
        fp32_bytes = torch.float32.itemsize
        return (
            candidate_head_bytes  # candidate-head logits and top-k workspace
            + tokens * 2 * intermediate * act_bytes  # MLP gate_up activations
            + drafts * top_k * top_k * fp32_bytes  # FP32 selector edge scores
            + 2 * drafts * top_k * rank * fp32_bytes  # FP32 codebook gathers
        )

    @helper_compile("dflash2_forward_and_sample")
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
        draft_ids = selector_walk(edges, candidate_ids)
        return draft_ids, hidden
