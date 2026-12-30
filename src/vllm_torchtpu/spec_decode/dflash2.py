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
"""Model-agnostic DFlash2 proposer for TPU.

Follows upstream's ``DFlash2Speculator`` draft step
(``vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py``):
run the drafter backbone, compute top-k candidates per mask slot, score
transition edges with the candidate selector, and walk one candidate per
slot (greedily or sampled at each request's temperature, returning ``q``).
Everything else (context K/V, input layout, buckets, precompile, DP lockstep,
async) is inherited from ``DFlashProposer``.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from vllm.config import VllmConfig

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import SparseDraftProbs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.draft_probs_store import DraftProbsStore
from vllm_torchtpu.spec_decode.utils import DraftChunkInputs, sample_draft_tokens

logger = init_logger(__name__)

# TODO(#3602): remove this temporary gate after end-to-end verification lands
# in the follow-up PR.
_PROBABILISTIC_ENABLED = False


def selector_walk(
    edges: torch.Tensor,
    candidate_ids: torch.Tensor,
    temperatures: torch.Tensor | None = None,
    uniform: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Sequential walk over selector edges, one candidate per step.

    Follows upstream's ``_selector_walk_kernel``. Step 0 reads predecessor
    row 0 (every row holds the anchor score); step ``s > 0`` reads the row of
    the candidate chosen at ``s - 1``. With ``temperatures`` and ``uniform``,
    each ``T > 0`` row is sampled via Gumbel-max and returns ``q``
    (``softmax(row / T)``, scaling ``T = 0`` rows by 1 since greedy rows
    verify by argmax); otherwise the walk is greedy and returns ``q = None``.

    Args:
        edges: FP32 ``[R, N, top_k, top_k]`` transition scores.
        candidate_ids: ``[R, N, top_k]`` candidate token IDs.
        temperatures: Optional FP32 ``[R]`` per-request temperatures.
        uniform: Optional FP32 ``[R, N, top_k]`` Uniform(0, 1) draws.

    Returns:
        ``(draft_ids, q)`` where ``draft_ids`` is ``[R, N]`` in
        ``candidate_ids.dtype`` and ``q`` is FP32 ``[R, N, top_k]`` or None.
    """
    if (temperatures is None) != (uniform is None):
        raise ValueError(
            "selector_walk requires both temperatures and uniform, or neither"
        )
    num_reqs, num_steps, top_k = candidate_ids.shape
    assert edges.shape == (num_reqs, num_steps, top_k, top_k), edges.shape
    if temperatures is not None:
        assert uniform is not None
        assert temperatures.shape == (num_reqs,), temperatures.shape
        assert uniform.shape == (num_reqs, num_steps, top_k), uniform.shape
    # Mirrors upstream's FP32 load in _selector_walk_kernel.
    edges = edges.float()
    previous = torch.zeros(num_reqs, 1, 1, dtype=torch.long, device=edges.device)
    tokens = []
    probs: list[torch.Tensor] = []
    for step in range(num_steps):
        row = edges[:, step].gather(1, previous.expand(-1, 1, top_k)).squeeze(1)
        if temperatures is None:
            index = row.argmax(dim=-1, keepdim=True)
        else:
            assert uniform is not None
            idx, step_q = sample_draft_tokens(row, temperatures, uniform[:, step])
            index = idx.unsqueeze(-1)
            probs.append(step_q)
        tokens.append(candidate_ids[:, step].gather(1, index))
        previous = index[:, :, None]
    q = torch.stack(probs, dim=1) if temperatures is not None else None
    return torch.cat(tokens, dim=1), q


class DFlash2Proposer(DFlashProposer):
    """``DFlashProposer`` whose draft step ends in the candidate selector."""

    def __init__(self, runner, vllm_config: VllmConfig) -> None:
        super().__init__(runner, vllm_config)
        spec = self.speculative_config
        if spec.enable_adaptive_verification:
            # TODO(#3602): support adaptive verification for DFlash2.
            raise NotImplementedError(
                "DFlash2 on TPU does not support enable_adaptive_verification=True; "
                "disable enable_adaptive_verification."
            )
        self.probabilistic = spec.draft_sample_method == "probabilistic"
        self._zero_sampling_cache: dict[
            tuple[int, tuple[int, ...]], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        if self.probabilistic and not _PROBABILISTIC_ENABLED:
            # TODO(#3602): lift after end-to-end verification lands.
            raise NotImplementedError(
                "Probabilistic DFlash2 drafting on TPU is not yet enabled "
                "pending end-to-end verification; set draft_sample_method='greedy'."
            )
        if self.probabilistic:
            self._fallback_to_greedy_if_replicated("DFlash2")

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
        if self.probabilistic and self._dp_lockstep_sharded():
            # Keep greedy until EP-DP lockstep is verified end-to-end with q.
            logger.warning_once(
                "DFlash2: probabilistic drafting is unsupported under EP-DP "
                "lockstep; falling back to greedy drafting."
            )
            self.probabilistic = False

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
        probabilistic_bytes = (
            2 * drafts * top_k * fp32_bytes if self.probabilistic else 0
        )
        return (
            candidate_head_bytes  # candidate-head logits and top-k workspace
            + tokens * 2 * intermediate * act_bytes  # MLP gate_up activations
            + drafts * top_k * top_k * fp32_bytes  # FP32 selector edge scores
            + 2 * drafts * top_k * rank * fp32_bytes  # FP32 codebook gathers
            + probabilistic_bytes  # uniform draws and FP32 q
        )

    def _zero_sampling_inputs(
        self, rows: int, noise_shape: tuple[int, ...]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (rows, noise_shape)
        cached = self._zero_sampling_cache.get(key)
        if cached is None:
            cached = (
                torch.zeros(rows, dtype=torch.float32, device=self.runner.device),
                torch.zeros(
                    noise_shape, dtype=torch.float32, device=self.runner.device
                ),
            )
            self._zero_sampling_cache[key] = cached
        return cached

    def _probs_store(self) -> DraftProbsStore:
        """Sparse `(candidate_ids, q)` buffer store, created lazily."""
        if self._draft_probs_store is None:
            assert self.draft_model is not None
            K = self.speculative_config.num_speculative_tokens
            top_k = int(self.draft_model.model.candidate_selector.top_k)
            self._draft_probs_store = DraftProbsStore(
                runner=self.runner,
                num_steps=K,
                max_rows=self._max_draft_rows(),
                specs=(((top_k,), torch.int32), ((top_k,), torch.float32)),
            )
        return self._draft_probs_store

    def probabilistic_hbm_reserve_bytes(self) -> int:
        """HBM held for the sparse `(candidate_ids, q)` store and the verify
        chunk's gathered `SparseDraftProbs` (0 when greedy)."""
        if not self.probabilistic:
            return 0
        assert self.draft_model is not None
        K = self.speculative_config.num_speculative_tokens
        top_k = int(self.draft_model.model.candidate_selector.top_k)
        entry_bytes = torch.int32.itemsize + torch.float32.itemsize
        store = self._probs_store()
        return (
            store.buffer_rows * K * top_k * entry_bytes
            + self.runner._max_spec_verify_len() * top_k * entry_bytes
        )

    def gather_draft_probs(
        self,
        req_ids: list[str],
        draft_lengths_cpu: np.ndarray,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
    ) -> SparseDraftProbs | None:
        """Sparse q for one verify chunk, `[padded_logits_length, top_k]` in
        draft-token order; None when any request with drafts lacks a row or
        has a draft length above `num_speculative_tokens`."""
        if self._draft_probs_store is None:
            return None
        gathered = self._draft_probs_store.gather(
            req_ids, draft_lengths_cpu, segment_ids, group_indices
        )
        return None if gathered is None else SparseDraftProbs(*gathered)

    def warmup_draft_probs(
        self, segment_ids: torch.Tensor, group_indices: torch.Tensor
    ) -> SparseDraftProbs:
        """Gather row 0 as `SparseDraftProbs` to compile the verify gather."""
        return SparseDraftProbs(*self._probs_store().warmup(segment_ids, group_indices))

    def _draft_forward(
        self,
        forward_context: Callable[[], contextlib.AbstractContextManager[None]],
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        chunk: DraftChunkInputs | None,
        warmup: bool = False,
    ) -> tuple[torch.Tensor, Any]:
        if not self.probabilistic:
            return super()._draft_forward(
                forward_context, input_ids, positions, chunk, warmup=warmup
            )

        assert self.draft_model is not None
        block_size = self.block_size
        padded_num_reqs = input_ids.shape[0] // block_size
        num_steps = block_size - 1
        top_k = int(self.draft_model.model.candidate_selector.top_k)
        shape = (padded_num_reqs, num_steps, top_k)

        over_cap = padded_num_reqs > self._max_draft_rows()
        record_live = False
        if chunk is not None and not self.runner.input_batch.all_greedy:
            if over_cap:
                self._log_greedy_fallback_once("DFlash2")
                temperatures, uniform = self._zero_sampling_inputs(
                    padded_num_reqs, shape
                )
            else:
                temperatures, uniform = self._make_draft_sampling_inputs(
                    padded_num_reqs, chunk, shape
                )
                record_live = True
        else:
            # Reuse cached zeros so all-greedy, padding, and warmup forwards
            # share the single compiled program without host RNG or H2D cost.
            temperatures, uniform = self._zero_sampling_inputs(padded_num_reqs, shape)

        with forward_context():
            draft_ids, (cand_ids, q) = self._dflash_forward_and_sample_probabilistic(
                input_ids, positions, block_size, temperatures, uniform
            )
        if record_live:
            assert chunk is not None
            self._probs_store().record(
                chunk, self.runner.input_batch.req_ids, (cand_ids, q), label="DFlash2"
            )
        elif chunk is None and warmup and not over_cap:
            # Precompile forward: compile this bucket's buffer write.
            self._probs_store().write(0, (cand_ids, q))
        return draft_ids, (cand_ids, q)

    def _candidate_edges(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        return hidden, candidate_ids, edges

    @tpu_compile
    def _dflash_forward_and_sample(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden, candidate_ids, edges = self._candidate_edges(
            input_ids, positions, block_size
        )
        draft_ids, _ = selector_walk(edges, candidate_ids)
        return draft_ids, hidden

    @tpu_compile
    def _dflash_forward_and_sample_probabilistic(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
        temperatures: torch.Tensor,
        uniform: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        _, candidate_ids, edges = self._candidate_edges(
            input_ids, positions, block_size
        )
        draft_ids, q = selector_walk(edges, candidate_ids, temperatures, uniform)
        assert q is not None
        return draft_ids, (candidate_ids.to(torch.int32), q)
