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
from typing import Any, NamedTuple

import torch
from vllm.config import VllmConfig

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import SAMPLING_EPS
from vllm_torchtpu.layers.core.attention_metadata import stage_h2d_upload
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.spec_decode import dflash2_architectures
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.utils import DraftChunkInputs, sample_draft_tokens

logger = init_logger(__name__)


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


class DraftProposal(NamedTuple):
    """Per-chunk proposal ``(candidate_ids, q)`` (int32 and FP32
    ``[R, N, top_k]``) and each chunk's ``(start_index, num_reqs)`` span."""

    chunks: list[tuple[torch.Tensor, torch.Tensor]]
    spans: list[tuple[int, int]]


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
        self._draft_proposal: DraftProposal | None = None
        if self.probabilistic:
            draft_cfg = spec.draft_model_config
            raw_archs = draft_cfg.architectures if draft_cfg is not None else None
            archs = set(raw_archs or ())
            allowed = dflash2_architectures.PROBABILISTIC_DFLASH2_DRAFT_ARCHITECTURES
            if not (archs and archs <= allowed):
                supported = sorted(allowed) or "none yet"
                # TODO(#3602): opt drafter architectures in once verification
                # consumes q.
                raise NotImplementedError(
                    "Probabilistic DFlash2 drafting on TPU is only enabled for "
                    f"architectures {supported}, got {sorted(archs)}; "
                    "set draft_sample_method='greedy'."
                )
        if (
            self.probabilistic
            and self._draft_replicated
            and not self._draft_tp_matches_target
        ):
            # Each rank of a replicated drafter would keep its own q while the
            # runner pins draft tokens across TP ranks.
            logger.warning_once(
                "DFlash2: probabilistic drafting requires a sharded drafter "
                "(draft_tensor_parallel_size=%s < tensor_parallel_size=%s); "
                "falling back to greedy drafting.",
                spec.draft_tensor_parallel_size,
                vllm_config.parallel_config.tensor_parallel_size,
            )
            self.probabilistic = False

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

    def _draft_forward(
        self,
        forward_context: Callable[[], contextlib.AbstractContextManager[None]],
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        chunk: DraftChunkInputs | None,
        warmup: bool = False,
    ) -> tuple[torch.Tensor, Any]:
        if not self.probabilistic or (chunk is None and not warmup):
            return super()._draft_forward(
                forward_context, input_ids, positions, chunk, warmup=warmup
            )
        if chunk is not None and self.runner.input_batch.all_greedy:
            return super()._draft_forward(
                forward_context, input_ids, positions, chunk, warmup=warmup
            )

        assert self.draft_model is not None
        block_size = self.block_size
        padded_num_reqs = input_ids.shape[0] // block_size
        num_steps = block_size - 1
        top_k = int(self.draft_model.model.candidate_selector.top_k)
        shape = (padded_num_reqs, num_steps, top_k)

        if chunk is None:
            # Warmup compiles both programs on zero inputs without advancing
            # the sampling generator.
            temperatures = torch.zeros(
                padded_num_reqs, dtype=torch.float32, device=self.runner.device
            )
            uniform = torch.zeros(shape, dtype=torch.float32, device=self.runner.device)
            with forward_context():
                self._dflash_forward_and_sample(input_ids, positions, block_size)
                return self._dflash_forward_and_sample_probabilistic(
                    input_ids, positions, block_size, temperatures, uniform
                )

        temps_cpu = torch.zeros(padded_num_reqs, dtype=torch.float32)
        live = self.runner.input_batch.temperature_cpu_tensor[
            chunk.start_index : chunk.start_index + chunk.num_reqs
        ].to(torch.float32)
        temps_cpu[: chunk.num_reqs] = torch.where(live > SAMPLING_EPS, live, 0.0)
        temperatures = stage_h2d_upload(self.runner, temps_cpu)
        uniform = torch.rand(
            shape,
            dtype=torch.float32,
            device=self.runner.device,
            generator=self.runner._get_sampling_generator(),
        )
        with forward_context():
            return self._dflash_forward_and_sample_probabilistic(
                input_ids, positions, block_size, temperatures, uniform
            )

    def _observe_draft_aux(
        self,
        aux: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        chunk_index: int,
        chunk: DraftChunkInputs,
    ) -> None:
        if chunk_index == 0:
            self._draft_proposal = None
        if not self.probabilistic or not isinstance(aux, tuple):
            return
        if self._draft_proposal is None:
            self._draft_proposal = DraftProposal([], [])
        self._draft_proposal.chunks.append(aux)
        self._draft_proposal.spans.append((chunk.start_index, chunk.num_reqs))

    def take_draft_proposal(self) -> DraftProposal | None:
        """The last proposal (probabilistic mode); None once taken."""
        proposal, self._draft_proposal = self._draft_proposal, None
        return proposal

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
