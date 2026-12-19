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
"""DSpark speculative decoding for TPU.

DSpark is semi-autoregressive parallel drafting: one DFlash-style parallel
block forward (anchor + noise tokens, non-causal within the block, context
KV precomputed from the target's aux hidden states), followed by a
lightweight sequential Markov head that biases each position's draft logits
on the previously sampled token. Upstream implements DSparkSpeculator as a
small DFlashSpeculator subclass; this proposer mirrors that on top of the
TPU DFlashProposer.

Dense-checkpoint layout (``sample_from_anchor`` absent or true, as in
upstream DSparkSpeculator): the query block is K tokens — the anchor is the
FIRST prediction position and every slot predicts the NEXT token — versus
DFlash's 1 + K (anchor is bonus only). Speculators-format checkpoints set
``sample_from_anchor=False`` and keep the DFlash layout.

PoC scope: greedy draft sampling only (argmax + d2t remap); probabilistic
Gumbel-coupled sampling is not implemented. Adaptive verification scores the
drafts with the checkpoint's confidence head (``adaptive_verification.py``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import torch
from vllm.config import VllmConfig

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.utils import DraftChunkInputs

logger = init_logger(__name__)


class DraftConfidences(NamedTuple):
    """One proposal's per-chunk ``[rows, K]`` acceptance confidences at the
    chunk's bucketed rows, and each chunk's ``(start_index, num_reqs)`` span
    of the input batch."""

    chunks: list[torch.Tensor]
    spans: list[tuple[int, int]]


class DraftMarkovArgmax:
    """Mixin for a draft model that supplies its own greedy Markov argmax,
    e.g. a drafter with a vocab-sharded head that takes the argmax on
    each shard instead of all-gathering the full-vocab draft logits.

    ``DSparkProposer.load_model`` calls ``enable_markov_argmax()`` once the
    draft is loaded. When it returns True, the compiled draft step takes the
    block's logits from ``markov_logits()`` and each slot's draft-vocab ids
    from ``markov_argmax()``. Overrides must give the same ids as the
    defaults below, which are the proposer's own path. Draft models without
    the mixin, or whose ``enable_markov_argmax()`` returns False, keep that
    path. Off by default. Once ``enable_markov_argmax()`` returned True and
    ``enable_markov_chain()`` returns True, an opted-in draft supplies the
    whole greedy chain in one call (``markov_chain()``).

    Independently of the Markov argmax, any draft with the mixin may supply
    the block's input embeddings (``block_input_embeds()``, default None).
    """

    # Provided by the draft model this mixes into.
    compute_draft_logits: Callable[[torch.Tensor], torch.Tensor]
    markov_bias: Callable[[torch.Tensor], torch.Tensor]

    def enable_markov_argmax(self) -> bool:
        """Whether the draft step uses markov_logits()/markov_argmax()."""
        return False

    def markov_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Draft logits for every slot, as markov_argmax() takes them."""
        return self.compute_draft_logits(hidden_states)

    def markov_argmax(
        self, logits: torch.Tensor, markov_embed: torch.Tensor
    ) -> torch.Tensor:
        """One slot's draft-vocab ids: argmax of logits plus Markov bias."""
        return (logits + self.markov_bias(markov_embed)).argmax(dim=-1)

    def enable_markov_chain(self, k: int) -> bool:
        """Called by load_model after enable_markov_argmax() returned True,
        unless the confidence head is on (its step loop scores every slot):
        whether the draft step offers each block's whole k-step greedy chain
        to markov_chain() first."""
        return False

    def markov_chain(
        self, hidden_states: torch.Tensor, prev: torch.Tensor
    ) -> torch.Tensor | None:
        """``[rows, k]`` target-vocab drafts of the whole greedy chain from the
        sampled slots' ``[rows, k, hidden]`` states and each row's anchor id,
        equal to k steps of markov_argmax(); None keeps the step loop. Decided
        at trace time (shapes, dtypes) only."""
        return None

    def block_input_embeds(
        self, input_ids: torch.Tensor, block_size: int, mask_token_id: int
    ) -> torch.Tensor | None:
        """The backbone's input embeddings of the draft block layout
        (``[anchor, MASK x (block_size - 1)]`` per request), equal to
        ``embed_input_ids(input_ids)``; None lets the backbone embed. Asked
        whether or not enable_markov_argmax() returned True."""
        return None


class DSparkProposer(DFlashProposer):
    def __init__(self, runner, vllm_config: VllmConfig):
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        hf_config = speculative_config.draft_model_config.hf_config
        hf_dict = hf_config.to_dict() if hasattr(hf_config, "to_dict") else {}

        super().__init__(runner, vllm_config)

        # Same key/default as upstream DSparkSpeculator: dense checkpoints
        # omit it (-> True); the speculators converter writes it explicitly.
        self.sample_from_anchor = bool(hf_dict.get("sample_from_anchor", True))
        K = self.speculative_config.num_speculative_tokens
        # vLLM 0.29 drafting options this proposer does not implement yet. They
        # are ignored, not rejected: drafting stays greedy over a fixed block.
        spec = self.speculative_config
        if spec.draft_sample_method != "greedy" or spec.dspark_draft_topk is not None:
            logger.warning(
                "DSpark on TPU does not support draft_sample_method=%r, "
                "dspark_draft_topk=%s; ignoring them and using greedy drafting "
                "of a fixed block.",
                spec.draft_sample_method,
                spec.dspark_draft_topk,
            )
        # Whether the compiled draft step scores its drafts; it traces against
        # this. Set by load_model once the checkpoint's heads are known.
        self.use_confidence_head = False
        self._draft_confidences: DraftConfidences | None = None
        # Whether the draft model supplies the greedy Markov argmax
        # (DraftMarkovArgmax); set by load_model. The compiled draft step
        # traces on it.
        self._draft_markov_argmax = False
        # Whether the draft model also offers the whole greedy chain
        # (DraftMarkovArgmax.markov_chain); set by load_model, traced on.
        self._draft_markov_chain = False
        # The query block follows K, not the block length the checkpoint was
        # trained at; upstream vLLM likewise only enforces K == block for
        # Qwen3-Omni DSpark. The checkpoint's block is a query-block length in
        # both layouts (K for dense, 1 + K for speculators-format), so compare
        # it to block_size rather than K. In-block attention is non-causal, so
        # a mismatch shifts every slot's hidden state, not just the slots past
        # the trained length: outputs stay exact (the target verifies), but
        # acceptance can drop at every position.
        trained_block = hf_dict.get("dspark_block_size") or hf_dict.get("block_size")
        if trained_block is not None and int(trained_block) != self.block_size:
            logger.warning(
                "DSpark: num_speculative_tokens=%d gives a %d-token query "
                "block, but the checkpoint was trained with block size %s; "
                "every draft slot is out of the training distribution, so "
                "check the acceptance rate.",
                K,
                self.block_size,
                trained_block,
            )
        logger.info("DSpark: sample_from_anchor=%s, K=%d.", self.sample_from_anchor, K)

    # A reduced-vocab DSpark checkpoint carries its own lm_head
    # ([draft_vocab, hidden] plus a d2t remap) and possibly its own
    # embed_tokens; force-sharing the target's would clobber them. Honor the
    # has_own_embed_tokens / has_own_lm_head flags the loader sets (upstream
    # load_dspark_model does the same via _should_share).
    _force_share_target_embeddings = False

    def _query_block_size(self, K: int) -> int:
        # Dense layout: K query tokens (anchor + K-1 noise), every slot
        # predicts the next token. Speculators-format checkpoints keep the
        # DFlash 1 + K layout.
        return K if self.sample_from_anchor else K + 1

    def load_model(self, target_model) -> None:
        super().load_model(target_model)
        for attr in (
            "compute_draft_logits",
            "markov_embed",
            "markov_bias",
            "map_draft_to_target",
            "has_own_lm_head",
            "has_own_embed_tokens",
        ):
            if not hasattr(self.draft_model, attr):
                raise RuntimeError(
                    f"DSpark draft model lacks {attr}(); expected a "
                    "Qwen3DSpark/Gemma4DSpark-family model."
                )
        if self.speculative_config.enable_adaptive_verification:
            assert self.draft_model is not None
            # Every DSpark backbone declares confidence_head, None when the
            # checkpoint has none; upstream DSparkSpeculator reads it alike.
            self.use_confidence_head = (
                self.draft_model.model.confidence_head is not None
            )
            if not self.use_confidence_head:
                # TODO: estimate confidences from the draft logits, as
                # upstream's OnlineAcceptanceEstimator does without a head.
                logger.warning(
                    "Adaptive verification needs the DSpark checkpoint's "
                    "confidence head, which %s does not provide; verifying "
                    "every draft.",
                    type(self.draft_model).__name__,
                )
        draft = self.draft_model
        self._draft_markov_argmax = (
            isinstance(draft, DraftMarkovArgmax) and draft.enable_markov_argmax()
        )
        if self._draft_markov_argmax:
            logger.info(
                "Greedy Markov argmax supplied by the draft model %s.",
                type(draft).__name__,
            )
        # The confidence head keeps the step loop, which scores every slot,
        # so the chain is not armed (a provider may arm a kernel here).
        self._draft_markov_chain = (
            self._draft_markov_argmax
            and not self.use_confidence_head
            and isinstance(draft, DraftMarkovArgmax)
            and bool(
                draft.enable_markov_chain(
                    self.block_size - (0 if self.sample_from_anchor else 1)
                )
            )
        )

    def _observe_draft_aux(
        self, aux: torch.Tensor, chunk_index: int, chunk: DraftChunkInputs
    ) -> None:
        if not self.use_confidence_head:
            return
        if chunk_index == 0:
            self._draft_confidences = DraftConfidences([], [])
        confidences = self._draft_confidences
        assert confidences is not None
        confidences.chunks.append(aux)
        confidences.spans.append((chunk.start_index, chunk.num_reqs))

    def take_draft_confidences(self) -> DraftConfidences | None:
        """The last proposal's confidences; None once taken."""
        confidences, self._draft_confidences = self._draft_confidences, None
        return confidences

    @tpu_compile
    def _dflash_forward_and_sample(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Backbone forward + sequential greedy Markov sampling, in-graph.

        Dense layout: every query slot predicts the token at its position + 1,
        so all block_size slots are sampled (DFlash samples only the mask
        slots). Bonus-anchor layout: the anchor is a pure bonus token, so only
        the K mask slots (1..block_size-1) are sampled. Either way the Markov
        chain seeds from the anchor input id and runs a static K-iteration
        loop: embedding gather + rank-r bias + argmax.

        With ``use_confidence_head`` the second output is each sampled slot's
        acceptance confidence ``[padded_num_reqs, K]`` instead of the hidden
        states. A slot's confidence reads its hidden state and the previous
        token, never the token it drafts.
        """
        assert self.draft_model is not None
        draft_argmax = self._draft_markov_argmax
        input_embeds = (
            self.draft_model.block_input_embeds(
                input_ids, block_size, self.mask_token_id
            )
            if isinstance(self.draft_model, DraftMarkovArgmax)
            else None
        )
        if input_embeds is None:
            hidden = self.draft_model.model(
                input_ids=input_ids,
                positions=positions,
            )
        else:
            # Positional: the backbones name this argument differently
            # (input_embeds vs inputs_embeds).
            hidden = self.draft_model.model(input_ids, positions, input_embeds)

        padded_num_reqs = hidden.shape[0] // block_size
        valid_hidden = hidden[: padded_num_reqs * block_size]
        sample_start = 0 if self.sample_from_anchor else 1

        ids_3d = input_ids[: padded_num_reqs * block_size].view(
            padded_num_reqs, block_size
        )
        prev = ids_3d[:, 0]
        if self._draft_markov_chain:
            chain = self.draft_model.markov_chain(
                valid_hidden.view(padded_num_reqs, block_size, -1)[:, sample_start:],
                prev,
            )
            if chain is not None:
                return chain, hidden

        # Draft-vocab logits for every slot; the Markov bias is added in
        # draft space and ids are remapped to target vocab after argmax.
        # block_logits is [slot, request, vocab] over the sampled slots with
        # the draft's argmax, else [request, slot, vocab] over all slots.
        if draft_argmax:
            # The draft's logits of the sampled slots, slot-major ([slot,
            # request] rows) so each step reads one contiguous block.
            slot_hidden = (
                valid_hidden.view(padded_num_reqs, block_size, -1)[:, sample_start:]
                .transpose(0, 1)
                .reshape((block_size - sample_start) * padded_num_reqs, -1)
            )
            logits = self.draft_model.markov_logits(slot_hidden)
            block_logits = logits.view(block_size - sample_start, padded_num_reqs, -1)
        else:
            logits = self.draft_model.compute_draft_logits(valid_hidden)
            block_logits = logits.view(padded_num_reqs, block_size, logits.shape[-1])

        draft_tokens = []
        markov_embeds = []
        for i in range(sample_start, block_size):
            markov_embed = self.draft_model.markov_embed(prev)
            if draft_argmax:
                draft_ids = self.draft_model.markov_argmax(
                    block_logits[i - sample_start], markov_embed
                )
            else:
                bias = self.draft_model.markov_bias(markov_embed)
                draft_ids = (block_logits[:, i] + bias).argmax(dim=-1)
            step = self.draft_model.map_draft_to_target(draft_ids)
            draft_tokens.append(step)
            markov_embeds.append(markov_embed)
            prev = step
        draft_tokens_chunk = torch.stack(draft_tokens, dim=1)

        if not self.use_confidence_head:
            return draft_tokens_chunk, hidden
        sampled_hidden = valid_hidden.view(padded_num_reqs, block_size, -1)[
            :, sample_start:
        ]
        confidence = self.draft_model.compute_confidence(
            sampled_hidden.flatten(0, 1),
            torch.stack(markov_embeds, dim=1).flatten(0, 1),
        )
        return draft_tokens_chunk, confidence.view(padded_num_reqs, -1)
