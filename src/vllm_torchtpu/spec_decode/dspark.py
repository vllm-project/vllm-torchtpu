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

Drafting is greedy (argmax + d2t remap) by default. With
``draft_sample_method="probabilistic"`` each Markov step samples from the
temperature-scaled draft distribution q (Gumbel-max on in-graph counter
uniforms) and keeps q's logits, so the verifier can run the probabilistic
ratio test / block verification against it (`take_draft_probs`).
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import NamedTuple, Protocol, runtime_checkable

import torch
from vllm.config import VllmConfig

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.utils import DraftChunkInputs
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)


@runtime_checkable
class _VocabParallelQModel(Protocol):
    def vocab_parallel_q(self) -> bool: ...


class DraftConfidences(NamedTuple):
    """One proposal's per-chunk ``[rows, K]`` acceptance confidences at the
    chunk's bucketed rows, and each chunk's ``(start_index, num_reqs)`` span
    of the input batch."""

    chunks: list[torch.Tensor]
    spans: list[tuple[int, int]]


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
        # Probabilistic drafting (as upstream DSparkSpeculator): sample each
        # Markov step from q = softmax((logits + bias) / T) and keep q for the
        # verifier. Needs the gathered full-vocab logits (no shard argmax).
        self.probabilistic = spec.draft_sample_method == "probabilistic"
        self._draft_q: list[tuple[torch.Tensor, int, list[str]]] = []
        self._draft_rng_step = 0
        self._warmed_q_shapes: set[tuple[int, int, int]] = set()
        self._dummy_q_logits: torch.Tensor | None = None
        if (
            spec.draft_sample_method not in ("greedy", "probabilistic")
            or spec.enable_adaptive_verification
            or spec.dspark_draft_topk is not None
        ):
            logger.warning(
                "DSpark on TPU does not support draft_sample_method=%r, "
                "enable_adaptive_verification=%s, dspark_draft_topk=%s; "
                "ignoring them and using greedy drafting of a fixed block.",
                spec.draft_sample_method,
                spec.enable_adaptive_verification,
                spec.dspark_draft_topk,
            )
        # Whether the compiled draft step scores its drafts; it traces against
        # this, and nothing turns it on until a caller takes the confidences.
        self.use_confidence_head = False
        self._draft_confidences: DraftConfidences | None = None
        # Whether the greedy Markov loop argmaxes each rank's vocab shard
        # instead of the all-gathered full-vocab logits; set by load_model
        # when the draft model opts in. The compiled draft step traces on it.
        self._vocab_parallel_markov = False
        # Whether the vocab-parallel Markov chain runs as one fused kernel
        # (TPU_DSPARK_MARKOV_KERNEL); set by load_model, traced like the above.
        self._fused_markov = False
        # Probabilistic drafting on the vocab shards: whether q's shards are
        # kept for real verification (`load_model`).
        self._keep_q = False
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
        # Opt-in interface for drafts whose LM head is vocab-parallel: the
        # draft's enable_vocab_parallel_markov_argmax() prepares its shard of
        # the Markov head and returns whether the shard path applies; then the
        # draft step calls compute_draft_logits_shard() (no all-gather) and
        # markov_argmax_shard() (bias on the shard, argmax, exchange of one
        # (max, id) pair per rank and row). Greedy ids are identical to the
        # argmax of the gathered logits. Drafts without the method keep the
        # gathered path.
        enable = getattr(self.draft_model, "enable_vocab_parallel_markov_argmax", None)
        self._vocab_parallel_markov = (
            callable(enable) and not self._draft_replicated and bool(enable())
        )
        if self._vocab_parallel_markov:
            logger.info(
                "DSpark: greedy Markov drafting argmaxes the vocab-parallel "
                "logits per rank; full-vocab logits are not gathered."
            )
        # Opt-in on top of the shard path: the draft's enable_fused_markov(k)
        # arms one Pallas call for the whole K-step chain (collective over the
        # TP group, self-tested) and returns whether it armed; the draft step
        # then calls markov_draft_fused() instead of the K-step loop.
        enable_fused = getattr(self.draft_model, "enable_fused_markov", None)
        if (
            envs.TPU_DSPARK_MARKOV_KERNEL
            and self._vocab_parallel_markov
            and callable(enable_fused)
        ):
            k_steps = self.block_size - (0 if self.sample_from_anchor else 1)
            self._fused_markov = bool(enable_fused(k_steps))
            if self._fused_markov and os.environ.get("TPU_DSPARK_MARKOV_KERNEL_CHECK"):
                # Debug: run every draft step both ways and count differing
                # drafts (two compiled variants; host syncs every step).
                self._markov_check = [0, 0, 0]
                self._dflash_forward_and_sample = self._checked_draft_step
        if self.probabilistic:
            if getattr(self.draft_model, "draft_id_to_target_id", None) is not None:
                raise NotImplementedError(
                    "DSpark probabilistic drafting needs the draft vocab to be "
                    "the target vocab (no d2t remap)."
                )
            # q is read by real verification and by synthetic acceptance on
            # the full verify (TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY=0, whose
            # sampler recovers every row from max(0, p - q) as real serving
            # does); the synthetic one-row verify never reads it (a
            # full-verify fallback step finds no q and verifies the drafts as
            # one-hot, still exact). Without q the draws stay on the vocab
            # shards: per-rank Gumbel-max and one (max, id) pair per rank and
            # row, no full-vocab gather. With q they stay there only when the
            # draft opts in (`vocab_parallel_q()`, TPU_MINIMAX_M3_DSPARK_VP_Q): q stays
            # on the shards and the runner moves each verify row's shards to
            # the rank that verifies it (`take_draft_probs`, an all-to-all
            # under TPU_SPEC_VERIFY_ROW_SPLIT). Else they keep the gathered
            # logits. Same draws either way.
            needs_q = not (
                self.speculative_config.rejection_sample_method == "synthetic"
                and envs.TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY
            )
            vp_q = isinstance(self.draft_model, _VocabParallelQModel) and bool(
                self.draft_model.vocab_parallel_q()
            )
            self._vocab_parallel_markov = (
                self._vocab_parallel_markov
                and callable(getattr(self.draft_model, "markov_bias_shard", None))
                and (vp_q or not needs_q)
            )
            self._keep_q = self._vocab_parallel_markov and needs_q
            self._fused_markov = False
            logger.info(
                "DSpark: probabilistic drafting (Gumbel-max over %s).",
                (
                    "each rank's vocab shard; "
                    + ("q kept on the shards" if self._keep_q else "q not kept")
                )
                if self._vocab_parallel_markov
                else "the gathered full-vocab draft logits; q kept for the verifier",
            )

    def _fold_applies(self, chunk: DraftChunkInputs) -> bool:
        # The folded program traces the greedy step body only.
        return not self.probabilistic and super()._fold_applies(chunk)

    def _draft_sample_kwargs(
        self, chunk: DraftChunkInputs, padded_num_reqs: int
    ) -> dict[str, torch.Tensor]:
        """Probabilistic drafting: the rows' temperatures (verify semantics:
        0 = greedy) and this proposal's RNG counter."""
        if not self.probabilistic:
            return {}
        runner = self.runner
        device = runner.device
        temps, _, _ = runner._padded_sampling_params(
            chunk.start_index,
            chunk.start_index + chunk.num_reqs,
            padded_num_reqs,
            torch.float32,
            device,
        )
        self._draft_rng_step = (self._draft_rng_step + 1) & 0x3FFFFFFF
        counter = torch.tensor(self._draft_rng_step, dtype=torch.int32).to(device)
        return {"temps": temps.reshape(-1), "rng_counter": counter}

    def _dummy_draft_sample_kwargs(self, padded_num_reqs: int) -> dict[str, torch.Tensor]:
        if not self.probabilistic:
            return {}
        device = self.runner.device
        return {
            "temps": torch.ones(padded_num_reqs, dtype=torch.float32).to(device),
            "rng_counter": torch.tensor(1, dtype=torch.int32).to(device),
        }

    def _dummy_placeholder_q_logits(self) -> torch.Tensor | None:
        """Cached zero bf16 q logits sized to the smallest draft bucket
        (``reqs = 1``, always warmed by ``precompile_draft_probs``) for
        cold-start steps whose verified drafts are all ``-1`` placeholders
        (e.g., PD decode admission before the first proposal)."""
        if self.draft_model is None:
            return None
        block = self.block_size
        steps = block - (0 if self.sample_from_anchor else 1)
        q_rows = self._get_padded_len(block) // block * steps
        if q_rows <= 0:
            return None
        cols = (
            int(self.draft_model.lm_head.num_embeddings_per_partition)
            if self._vocab_parallel_markov
            else int(self.draft_model.lm_head.org_vocab_size)
        )
        cached = self._dummy_q_logits
        if cached is not None and tuple(cached.shape) == (q_rows, cols):
            return cached
        cached = torch.zeros((q_rows, cols), dtype=torch.bfloat16).to(
            self.runner.device
        )
        self._dummy_q_logits = cached
        return cached

    def take_draft_probs(
        self,
        req_ids: list[str],
        draft_lengths: list[int],
        num_rows: int,
        split_tp: int = 0,
        scheduled_spec_decode_tokens: Mapping[str, Sequence[int]] | None = None,
    ) -> torch.Tensor | None:
        """q for the draft rows the verifier sees, request-major
        (``draft_lengths`` per request in ``req_ids`` order, padded to
        ``num_rows``), from the last proposal. None when not probabilistic or
        a request with real (non-placeholder) drafts has no stored q; the
        verifier then treats the drafts as one-hot, which is still exact for
        the target distribution.

        Requests carrying only ``-1`` placeholder drafts (e.g., newly admitted
        PD decode requests) never read ``q`` in rejection sampling, so their
        rows alias row 0 to preserve every active request's ``q`` and keep the
        warmed verify program signature.

        With q on the vocab shards: ``split_tp`` > 0 (the verify rows are
        split over the TP ranks) returns this rank's row block ``[num_rows /
        split_tp, V]`` through one all-to-all; else the full rows through an
        all-gather of the selected shard rows."""
        if not self.probabilistic:
            return None
        if self._vocab_parallel_markov and not self._keep_q:
            return None
        if not self._draft_q:
            # Cold-start PD admission: no prior proposal exists yet, and every
            # verified request carries only -1 placeholder drafts. Run the
            # warmed q gather/a2a on a zero dummy tensor so verify keeps its
            # warmed draft_probs signature without recompiling.
            verified = [
                (rid, n) for rid, n in zip(req_ids, draft_lengths) if n > 0
            ]
            if not verified or sum(n for _, n in verified) > num_rows:
                return None
            if not all(
                _is_placeholder_draft(scheduled_spec_decode_tokens, rid, n)
                for rid, n in verified
            ):
                return None
            q_all = self._dummy_placeholder_q_logits()
            if q_all is None:
                return None
            index = torch.zeros(num_rows, dtype=torch.int32).to(q_all.device)
            if not self._vocab_parallel_markov:
                return _draft_probs_from_logits(q_all, index)
            vocab = int(self.draft_model.lm_head.org_vocab_size)
            if split_tp > 0:
                return _draft_probs_rows_a2a(q_all, index, split_tp, vocab)
            return _draft_probs_rows_gathered(q_all, index, vocab)
        # q chunks are [rows, steps, V]; a request maps to its chunk row only
        # when that row exists (a draft bucket can hold fewer rows than the
        # chunk's requests) and it verifies at most `steps` drafts.
        where: dict[str, int] = {}
        offset = 0
        steps = int(self._draft_q[0][0].shape[1])
        for q, _, chunk_req_ids in self._draft_q:
            for r, rid in enumerate(chunk_req_ids[: q.shape[0]]):
                where[rid] = offset + r
            offset += q.shape[0]
        idx = []
        for rid, n in zip(req_ids, draft_lengths):
            if n == 0:
                continue
            row = where.get(rid)
            if row is not None and n <= steps:
                idx.extend(row * steps + g for g in range(n))
            elif _is_placeholder_draft(scheduled_spec_decode_tokens, rid, n):
                idx.extend([0] * n)
            else:
                logger.warning_once(
                    "DSpark probabilistic: no draft q for a verified request; "
                    "verifying that step's drafts as one-hot."
                )
                return None
        if len(idx) > num_rows:
            return None
        idx.extend([0] * (num_rows - len(idx)))
        qs = [q for q, _, _ in self._draft_q]
        q_all = qs[0] if len(qs) == 1 else torch.cat(qs, dim=0)
        q_all = q_all.reshape(-1, q_all.shape[-1])
        # Host-side bound: never expected after the mapping above (the
        # in-graph gather would clamp an out-of-range row silently).
        if idx and max(idx) >= q_all.shape[0]:
            logger.warning_once(
                "DSpark probabilistic: q row out of range; verifying as one-hot."
            )
            return None
        index = torch.tensor(idx, dtype=torch.int32).to(q_all.device)
        if not self._vocab_parallel_markov:
            return _draft_probs_from_logits(q_all, index)
        vocab = int(self.draft_model.lm_head.org_vocab_size)
        if split_tp > 0:
            return _draft_probs_rows_a2a(q_all, index, split_tp, vocab)
        return _draft_probs_rows_gathered(q_all, index, vocab)

    def _chunk_req_caps(self) -> tuple[int, int]:
        """Per-chunk request caps ``(cap_max, cap_most)`` matching
        `TPUModelRunner._count_input_chunks`. When ``most_model_len`` is off,
        both caps equal ``_max_chunk_reqs()``."""
        cap_most = max(self._max_chunk_reqs(), 1)
        cap_max_raw = self.runner.num_reqs_max_model_len
        if isinstance(cap_max_raw, int) and 0 < cap_max_raw < cap_most:
            return (cap_max_raw, cap_most)
        return (cap_most, cap_most)

    def precompile_draft_probs(
        self,
        num_rows: int,
        min_reqs: int,
        max_reqs: int,
        split_tp: int = 0,
    ) -> int:
        """Warm `take_draft_probs`'s gather/all-to-all + softmax for a verify
        bucket of ``num_rows`` global rows whose step drafts
        ``min_reqs``..``max_reqs`` requests across one or more draft chunks
        (`_chunk_req_caps`): one program per reachable total padded q row count.
        Covers single-cap and dual-cap (`most_model_len`) chunking as well as
        gathered-logits and vocab-parallel-q (`_keep_q`) modes. Returns how
        many programs it warmed."""
        if not self.probabilistic or self.draft_model is None:
            return 0
        if self._vocab_parallel_markov and not self._keep_q:
            return 0
        warmed = self._warmed_q_shapes
        block = self.block_size
        steps = block - (0 if self.sample_from_anchor else 1)
        vocab = int(self.draft_model.lm_head.org_vocab_size)
        device = self.runner.device
        cap_max, cap_most = self._chunk_req_caps()

        def _q_rows_for(n: int) -> int:
            return self._get_padded_len(n * block) // block * steps

        q_max = _q_rows_for(cap_max)
        q_most = _q_rows_for(cap_most)
        mode_key = split_tp if self._vocab_parallel_markov else -1
        count = 0
        for reqs in range(max(min_reqs, 1), max_reqs + 1):
            max_n_max = (reqs // cap_max) if cap_max < cap_most else 0
            for n_max in range(max_n_max + 1):
                rest = reqs - n_max * cap_max
                n_most, rem = divmod(rest, cap_most)
                q_rows = (
                    n_max * q_max
                    + n_most * q_most
                    + (_q_rows_for(rem) if rem else 0)
                )
                if (q_rows, num_rows, mode_key) in warmed:
                    continue
                warmed.add((q_rows, num_rows, mode_key))
                index = torch.zeros(num_rows, dtype=torch.int32).to(device)
                if not self._vocab_parallel_markov:
                    q = torch.zeros((q_rows, vocab), dtype=torch.bfloat16).to(device)
                    synchronize_tensors(_draft_probs_from_logits(q, index))
                else:
                    width = int(self.draft_model.lm_head.num_embeddings_per_partition)
                    q = torch.zeros((q_rows, width), dtype=torch.bfloat16).to(device)
                    if split_tp > 0:
                        synchronize_tensors(
                            _draft_probs_rows_a2a(q, index, split_tp, vocab)
                        )
                    else:
                        synchronize_tensors(
                            _draft_probs_rows_gathered(q, index, vocab)
                        )
                count += 1
        return count

    def _observe_draft_aux(
        self, aux: torch.Tensor, chunk_index: int, chunk: DraftChunkInputs
    ) -> None:
        if self.probabilistic:
            # aux is q's logits [rows, K, V] (bf16) for this chunk, or None
            # when the draws stayed on the vocab shards (no q kept).
            if chunk_index == 0:
                self._draft_q = []
            if aux is None:
                self._draft_q = []
                return
            req_ids = list(
                self.runner.input_batch.req_ids[
                    chunk.start_index : chunk.start_index + chunk.num_reqs
                ]
            )
            self._draft_q.append((aux, chunk.start_index, req_ids))
            return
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

    def _block_input_embeds(
        self, input_ids: torch.Tensor, block_size: int
    ) -> torch.Tensor:
        """``embed_input_ids(input_ids)`` for the draft layout
        (`_layout_draft_block`): ``[anchor, MASK x (block_size - 1)]`` per
        request, MASK past the last whole block. Looks up the anchors and one
        MASK only: a vocab-parallel embedding gathers and all-reduces every
        row it looks up, here 1 in block_size."""
        assert self.draft_model is not None
        num_tokens = input_ids.shape[0]
        num_reqs = num_tokens // block_size
        anchors = input_ids[: num_reqs * block_size].view(num_reqs, block_size)[:, 0]
        mask = torch.full_like(anchors[:1], self.mask_token_id)
        prev_scope = pallas_all_reduce.enter_draft_scope()
        try:
            looked_up = self.draft_model.model.embed_input_ids(
                torch.cat([anchors, mask])
            )
        finally:
            pallas_all_reduce.exit_draft_scope(prev_scope)
        mask_embed = looked_up[num_reqs:]
        slot = torch.arange(block_size, device=input_ids.device).view(1, block_size, 1)
        blocks = torch.where(
            slot == 0, looked_up[:num_reqs].unsqueeze(1), mask_embed.unsqueeze(0)
        ).flatten(0, 1)
        tail = mask_embed.expand(num_tokens - num_reqs * block_size, -1)
        return torch.cat([blocks, tail])

    def _checked_draft_step(self, input_ids, positions, block_size):
        """TPU_DSPARK_MARKOV_KERNEL_CHECK: the fused step, then the K-step loop
        on the same inputs; logs the running count of differing drafts."""
        step = DSparkProposer._dflash_forward_and_sample
        fused, aux = step(self, input_ids, positions, block_size)
        self._fused_markov = False
        try:
            looped, _ = step(self, input_ids, positions, block_size)
        finally:
            self._fused_markov = True
        a, b = fused.cpu(), looped.cpu()
        stats = self._markov_check
        stats[0] += 1
        stats[1] += a.numel()
        stats[2] += int((a != b).sum())
        if stats[0] <= 3 or stats[0] % 50 == 0:
            logger.info(
                "TPU_DSPARK_MARKOV_KERNEL_CHECK: steps=%d drafts=%d differing=%d "
                "(last rows=%d, first row fused=%s loop=%s)",
                stats[0],
                stats[1],
                stats[2],
                a.shape[0],
                a[0].tolist(),
                b[0].tolist(),
            )
        return fused, aux

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _dflash_forward_and_sample(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
        temps: torch.Tensor | None = None,
        rng_counter: torch.Tensor | None = None,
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
        hidden = self.draft_model.model(
            input_ids=input_ids,
            positions=positions,
            input_embeds=self._block_input_embeds(input_ids, block_size),
        )

        padded_num_reqs = hidden.shape[0] // block_size
        valid_hidden = hidden[: padded_num_reqs * block_size]
        sample_start = 0 if self.sample_from_anchor else 1

        # Draft-vocab logits for every sampled slot; the Markov bias is added
        # in draft space and ids are remapped to target vocab after argmax.
        # The vocab-parallel path keeps each rank's vocab shard of them.
        # Slot-major rows ([slot, request]), so each Markov step reads one
        # contiguous block: the hidden rows are relaid out, not the logits.
        vocab_parallel = self._vocab_parallel_markov
        ids_3d = input_ids[: padded_num_reqs * block_size].view(
            padded_num_reqs, block_size
        )
        prev = ids_3d[:, 0]
        if temps is not None:
            assert rng_counter is not None
            if vocab_parallel:
                return _probabilistic_markov_shard(
                    self.draft_model,
                    valid_hidden,
                    prev,
                    padded_num_reqs,
                    block_size,
                    sample_start,
                    temps,
                    rng_counter,
                    keep_q=self._keep_q,
                )
            return _probabilistic_markov(
                self.draft_model,
                valid_hidden,
                prev,
                padded_num_reqs,
                block_size,
                sample_start,
                temps,
                rng_counter,
            )
        if (
            vocab_parallel
            and self._fused_markov
            and padded_num_reqs <= self.draft_model.fused_markov_max_rows
            and not self.use_confidence_head
        ):
            # TPU_DSPARK_MARKOV_KERNEL reads request-major [rows, k, vs]
            # logits; the whole chain in one kernel, same ids as the loop below.
            req_hidden = valid_hidden.view(padded_num_reqs, block_size, -1)[
                :, sample_start:
            ].reshape((block_size - sample_start) * padded_num_reqs, -1)
            # Drafts that can fuse their LM head into the chain op do.
            try:
                fused_hidden = self.draft_model.markov_draft_fused_hidden
            except AttributeError:
                fused_hidden = None
            if fused_hidden is not None:
                draft_tokens_chunk = fused_hidden(req_hidden, prev)
                if draft_tokens_chunk is not None:
                    return draft_tokens_chunk, hidden
            req_logits = self.draft_model.compute_draft_logits_shard(
                req_hidden
            ).view(padded_num_reqs, block_size - sample_start, -1)
            if req_logits.dtype == torch.bfloat16:
                draft_tokens_chunk = self.draft_model.markov_draft_fused(
                    req_logits, prev
                )
                return draft_tokens_chunk, hidden
        slot_hidden = (
            valid_hidden.view(padded_num_reqs, block_size, -1)[:, sample_start:]
            .transpose(0, 1)
            .reshape((block_size - sample_start) * padded_num_reqs, -1)
        )
        if vocab_parallel:
            logits = self.draft_model.compute_draft_logits_shard(slot_hidden)
        else:
            logits = self.draft_model.compute_draft_logits(slot_hidden)
        slot_logits = logits.view(block_size - sample_start, padded_num_reqs, -1)

        draft_tokens = []
        markov_embeds = []
        for i in range(sample_start, block_size):
            markov_embed = self.draft_model.markov_embed(prev)
            step_logits = slot_logits[i - sample_start]
            if vocab_parallel:
                draft_ids = self.draft_model.markov_argmax_shard(
                    step_logits, markov_embed
                )
            else:
                bias = self.draft_model.markov_bias(markov_embed)
                draft_ids = (step_logits + bias).argmax(dim=-1)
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


def _probabilistic_markov(
    draft_model,
    valid_hidden: torch.Tensor,
    prev: torch.Tensor,
    padded_num_reqs: int,
    block_size: int,
    sample_start: int,
    temps: torch.Tensor,
    rng_counter: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sequential Markov sampling from q = softmax((logits + bias) / T).

    Returns the drafts ``[rows, K]`` and q's logits ``[rows, K, V]`` in
    bf16. The draw is a Gumbel-max over exactly those bf16 logits, so
    softmax of the returned logits is the distribution each draft was drawn
    from. Rows with T == 0 take the argmax (greedy rows are verified by
    argmax match and never read q)."""
    from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
        counter_uniform,
    )

    num_steps = block_size - sample_start
    slot_hidden = (
        valid_hidden.view(padded_num_reqs, block_size, -1)[:, sample_start:]
        .transpose(0, 1)
        .reshape(num_steps * padded_num_reqs, -1)
    )
    logits = draft_model.compute_draft_logits(slot_hidden)
    vocab = logits.shape[-1]
    slot_logits = logits.view(num_steps, padded_num_reqs, vocab)
    greedy = (temps <= 0).unsqueeze(-1)
    inv_t = (1.0 / torch.where(temps > 0, temps, 1.0)).to(torch.float32).unsqueeze(-1)
    u = counter_uniform((num_steps, padded_num_reqs, vocab), rng_counter)
    tiny = torch.finfo(torch.float32).tiny
    drafts, q_logits = [], []
    for i in range(num_steps):
        bias = draft_model.markov_bias(draft_model.markov_embed(prev))
        raw = slot_logits[i].to(torch.float32) + bias.to(torch.float32)
        scaled = (raw * inv_t).to(torch.bfloat16)
        gumbel = -torch.log(-torch.log(torch.clamp(u[i], min=tiny, max=1.0 - 1e-7)))
        sampled = torch.argmax(scaled.to(torch.float32) + gumbel, dim=-1)
        ids = torch.where(greedy.squeeze(-1), torch.argmax(raw, dim=-1), sampled)
        step = draft_model.map_draft_to_target(ids)
        drafts.append(step)
        q_logits.append(scaled)
        prev = step
    return torch.stack(drafts, dim=1), torch.stack(q_logits, dim=1)


def _probabilistic_markov_shard(
    draft_model,
    valid_hidden: torch.Tensor,
    prev: torch.Tensor,
    padded_num_reqs: int,
    block_size: int,
    sample_start: int,
    temps: torch.Tensor,
    rng_counter: torch.Tensor,
    keep_q: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """`_probabilistic_markov`'s drafts ``[rows, K]`` drawn on each rank's
    vocab shard. Gumbel-max is an argmax, so each rank argmaxes its shard of
    the same perturbed scores (the uniform of global id v is the gathered
    path's, `counter_uniform` over ``[steps, rows, vocab]``) and the ranks
    exchange one (max, id) pair per row: the same draw as the gathered path,
    reading 1/tp of the vocabulary per rank and gathering no logits. With
    ``keep_q`` also returns this rank's shard of q's logits ``[rows, K,
    width]`` (bf16, pad columns -inf), else None."""
    from vllm.distributed import tensor_model_parallel_all_gather

    from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
        counter_uniform_index,
    )
    from vllm_torchtpu.spec_decode.vocab_parallel_argmax import (
        reduce_shard_argmax_pairs,
        shard_argmax_pair,
    )

    num_steps = block_size - sample_start
    slot_hidden = (
        valid_hidden.view(padded_num_reqs, block_size, -1)[:, sample_start:]
        .transpose(0, 1)
        .reshape(num_steps * padded_num_reqs, -1)
    )
    logits = draft_model.compute_draft_logits_shard(slot_hidden)
    width = logits.shape[-1]
    vocab = int(draft_model.lm_head.org_vocab_size)
    tp = int(draft_model.lm_head.tp_size)
    slot_logits = logits.view(num_steps, padded_num_reqs, width)
    start = draft_model.vocab_shard_start
    pad_mask = draft_model.vocab_shard_pad_mask
    # Global linear index of (step, row, id) in the gathered [steps, rows,
    # vocab] uniforms; pad columns get an index nobody reads (masked below).
    gid = start.to(torch.int32) + torch.arange(
        width, dtype=torch.int32, device=logits.device
    )
    step_row = torch.arange(
        num_steps * padded_num_reqs, dtype=torch.int32, device=logits.device
    ).view(num_steps, padded_num_reqs, 1)
    u = counter_uniform_index(step_row * vocab + gid.view(1, 1, width), rng_counter)
    greedy = temps <= 0
    inv_t = (1.0 / torch.where(temps > 0, temps, 1.0)).to(torch.float32).unsqueeze(-1)
    tiny = torch.finfo(torch.float32).tiny
    drafts, q_shards = [], []
    for i in range(num_steps):
        bias = draft_model.markov_bias_shard(draft_model.markov_embed(prev))
        raw = slot_logits[i].to(torch.float32) + bias.to(torch.float32)
        if pad_mask is not None:
            raw = raw.masked_fill(pad_mask, float("-inf"))
        scaled = (raw * inv_t).to(torch.bfloat16)
        gumbel = -torch.log(-torch.log(torch.clamp(u[i], min=tiny, max=1.0 - 1e-7)))
        score = torch.where(
            greedy.unsqueeze(-1), raw, scaled.to(torch.float32) + gumbel
        )
        pair = shard_argmax_pair(score, start)
        ids = reduce_shard_argmax_pairs(
            tensor_model_parallel_all_gather(pair, dim=-1), tp
        )
        step = draft_model.map_draft_to_target(ids)
        drafts.append(step)
        if keep_q:
            q_shards.append(scaled)
        prev = step
    q = torch.stack(q_shards, dim=1) if keep_q else None
    return torch.stack(drafts, dim=1), q


def _is_placeholder_draft(
    scheduled_spec_decode_tokens: Mapping[str, Sequence[int]] | None,
    rid: str,
    n: int,
) -> bool:
    """Whether all ``n`` scheduled draft slots for ``rid`` are ``-1``
    placeholders (e.g., a newly admitted PD decode request)."""
    if not scheduled_spec_decode_tokens:
        return False
    toks = scheduled_spec_decode_tokens.get(rid)
    return toks is not None and len(toks) >= n and all(t < 0 for t in toks[:n])


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _draft_probs_from_logits(q_logits: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """float32 q rows for the verifier: the gather and softmax in one compiled
    program (an eager index_select runs on the SparseCore, which halted in
    the spec-decode warm-up)."""
    return torch.softmax(q_logits.index_select(0, index).to(torch.float32), dim=-1)


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _draft_probs_rows_a2a(
    q_shard: torch.Tensor, index: torch.Tensor, tp: int, vocab: int
) -> torch.Tensor:
    """This rank's block of the verify rows' q (float32 ``[rows / tp,
    vocab]``) from every rank's vocab shard of q's logits: select the rows,
    send row block d to rank d (one all-to-all, 1/tp of an all-gather's
    bytes), concatenate the received shards in rank order, softmax."""
    from torch.distributed import _functional_collectives as funcol
    from vllm.distributed import get_tp_group

    sel = q_shard.index_select(0, index)  # [rows, width]
    rows, width = sel.shape
    recv = funcol.all_to_all_single(
        sel.reshape(tp, rows // tp, width).contiguous(),
        None,
        None,
        get_tp_group().device_group,
    )
    if isinstance(recv, funcol.AsyncCollectiveTensor):
        recv = funcol.wait_tensor(recv)
    logits = recv.permute(1, 0, 2).reshape(rows // tp, tp * width)[:, :vocab]
    return torch.softmax(logits.to(torch.float32), dim=-1)


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _draft_probs_rows_gathered(
    q_shard: torch.Tensor, index: torch.Tensor, vocab: int
) -> torch.Tensor:
    """Every verify row's q (float32 ``[rows, vocab]``) from the vocab
    shards: select the rows, all-gather along the vocabulary, softmax."""
    from vllm.distributed import tensor_model_parallel_all_gather

    sel = q_shard.index_select(0, index)
    logits = tensor_model_parallel_all_gather(sel, dim=-1)[:, :vocab]
    return torch.softmax(logits.to(torch.float32), dim=-1)


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def draft_probs_softmax(q_rows: torch.Tensor) -> torch.Tensor:
    """float32 q rows for the verifier: softmax of the gathered bf16 logits.
    Shaped like the verify bucket's target logits; the runner warms it with
    the rejection sampler."""
    return torch.softmax(q_rows.to(torch.float32), dim=-1)
