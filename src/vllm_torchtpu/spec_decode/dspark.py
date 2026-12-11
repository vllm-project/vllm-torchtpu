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

Drafting is greedy unless ``draft_sample_method="probabilistic"``, which hands
the rejection sampler the drafts' distribution q; adaptive verification then
turns off (docs/user_guide/speculative_decoding.md).
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Literal, NamedTuple, cast, overload

import numpy as np
import torch
from vllm.config import VllmConfig

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.layers.adapter.custom_ops.draft_probs_update_op import (
    write_draft_probs_rows,
)
from vllm_torchtpu.layers.core.attention_metadata import stage_h2d_upload
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.utils import DraftChunkInputs, sample_draft_tokens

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
    path. Off by default. Greedy draft steps only: the probabilistic
    forward (``return_logits``) keeps ``compute_draft_logits()``, whose
    full-vocab logits it samples q from. Once ``enable_markov_argmax()``
    returned True and ``enable_markov_chain()`` returns True, an opted-in
    draft supplies the whole greedy chain in one call (``markov_chain()``).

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


@tpu_compile
def _gather_draft_probs(
    buffer: torch.Tensor,
    request_rows: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
) -> torch.Tensor:
    # Each draft token's q: its request's buffer row, at its step. The
    # buffer and the table have fixed shapes, so this compiles once per
    # verify length.
    return buffer[request_rows[segment_ids], group_indices]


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
        spec = self.speculative_config
        # As upstream DSparkSpeculator, under any rejection method: synthetic
        # rejection takes acceptance from its schedule, and q still shapes
        # the recovery distribution.
        self.probabilistic = spec.draft_sample_method == "probabilistic"
        # Upstream drafting options this proposer does not implement yet. It
        # is ignored, not rejected: drafting stays over a fixed block.
        if spec.dspark_draft_topk is not None:
            logger.warning(
                "DSpark on TPU does not support dspark_draft_topk=%s; "
                "ignoring it and drafting a fixed block.",
                spec.dspark_draft_topk,
            )
        # Whether the compiled draft step scores its drafts; it traces against
        # this. Set by load_model once the checkpoint's heads are known, and
        # forced off for probabilistic drafting (see load_model).
        self.use_confidence_head = False
        self._draft_confidences: DraftConfidences | None = None
        # The latest propose's q, by request row, for the next verify; a
        # request without a row verifies one-hot, which stays exact.
        self._draft_probs_buf: torch.Tensor | None = None
        self._draft_probs_rows: dict[str, int] = {}
        # The buffer row the next chunk's q starts at: the requests the
        # step's earlier chunks drafted.
        self._draft_probs_next_row = 0
        # See `_max_draft_rows`.
        self._max_draft_rows_seen: int | None = None
        # Whether the greedy fallback past those rows has been logged.
        self._greedy_fallback_logged = False
        # Whether the draft model supplies the greedy Markov argmax
        # (DraftMarkovArgmax); set by load_model. The compiled greedy draft
        # step traces on it.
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
        # Resolve the draft sampling method first: a reduced-vocab or
        # replicated drafter falls back to greedy, and then keeps adaptive
        # verification.
        if self.probabilistic:
            vocab_size = int(self.vllm_config.model_config.get_vocab_size())
            hf_config = self.speculative_config.draft_model_config.hf_config
            hf_dict = hf_config.to_dict() if hasattr(hf_config, "to_dict") else {}
            draft_vocab = hf_dict.get("draft_vocab_size")
            if draft_vocab is not None and int(draft_vocab) != vocab_size:
                logger.warning(
                    "DSpark: probabilistic drafting needs a full-vocab drafter "
                    "(draft_vocab_size=%s != vocab_size=%d); drafting greedily.",
                    draft_vocab,
                    vocab_size,
                )
                self.probabilistic = False
            elif self._draft_replicated and not self._draft_tp_matches_target:
                # Each TP rank of a replicated drafter keeps its own q, while
                # the runner pins every rank's draft tokens to rank 0's, so
                # the ranks would verify with different q and diverge.
                # TODO: lift this by pinning the verified next_tokens to
                # rank 0 (_tpu_pin_drafts_to_rank0), or by syncing draft_probs
                # from rank 0.
                logger.warning(
                    "DSpark: probabilistic drafting needs a sharded drafter "
                    "(draft_tensor_parallel_size=%s < tensor_parallel_size=%s); "
                    "drafting greedily.",
                    self.speculative_config.draft_tensor_parallel_size,
                    self.vllm_config.parallel_config.tensor_parallel_size,
                )
                self.probabilistic = False
            else:
                logger.info("DSpark: probabilistic drafting enabled.")
        if self.speculative_config.enable_adaptive_verification:
            assert self.draft_model is not None
            if self.probabilistic:
                # Confidence-head scoring runs inside the greedy draft graph
                # only: the probabilistic path's forward
                # (_dflash_forward_and_sample with return_logits) never
                # computes it.
                logger.warning(
                    "DSpark: adaptive verification needs the greedy draft "
                    "graph; disabling it because draft_sample_method="
                    "'probabilistic'."
                )
            else:
                # Every DSpark backbone declares confidence_head, None when
                # the checkpoint has none; upstream DSparkSpeculator reads it
                # alike.
                self.use_confidence_head = (
                    self.draft_model.model.confidence_head is not None
                )
                if not self.use_confidence_head:
                    # TODO: estimate confidences from the draft logits, as
                    # upstream's OnlineAcceptanceEstimator does without a
                    # head.
                    logger.warning(
                        "Adaptive verification needs the DSpark checkpoint's "
                        "confidence head, which %s does not provide; "
                        "verifying every draft.",
                        type(self.draft_model).__name__,
                    )
        draft = self.draft_model
        self._draft_markov_argmax = (
            isinstance(draft, DraftMarkovArgmax) and draft.enable_markov_argmax()
        )
        if self._draft_markov_argmax:
            logger.info(
                "Greedy Markov argmax supplied by the draft model %s%s.",
                type(draft).__name__,
                (
                    " for greedy draft steps; probabilistic draft steps "
                    "sample from compute_draft_logits()"
                    if self.probabilistic
                    else ""
                ),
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

    # --- Probabilistic drafting -------------------------------------------

    @torch.no_grad()
    def propose(self, *args, **kwargs):
        # The previous step's q was consumed by the verify that ran before
        # this propose; drop it before drafting the new one.
        self._draft_probs_rows = {}
        self._draft_probs_next_row = 0
        return super().propose(*args, **kwargs)

    def _needs_sampling_inputs(
        self, chunk: DraftChunkInputs | None, warmup: bool, rows: int
    ) -> bool:
        """Whether the next draft forward, at `rows` draft rows, runs the
        probabilistic graph."""
        if not self.probabilistic:
            return False
        if rows > self._max_draft_rows():
            # Past the rows the HBM reserve counted (see `_max_draft_rows`):
            # draft greedily, which keeps no q or noise; the drafts verify
            # one-hot, which stays exact. Log it once; the flag also skips
            # rebuilding the bucket list on every later call.
            if not self._greedy_fallback_logged:
                self._greedy_fallback_logged = True
                logger.warning(
                    "DSpark probabilistic drafting reserved HBM for %d-row "
                    "draft chunks, and the request caps later raised the "
                    "largest draft bucket to %d rows; buckets past %d rows "
                    "draft greedily (still exact, with lower acceptance).",
                    self._max_draft_rows(),
                    max(self.draft_forward_buckets()) // self.block_size,
                    self._max_draft_rows(),
                )
            return False
        if warmup:
            return True
        return chunk is not None and not self.runner.input_batch.all_greedy

    def _draft_forward(
        self,
        forward_context: Callable[[], AbstractContextManager[None]],
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        chunk: DraftChunkInputs | None,
        warmup: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        block_size = self.block_size
        rows = input_ids.shape[0] // block_size
        if not self._needs_sampling_inputs(chunk, warmup, rows):
            if self.probabilistic and self._dp_lockstep_sharded():
                # EP-DP lockstep pairs the draft's collectives across ranks,
                # so a rank drafting greedily or replaying a padding chunk
                # runs the program a sampling rank runs and keeps its greedy
                # tokens (see TPUModelRunner._tpu_pin_drafts_to_rank0).
                with forward_context():
                    draft_tokens, hidden, _ = self._dflash_forward_and_sample(
                        input_ids, positions, block_size, return_logits=True
                    )
                assert draft_tokens is not None
                return draft_tokens, hidden
            return super()._draft_forward(
                forward_context, input_ids, positions, chunk, warmup
            )
        temperatures, uniform = self._draft_sampling_inputs(rows, chunk)
        with forward_context():
            if warmup and not self._dp_lockstep_sharded():
                # Precompile the greedy graph too; a live step picks one by
                # input_batch.all_greedy. Under EP-DP lockstep every live
                # forward runs the logits variant (above).
                self._dflash_forward_and_sample(input_ids, positions, block_size)
            # Adaptive verification is off under probabilistic drafting (see
            # load_model), so `hidden` feeds no confidence computation. Under
            # EP-DP lockstep it is the program a greedy rank runs (above), so
            # it keeps the greedy chain; elsewhere it skips it.
            _, hidden, logits = self._dflash_forward_and_sample(
                input_ids,
                positions,
                block_size,
                return_logits=True,
                greedy_chain=self._dp_lockstep_sharded(),
            )
        draft_tokens, draft_probs = self._markov_sample_probs(
            logits, input_ids, block_size, temperatures, uniform
        )
        if chunk is not None:
            self._record_draft_probs(chunk, draft_probs)
        else:
            # A precompile forward: compile this bucket's buffer write.
            self._write_draft_probs(0, draft_probs)
        return draft_tokens, hidden

    def probabilistic_hbm_reserve_bytes(self) -> int:
        """What probabilistic drafting holds that profile_run, which never
        drafts, does not see (0 for greedy drafting); sized at the largest
        draft bucket and the longest verify chunk."""
        if not self.probabilistic:
            return 0
        model_config = self.vllm_config.model_config
        K = self.speculative_config.num_speculative_tokens
        rows = self._max_draft_rows()
        float32_rows = (
            # The q buffer, then one chunk's q and its noise.
            K * (self.runner.max_num_reqs + rows)
            + 2 * K * rows
            # The q one verify chunk gathers.
            + self.runner._max_spec_verify_len()
        )
        # The draft logits the forward returns, held until sampling ends.
        logits_rows = rows * self.block_size
        return model_config.get_vocab_size() * (
            torch.float32.itemsize * float32_rows
            + cast(torch.dtype, model_config.dtype).itemsize * logits_rows
        )

    def _max_draft_rows(self) -> int:
        """Rows of one chunk's q at the largest draft bucket, as the HBM
        reserve first read it: initialize_kv_cache can raise the request caps
        later, and buckets past these rows then draft greedily."""
        if self._max_draft_rows_seen is None:
            self._max_draft_rows_seen = (
                max(self.draft_forward_buckets()) // self.block_size
            )
        return self._max_draft_rows_seen

    def _draft_probs_buffer(self) -> torch.Tensor:
        """The q buffer `[max_num_reqs + rows, K, vocab]`: a step's requests,
        plus the last chunk's padding rows. Zeroed, so the rows a verify reads
        as padding hold finite values."""
        if self._draft_probs_buf is None:
            K = self.speculative_config.num_speculative_tokens
            vocab_size = self.vllm_config.model_config.get_vocab_size()
            self._draft_probs_buf = torch.zeros(
                (self.runner.max_num_reqs + self._max_draft_rows(), K, vocab_size),
                dtype=torch.float32,
                device=self.runner.device,
            )
        return self._draft_probs_buf

    def _write_draft_probs(self, start: int, draft_probs: torch.Tensor) -> None:
        """Writes one chunk's q `[rows, K, vocab]` to the buffer from row
        `start`."""
        start_host = torch.tensor([start], dtype=torch.int32)
        write_draft_probs_rows(
            self._draft_probs_buffer(),
            draft_probs,
            stage_h2d_upload(self.runner, start_host),
        )

    def _draft_sampling_inputs(
        self, rows: int, chunk: DraftChunkInputs | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-row temperatures `[rows, 1]` (0 on padding rows: greedy) and
        uniform draws `[K, rows, vocab]`, K leading so each Markov step reads
        a contiguous `[rows, vocab]` slice."""
        runner = self.runner
        K = self.speculative_config.num_speculative_tokens
        vocab_size = self.vllm_config.model_config.get_vocab_size()
        temps_cpu = torch.zeros(rows, dtype=torch.float32)
        if chunk is not None:
            start, n = chunk.start_index, chunk.num_reqs
            temps_cpu[:n] = runner.input_batch.temperature_cpu_tensor[
                start : start + n
            ].to(torch.float32)
        temperatures = stage_h2d_upload(runner, temps_cpu.unsqueeze(1))
        uniform = torch.rand(
            (K, rows, vocab_size),
            dtype=torch.float32,
            device=runner.device,
            generator=runner._get_sampling_generator(),
        )
        return temperatures, uniform

    def _record_draft_probs(
        self, chunk: DraftChunkInputs, draft_probs: torch.Tensor
    ) -> None:
        start = self._draft_probs_next_row
        self._draft_probs_next_row += chunk.num_reqs
        if start + draft_probs.shape[0] > self._draft_probs_buffer().shape[0]:
            # Only if a step's chunks hold more than max_num_reqs requests
            # (prefill context parallelism can split one): these requests
            # keep no q and verify one-hot.
            logger.warning_once(
                "DSpark probabilistic drafting holds q for %d requests a "
                "step; a step drafted more, and those verify as one-hot.",
                self.runner.max_num_reqs,
            )
            return
        self._write_draft_probs(start, draft_probs)
        req_ids = self.runner.input_batch.req_ids
        for r in range(chunk.num_reqs):
            self._draft_probs_rows[req_ids[chunk.start_index + r]] = start + r

    def gather_draft_probs(
        self,
        req_ids: list[str],
        draft_lengths_cpu: np.ndarray,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
    ) -> torch.Tensor | None:
        """q for one verify chunk, `[padded_logits_length, vocab]` in the
        rejection sampler's draft-token order (`segment_ids`, `group_indices`
        from get_spec_decode_metadata); None, so the sampler verifies one-hot,
        unless every request with drafts has a buffer row."""
        if not self._draft_probs_rows or not draft_lengths_cpu.any():
            return None
        K = self.speculative_config.num_speculative_tokens
        request_rows = self._empty_request_rows()
        for i, (req_id, n) in enumerate(zip(req_ids, draft_lengths_cpu)):
            if n == 0:
                continue
            row = self._draft_probs_rows.get(req_id)
            if row is None or n > K:
                return None
            request_rows[i] = row
        return self._gather_by_request(request_rows, segment_ids, group_indices)

    def warmup_draft_probs(
        self, segment_ids: torch.Tensor, group_indices: torch.Tensor
    ) -> torch.Tensor:
        """q as a verify chunk of this length gathers it (all from buffer row
        0). The rejection-sampler warmup verifies with it, which compiles the
        gather at that length."""
        return self._gather_by_request(
            self._empty_request_rows(), segment_ids, group_indices
        )

    def _empty_request_rows(self) -> np.ndarray:
        # Indexed by segment id. A verify chunk's padding draft slots take
        # its request count as their segment id, at most max_num_reqs; their
        # entry stays 0, so they read finite values from buffer row 0.
        return np.zeros(self.runner.max_num_reqs + 1, dtype=np.int32)

    def _gather_by_request(
        self,
        request_rows: np.ndarray,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
    ) -> torch.Tensor:
        return _gather_draft_probs(
            self._draft_probs_buffer(),
            stage_h2d_upload(self.runner, torch.from_numpy(request_rows)),
            segment_ids,
            group_indices,
        )

    @tpu_compile
    def _markov_sample_probs(
        self,
        logits: torch.Tensor,
        input_ids: torch.Tensor,
        block_size: int,
        temperatures: torch.Tensor,
        uniform: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The Markov chain sampled over the `return_logits` forward's logits
        `[rows * block_size, vocab]`, seeded at each anchor; returns the drafts
        `[rows, K]` and their distributions q `[rows, K, vocab]` float32."""
        assert self.draft_model is not None
        padded_num_reqs = logits.shape[0] // block_size
        logits_3d = logits.view(padded_num_reqs, block_size, logits.shape[-1])
        prev = input_ids[: padded_num_reqs * block_size].view(
            padded_num_reqs, block_size
        )[:, 0]
        draft_tokens = []
        draft_probs = []
        sample_start = 0 if self.sample_from_anchor else 1
        for i in range(sample_start, block_size):
            bias = self.draft_model.markov_bias(self.draft_model.markov_embed(prev))
            token_ids, probs = sample_draft_tokens(
                logits_3d[:, i] + bias, temperatures, uniform[i - sample_start]
            )
            step = self.draft_model.map_draft_to_target(token_ids)
            draft_tokens.append(step)
            draft_probs.append(probs)
            prev = step
        return torch.stack(draft_tokens, dim=1), torch.stack(draft_probs, dim=1)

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

    @overload
    def _dflash_forward_and_sample(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
        *,
        return_logits: Literal[False] = False,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    @overload
    def _dflash_forward_and_sample(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
        *,
        return_logits: Literal[True],
        greedy_chain: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]: ...

    @tpu_compile
    def _dflash_forward_and_sample(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
        *,
        return_logits: bool = False,
        greedy_chain: bool = True,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]
    ):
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

        ``return_logits`` (static; probabilistic drafting) adds a third
        output, the draft logits ``[padded_num_reqs * block_size, vocab]``
        that ``_markov_sample_probs`` samples from, and the second output
        stays the hidden states. With it, ``greedy_chain=False`` (static)
        skips the Markov chain and returns None for the drafts.
        """
        assert return_logits or greedy_chain
        assert self.draft_model is not None
        # The draft's Markov argmax serves the greedy graph only: the
        # return_logits forward hands _markov_sample_probs the full-vocab,
        # request-major logits of compute_draft_logits().
        draft_argmax = self._draft_markov_argmax and not return_logits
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
        # draft_argmax is off in the return_logits forward, which must hand
        # back the full-vocab logits; the chain serves the greedy graph only.
        if draft_argmax and self._draft_markov_chain:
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
            if not greedy_chain:
                return None, hidden, logits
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

        if return_logits:
            return draft_tokens_chunk, hidden, logits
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


def sampling_drafter(drafter: object) -> DSparkProposer | None:
    """`drafter` when it samples its drafts (probabilistic DSpark), so the
    verify takes q, the distribution each draft was sampled from; else None
    (greedy drafting, verified as one-hot)."""
    if isinstance(drafter, DSparkProposer) and drafter.probabilistic:
        return drafter
    return None
