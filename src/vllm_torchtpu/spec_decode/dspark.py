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

Draft sampling: greedy by default. With
``draft_sample_method="probabilistic"``, each Markov step samples at the
request temperature, and the draft distribution q goes to the rejection
sampler: accept with min(1, p / q) (synthetic: by its schedule), recover
from max(0, p - q). Reduced-vocab (d2t) drafters, and replicated drafters
under TP > 1, stay greedy.

On TPU, sampling runs in its own program after the draft forward
(``_markov_sample_probs``); the forward stays the greedy graph plus its
logits as an output. Other splits hang under DP + EP or return NaN logits.

Adaptive verification scores the drafts with the checkpoint's confidence
head (``adaptive_verification.py``); it is not implemented together with
probabilistic drafting (confidence-head scoring runs inside the greedy draft
graph only), see ``DSparkProposer.load_model``.
"""

from __future__ import annotations

from typing import Literal, NamedTuple, overload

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
from vllm_torchtpu.utils import synchronize_device

logger = init_logger(__name__)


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
        # Per-step draft distributions (probabilistic drafting). The draft
        # chunks of the latest propose() write their q [rows, K, vocab]
        # float32 one after another into one buffer (see
        # `_draft_probs_buffer`), and each drafted request maps to its buffer
        # row. The next step's verify gathers q for the drafts it checks; a
        # request without a row (e.g. drafted before a greedy step) verifies
        # as one-hot, which stays exact. The buffer's fixed shape keeps the
        # write at one program per draft bucket and the gather at one per
        # verify length, which precompile warms.
        self._draft_probs_buf: torch.Tensor | None = None
        self._draft_probs_rows: dict[str, int] = {}
        # The buffer row the next chunk's q starts at: the requests the
        # step's earlier chunks drafted.
        self._draft_probs_next_row = 0
        # See `_max_draft_rows`.
        self._max_draft_rows_seen: int | None = None
        # Whether the greedy fallback past those rows has been logged.
        self._greedy_fallback_logged = False
        # (temperatures [rows, 1], uniform [K, rows, vocab]) for the next
        # draft forward, built by `_prepare_draft_sampling`.
        self._pending_sampling_inputs: tuple[torch.Tensor, torch.Tensor] | None = None
        # (draft logits [rows * block, vocab], input_ids) from
        # `_run_draft_forward`, consumed by `_finish_draft_forward`
        # (probabilistic path).
        self._pending_logits: tuple[torch.Tensor, torch.Tensor] | None = None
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
                # Create the sampling generator now, with no upload in flight:
                # torch_tpu's Generator constructor uploads its state and can
                # hang behind an in-flight non-blocking upload, such as the
                # block table a draft forward stages before its first draw.
                synchronize_device()
                self.runner._get_sampling_generator()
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

    def _prepare_draft_sampling(
        self,
        chunk: DraftChunkInputs | None,
        input_ids: torch.Tensor,
        block_size: int,
        warmup: bool = False,
    ) -> None:
        self._pending_sampling_inputs = None
        rows = input_ids.shape[0] // block_size
        if not self._needs_sampling_inputs(chunk, warmup, rows):
            return
        self._pending_sampling_inputs = self._draft_sampling_inputs(rows, chunk)

    def _run_draft_forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
        chunk: DraftChunkInputs | None,
        warmup: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = input_ids.shape[0] // block_size
        if not self._needs_sampling_inputs(chunk, warmup, rows):
            if self.probabilistic and self._dp_lockstep_sharded():
                # EP-DP lockstep pairs the draft's collectives across ranks,
                # which needs the identical program on every rank (see
                # TPUModelRunner._tpu_pin_drafts_to_rank0). A rank drafting
                # greedily or replaying a padding chunk runs the program a
                # sampling rank runs and keeps its greedy tokens.
                draft_tokens, hidden, _ = self._dflash_forward_and_sample(
                    input_ids, positions, block_size, return_logits=True
                )
                return draft_tokens, hidden
            # Greedy drafting (config, or an all-greedy batch): same tokens
            # and aux (hidden states, or confidence) as before, no q to keep.
            return super()._run_draft_forward(
                input_ids, positions, block_size, chunk, warmup
            )
        if warmup and not self._dp_lockstep_sharded():
            # Precompile the greedy graph too; a live step picks one by
            # input_batch.all_greedy. Under EP-DP lockstep every live forward
            # runs the logits variant instead (above), so it would go unused.
            super()._run_draft_forward(input_ids, positions, block_size, chunk, warmup)
        # Probabilistic drafting: the draft forward runs inside the forward
        # context and also hands out the draft logits; `_finish_draft_forward`
        # samples from them in a separate program after the context block.
        # Adaptive verification is disabled whenever probabilistic drafting
        # is (see load_model), so `hidden` here never feeds a confidence
        # computation.
        greedy_tokens, hidden, logits = self._dflash_forward_and_sample(
            input_ids, positions, block_size, return_logits=True
        )
        self._pending_logits = (logits, input_ids)
        # Placeholder: `_finish_draft_forward` replaces it with the sampled drafts.
        return greedy_tokens, hidden

    def _finish_draft_forward(
        self,
        draft_tokens_chunk: torch.Tensor,
        chunk: DraftChunkInputs | None,
        warmup: bool = False,
    ) -> torch.Tensor:
        if not self._needs_sampling_inputs(chunk, warmup, draft_tokens_chunk.shape[0]):
            return draft_tokens_chunk
        pending = self._pending_sampling_inputs
        self._pending_sampling_inputs = None
        assert pending is not None, "_prepare_draft_sampling() must run first"
        temperatures, uniform = pending
        pending_logits = self._pending_logits
        self._pending_logits = None
        assert pending_logits is not None, "_run_draft_forward() must run first"
        logits, input_ids = pending_logits
        block_size = self.block_size
        draft_tokens_chunk, draft_probs = self._markov_sample_probs(
            logits, input_ids, block_size, temperatures, uniform
        )
        if chunk is not None:
            self._record_draft_probs(chunk, draft_probs)
        else:
            # A precompile forward: compile this bucket's buffer write.
            self._write_draft_probs(0, draft_probs)
        return draft_tokens_chunk

    def probabilistic_hbm_reserve_bytes(self) -> int:
        """HBM probabilistic drafting allocates that profile_run, which never
        drafts, does not see; 0 for greedy drafting.

        The q buffer `[max_num_reqs + rows, K, vocab]` (see
        `_draft_probs_buffer`), kept from precompile on. Then, at the largest
        draft bucket, one chunk's q `[rows, K, vocab]` before it is written
        to the buffer and its noise `[K, rows, vocab]`, and the q a verify
        chunk gathers, `[padded_logits_length, vocab]` at the longest verify
        bucket (as `TPUModelRunner._precompile_rejection_sampler` sweeps).
        All float32.
        """
        if not self.probabilistic:
            return 0
        # tpu_runner imports this module when it loads (DSparkProposer), so a
        # module-level import of tpu_runner here would be circular.
        from vllm_torchtpu.runner.tpu_runner import _get_padded_token_len

        runner = self.runner
        K = self.speculative_config.num_speculative_tokens
        rows = self._max_draft_rows()
        paddings = runner.num_tokens_paddings
        verify_rows = _get_padded_token_len(
            paddings, min(runner.max_num_reqs * (K + 1), paddings[-1])
        )
        vocab_size = self.vllm_config.model_config.get_vocab_size()
        return (
            torch.float32.itemsize
            * vocab_size
            * (K * (runner.max_num_reqs + 3 * rows) + verify_rows)
        )

    def _max_draft_rows(self) -> int:
        """Rows of one chunk's q at the largest draft bucket, as first
        computed.

        The HBM reserve reads it before the KV cache exists, and
        initialize_kv_cache can still raise the request caps the draft
        buckets come from (`_refresh_smem_request_caps`, e.g. under DCP).
        Keeping the first value keeps the q buffer, and each chunk's q and
        noise, at the sizes the reserve counted: a draft bucket with more
        rows drafts greedily (see `_needs_sampling_inputs`).
        """
        if self._max_draft_rows_seen is None:
            self._max_draft_rows_seen = (
                max(self.draft_forward_buckets()) // self.block_size
            )
        return self._max_draft_rows_seen

    def _draft_probs_buffer(self) -> torch.Tensor:
        """The q buffer `[max_num_reqs + rows, K, vocab]`, `rows` as in
        `_max_draft_rows`, allocated at its first use (in precompile, after
        the KV cache).

        A step drafts at most max_num_reqs requests. Each chunk's q starts
        at the requests drafted before it, so its padding rows land on rows
        the next chunk then overwrites, and the last chunk's padding needs
        at most `rows` more. Zeroed so the rows a verify reads as padding
        hold finite values.
        """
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
        """Per-row temperatures `[rows, 1]` (0 past the live requests, so
        padding rows draft greedily) and uniform draws `[K, rows, vocab]`
        for the Gumbel-max draft sample.

        K leads so each Markov step reads a contiguous `[rows, vocab]`
        slice: a `[rows, K, vocab]` layout read as `uniform[:, i]` hangs the
        TPU draft program under EP-DP lockstep (never completes, no error).
        """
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
        padded_logits_length: int,
    ) -> torch.Tensor | None:
        """q for one verify chunk: `[padded_logits_length, vocab]` rows in
        the rejection sampler's draft-token order (request-major, the first
        `draft_lengths_cpu[i]` steps of request i), or None when the drafts
        were not sampled probabilistically (greedy step, no drafts kept, or
        a request this proposer did not draft), in which case the sampler
        verifies them as one-hot.
        """
        if not self._draft_probs_rows:
            return None
        K = self.speculative_config.num_speculative_tokens
        rows = np.zeros(padded_logits_length, dtype=np.int64)
        steps = np.zeros(padded_logits_length, dtype=np.int64)
        pos = 0
        for req_id, n in zip(req_ids, draft_lengths_cpu):
            n = int(n)
            if n == 0:
                continue
            row = self._draft_probs_rows.get(req_id)
            if row is None or n > K or pos + n > padded_logits_length:
                return None
            rows[pos : pos + n] = row
            steps[pos : pos + n] = np.arange(n)
            pos += n
        if pos == 0:
            return None
        return self._gather_draft_probs(rows, steps)

    def warmup_draft_probs(self, padded_logits_length: int) -> torch.Tensor:
        """q as a verify chunk gathers it at `padded_logits_length` (buffer
        row 0, step 0, repeated). The runner's rejection-sampler warmup
        verifies with it, which also compiles the gather at that length."""
        index = np.zeros(padded_logits_length, dtype=np.int64)
        return self._gather_draft_probs(index, index)

    def _gather_draft_probs(self, rows: np.ndarray, steps: np.ndarray) -> torch.Tensor:
        """`buffer[rows[i], steps[i]]`, `[len(rows), vocab]`. The buffer's
        shape is fixed, so the eager gather compiles once per length."""
        buffer = self._draft_probs_buffer()
        runner = self.runner
        return buffer[
            stage_h2d_upload(runner, torch.from_numpy(rows)),
            stage_h2d_upload(runner, torch.from_numpy(steps)),
        ]

    @tpu_compile
    def _markov_sample_probs(
        self,
        logits: torch.Tensor,
        input_ids: torch.Tensor,
        block_size: int,
        temperatures: torch.Tensor,
        uniform: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sequential Markov sampling over the draft logits that
        `_dflash_forward_and_sample(..., return_logits=True)` returns.

        `logits` is `[rows * block_size, vocab]`; the chain seeds from each
        request's anchor (slot 0 of `input_ids`). Each step samples from
        softmax((logits + bias) / T) (rows with T == 0 take the argmax) and
        continues from the sampled token. `uniform` is `[K, rows, vocab]`
        (see `_draft_sampling_inputs`). Returns the drafts `[rows, K]` and
        the distributions `[rows, K, vocab]` float32 the tokens were drawn
        from.
        """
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

    @tpu_compile
    def _dflash_forward_and_sample(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
        *,
        return_logits: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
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
        stays the hidden states.
        """
        assert self.draft_model is not None
        hidden = self.draft_model.model(
            input_ids=input_ids,
            positions=positions,
        )

        padded_num_reqs = hidden.shape[0] // block_size
        valid_hidden = hidden[: padded_num_reqs * block_size]

        # Draft-vocab logits for every slot; the Markov bias is added in
        # draft space and ids are remapped to target vocab after argmax.
        logits = self.draft_model.compute_draft_logits(valid_hidden)
        logits_3d = logits.view(padded_num_reqs, block_size, logits.shape[-1])

        ids_3d = input_ids[: padded_num_reqs * block_size].view(
            padded_num_reqs, block_size
        )
        prev = ids_3d[:, 0]
        draft_tokens = []
        markov_embeds = []
        sample_start = 0 if self.sample_from_anchor else 1
        for i in range(sample_start, block_size):
            markov_embed = self.draft_model.markov_embed(prev)
            bias = self.draft_model.markov_bias(markov_embed)
            step = self.draft_model.map_draft_to_target(
                (logits_3d[:, i] + bias).argmax(dim=-1)
            )
            draft_tokens.append(step)
            markov_embeds.append(markov_embed)
            prev = step
        draft_tokens_chunk = torch.stack(draft_tokens, dim=1)

        if return_logits:
            # TODO: Drop the greedy chain and the `+ 0` from this variant.
            # They are a workaround: when the program's output is the only
            # consumer of the logits, a live TPU step returns NaN logits. The
            # chain consumes them inside the program, and `+ 0` returns them
            # as their own output buffer. The root cause (torch_tpu or XLA)
            # is not known. Remove both once a variant that returns the bare
            # logits passes test_dspark_probabilistic_mixed_batch on TPU;
            # each probabilistic draft step then skips K greedy Markov steps.
            return draft_tokens_chunk, hidden, logits + 0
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
