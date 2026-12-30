# SPDX-License-Identifier: Apache-2.0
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

Greedy draft sampling (argmax + d2t remap) by default. With
draft_sample_method="probabilistic" (upstream's field) each draft token is SAMPLED from the draft
distribution q = softmax((base + markov(prev)) / T) at the request's
temperature (Gumbel-max: argmax(logits + T * G)), and the pre-temperature
draft logits are kept per request so the rejection sampler can run the
lossless test u * q(x) <= p(x) with residual max(0, p - q). At T > 0 this
accepts sum(min(p, q)) per position instead of p(argmax q).
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import numpy as np
import torch
import torch.nn.functional as F
from vllm.config import VllmConfig

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter.sample import rejection_sampler, uniform_draws
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.utils import compile_draft_model_call

logger = init_logger(__name__)


class DSparkProposer(DFlashProposer):
    def __init__(self, runner, vllm_config: VllmConfig):
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        hf_config = speculative_config.draft_model_config.hf_config
        hf_dict = hf_config.to_dict() if hasattr(hf_config, "to_dict") else {}

        super().__init__(runner, vllm_config)
        self._decode_samples = None
        # Sampled drafting (see module docstring). The instance attribute
        # shadows the greedy compiled method that DFlashProposer.propose and
        # the precompile path call.
        self.sampled_draft = speculative_config.draft_sample_method == "probabilistic"
        # Sampled drafts verify in one program from the draft logprobs the
        # drafter emits (rejection_sampler.SampledDrafts).
        self.fused_verify = self.sampled_draft and envs.VLLM_TPU_DSPARK_FUSED_VERIFY
        self._cur_chunk = None
        self._q_entries: list = []
        self._q_all: torch.Tensor | None = None
        self._q_tok_all: torch.Tensor | None = None
        # (temperatures, logprobs) per _q_all row, for the fused verify.
        self._q_fused: tuple[torch.Tensor, torch.Tensor] | None = None
        # Request id -> (q cache row of its first draft, row stride).
        self._q_rows: dict[str, tuple[int, int]] = {}
        # Draft temperature scale tau: drafts come from softmax(q / (tau * T)).
        # Any q keeps the output distribution exact; tau > 1 flattens an
        # over-confident drafter towards the target's distribution.
        self.draft_temp_scale = float(os.environ.get("TPU_DSPARK_DRAFT_TEMP_SCALE", "1.0"))
        self._q_log_every = int(os.environ.get("TPU_DSPARK_SAMPLED_DRAFT_LOG", "0"))
        self._q_calls = 0
        if self.sampled_draft:
            # The Gumbel draws' generator state (uniform_draws), on a stream
            # of its own: the verify draws from initial_state(seed), and
            # sharing it would tie each draft to its own accept test.
            self._gumbel_state = torch.from_numpy(
                uniform_draws.initial_state(int(vllm_config.model_config.seed or 0) + 1)
            ).to(runner.device)

        if not self.dflash_config.get("target_layer_ids"):
            raise ValueError(
                "DSpark requires target layer ids in the draft config (one of "
                "eagle_aux_hidden_state_layer_ids, dspark_target_layer_ids, "
                "target_layer_ids, or dflash_config.target_layer_ids)."
            )

        # Same key/default as upstream DSparkSpeculator: dense checkpoints
        # omit it (-> True); the speculators converter writes it explicitly.
        self.sample_from_anchor = bool(hf_dict.get("sample_from_anchor", True))
        block = hf_dict.get("dspark_block_size") or hf_dict.get("block_size")
        K = self.speculative_config.num_speculative_tokens
        if block is not None and int(block) != K:
            raise ValueError(
                f"num_speculative_tokens={K} does not match the DSpark "
                f"checkpoint's block size {block}; the block/Markov-head "
                "machinery is trained for exactly that block length."
            )
        # vLLM 0.29 drafting options this proposer does not implement yet.
        spec = self.speculative_config
        if (
            spec.enable_adaptive_verification
            or spec.dspark_draft_topk is not None
        ):
            raise ValueError(
                "DSpark on TPU does not support enable_adaptive_verification="
                f"{spec.enable_adaptive_verification}, dspark_draft_topk="
                f"{spec.dspark_draft_topk}; only a fixed draft block is "
                "implemented."
            )
        if self.sampled_draft and not self.sample_from_anchor:
            raise ValueError(
                "draft_sample_method='probabilistic' needs sample_from_anchor."
            )
        logger.info(
            "DSpark: sample_from_anchor=%s, K=%d, sampled_draft=%s.",
            self.sample_from_anchor,
            K,
            self.sampled_draft,
        )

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

    def _target_aux_layer_ids(self) -> list[int]:
        hf_config = self.speculative_config.draft_model_config.hf_config
        hf_dict = hf_config.to_dict()
        if hf_dict.get("model_type") == "deepseek_v41":
            aux_ids = hf_dict.get("eagle_aux_hidden_state_layer_ids")
            if aux_ids:
                return list(aux_ids)
            # V4.1 DSpark conditions on layer inputs, which the delayed mHC
            # target captures at the same index, rather than layer outputs.
            return list(self._target_layer_ids)
        return super()._target_aux_layer_ids()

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

        # Optional model capability, initialized after target weight sharing.
        # Returning None keeps the standard DSpark sampling contract.
        prepare = getattr(self.draft_model, "prepare_tpu_draft_sampler", None)
        if prepare is not None:
            self._decode_samples = prepare(
                tp_size=self.runner.mesh.size,
                block_size=self.block_size,
                sample_from_anchor=self.sample_from_anchor,
            )

    @compile_draft_model_call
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
        """
        assert self.draft_model is not None
        hidden = self.draft_model.model(
            input_ids=input_ids,
            positions=positions,
        )

        padded_num_reqs = hidden.shape[0] // block_size
        valid_hidden = hidden[: padded_num_reqs * block_size]

        if self._decode_samples is not None:
            tokens = self._decode_samples(valid_hidden, input_ids, block_size)
            if tokens is not None:
                return tokens, hidden

        # Draft-vocab logits for every slot; the Markov bias is added in
        # draft space and ids are remapped to target vocab after argmax.
        logits = self.draft_model.compute_draft_logits(valid_hidden)
        logits_3d = logits.view(padded_num_reqs, block_size, logits.shape[-1])

        ids_3d = input_ids[: padded_num_reqs * block_size].view(
            padded_num_reqs, block_size
        )
        prev = ids_3d[:, 0]
        draft_tokens = []
        sample_start = 0 if self.sample_from_anchor else 1
        for i in range(sample_start, block_size):
            bias = self.draft_model.markov_bias(self.draft_model.markov_embed(prev))
            step = self.draft_model.map_draft_to_target(
                (logits_3d[:, i] + bias).argmax(dim=-1)
            )
            draft_tokens.append(step)
            prev = step
        draft_tokens_chunk = torch.stack(draft_tokens, dim=1)

        return draft_tokens_chunk, hidden

    # ------------------------------------------------------------------ #
    # Sampled drafting (draft_sample_method="probabilistic")
    # ------------------------------------------------------------------ #
    def _prepare_dflash_inputs(self, chunk, *args, **kwargs):
        self._cur_chunk = chunk
        return super()._prepare_dflash_inputs(chunk, *args, **kwargs)

    def propose(self, *args, **kwargs):
        if not self.sampled_draft:
            return super().propose(*args, **kwargs)
        self._q_entries = []
        result = super().propose(*args, **kwargs)
        self._finish_q_cache()
        return result

    def _forward_row_buckets(self, padded_len: int) -> list[int]:
        """A request bucket overshoots most steps' query blocks (17 requests
        run as 32): the sampled forward also takes the row counts of
        ``TPU_DSPARK_DRAFT_ROWS`` that only this request bucket can need."""
        if not self.sampled_draft:
            return [padded_len]
        below = max(
            (n for n in self._draft_token_paddings() if n < padded_len), default=0
        )
        return sorted(
            {n for n in envs.TPU_DSPARK_DRAFT_ROWS if below < n < padded_len}
            | {padded_len}
        )

    def _run_draft(
        self, input_ids: torch.Tensor, positions: torch.Tensor, rows: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.sampled_draft:
            return self._sampled_forward_and_sample(input_ids, positions, rows)
        return super()._run_draft(input_ids, positions, rows)

    def _sampled_forward_and_sample(
        self, input_ids: torch.Tensor, positions: torch.Tensor, rows: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        block_size = self.block_size
        chunk, self._cur_chunk = self._cur_chunk, None
        padded_num_reqs = input_ids.shape[0] // block_size
        temps_cpu = torch.zeros(padded_num_reqs, dtype=torch.float32)
        if chunk is not None and chunk.num_reqs > 0:
            start = chunk.start_index
            temps_cpu[: chunk.num_reqs].copy_(
                self.runner.input_batch.temperature_cpu_tensor[
                    start : start + chunk.num_reqs
                ].to(torch.float32)
            )
        temps = temps_cpu.to(input_ids.device)
        inv_tau = torch.full(
            (1,), 1.0 / self.draft_temp_scale, dtype=torch.float32
        ).to(input_ids.device)
        tokens, hidden, q_cache, q_fused, self._gumbel_state = (
            self._sampled_forward_compiled(
                input_ids,
                positions,
                rows,
                block_size,
                temps,
                self._gumbel_state,
                inv_tau,
                self.fused_verify,
            )
        )
        if chunk is not None:
            self._q_entries.append(
                (chunk.start_index, chunk.num_reqs, padded_num_reqs, q_cache, q_fused)
            )
        return tokens, hidden

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _sampled_forward_compiled(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        rows: int,
        block_size: int,
        temps: torch.Tensor,
        gumbel_state: torch.Tensor,
        inv_tau: torch.Tensor,
        fused_verify: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor] | None,
        torch.Tensor,
    ]:
        """Backbone forward of the first ``rows`` rows + sequential Markov
        sampling from q, in-graph.

        x_k = argmax(q_k + T * G_k), q_k = base_k + markov(x_{k-1}), which is
        a draw from softmax(q_k / T) (T = 0 rows: argmax, the greedy draft).
        G is drawn in the program from ``gumbel_state``, so no [rows, vocab]
        noise passes through HBM.
        Returns the drafts [padded_num_reqs, block_size], the hidden states,
        the q cache and, with ``fused_verify``, each cache row's temperature
        and log q(x_k) (f32). The cache is the pre-temperature draft logits
        q (bf16) and the drawn tokens, one row per (k, request) at row
        k * padded_num_reqs + request: the order the loop produces them, so
        the cache is written once, never transposed. With ``fused_verify``
        q_k is drawn from as cached (bf16), so the verify reads the
        distribution drafted from. Last comes the Gumbel state for the next
        call.
        """
        assert self.draft_model is not None
        padded_len = input_ids.shape[0]
        hidden = self.draft_model.model(
            input_ids=input_ids[:rows], positions=positions[:rows]
        )
        # Rows past `rows` belong to padding requests, whose drafts nobody
        # reads. The draws below keep the request bucket's shapes, so the same
        # noise falls on the same draft at every row count.
        if rows < padded_len:
            hidden = F.pad(hidden, (0, 0, 0, padded_len - rows))
        padded_num_reqs = padded_len // block_size
        # Position-major rows (k * padded_num_reqs + request) from the head
        # on: permuting the [rows, D] hidden costs D-wide rows, while any
        # [rows, vocab] tensor in request-major order would need a vocab-wide
        # relayout for every per-position slice below.
        valid_hidden = (
            hidden[: padded_num_reqs * block_size]
            .view(padded_num_reqs, block_size, -1)
            .transpose(0, 1)
            .reshape(padded_num_reqs * block_size, -1)
        )
        logits = self.draft_model.compute_draft_logits(valid_hidden)
        ids_3d = input_ids[: padded_num_reqs * block_size].view(
            padded_num_reqs, block_size
        )
        prev = ids_3d[:, 0]
        scale = temps + rejection_sampler.TEMPERATURE_EPS
        # Optional model capability: the loop below as one kernel, for drafts
        # drawn from q as cached.
        one_kernel = getattr(self.draft_model, "gumbel_drafts", None)
        if one_kernel is not None and fused_verify and self.draft_temp_scale == 1.0:
            drawn = one_kernel(logits, prev, temps, scale, gumbel_state)
            if drawn is not None:
                drafts, q, logq, gumbel_state = drawn
                return (
                    drafts.view(block_size, padded_num_reqs).t().to(torch.int64),
                    hidden,
                    (q, drafts),
                    (temps.repeat(block_size), logq),
                    gumbel_state,
                )
        vocab = logits.shape[-1]
        u, _, gumbel_state = uniform_draws.uniform_draws(
            gumbel_state, padded_num_reqs * block_size, vocab, 0
        )
        u = u.clamp(min=1e-20, max=1.0 - 1e-7)
        noise = -torch.log(-torch.log(u)) * temps.repeat(block_size).view(-1, 1)
        draft_tokens = []
        q_list = []
        logq_list = []
        for i in range(block_size):
            bias = self.draft_model.markov_bias(self.draft_model.markov_embed(prev))
            # Cached q is already divided by tau, so the rejection sampler's
            # softmax(q / T) is exactly the distribution sampled here.
            rows = slice(i * padded_num_reqs, (i + 1) * padded_num_reqs)
            q_i = (logits[rows].to(torch.float32) + bias.to(torch.float32)) * inv_tau
            q_list.append(q_i.to(torch.bfloat16))
            if fused_verify:
                q_i = q_list[-1].to(torch.float32)
            draft = (q_i + noise[rows]).argmax(dim=-1)
            if fused_verify:
                # log q(x) from the row already in hand: two reductions and
                # one gather, nothing [rows, vocab] is written.
                logq = torch.log_softmax(q_i / scale.view(-1, 1), dim=-1)
                logq_list.append(logq.gather(1, draft.unsqueeze(1)).squeeze(1))
            step = self.draft_model.map_draft_to_target(draft)
            draft_tokens.append(step)
            prev = step
        q_fused = None
        if fused_verify:
            q_fused = (temps.repeat(block_size), torch.cat(logq_list))
        return (
            torch.stack(draft_tokens, dim=1),
            hidden,
            (torch.cat(q_list), torch.cat(draft_tokens).to(torch.int32)),
            q_fused,
            gumbel_state,
        )

    def _finish_q_cache(self) -> None:
        """Index this step's draft logits by request id for the next verify."""
        rows: dict[str, tuple[int, int]] = {}
        qs, toks = [], []
        offset = 0
        req_ids = self.runner.input_batch.req_ids
        # One chunk's cache has a warmed shape (a draft bucket); a
        # concatenation of several does not, so it verifies unfused.
        self._q_fused = self._q_entries[0][4] if len(self._q_entries) == 1 else None
        for start, num_reqs, padded, (q, tok), _ in self._q_entries:
            # Draft k of request r is row k * padded + r of this chunk.
            for r in range(num_reqs):
                rid = req_ids[start + r]
                if rid is not None:
                    rows[rid] = (offset + r, padded)
            qs.append(q)
            toks.append(tok)
            offset += q.shape[0]
        self._q_entries = []
        self._q_rows = rows
        if not qs:
            self._q_all = self._q_tok_all = None
            return
        self._q_all = qs[0] if len(qs) == 1 else torch.cat(qs, dim=0)
        self._q_tok_all = toks[0] if len(toks) == 1 else torch.cat(toks, dim=0)

    def sampled_draft_rows(
        self,
        req_ids: list,
        draft_lengths_cpu: np.ndarray,
        draft_token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Draft logits for the verify rows of ``req_ids`` (in batch order,
        ``draft_lengths_cpu`` drafts each), aligned with ``draft_token_ids``.

        A row is valid only if its request was drafted by the last propose
        and the cached draft token equals the token being verified; invalid
        rows fall back to the greedy-draft test in the rejection sampler.
        """
        if not self.sampled_draft or self._q_all is None:
            return None
        rows = self._draft_rows(req_ids, draft_lengths_cpu, draft_token_ids.shape[0])
        has = rows >= 0
        idx = np.maximum(rows, 0).astype(np.int64)
        device = draft_token_ids.device
        idx_t = torch.from_numpy(idx).to(device)
        has_t = torch.from_numpy(has).to(device)
        rows = self._q_all.index_select(0, idx_t)
        cached = self._q_tok_all.index_select(0, idx_t)
        valid = has_t & (cached == draft_token_ids.to(torch.int32))
        if self._q_log_every > 0:
            self._q_calls += 1
            if self._q_calls % self._q_log_every == 0:
                n_has = int(has.sum())
                n_valid = int(valid.sum().item())
                logger.info(
                    "DSpark sampled-draft rows: drafted=%d cached=%d valid=%d (%.1f%%)",
                    int(sum(int(n) for n in draft_lengths_cpu[: len(req_ids)])),
                    n_has,
                    n_valid,
                    100.0 * n_valid / max(n_has, 1),
                )
        return rows, valid

    def sampled_drafts(
        self,
        req_ids: list,
        draft_lengths_cpu: np.ndarray,
        draft_token_ids: torch.Tensor,
    ) -> rejection_sampler.SampledDrafts | None:
        """The last draft's distribution for the fused verify of ``req_ids``
        (in batch order, ``draft_lengths_cpu`` drafts each), or None when the
        fused verify is off or that draft ran as several chunks."""
        if not self.fused_verify or self._q_fused is None:
            return None
        assert self._q_all is not None and self._q_tok_all is not None
        # The verify subtracts q from p row by row: a reduced draft vocabulary
        # (d2t remap) does not line up.
        assert self._q_all.shape[-1] == self.runner.vocab_size
        rows = self._draft_rows(req_ids, draft_lengths_cpu, draft_token_ids.shape[0])
        return rejection_sampler.SampledDrafts(
            self._q_all,
            *self._q_fused,
            self._q_tok_all,
            torch.from_numpy(rows).to(draft_token_ids.device),
        )

    def dummy_sampled_drafts(
        self, num_slots: int
    ) -> Iterator[rejection_sampler.SampledDrafts]:
        """Zero ``SampledDrafts`` at every shape ``sampled_drafts`` returns
        for ``num_slots`` verify slots, for the verify's warmup: one cache row
        per query token of a draft bucket, one bucket alive at a time."""
        device = self.runner.device
        for rows in self._draft_token_paddings():
            yield rejection_sampler.SampledDrafts(
                torch.zeros(
                    (rows, self.runner.vocab_size), dtype=torch.bfloat16, device=device
                ),
                torch.zeros(rows, dtype=torch.float32, device=device),
                torch.zeros(rows, dtype=torch.float32, device=device),
                torch.zeros(rows, dtype=torch.int32, device=device),
                torch.zeros(num_slots, dtype=torch.int32, device=device),
            )

    def _draft_rows(
        self, req_ids: list, draft_lengths_cpu: np.ndarray, num_slots: int
    ) -> np.ndarray:
        """The q-cache row of each of ``num_slots`` verify slots (int32), -1
        for a slot whose request the last draft did not run."""
        rows = np.full(num_slots, -1, dtype=np.int32)
        pos = 0
        for rid, n in zip(req_ids, draft_lengths_cpu):
            n = int(n)
            entry = self._q_rows.get(rid)
            if entry is not None and n > 0:
                base, stride = entry
                rows[pos : pos + n] = base + stride * np.arange(n)
            pos += n
        return rows
