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

Drafts are greedy (argmax + d2t remap) by default. With
``draft_sample_method="probabilistic"`` each draft token is drawn from the
draft distribution q = softmax((base + markov(prev)) / T) at its request's
temperature T, by Gumbel-max (argmax(base + markov(prev) + T * G)); a request
at T = 0 keeps the greedy draft. Under real acceptance the pre-temperature
draft logits are kept per request until the verify, which accepts a draft x
with u * q(x) <= p(x) and resamples a rejection from max(0, p - q)
(``RejectionSampler``'s ``draft_logits``). Synthetic acceptance reads no
probabilities, so there nothing is kept and the model's fused samplers draw.
"""

from __future__ import annotations

import numpy as np
import torch
from vllm.config import VllmConfig

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import SAMPLING_EPS
from vllm_torchtpu.layers.adapter.sample.uniform_draws import (
    initial_state,
    uniform_draws,
)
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
        if spec.enable_adaptive_verification or spec.dspark_draft_topk is not None:
            raise ValueError(
                "DSpark on TPU does not support enable_adaptive_verification="
                f"{spec.enable_adaptive_verification}, dspark_draft_topk="
                f"{spec.dspark_draft_topk}; only drafting of a fixed block is "
                "implemented."
            )
        self.probabilistic = spec.draft_sample_method == "probabilistic"
        if self.probabilistic:
            if not self.sample_from_anchor:
                raise ValueError(
                    'DSpark draft_sample_method="probabilistic" needs the '
                    "dense-checkpoint layout (sample_from_anchor)."
                )
            # The instance attribute shadows the greedy compiled method that
            # DFlashProposer.propose and the precompile path call.
            self._dflash_forward_and_sample = self._probabilistic_forward_and_sample
            self._cur_chunk = None
            self._temperature: tuple | None = None
            self._dummy_temperature: dict[int, torch.Tensor] = {}
            parallel = vllm_config.parallel_config
            seed = int(vllm_config.model_config.seed or 0)
            # A key per DP rank, off the target samplers' keys
            # (`TPUModelRunner._get_shard_rng_state` takes word 0), so each
            # rank's vocabulary slice draws its own noise.
            key = int(
                initial_state(
                    seed * parallel.data_parallel_size + parallel.data_parallel_rank
                )[1]
            )
            # Dummy forwards advance it too: on the vocabulary slices an idle
            # rank still draws its slice's noise for the busy ranks' rows.
            self._draft_rng_state = torch.tensor(
                [[key, 0]], dtype=torch.int32, device=runner.device
            )
        # The ratio test needs the full draft logits, which the model's fused
        # samplers (on vocabulary slices) never form.
        self.cache_draft_logits = (
            self.probabilistic and spec.rejection_sample_method != "synthetic"
        )
        self._q_entries: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
        self._q_rows: dict[str, int] = {}
        self._q_all: torch.Tensor | None = None
        self._q_tokens: torch.Tensor | None = None
        logger.info(
            "DSpark: sample_from_anchor=%s, K=%d, draft_sample_method=%s.",
            self.sample_from_anchor,
            K,
            spec.draft_sample_method,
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
        if self.cache_draft_logits:
            if getattr(self.draft_model, "draft_id_to_target_id", None) is not None:
                raise ValueError(
                    'DSpark draft_sample_method="probabilistic" under real '
                    "acceptance needs draft logits over the target vocabulary; "
                    "this checkpoint drafts a reduced vocabulary."
                )
            logger.info(
                "DSpark probabilistic drafting under real acceptance: drafts are "
                "sampled from full draft logits, kept for the ratio test."
            )
        elif prepare is not None:
            self._decode_samples = prepare(
                tp_size=self.runner.mesh.size,
                block_size=self.block_size,
                sample_from_anchor=self.sample_from_anchor,
                probabilistic=self.probabilistic,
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
    # draft_sample_method="probabilistic"
    # ------------------------------------------------------------------ #
    def _prepare_dflash_inputs(self, chunk, *args, **kwargs):
        if self.probabilistic:
            self._cur_chunk = chunk
        return super()._prepare_dflash_inputs(chunk, *args, **kwargs)

    def propose(self, *args, **kwargs):
        if not self.cache_draft_logits:
            return super().propose(*args, **kwargs)
        self._q_entries = []
        result = super().propose(*args, **kwargs)
        self._finish_q_cache()
        return result

    def _finish_q_cache(self) -> None:
        """Index this step's draft logits by request id for the next verify."""
        rows: dict[str, int] = {}
        qs, tokens = [], []
        offset = 0
        req_ids = self.runner.input_batch.req_ids
        for start, num_reqs, q, tok in self._q_entries:
            padded, k, vocab = q.shape
            for r in range(num_reqs):
                rows[req_ids[start + r]] = offset + r * k
            qs.append(q.reshape(padded * k, vocab))
            tokens.append(tok.reshape(padded * k).to(torch.int32))
            offset += padded * k
        self._q_entries = []
        self._q_rows = rows
        if not qs:
            self._q_all = self._q_tokens = None
            return
        self._q_all = qs[0] if len(qs) == 1 else torch.cat(qs)
        self._q_tokens = tokens[0] if len(tokens) == 1 else torch.cat(tokens)

    def sampled_draft_rows(
        self,
        req_ids: list[str],
        draft_lengths_cpu: np.ndarray,
        draft_token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The draft logits of the verify slots of ``req_ids`` (in batch order,
        ``draft_lengths_cpu`` drafts each), aligned with ``draft_token_ids``,
        and which slots they are valid for: a slot whose request the last
        propose drafted and whose kept token is the one being verified."""
        if not self.cache_draft_logits or self._q_all is None:
            return None
        padded_len = draft_token_ids.shape[0]
        index = np.zeros(padded_len, dtype=np.int64)
        kept = np.zeros(padded_len, dtype=np.bool_)
        pos = 0
        for rid, n in zip(req_ids, draft_lengths_cpu):
            n = int(n)
            base = self._q_rows.get(rid)
            if base is not None and n > 0:
                index[pos : pos + n] = base + np.arange(n)
                kept[pos : pos + n] = True
            pos += n
        device = draft_token_ids.device
        index_t = torch.from_numpy(index).to(device)
        rows = self._q_all.index_select(0, index_t)
        tokens = self._q_tokens.index_select(0, index_t)
        valid = torch.from_numpy(kept).to(device) & (
            tokens == draft_token_ids.to(torch.int32)
        )
        return rows, valid

    def _chunk_temperature(self, chunk, padded_num_reqs: int) -> torch.Tensor:
        """[padded_num_reqs] float32 temperature of each draft row's request
        (0 for a greedy request and for padding rows)."""
        if chunk is None:
            # A dummy forward (precompile, lockstep replay): its draws are
            # discarded.
            zeros = self._dummy_temperature.get(padded_num_reqs)
            if zeros is None:
                zeros = torch.zeros(
                    padded_num_reqs, dtype=torch.float32, device=self.runner.device
                )
                self._dummy_temperature[padded_num_reqs] = zeros
            return zeros
        start, num_reqs = chunk.start_index, chunk.num_reqs
        temperature = self.runner.input_batch.temperature_cpu_tensor.numpy()[
            start : start + num_reqs
        ]
        key = (padded_num_reqs, temperature.tobytes())
        cached = self._temperature
        if cached is not None and cached[0] == key:
            return cached[2]
        host = np.zeros(padded_num_reqs, dtype=np.float32)
        host[:num_reqs] = np.where(temperature <= SAMPLING_EPS, 0.0, temperature)
        host_tensor = torch.from_numpy(host)
        # The host tensor stays referenced: the upload reads it asynchronously.
        device = host_tensor.to(self.runner.device, non_blocking=True)
        self._temperature = (key, host_tensor, device)
        return device

    def _probabilistic_forward_and_sample(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        chunk, self._cur_chunk = self._cur_chunk, None
        temperature = self._chunk_temperature(chunk, input_ids.shape[0] // block_size)
        tokens, hidden, self._draft_rng_state, q = self._sampled_forward_and_sample(
            input_ids, positions, block_size, temperature, self._draft_rng_state
        )
        if chunk is not None and q is not None:
            self._q_entries.append((chunk.start_index, chunk.num_reqs, q, tokens))
        return tokens, hidden

    @compile_draft_model_call
    def _sampled_forward_and_sample(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
        temperature: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """`_dflash_forward_and_sample` with each request's block drawn from
        its draft distribution at its ``temperature`` ([padded_num_reqs]
        float32) from the draw ``state`` ([1, 2] int32 key and counter).
        Returns the tokens, the hidden states, the next state and, with
        ``cache_draft_logits``, the pre-temperature draft logits
        [padded_num_reqs, block_size, vocab] the tokens were drawn from."""
        assert self.draft_model is not None
        hidden = self.draft_model.model(
            input_ids=input_ids,
            positions=positions,
        )

        padded_num_reqs = hidden.shape[0] // block_size
        valid_hidden = hidden[: padded_num_reqs * block_size]

        if self._decode_samples is not None:
            out = self._decode_samples(
                valid_hidden, input_ids, block_size, temperature, state
            )
            if out is not None:
                tokens, state = out
                return tokens, hidden, state, None

        logits = self.draft_model.compute_draft_logits(valid_hidden)
        vocab = logits.shape[-1]
        logits_3d = logits.view(padded_num_reqs, block_size, vocab)
        key, counter = state[0, 0], state[0, 1]
        tiny, eps = torch.finfo(torch.float32).tiny, torch.finfo(torch.float32).eps
        row_temperature = temperature.view(padded_num_reqs, 1)

        ids_3d = input_ids[: padded_num_reqs * block_size].view(
            padded_num_reqs, block_size
        )
        prev = ids_3d[:, 0]
        draft_tokens, draft_logits = [], []
        for i in range(block_size):
            bias = self.draft_model.markov_bias(self.draft_model.markov_embed(prev))
            q = logits_3d[:, i] + bias
            # One slot's noise at a time: a [rows, vocab] float32 buffer.
            draws, _, _ = uniform_draws(
                torch.stack(
                    [key, counter, key ^ 0x5BD1E995, counter ^ (0x27D4EB2F + i)]
                ),
                padded_num_reqs,
                vocab,
                0,
            )
            gumbel = -torch.log(-torch.log(draws.clamp(min=tiny, max=1.0 - eps)))
            step = self.draft_model.map_draft_to_target(
                (q.to(torch.float32) + row_temperature * gumbel).argmax(dim=-1)
            )
            draft_tokens.append(step)
            draft_logits.append(q)
            prev = step
        next_state = torch.stack([key, counter + 1]).view(1, 2)
        kept = torch.stack(draft_logits, dim=1) if self.cache_draft_logits else None
        return torch.stack(draft_tokens, dim=1), hidden, next_state, kept
