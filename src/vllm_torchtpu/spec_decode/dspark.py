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

Supports greedy (argmax + optional fused Pallas Markov kernel) and
probabilistic (disjoint-noise Gumbel-max with pre-temperature draft logits
cached for Leviathan ratio rejection) fixed-block drafting.
"""

from __future__ import annotations

import torch
from vllm.config import VllmConfig
from vllm.forward_context import set_forward_context

from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import SAMPLING_EPS
from vllm_torchtpu.layers.core.attention_metadata import stage_h2d_upload
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.utils import DraftChunkInputs
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)


class DSparkProposer(DFlashProposer):
    def __init__(self, runner, vllm_config: VllmConfig):
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        hf_config = speculative_config.draft_model_config.hf_config
        hf_dict = hf_config.to_dict() if hasattr(hf_config, "to_dict") else {}

        super().__init__(runner, vllm_config)
        self._decode_samples = None
        self._d2t_scatter_index: torch.Tensor | None = None
        self._propose_probabilistic = False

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
        spec = self.speculative_config
        if (
            spec.draft_sample_method not in ("greedy", "probabilistic")
            or spec.enable_adaptive_verification
            or spec.dspark_draft_topk is not None
        ):
            raise ValueError(
                "DSpark on TPU does not support draft_sample_method="
                f"{spec.draft_sample_method!r}, enable_adaptive_verification="
                f"{spec.enable_adaptive_verification}, dspark_draft_topk="
                f"{spec.dspark_draft_topk}; only fixed-block greedy or "
                "probabilistic drafting is implemented."
            )
        self._probabilistic = spec.draft_sample_method == "probabilistic"
        if (
            self._probabilistic
            and self._draft_replicated
            and not self._draft_tp_matches_target
        ):
            raise ValueError(
                "DSpark probabilistic drafting on TPU does not support a "
                "replicated drafter (draft_tensor_parallel_size=1) with "
                "target tensor_parallel_size > 1 because per-rank draft "
                "logits are not synchronized across TP ranks."
            )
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
        if prepare is not None:
            self._decode_samples = prepare(
                tp_size=self.runner.mesh.size,
                block_size=self.block_size,
                sample_from_anchor=self.sample_from_anchor,
            )

        self._d2t_scatter_index = None
        if self._probabilistic:
            d2t = getattr(self.draft_model, "draft_id_to_target_id", None)
            if d2t is not None:
                self._d2t_scatter_index = torch.arange(
                    d2t.shape[0], device=d2t.device, dtype=torch.int64
                ) + d2t.to(torch.int64)

    def _sample_greedy_from_hidden(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        block_size: int,
    ) -> torch.Tensor:
        """Sequential greedy Markov sampling from backbone hidden states."""
        assert self.draft_model is not None
        padded_num_reqs = hidden.shape[0] // block_size
        valid_hidden = hidden[: padded_num_reqs * block_size]

        if self._decode_samples is not None:
            tokens = self._decode_samples(valid_hidden, input_ids, block_size)
            if tokens is not None:
                return tokens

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
        return torch.stack(draft_tokens, dim=1)

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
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
        return self._sample_greedy_from_hidden(hidden, input_ids, block_size), hidden

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _dspark_backbone_forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Compiled draft backbone shared across EP-DP ranks in probabilistic mode.

        All cross-DP collectives (e.g. MoE EP all-to-all) live inside
        `self.draft_model.model`. Sharing this compiled backbone across idle
        (`_dp_dummy_forward`), greedy, and probabilistic ranks keeps EP-DP
        lockstep collectives identical while each rank runs its local head.
        """
        assert self.draft_model is not None
        return self.draft_model.model(
            input_ids=input_ids,
            positions=positions,
        )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _dspark_sample_greedy(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        block_size: int,
    ) -> torch.Tensor:
        """Compiled greedy Markov head run after `_dspark_backbone_forward`."""
        return self._sample_greedy_from_hidden(hidden, input_ids, block_size)

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _dspark_sample_probabilistic(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        block_size: int,
        temperatures: torch.Tensor,
        draft_u: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compiled sequential Gumbel-max Markov head for probabilistic drafting.

        Returns `(draft_tokens, draft_logits)` where `draft_logits` are
        pre-temperature target-vocabulary logits of shape
        `[padded_num_reqs, K, target_vocab_size]` in `temperatures.dtype` so
        rejection sampling recovers `q = softmax(logits / T)` from the same
        cached logits.
        """
        assert self.draft_model is not None
        padded_num_reqs = hidden.shape[0] // block_size
        valid_hidden = hidden[: padded_num_reqs * block_size]
        logits = self.draft_model.compute_draft_logits(valid_hidden)
        logits_3d = logits.view(padded_num_reqs, block_size, logits.shape[-1])

        ids_3d = input_ids[: padded_num_reqs * block_size].view(
            padded_num_reqs, block_size
        )
        prev = ids_3d[:, 0]

        logits_dtype = temperatures.dtype
        target_vocab_size = draft_u.shape[-1]
        temps_f32 = temperatures.to(torch.float32)
        is_greedy = temps_f32 <= SAMPLING_EPS
        is_greedy_1d = is_greedy.squeeze(-1)
        safe_temp = torch.where(is_greedy, 1.0, temps_f32)
        finfo = torch.finfo(torch.float32)
        scatter_index = self._d2t_scatter_index

        draft_tokens = []
        draft_logits_steps = []
        sample_start = 0 if self.sample_from_anchor else 1
        for step_idx, i in enumerate(range(sample_start, block_size)):
            bias = self.draft_model.markov_bias(self.draft_model.markov_embed(prev))
            # Round to the cache dtype before scaling so verification reads the
            # exact logits sampled from.
            step_logits = (logits_3d[:, i] + bias).to(logits_dtype)
            if scatter_index is not None:
                full_logits = torch.full(
                    (padded_num_reqs, target_vocab_size),
                    float("-inf"),
                    dtype=logits_dtype,
                    device=step_logits.device,
                )
                step_logits = full_logits.scatter(
                    1,
                    scatter_index.unsqueeze(0).expand_as(step_logits),
                    step_logits,
                )
            draft_logits_steps.append(step_logits)

            # torch.rand on TPU produces values on the 2^-23 lattice
            # [0, 1 - 2^-23], including exact 0.0 at rate ~2^-23. Use
            # -log(-log(u)) (matching TPUModelRunner.sample_from_logits) so
            # u == 0.0 maps to the harmless negative lower tail instead of
            # clamping 0.0 -> finfo.tiny into a +87.34 upper-tail Gumbel spike.
            u = torch.clamp(draft_u[:, step_idx], min=finfo.tiny, max=1.0 - finfo.eps)
            gumbel_noise = -torch.log(-torch.log(u))
            noisy_logits = step_logits.to(torch.float32) / safe_temp + gumbel_noise
            step_ids = torch.where(
                is_greedy_1d,
                step_logits.argmax(dim=-1),
                noisy_logits.argmax(dim=-1),
            )
            draft_tokens.append(step_ids)
            prev = step_ids

        return (
            torch.stack(draft_tokens, dim=1),
            torch.stack(draft_logits_steps, dim=1),
        )

    @torch.no_grad()
    def prepare_prefill_handoff(self) -> None:
        super().prepare_prefill_handoff()
        if self._probabilistic and self.runner._draft_logits_cache is not None:
            self.runner._draft_logits_cache.store_chunks(
                self.draft_chunks or [],
                [],
                [],
                keep_existing_only=True,
            )

    def _begin_propose(self, chunks: list[DraftChunkInputs] | None) -> None:
        if not self._probabilistic or chunks is None:
            self._propose_probabilistic = False
            return
        self._propose_probabilistic = not bool(self.runner.input_batch.all_greedy)

    def _dummy_draft_forward(
        self,
        num_tokens: int,
        use_max_model_len: bool,
        sync: bool,
    ) -> None:
        if not self._probabilistic:
            super()._dummy_draft_forward(num_tokens, use_max_model_len, sync)
            return
        runner = self.runner
        input_ids, positions, query_start_loc, per_layer_attn_metadata = (
            self._prepare_dummy_draft_forward(num_tokens, use_max_model_len)
        )
        with (
            set_forward_context(
                per_layer_attn_metadata,
                self.vllm_config,
                num_tokens=num_tokens,
                num_tokens_across_dp=runner._dp_num_tokens_across_dp(num_tokens),
            ),
            set_vllm_model_wrapper_context(
                mesh=runner.mesh, vllm_config=self.vllm_config
            ),
        ):
            token_padding.mark_stage_padding(query_start_loc, num_tokens)
            hidden = self._dspark_backbone_forward(input_ids, positions)
            synchronize_tensors(hidden, wait=sync)

    def _run_draft_chunk(
        self,
        chunk: DraftChunkInputs,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self._probabilistic:
            return super()._run_draft_chunk(chunk, input_ids, positions, block_size)
        hidden = self._dspark_backbone_forward(input_ids, positions)
        if not self._propose_probabilistic:
            return self._dspark_sample_greedy(hidden, input_ids, block_size), None
        runner = self.runner
        padded_num_reqs = input_ids.shape[0] // block_size
        # Match TPUModelRunner._build_padded_sampling_params temperature dtype.
        temps_cpu = torch.ones((padded_num_reqs, 1), dtype=runner._hidden_states_dtype)
        temps_cpu[: chunk.num_reqs, 0].copy_(
            runner.input_batch.temperature_cpu_tensor[
                chunk.start_index : chunk.start_index + chunk.num_reqs
            ]
        )
        temperatures = stage_h2d_upload(runner, temps_cpu)
        k = self.speculative_config.num_speculative_tokens
        draft_u = torch.rand(
            (padded_num_reqs, k, runner.vocab_size),
            dtype=torch.float32,
            device=runner.device,
            generator=runner._get_sampling_generator(),
        )
        tokens, draft_logits = self._dspark_sample_probabilistic(
            hidden, input_ids, block_size, temperatures, draft_u
        )
        return tokens, draft_logits

    def _end_propose(
        self,
        chunks: list[DraftChunkInputs],
        draft_logits_chunks: list[torch.Tensor | None],
        discard_req_indices: list[int],
    ) -> None:
        if not self._probabilistic:
            return
        cache = self.runner._draft_logits_cache
        assert cache is not None
        cache.store_chunks(
            chunks,
            draft_logits_chunks,
            discard_req_indices,
            keep_existing_only=not self._propose_probabilistic,
        )

    @torch.no_grad()
    def precompile(self) -> None:
        super().precompile()
        if self.draft_model is None or not self._probabilistic:
            return
        runner = self.runner
        cache = runner._draft_logits_cache
        assert cache is not None
        block_size = self.block_size
        k = self.speculative_config.num_speculative_tokens
        draft_hidden_size = self.speculative_config.draft_model_config.get_hidden_size()
        # `_dspark_backbone_forward` is already warmed and synced by
        # `super().precompile()`. Warm both rank-local heads directly on dummy
        # hidden states so head precompile emits no cross-DP collectives and
        # uses constant uniform inputs like `_precompile_rejection_sampler`.
        with (
            runner._precompile_timed("dspark probabilistic heads"),
            set_vllm_model_wrapper_context(
                mesh=runner.mesh, vllm_config=self.vllm_config
            ),
        ):
            for num_tokens in self._draft_token_paddings():
                padded_num_reqs = num_tokens // block_size
                dummy_hidden = torch.zeros(
                    (num_tokens, draft_hidden_size),
                    dtype=runner._hidden_states_dtype,
                    device=runner.device,
                )
                input_ids = torch.zeros(
                    (num_tokens,), dtype=torch.int32, device=runner.device
                )
                temperatures = torch.ones(
                    (padded_num_reqs, 1),
                    dtype=runner._hidden_states_dtype,
                    device=runner.device,
                )
                draft_u = torch.full(
                    (padded_num_reqs, k, runner.vocab_size),
                    0.5,
                    dtype=torch.float32,
                    device=runner.device,
                )
                greedy_tokens = self._dspark_sample_greedy(
                    dummy_hidden, input_ids, block_size
                )
                synchronize_tensors(greedy_tokens, wait=True)
                prob_tokens, draft_logits = self._dspark_sample_probabilistic(
                    dummy_hidden, input_ids, block_size, temperatures, draft_u
                )
                synchronize_tensors((prob_tokens, draft_logits), wait=True)
                cache.precompile_write(draft_logits)
                logger.info("  -- num_tokens: %d", num_tokens)
        cache.clear()
