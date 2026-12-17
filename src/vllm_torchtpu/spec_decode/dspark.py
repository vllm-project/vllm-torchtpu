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

import numpy as np
import torch
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.forward_context import set_forward_context

from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import SAMPLING_EPS
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.utils import DraftChunkInputs
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _pad_draft_logits_table(
    chunk_logits: torch.Tensor, total_rows: int
) -> torch.Tensor:
    """Flatten `[padded_reqs, K, V]` and pad to `[max_reqs * K + 1, V]`.

    The trailing row serves as an immutable zero sink for lookups without
    cached draft logits.
    """
    flat = chunk_logits.reshape(-1, chunk_logits.shape[-1])
    rows = flat.shape[0]
    if rows >= total_rows:
        return torch.cat((flat[: total_rows - 1], torch.zeros_like(flat[:1])), dim=0)
    return F.pad(flat, (0, 0, 0, total_rows - rows), value=0.0)


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _expand_draft_logits_table(
    flat_table: torch.Tensor, capacity: int, k: int
) -> torch.Tensor:
    """Expand `[capacity * K + 1, V]` to `[capacity + 2, K, V]`.

    Slot `capacity` stays zero as the lookup sink; slot `capacity + 1` is a
    scratch sink that absorbs padding rows during multi-chunk scatter.
    """
    live = flat_table[: capacity * k].reshape(capacity, k, flat_table.shape[-1])
    return F.pad(live, (0, 0, 0, 0, 0, 2), value=0.0)


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _scatter_draft_logits_chunk(
    table: torch.Tensor,
    dst_slots: torch.Tensor,
    chunk_logits: torch.Tensor,
) -> torch.Tensor:
    return table.index_copy(0, dst_slots, chunk_logits)


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _finalize_draft_logits_table(
    table: torch.Tensor, capacity: int, k: int
) -> torch.Tensor:
    vocab_size = table.shape[-1]
    return table[: capacity + 1].reshape((capacity + 1) * k, vocab_size)[
        : capacity * k + 1
    ]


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

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _dspark_forward_and_sample_probabilistic(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
        temperatures: torch.Tensor,
        draft_u: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Backbone forward + sequential Gumbel-max Markov sampling, in-graph.

        Returns `(draft_tokens, draft_logits, hidden)` where `draft_logits` are
        pre-temperature target-vocabulary logits of shape
        `[padded_num_reqs, K, target_vocab_size]` in `temperatures.dtype` so
        rejection sampling recovers the exact same `q = softmax(logits / T)`.
        """
        assert self.draft_model is not None
        hidden = self.draft_model.model(
            input_ids=input_ids,
            positions=positions,
        )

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

            u = torch.clamp(draft_u[:, step_idx], min=finfo.tiny, max=1.0 - finfo.eps)
            # Draw the winning positive tail from u -> 0 to keep full fp32 resolution.
            gumbel_noise = -torch.log(-torch.log1p(-u).clamp(max=-finfo.tiny))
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
            hidden,
        )

    @torch.no_grad()
    def prepare_prefill_handoff(self) -> None:
        super().prepare_prefill_handoff()
        if self._probabilistic:
            self.runner._pending_draft_logits = None

    def _begin_propose(self, chunks: list[DraftChunkInputs] | None) -> None:
        if not self._probabilistic or chunks is None:
            self._propose_probabilistic = False
            return
        self._propose_probabilistic = not bool(self.runner.input_batch.all_greedy)

    def _run_draft_chunk(
        self,
        chunk: DraftChunkInputs,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self._propose_probabilistic:
            return super()._run_draft_chunk(chunk, input_ids, positions, block_size)
        runner = self.runner
        padded_num_reqs = input_ids.shape[0] // block_size
        # Match TPUModelRunner._build_padded_sampling_params temperature dtype.
        logits_dtype = getattr(runner, "_logits_dtype", runner._hidden_states_dtype)
        temps_cpu = torch.ones(padded_num_reqs, dtype=logits_dtype)
        temps_cpu[: chunk.num_reqs].copy_(
            runner.input_batch.temperature_cpu_tensor[
                chunk.start_index : chunk.start_index + chunk.num_reqs
            ]
        )
        temperatures = temps_cpu.unsqueeze(1).to(runner.device, non_blocking=True)
        k = self.speculative_config.num_speculative_tokens
        draft_u = torch.rand(
            (padded_num_reqs, k, runner.vocab_size),
            dtype=torch.float32,
            device=runner.device,
            generator=runner._get_sampling_generator(),
        )
        tokens, draft_logits, _ = self._dspark_forward_and_sample_probabilistic(
            input_ids, positions, block_size, temperatures, draft_u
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
        runner = self.runner
        req_ids = runner.input_batch.req_ids
        all_batch_ids = {
            req_ids[chunk.start_index + r]
            for chunk in chunks
            for r in range(chunk.num_reqs)
            if req_ids[chunk.start_index + r] is not None
        }
        pending = runner._pending_draft_logits
        existing_map, existing_table = pending if pending is not None else ({}, None)
        surviving = {
            rid: slot for rid, slot in existing_map.items() if rid not in all_batch_ids
        }
        live_requests = getattr(runner, "requests", None)
        if isinstance(live_requests, dict):
            surviving = {
                rid: slot for rid, slot in surviving.items() if rid in live_requests
            }

        if not self._propose_probabilistic:
            runner._pending_draft_logits = (
                (surviving, existing_table)
                if surviving and existing_table is not None
                else None
            )
            return

        discard_set = set(discard_req_indices)
        proposed_rows: list[tuple[str, int, int]] = []
        for chunk_idx, chunk in enumerate(chunks):
            for row_idx in range(chunk.num_reqs):
                batch_idx = chunk.start_index + row_idx
                if batch_idx in discard_set:
                    continue
                req_id = req_ids[batch_idx]
                if req_id is not None:
                    proposed_rows.append((req_id, chunk_idx, row_idx))

        if not proposed_rows:
            runner._pending_draft_logits = (
                (surviving, existing_table)
                if surviving and existing_table is not None
                else None
            )
            return

        capacity = runner.max_num_reqs
        k = self.speculative_config.num_speculative_tokens
        if not surviving and len(chunks) == 1:
            chunk_logits = draft_logits_chunks[0]
            assert chunk_logits is not None
            flat_table = _pad_draft_logits_table(chunk_logits, capacity * k + 1)
            new_map = {rid: row_idx for rid, _, row_idx in proposed_rows}
            runner._pending_draft_logits = (new_map, flat_table)
            return

        used_slots = set(surviving.values())
        free_slots = [s for s in range(capacity) if s not in used_slots]
        assert len(free_slots) >= len(proposed_rows), (
            f"Draft logits cache overflow: {len(surviving)} surviving + "
            f"{len(proposed_rows)} proposed > capacity {capacity}"
        )
        new_map = dict(surviving)
        per_chunk_assignments: list[list[tuple[int, int]]] = [
            [] for _ in range(len(chunks))
        ]
        for (req_id, chunk_idx, row_idx), slot in zip(proposed_rows, free_slots):
            new_map[req_id] = slot
            per_chunk_assignments[chunk_idx].append((row_idx, slot))

        if surviving and existing_table is not None:
            table_3d = _expand_draft_logits_table(existing_table, capacity, k)
        else:
            first_logits = next(c for c in draft_logits_chunks if c is not None)
            table_3d = torch.zeros(
                (capacity + 2, k, first_logits.shape[-1]),
                dtype=first_logits.dtype,
                device=first_logits.device,
            )
        scratch_slot = capacity + 1
        for chunk_logits, assignments in zip(
            draft_logits_chunks, per_chunk_assignments
        ):
            if chunk_logits is None or not assignments:
                continue
            dst_slots = np.full(chunk_logits.shape[0], scratch_slot, dtype=np.int64)
            for row_idx, slot in assignments:
                dst_slots[row_idx] = slot
            dst_slots_tpu = torch.from_numpy(dst_slots).to(
                chunk_logits.device, non_blocking=True
            )
            table_3d = _scatter_draft_logits_chunk(
                table_3d, dst_slots_tpu, chunk_logits
            )
        runner._pending_draft_logits = (
            new_map,
            _finalize_draft_logits_table(table_3d, capacity, k),
        )

    @torch.no_grad()
    def precompile(self) -> None:
        super().precompile()
        if self.draft_model is None or not self._probabilistic:
            return
        runner = self.runner
        capacity = runner.max_num_reqs
        k = self.speculative_config.num_speculative_tokens
        vocab_size = runner.vocab_size
        logits_dtype = getattr(runner, "_logits_dtype", runner._hidden_states_dtype)
        table_3d = torch.zeros(
            (capacity + 2, k, vocab_size), dtype=logits_dtype, device=runner.device
        )
        with runner._precompile_timed("dspark probabilistic drafter"):
            for num_tokens in self._draft_token_paddings():
                draft_logits = self._dummy_probabilistic_draft_forward(
                    num_tokens=num_tokens, use_max_model_len=True, sync=True
                )
                if runner.most_model_len is not None:
                    self._dummy_probabilistic_draft_forward(
                        num_tokens=num_tokens, use_max_model_len=False, sync=True
                    )
                padded = _pad_draft_logits_table(draft_logits, capacity * k + 1)
                synchronize_tensors(padded, wait=True)
                dst_slots = torch.full(
                    (draft_logits.shape[0],),
                    capacity + 1,
                    dtype=torch.int64,
                    device=runner.device,
                )
                scattered = _scatter_draft_logits_chunk(
                    table_3d, dst_slots, draft_logits
                )
                synchronize_tensors(scattered, wait=True)
            finalized = _finalize_draft_logits_table(table_3d, capacity, k)
            expanded = _expand_draft_logits_table(finalized, capacity, k)
            synchronize_tensors((finalized, expanded), wait=True)
        runner._pending_draft_logits = None

    def _dummy_probabilistic_draft_forward(
        self, num_tokens: int, use_max_model_len: bool, sync: bool
    ) -> torch.Tensor:
        runner = self.runner
        block_size = self.block_size
        padded_num_reqs = num_tokens // block_size
        input_ids = torch.zeros((num_tokens,), dtype=torch.int32).to(runner.device)
        positions = torch.zeros((num_tokens,), dtype=torch.int32).to(runner.device)
        query_start_loc = torch.zeros(
            padded_num_reqs + 1, dtype=torch.int32, device=runner.device
        )
        seq_lens = torch.zeros(padded_num_reqs, dtype=torch.int32, device=runner.device)
        request_distribution = torch.zeros(3, dtype=torch.int32, device=runner.device)
        per_layer_attn_metadata = self._build_attn_metadata_for_draft(
            num_reqs=0,
            start_index=0,
            use_max_model_len=use_max_model_len,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            request_distribution=request_distribution,
            position_ids_override=positions,
            padded_num_reqs=padded_num_reqs,
        )
        k = self.speculative_config.num_speculative_tokens
        logits_dtype = getattr(runner, "_logits_dtype", runner._hidden_states_dtype)
        temperatures = torch.ones(
            (padded_num_reqs, 1), dtype=logits_dtype, device=runner.device
        )
        draft_u = torch.full(
            (padded_num_reqs, k, runner.vocab_size),
            0.5,
            dtype=torch.float32,
            device=runner.device,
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
            tokens, draft_logits, _ = self._dspark_forward_and_sample_probabilistic(
                input_ids, positions, block_size, temperatures, draft_u
            )
            synchronize_tensors((tokens, draft_logits), wait=sync)
        return draft_logits
