# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.spec_decode.ngram_proposer import NgramProposer

from vllm_torchtpu import envs
from vllm_torchtpu.runner.tpu_runner_async_output import (
    draft_positions_from_padded_indices,
)
from vllm_torchtpu.spec_decode.dflash import DFlashProposer

if TYPE_CHECKING:
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

# Smallest row count of the coarse verify ladder: one request's 1 + K window
# at K = 7.
COARSE_PAD_MIN_ROWS = 8


def coarse_pad_enabled() -> bool:
    """TPU_SPEC_VERIFY_COARSE_PAD; off by default.

    Pads a verify chunk's logits rows (`padded_logits_length`, the length of
    every verify-row tensor) to `coarse_verify_paddings` instead of the token
    buckets, so the verify and sampler programs, which are compiled once per
    (rows, padded_num_reqs) pair, do not multiply with
    TPU_TOKEN_BUCKET_EXTRA. The backbone keeps the token buckets.
    """
    return bool(envs.TPU_SPEC_VERIFY_COARSE_PAD)


def coarse_verify_paddings(token_paddings: list[int], max_rows: int) -> list[int]:
    """The coarse verify-row ladder: powers of two from COARSE_PAD_MIN_ROWS
    below the token bucket that covers a full batch of verify windows
    (`max_rows`), that bucket, then the token buckets above it.

    The top of the ladder is the token bucket the fine path pads a full batch
    to, so the largest verify programs and the structured-output target
    bitmask (sized to that bucket) are unchanged. Buckets above it are only
    reachable when a chunk holds more rows than max_num_reqs * (1 + K)."""
    from vllm_torchtpu.runner.tpu_runner import _get_padded_token_len

    pads = sorted(token_paddings)
    cap = _get_padded_token_len(pads, min(max_rows, pads[-1]))
    ladder = []
    rows = COARSE_PAD_MIN_ROWS
    while rows < cap:
        ladder.append(rows)
        rows *= 2
    ladder.append(cap)
    ladder += [p for p in pads if p > cap]
    return ladder


def verify_logits_paddings(runner: Any) -> list[int]:
    """The row counts a verify chunk's logits rows are padded to: the token
    buckets, or the coarse ladder under TPU_SPEC_VERIFY_COARSE_PAD
    (`runner._spec_verify_coarse_pad`)."""
    pads = list(runner.num_tokens_paddings)
    if getattr(runner, "_spec_verify_coarse_pad", False) is not True:
        return pads
    k = runner.speculative_config.num_speculative_tokens
    return coarse_verify_paddings(pads, runner.max_num_reqs * (1 + k))


@dataclass
class SpecDecodeMetadata:
    """Metadata for speculative decoding on Torch/TPU, containing all
    necessary indices.
    """

    # [padded_logits_length] draft token id validated at each
    # target_logits_indices slot. None only while deferred (see
    # `deferred_draft_token_ids_cpu`).
    draft_token_ids: torch.Tensor | None
    # [padded_num_reqs] per-request draft-token count (device copy).
    draft_lengths: torch.Tensor
    # [num_reqs] per-request draft-token count (host copy, unpadded).
    draft_lengths_cpu: np.ndarray
    # [padded_logits_length] row into this step's logits/hidden-states for each draft
    # token being validated.
    target_logits_indices: torch.Tensor
    # [padded_num_reqs] row into this step's logits/hidden-states for each request's
    # bonus (last sampled) token.
    bonus_logits_indices: torch.Tensor
    # [padded_logits_length] row into the input batch for every draft + bonus
    # position the target model forward needs logits for.
    final_logits_indices: torch.Tensor
    # [padded_logits_length] request index each position belongs to; padding
    # uses the out-of-range sentinel num_reqs (not 0).
    segment_ids: torch.Tensor
    # [padded_logits_length] within-request draft-slot index of each position.
    group_indices: torch.Tensor
    # Host copy of draft_token_ids when its upload was deferred: under async
    # scheduling execute_model re-sources the drafts from the device and
    # uploads this only for a chunk with nothing substituted.
    deferred_draft_token_ids_cpu: np.ndarray | None = None
    # Synthetic one-row verify (`TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY`): per
    # request (accepted count, rejected draft token or -1), decided before the
    # LM head; the step's logits then hold one row per request.
    synthetic_verify: tuple[torch.Tensor, torch.Tensor] | None = None
    # This rank's TP rank (int32 [1]) when the synthetic verify's logits hold
    # only this rank's block of the request rows (`_synthetic_verify_logits`).
    synthetic_row_rank: torch.Tensor | None = None
    # TPU_SAMPLER_SHARD_LAYOUT: the head's (shard width, vocab) when the
    # synthetic verify's logits are the gathered vocab shards ``[tp, rows,
    # padded shard]`` rather than ``[rows, vocab]``.
    synthetic_shards: tuple[int, int] | None = None
    # TPU_SPEC_SYNTHETIC_HEAD_FUSION: the chunk's rejection output, already
    # sampled by the fused verify head in execute_model.
    synthetic_output: torch.Tensor | None = None
    # TPU_SPEC_VERIFY_ROW_SPLIT_HEAD: this rank's block of the bonus rows'
    # logits; the chunk's logits are then this rank's block of the target
    # rows (`compute_verify_logit_rows`).
    split_bonus_logits: torch.Tensor | None = None
    # TPU_SPEC_VERIFY_ROW_SPLIT_HEAD_TOPP_KERNEL: the top-p kernel samples
    # the chunk's target block (no request sets top-k).
    split_topp_kernel: bool = False
    # TPU_SPEC_VERIFY_COARSE_PAD: the row count the token buckets pad this
    # chunk's verify rows to (padded_logits_length is the coarse one). Eager
    # uniforms over the verify rows are drawn at this length and zero-padded,
    # so the sampling generator's stream is the same as without the switch.
    # None: padded_logits_length is the token-bucket length.
    rng_rows: int | None = None
    # TPU_SPEC_VERIFY_COARSE_PAD: final_logits_indices cut to rng_rows. A verify
    # chunk that computes logits for every row (no one-row verify) runs the
    # LM head on these and pads the logits, because the LM head's per-row
    # results are not bitwise stable across row counts on TPU.
    fine_logits_indices: torch.Tensor | None = None
    # TPU_SPEC_DRAFT_EXTRACT_FIXED_SHAPE: [padded_logits_length] row of the
    # input batch each draft_token_ids slot reads, i.e. the host copy of
    # final_logits_indices[target_logits_indices + 1] (padded slots included,
    # clamped like a device gather). None when the switch is off.
    draft_positions_cpu: np.ndarray | None = None

    def upload_deferred_draft_token_ids(self, device: torch.device) -> torch.Tensor:
        assert self.deferred_draft_token_ids_cpu is not None
        return torch.from_numpy(self.deferred_draft_token_ids_cpu).to(
            device, non_blocking=True
        )


class SpeculativeDecodingManager:
    """Manages speculative decoding operations, including draft proposal and
    metadata generation.
    """

    def __init__(self, runner: TPUModelRunner):
        self.runner = runner
        # Cached draft tokens.
        self._draft_token_ids: list[list[int]] | None = None
        # For async-scheduling: in-flight D2H copy of drafts on device,
        # as (per-chunk cpu tensors, per-chunk real row counts, ready_event,
        # req_ids snapshot). See stage_draft_token_ids_for_host.
        self._staged_draft_copy: (
            tuple[list[torch.Tensor], list[int], torch.Event | None, list[str]] | None
        ) = None
        self.spec_token_ids: dict[str, list[int]] = {}
        # Content-keyed cache for get_spec_decode_metadata: 7 of its 8 device
        # tensors are pure functions of (num_draft_tokens,
        # cu_num_scheduled_tokens, padded_num_reqs), which repeat every decode
        # step at steady state. Only draft_token_ids carries per-step values.
        self._meta_cache_key: tuple | None = None
        self._meta_cache: SpecDecodeMetadata | None = None
        # (logits_indices, target_logits_indices, padded_logits_length) from
        # the cached build — needed to re-extract draft_token_ids on a hit.
        self._meta_cache_np: tuple[np.ndarray, np.ndarray, int, int | None] | None = (
            None
        )

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        if self._staged_draft_copy is not None:
            # For async scheduling: the engine only asks when a step carries
            # structured-output requests, to swap real drafts into the
            # deferred grammar-bitmask computation.
            drafts_cpu, real_lens, ready_event, req_ids = self._staged_draft_copy
            self._staged_draft_copy = None
            if ready_event is not None:
                ready_event.synchronize()
            # Trim each bucketed chunk to its real rows on the host.
            rows = [t[:n] for t, n in zip(drafts_cpu, real_lens)]
            merged = rows[0] if len(rows) == 1 else torch.cat(rows, dim=0)
            return DraftTokenIds(req_ids, merged.tolist())
        if self._draft_token_ids is None:
            return None
        num_reqs = self.runner.input_batch.num_reqs
        req_ids = self.runner.input_batch.req_ids[:num_reqs]
        draft_token_ids = self._draft_token_ids
        self._draft_token_ids = None
        return DraftTokenIds(req_ids, draft_token_ids)

    def stage_draft_token_ids_for_host(
        self,
        drafts: torch.Tensor | list[torch.Tensor],
        real_lens: list[int] | None = None,
    ) -> None:
        """Starts a non-blocking D2H copy of drafts on device.

        Async scheduling keeps drafts on device (return_device=True), but the
        deferred grammar-bitmask path still needs a host copy via
        take_draft_token_ids(). Launching the copy here enqueues it before
        the next step's forward, so take only waits for the copy itself.
        Note that req_ids must be snapshotted now because take_draft_token_ids()
        is called after the next step's execute_model mutates input_batch.

        `drafts` is either one exact `[num_reqs, K]` tensor (eagle3) or one
        bucketed `[rows, K]` tensor per chunk with `real_lens` giving each
        chunk's real request count (bucketed-draft proposer, dflash/dspark).
        Padded chunks are copied whole and trimmed on the host, so the copy's
        shapes stay bucketed.
        """
        num_reqs = self.runner.input_batch.num_reqs
        if isinstance(drafts, torch.Tensor):
            assert drafts.shape[0] == num_reqs, (
                f"drafts rows {drafts.shape[0]} != num_reqs {num_reqs}"
            )
            chunks = [drafts]
            lens = [num_reqs]
        else:
            chunks = list(drafts)
            lens = [int(n) for n in real_lens or ()]
        req_ids = list(self.runner.input_batch.req_ids[:num_reqs])
        drafts_cpu = [t.to("cpu", non_blocking=True) for t in chunks]
        ready_event = None
        if chunks[0].device.type != "cpu":
            ready_event = torch.tpu.Event()
            ready_event.record()
        self._staged_draft_copy = (drafts_cpu, lens, ready_event, req_ids)

    def propose_draft_token_ids(
        self,
        sampled_token_ids: list[list[int]] | None,
        discard_sampled_tokens_req_indices: list[int] | None = None,
        num_rejected_tokens_np: np.ndarray | None = None,
        scheduler_output=None,
        return_device: bool = False,
        next_tokens_per_chunk: list[torch.Tensor] | None = None,
        device_seed: torch.Tensor | list[torch.Tensor] | None = None,
    ) -> torch.Tensor | list[torch.Tensor] | None:
        """Proposes draft token IDs based on the speculative decoding method.

        The single dispatch point for all draft proposing. eagle3 is called
        once per step from ``sample_tokens`` (sync AND async), seeded on-device
        from either ``next_tokens_per_chunk`` (spec verify step) or
        ``device_seed`` (prefill / non-spec step); ``return_device`` — the
        scheduling mode — only selects the return form (async: raw device
        tensor for the substitution assemblers; sync: host list cached for
        ``take_draft_token_ids``). ngram has no device path and passes
        host-materialized ``sampled_token_ids`` from the sync block instead.
        See ``Eagle3Proposer.propose`` for what each seed kwarg means.

        Args:
          sampled_token_ids: Host token IDs sampled in the previous step
            (ngram, and the eagle3 host-seed path kept for standalone/unit-test
            use); None/[] when seeding from device via
            next_tokens_per_chunk/device_seed.
          discard_sampled_tokens_req_indices: Request indices whose sampled
            tokens should be discarded (partial-prefill case).
          num_rejected_tokens_np: Per-request count of draft tokens rejected
            this step (host-seed path only; the device paths derive this
            on-device).
          scheduler_output: vLLM SchedulerOutput; carries the per-step spec
            token budget for ngram and the partial-prefill next-token lookup
            for eagle3.
          return_device: return the device drafts instead of caching a host
            list: one exact ``[num_reqs, K]`` tensor (eagle3) or one bucketed
            tensor per chunk (bucketed-draft proposers).
          next_tokens_per_chunk: on-device rejection-sampler output (spec
            verify step).
          device_seed: on-device just-sampled tokens (prefill / non-spec
            step): a flat batch tensor, or one bucketed tensor per chunk.

        Returns:
          The raw device drafts when return_device=True; otherwise None (the
          host list is cached in self._draft_token_ids).
        """
        num_reqs = self.runner.input_batch.num_reqs
        # Device-seeded / device-returning draft proposing is eagle3-only
        # (mirrors the tpu-inference reference's
        # `if async_scheduling: assert use_eagle()` guard; vLLM's config
        # validation also rejects ngram+async at engine construction).
        if (
            return_device
            or next_tokens_per_chunk is not None
            or device_seed is not None
        ):
            assert self.runner._is_async_drafter, (
                "device-seeded draft proposing is only supported with an async drafter"
            )
        assert self.runner.speculative_config is not None
        if self.runner.speculative_config.method == "ngram":
            assert isinstance(self.runner.drafter, NgramProposer)
            assert sampled_token_ids is not None
            assert scheduler_output is not None
            self._draft_token_ids = self.runner.drafter.propose(
                scheduler_output.num_spec_tokens_to_schedule,
                sampled_token_ids[:num_reqs],
                self.runner.input_batch.num_tokens_no_spec,
                self.runner.input_batch.token_ids_cpu,
            )
            return None
        elif self.runner._is_async_drafter:
            drafter = self.runner._async_drafter
            sampled = (
                sampled_token_ids[:num_reqs] if sampled_token_ids else sampled_token_ids
            )
            discard = discard_sampled_tokens_req_indices or []
            if isinstance(drafter, DFlashProposer):
                # Bucketed drafters take one seed tensor per chunk.
                assert device_seed is None or isinstance(device_seed, list)
                result = drafter.propose(
                    sampled,
                    discard,
                    num_rejected_tokens_np,
                    scheduler_output,
                    return_device=return_device,
                    next_tokens_per_chunk=next_tokens_per_chunk,
                    device_seed=device_seed,
                )
            else:
                assert device_seed is None or isinstance(device_seed, torch.Tensor)
                result = drafter.propose(
                    sampled,
                    discard,
                    num_rejected_tokens_np,
                    scheduler_output,
                    return_device=return_device,
                    next_tokens_per_chunk=next_tokens_per_chunk,
                    device_seed=device_seed,
                )
            if return_device:
                assert isinstance(result, torch.Tensor | list)
                return result
            assert isinstance(result, list)
            self._draft_token_ids = cast("list[list[int]]", result)
            return None
        else:
            raise NotImplementedError(
                "Speculative decoding method "
                f"'{self.runner.speculative_config.method}' is not supported."
            )

    def get_spec_decode_metadata(
        self,
        num_draft_tokens: np.ndarray,
        cu_num_scheduled_tokens: np.ndarray,
        padded_num_reqs: int,
        defer_draft_token_ids: bool = False,
    ) -> SpecDecodeMetadata:
        """Calculates indices for speculative decoding forward pass and
        rejection sampling.

        Args:
          num_draft_tokens: The number of draft tokens for each request.
          cu_num_scheduled_tokens: The cumulative number of scheduled tokens.
          padded_num_reqs: The padded number of requests.
          defer_draft_token_ids: Leave `draft_token_ids` None and keep its
            host copy in `deferred_draft_token_ids_cpu` instead of uploading
            it; the caller fills it in.

        Returns:
          A SpecDecodeMetadata object containing the necessary indices for
          speculative decoding.
        """
        cache_key = (
            num_draft_tokens.tobytes(),
            cu_num_scheduled_tokens.tobytes(),
            padded_num_reqs,
        )
        if cache_key == self._meta_cache_key:
            assert self._meta_cache is not None
            assert self._meta_cache_np is not None
            logits_indices, target_logits_indices, padded_logits_length, rng_rows = (
                self._meta_cache_np
            )
            # draft_token_ids depends on this step's input_ids_cpu content —
            # always re-extracted and re-transferred.
            all_token_ids = self.runner.input_ids_cpu.numpy()
            draft_token_ids = all_token_ids[logits_indices[target_logits_indices + 1]]
            padded_draft_token_ids = np.zeros(padded_logits_length, dtype=np.int32)
            padded_draft_token_ids[: draft_token_ids.shape[0]] = draft_token_ids
            return SpecDecodeMetadata(
                draft_token_ids=(
                    None
                    if defer_draft_token_ids
                    else torch.from_numpy(padded_draft_token_ids).to(
                        self.runner.device, non_blocking=True
                    )
                ),
                draft_lengths=self._meta_cache.draft_lengths,
                draft_lengths_cpu=self._meta_cache.draft_lengths_cpu,
                target_logits_indices=self._meta_cache.target_logits_indices,
                bonus_logits_indices=self._meta_cache.bonus_logits_indices,
                final_logits_indices=self._meta_cache.final_logits_indices,
                segment_ids=self._meta_cache.segment_ids,
                group_indices=self._meta_cache.group_indices,
                deferred_draft_token_ids_cpu=(
                    padded_draft_token_ids if defer_draft_token_ids else None
                ),
                rng_rows=rng_rows,
                fine_logits_indices=self._meta_cache.fine_logits_indices,
                draft_positions_cpu=self._meta_cache.draft_positions_cpu,
            )

        # [num_reqs]
        num_sampled_tokens = num_draft_tokens + 1

        # Step 1. cu_num_sampled_tokens
        cu_num_sampled_tokens = np.cumsum(num_sampled_tokens)

        arange_cpu_np = self.runner.arange_np

        arange = np.concatenate([arange_cpu_np[:n] for n in num_sampled_tokens])

        # Step 2. logits_indices for all tokens (draft + target)
        logits_indices = np.repeat(
            cu_num_scheduled_tokens - num_sampled_tokens, num_sampled_tokens
        )

        # Step 3. actual indices in the input batch
        logits_indices += arange

        # Compute the bonus logits indices.
        bonus_logits_indices = cu_num_sampled_tokens - 1

        # Compute the target logits indices
        target_logits_indices = np.repeat(
            cu_num_sampled_tokens - num_sampled_tokens, num_draft_tokens
        )

        arange_draft = np.concatenate([arange_cpu_np[:n] for n in num_draft_tokens])
        target_logits_indices += arange_draft

        # The host indexing just below and the async device path both read
        # logits_indices[target_logits_indices + 1], the bonus slot must stay
        # within the verified tokens.
        assert (
            target_logits_indices.size == 0
            or int(target_logits_indices.max()) + 1 < logits_indices.shape[0]
        ), (
            f"draft bonus index {int(target_logits_indices.max()) + 1} >= "
            f"logits_indices length {logits_indices.shape[0]}"
        )

        # Compute the draft token ids for validation.
        all_token_ids = self.runner.input_ids_cpu.numpy()
        draft_token_ids = all_token_ids[logits_indices[target_logits_indices + 1]]

        # Padding
        from vllm_torchtpu.runner.tpu_runner import _get_padded_token_len

        padded_logits_length = _get_padded_token_len(
            self.runner.num_tokens_paddings, logits_indices.shape[0]
        )
        rng_rows = None
        if getattr(self.runner, "_spec_verify_coarse_pad", False) is True:
            fine_length = padded_logits_length
            padded_logits_length = _get_padded_token_len(
                verify_logits_paddings(self.runner), logits_indices.shape[0]
            )
            if padded_logits_length != fine_length:
                rng_rows = fine_length

        padded_logits_indices = np.zeros(padded_logits_length, dtype=np.int32)
        padded_logits_indices[: logits_indices.shape[0]] = logits_indices

        padded_bonus_logits_indices = np.zeros(padded_num_reqs, dtype=np.int32)
        padded_bonus_logits_indices[: bonus_logits_indices.shape[0]] = (
            bonus_logits_indices
        )

        padded_num_draft_tokens = np.zeros(padded_num_reqs, dtype=np.int32)
        padded_num_draft_tokens[: num_draft_tokens.shape[0]] = num_draft_tokens

        padded_draft_token_ids = np.zeros(padded_logits_length, dtype=np.int32)
        padded_draft_token_ids[: draft_token_ids.shape[0]] = draft_token_ids

        padded_target_logits_indices = np.zeros(padded_logits_length, dtype=np.int32)
        padded_target_logits_indices[: target_logits_indices.shape[0]] = (
            target_logits_indices
        )

        segment_ids = np.repeat(
            np.arange(num_draft_tokens.shape[0], dtype=np.int64), num_draft_tokens
        )
        group_indices = (
            np.concatenate([np.arange(n, dtype=np.int32) for n in num_draft_tokens])
            if num_draft_tokens.any()
            else np.array([], dtype=np.int32)
        )

        padded_segment_ids = np.full(
            padded_logits_length, num_draft_tokens.shape[0], dtype=np.int64
        )
        padded_segment_ids[: segment_ids.shape[0]] = segment_ids

        padded_group_indices = np.zeros(padded_logits_length, dtype=np.int32)
        padded_group_indices[: group_indices.shape[0]] = group_indices

        # CPU -> TPU copy.
        device = self.runner.device

        metadata = SpecDecodeMetadata(
            draft_token_ids=(
                None
                if defer_draft_token_ids
                else torch.from_numpy(padded_draft_token_ids).to(
                    device, non_blocking=True
                )
            ),
            draft_lengths=torch.from_numpy(padded_num_draft_tokens).to(
                device, non_blocking=True
            ),
            draft_lengths_cpu=num_draft_tokens,
            target_logits_indices=torch.from_numpy(padded_target_logits_indices).to(
                device, non_blocking=True
            ),
            bonus_logits_indices=torch.from_numpy(padded_bonus_logits_indices).to(
                device, non_blocking=True
            ),
            final_logits_indices=torch.from_numpy(padded_logits_indices).to(
                device, non_blocking=True
            ),
            segment_ids=torch.from_numpy(padded_segment_ids).to(
                device, non_blocking=True
            ),
            group_indices=torch.from_numpy(padded_group_indices).to(
                device, non_blocking=True
            ),
            deferred_draft_token_ids_cpu=(
                padded_draft_token_ids if defer_draft_token_ids else None
            ),
            rng_rows=rng_rows,
            fine_logits_indices=(
                None
                if rng_rows is None
                else torch.from_numpy(
                    np.ascontiguousarray(padded_logits_indices[:rng_rows])
                    if rng_rows <= padded_logits_length
                    else np.pad(
                        padded_logits_indices, (0, rng_rows - padded_logits_length)
                    )
                ).to(device, non_blocking=True)
            ),
        )
        # draft_lengths_cpu aliases the caller's array; copy so a later caller
        # mutation can't diverge the cache from its key.
        metadata.draft_lengths_cpu = num_draft_tokens.copy()
        if envs.TPU_SPEC_DRAFT_EXTRACT_FIXED_SHAPE:
            metadata.draft_positions_cpu = draft_positions_from_padded_indices(
                padded_logits_indices, padded_target_logits_indices
            )
        self._meta_cache_key = cache_key
        self._meta_cache = metadata
        self._meta_cache_np = (
            logits_indices,
            target_logits_indices,
            padded_logits_length,
            rng_rows,
        )
        return metadata
