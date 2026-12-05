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
"""Runner-side load-time setup, precompile, and step execution for FlashNucleus."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from vllm.v1.outputs import LogprobsTensors

from vllm_torchtpu.layers.adapter.sample import flash_nucleus as flash_nucleus_ops
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import distributed_sampling
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.sample.flash_nucleus import (
        FlashNucleusHeadSpec,
        FlashNucleusMode,
    )

logger = init_logger(__name__)

# Four uniform float32 draws per row pack two full 32-bit Threefry-2x32 seeds
# (high/low 16-bit halves per seed word).
FLASH_NUCLEUS_SEED_WORDS = 4


def rng_width(spec: FlashNucleusHeadSpec) -> int:
    """Total per-row uniform float32 width (candidates + Threefry seed words)."""
    return flash_nucleus_ops.rng_cand_width(spec) + FLASH_NUCLEUS_SEED_WORDS


def unpack_rng(
    u_all: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Splits ``u_all [B, K + 4]`` into ``(u_cand, seed0, seed1)``."""
    u_cand = u_all[:, :-FLASH_NUCLEUS_SEED_WORDS]
    seed_cols = u_all[:, -FLASH_NUCLEUS_SEED_WORDS:]
    hi0 = (seed_cols[:, 0] * 65536.0).to(torch.int32) & 0xFFFF
    lo0 = (seed_cols[:, 1] * 65536.0).to(torch.int32) & 0xFFFF
    hi1 = (seed_cols[:, 2] * 65536.0).to(torch.int32) & 0xFFFF
    lo1 = (seed_cols[:, 3] * 65536.0).to(torch.int32) & 0xFFFF
    return u_cand, (hi0 << 16) | lo0, (hi1 << 16) | lo1


def maybe_init_flash_nucleus(runner: Any) -> None:
    """Resolves and prebuilds FlashNucleus ops at model-load time."""
    fn_owner = distributed_sampling.resolve_flash_nucleus_owner(
        runner.model,
        runner._dp_lockstep_enabled(),
        speculative=runner.speculative_config is not None,
    )
    if fn_owner is None:
        return
    fn_spec = flash_nucleus_ops.prebuild_for_owner(
        fn_owner, hidden_dtype=runner._hidden_states_dtype
    )
    if not fn_spec.ops_prebuilt:
        reason = fn_spec.ops_prebuilt_reason or "custom ops could not be prebuilt"
        logger.warning_once(
            "Ignoring %s=%s: %s. Falling back to full-logits sampling.",
            distributed_sampling.VOCAB_PARALLEL_SAMPLING_KEY,
            distributed_sampling.VocabParallelSamplingConfig.FLASH_NUCLEUS.value,
            reason,
        )
        return
    runner._distributed_sampling_owner = fn_owner
    runner._flash_nucleus_spec = fn_spec
    logger.info(
        "FlashNucleus enabled: tp=%d shard_vocab=%d hidden=%d "
        "transposed=%s use_pallas=%s keep_fp32=%s merged_cands=%d",
        fn_spec.tp_size,
        fn_spec.shard_vocab,
        fn_spec.hidden_size,
        fn_spec.weight_transposed,
        fn_spec.use_pallas,
        fn_spec.keep_fp32_logits,
        fn_spec.merged_candidates,
    )


def precompile_flash_nucleus(runner: Any, hsize: int) -> None:
    """Warms both FlashNucleus compiled graphs across all ``num_reqs`` buckets."""
    assert runner._flash_nucleus_spec is not None
    fn_width = rng_width(runner._flash_nucleus_spec)
    with runner._precompile_timed("flash_nucleus_sampling"):
        for num_reqs in runner.num_reqs_paddings:
            dummy_hidden = torch.zeros(
                (num_reqs, hsize),
                dtype=runner._hidden_states_dtype,
                device=runner.device,
            )
            # Warm with temp=0.0 and need_rank=False so all-zero dummy hidden
            # states certify on the fast path while still compiling the fallback.
            dummy_temps = torch.zeros(
                (num_reqs, 1), dtype=torch.float32, device=runner.device
            )
            dummy_top_k = torch.zeros(
                (num_reqs, 1), dtype=torch.int32, device=runner.device
            )
            dummy_top_p = torch.full(
                (num_reqs, 1), 0.95, dtype=torch.float32, device=runner.device
            )
            dummy_u = torch.rand(
                (num_reqs, fn_width), dtype=torch.float32, device=runner.device
            )
            dummy_need_rank = torch.zeros(
                (num_reqs,), dtype=torch.bool, device=runner.device
            )
            out_fast = runner.sample_flash_nucleus_fast(
                dummy_hidden,
                dummy_temps,
                dummy_top_k,
                dummy_top_p,
                dummy_u,
                dummy_need_rank,
            )
            synchronize_tensors(out_fast)
            out_pure = runner.sample_flash_nucleus_pure(
                dummy_hidden,
                dummy_temps,
                dummy_top_k,
                dummy_top_p,
                dummy_u,
                dummy_need_rank,
            )
            synchronize_tensors(out_pure)
            logger.info("  -- num_seqs: %d", num_reqs)


def run_compiled_sample(
    runner: Any,
    hidden_states: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    u_all: torch.Tensor,
    need_rank: torch.Tensor,
    *,
    with_gumbel: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shared body for ``TPUModelRunner.sample_flash_nucleus_{fast,pure}``."""
    if runner._distributed_sampling_owner is None or runner._flash_nucleus_spec is None:
        raise RuntimeError("FlashNucleus path requires a resolved head owner")
    u_cand, seed0, seed1 = unpack_rng(u_all)
    return flash_nucleus_ops.sample_flash_nucleus_outputs(
        runner._distributed_sampling_owner,
        runner._flash_nucleus_spec,
        hidden_states,
        temperatures,
        top_k,
        top_p,
        u_cand,
        seed0,
        seed1,
        with_gumbel=with_gumbel,
        need_rank=need_rank,
    )


def sample_flash_nucleus_step(
    runner: Any,
    sample_hidden_states: torch.Tensor,
    mode: FlashNucleusMode,
    cur_start_idx: int,
    cur_end_idx: int,
    sampling_generator: torch.Generator | None,
    *,
    needs_logprobs: bool = False,
) -> tuple[torch.Tensor, LogprobsTensors | None]:
    """Stages padded sampling params + RNG and runs the FlashNucleus graph."""
    assert runner._flash_nucleus_spec is not None
    # Pad inactive rows with temp=0.0 (greedy) and need_rank=False so zero
    # hidden states always certify and never trigger the exact fallback.
    temperatures, top_k, top_p = runner._build_padded_sampling_params(
        cur_start_idx,
        cur_end_idx,
        sample_hidden_states,
        temp_dtype=torch.float32,
        pad_temperature=0.0,
    )
    rows = sample_hidden_states.shape[0]
    if needs_logprobs:
        distributed_sampling.log_step_path(mode, runner.input_batch.req_ids)
        need_rank_cpu = torch.zeros((rows,), dtype=torch.bool)
        need_rank_cpu[: cur_end_idx - cur_start_idx] = True
        # Blocking upload: need_rank_cpu is a fresh local tensor and TorchTPU
        # does not retain a reference for non_blocking=True transfers.
        need_rank = need_rank_cpu.to(device=sample_hidden_states.device)
    else:
        need_rank = torch.zeros(
            (rows,), dtype=torch.bool, device=sample_hidden_states.device
        )
    u_all = torch.rand(
        (rows, rng_width(runner._flash_nucleus_spec)),
        dtype=torch.float32,
        device=sample_hidden_states.device,
        generator=sampling_generator,
    )
    if mode is flash_nucleus_ops.FlashNucleusMode.PURE_TEMP:
        tok_i64, tok_i32, log_probs, ranks = runner.sample_flash_nucleus_pure(
            sample_hidden_states, temperatures, top_k, top_p, u_all, need_rank
        )
    else:
        tok_i64, tok_i32, log_probs, ranks = runner.sample_flash_nucleus_fast(
            sample_hidden_states, temperatures, top_k, top_p, u_all, need_rank
        )
    if not needs_logprobs:
        return tok_i64, None
    return tok_i64, LogprobsTensors(
        logprob_token_ids=tok_i32,
        logprobs=log_probs,
        selected_token_ranks=ranks,
    )
