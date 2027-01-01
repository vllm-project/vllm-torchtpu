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
"""DeepSeek-V4.1's runner hooks (`runner.model_adapters.ModelHooks`).

The runner calls them at its generic hook points; the model directory
registers `make_runner_hooks` for its architectures.
"""

from __future__ import annotations

from typing import Any

import torch

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.runner.model_adapters import ModelHooks, VerifyChunk
from vllm_torchtpu.utils import synchronize_tensors


@tpu_compile
def _bonus_and_target_token_ids(
    logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Reduce before gathering: greedy verification only consumes token ids.
    token_ids = torch.argmax(logits, dim=-1).to(torch.int32)
    return (
        torch.index_select(token_ids, 0, bonus_logits_indices),
        torch.index_select(token_ids, 0, target_logits_indices),
    )


class DeepseekV41Hooks(ModelHooks):
    """Greedy verification on token ids, the model-owned KV cache and its
    scale-companion HBM reservation."""

    def sample_verify_chunk(self, runner: Any, chunk: VerifyChunk) -> Any | None:
        """An all-greedy chunk without grammar, min_tokens rows or chunk
        processors: argmax every logits row once, then gather the bonus and
        target ids and validate them (the stock path gathers logits rows)."""
        if not chunk.all_greedy or chunk.grammar_output is not None:
            return None
        if chunk.top_tokens or chunk.processors:
            return None
        if chunk.min_toks and any(
            chunk.cur_start_idx <= i < chunk.cur_end_idx for i in chunk.min_toks
        ):
            return None
        md = chunk.md
        assert md.draft_token_ids is not None, "deferred draft_token_ids never filled"
        sampler = runner.rejection_sampler
        assert sampler is not None and runner.speculative_config is not None
        accept_u = (
            torch.rand(
                md.draft_token_ids.shape,
                dtype=torch.float32,
                device=md.draft_token_ids.device,
                generator=chunk.sampling_generator,
            )
            if sampler.synthetic_mode
            else None
        )
        bonus_token_ids, target_token_ids = _bonus_and_target_token_ids(
            chunk.logits, md.bonus_logits_indices, md.target_logits_indices
        )
        return sampler(
            draft_token_ids=md.draft_token_ids,
            num_draft_tokens=md.draft_lengths,
            target_logits=None,
            bonus_token_ids=bonus_token_ids,
            segment_ids=md.segment_ids,
            group_indices=md.group_indices,
            max_draft_tokens=runner.speculative_config.num_speculative_tokens,
            accept_u=accept_u,
            target_argmax=target_token_ids,
        )

    def precompile(self, runner: Any) -> None:
        """Warm `sample_verify_chunk`'s programs at every verify shape."""
        if not runner._is_async_drafter:
            return
        sampler = runner.rejection_sampler
        k = runner.speculative_config.num_speculative_tokens
        device = runner.device
        for num_tokens, num_reqs in runner._spec_verify_warm_pairs():
            logits = torch.zeros(
                (num_tokens, runner.vocab_size), dtype=runner._hidden_states_dtype
            ).to(device)
            token_rows = torch.zeros(num_tokens, dtype=torch.int32).to(device)
            req_rows = torch.zeros(num_reqs, dtype=torch.int32).to(device)
            bonus, target = _bonus_and_target_token_ids(logits, req_rows, token_rows)
            synchronize_tensors(
                sampler(
                    draft_token_ids=torch.zeros_like(token_rows),
                    num_draft_tokens=req_rows,
                    target_logits=None,
                    bonus_token_ids=bonus,
                    segment_ids=torch.zeros(num_tokens, dtype=torch.int64).to(device),
                    group_indices=torch.zeros_like(token_rows),
                    max_draft_tokens=k,
                    accept_u=(
                        torch.zeros(num_tokens, dtype=torch.float32).to(device)
                        if sampler.synthetic_mode
                        else None
                    ),
                    target_argmax=target,
                )
            )

    def materialize_kv_cache(self, runner: Any, kv_cache_config: Any) -> Any | None:
        from vllm_torchtpu.models.deepseek_v41.experimental.v2.cache import (
            materialize_upstream_kv_cache,
        )

        return materialize_upstream_kv_cache(
            kv_cache_config,
            runner.device,
            runner.cache_config.get_resolved_kv_cache_layout(),
            word_rows=True,
        )

    def available_kv_cache_memory(
        self, runner: Any, available: int, *, auto: bool
    ) -> int:
        from vllm_torchtpu.models.deepseek_v41.experimental.v2.cache import (
            reserve_scale_companion,
        )

        return reserve_scale_companion(runner.vllm_config, available, auto=auto)


def make_runner_hooks(runner: Any) -> ModelHooks:
    """The factory `register_model_adapter` takes for DeepSeek-V4.1."""
    del runner
    return DeepseekV41Hooks()


def setup_runner(vllm_config: Any) -> None:
    """First thing in the runner's ``__init__`` (`register_model_adapter`'s
    ``setup``): import the model classes before the runner aliases
    ``torch.cuda.Stream`` to the ``torch.tpu.Stream`` factory method, which is
    not a type; upstream DeepSeek-V4.1 modules annotate with
    ``torch.cuda.Stream | None`` at import.
    """
    # TODO: drop once torch_tpu ships Stream/Event classes.
    from vllm.model_executor.model_loader import get_model_architecture

    get_model_architecture(vllm_config.model_config)
