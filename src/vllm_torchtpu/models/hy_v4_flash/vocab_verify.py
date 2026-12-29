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
"""Verify Hy4-Flash's DFly drafts at temperature > 0 from the lm_head's vocab
shards (`Settings.vocab_parallel_verify`).

The runner's rejection sampler reads a verify chunk's full logits. A sampled
step therefore all-gathers [rows, 120,832] logits over TP and runs a
full-vocabulary softmax on every rank: ~0.5 ms of a 12.3 ms target step at
32 requests and 1k context on a v6e-8, where this path takes 0.15 ms.
DFly drafts greedily (one-hot drafts), so a chunk whose sampled requests use
plain temperature needs only p(draft) and a sample of p without the draft.
`distributed_sampling.verify_pure_temp` computes both from each rank's shard
and all-gathers a few numbers per row. `verify_logits` keeps such a chunk's
selected hidden rows instead of its logits, and `sample_verify_chunk`
verifies them. Every other chunk (top-k or top-p, min_tokens, penalties,
logprobs, structured output, thinking budget) keeps the runner's path.

The random draws are this module's own, so for a given seed the tokens
differ from the runner's path. Their distribution is the same.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.layers.adapter.sample import distributed_sampling as sampling_ops
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    assemble_rejection_output,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.hy_v4_flash import settings
from vllm_torchtpu.runner import distributed_sampling
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm_torchtpu.runner.model_adapters import VerifyChunk

logger = init_logger(__name__)

_PURE_TEMP = sampling_ops.DistributedSamplingMode.PURE_TEMP


@dataclass(frozen=True)
class VerifyRows:
    """A verify chunk's selected hidden rows ([logits rows, hidden]), in
    place of its logits."""

    hidden: torch.Tensor


def verify_chunk(
    owner: torch.nn.Module,
    rows: torch.Tensor,
    bonus_indices: torch.Tensor,
    target_indices: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    temperatures: torch.Tensor,
    accept_u: torch.Tensor,
    u: torch.Tensor,
    max_draft_tokens: int,
) -> torch.Tensor:
    """The chunk's [num_reqs, 1 + K] tokens: bonus rows (no draft) and
    verified rows go through one `verify_pure_temp` call, then
    `assemble_rejection_output`."""
    num_reqs = bonus_indices.shape[0]
    hidden = torch.cat(
        [rows.index_select(0, bonus_indices), rows.index_select(0, target_indices)]
    )
    # Padding slots hold the chunk's request count: clamp them in bounds.
    requests = segment_ids.clamp(min=0, max=num_reqs - 1)
    temps = torch.cat([temperatures, temperatures[requests]])
    drafts = torch.cat(
        [
            torch.full((num_reqs,), -1, dtype=torch.int32, device=rows.device),
            draft_token_ids.to(torch.int32),
        ]
    )
    accept = torch.cat([torch.zeros_like(accept_u[:num_reqs]), accept_u])
    accepted, tokens = sampling_ops.verify_pure_temp(
        owner, hidden, drafts, temps, accept, u
    )
    return assemble_rejection_output(
        draft_token_ids,
        accepted[num_reqs:],
        tokens[num_reqs:],
        num_draft_tokens,
        tokens[:num_reqs],
        segment_ids,
        group_indices,
        max_draft_tokens,
    )


_verify = tpu_compile(verify_chunk)


class VocabParallelVerify:
    """The lm_head owner and RNG width for one runner."""

    def __init__(self, owner: torch.nn.Module) -> None:
        self.owner = owner
        tp_size, shard_vocab = distributed_sampling.head_tp_and_shard_vocab(owner)
        self.width = sampling_ops.rng_width(_PURE_TEMP, tp_size, shard_vocab)

    @classmethod
    def resolve(cls, runner: Any) -> VocabParallelVerify | None:
        """None unless `Settings.vocab_parallel_verify`, speculative decoding
        and an lm_head the shards can be sampled from."""
        if (
            not settings.active().vocab_parallel_verify
            or runner.speculative_config is None
        ):
            return None
        owner = distributed_sampling.verify_head_owner(
            runner.model, runner._dp_lockstep_enabled()
        )
        if owner is None:
            return None
        logger.info("Hy4-Flash: plain-temperature verify reads the vocab shards")
        return cls(owner)

    def logits(
        self,
        runner: Any,
        hidden_states: torch.Tensor,
        logits_indices: torch.Tensor,
        start: int,
        end: int,
    ) -> VerifyRows | None:
        """The chunk's `VerifyRows` when every sampled request of
        [start, end) uses plain temperature, else None (full logits)."""
        if not runner.vocab_shard_sampling_eligible():
            return None
        mode = distributed_sampling.select_chunk_mode(
            runner.input_batch, start, end, runner.vocab_size
        )
        if mode is not _PURE_TEMP:
            return None
        return VerifyRows(
            runner.select_sample_hidden_states(hidden_states, logits_indices)
        )

    def sample(self, runner: Any, chunk: VerifyChunk) -> torch.Tensor | None:
        rows = chunk.logits
        if not isinstance(rows, VerifyRows):
            return None
        # `logits` admits only steps without these (vocab_shard_sampling_eligible).
        assert chunk.grammar_output is None and not chunk.processors
        assert not chunk.top_tokens and not chunk.all_greedy
        md = chunk.md
        assert md.draft_token_ids is not None, "deferred draft_token_ids never filled"
        num_reqs = md.bonus_logits_indices.shape[0]
        num_tokens = md.target_logits_indices.shape[0]
        temperatures, _, _ = runner._build_padded_sampling_params(
            chunk.cur_start_idx,
            chunk.cur_end_idx,
            rows.hidden,
            temp_dtype=torch.float32,
            padded_num_reqs=num_reqs,
        )
        draw = functools.partial(
            torch.rand,
            dtype=torch.float32,
            device=rows.hidden.device,
            generator=chunk.sampling_generator,
        )
        accept_u = draw(md.draft_token_ids.shape)
        u = draw((num_reqs + num_tokens, self.width))
        return _verify(
            self.owner,
            rows.hidden,
            md.bonus_logits_indices,
            md.target_logits_indices,
            md.draft_token_ids,
            md.draft_lengths,
            md.segment_ids,
            md.group_indices,
            temperatures,
            accept_u,
            u,
            runner.speculative_config.num_speculative_tokens,
        )

    def precompile(self, runner: Any) -> None:
        """Warm the row selection and `_verify` at the runner's verify
        shapes, in the same order on every rank (`_verify` all-gathers)."""
        pairs = runner._spec_verify_warm_pairs()
        lengths = sorted({length for length, _ in pairs})
        device = runner.device
        hidden_size = runner.model_config.get_hidden_size()
        dtype = runner._hidden_states_dtype
        max_draft_tokens = runner.speculative_config.num_speculative_tokens

        def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype).to(device)

        with runner._precompile_timed("hy4_flash_vocab_verify"):
            for num_tokens in runner.num_tokens_paddings:
                hidden = zeros((num_tokens, hidden_size), dtype)
                for length in lengths:
                    if length > num_tokens:
                        break
                    indices = zeros((length,), torch.int32)
                    synchronize_tensors(
                        runner.select_sample_hidden_states(hidden, indices)
                    )
            for length, num_reqs in pairs:
                out = _verify(
                    self.owner,
                    zeros((length, hidden_size), dtype),
                    zeros((num_reqs,), torch.int32),
                    zeros((length,), torch.int32),
                    zeros((length,), torch.int32),
                    zeros((num_reqs,), torch.int32),
                    zeros((length,), torch.int64),
                    zeros((length,), torch.int32),
                    torch.ones((num_reqs, 1), dtype=torch.float32).to(device),
                    zeros((length,), torch.float32),
                    zeros((num_reqs + length, self.width), torch.float32),
                    max_draft_tokens,
                )
                synchronize_tensors(out)
