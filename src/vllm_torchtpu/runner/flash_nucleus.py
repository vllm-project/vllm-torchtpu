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
"""Runner side of FlashNucleus sampling: load-time setup, warmup, and the
per-chunk call into the compiled sampler."""

from __future__ import annotations

from typing import Any, NamedTuple

import torch
from vllm.v1.outputs import LogprobsTensors

from vllm_torchtpu.layers.adapter.sample import flash_nucleus as flash_nucleus_ops
from vllm_torchtpu.layers.adapter.sample.flash_nucleus import (
    FlashNucleusHead,
    FlashNucleusSample,
)
from vllm_torchtpu.layers.core.attention_metadata import stage_h2d_upload
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import distributed_sampling
from vllm_torchtpu.runner.distributed_sampling import VocabParallelSamplingConfig
from vllm_torchtpu.runner.utils import VOCAB_PARALLEL_SAMPLING_KEY
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)


class FlashNucleusSampler(NamedTuple):
    owner: torch.nn.Module
    # None for a tensor-parallel head, which is sampled as under "all".
    head: FlashNucleusHead | None


def init(
    model: torch.nn.Module,
    *,
    dp_lockstep: bool,
    speculative: bool,
    hidden_dtype: torch.dtype,
) -> FlashNucleusSampler | None:
    """Resolves the model's LM head for FlashNucleus and registers its op.

    FlashNucleus applies to a head that is not tensor-parallel. A
    tensor-parallel head is resolved as under ``"all"`` and returned without a
    ``FlashNucleusHead``.

    Returns ``None``, after one warning that names the reason, when the model,
    the parallelism or the head is not supported.
    """
    owner = distributed_sampling.resolve_head_owner(
        model,
        dp_lockstep,
        speculative=speculative,
        config=VocabParallelSamplingConfig.FLASH_NUCLEUS,
    )
    if owner is None:
        return None
    tp_size, _ = distributed_sampling.head_tp_and_shard_vocab(owner)
    if tp_size > 1:
        logger.info(
            '%s=%s: FlashNucleus applies at TP=1. Using the "%s" sampling paths '
            "at TP=%d.",
            VOCAB_PARALLEL_SAMPLING_KEY,
            VocabParallelSamplingConfig.FLASH_NUCLEUS.value,
            VocabParallelSamplingConfig.ALL.value,
            tp_size,
        )
        return FlashNucleusSampler(owner, None)
    head = flash_nucleus_ops.resolve_head(owner, hidden_dtype)
    if isinstance(head, FlashNucleusHead):
        flash_nucleus_ops.build_op(head)
        return FlashNucleusSampler(owner, head)
    logger.warning_once(
        "Ignoring %s=%s for non-greedy sampling: %s. Falling back to full-logits "
        "sampling.",
        VOCAB_PARALLEL_SAMPLING_KEY,
        VocabParallelSamplingConfig.FLASH_NUCLEUS.value,
        head,
    )
    return None


def _run(
    runner: Any,
    hidden_states: torch.Tensor,
    generator: torch.Generator | None,
    *,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    need_rank: torch.Tensor,
) -> FlashNucleusSample:
    """Uploads one chunk's ``[rows]`` CPU sampling tensors, draws its
    uniforms, and runs the compiled sampler."""
    rows = hidden_states.shape[0]
    u = torch.rand(
        (rows, flash_nucleus_ops.rng_width(runner._flash_nucleus_head)),
        dtype=torch.float32,
        device=hidden_states.device,
        generator=generator,
    )
    return runner.sample_flash_nucleus(
        hidden_states,
        stage_h2d_upload(runner, temperatures),
        stage_h2d_upload(runner, top_k),
        stage_h2d_upload(runner, top_p),
        u,
        stage_h2d_upload(runner, need_rank),
    )


def precompile(runner: Any) -> None:
    """Compiles the sampler for every request bucket."""
    hidden_size = runner.model_config.get_hidden_size()
    with runner._precompile_timed("flash_nucleus_sampling"):
        for rows in runner.num_reqs_paddings:
            # Uploaded from the host: a tensor created on the device is folded
            # into the compiled program, which serving would then not reuse.
            hidden_states = torch.zeros(
                (rows, hidden_size), dtype=runner._hidden_states_dtype
            ).to(runner.device)
            # Greedy rows: the kernel always certifies them, so warmup does
            # not run its slow exact fallback. The serving generator:
            # torch.rand compiles a different program without one.
            out = _run(
                runner,
                hidden_states,
                runner._get_sampling_generator(),
                temperatures=torch.zeros(rows, dtype=torch.float32),
                top_k=torch.zeros(rows, dtype=torch.int32),
                top_p=torch.ones(rows, dtype=torch.float32),
                need_rank=torch.zeros(rows, dtype=torch.bool),
            )
            synchronize_tensors(out.token_ids)
            logger.info("FlashNucleus sampling compiled for %d requests", rows)


def sample_chunk(
    runner: Any,
    hidden_states: torch.Tensor,
    start: int,
    end: int,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, LogprobsTensors | None]:
    """Samples requests ``[start, end)`` from their ``[rows, hidden]`` states.

    Rows past ``end - start`` are bucket padding. They sample greedily, which
    the kernel always certifies, so padding never triggers its exact fallback.

    Returns:
      ``[rows, 1]`` int64 token ids and, in a step that reports logprobs, the
      sampled tokens' ``LogprobsTensors``. Their ranks are exact for the
      requests that asked for logprobs.
    """
    rows = hidden_states.shape[0]
    active = end - start
    input_batch = runner.input_batch
    temperatures = torch.zeros(rows, dtype=torch.float32)
    temperatures[:active] = input_batch.temperature_cpu_tensor[start:end]
    top_k = torch.zeros(rows, dtype=torch.int32)
    top_k[:active] = input_batch.top_k_cpu_tensor[start:end]
    # InputBatch stores an unset top_k as the runner's vocabulary size, which
    # need not be the LM head's.
    top_k[top_k >= runner.vocab_size] = 0
    top_p = torch.ones(rows, dtype=torch.float32)
    top_p[:active] = input_batch.top_p_cpu_tensor[start:end]
    need_rank = torch.zeros(rows, dtype=torch.bool)
    if input_batch.num_logprobs:
        need_rank[:active] = torch.tensor(
            [
                req_id in input_batch.num_logprobs
                for req_id in input_batch.req_ids[start:end]
            ]
        )
    out = _run(
        runner,
        hidden_states,
        generator,
        temperatures=temperatures,
        top_k=top_k,
        top_p=top_p,
        need_rank=need_rank,
    )
    if input_batch.max_num_logprobs is None:
        return out.token_ids, None
    return out.token_ids, out.logprobs
