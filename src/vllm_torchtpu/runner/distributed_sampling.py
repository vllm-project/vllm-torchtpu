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
"""Runner-side config, load-time admission, and per-chunk gates for
vocabulary-parallel sampling.

Controlled via ``--additional-config '{"tpu_vocab_parallel_sampling": ...}'``
with values ``"off"`` (default), ``"greedy"``, ``"all"``, or
``"flash_nucleus"``. Device-side sampling lives in
``layers/adapter/sample/distributed_sampling.py`` and
``layers/adapter/sample/flash_nucleus.py``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import torch
from vllm.lora.layers import LogitsProcessorWithLoRA
from vllm.model_executor.layers.logits_processor import LogitsProcessor

from vllm_torchtpu.layers.adapter import dp_vocab_parallel
from vllm_torchtpu.layers.adapter.sample.distributed_sampling import (
    MAX_DISTRIBUTED_TOPK,
    DistributedSamplingMode,
)
from vllm_torchtpu.layers.adapter.sample.flash_nucleus import FlashNucleusMode
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import SAMPLING_EPS
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import token_id_logprobs
from vllm_torchtpu.runner.greedy_top_tokens import find_passthrough_head_owner
from vllm_torchtpu.runner.utils import VOCAB_PARALLEL_SAMPLING_KEY

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import (
        CachedRequestState,
        InputBatch,
    )

logger = init_logger(__name__)

ChunkMode = DistributedSamplingMode | FlashNucleusMode


class VocabParallelSamplingConfig(StrEnum):
    OFF = "off"
    GREEDY = "greedy"
    ALL = "all"
    FLASH_NUCLEUS = "flash_nucleus"


def get_vocab_parallel_sampling_config(
    vllm_config: VllmConfig | None,
) -> VocabParallelSamplingConfig:
    """Parse ``additional_config["tpu_vocab_parallel_sampling"]``."""
    if vllm_config is None:
        return VocabParallelSamplingConfig.OFF
    additional_config = cast("dict[str, Any]", vllm_config.additional_config)
    raw = additional_config.get(
        VOCAB_PARALLEL_SAMPLING_KEY, VocabParallelSamplingConfig.OFF.value
    )
    if not isinstance(raw, str):
        valid = [m.value for m in VocabParallelSamplingConfig]
        raise ValueError(
            f"additional_config[{VOCAB_PARALLEL_SAMPLING_KEY!r}] must be one "
            f"of {valid}, got {raw!r}"
        )
    try:
        return VocabParallelSamplingConfig(raw)
    except ValueError:
        valid = [m.value for m in VocabParallelSamplingConfig]
        raise ValueError(
            f"additional_config[{VOCAB_PARALLEL_SAMPLING_KEY!r}] must be one "
            f"of {valid}, got {raw!r}"
        ) from None


def _ineligible_reason(
    model: torch.nn.Module,
    dp_lockstep: bool,
    *,
    speculative: bool,
    config: VocabParallelSamplingConfig,
) -> tuple[torch.nn.Module | None, str | None]:
    if speculative:
        return None, "speculative decoding uses the full-logits rejection sampler"
    owner, reason = find_passthrough_head_owner(model)
    if owner is None:
        return None, reason
    processor = owner.logits_processor
    head = cast("VocabParallelEmbedding", owner.lm_head)
    if (
        getattr(head, dp_vocab_parallel.DP_VOCAB_ATTR, False)
        or getattr(head, "parallel_group", None) is not None
    ):
        return (
            None,
            "lm_head is sharded over a custom or EP group (TPU_DP_VOCAB_PARALLEL)",
        )
    # FlashNucleus samples a single-shard head and runs no collective, so it
    # is safe when DP engines step in lockstep.
    single_shard_ok = config is VocabParallelSamplingConfig.FLASH_NUCLEUS
    if dp_lockstep and not (single_shard_ok and head.tp_size == 1):
        return None, "expert-parallel data parallelism is enabled"
    if head.tp_size <= 1 and not single_shard_ok:
        return None, "lm_head is not tensor-parallel (tp_size <= 1)"
    if head.shard_indices.num_added_elements > 0:
        return None, "lm_head has added vocabulary elements"
    if isinstance(processor, LogitsProcessorWithLoRA):
        return None, "LoRA-wrapped LogitsProcessor requires the full-logits LoRA delta"
    if type(processor) not in (LogitsProcessor, dp_vocab_parallel.TpuLogitsProcessor):
        return None, f"unsupported logits processor {type(processor).__name__}"
    processor = cast(LogitsProcessor, processor)
    if processor.logits_as_input:
        return None, "logits_as_input=True requires full logits"
    if processor.soft_cap is not None and processor.soft_cap <= 0.0:
        return None, f"non-positive soft_cap={processor.soft_cap}"
    vocab_start_buf = getattr(head, "org_vocab_start_index", None)
    if vocab_start_buf is None or not isinstance(vocab_start_buf, torch.Tensor):
        return None, "lm_head shard bounds are not registered as buffers"
    return owner, None


def resolve_head_owner(
    model: torch.nn.Module,
    dp_lockstep: bool,
    *,
    speculative: bool = False,
    config: VocabParallelSamplingConfig = VocabParallelSamplingConfig.ALL,
) -> torch.nn.Module | None:
    """Returns the module holding ``lm_head`` and ``logits_processor``, or
    ``None`` (with one ``warning_once``) when the config is ineligible.

    ``config`` is ``ALL`` or ``FLASH_NUCLEUS``; the latter also admits a
    single-shard LM head, including under expert-parallel data parallelism.
    """
    owner, reason = _ineligible_reason(
        model, dp_lockstep, speculative=speculative, config=config
    )
    if reason is not None:
        logger.warning_once(
            "Ignoring %s=%s for non-greedy sampling: %s. Falling back to "
            "full-logits sampling.",
            VOCAB_PARALLEL_SAMPLING_KEY,
            config.value,
            reason,
        )
        return None
    return owner


def resolve_greedy_head_owner(
    model: torch.nn.Module,
    dp_lockstep: bool,
    config: VocabParallelSamplingConfig,
) -> torch.nn.Module | None:
    """Resolves the greedy vocab-parallel owner for ``additional_config``
    (``"greedy"``, ``"all"`` or ``"flash_nucleus"``), returning ``None`` with
    one ``warning_once`` when ineligible."""
    owner, reason = find_passthrough_head_owner(model)
    if owner is not None:
        head = cast("VocabParallelEmbedding", owner.lm_head)
        if getattr(head, dp_vocab_parallel.DP_VOCAB_ATTR, False):
            owner, reason = None, "lm_head is sharded over DP (TPU_DP_VOCAB_PARALLEL)"
        elif dp_lockstep and head.tp_size > 1:
            owner, reason = (
                None,
                "expert-parallel data parallelism with TP > 1 is enabled",
            )
    if reason is not None:
        logger.warning_once(
            "Ignoring %s=%s for greedy sampling: %s. Falling back to "
            "full-logits sampling.",
            VOCAB_PARALLEL_SAMPLING_KEY,
            config.value,
            reason,
        )
        return None
    return owner


def head_tp_and_shard_vocab(owner: torch.nn.Module) -> tuple[int, int]:
    """Returns ``(tp_size, shard_vocab)`` from ``owner.lm_head``."""
    head = cast("VocabParallelEmbedding", owner.lm_head)
    return int(head.tp_size), int(head.num_embeddings_per_partition)


def _has_structured_output(
    input_batch: InputBatch, requests: Mapping[str, CachedRequestState]
) -> bool:
    for req_id in input_batch.req_ids:
        if req_id is None:
            continue
        params = requests[req_id].sampling_params
        if params is not None and params.structured_outputs is not None:
            logger.info_once(
                "%s: steps with a structured-output request gather the full logits",
                VOCAB_PARALLEL_SAMPLING_KEY,
            )
            return True
    return False


def step_eligible(
    input_batch: InputBatch, requests: Mapping[str, CachedRequestState]
) -> bool:
    """Whether a step may use distributed non-greedy sampling."""
    if (
        input_batch.all_greedy
        or input_batch.max_num_logprobs is not None
        or token_id_logprobs.has_active(input_batch.logprob_token_ids)
    ):
        return False
    return not _has_structured_output(input_batch, requests)


class _NonGreedyRows(NamedTuple):
    """Per non-greedy request of a slice, which filters it samples under."""

    top_k: torch.Tensor  # int32
    has_top_k: torch.Tensor  # bool
    is_pure_temp: torch.Tensor  # bool; neither top-k nor top-p


def _non_greedy_rows(
    input_batch: InputBatch, start: int, end: int, vocab_size: int
) -> _NonGreedyRows:
    non_greedy = input_batch.temperature_cpu_tensor[start:end] > SAMPLING_EPS
    top_k = input_batch.top_k_cpu_tensor[start:end][non_greedy]
    top_p = input_batch.top_p_cpu_tensor[start:end][non_greedy]
    # InputBatch stores an unset top_k as the vocabulary size.
    has_top_k = (top_k >= 1) & (top_k < vocab_size)
    return _NonGreedyRows(top_k, has_top_k, ~has_top_k & (top_p >= 1.0))


def _top_k_exceeds(rows: _NonGreedyRows, max_top_k: int) -> bool:
    return bool((rows.has_top_k & (rows.top_k > max_top_k)).any())


def select_chunk_mode(
    input_batch: InputBatch, start: int, end: int, vocab_size: int
) -> DistributedSamplingMode | None:
    """Picks the sampling mode for requests ``[start, end)`` from CPU metadata.

    An all-greedy chunk inside a mixed multi-chunk step uses ``TOPK_TOPP``,
    which carries the exact cross-shard argmax for greedy rows. Chunks mixing
    ``TOPK_TOPP`` and ``PURE_TEMP`` rows return ``MIXED``. ``None`` means
    full-logits sampling.
    """
    if end <= start:
        return None
    rows = _non_greedy_rows(input_batch, start, end, vocab_size)
    is_topk_topp = rows.has_top_k & (rows.top_k <= MAX_DISTRIBUTED_TOPK)
    if bool(is_topk_topp.all()):
        return DistributedSamplingMode.TOPK_TOPP
    if bool(rows.is_pure_temp.all()):
        return DistributedSamplingMode.PURE_TEMP
    if bool((is_topk_topp | rows.is_pure_temp).all()):
        return DistributedSamplingMode.MIXED
    logger.info_once(
        "%s: slices with top_k > %d or top_p without top_k gather full logits",
        VOCAB_PARALLEL_SAMPLING_KEY,
        MAX_DISTRIBUTED_TOPK,
    )
    return None


def flash_nucleus_step_eligible(
    input_batch: InputBatch,
    requests: Mapping[str, CachedRequestState],
    vocab_size: int,
    max_top_k: int,
) -> bool:
    """Whether a step may sample with FlashNucleus.

    Besides the steps ``step_eligible`` admits, FlashNucleus serves steps
    whose requests ask for the sampled token's logprob alone (``logprobs=0``),
    since the kernel returns it with the token, when:

    - every request is greedy or samples at temperature 1: vLLM reports
      logprobs of the unscaled logits, the kernel of ``logits / T``;
    - no request samples at pure temperature or with a ``top_k`` above
      ``max_top_k``, so that no chunk falls back to full logits. The host
      concatenates the chunks' ``LogprobsTensors``, and those of a full-logits
      chunk are wider.
    """
    if input_batch.max_num_logprobs is None:
        return step_eligible(input_batch, requests)
    if input_batch.max_num_logprobs != 0 or token_id_logprobs.has_active(
        input_batch.logprob_token_ids
    ):
        return False
    temperatures = input_batch.temperature_cpu_tensor[: input_batch.num_reqs]
    if bool(((temperatures > SAMPLING_EPS) & (temperatures != 1.0)).any()):
        logger.info_once(
            "%s: logprobs steps with a temperature other than 1 gather the full logits",
            VOCAB_PARALLEL_SAMPLING_KEY,
        )
        return False
    rows = _non_greedy_rows(input_batch, 0, input_batch.num_reqs, vocab_size)
    if _top_k_exceeds(rows, max_top_k) or bool(rows.is_pure_temp.any()):
        return False
    return not _has_structured_output(input_batch, requests)


def select_flash_nucleus_chunk_mode(
    input_batch: InputBatch, start: int, end: int, vocab_size: int, max_top_k: int
) -> FlashNucleusMode | None:
    """Whether FlashNucleus samples requests ``[start, end)``.

    ``None`` means full-logits sampling: a request samples at pure temperature
    (no top-k, no top-p) or its ``top_k`` exceeds ``max_top_k``. The kernel
    would serve such rows through its slow exact fallback.
    """
    rows = _non_greedy_rows(input_batch, start, end, vocab_size)
    if _top_k_exceeds(rows, max_top_k) or bool(rows.is_pure_temp.any()):
        logger.info_once(
            "%s: slices with top_k > %d or neither top_k nor top_p gather full logits",
            VOCAB_PARALLEL_SAMPLING_KEY,
            max_top_k,
        )
        return None
    return FlashNucleusMode.CANDIDATES


def log_step_path(mode: ChunkMode, req_ids: Sequence[str | None]) -> None:
    """Logs once per mode when served traffic (not warmup) takes this path."""
    if all(req_id is None or req_id.startswith("__") for req_id in req_ids):
        return
    logger.info_once("%s: step took mode=%s", VOCAB_PARALLEL_SAMPLING_KEY, mode.value)
