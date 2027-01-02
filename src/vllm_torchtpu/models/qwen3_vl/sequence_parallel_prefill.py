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
"""Sequence-parallel prefill with replicated dense weights (Qwen3-VL backbone).

A TP prefill all-reduces the activation twice per layer, about half its device
time on v7x-8. Here each TP rank runs upstream's backbone forward on its 1/tp
of the rows, with every dense projection a `SequenceParallelLinear`: its own
shard plus a replica of the others', which costs (tp - 1) times the shard of
KV cache. The ranks exchange only around attention, which stays the TP kernel
on the rank's head group: 9x fewer bytes per layer than the two all-reduces.

Opt in with ``--additional-config '{"tpu_sequence_parallel_prefill": true}'``.
Only the buckets of `dense_sequence_parallel.use_sequence_parallel` run this
way; smaller ones keep the TP linears, whose inputs are a subset of these, so
the two traces share one live graph (`compilation.shape_variants`).
"""

from typing import TYPE_CHECKING, Optional

import torch
from torch import nn

from vllm_torchtpu import additional_config_flags, additional_config_sections
from vllm_torchtpu.distributed.sequence_parallel import (
    SequenceParallelLinear,
    replace_linears,
)
from vllm_torchtpu.layers.adapter import dense_sequence_parallel
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig
    from vllm.sequence import IntermediateTensors

logger = init_logger(__name__)

_UPSTREAM_FORWARD = None


# TODO(https://github.com/vllm-project/vllm/issues/74641):
# delete this patch once vLLM lets a model class choose Qwen3-VL's text
# backbone class, and register the backbone subclass instead.
def maybe_patch_qwen3_vl_sequence_parallel_prefill(
    model_config: Optional["ModelConfig"] = None,
    vllm_config: Optional["VllmConfig"] = None,
) -> bool | None:
    """Route the Qwen3-VL text backbone's large buckets to sequence parallel.

    Startup has already rejected the configs this does not support.
    """
    global _UPSTREAM_FORWARD
    if (
        not additional_config_flags.additional_config_bool(
            vllm_config, additional_config_sections.SEQUENCE_PARALLEL_PREFILL_KEY
        )
        or model_config is None
        or model_config.architecture
        not in additional_config_flags.SEQUENCE_PARALLEL_PREFILL_ARCHITECTURES
    ):
        return False
    from vllm.model_executor.models import qwen3_vl

    if _UPSTREAM_FORWARD is None:
        _UPSTREAM_FORWARD = qwen3_vl.Qwen3LLMModel.forward
        qwen3_vl.Qwen3LLMModel.forward = _backbone_forward
        logger.info("Applied TPU patch: Qwen3-VL sequence-parallel prefill.")
    return None


def _backbone_forward(
    self,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    intermediate_tensors: Optional["IntermediateTensors"] = None,
    inputs_embeds: torch.Tensor | None = None,
    deepstack_input_embeds: Optional["IntermediateTensors"] = None,
):
    # A module-level function, not a closure: vLLM swaps the compiled bytecode
    # into this function's __code__, which must keep its free variables.
    assert _UPSTREAM_FORWARD is not None  # Set before this forward is installed.
    exchange = getattr(self, "sequence_parallel", None)
    num_tokens = positions.shape[-1]
    if exchange is None or not dense_sequence_parallel.use_sequence_parallel(
        num_tokens, exchange.world
    ):
        return _UPSTREAM_FORWARD(
            self,
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            deepstack_input_embeds,
        )

    def own_rows(x: torch.Tensor) -> torch.Tensor:
        return dense_sequence_parallel.slice_token_shard(
            x, num_tokens, exchange.rank, exchange.world
        )

    embeds = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
    # Upstream only indexes the deepstack embeds and takes their length.
    deepstack = (
        None
        if deepstack_input_embeds is None
        else {k: own_rows(v) for k, v in deepstack_input_embeds.tensors.items()}
    )
    # Attention reads every row's position: it runs on all rows.
    hidden_states = exchange.run(
        _UPSTREAM_FORWARD,
        self,
        None,
        positions,
        intermediate_tensors,
        own_rows(embeds),
        deepstack,
    )
    return dense_sequence_parallel.all_gather_tokens(hidden_states, num_tokens)


def install(model: nn.Module) -> None:
    """Put the loaded backbone's dense projections on sequence parallel."""
    from vllm.model_executor.models.qwen3 import Qwen3Attention
    from vllm.model_executor.models.qwen3_vl import Qwen3LLMModel

    (backbone,) = [m for m in model.modules() if isinstance(m, Qwen3LLMModel)]
    backbone.sequence_parallel = replace_linears(backbone, Qwen3Attention)
    replicas = [
        m.rest for m in backbone.modules() if isinstance(m, SequenceParallelLinear)
    ]
    logger.info(
        "Sequence-parallel prefill: %.1f GiB of replicated dense weights per rank.",
        sum(r.numel() * r.element_size() for r in replicas) / 2**30,
    )
