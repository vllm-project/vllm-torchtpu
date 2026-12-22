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
"""Real LM heads and a full-logits reference for the FlashNucleus tests."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

from tests.kernels.flash_nucleus_reference import reference
from vllm_torchtpu import _patch_vllm_vocab_parallel_embedding
from vllm_torchtpu.layers.adapter.custom_ops import flash_nucleus_op
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedLinearMethod,
)
from vllm_torchtpu.layers.adapter.sample.flash_nucleus import FlashNucleusHead

# A multiple of the vector lane width, which the fused Pallas kernel requires.
HIDDEN = 128


class HeadOwner(torch.nn.Module):
    def __init__(self, lm_head: ParallelLMHead, processor: LogitsProcessor) -> None:
        super().__init__()
        self.lm_head = lm_head
        self.logits_processor = processor


def make_owner(
    table: torch.Tensor,
    *,
    head_dtype: torch.dtype | None = None,
    scale: float = 1.0,
    soft_cap: float | None = None,
    transposed: bool = False,
    bias: bool = False,
) -> HeadOwner:
    """A vLLM ``ParallelLMHead`` holding ``table [vocab, hidden]`` and its
    ``LogitsProcessor``."""
    _patch_vllm_vocab_parallel_embedding()
    vocab, hidden = table.shape
    # The layers are built on the host; TPU tests move the owner afterwards.
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    with set_current_vllm_config(config):
        lm_head = ParallelLMHead(
            vocab,
            hidden,
            bias=bias,
            params_dtype=table.dtype,
            disable_tp=True,
        )
        processor = LogitsProcessor(vocab, scale=scale, soft_cap=soft_cap)
    processor.head_dtype = head_dtype
    lm_head.weight_loader(lm_head.weight, table)
    if bias:
        lm_head.bias.data.zero_()
    if transposed:
        # The TPU linear method keeps its weight [hidden, vocab].
        lm_head.quant_method = VllmUnquantizedLinearMethod()
        lm_head.quant_method.process_weights_after_loading(lm_head)
    return HeadOwner(lm_head, processor)


def to_jax(tensor: torch.Tensor) -> jnp.ndarray:
    if tensor.dtype == torch.bfloat16:
        return jnp.asarray(tensor.float().numpy(), dtype=jnp.bfloat16)
    return jnp.asarray(tensor.numpy())


def install_host_op(monkeypatch: pytest.MonkeyPatch, head: FlashNucleusHead) -> None:
    """Stands in for ``build_op(head)`` off TPU: the op runs the same jax
    function torch_tpu would run, on the host."""
    sample = flash_nucleus_op._sample_fn(head.config)

    def op(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        outputs = sample(*(to_jax(tensor) for tensor in tensors))
        return tuple(torch.tensor(np.asarray(out)) for out in outputs)

    monkeypatch.setitem(flash_nucleus_op._ops, head.config, op)


def exact_inputs(
    vocab: int, rows: int, dtype: torch.dtype, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(table [vocab, HIDDEN], hidden_states [rows, HIDDEN])`` whose logits
    do not depend on how the matmul is accumulated.

    Weights are multiples of 1/4 in [-1, 1] and hidden states multiples of
    1/2, so every partial sum is a multiple of 1/8 of magnitude at most
    HIDDEN: exact in the float32 the matmul accumulates in. CPU and TPU, torch
    and the kernel then agree bit for bit, and a test can compare ranks and
    ties exactly.
    """
    gen = torch.Generator().manual_seed(seed)
    table = torch.randint(-4, 5, (vocab, HIDDEN), generator=gen) / 4
    hidden_states = torch.randint(-2, 3, (rows, HIDDEN), generator=gen) / 2
    return table.to(dtype), hidden_states.to(dtype)


def assert_exact_sample(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    tokens: torch.Tensor,
    log_probs: torch.Tensor,
    ranks: torch.Tensor,
) -> None:
    """Checks one FlashNucleus draw against full ``[rows, vocab]`` logits.

    Every token lies in its row's support (greedy rows: the lowest-id
    argmax), ``log_probs`` is ``log softmax(logits / T)`` at the token, and
    ``ranks`` counts the logits at or above the token's.
    """
    for row, token in enumerate(tokens.tolist()):
        assert 0 <= token < logits.shape[1], (row, token)
        want = reference(
            logits[row].numpy(),
            float(temperatures[row]),
            int(top_k[row]),
            float(top_p[row]),
        )
        assert want.support[token], (row, token)
        assert abs(float(log_probs[row]) - want.log_probs[token]) < 1e-4, row
        assert int(ranks[row]) == want.ranks[token], row
