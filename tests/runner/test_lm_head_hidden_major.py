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
"""An LM head stored [hidden, vocab shard] projects like vLLM's layout."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import vllm.model_executor.layers.logits_processor as lp_module
import vllm.model_executor.layers.vocab_parallel_embedding as vpe

from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    HiddenMajorLMHeadMethod,
    lm_head_vocab_shard,
)
from vllm_torchtpu.runner import utils as runner_utils


def _head(weight, cls=vpe.ParallelLMHead):
    head = cls.__new__(cls)
    torch.nn.Module.__init__(head)
    head.weight = torch.nn.Parameter(weight, requires_grad=False)
    head.quant_method = vpe.UnquantizedEmbeddingMethod()
    return head


def _processor(head_dtype=None):
    config = SimpleNamespace(model_config=SimpleNamespace(head_dtype=head_dtype))
    with patch.object(lp_module, "get_current_vllm_config", return_value=config):
        return lp_module.LogitsProcessor(40)


def _model(head, processor=None):
    model = torch.nn.Module()
    model.lm_head = head
    model.logits_processor = _processor() if processor is None else processor
    model.model = torch.nn.Module()
    return model


def _relayout(model):
    with (
        patch.object(
            runner_utils, "_host_to_row_major", lambda host, device: host.to(device)
        ),
        patch.object(runner_utils, "_install_entry_layout_pin") as pin,
    ):
        changed = runner_utils.relayout_lm_head(model)
    return changed, pin


@pytest.mark.parametrize("bias", [False, True])
# Serving sets head_dtype to the model dtype, here the weight's.
@pytest.mark.parametrize("head_dtype", [None, torch.float32])
def test_hidden_major_head_projects_like_the_vocab_major_head(bias, head_dtype):
    # Small integers: every sum is exact, so any accumulation order agrees.
    weight = torch.randint(-3, 4, (40, 16)).float()
    x = torch.randint(-3, 4, (2, 5, 16)).float()
    b = torch.randint(-3, 4, (40,)).float() if bias else None
    head = _head(weight.clone())
    processor = _processor(head_dtype)
    # The projection behind LogitsProcessor._get_logits and get_logits.
    want = processor._apply_head(head, x, b)
    assert lm_head_vocab_shard(head) == 40
    changed, pin = _relayout(_model(head, processor))
    assert changed
    pin.assert_called_once_with()
    assert head.weight.shape == (16, 40)
    assert torch.equal(head.weight, weight.t())
    assert isinstance(head.quant_method, HiddenMajorLMHeadMethod)
    assert lm_head_vocab_shard(head) == 40
    assert torch.equal(processor._apply_head(head, x, b), want)
    with pytest.raises(RuntimeError):
        head.quant_method.embedding(head, torch.tensor([1]))
    # A second pass leaves the stored head alone.
    assert not _relayout(_model(head))[0]
    assert head.weight.shape == (16, 40)


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("tied", "tied"),
        ("tied_elsewhere", "tied"),
        ("embedding_head", "not a ParallelLMHead"),
        ("fp32_head", "head_dtype"),
        ("quantized", "uses object"),
        ("lora_processor", "logits_processor is a"),
    ],
)
def test_head_kept_when_its_weight_is_read_another_way(case, reason):
    weight = torch.randn(40, 16).to(torch.bfloat16)
    head = _head(
        weight,
        vpe.VocabParallelEmbedding if case == "embedding_head" else vpe.ParallelLMHead,
    )
    processor = _processor(torch.float32 if case == "fp32_head" else None)
    if case == "lora_processor":
        # LoRA's wrapper keeps the processor as `base_layer`, no `head_dtype`.
        wrapper = torch.nn.Module()
        wrapper.base_layer = processor
        processor = wrapper
    model = _model(head, processor)
    if case == "quantized":
        head.quant_method = object()
    elif case == "tied":
        model.model.embed_tokens = torch.nn.Module()
        model.model.embed_tokens.weight = head.weight
    elif case == "tied_elsewhere":
        model.transformer = torch.nn.Module()
        model.transformer.wte = torch.nn.Module()
        model.transformer.wte.weight = head.weight
    elif case == "embedding_head":
        # Mamba3 ties by using the backbone's embedding module as the head.
        model.backbone = torch.nn.Module()
        model.backbone.embedding = head
    method = head.quant_method
    assert reason in runner_utils._lm_head_kept_reason(model, head, processor)
    changed, pin = _relayout(model)
    assert not changed
    pin.assert_not_called()
    assert head.weight.shape == (40, 16)
    assert head.quant_method is method
