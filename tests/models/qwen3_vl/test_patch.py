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
"""Tests for the Qwen3-VL processor patches."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import Qwen3_5Config, Qwen3VLConfig
from transformers.processing_utils import ProcessorMixin
from vllm.config import ModelConfig
from vllm.model_executor.models import qwen3_vl
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.processing.context import InputProcessingContext

from vllm_torchtpu.models.qwen3_vl import patch

CALLBACKS = [
    patch.maybe_patch_qwen3_vl_image_hf_text,
    patch.maybe_patch_qwen3_vl_video_hf_text,
]


@pytest.mark.parametrize("callback", CALLBACKS)
@pytest.mark.parametrize(
    "model_config", [None, SimpleNamespace(hf_config=Qwen3_5Config())]
)
def test_other_models_are_not_patched(callback, model_config):
    assert callback(model_config) is False


def _processor(limits):
    path = snapshot_download(
        "Qwen/Qwen3-VL-8B-Instruct", allow_patterns=["*.json", "*.txt"]
    )
    model_config = ModelConfig(model=path, limit_mm_per_prompt=limits)
    return model_config, MULTIMODAL_REGISTRY.create_processor(model_config)


def _assert_same_outputs(got, want, modalities):
    assert got["prompt_token_ids"] == want["prompt_token_ids"]
    for modality in modalities:
        for got_item, want_item in zip(
            got["mm_kwargs"][modality], want["mm_kwargs"][modality], strict=True
        ):
            assert got_item.keys() == want_item.keys()
            for key, elem in want_item.items():
                if isinstance(elem.data, torch.Tensor):
                    assert torch.equal(got_item[key].data, elem.data)
                else:
                    assert got_item[key].data == elem.data


def test_maybe_patch_qwen3_vl_image_hf_text_keeps_outputs(
    monkeypatch: pytest.MonkeyPatch,
):
    """Images skip the HF dummy prompt; the prompt ids and image fields stay."""
    processor_cls = qwen3_vl.Qwen3VLMultiModalProcessor
    monkeypatch.setattr(processor_cls, "_get_hf_mm_text", processor_cls._get_hf_mm_text)
    monkeypatch.setattr(
        processor_cls, "_tpu_image_hf_text_skipped", False, raising=False
    )
    model_config, processor = _processor({"image": 2, "video": 1})
    rng = np.random.default_rng(0)
    images = [
        Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
        for h, w in ((64, 96), (128, 64))
    ]
    prompt = "<|vision_start|><|image_pad|><|vision_end|>" * 2 + "Hi"

    def run():
        mm_items = processor.info.parse_mm_data({"image": images})
        return processor(prompt, mm_items=mm_items, hf_processor_mm_kwargs={})

    want = run()
    assert patch.maybe_patch_qwen3_vl_image_hf_text(model_config) is None
    assert processor._get_hf_mm_text({"image": 2}) is None
    assert processor._get_hf_mm_text({"image": 1, "video": 1})
    got = run()
    hf_processor_cls = type(processor.info.get_hf_processor())
    monkeypatch.setattr(hf_processor_cls, "__call__", lambda self, **kw: None)
    assert processor._get_hf_mm_text({"image": 2})  # its own call keeps the text
    _assert_same_outputs(got, want, ["image"])


def test_maybe_patch_qwen3_vl_video_hf_text_keeps_outputs(
    monkeypatch: pytest.MonkeyPatch,
):
    """Videos skip the HF text vLLM drops; the prompt ids and video fields stay."""
    processor_cls = qwen3_vl.Qwen3VLMultiModalProcessor
    monkeypatch.setattr(
        processor_cls,
        "_apply_hf_processor_main",
        processor_cls._apply_hf_processor_main,
    )
    monkeypatch.setattr(
        processor_cls, "_tpu_video_hf_text_skipped", False, raising=False
    )
    monkeypatch.setattr(
        InputProcessingContext,
        "call_hf_processor",
        InputProcessingContext.call_hf_processor,
    )
    model_config, processor = _processor({"image": 1, "video": 1})
    rng = np.random.default_rng(0)
    video = rng.integers(0, 256, (4, 64, 96, 3), dtype=np.uint8)
    metadata = {
        "fps": 2.0,
        "duration": 2.0,
        "total_num_frames": 4,
        "frames_indices": [0, 1, 2, 3],
        "video_backend": "opencv",
        "do_sample_frames": False,
    }
    image = Image.fromarray(rng.integers(0, 256, (64, 96, 3), dtype=np.uint8))
    prompt = (
        "<|vision_start|><|image_pad|><|vision_end|>"
        "<|vision_start|><|video_pad|><|vision_end|>Hi"
    )

    def run():
        mm_items = processor.info.parse_mm_data(
            {"image": [image], "video": [(video, metadata)]}
        )
        return processor(prompt, mm_items=mm_items, hf_processor_mm_kwargs={})

    tokenized = []
    tokenizer_cls = type(processor.info.get_tokenizer())
    upstream_tokenize = tokenizer_cls.__call__

    def tokenize(self, text=None, *args, **kwargs):
        tokenized.append(text)
        return upstream_tokenize(self, text, *args, **kwargs)

    monkeypatch.setattr(tokenizer_cls, "__call__", tokenize)
    want = run()
    calls = len(tokenized)
    assert patch.maybe_patch_qwen3_vl_video_hf_text(model_config) is None
    got = run()
    assert len(tokenized) - calls == calls - 1  # the video's text is not tokenized
    _assert_same_outputs(got, want, ["image", "video"])


class _MixinCall:
    __call__ = ProcessorMixin.__call__


class _OwnCall:
    def __call__(self, **kwargs):
        return kwargs


@pytest.mark.parametrize(
    ("in_main", "hf_cls", "keeps_text"),
    [
        (True, _MixinCall, False),
        (False, _MixinCall, True),  # a caller outside `_apply_hf_processor_main`
        (True, _OwnCall, True),  # an HF processor with a call of its own
    ],
)
def test_video_hf_text_dropped_only_in_main(monkeypatch, in_main, hf_cls, keeps_text):
    """Only Qwen3-VL's own video call drops the text, and only through
    `ProcessorMixin.__call__`, which reads it for the tokenizer alone."""
    processor_cls = qwen3_vl.Qwen3VLMultiModalProcessor
    data = {"text": "<|video_pad|>", "videos": [np.zeros((2, 8, 8, 3), np.uint8)]}
    seen = []

    def call_hf_processor(self, hf_processor, data, *args, **kwargs):
        seen.append(data)

    def apply_hf_processor_main(self, mm_items, hf_kwargs):
        InputProcessingContext.call_hf_processor(None, hf_cls(), data)

    monkeypatch.setattr(InputProcessingContext, "call_hf_processor", call_hf_processor)
    monkeypatch.setattr(
        processor_cls, "_apply_hf_processor_main", apply_hf_processor_main
    )
    monkeypatch.setattr(
        processor_cls, "_tpu_video_hf_text_skipped", False, raising=False
    )
    model_config = SimpleNamespace(hf_config=Qwen3VLConfig())
    assert patch.maybe_patch_qwen3_vl_video_hf_text(model_config) is None
    if in_main:
        processor_cls._apply_hf_processor_main(None, None, None)
    else:
        InputProcessingContext.call_hf_processor(None, hf_cls(), data)
    assert ("text" in seen[-1]) == keeps_text
