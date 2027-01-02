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
"""Tests for the Qwen3-VL patches: the processor's skipped HF text, the
encoder budget inputs and the host item selection."""

import contextlib
import inspect
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import (
    Qwen3_5Config,
    Qwen3_5MoeConfig,
    Qwen3Config,
    Qwen3VLConfig,
    Qwen4ExpConfig,
)
from transformers.processing_utils import ProcessorMixin
from vllm.config import ModelConfig
from vllm.model_executor.models import qwen3_vl
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.processing.context import InputProcessingContext
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from vllm_torchtpu import utils
from vllm_torchtpu.models.qwen3_vl import patch
from vllm_torchtpu.runner.mm_encoder_manager import SupportsEncoderBudgetInputs

CALLBACKS = [
    patch.maybe_patch_qwen3_vl_hf_text,
    patch.maybe_patch_qwen3_vl_budget_inputs,
]


@pytest.mark.parametrize("callback", CALLBACKS)
@pytest.mark.parametrize(
    "model_config",
    [
        None,
        SimpleNamespace(hf_config=Qwen3Config()),
        SimpleNamespace(hf_config=Qwen4ExpConfig()),
    ],
)
def test_other_models_are_not_patched(callback, model_config):
    assert callback(model_config) is False


@pytest.mark.parametrize("callback", CALLBACKS)
@pytest.mark.parametrize(
    "hf_config",
    [Qwen3_5Config(), Qwen3_5MoeConfig()],
    ids=lambda v: type(v).__name__,
)
def test_qwen3_5_models_are_patched(monkeypatch, callback, hf_config):
    _unpatched_qwen3_vl(monkeypatch)
    _unpatched_processor(monkeypatch)
    assert callback(SimpleNamespace(hf_config=hf_config)) is None


def _unpatched_qwen3_vl(monkeypatch):
    """Upstream's Qwen3-VL class without the budget-inputs patch, which the
    test may apply: monkeypatch restores the class after it."""
    model_cls = qwen3_vl.Qwen3VLForConditionalGeneration
    for hook in ("prepare_encoder_budget_inputs", "finish_warmup_merge"):
        monkeypatch.setattr(model_cls, hook, None, raising=False)
        monkeypatch.delattr(model_cls, hook)
    select = inspect.unwrap(model_cls.select_encoder_cudagraph_items)
    monkeypatch.setattr(model_cls, "select_encoder_cudagraph_items", select)
    return model_cls


def test_budget_inputs_patch_installs_its_hooks_once(monkeypatch):
    """Applied twice, the patch gives Qwen3-VL each encoder hook once, and its
    models the capability the encoder manager checks, even one checked before
    the patch (ABCMeta caches that answer)."""
    model_cls = _unpatched_qwen3_vl(monkeypatch)
    select = model_cls.select_encoder_cudagraph_items
    model = object.__new__(model_cls)
    assert not isinstance(model, SupportsEncoderBudgetInputs)
    model_config = SimpleNamespace(hf_config=Qwen3VLConfig())
    for _ in range(2):
        assert patch.maybe_patch_qwen3_vl_budget_inputs(model_config) is None
    assert (
        model_cls.prepare_encoder_budget_inputs is patch._prepare_encoder_budget_inputs
    )
    assert model_cls.select_encoder_cudagraph_items.__wrapped__ is select
    assert model_cls.finish_warmup_merge is patch._finish_warmup_merge
    assert isinstance(model, SupportsEncoderBudgetInputs)


@pytest.mark.parametrize("sync_fails", [False, True])
def test_finish_warmup_merge_reads_then_drops_the_deepstack_inputs(
    monkeypatch, sync_fails
):
    """A merge without a forward reads the deepstack inputs it staged in
    upstream's buffers as the forward would, then zeroes them even when that
    read fails."""
    model = object.__new__(qwen3_vl.Qwen3VLForConditionalGeneration)
    # The buffers upstream's deepstack methods read, staged as a merge does.
    model.deepstack_num_level = 2
    model.deepstack_input_embeds = [torch.zeros(32, 4) for _ in range(2)]
    model._set_deepstack_input_embeds(torch.ones(2, 16, 4))
    synced = []

    def synchronize_tensors(tensors):
        synced.append(torch.stack(tensors))
        if sync_fails:
            raise RuntimeError("sync failed")

    monkeypatch.setattr(utils, "synchronize_tensors", synchronize_tensors)
    with pytest.raises(RuntimeError) if sync_fails else contextlib.nullcontext():
        patch._finish_warmup_merge(model, 16)
    assert len(synced) == 1 and torch.equal(synced[0], torch.ones(2, 16, 4))
    assert not any(rows.any() for rows in model.deepstack_input_embeds)


def _processor(limits):
    path = snapshot_download(
        "Qwen/Qwen3-VL-8B-Instruct", allow_patterns=["*.json", "*.txt"]
    )
    model_config = ModelConfig(model=path, limit_mm_per_prompt=limits)
    return model_config, MULTIMODAL_REGISTRY.create_processor(model_config)


def _unpatched_processor(monkeypatch):
    """Qwen3-VL's processor before the HF text patch, which the test may
    apply: monkeypatch restores what the patch replaces after the test."""
    processor_cls = qwen3_vl.Qwen3VLMultiModalProcessor
    for name in ("_get_hf_mm_text", "_apply_hf_processor_main"):
        monkeypatch.setattr(processor_cls, name, getattr(processor_cls, name))
    monkeypatch.setattr(
        InputProcessingContext,
        "call_hf_processor",
        InputProcessingContext.call_hf_processor,
    )
    for flag in ("_tpu_image_hf_text_skipped", "_tpu_video_hf_text_skipped"):
        monkeypatch.setattr(processor_cls, flag, False, raising=False)
    return processor_cls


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


def test_maybe_patch_qwen3_vl_hf_text_keeps_image_outputs(
    monkeypatch: pytest.MonkeyPatch,
):
    """Images skip the HF dummy prompt; the prompt ids and image fields stay."""
    _unpatched_processor(monkeypatch)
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
    assert patch.maybe_patch_qwen3_vl_hf_text(model_config) is None
    assert processor._get_hf_mm_text({"image": 2}) is None
    assert processor._get_hf_mm_text({"image": 1, "video": 1})
    got = run()
    hf_processor_cls = type(processor.info.get_hf_processor())
    monkeypatch.setattr(hf_processor_cls, "__call__", lambda self, **kw: None)
    assert processor._get_hf_mm_text({"image": 2})  # its own call keeps the text
    _assert_same_outputs(got, want, ["image"])


def test_maybe_patch_qwen3_vl_hf_text_keeps_video_outputs(
    monkeypatch: pytest.MonkeyPatch,
):
    """Videos skip the HF text vLLM drops; the prompt ids and video fields stay."""
    _unpatched_processor(monkeypatch)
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
    assert patch.maybe_patch_qwen3_vl_hf_text(model_config) is None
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
    processor_cls = _unpatched_processor(monkeypatch)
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
    model_config = SimpleNamespace(hf_config=Qwen3VLConfig())
    assert patch.maybe_patch_qwen3_vl_hf_text(model_config) is None
    if in_main:
        processor_cls._apply_hf_processor_main(None, None, None)
    else:
        InputProcessingContext.call_hf_processor(None, hf_cls(), data)
    assert ("text" in seen[-1]) == keeps_text


@pytest.mark.parametrize(
    ("modality", "pixel_dtype"),
    [
        ("image", torch.uint8),
        ("video", torch.uint8),
        # The warm-up stand-in, in the template's dtype: uint8 when the device
        # normalizes pixels, else the model's.
        (None, torch.uint8),
        (None, torch.bfloat16),
    ],
)
def test_budget_inputs_match_upstream_metadata_padded(modality, pixel_dtype):
    """The budget-inputs hook gives upstream's encoder metadata in its first rows
    and zeros after them, with the template's sequence count for images and
    videos alike (on the CPU, where both build the tables)."""
    tower_cls = qwen3_vl.Qwen3_VisionTransformer
    grid_side, merge, hidden, rope = 8, 2, 32, 16
    torch.manual_seed(0)
    cache = torch.randn(64, rope)
    visual = SimpleNamespace(
        spatial_merge_size=merge,
        num_grid_per_side=grid_side,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        pos_embed=torch.nn.Embedding(grid_side**2, hidden).to(torch.bfloat16),
        rotary_pos_emb=SimpleNamespace(
            cos_sin_cache=cache, get_cos_sin=lambda n: cache[:n].chunk(2, dim=-1)
        ),
        _rot_pos_ids_cache={},
        attn_backend=AttentionBackendEnum.TORCH_SDPA,
        hidden_size=hidden,
        tp_size=1,
        fp8_padded_hidden_size=None,
    )
    visual.fast_pos_embed_interpolate = lambda grid: torch.cat(
        [
            qwen3_vl.pos_embed_interpolate_native(
                visual.pos_embed.weight, t, h, w, grid_side, merge, visual.dtype
            )
            for t, h, w in grid
        ]
    )
    for name in ("rot_pos_ids", "rot_pos_emb", "prepare_encoder_metadata"):
        setattr(visual, name, MethodType(getattr(tower_cls, name), visual))
    model_cls = qwen3_vl.Qwen3VLForConditionalGeneration
    model = SimpleNamespace(visual=visual)
    for name in (
        "get_input_modality",
        "_get_grid_thw_by_modality",
        "_get_pixel_values_by_modality",
    ):
        setattr(model, name, MethodType(getattr(model_cls, name), model))

    rows = 64
    grid = [[1, 8, 8]] if modality is None else [[1, 4, 6], [2, 6, 2]]
    n = sum(t * h * w for t, h, w in grid)
    pixels = torch.randint(0, 256, (n, 12), dtype=pixel_dtype)
    max_frames_per_batch = 8
    template = {
        "pixel_values": torch.zeros(rows, 12, dtype=pixel_dtype),
        "pos_embeds": torch.zeros(rows, hidden, dtype=torch.bfloat16),
        "cu_seqlens": torch.zeros(max_frames_per_batch + 1, dtype=torch.int32),
    }
    pixel_key = "pixel_values" if modality == "image" else "pixel_values_videos"
    mm_kwargs = {pixel_key: pixels, f"{modality}_grid_thw": torch.tensor(grid)}
    got = patch._prepare_encoder_budget_inputs(
        model, None if modality is None else mm_kwargs, template, upload=torch.clone
    )
    want = visual.prepare_encoder_metadata(
        grid, max_frames_per_batch=max_frames_per_batch
    )
    if modality is None:
        (stand_in,) = got["pixel_values"].parts
        assert stand_in.shape == template["pixel_values"].shape
        assert stand_in.dtype == pixel_dtype
    else:
        assert got["pixel_values"] is pixels
    for key in ("pos_embeds", "rotary_pos_emb_cos", "rotary_pos_emb_sin"):
        assert got[key].shape[0] == rows
        assert torch.equal(got[key][:n], want[key].to(got[key].dtype)), key
        assert not got[key][n:].any(), key
    for key in ("cu_seqlens", "max_seqlen"):
        assert torch.equal(torch.as_tensor(got[key]), torch.as_tensor(want[key])), key
    assert got["sequence_lengths"] is None
    assert want["sequence_lengths"] is None


@pytest.mark.parametrize("modality", ["image", "video"])
@pytest.mark.parametrize(
    ("device", "indices", "selected_again"),
    [
        ("cpu", [2, 0, 1], False),
        ("cpu", [2, 0, 1], True),
        ("meta", [2, 0, 1], False),
        ("cpu", [], False),
        ("cpu", [], True),
    ],
)
def test_host_item_selection_matches_upstream(
    monkeypatch, modality, device, indices, selected_again
):
    """The installed selection leaves the selected items' host pixels as
    slices, which hold upstream's concatenation in order, also for a group of
    a split batch; device pixels and empty selections are upstream's."""
    model_cls = _unpatched_qwen3_vl(monkeypatch)
    upstream = model_cls.select_encoder_cudagraph_items
    patch.maybe_patch_qwen3_vl_budget_inputs(SimpleNamespace(hf_config=Qwen3VLConfig()))
    select = model_cls.select_encoder_cudagraph_items
    model = SimpleNamespace()
    for name in (
        "get_input_modality",
        "_get_grid_thw_by_modality",
        "_get_pixel_values_by_modality",
    ):
        setattr(model, name, MethodType(getattr(model_cls, name), model))
    grid = [[1, 2, 4], [2, 4, 2], [1, 4, 4]]
    pixels = torch.randn(sum(t * h * w for t, h, w in grid), 3).to(device)
    pixel_key = "pixel_values" if modality == "image" else "pixel_values_videos"
    mm_kwargs = {pixel_key: pixels, f"{modality}_grid_thw": torch.tensor(grid)}
    want = upstream(model, mm_kwargs, indices)
    if selected_again:
        mm_kwargs = select(model, mm_kwargs, [0, 1, 2])
    got = select(model, mm_kwargs, indices)
    assert got.keys() == want.keys()
    if device == "cpu" and indices:
        assert torch.equal(got[pixel_key].joined(), want[pixel_key])
    else:
        assert isinstance(got[pixel_key], torch.Tensor)
        assert got[pixel_key].shape == want[pixel_key].shape
        assert got[pixel_key].device == want[pixel_key].device
    assert got[f"{modality}_grid_thw"] == want[f"{modality}_grid_thw"]
