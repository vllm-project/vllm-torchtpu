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
"""The strip resize gives the HF processors torchvision's bytes."""

from unittest import mock

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.transforms.v2 import functional as tvF
from transformers import image_processing_backends as backends
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
    Qwen2VLImageProcessor,
)
from transformers.models.qwen3_vl.video_processing_qwen3_vl import (
    Qwen3VLVideoProcessor,
)

from vllm_torchtpu.multimodal import host_parallel
from vllm_torchtpu.multimodal import mm_resize_patch as patch_mod


def _image_case():
    hwc = np.random.default_rng(1).integers(0, 256, (1754, 3034, 3), dtype=np.uint8)
    # Resizes to 756x1316: 7 strips.
    return Qwen2VLImageProcessor(), dict(images=[Image.fromarray(hwc)])


def _video_case():
    # Video processors inherit the backend's resize, so their frames take the
    # strips too: two 720x1280 frames, resized to 3 strips each under the
    # video's pixel budget.
    thwc = np.random.default_rng(2).integers(0, 256, (2, 720, 1280, 3), np.uint8)
    return Qwen3VLVideoProcessor(), dict(videos=[thwc], do_sample_frames=False)


@pytest.mark.parametrize("case", [_image_case, _video_case], ids=["image", "video"])
def test_processor_pixels_unchanged(monkeypatch, case):
    """A torchvision-backend processor gives the same pixels through the
    installed strips."""
    monkeypatch.setattr(backends, "tvF", backends.tvF)  # restored after the test
    monkeypatch.setattr(patch_mod, "_max_strips", lambda: host_parallel.POOL_THREADS)
    bounds, strips = patch_mod._bounds, []
    monkeypatch.setattr(
        patch_mod, "_bounds", lambda n, parts: strips.append(n) or bounds(n, parts)
    )
    proc, kwargs = case()
    want = proc(**kwargs, return_tensors="pt")
    patch_mod.patch_mm_resize_strips()
    got = proc(**kwargs, return_tensors="pt")
    assert want.keys() == got.keys()
    assert all(torch.equal(got[k], want[k]) for k in want)
    assert strips  # the resize ran in strips


BICUBIC, BILINEAR = tvF.InterpolationMode.BICUBIC, tvF.InterpolationMode.BILINEAR


@pytest.mark.parametrize(
    ("shape", "size"),
    [
        ((1754, 3034, 3), (1760, 3040)),  # Cosmos3's 3034x1754 JPEG, up
        ((1754, 3034, 3), (877, 1517)),  # down, odd sizes
        ((999, 1201, 4), (999, 640)),  # one pass only, 4 channels
        ((641, 1003, 3), (1300, 1003)),
        ((2, 600, 700, 3), (513, 1025)),  # a batch of images
        ((1, 2000, 3), (5, 70000)),  # fewer rows than strips
    ],
)
@pytest.mark.parametrize("interpolation", [BICUBIC, BILINEAR])
@pytest.mark.parametrize("antialias", [True, False])
@pytest.mark.parametrize("contiguous", [False, True])
def test_strips_match_torchvision(
    monkeypatch, shape, size, interpolation, antialias, contiguous
):
    """Every output byte, and the layout, equal one tvF.resize call on the
    channels-last view a PIL image converts to, or on the contiguous tensor
    transformers 5.22 hands over; each strip reaches the kernel channels-last.
    Without AVX2 or AVX512, BILINEAR goes whole to torchvision's float path."""
    monkeypatch.setattr(patch_mod, "_max_strips", lambda: host_parallel.POOL_THREADS)
    hwc = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
    image = torch.from_numpy(hwc).movedim(-1, -3)
    if contiguous:
        image = image.contiguous()
    want = tvF.resize(
        image, list(size), interpolation=interpolation, antialias=antialias
    )
    resize, strips = tvF.resize, []

    def spy(strip, *args, **kwargs):
        strips.append(strip)
        return resize(strip, *args, **kwargs)

    monkeypatch.setattr(patch_mod.tvF, "resize", spy)
    got = patch_mod.resize_in_strips(
        image, size, interpolation=interpolation, antialias=antialias
    )
    assert torch.equal(got, want)
    assert got.stride() == want.stride()
    if interpolation == BICUBIC or torch.backends.cpu.get_cpu_capability() in (
        "AVX2",
        "AVX512",
    ):
        assert strips and all(s.permute(1, 2, 0).is_contiguous() for s in strips)
    else:
        assert len(strips) == 1 and strips[0] is image


# 600x700, channels-last as a PIL image converts to; 513x1025 makes 4 strips.
_IMAGE = torch.from_numpy(
    np.random.default_rng(2).integers(0, 256, (600, 700, 3), dtype=np.uint8)
).movedim(-1, -3)


@pytest.mark.parametrize(
    ("image", "size", "kwargs", "cpu"),
    [
        (_IMAGE, [513], {"max_size": 1025}, "AVX2"),
        (_IMAGE, None, {"max_size": 1025}, "AVX2"),
        (_IMAGE, [513], {}, "AVX2"),
        (_IMAGE, [300, 400], {"interpolation": BICUBIC, "antialias": False}, "AVX2"),
        (_IMAGE, [600, 700], {}, "AVX2"),
        (_IMAGE.float(), [513, 1025], {}, "AVX2"),
        (_IMAGE[:1].contiguous(), [513, 1025], {}, "AVX2"),
        (_IMAGE, [513, 1025], {"interpolation": tvF.InterpolationMode.NEAREST}, "AVX2"),
        (_IMAGE[:, :, ::2], [513, 1025], {}, "AVX2"),
        (_IMAGE, [513, 1025], {}, "DEFAULT"),
    ],
    ids=[
        "max-size",
        "no-size",
        "one-size",
        "one-strip",
        "same-size",
        "float",
        "one-channel",
        "nearest",
        "strided",
        "bilinear-no-avx2",
    ],
)
def test_fallbacks_match_torchvision(monkeypatch, image, size, kwargs, cpu):
    """What the strips do not take is one tvF.resize call, on any host: the CPU
    capability both the strips and torchvision check is set per case."""
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: cpu)
    monkeypatch.setattr(patch_mod, "_max_strips", lambda: host_parallel.POOL_THREADS)
    run_all = mock.Mock()
    monkeypatch.setattr(host_parallel, "run_all", run_all)
    got = patch_mod.resize_in_strips(image, size, **kwargs)
    assert torch.equal(got, tvF.resize(image, size, **kwargs))
    run_all.assert_not_called()
