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
"""Multimodal processors' uint8 image resize on several host threads.

The HF torchvision-backend processors resize each image with `tvF.resize`. On
uint8 CPU images that is torch's Pillow-SIMD port, which runs on one thread
whatever the torch thread count, and a large image's resize takes much of the HF
step. The kernel is separable with a uint8 intermediate: a horizontal pass
computes each output row from its input row, then a vertical pass each output
column from its input column, with weights that depend only on that dimension's
sizes. `resize_in_strips` runs the passes as row and column strips, each a
`tvF.resize` of its own on the host copy pool, so every output byte comes from
the same kernel, weights and inputs as the whole-image call.

`TorchvisionBackend.resize` looks `tvF` up in its module at each call, so the
patch gives that module a `tvF` whose `resize` is `resize_in_strips`.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import torch
from torchvision.transforms.v2 import functional as tvF
from transformers import image_processing_backends as backends

from vllm_torchtpu.multimodal import host_parallel

# TODO(https://github.com/pytorch/pytorch/issues/209604):
# delete this module once torch's antialiased uint8 resize splits its rows over
# threads.

# The kernel writes ~1.7 ns per output pixel (9 ms for 3040x1760), so a strip of
# this many pixels runs ~0.2 ms, ten times what handing it to a thread costs.
MIN_STRIP_PIXELS = 1 << 17


@functools.cache
def _max_strips() -> int:
    """The pool's thread count, once: `threads` reads the cgroup files."""
    return host_parallel.threads(host_parallel.POOL_THREADS)


def _bounds(n: int, parts: int) -> list[tuple[int, int]]:
    """`parts` contiguous ranges covering range(n), none empty."""
    parts = min(parts, n)
    return [(n * i // parts, n * (i + 1) // parts) for i in range(parts)]


def _native_uint8(
    image: torch.Tensor, interpolation: str | tvF.InterpolationMode | int
) -> bool:
    """Whether `tvF.resize` resizes `image` with torch's uint8 kernel in two
    uint8 passes (a float path would round once, at the end), with 3 or 4
    channels, channels-last (as a PIL image converts to) or contiguous (as
    transformers 5.22 hands it over): the kernel gives both the same bytes."""
    if (
        not isinstance(image, torch.Tensor)
        or image.dtype != torch.uint8
        or image.device.type != "cpu"
        or image.ndim < 3
    ):
        return False
    if interpolation == tvF.InterpolationMode.BILINEAR:
        if torch.backends.cpu.get_cpu_capability() not in ("AVX2", "AVX512"):
            return False
    elif interpolation != tvF.InterpolationMode.BICUBIC:
        return False
    *_, c, h, w = image.shape
    flat = image.reshape(-1, c, h, w)
    return c in (3, 4) and (
        flat.is_contiguous() or flat.is_contiguous(memory_format=torch.channels_last)
    )


def resize_in_strips(
    image: torch.Tensor,
    size: list[int] | None,
    interpolation: str | tvF.InterpolationMode | int = tvF.InterpolationMode.BILINEAR,
    max_size: int | None = None,
    antialias: bool | None = True,
) -> torch.Tensor:
    """`tvF.resize`, with large uint8 image resizes split into strips on
    `host_parallel`'s pool."""
    if (
        max_size is not None
        or size is None
        or len(size) != 2
        or not _native_uint8(image, interpolation)
    ):
        return tvF.resize(
            image,
            size,
            interpolation=interpolation,
            max_size=max_size,
            antialias=antialias,
        )
    h2, w2 = size
    *lead, c, h, w = image.shape
    strips = min(_max_strips(), h2 * w2 // MIN_STRIP_PIXELS)
    if strips < 2 or (h, w) == (h2, w2):
        return tvF.resize(image, size, interpolation=interpolation, antialias=antialias)

    # Each strip is a channels-last copy, which the kernel reads in place: on
    # any other layout it would first copy it under `at::parallel_for`.
    def one(src: np.ndarray, out_size: list[int]) -> np.ndarray:
        t = torch.from_numpy(np.ascontiguousarray(src)).permute(2, 0, 1)
        out = tvF.resize(t, out_size, interpolation=interpolation, antialias=antialias)
        return out.permute(1, 2, 0).numpy()

    src = image.reshape(-1, c, h, w).permute(0, 2, 3, 1).numpy()  # (N, H, W, C) view
    n = src.shape[0]
    out = np.empty((n, h2, w2, c), np.uint8)
    mid = src
    if w2 != w:
        mid = np.empty((n, h, w2, c), np.uint8) if h2 != h else out

        def horizontal(task: tuple[int, int, int]) -> None:
            i, a, b = task
            np.copyto(mid[i, a:b], one(src[i, a:b], [b - a, w2]))

        tasks = [(i, a, b) for i in range(n) for a, b in _bounds(h, strips)]
        host_parallel.run_all(functools.partial(horizontal, t) for t in tasks)
    if h2 != h:

        def vertical(task: tuple[int, int, int]) -> None:
            i, a, b = task
            np.copyto(out[i, :, a:b], one(mid[i, :, a:b], [h2, b - a]))

        tasks = [(i, a, b) for i in range(n) for a, b in _bounds(w2, strips)]
        host_parallel.run_all(functools.partial(vertical, t) for t in tasks)
    result = torch.from_numpy(out).permute(0, 3, 1, 2).reshape(*lead, c, h2, w2)
    # In the input's layout, as `tvF.resize` returns it.
    return result.contiguous() if image.is_contiguous() else result


class _StripResizeFunctional:
    """`torchvision.transforms.v2.functional`, with `resize_in_strips` as
    its `resize`."""

    resize = staticmethod(resize_in_strips)

    def __getattr__(self, name: str) -> Any:
        return getattr(tvF, name)


def patch_mm_resize_strips() -> None:
    """Resize the HF processors' uint8 images in strips on the host pool."""
    # The proxy stands in for the module: every name but `resize` is tvF's.
    # pyrefly: ignore[bad-assignment]
    backends.tvF = _StripResizeFunctional()
