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
"""Tensor layout contracts between Qwen4Exp attention stages."""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass
from typing import Literal

import torch

_TPU_LANE_SIZE = 128
_FP8_SUBLANE_PACK = 4
_KV_PAIR_LEN = 2

# ── 1. Pure data types ─────────────────────────────────────────────────────


class Axis(enum.StrEnum):
    """Named tensor axes used in Qwen4Exp attention layout contracts."""

    T = "T"
    H_KV = "H_kv"
    G = "G"
    D = "D"
    KV = "KV"


H_Q = (Axis.H_KV, Axis.G)
LaneAlign = int | Literal["page_size"]


@dataclass(frozen=True)
class TensorLayout:
    """Major-to-minor axes + TPU sublane packing and lane alignment."""

    axes: tuple[Axis | tuple[Axis, ...], ...]
    dtype: torch.dtype
    pack_sublane: bool = False  # splits axes[-2] -> (ceil(d/p), p), p = 4 // itemsize
    lane_align: LaneAlign = 1  # pads axes[-1] to multiple (128 or max(128, page_size))
    fold_lanes: bool = False  # folds axes[-1] > 128 into axes[-2] for 8-bit KV
    quantized: bool = False  # static KV scales already applied


@dataclass(frozen=True)
class QKVLayout:
    """Boundary contract between Step 1 (QKVProj) and Step 2 (CoreAttn)."""

    q: TensorLayout
    kv: TensorLayout | tuple[TensorLayout, TensorLayout]


# ── 2. Concrete attention layouts ──────────────────────────────────────────


def unfused_o(dtype: torch.dtype = torch.bfloat16) -> TensorLayout:
    """Returns the unfused attention output layout ``[T, (H_kv, G), D]``."""
    return TensorLayout((Axis.T, H_Q, Axis.D), dtype)


def unfused_qkv(dtype: torch.dtype = torch.bfloat16) -> QKVLayout:
    """Returns the unfused separate ``(q, (k, v))`` layout contract."""
    k = TensorLayout((Axis.T, Axis.H_KV, Axis.D), dtype)
    return QKVLayout(q=unfused_o(dtype), kv=(k, k))


def packed_q(dtype: torch.dtype = torch.bfloat16) -> TensorLayout:
    """Returns the TPU sublane-packed query layout ``[H_kv, T, G, D]``."""
    return TensorLayout(
        (Axis.H_KV, Axis.T, Axis.G, Axis.D),
        dtype,
        pack_sublane=True,
        lane_align=_TPU_LANE_SIZE,
    )


def kv_nhd(
    dtype: torch.dtype = torch.float8_e4m3fn,
    *,
    fold_lanes: bool = True,
    quantized: bool = True,
) -> TensorLayout:
    """Returns the TPU sublane-packed NHD KV layout ``[T, (H_kv, KV), D]``."""
    return TensorLayout(
        (Axis.T, (Axis.H_KV, Axis.KV), Axis.D),
        dtype,
        pack_sublane=True,
        lane_align=_TPU_LANE_SIZE,
        fold_lanes=fold_lanes,
        quantized=quantized,
    )


def kv_hnd(
    dtype: torch.dtype = torch.float8_e4m3fn, *, quantized: bool = True
) -> TensorLayout:
    """Returns the TPU sublane-packed HND KV layout ``[(H_kv, KV), D, T]``."""
    return TensorLayout(
        ((Axis.H_KV, Axis.KV), Axis.D, Axis.T),
        dtype,
        pack_sublane=True,
        lane_align="page_size",
        quantized=quantized,
    )


# ── 3. Verification mechanics ──────────────────────────────────────────────


def expected_shape(
    layout: TensorLayout,
    *,
    t: int,
    h_kv: int,
    g: int,
    d: int,
    page_size: int = _TPU_LANE_SIZE,
) -> tuple[int, ...]:
    """Computes the physical shape for a layout and logical axis sizes."""
    vals = {Axis.T: t, Axis.H_KV: h_kv, Axis.G: g, Axis.D: d, Axis.KV: _KV_PAIR_LEN}
    sizes = [
        math.prod(vals[a] for a in (group if isinstance(group, tuple) else (group,)))
        for group in layout.axes
    ]
    p = _FP8_SUBLANE_PACK // layout.dtype.itemsize
    if layout.fold_lanes and p >= _FP8_SUBLANE_PACK and sizes[-1] > _TPU_LANE_SIZE:
        fold = math.ceil(sizes[-1] / _TPU_LANE_SIZE)
        while fold > 1 and sizes[-1] % (fold * _TPU_LANE_SIZE) != 0:
            fold //= 2
        sizes[-2] *= fold
        sizes[-1] //= fold
    align = (
        max(_TPU_LANE_SIZE, page_size)
        if layout.lane_align == "page_size"
        else layout.lane_align
    )
    sizes[-1] = math.ceil(sizes[-1] / align) * align
    if not layout.pack_sublane:
        return tuple(sizes)
    return (*sizes[:-2], math.ceil(sizes[-2] / p), p, sizes[-1])


def verify_tensor(
    layout: TensorLayout,
    tensor: torch.Tensor,
    *,
    t: int,
    h_kv: int,
    g: int,
    d: int,
    page_size: int = _TPU_LANE_SIZE,
) -> None:
    """Validates that a tensor matches a layout's physical shape and dtype."""
    shape = expected_shape(layout, t=t, h_kv=h_kv, g=g, d=d, page_size=page_size)
    if tuple(tensor.shape) != shape or tensor.dtype != layout.dtype:
        raise ValueError(
            f"Expected {shape} {layout.dtype}, "
            f"got {tuple(tensor.shape)} {tensor.dtype}."
        )


def verify_qkv(
    layout: QKVLayout,
    q: torch.Tensor,
    kv: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    *,
    t: int,
    h_kv: int,
    g: int,
    d: int,
    page_size: int = _TPU_LANE_SIZE,
) -> None:
    """Validates query and key/value tensors against a ``QKVLayout``."""
    verify_tensor(layout.q, q, t=t, h_kv=h_kv, g=g, d=d, page_size=page_size)
    if isinstance(layout.kv, tuple):
        if not isinstance(kv, tuple) or len(kv) != _KV_PAIR_LEN:
            raise ValueError("Expected separate (k, v) tensors.")
        verify_tensor(
            layout.kv[0], kv[0], t=t, h_kv=h_kv, g=g, d=d, page_size=page_size
        )
        verify_tensor(
            layout.kv[1], kv[1], t=t, h_kv=h_kv, g=g, d=d, page_size=page_size
        )
    else:
        if not isinstance(kv, torch.Tensor):
            raise TypeError("Expected packed kv tensor.")
        verify_tensor(layout.kv, kv, t=t, h_kv=h_kv, g=g, d=d, page_size=page_size)
