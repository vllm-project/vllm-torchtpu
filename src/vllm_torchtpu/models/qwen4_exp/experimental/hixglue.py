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
"""HIX-GLUE switches and helpers for Qwen3.8 16-row outside-K glue levers.

Each lever is behind a registered, hashed, strict env key ("0" default, "1" on,
anything else raises):

  VLLM_TPU_HXG_SINK_LAYOUT  SL   Pad MTP draft shared-selection buffers to a
                                 multiple of 128 lanes (row-major on device);
                                 readers slice the logical width back.
  VLLM_TPU_HXG_GDN_META     GM   Enable shared GDN metadata at every bucket
                                 (including 16-row buckets, overriding
                                 VLLM_TPU_MK_GDN_META_DEDUP_MIN_ROWS; requires
                                 VLLM_TPU_MK_GDN_META_DEDUP=1).
  VLLM_TPU_HXG_PLE_ONE      PF0  Resident PLE lookup in one gather per
                                 megakernel bucket (treats min_rows as 0;
                                 requires VLLM_TPU_PLE_LOOKUP_CHUNK_TOKENS>=64).
"""

from __future__ import annotations

import logging
from typing import Any

KEYS = (
    "VLLM_TPU_HXG_SINK_LAYOUT",
    "VLLM_TPU_HXG_GDN_META",
    "VLLM_TPU_HXG_PLE_ONE",
)
BIND_PREFIX = "q38 HIX-GLUE "
LANES = 128

logger = logging.getLogger("vllm.vllm_torchtpu.hixglue")


def on(key: str) -> bool:
    """True iff the registered strict key `key` is '1'."""
    assert key in KEYS, key
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs

    return envs.environment_variables[key]() == "1"


def bind_line(key: str, rank: Any, detail: str) -> str:
    """Log and return the per-rank bind-time engagement line for `key`."""
    assert key in KEYS, key
    msg = f"{BIND_PREFIX}{key} bound rank {rank}: {detail}"
    logger.info(msg)
    return msg


def rank_of(obj: Any) -> Any:
    """Return this process's TP rank for a bind line (`obj.tp_rank` or vLLM TP)."""
    r = getattr(obj, "tp_rank", None)
    if r is not None:
        return r
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        return get_tensor_model_parallel_rank()
    except Exception:  # noqa: BLE001
        return "?"


def sink_alloc_width(width: int) -> int:
    """Allocated width of shared-selection buffers (`width` off, multiple of 128 on)."""
    if not on("VLLM_TPU_HXG_SINK_LAYOUT"):
        return int(width)
    return -(-int(width) // LANES) * LANES


def pad_cols(t: Any, width: int, fill: int = -1) -> Any:
    """Pad `t [..., w]` to `[..., width]` with `fill` (no-op when `w == width`)."""
    w = int(t.shape[-1])
    if w == int(width):
        return t
    assert w < int(width), (w, width)
    import torch.nn.functional as F

    return F.pad(t, (0, int(width) - w), value=fill)


def ple_min_rows(min_rows: int, chunk_tokens: int, rank: Any) -> int:
    """PF0: PLE lookup min-rows gate (0 with VLLM_TPU_HXG_PLE_ONE on)."""
    if not on("VLLM_TPU_HXG_PLE_ONE"):
        return int(min_rows)
    if int(chunk_tokens) < 64:
        raise ValueError(
            "VLLM_TPU_HXG_PLE_ONE=1 needs VLLM_TPU_PLE_LOOKUP_CHUNK_TOKENS >= 64 "
            f"(one gather per megakernel bucket); it is {int(chunk_tokens)}"
        )
    bind_line(
        "VLLM_TPU_HXG_PLE_ONE",
        rank,
        "resident PLE lookup: one gather of the step's tokens at every bucket "
        f"<= {int(chunk_tokens)} rows (VLLM_TPU_PLE_LOOKUP_CHUNK_MIN_ROWS "
        f"{int(min_rows)} -> 0, chunk tokens {int(chunk_tokens)})",
    )
    return 0


def logical_cols(t: Any, width: int) -> Any:
    """Slice the first `width` columns of `t` (no-op when `t.shape[-1] == width`)."""
    if int(t.shape[-1]) == int(width):
        return t
    return t[..., : int(width)]
