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
"""Decode lanes of the batched RPA kernel, from a table keyed on layer shape.

The decode kernel works on ``decode_batch_size`` sequences (lanes) at once;
the wrapper's default is 8. Fewer lanes leave VMEM for a larger KV block. With
one KV head per device, head_dim 256 and an fp8 KV cache, 8 lanes cap the KV
block at 2,816 tokens and 4 lanes allow 4,096, so a ~98K-token sequence takes
25 blocks instead of 36 and pays the fixed per-block cost (masks, stitch,
lane-chained softmax) less often: the attention call ran 15.1% faster at 64
rows and 14.6% at 112 rows (tpu7x, standalone kernel benchmark), and the
decode step 4.3% / 3.8% faster in the engine than with 8 lanes. The result is
not bit-exact against 8 lanes (max abs 4.3e-4, bf16 rounding scale).

Only that measured shape is in the table, keyed on the chip it was measured
on (TPU7x), and only for long-context deployments (``max_model_len`` of at
least the measured ~98K tokens); every other layer, and every other chip,
keeps the wrapper's default. The attention backend looks the table
up only for layers that take the tuned tiles (its ``tuned_tiles``), so the
lanes of other models do not change. The lanes reach the batched kernel entry
only: the two decode-context-parallel passes (`cp_attention`) keep the
wrapper's 8 lanes, since the table was measured on the batched decode kernel.
"""

from typing import Any

import jax.experimental.pallas.tpu as pltpu
import torch

from vllm_torchtpu.kernels.experimental.batched_rpa import configs

# (chip, kv heads per device, head_dim, fp8 KV cache) -> decode lanes.
# pltpu.ChipVersion is the chip key, typed object as in the tuned prefill table.
_DECODE_LANES: dict[tuple[object, int, int, bool], int] = {
    (pltpu.ChipVersion.TPU_7X, 1, 256, True): 4,
}
_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
# The context the table entries were measured at (tokens per sequence).
DECODE_LANES_MIN_MODEL_LEN = 98304


def decode_lanes(
    *,
    chip_version: pltpu.ChipVersion,
    num_kv_heads: int,
    head_dim: int,
    kv_cache_dtype: torch.dtype | None,
    max_model_len: int,
) -> int | None:
    """Decode lanes for a layer of this shape on this chip, or None for the
    default."""
    if max_model_len < DECODE_LANES_MIN_MODEL_LEN:
        return None
    is_fp8 = kv_cache_dtype in _FP8_DTYPES
    return _DECODE_LANES.get((chip_version, num_kv_heads, head_dim, is_fp8))


def tile_options(lanes: int | None, tuned_tiles: bool) -> configs.TileOptions:
    """The batched RPA tile options of a layer with ``lanes`` decode lanes
    (None: the wrapper's default) and the tuned tiles or not. The batched
    kernel entry (`kernel_kwargs`) and the runner's schedule check both take
    a layer's options from here, so the check plans the kernel's tiles."""
    lanes = configs.DEFAULT_TILE_OPTIONS.decode_batch_size if lanes is None else lanes
    return configs.TileOptions(decode_batch_size=lanes, tuned_tiles=tuned_tiles)


def kernel_kwargs(lanes: int | None, tuned_tiles: bool = False) -> dict[str, Any]:
    """Keyword arguments that give a batched RPA program ``lanes`` lanes and
    the tuned tiles or not: none for the wrapper's defaults."""
    options = tile_options(lanes, tuned_tiles)
    if options == configs.DEFAULT_TILE_OPTIONS:
        return {}
    return {"tile_options": options}
