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
# Copied from src/vllm_torchtpu/kernels/experimental/decode_preparation.py at commit e1f83adb291c56d5a862f172a9c0ff88d3c03039
# (open PR #4467 no longer carries these regions); graduation decides their shared home.
"""Fused decode-preparation regions only DeepSeek-V4.1 calls.

Callers ask `admit` before taking these paths and keep their native
fallback; `configure` selects the policy once, before the model is traced.
"""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl

from vllm_torchtpu.models.deepseek_v41.experimental.kernels import (
    decode_preparation as prep,
)

_mode = prep.FusionMode.AUTO
_mode_used = False


def configure(mode: str | prep.FusionMode) -> None:
    """Select the policy; it must not change once a region has been traced."""
    global _mode
    mode = prep.FusionMode(mode.lower() if isinstance(mode, str) else mode)
    if _mode_used and mode is not _mode:
        raise RuntimeError(
            f"Decode fusion mode is already {_mode.value} in traced graphs; call "
            "decode_fusion.configure(...) before the model is compiled"
        )
    _mode = mode


def mode() -> prep.FusionMode:
    """The configured policy, for regions that take a static fusion mode."""
    global _mode_used
    _mode_used = True
    return _mode


def admit(region: str, problem: str | None = None, **kwargs) -> bool:
    """`decode_preparation.admit` under the configured policy."""
    return prep.admit(region, problem, mode=mode(), **kwargs)


def prefix_sum(a, axis=None, dtype=None, out=None):
    """Integer-only inclusive scan with explicit shift/add dependencies."""
    assert out is None
    if axis is None:
        a, axis = a.reshape(-1), 0
    if dtype is not None:
        a = a.astype(dtype)
    assert jnp.issubdtype(a.dtype, jnp.integer)
    distance = 1
    while distance < a.shape[axis]:
        tail = lax.slice_in_dim(a, 0, a.shape[axis] - distance, axis=axis)
        pad_shape = list(a.shape)
        pad_shape[axis] = distance
        a = a + jnp.concatenate((jnp.zeros(pad_shape, a.dtype), tail), axis=axis)
        distance *= 2
    return a


def compact_records(
    records: jax.Array, total_records: int, tb: int, *, interpret: bool = False
):
    """Valid records as flat (token, record) pairs plus per-tile pair offsets,
    in one fused region (the compressor's `_compact` scatter path)."""
    n = records.size

    def body(records):
        r = records.reshape(1, n)
        valid = (r >= 0) & (r < total_records)
        rank = prefix_sum(valid.astype(jnp.int32), axis=1) - 1
        match = valid & (rank == jnp.arange(n, dtype=jnp.int32)[:, None])
        token = jnp.sum(jnp.where(match, jnp.arange(n)[None, :], 0), axis=1)
        record = jnp.sum(jnp.where(match, r, 0), axis=1)
        boundary = (jnp.arange(n // tb + 1) * tb)[:, None]
        offsets = jnp.sum(
            valid & (jnp.arange(n)[None, :] < boundary), axis=1, dtype=jnp.int32
        )
        return jnp.stack((token, record), axis=1), offsets

    pairs, offsets = prep.fuse_function(
        body, (records,), name="decode_compact_records", interpret=interpret
    )(records)
    return pairs.reshape(-1), offsets


def unpack_cache_words(words: jax.Array, *, interpret: bool = False) -> jax.Array:
    """``[chunks, n, w]`` packed BF16-pair words as ``[2 * chunks, n, w]`` BF16:
    each chunk's low halves, then its high halves, in one Pallas call."""
    chunks, n, width = words.shape
    tile = max(v for v in range(128, 4097, 128) if n % v == 0)

    def kernel(wr, out):
        value = wr[...]
        lo = lax.bitcast_convert_type(value << 16, jnp.float32).astype(jnp.bfloat16)
        hi = lax.bitcast_convert_type(value & jnp.int32(-65536), jnp.float32).astype(
            jnp.bfloat16
        )
        out[0, ...], out[1, ...] = lo, hi

    return pl.pallas_call(
        kernel,
        grid=(chunks, n // tile),
        in_specs=[pl.BlockSpec((1, tile, width), lambda c, i: (c, i, 0))],
        out_specs=pl.BlockSpec((2, 1, tile, width), lambda c, i: (c, 0, i, 0)),
        out_shape=jax.ShapeDtypeStruct((2 * chunks, 1, n, width), jnp.bfloat16),
        name="decode_cache_word_unpack",
        interpret=interpret,
    )(words).reshape(2 * chunks, n, width)
