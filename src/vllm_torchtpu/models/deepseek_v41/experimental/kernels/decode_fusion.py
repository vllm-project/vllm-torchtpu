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

Callers ask `decode_preparation.admit` before taking these paths and keep
their native fallback.
"""

import jax
import jax.numpy as jnp

from vllm_torchtpu.kernels.experimental.deepseek_v41 import decode_preparation as prep


def compact_records(
    records: jax.Array, total_records: int, tb: int, *, interpret: bool = False
):
    """Valid records as flat (token, record) pairs plus per-tile pair offsets,
    in one fused region (the compressor's `_compact` scatter path)."""
    n = records.size

    def body(records):
        r = records.reshape(1, n)
        valid = (r >= 0) & (r < total_records)
        rank = prep.prefix_sum(valid.astype(jnp.int32), axis=1) - 1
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
