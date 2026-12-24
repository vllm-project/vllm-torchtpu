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
"""The explicit chunk prepare's packed layout (eight chunks a 256-lane tile)
against its per-chunk one, with exact FP32 products standing in for the MXU
forms (CPU): checks where every chunk's values go, not the MXU's bits."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.kimi_k3.kernels import prefill_megakernel as k


class _ExactMxu:
    """`kda_mxu.Mxu`'s product interface as exact FP32 products (the
    default-precision right operand still rounded to BF16)."""

    def products(self, pairs):
        return [_dot(x, y.astype(jnp.bfloat16).astype(jnp.float32)) for x, y in pairs]

    def highest(self, pairs):
        return [_dot(x, y) for x, y in pairs]

    def weight_pieces(self, y):
        return {"y": y}

    def highest_tiles(self, products):
        return [_dot(x, pieces["y"]) for x, pieces in products]


def _dot(x, y):
    return jnp.dot(
        x, y, precision=jax.lax.Precision.HIGHEST, preferred_element_type=jnp.float32
    )


@pytest.mark.parametrize("batch", [8, 24])
def test_packed_prepare_matches_per_chunk(batch, monkeypatch):
    rng = np.random.default_rng(batch)
    chunk, channels = k._KDA_CHUNK, 128

    def unit_rows(shape):
        x = rng.standard_normal(shape)
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    inputs = [
        jnp.asarray(x, jnp.float32)
        for x in (
            unit_rows((batch, chunk, channels)) * channels**-0.5,
            unit_rows((batch, chunk, channels)),
            rng.standard_normal((batch, chunk, channels)),
            -rng.uniform(0, 5, (batch, chunk, channels)) / chunk,
            rng.uniform(0, 1, (batch, chunk)),
        )
    ]
    packed = k._kda_chunk_prepare(*inputs, mxu=_ExactMxu())
    monkeypatch.setattr(
        k, "_KDA_PACKED", 7
    )  # no batch divides: the per-chunk explicit path
    per_chunk = k._kda_chunk_prepare(*inputs, mxu=_ExactMxu())
    for got, want in zip(packed, per_chunk, strict=True):
        np.testing.assert_allclose(
            np.asarray(got), np.asarray(want), rtol=1e-5, atol=1e-6
        )
