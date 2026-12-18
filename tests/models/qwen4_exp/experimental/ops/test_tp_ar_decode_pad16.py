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
"""CPU unit tests for VLLM_TPU_DECODE_TP_AR_PAD16."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from vllm_torchtpu.models.qwen4_exp.experimental.collectives import (
    tp8_ar_decode_fn as ar,
)
from vllm_torchtpu.models.qwen4_exp.experimental.collectives import (
    tp8_hier_all_reduce as h8,
)


def test_pad16_flag_default_and_compile_factors(monkeypatch):
    monkeypatch.delenv(ar.ENV, raising=False)
    monkeypatch.delenv(ar.PAD16_ENV, raising=False)
    monkeypatch.delenv(ar.MAX_ROWS_ENV, raising=False)
    assert ar.pad16() is False
    assert ar.compile_factors() == {}

    monkeypatch.setenv(ar.ENV, "h8")
    assert ar.compile_factors() == {ar.ENV: "h8", ar.MAX_ROWS_ENV: "256"}

    monkeypatch.setenv(ar.PAD16_ENV, "1")
    assert ar.pad16() is True
    assert ar.compile_factors() == {
        ar.ENV: "h8",
        ar.MAX_ROWS_ENV: "256",
        ar.PAD16_ENV: "1",
    }

    monkeypatch.setenv(ar.PAD16_ENV, "true")
    with pytest.raises(ValueError, match=ar.PAD16_ENV):
        ar.pad16()


def test_padded_rows_and_local_body_pad_and_slice(monkeypatch):
    # Multiple-of-16 rows stay unchanged; non-multiple-of-16 pad up only when pad16_.
    assert ar.padded_rows(16, 2560, jnp.bfloat16, 256, False) == 16
    assert ar.padded_rows(24, 2560, jnp.bfloat16, 256, False) == 0
    assert ar.padded_rows(24, 2560, jnp.bfloat16, 256, True) == 32
    assert ar.padded_rows(250, 2560, jnp.bfloat16, 256, True) == 256
    assert ar.padded_rows(257, 2560, jnp.bfloat16, 256, True) == 0

    seen_shapes: list[tuple[int, int]] = []

    def fake_h8(x, **kwargs):
        seen_shapes.append(tuple(x.shape))
        return x * jnp.bfloat16(2.0)

    monkeypatch.setattr(h8, "tp8_hier_all_reduce_local", fake_h8)
    x = jnp.ones((24, 2560), dtype=jnp.bfloat16)
    out = ar.local_body(x, axis="ep", pairs=(), wire="bf16", max_rows_=256, pad16_=True)
    assert seen_shapes == [(32, 2560)]
    assert out.shape == (24, 2560)
    assert jnp.all(out == jnp.bfloat16(2.0))
