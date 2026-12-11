# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Unit tests for the DeepSeek-V4.1 CSA2 custom-op adapter."""

import dataclasses
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v41 import csa2_adapter


@dataclasses.dataclass
class _DummyCache:
    raw: torch.Tensor
    shape: tuple[int, ...]
    raw_hi: torch.Tensor | None = None
    scale: torch.Tensor | None = None
    scale_hi: torch.Tensor | None = None
    page_stride: int = 64
    row_offset: int = 0
    total_rows: int = 256


def test_inverse_rope_layout_and_signs():
    tokens = 4
    cos_half = np.linspace(0.1, 0.9, tokens * 32, dtype=np.float32).reshape(tokens, 32)
    sin_half = np.linspace(-0.5, 0.5, tokens * 32, dtype=np.float32).reshape(tokens, 32)
    rope_rows = jnp.asarray(np.concatenate((cos_half, sin_half), axis=1))

    table = np.asarray(csa2_adapter._inverse_rope(rope_rows))
    assert table.shape == (tokens, 2, 128)
    np.testing.assert_array_equal(table[:, 0, :64], 1.0)
    np.testing.assert_array_equal(table[:, 1, :64], 0.0)
    np.testing.assert_allclose(table[:, 0, 64:], np.repeat(cos_half, 2, axis=1))
    expected_sin = np.repeat(sin_half, 2, axis=1) * np.where(
        np.arange(64) % 2 == 0, 1.0, -1.0
    )
    np.testing.assert_allclose(table[:, 1, 64:], expected_sin)


def test_fake_kernels_preserve_shapes():
    q = torch.empty((16, 8, 512), dtype=torch.bfloat16)
    raw = torch.empty((128, 128), dtype=torch.int32)
    scales = torch.empty((128,), dtype=torch.float32)

    out, words, out_scales, counts = csa2_adapter._fake_gather_attend(
        q, raw, None, scales, None
    )
    assert out.shape == q.shape
    assert words.shape == (16, 512, 128)
    assert out_scales.shape == (16, 512)
    assert counts.shape == (16,)

    table = torch.empty((4, 8), dtype=torch.int32)
    starts = torch.empty((5,), dtype=torch.int32)
    positions = torch.empty((16,), dtype=torch.int32)
    minimum = torch.empty((4,), dtype=torch.int32)
    meta, bounds, records = csa2_adapter._fake_metadata(
        table, starts, positions, minimum, 64
    )
    assert meta.shape == (4, 2 + ((16 + 128 + 63) // 64 + 1))
    assert bounds.shape == (4, 2)
    assert records.shape == (16,)

    g_meta, g_bounds, g_records = csa2_adapter._fake_metadata_tables(
        (table, table, table), starts, positions, minimum, 64
    )
    assert g_meta.shape == (3, *meta.shape)
    assert g_bounds.shape == (4, 2)
    assert g_records.shape == (3, 16)


def test_attention_reuses_gathered_kv_and_dispatches_swa_only(monkeypatch):
    calls: list[str] = []

    def fake_attend_swa(q, *_args):
        calls.append("attend_swa")
        return torch.full_like(q, 1.0)

    def fake_gather_attend(q, raw, *_args):
        calls.append("gather_attend")
        return (
            torch.full_like(q, 2.0),
            torch.zeros((q.shape[0], 512, 128), dtype=torch.int32),
            torch.zeros((q.shape[0], 512), dtype=torch.float32),
            torch.full((q.shape[0],), 512, dtype=torch.int32),
        )

    def fake_attend(q, *_args):
        calls.append("attend")
        return torch.full_like(q, 3.0)

    monkeypatch.setattr(
        csa2_adapter,
        "_ops",
        {
            "attend_swa": fake_attend_swa,
            "gather_attend": fake_gather_attend,
            "attend": fake_attend,
        },
    )

    q = torch.zeros((8, 4, 512), dtype=torch.bfloat16)
    swa = _DummyCache(raw=torch.zeros((256, 128), dtype=torch.int32), shape=(4, 64))
    main = _DummyCache(
        raw=torch.zeros((256, 128), dtype=torch.int32),
        scale=torch.zeros((256,), dtype=torch.float32),
        shape=(4, 64),
    )
    pages = torch.zeros((1, 4), dtype=torch.int32)
    starts = torch.tensor([0, 8], dtype=torch.int32)
    positions = torch.arange(8, dtype=torch.int32)
    sink = torch.zeros((4,), dtype=torch.float32)
    rope_rows = torch.zeros((8, 64), dtype=torch.float32)
    metadata = torch.zeros((1, 6), dtype=torch.int32)
    bounds = torch.zeros((1, 2), dtype=torch.int32)

    # SWA-only path (zero selected main records)
    empty_records = torch.zeros((8, 0), dtype=torch.int32)
    out_swa = csa2_adapter.attention(
        q,
        swa,
        main,
        empty_records,
        pages,
        starts,
        starts,
        positions,
        sink,
        rope_rows,
        metadata,
        bounds,
        ratio=0,
        scale=1.0,
        non_causal=False,
    )
    assert out_swa.eq(1.0).all()

    # First call gathers and caches; second call inside reuse_gathered_kv reuses it.
    records = torch.zeros((8, 512), dtype=torch.int32)
    with csa2_adapter.reuse_gathered_kv():
        out1 = csa2_adapter.attention(
            q,
            swa,
            main,
            records,
            pages,
            starts,
            starts,
            positions,
            sink,
            rope_rows,
            metadata,
            bounds,
            ratio=2,
            scale=1.0,
            non_causal=False,
        )
        out2 = csa2_adapter.attention(
            q,
            swa,
            main,
            records,
            pages,
            starts,
            starts,
            positions,
            sink,
            rope_rows,
            metadata,
            bounds,
            ratio=2,
            scale=1.0,
            non_causal=False,
        )
    assert out1.eq(2.0).all()
    assert out2.eq(3.0).all()
    assert calls == ["attend_swa", "gather_attend", "attend"]


def test_publish_helpers_update_single_and_banked_caches(monkeypatch):
    seen: list[tuple[str, Any]] = []

    def make_op(name, fn):
        def call(*args):
            seen.append((name, len(args)))
            return fn(*args)

        return call

    monkeypatch.setattr(
        csa2_adapter,
        "_ops",
        {
            "publish_main": make_op("publish_main", lambda r, s, *_: (r + 1, s + 2.0)),
            "publish_main_banked": make_op(
                "publish_main_banked",
                lambda r, h, s, hs, *_: (r + 1, h + 1, s + 2.0, hs + 2.0),
            ),
            "publish_swa": make_op("publish_swa", lambda r, *_: r + 3),
            "publish_swa_banked": make_op(
                "publish_swa_banked", lambda r, h, *_: (r + 3, h + 3)
            ),
        },
    )

    records = torch.arange(4, dtype=torch.int32)
    words = torch.zeros((4, 128), dtype=torch.int32)
    scales = torch.zeros((4,), dtype=torch.float32)

    single = _DummyCache(
        raw=torch.zeros((8, 128), dtype=torch.int32),
        scale=torch.zeros((8,), dtype=torch.float32),
        shape=(1, 64),
    )
    csa2_adapter.publish_main(single, records, words, scales)
    assert single.raw.eq(1).all() and single.scale is not None
    assert single.scale.eq(2.0).all()

    csa2_adapter.publish_swa(single, records, torch.zeros((4, 512)))
    assert single.raw.eq(4).all()

    banked = _DummyCache(
        raw=torch.zeros((8, 128), dtype=torch.int32),
        raw_hi=torch.zeros((8, 128), dtype=torch.int32),
        scale=torch.zeros((8,), dtype=torch.float32),
        scale_hi=torch.zeros((8,), dtype=torch.float32),
        shape=(1, 64),
    )
    csa2_adapter.publish_main(banked, records, words, scales)
    assert banked.raw.eq(1).all() and banked.raw_hi is not None
    assert banked.raw_hi.eq(1).all()
    csa2_adapter.publish_swa(banked, records, torch.zeros((4, 512)))
    assert banked.raw.eq(4).all() and banked.raw_hi.eq(4).all()
    assert [name for name, _ in seen] == [
        "publish_main",
        "publish_swa",
        "publish_main_banked",
        "publish_swa_banked",
    ]


@pytest.mark.parametrize("banked", [False, True])
def test_prepare_publish_swa_updates_pool(monkeypatch, banked):
    monkeypatch.setattr(
        csa2_adapter,
        "_ops",
        {
            "prepare_publish_swa": lambda r, *_: (
                r + 5,
                torch.ones((1, 4), dtype=torch.int32),
                torch.ones((1, 2), dtype=torch.int32),
                torch.ones((4,), dtype=torch.int32),
            ),
            "prepare_publish_swa_banked": lambda r, h, *_: (
                r + 5,
                h + 6,
                torch.ones((1, 4), dtype=torch.int32),
                torch.ones((1, 2), dtype=torch.int32),
                torch.ones((4,), dtype=torch.int32),
            ),
        },
    )
    cache = _DummyCache(
        raw=torch.zeros((8, 128), dtype=torch.int32),
        raw_hi=torch.zeros((8, 128), dtype=torch.int32) if banked else None,
        shape=(1, 64),
    )
    meta, bounds, recs = csa2_adapter.prepare_publish_swa(
        torch.zeros((1, 2), dtype=torch.int32),
        torch.tensor([0, 4], dtype=torch.int32),
        torch.arange(4, dtype=torch.int32),
        torch.zeros((1,), dtype=torch.int32),
        cache,
        torch.zeros((4, 512)),
    )
    assert cache.raw.eq(5).all()
    if banked:
        assert cache.raw_hi is not None and cache.raw_hi.eq(6).all()
    assert meta.shape == (1, 4) and bounds.shape == (1, 2) and recs.shape == (4,)
