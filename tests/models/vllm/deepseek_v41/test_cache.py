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
"""Unit and TPU tests for DeepSeek-V4.1 paged cache rows and cache mixin."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from vllm_torchtpu.layers.adapter.dsv41_kv_cache import DsV41CacheLayer
from vllm_torchtpu.models.vllm.deepseek_v41 import (
    DsV41CacheMixin,
    PagedCacheRows,
)
from vllm_torchtpu.models.vllm.deepseek_v41 import (
    cache as cache_mod,
)
from vllm_torchtpu.runner.kv_cache_dsv41 import is_cache_for_ds_v41


@pytest.fixture
def mock_cache_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    def _gather(pool: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        pool_2d = pool.reshape(-1, 128)
        valid = (idx >= 0) & (idx < pool_2d.shape[0])
        safe = idx.masked_fill(~valid, 0).long()
        return pool_2d.index_select(0, safe).masked_fill(~valid.unsqueeze(-1), 0)

    def _write(
        bank: torch.Tensor,
        updates: torch.Tensor,
        slots: torch.Tensor,
        *,
        after: torch.Tensor | None = None,
        page_tokens: int = 16,
    ) -> torch.Tensor:
        del after
        assert page_tokens > 0 and (page_tokens & (page_tokens - 1)) == 0, (
            f"page_tokens must be a positive power of two; got {page_tokens}"
        )
        sub = bank.view(-1, updates.shape[1])
        loc = slots.long()
        valid = (loc >= 0) & (loc < sub.shape[0])
        sub[loc[valid]] = updates[valid]

    def _pack_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = x.shape[0]
        return (
            torch.ones((n, 128), dtype=torch.int32),
            torch.ones((n, 32), dtype=torch.int32) * 2,
        )

    monkeypatch.setattr(cache_mod.cache_op, "dsv41_gather_cache_rows", _gather)
    monkeypatch.setattr(cache_mod.cache_op, "dsv41_write_sub_rows_in_place", _write)
    monkeypatch.setattr(cache_mod.cache_op, "dsv41_pack_fp8_kv_rows", _pack_fp8)


def test_should_reject_invalid_bank_or_layout_when_constructing_paged_cache_rows() -> (
    None
):
    raw = torch.zeros((8, 128), dtype=torch.int32)
    with pytest.raises(ValueError, match="Invalid native cache bank"):
        PagedCacheRows(
            torch.zeros((8, 64), dtype=torch.int32),
            ((2, 4, 128), torch.bfloat16, 1024, 0),
        )
    with pytest.raises(ValueError, match="Invalid native cache bank"):
        PagedCacheRows(raw, ((2, 4, 128), torch.int32, 2048, 0))
    with pytest.raises(ValueError, match="FP8 records"):
        PagedCacheRows(raw, ((2, 4, 512), torch.uint8, 2048, 0), rope=None)
    with pytest.raises(ValueError, match="FP8 records"):
        PagedCacheRows(
            torch.zeros((6, 128), dtype=torch.int32),
            ((1, 6, 512), torch.uint8, 3072, 0),
            rope=torch.zeros((1, 128), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="FP8 records"):
        PagedCacheRows(
            raw,
            ((2, 4, 512), torch.uint8, 2048, 0),
            rope=torch.zeros((4, 128), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="word/row aligned"):
        PagedCacheRows(raw, ((2, 4, 128), torch.bfloat16, 1024, 128))
    with pytest.raises(ValueError, match="word/row aligned"):
        PagedCacheRows(raw, ((2, 4, 192), torch.bfloat16, 1536, 0))


def test_should_return_pages_only_when_block_aligned_in_paged_cache_rows() -> None:
    raw = torch.zeros((8, 128), dtype=torch.int32)
    pcr_unaligned = PagedCacheRows(raw, ((2, 4, 128), torch.bfloat16, 2048, 512))
    assert pcr_unaligned.numel() == 1024 and pcr_unaligned.device.type == "cpu"
    assert pcr_unaligned.pages(torch.tensor([[0, 1]], dtype=torch.int32)) is None

    pcr_aligned = PagedCacheRows(raw, ((2, 4, 256), torch.bfloat16, 2048, 0))
    assert torch.equal(
        pcr_aligned.pages(torch.tensor([[0, 1]], dtype=torch.int64)),
        torch.tensor([[0, 1]], dtype=torch.int32),
    )

    pcr_bad_r = PagedCacheRows(
        torch.zeros((6, 128), dtype=torch.int32), ((2, 3, 256), torch.bfloat16, 1536, 0)
    )
    assert pcr_bad_r.pages(torch.tensor([[0]], dtype=torch.int32)) is None

    pcr_bad_total = PagedCacheRows(
        torch.zeros((10, 128), dtype=torch.int32),
        ((2, 4, 256), torch.bfloat16, 2048, 0),
    )
    assert pcr_bad_total.pages(torch.tensor([[0, 1]], dtype=torch.int32)) is None

    # Sub-row record (256B = half of a 512B physical row) with 1 block of 16
    # logical records spans 8 physical rows; pages() must divide total logical
    # records (16), not physical rows (8).
    pcr_subrow_single_block = PagedCacheRows(
        torch.zeros((1, 8, 128), dtype=torch.int32),
        ((1, 16, 128), torch.bfloat16, 4096, 0),
    )
    assert torch.equal(
        pcr_subrow_single_block.pages(torch.tensor([[0]], dtype=torch.int32)),
        torch.tensor([[0]], dtype=torch.int32),
    )

    # Multi-row record (1024B = 2 physical rows): 12 physical rows hold 6
    # logical records, which is not a whole multiple of records_per_page=4.
    pcr_multirow_bad_total = PagedCacheRows(
        torch.zeros((12, 128), dtype=torch.int32),
        ((1, 4, 512), torch.bfloat16, 4096, 0),
    )
    assert pcr_multirow_bad_total.pages(torch.tensor([[0]], dtype=torch.int32)) is None


def test_should_update_persistent_bank_when_writing_sub_row_bf16(
    mock_cache_ops: None,
) -> None:
    del mock_cache_ops
    raw = torch.zeros((16, 128), dtype=torch.int32)
    layout = ((2, 4, 128), torch.bfloat16, 2048, 512)
    pcr_step1 = PagedCacheRows(raw, layout)
    vals = torch.randn(3, 128, dtype=torch.bfloat16)
    pcr_step1.write(torch.tensor([0, 4, -1], dtype=torch.int64), vals.float())
    assert pcr_step1.raw is raw
    pcr_step2 = PagedCacheRows(raw, layout)
    fetched = pcr_step2[torch.tensor([0, 1]), torch.tensor([0, 0])]
    assert torch.allclose(fetched[0], vals[0])
    assert torch.allclose(fetched[1], vals[1])


def test_should_roundtrip_multi_row_float32_when_reading_and_writing_paged_cache_rows(
    mock_cache_ops: None,
) -> None:
    del mock_cache_ops
    raw_f32 = torch.zeros((8, 128), dtype=torch.int32)
    pcr_f32 = PagedCacheRows(raw_f32, ((1, 4, 256), torch.float32, 4096, 0))
    vals_f32 = torch.randn(2, 256, dtype=torch.float32)
    pcr_f32.write(
        torch.tensor([0, 1], dtype=torch.int32),
        vals_f32,
        valid=torch.tensor([True, True]),
    )
    got_f32 = pcr_f32[torch.tensor([0, 0]), torch.tensor([0, 1])]
    assert torch.allclose(got_f32, vals_f32)


def test_should_update_raw_and_rope_banks_when_writing_fp8_paged_cache_rows(
    mock_cache_ops: None,
) -> None:
    del mock_cache_ops
    raw = torch.zeros((16, 128), dtype=torch.int32)
    rope = torch.zeros((4, 128), dtype=torch.int32)
    pcr_fp8 = PagedCacheRows(
        raw,
        ((4, 4, 512), torch.uint8, 2048, 0),
        rope=rope,
    )
    lat = torch.randn(2, 512, dtype=torch.bfloat16)
    pcr_fp8.write(
        torch.tensor([0, 1], dtype=torch.int32),
        lat,
        records=torch.tensor([0, 8], dtype=torch.int64),
    )
    assert pcr_fp8.raw is raw and pcr_fp8.rope is rope
    assert torch.all(raw[0] == 1) and torch.all(raw[8] == 1)
    assert torch.all(rope[0, :32] == 2) and torch.all(rope[2, :32] == 2)
    with pytest.raises(TypeError, match="FP8 row indexing"):
        _ = pcr_fp8[torch.tensor([0]), torch.tensor([0])]


def test_should_dispatch_paged_rows_and_dense_tensors_when_calling_write_cache(
    mock_cache_ops: None,
) -> None:
    del mock_cache_ops
    pcr = PagedCacheRows(
        torch.zeros((8, 128), dtype=torch.int32), ((1, 4, 256), torch.float32, 4096, 0)
    )
    vals_slots = torch.randn(2, 256, dtype=torch.float32)
    vals_records = torch.randn(2, 256, dtype=torch.float32)
    valid = torch.tensor([True, False], dtype=torch.bool)
    cache_mod.write_cache(pcr, torch.tensor([0, 1]), vals_slots, valid)
    got_slots = pcr[torch.tensor([0, 0]), torch.tensor([0, 1])]
    assert torch.allclose(got_slots[0], vals_slots[0])
    assert torch.all(got_slots[1] == 0)

    cache_mod.write_cache(
        pcr, torch.tensor([0, 1]), vals_records, valid, records=torch.tensor([2, 3])
    )
    got_records = pcr[torch.tensor([0, 0]), torch.tensor([2, 3])]
    assert torch.allclose(got_records[0], vals_records[0])
    assert torch.all(got_records[1] == 0)

    t_2d = torch.zeros((4, 256), dtype=torch.float32)
    cache_mod.write_cache(t_2d, torch.tensor([2, 3]), vals_slots, valid)
    assert torch.allclose(t_2d[2], vals_slots[0]) and torch.all(t_2d[3] == 0)
    cache_mod.write_cache(
        t_2d,
        torch.tensor([-1, 1]),
        vals_records,
        torch.tensor([True, True], dtype=torch.bool),
    )
    assert torch.allclose(t_2d[1], vals_records[1]) and torch.all(t_2d[3] == 0)

    t_3d = torch.zeros((2, 2, 256), dtype=torch.float32)
    cache_mod.write_cache(t_3d, torch.tensor([2, 0]), vals_slots, valid)
    assert torch.allclose(t_3d[1, 0], vals_slots[0])
    cache_mod.write_cache(
        t_3d,
        torch.tensor([-1, 0]),
        vals_records,
        torch.tensor([True, True], dtype=torch.bool),
    )
    assert torch.allclose(t_3d[0, 0], vals_records[1]) and torch.all(t_3d[1, 1] == 0)


def test_should_forward_explicit_after_dependency_and_power_of_two_page_tokens(
    mock_cache_ops: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del mock_cache_ops
    seen_after: list[torch.Tensor | None] = []
    seen_page_tokens: list[int] = []
    orig_write = cache_mod.cache_op.dsv41_write_sub_rows_in_place

    def _spy_write(
        bank: torch.Tensor,
        updates: torch.Tensor,
        slots: torch.Tensor,
        *,
        after: torch.Tensor | None = None,
        page_tokens: int = 16,
    ) -> None:
        seen_after.append(None if after is None else after.clone())
        seen_page_tokens.append(page_tokens)
        orig_write(bank, updates, slots, after=after, page_tokens=page_tokens)

    monkeypatch.setattr(cache_mod.cache_op, "dsv41_write_sub_rows_in_place", _spy_write)
    raw = torch.full((8, 128), 42, dtype=torch.int32)
    pcr = PagedCacheRows(raw, ((2, 4, 128), torch.bfloat16, 2048, 0))
    vals = torch.ones((2, 128), dtype=torch.bfloat16)
    valid = torch.tensor([True, True], dtype=torch.bool)
    slots = torch.tensor([0, 1], dtype=torch.int32)

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    pre_eager = pcr[torch.tensor([0]), torch.tensor([0])]
    cache_mod.write_cache(pcr, slots, vals, valid, after=pre_eager)
    assert seen_after[-1] is None

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    pre_compiled = pcr[torch.tensor([1]), torch.tensor([0])]
    cache_mod.write_cache(pcr, slots, vals, valid, after=pre_compiled)
    assert seen_after[-1] is not None and torch.equal(seen_after[-1], pre_compiled)
    # A subsequent write without explicit `after` passes None (no stale state).
    cache_mod.write_cache(pcr, slots, vals, valid)
    assert seen_after[-1] is None

    # Non-power-of-two page sizes (96 and 12 * 2 = 24) reduce to their largest
    # power-of-two divisor (32 and 8) so `write_sub_rows` validation passes.
    raw_96 = torch.zeros((96, 128), dtype=torch.int32)
    pcr_96 = PagedCacheRows(raw_96, ((1, 96, 256), torch.bfloat16, 96 * 512, 0))
    pcr_96.write(slots, torch.ones((2, 256), dtype=torch.bfloat16))

    raw_24 = torch.zeros((24, 128), dtype=torch.int32)
    pcr_12_multi = PagedCacheRows(raw_24, ((1, 12, 512), torch.bfloat16, 24 * 512, 0))
    pcr_12_multi.write(slots, torch.ones((2, 512), dtype=torch.bfloat16))

    assert seen_page_tokens == [4, 4, 4, 32, 8]


def test_should_emit_ordered_gather_and_write_after_when_compiled_fullgraph() -> None:
    raw = torch.zeros((8, 128), dtype=torch.int32)
    pcr = PagedCacheRows(raw, ((2, 4, 256), torch.bfloat16, 2048, 0))
    vals = torch.ones((2, 256), dtype=torch.bfloat16)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    valid = torch.tensor([True, True], dtype=torch.bool)
    captured_ops: list[str] = []

    def _capture(gm: torch.fx.GraphModule, _inputs: list[torch.Tensor]) -> Any:
        captured_ops.extend(
            str(n.target) for n in gm.graph.nodes if n.op == "call_function"
        )
        return lambda *_a: (torch.zeros((1, 256), dtype=torch.bfloat16),)

    def _read_then_write(
        vals_in: torch.Tensor, s_in: torch.Tensor, v_in: torch.Tensor
    ) -> torch.Tensor:
        pre = pcr[s_in[:1], s_in[:1]]
        cache_mod.write_cache(pcr, s_in, vals_in, v_in, after=pre)
        return pre

    torch.compiler.reset()
    compiled_fn = torch.compile(
        _read_then_write, backend=_capture, fullgraph=True, dynamic=False
    )
    out = compiled_fn(vals, slots, valid)
    assert out.shape == (1, 256)
    assert "pallas.dsv41_gather_cache_rows.default" in captured_ops
    assert "pallas.dsv41_write_sub_rows_after.default" in captured_ops
    assert captured_ops.index(
        "pallas.dsv41_gather_cache_rows.default"
    ) < captured_ops.index("pallas.dsv41_write_sub_rows_after.default")


def test_should_bind_3d_single_bank_pools_when_using_dsv41_cache_mixin(
    mock_cache_ops: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del mock_cache_ops
    layer = DsV41CacheMixin()
    assert isinstance(layer, DsV41CacheLayer)
    assert is_cache_for_ds_v41(layer) is True
    assert layer.paged_cache_rows is None and layer.kv_cache is None
    assert layer.null_block is False

    dense = torch.ones((3, 4, 256), dtype=torch.bfloat16)
    raw_3d = torch.zeros((3, 4, 128), dtype=torch.int32)
    layer.kv_cache = dense
    assert layer.kv_cache is dense

    layer.bind_kv_cache(dense, raw_cache=None)
    assert layer.paged_cache_rows is None
    layer.bind_kv_cache(dense, raw_cache=raw_3d)
    assert isinstance(layer.paged_cache_rows, PagedCacheRows)
    assert layer.null_block is True
    layer.kv_cache = dense
    assert layer.paged_cache_rows is not None

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert isinstance(layer.kv_cache, PagedCacheRows)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    assert layer.kv_cache is dense

    fp8_raw = torch.full((4, 8, 128), 7, dtype=torch.int32)
    fp8_rope = torch.full((4, 2, 128), 11, dtype=torch.int32)
    fp8_layer = DsV41CacheMixin()
    fp8_layer.bind_kv_cache(
        (fp8_raw, fp8_rope),
        raw_cache=fp8_raw,
        layout=((4, 8, 512), torch.uint8, 4096, 0),
        rope_pool=fp8_rope,
    )
    assert fp8_layer.paged_cache_rows is not None
    assert fp8_layer.paged_cache_rows.raw is fp8_raw
    assert fp8_layer.paged_cache_rows.rope is fp8_rope


def test_should_isolate_null_block_nan_patterns_when_bound(
    mock_cache_ops: None,
) -> None:
    del mock_cache_ops

    class _DummyNativeCache(cache_mod.DsV41CacheMixin):
        pass

    nan_word = int(torch.tensor([0x7FC07FC0], dtype=torch.uint32).view(torch.int32)[0])
    raw = torch.full((32, 128), nan_word, dtype=torch.int32)
    dummy_view = torch.zeros((4, 4, 256), dtype=torch.bfloat16)
    layer1 = _DummyNativeCache()
    layer1.bind_kv_cache(
        dummy_view,
        raw_cache=raw,
        layout=((4, 4, 256), torch.bfloat16, 4096, 2048),
    )
    pcr = layer1.paged_cache_rows
    assert pcr is not None and pcr.null_block is True

    bt = torch.tensor([[-1, 0, 1, 3]], dtype=torch.int32)
    mapped_pages = pcr.pages(bt)
    assert mapped_pages is not None
    assert mapped_pages.tolist() == [[-1, -1, 3, 7]]

    blk0_before = raw[:8].clone()
    vals = torch.full((4, 256), 5.0, dtype=torch.bfloat16)
    cache_mod.write_cache(
        pcr,
        torch.tensor([-1, 0, 3, 13], dtype=torch.int32),
        vals,
        torch.ones(4, dtype=torch.bool),
    )
    assert torch.equal(raw[:8], blk0_before)

    gathered = pcr[
        torch.tensor([-1, 0, 3], dtype=torch.int32),
        torch.tensor([0, 2, 1], dtype=torch.int32),
    ]
    assert not torch.isnan(gathered).any()
    assert bool((gathered[0] == 0).all() and (gathered[1] == 0).all())
    assert bool((gathered[2] == 5.0).all())


@pytest.mark.tpu_test
def test_tpu_should_donate_paged_cache_writes_on_tpu() -> None:
    import torch_tpu  # noqa: F401

    dev = torch.device("tpu:0")
    raw = torch.zeros((8, 128), dtype=torch.int32, device=dev)
    rope = torch.zeros((2, 128), dtype=torch.int32, device=dev)
    pcr = PagedCacheRows(raw, ((2, 4, 512), torch.uint8, 2048, 0), rope=rope)
    lat = torch.randn(4, 512, dtype=torch.bfloat16, device=dev)
    slots = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev)
    pcr.write(slots, lat)
    pcr.write(torch.tensor([4, 5, 6, 7], dtype=torch.int32, device=dev), lat)
    raw_cpu = pcr.raw.cpu()
    assert raw_cpu[:4].abs().sum().item() > 0
    assert raw_cpu[4:8].abs().sum().item() > 0

    bf16_raw = torch.zeros((8, 128), dtype=torch.int32, device=dev)
    bf16_pcr = PagedCacheRows(bf16_raw, ((2, 4, 256), torch.bfloat16, 2048, 0))
    bf16_vals = torch.randn(4, 256, dtype=torch.bfloat16, device=dev)
    bf16_pcr.write(slots, bf16_vals)
    bf16_got = bf16_pcr[
        torch.tensor([0, 0, 0, 0], dtype=torch.int32, device=dev),
        torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev),
    ]
    assert torch.allclose(bf16_got.cpu(), bf16_vals.cpu())

    def _compile_step(v_in: torch.Tensor, s_in: torch.Tensor) -> torch.Tensor:
        gathered = bf16_pcr[s_in[:1] // 4, s_in[:1] % 4]
        cache_mod.write_cache(
            bf16_pcr,
            s_in,
            v_in,
            torch.ones(4, dtype=torch.bool, device=dev),
            after=gathered,
        )
        return gathered

    compiled_step = torch.compile(_compile_step, backend="tpu", fullgraph=True)
    g_out = compiled_step(bf16_vals * 2.0, slots)
    assert torch.allclose(g_out.cpu(), bf16_vals[:1].cpu())
