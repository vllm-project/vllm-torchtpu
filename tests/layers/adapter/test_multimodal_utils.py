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
"""The static multimodal embedding merge shared by TPU multimodal models."""

from typing import Any

import pytest
import torch

from tests.dispatch_test_utils import RecordOps
from vllm_torchtpu.layers.adapter.multimodal_utils import (
    merge_multimodal_embeddings,
    padded_embeddings,
)


def _inputs():
    generator = torch.Generator().manual_seed(3)
    text = torch.randn(7, 4, generator=generator)
    media = [
        torch.randn(2, 4, generator=generator),
        torch.randn(1, 4, generator=generator),
    ]
    mask = torch.tensor([False, True, True, False, False, True, False])
    return text, media, mask


def _reference(text, media, mask):
    expected = text.clone()
    expected[mask] = torch.cat(media).to(text.dtype)
    return expected


def test_merge_places_embeddings_at_placeholders_in_order():
    text, media, mask = _inputs()
    merged = merge_multimodal_embeddings(text, media, mask)
    torch.testing.assert_close(merged, _reference(text, media, mask))


def test_merge_without_embeddings_returns_inputs():
    text, _, mask = _inputs()
    assert merge_multimodal_embeddings(text, None, mask) is text
    assert merge_multimodal_embeddings(text, [], mask) is text
    no_media = [torch.empty(0, 4)]
    assert merge_multimodal_embeddings(text, no_media, torch.zeros_like(mask)) is text


def test_merge_rejects_count_mismatch_and_missing_mask():
    text, media, mask = _inputs()
    with pytest.raises(ValueError, match="2 multimodal tokens to 3"):
        merge_multimodal_embeddings(text, media[:1], mask)
    with pytest.raises(ValueError, match="is_multimodal is required"):
        merge_multimodal_embeddings(text, media, None)


def test_padded_embeddings_merge_their_valid_rows_and_check_that_count():
    """Inside `padded_embeddings(n)` the merge reads the first n rows and checks
    n against the placeholders; after the block, the row count again."""
    text, media, mask = _inputs()
    padded = [torch.cat([*media, torch.ones(2, 4)])]
    with padded_embeddings(3):
        merged = merge_multimodal_embeddings(text, padded, mask)
    torch.testing.assert_close(merged, _reference(text, media, mask))
    with (
        padded_embeddings(2),
        pytest.raises(ValueError, match="2 multimodal tokens to 3"),
    ):
        merge_multimodal_embeddings(text, padded, mask)
    with pytest.raises(ValueError, match="5 multimodal tokens to 3"):
        merge_multimodal_embeddings(text, padded, mask)


def test_padded_embeddings_upload_stages_indices_and_host_mask_and_resets(h2d_copies):
    """Inside `padded_embeddings(..., upload=...)`, the gather indices and a
    host mask reach the device through `upload` as contiguous tensors (even for
    non-contiguous or non-bool masks and repeated merges). On exit or error,
    the hook resets and standalone merges stay blocking."""
    text, media, mask = _inputs()
    expected = _reference(text, media, mask)
    staged: list[torch.Tensor] = []

    def record_cpu(host: torch.Tensor) -> torch.Tensor:
        assert host.is_cpu and host.is_contiguous()
        staged.append(host)
        return host

    # Non-contiguous int32 and bool host masks, and repeated merges in one block.
    strided_buf = torch.zeros(mask.numel() * 2, dtype=torch.int32)
    strided_buf[::2] = mask.to(torch.int32)
    strided_mask = strided_buf[::2]
    assert not strided_mask.is_contiguous()

    strided_bool_buf = torch.zeros((mask.numel(), 2), dtype=torch.bool)
    strided_bool_buf[:, 0] = mask
    strided_bool_mask = strided_bool_buf[:, ::2]
    assert strided_bool_mask.dtype == torch.bool
    assert not strided_bool_mask.is_contiguous()

    with padded_embeddings(None, upload=record_cpu):
        got1 = merge_multimodal_embeddings(text, media, mask)
        got2 = merge_multimodal_embeddings(text, media, strided_mask)
        got3 = merge_multimodal_embeddings(text, media, strided_bool_mask)
        assert (
            merge_multimodal_embeddings(
                text, [torch.empty(0, 4)], torch.zeros_like(mask)
            )
            is text
        )
    torch.testing.assert_close(got1, expected)
    torch.testing.assert_close(got2, expected)
    torch.testing.assert_close(got3, expected)
    assert len(staged) == 6
    for idx_t, mask_t in (staged[0:2], staged[2:4], staged[4:6]):
        assert idx_t.dtype == torch.int64
        assert idx_t.tolist() == [0, 0, 1, 1, 1, 2, 2]
        assert mask_t.dtype == torch.bool and mask_t.shape == (7, 1)
        assert torch.equal(mask_t.reshape(-1), mask)

    # An exception resets the hook; a standalone merge afterward stages nothing.
    staged.clear()
    with (
        pytest.raises(ValueError, match="2 multimodal tokens to 3"),
        padded_embeddings(2, upload=record_cpu),
    ):
        merge_multimodal_embeddings(text, media, mask)
    torch.testing.assert_close(merge_multimodal_embeddings(text, media, mask), expected)
    assert staged == []

    copies = h2d_copies("vllm_torchtpu/layers/adapter/multimodal_utils.py")
    meta_text = torch.empty_like(text, device="meta")
    meta_media = [torch.empty_like(m, device="meta") for m in media]

    with padded_embeddings(
        None, upload=lambda host: host.to(torch.device("meta"), non_blocking=True)
    ):
        merged_meta = merge_multimodal_embeddings(meta_text, meta_media, mask)
    assert merged_meta.device.type == "meta" and merged_meta.shape == text.shape
    assert copies.blocking == []
    assert copies.non_blocking == []

    merge_multimodal_embeddings(meta_text, meta_media, mask)
    assert copies.blocking == [("to", (7,)), ("to", (7, 1))]
    assert copies.non_blocking == []


def test_padded_embeddings_upload_skips_mask_already_on_device():
    """When `is_multimodal` is already on the target device, only the
    host-built gather indices go through `upload`; the mask is not
    re-uploaded from the host."""
    text, media, mask = _inputs()
    meta_text = torch.empty_like(text, device="meta")
    meta_media = [torch.empty_like(m, device="meta") for m in media]
    meta_mask = torch.empty(mask.numel(), 1, dtype=torch.bool, device="meta")
    device_mask_to_calls: list[dict[str, Any]] = []

    class _FakeDeviceMask:
        is_cpu = False

        def detach(self):
            return self

        def reshape(self, *shape):
            return self

        def to(self, **kwargs):
            device_mask_to_calls.append(dict(kwargs))
            if kwargs.get("device") == "cpu":
                return mask
            return meta_mask

    staged_shapes: list[tuple[int, ...]] = []

    def upload_meta(host: torch.Tensor) -> torch.Tensor:
        staged_shapes.append(tuple(host.shape))
        return host.to(torch.device("meta"), non_blocking=True)

    fake_mask: Any = _FakeDeviceMask()
    with padded_embeddings(None, upload=upload_meta):
        out = merge_multimodal_embeddings(meta_text, meta_media, fake_mask)
    assert out.device.type == "meta" and out.shape == text.shape
    assert staged_shapes == [(7,)]
    assert device_mask_to_calls == [
        {"device": "cpu", "dtype": torch.bool},
        {"device": torch.device("meta"), "dtype": torch.bool},
    ]


def test_merge_rejects_unflattened_embeddings_and_mask_length_mismatch():
    text, media, mask = _inputs()
    with pytest.raises(ValueError, match=r"\[num_tokens, hidden\]"):
        merge_multimodal_embeddings(text.unsqueeze(0), media, mask)
    with pytest.raises(ValueError, match=r"\[num_tokens, hidden\]"):
        merge_multimodal_embeddings(text, media, mask[:-1])


@pytest.mark.parametrize(
    ("device", "mask_device"),
    [
        pytest.param("cpu", "cpu", id="cpu"),
        pytest.param("tpu", "cpu", marks=pytest.mark.tpu_test, id="tpu-host-mask"),
        pytest.param("tpu", "tpu", marks=pytest.mark.tpu_test, id="tpu-device-mask"),
    ],
)
@torch.inference_mode()
def test_merge_casts_to_bfloat16_without_data_dependent_ops(device, mask_device):
    """Serving dtypes (bfloat16 text, float32 media), with the mask on the host
    as the runner passes it or on the device as some vLLM models pass it.
    Boolean indexing or `masked_scatter` would also match the values but
    recompiles on TPU for each placeholder count, so the dispatched ops are
    checked too."""
    text, media, mask = _inputs()
    text = text.to(torch.bfloat16)
    expected = _reference(text, media, mask)
    with RecordOps() as rec:
        merged = merge_multimodal_embeddings(
            text.to(device), [m.to(device) for m in media], mask.to(mask_device)
        )
    data_dependent = {
        "aten.index_put",
        "aten.index_put_",
        "aten.masked_scatter",
        "aten.masked_scatter_",
        "aten.nonzero",
    }
    assert not data_dependent.intersection(rec.ops), rec.ops
    assert merged.dtype == torch.bfloat16
    torch.testing.assert_close(merged.cpu(), expected)
