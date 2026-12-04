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

import pytest
import torch

from tests.dispatch_test_utils import RecordOps
from vllm_torchtpu.models.vllm.multimodal_utils import (
    StaticBucketedMMEmbeddings,
    merge_multimodal_embeddings,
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


def test_merge_accepts_bucket_padded_embeddings():
    """`EncoderEmbeds.gather` pads media embeddings to the token bucket length."""
    text, media, mask = _inputs()
    flat = torch.cat(media)
    padded = torch.cat([flat, torch.zeros(text.shape[0] - flat.shape[0], 4)])
    merged = merge_multimodal_embeddings(text, [padded], mask)
    torch.testing.assert_close(merged, _reference(text, media, mask))


def test_merge_without_embeddings_returns_inputs():
    text, _, mask = _inputs()
    assert merge_multimodal_embeddings(text, None, mask) is text
    assert merge_multimodal_embeddings(text, [], mask) is text
    no_media = [torch.empty(0, 4)]
    assert merge_multimodal_embeddings(text, no_media, torch.zeros_like(mask)) is text


def test_merge_rejects_missing_mask_and_shape_mismatches():
    text, media, mask = _inputs()
    with pytest.raises(ValueError, match="is_multimodal is required"):
        merge_multimodal_embeddings(text, media, None)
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
    or on the device."""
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


def test_merge_static_bucketed_partial_slices_and_padding():
    generator = torch.Generator().manual_seed(7)
    padded_len = 16
    hidden = 4
    frame_len = 5
    text = torch.randn(padded_len, hidden, dtype=torch.bfloat16, generator=generator)
    frames = [torch.randn(frame_len, hidden, generator=generator) for _ in range(3)]
    pad = torch.zeros(frame_len, hidden)

    # Partial slices across 3 frames padded up to power-of-2 bucket size 4.
    placements = [
        (0, 2, 5, 1, 4),  # frame 0[2:5] -> dst[1:4]
        (1, 0, 5, 5, 10),  # frame 1[0:5] -> dst[5:10]
        (2, 0, 3, 11, 14),  # frame 2[0:3] -> dst[11:14]
    ]
    idx = torch.zeros(padded_len, dtype=torch.int64)
    mask = torch.zeros(padded_len, dtype=torch.bool)
    expected = text.clone()
    for slot, s0, s1, d0, d1 in placements:
        mask[d0:d1] = True
        idx[d0:d1] = torch.arange(slot * frame_len + s0, slot * frame_len + s1)
        expected[d0:d1] = frames[slot][s0:s1].to(text.dtype)

    bucketed = StaticBucketedMMEmbeddings([(frames + [pad], idx, mask)])
    with RecordOps() as rec:
        merged = merge_multimodal_embeddings(text, bucketed, mask)
    data_dependent = {
        "aten.index_put",
        "aten.index_put_",
        "aten.masked_scatter",
        "aten.masked_scatter_",
        "aten.nonzero",
    }
    assert not data_dependent.intersection(rec.ops), rec.ops
    assert merged.dtype == torch.bfloat16
    assert torch.equal(merged, expected)


def test_merge_static_bucketed_multi_group_mixed_shapes():
    generator = torch.Generator().manual_seed(11)
    padded_len = 12
    hidden = 4
    text = torch.randn(padded_len, hidden, generator=generator)
    g1_frame = torch.randn(5, hidden, generator=generator)
    g2_frame = torch.randn(3, hidden, generator=generator)

    idx1 = torch.zeros(padded_len, dtype=torch.int64)
    mask1 = torch.zeros(padded_len, dtype=torch.bool)
    mask1[1:4] = True
    idx1[1:4] = torch.arange(1, 4)

    idx2 = torch.zeros(padded_len, dtype=torch.int64)
    mask2 = torch.zeros(padded_len, dtype=torch.bool)
    mask2[7:9] = True
    idx2[7:9] = torch.arange(0, 2)

    expected = text.clone()
    expected[1:4] = g1_frame[1:4]
    expected[7:9] = g2_frame[0:2]

    bucketed = StaticBucketedMMEmbeddings(
        [([g1_frame], idx1, mask1), ([g2_frame], idx2, mask2)]
    )
    merged = merge_multimodal_embeddings(text, bucketed, mask1 | mask2)
    assert torch.equal(merged, expected)


def test_merge_static_bucketed_validation_and_empty_groups():
    text, _, mask = _inputs()
    assert (
        merge_multimodal_embeddings(text, StaticBucketedMMEmbeddings([]), mask) is text
    )

    frame = torch.randn(2, 4)
    idx = torch.zeros(text.shape[0], dtype=torch.int64)
    bucketed = StaticBucketedMMEmbeddings([([frame], idx, mask)])

    with pytest.raises(ValueError, match="is_multimodal is required"):
        merge_multimodal_embeddings(text, bucketed, None)
    with pytest.raises(ValueError, match=r"\[num_tokens, hidden\]"):
        merge_multimodal_embeddings(text.unsqueeze(0), bucketed, mask)
    with pytest.raises(ValueError, match=r"\[num_tokens, hidden\]"):
        merge_multimodal_embeddings(text, bucketed, mask[:-1])

    bad_idx = StaticBucketedMMEmbeddings([([frame], idx[:-1], mask)])
    with pytest.raises(ValueError, match="static multimodal group indices"):
        merge_multimodal_embeddings(text, bad_idx, mask)
