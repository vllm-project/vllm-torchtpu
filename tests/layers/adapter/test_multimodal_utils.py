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
from vllm_torchtpu.layers.adapter.multimodal_utils import (
    merge_multimodal_embeddings,
    pad_mm_embeddings_for_bucket,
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


def test_padded_embeddings_ignores_trailing_padding_and_checks_exact_count():
    """`padded_embeddings(valid_rows)` keeps the exact `actual != expected` check
    while ignoring trailing NaN padding rows, and rejects count mismatches."""
    text, media, mask = _inputs()
    padded = [torch.cat([*media, torch.full((5, 4), float("nan"))])]

    # Unpadded context still rejects surplus trailing rows (matches stock vLLM).
    with pytest.raises(ValueError, match="8 multimodal tokens to 3"):
        merge_multimodal_embeddings(text, padded, mask)

    # Match: 3 valid rows in an 8-row padded buffer with NaN padding.
    with padded_embeddings(3):
        merged = merge_multimodal_embeddings(text, padded, mask)
    torch.testing.assert_close(merged, _reference(text, media, mask))

    # Zero valid rows with zero placeholders returns inputs_embeds unchanged.
    with padded_embeddings(0):
        assert merge_multimodal_embeddings(text, padded, torch.zeros_like(mask)) is text

    # Mismatch: too few or too many valid rows relative to placeholders.
    with (
        padded_embeddings(2),
        pytest.raises(ValueError, match="2 multimodal tokens to 3"),
    ):
        merge_multimodal_embeddings(text, padded, mask)
    with (
        padded_embeddings(4),
        pytest.raises(ValueError, match="4 multimodal tokens to 3"),
    ):
        merge_multimodal_embeddings(text, padded, mask)

    # Out-of-bounds valid_rows (> buffer rows or negative) raises ValueError.
    with padded_embeddings(9), pytest.raises(ValueError, match="out of range"):
        merge_multimodal_embeddings(text, padded, mask)
    with padded_embeddings(-1), pytest.raises(ValueError, match="out of range"):
        merge_multimodal_embeddings(text, padded, mask)


@pytest.mark.parametrize(
    ("bucket", "n_mm"),
    [
        (8, 0),
        (8, 1),
        (8, 3),
        (8, 5),
        (8, 8),
        (16, 7),
    ],
)
def test_pad_mm_embeddings_for_bucket_bit_exact_with_merge(bucket: int, n_mm: int):
    """Padding plain 2D MM tensors to `bucket` + `padded_embeddings(valid_rows)`
    produces bit-identical merged embeddings across N_mm in {0, 1, partial, B}."""
    gen = torch.Generator().manual_seed(100 + bucket * 17 + n_mm)
    hidden = 12
    text = torch.randn(bucket, hidden, dtype=torch.bfloat16, generator=gen)
    mask = torch.zeros(bucket, dtype=torch.bool)
    if n_mm > 0:
        # Spread placeholders non-contiguously across the bucket.
        positions = torch.randperm(bucket, generator=gen)[:n_mm].sort().values
        mask[positions] = True
    raw_media = [torch.randn(n_mm, hidden, dtype=torch.bfloat16, generator=gen)]

    # Reference: unpadded merge.
    expected = merge_multimodal_embeddings(text, raw_media, mask)

    padded_res = pad_mm_embeddings_for_bucket(raw_media, bucket)
    if n_mm == 0:
        assert padded_res is None
        got = merge_multimodal_embeddings(text, raw_media, mask)
    else:
        assert padded_res is not None
        padded_media, valid_rows = padded_res
        assert valid_rows == n_mm
        assert len(padded_media) == 1
        assert padded_media[0].shape == (bucket, hidden)
        with padded_embeddings(valid_rows):
            got = merge_multimodal_embeddings(text, padded_media, mask)
    assert torch.equal(got, expected)


def test_pad_mm_embeddings_for_bucket_multi_item_and_deepstack_and_guards():
    """Supports multi-item 2D lists and DeepStack wide tensors; returns None
    for overflow or non-2D/mismatched inputs."""
    gen = torch.Generator().manual_seed(42)
    hidden = 8
    levels = 3
    wide_hidden = hidden * (1 + levels)
    t1 = torch.randn(2, wide_hidden, dtype=torch.bfloat16, generator=gen)
    t2 = torch.randn(3, wide_hidden, dtype=torch.bfloat16, generator=gen)
    res = pad_mm_embeddings_for_bucket([t1, t2], padded_num_tokens=16)
    assert res is not None
    (padded,), valid_rows = res
    assert valid_rows == 5
    assert padded.shape == (16, wide_hidden)
    assert torch.equal(padded[:2], t1)
    assert torch.equal(padded[2:5], t2)
    assert not padded[5:].any()

    # Overflow (> padded_num_tokens), empty, non-2D, and hidden mismatch -> None.
    assert pad_mm_embeddings_for_bucket([t1, t2], padded_num_tokens=4) is None
    assert pad_mm_embeddings_for_bucket([], padded_num_tokens=8) is None
    assert pad_mm_embeddings_for_bucket([torch.ones(2, 3, 4)], 8) is None
    assert pad_mm_embeddings_for_bucket([torch.ones(2, 4), torch.ones(2, 6)], 8) is None


def test_pad_mm_embeddings_env_flag_default_off_and_opt_in(
    monkeypatch: pytest.MonkeyPatch,
):
    """VLLM_TPU_PAD_MM_EMBEDDINGS defaults to False and toggles cleanly."""
    from vllm_torchtpu import envs

    monkeypatch.delenv("VLLM_TPU_PAD_MM_EMBEDDINGS", raising=False)
    assert envs.VLLM_TPU_PAD_MM_EMBEDDINGS is False

    monkeypatch.setenv("VLLM_TPU_PAD_MM_EMBEDDINGS", "1")
    assert envs.VLLM_TPU_PAD_MM_EMBEDDINGS is True
