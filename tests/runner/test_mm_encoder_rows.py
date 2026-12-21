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
"""Encoder outputs as row handles read back as the items they were stored as."""

import numpy as np
import pytest
import torch

from vllm_torchtpu.runner.mm_encoder_rows import (
    EncoderEmbeds,
    EncoderRows,
    concat_embeds,
)

FIRST = torch.arange(24, dtype=torch.float32).reshape(6, 4)  # 2 items + pad
SECOND = -torch.arange(12, dtype=torch.float32).reshape(3, 4)
THIRD = 100 + torch.arange(8, dtype=torch.float32).reshape(2, 4)


def _items():
    a, b = EncoderRows(FIRST, np.arange(3)), EncoderRows(FIRST, np.arange(3, 5))
    return a, b, EncoderRows(SECOND, np.arange(3)), EncoderRows(THIRD, np.arange(2))


def test_row_handles_read_back_their_rows():
    a, b, _, _ = _items()
    assert len(a) == 3 and a.shape == (3, 4) and a.ndim == 2
    a.modality = "image"  # what `set_mm_embedding_modality` does
    assert torch.equal(b[1:].tensor(torch.clone), FIRST[4:5])
    assert np.array_equal(EncoderEmbeds([a[1:], b])[1:].parts[0].rows, [2])


@pytest.mark.parametrize(
    "order",
    [
        "ab",  # one batch output
        "acb",  # two, the second between items of the first
        "dacb",  # three
    ],
)
@pytest.mark.parametrize("window", [slice(0, None), slice(1, 5)])
def test_row_handles_gather_a_steps_tokens_at_the_bucket(order, window):
    items = dict(zip("abcd", _items(), strict=True))
    parts = [items[name] for name in order]
    want = torch.cat([part.source[part.rows] for part in parts])[window]
    embeds = EncoderEmbeds(parts)[window]
    uploads = []
    got = embeds.gather(
        len(want) + 2,
        max_rows=16,
        upload=lambda t: uploads.append(tuple(t.shape)) or t.clone(),
    )
    assert len(embeds) == len(want) and got.shape == (len(want) + 2, 4)
    assert torch.equal(got[: len(want)], want)
    # One output's indices span the token bucket; with several, each output's
    # span `max_rows`, so their gathers never take the step's bucket.
    num_sources = len({id(part.source) for part in embeds.parts})
    assert uploads == (
        [(len(want) + 2,)] if num_sources == 1 else [(16,)] * num_sources
    )


def test_mixed_row_handles_and_tensors_concatenate_in_order():
    a, _, c, _ = _items()
    loose = torch.full((2, 4), 7.0)
    got = concat_embeds([a, loose, c], torch.clone)
    assert torch.equal(got, torch.cat([FIRST[:3], loose, SECOND]))


def test_encoder_embeds_supports_cache_contract_and_nested_concat():
    """Chunked videos stored as `EncoderEmbeds` satisfy vLLM's
    `sanity_check_mm_encoder_outputs` (`ndim == 2`, `.shape`) and
    `set_mm_embedding_modality`, flatten via `concat_embeds` alongside
    `EncoderRows`, and materialize via `.tensor()` on mixed fallback."""
    a, b, c, d = _items()
    video = EncoderEmbeds([c, d])
    assert video.ndim == 2
    assert video.shape == (5, 4)
    assert len(video) == 5
    video.modality = "video"
    assert video.modality == "video"

    # Empty slice guard: shape returns (0, 0) without IndexError.
    empty = video[0:0]
    assert empty.ndim == 2 and empty.shape == (0, 0) and len(empty) == 0

    # Flatten chunked video + unchunked image row handles without torch.cat.
    combined = concat_embeds([a, video, b], torch.clone)
    assert isinstance(combined, EncoderEmbeds)
    assert len(combined.parts) == 4
    gathered = combined.gather(12, max_rows=16, upload=torch.clone)
    want = torch.cat([FIRST[:3], SECOND, THIRD, FIRST[3:5]], dim=0)
    assert torch.equal(gathered[: len(want)], want)

    # Mixed EncoderEmbeds + plain tensor fallback materializes bit-identically.
    loose = torch.full((2, 4), 9.0)
    mixed = concat_embeds([video, loose], torch.clone)
    assert isinstance(mixed, torch.Tensor)
    assert torch.equal(mixed, torch.cat([SECOND, THIRD, loose], dim=0))
