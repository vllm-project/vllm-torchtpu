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
"""The one-hot table lookups equal the gather / bucketize / repeat they replace."""

import numpy as np
import pytest
import torch

from vllm_torchtpu import model_features
from vllm_torchtpu.layers.core import table_lookup


def _starts(rng, requests, tokens, first=0):
    counts = rng.integers(0, 2 * tokens // requests + 2, requests)
    counts[rng.random(requests) < 0.2] = 0
    starts = np.concatenate(([first], first + np.cumsum(counts)))
    return np.minimum(starts, first + tokens)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("requests,tokens", [(48, 288), (48, 240), (1, 7), (5, 64)])
def test_torch_lookups_match(monkeypatch, seed, requests, tokens):
    rng = np.random.default_rng(seed)
    starts = torch.tensor(_starts(rng, requests, tokens), dtype=torch.int32)
    rows = torch.arange(tokens)
    index = torch.tensor(rng.integers(-requests, requests, tokens))
    table = torch.tensor(rng.integers(-1000, 1000, requests + 1), dtype=torch.int32)
    out = {}
    for flag in ("0", "1"):
        monkeypatch.setattr(
            model_features,
            "_current",
            model_features.SharedFeatures(onehot_table_lookup=flag == "1"),
        )
        out[flag] = (
            table_lookup.bucketize_right(rows, starts[1:]),
            table_lookup.take(table, index),
            table_lookup.take(table, index.clamp(min=0)[:, None]),
        )
    for ref, new in zip(out["0"], out["1"], strict=True):
        assert ref.dtype == new.dtype and ref.shape == new.shape
        assert torch.equal(ref, new)
