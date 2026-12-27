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
"""sp_route_before_gather (r5 e14ffbfcdb): the routing picks ride the e4m3
row gather as 32-bit words beside the row scales, bit for bit."""

import pytest
import torch

pytest.importorskip("torch_tpu")

from vllm_torchtpu.models.minimax_m3.experimental import model as M  # noqa: E402


def test_picks_ride_the_scale_gather_bitwise(monkeypatch):
    tp, rows, k = 4, 8, 4
    gen = torch.Generator().manual_seed(0)
    shards = []
    for _ in range(tp):
        q = torch.randn(rows, 64, generator=gen).to(torch.float8_e4m3fn)
        scale = torch.rand(rows, 1, generator=gen)
        weights = torch.rand(rows, k, generator=gen).to(torch.bfloat16)
        weights[0, 0] = float("nan")
        ids = torch.randint(0, 256, (rows, k), generator=gen, dtype=torch.int32)
        shards.append((q, scale, weights, ids))
    calls = iter(range(tp))

    def fake_gather(q, words):
        # Every rank's (q, words): rank r's are what shard r would send.
        r = next(calls)
        assert r == 0, "one gather per call"
        allw = [
            torch.cat([M._row_words(c) for c in (s[1], s[2], s[3])], dim=1)
            for s in shards
        ]
        assert torch.equal(allw[0], words)
        return torch.cat([s[0] for s in shards]), torch.cat(allw)

    monkeypatch.setattr(M, "_gather_rows_e4m3", fake_gather)
    q0, s0, w0, i0 = shards[0]
    q, scale, (weights, ids) = M._gather_rows_e4m3_with(q0, s0, (w0, i0))
    assert q.shape == (tp * rows, 64) and scale.dtype == torch.float32
    assert weights.dtype == torch.bfloat16 and ids.dtype == torch.int32
    want_w = torch.cat([s[2] for s in shards])
    assert torch.equal(weights.view(torch.int16), want_w.view(torch.int16))
    assert torch.equal(ids, torch.cat([s[3] for s in shards]))
    assert torch.equal(scale, torch.cat([s[1] for s in shards]))
