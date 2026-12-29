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
"""moe_tp_dense load steps on CPU: `_capture` keeps this rank's TP rows of
every expert, and `align_global_scales` follows the layer's per-tensor
scale transform."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.models.minimax_m3.experimental import moe_tp_dense as tpd

E, EP, RANK, INTER, H = 4, 2, 1, 256, 64
SL = INTER // EP


def _state():
    return {
        "ep": EP,
        "rank": RANK,
        "E": E,
        "H": H,
        "I": INTER,
        "raw": {},
        "seen": {n: set() for n in tpd._RAW},
    }


def _load(st):
    """Feed every expert's checkpoint tensors through `_capture`."""
    g = torch.Generator().manual_seed(0)
    rand = lambda *shape: torch.randn(*shape, generator=g)  # noqa: E731
    ckpt = {
        e: {
            "w1": rand(INTER, H // 2),
            "w3": rand(INTER, H // 2),
            "w2": rand(H, INTER // 2),
            "w1_s": rand(INTER, H // 16),
            "w3_s": rand(INTER, H // 16),
            "w2_s": rand(H, INTER // 16),
            "w1_g": rand(1),
            "w3_g": rand(1),
            "w2_g": rand(1),
        }
        for e in range(E)
    }
    param = torch.empty(0)
    for e, t in ckpt.items():
        for shard in ("w1", "w3"):
            tpd._capture(st, "w13_weight", param, t[shard], shard, e)
            tpd._capture(st, "w13_weight_scale", param, t[f"{shard}_s"], shard, e)
            tpd._capture(st, "w13_weight_scale_2", param, t[f"{shard}_g"], shard, e)
        tpd._capture(st, "w2_weight", param, t["w2"], "w2", e)
        tpd._capture(st, "w2_weight_scale", param, t["w2_s"], "w2", e)
        tpd._capture(st, "w2_weight_scale_2", param, t["w2_g"], "w2", e)
        # Ignored: another shard for the tensor, an expert out of range.
        tpd._capture(st, "w2_weight", param, t["w1"], "w1", e)
        tpd._capture(st, "w13_weight", param, t["w1"], "w1", E + e)
    return ckpt


def test_capture_keeps_this_ranks_rows():
    st = _state()
    ckpt = _load(st)
    raw = st["raw"]
    rows = slice(RANK * SL, (RANK + 1) * SL)
    for e, t in ckpt.items():
        # w13: rank's gate rows at offset 0, its up rows at SL.
        torch.testing.assert_close(raw["w13_weight"][e, :SL], t["w1"][rows])
        torch.testing.assert_close(raw["w13_weight"][e, SL:], t["w3"][rows])
        torch.testing.assert_close(raw["w13_weight_scale"][e, :SL], t["w1_s"][rows])
        torch.testing.assert_close(raw["w13_weight_scale"][e, SL:], t["w3_s"][rows])
        # w2: rank's columns of the contracting dim.
        per = t["w2"].shape[1] // EP
        torch.testing.assert_close(
            raw["w2_weight"][e], t["w2"][:, RANK * per : (RANK + 1) * per]
        )
        per = t["w2_s"].shape[1] // EP
        torch.testing.assert_close(
            raw["w2_weight_scale"][e], t["w2_s"][:, RANK * per : (RANK + 1) * per]
        )
        assert raw["w13_weight_scale_2"][e].tolist() == [
            t["w1_g"].item(),
            t["w3_g"].item(),
        ]
        assert raw["w2_weight_scale_2"][e].item() == t["w2_g"].item()
    assert raw["w13_weight"].shape == (E, 2 * SL, H // 2)
    assert len(st["seen"]["w13_weight"]) == 2 * E


def _layer(st, w13_g, w2_g):
    native = E // EP
    return SimpleNamespace(
        _tpd=st,
        w13_weight_scale_2=torch.nn.Parameter(w13_g[:native], requires_grad=False),
        w2_weight_scale_2=torch.nn.Parameter(w2_g[:native], requires_grad=False),
    )


@pytest.fixture
def scales(monkeypatch):
    monkeypatch.setattr(tpd, "_dummy_weights", lambda: False)
    st = _state()
    st["raw"]["w13_weight_scale_2"] = torch.rand(E, 2) + 0.5
    st["raw"]["w2_weight_scale_2"] = torch.rand(E) + 0.5
    native = slice(RANK * (E // EP), (RANK + 1) * (E // EP))
    return st, {n: st["raw"][n][native].clone() for n in st["raw"]}


def test_align_global_scales_keeps_matching_scales(scales):
    st, mine = scales
    want = {n: t.clone() for n, t in st["raw"].items()}
    tpd.align_global_scales(
        _layer(st, mine["w13_weight_scale_2"], mine["w2_weight_scale_2"])
    )
    for n, t in want.items():
        torch.testing.assert_close(st["raw"][n], t)


def test_align_global_scales_inverts_like_the_layer(scales):
    st, mine = scales
    want = {n: torch.reciprocal(t) for n, t in st["raw"].items()}
    tpd.align_global_scales(
        _layer(
            st,
            torch.reciprocal(mine["w13_weight_scale_2"]),
            torch.reciprocal(mine["w2_weight_scale_2"]),
        )
    )
    for n, t in want.items():
        torch.testing.assert_close(st["raw"][n], t)


def test_align_global_scales_rejects_other_scales(scales):
    st, mine = scales
    with pytest.raises(RuntimeError, match="match neither"):
        tpd.align_global_scales(
            _layer(st, 3 * mine["w13_weight_scale_2"], mine["w2_weight_scale_2"])
        )
