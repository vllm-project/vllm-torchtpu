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
"""Megakernel programs run the head groups' PLE with uniform verify windows.

The megakernel driver only runs its programs on steps whose live requests each
hold exactly one verify window, so the PLE conv of those programs may take the
bounded op of ``VLLM_TPU_PLE_DECODE_BOUNDED`` (and its D14 fold).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

model_mod = pytest.importorskip("vllm_torchtpu.models.qwen4_exp.experimental.model")
Backbone = model_mod.Qwen4ExpBackbone

ROWS, HIDDEN, HC = 16, 4, 2


class _Layer:
    def __init__(self, calls: list[dict]) -> None:
        self.calls = calls

    def apply_ple(self, hidden, *args, **kwargs):
        self.calls.append(kwargs)
        return hidden


def _fake_backbone(calls: list[dict]) -> SimpleNamespace:
    layers = [_Layer(calls) for _ in range(3)]
    mixer = SimpleNamespace(mix=lambda h, small_rows=False: (h,))
    return SimpleNamespace(
        host_ple_index=None,
        hc_count=HC,
        layers=layers,
        emit_mtp_hidden=False,
        hyper_connection_mixer=mixer,
        _megakernel_host_ple=lambda *a: None,
        _merged_head_embed=lambda *a: None,
        _embed_tokens=lambda ids: torch.zeros(ids.shape[0], HIDDEN),
    )


def _inputs() -> dict:
    return dict(
        query_start_loc=torch.tensor([0, 4, 8, 12, 16], dtype=torch.int32),
        ngram_context=None,
        state_slots=None,
        context_lens=torch.ones(4, dtype=torch.int32),
        valid_tokens=torch.tensor([ROWS], dtype=torch.int32),
        main_block_table=None,
        compressed_block_table=None,
    )


def test_wholestep_head_ple_takes_uniform_windows() -> None:
    calls: list[dict] = []
    self = _fake_backbone(calls)
    segment_call = SimpleNamespace(head_groups=[[1, 2]], head=lambda h, x: x)
    # `tail`: layer 47 ran in the whole-step call, so the stock last layer is
    # skipped and the test needs no QSA layer.
    whole = type("Whole", (), {"tail": True, "__call__": lambda s, h, *a: h})()
    ids = torch.zeros(ROWS, dtype=torch.int32)
    out = Backbone.forward_wholestep(self, ids, ids, segment_call, whole, **_inputs())
    assert out.shape == (ROWS, HIDDEN * HC)
    assert [c.get("uniform_windows") for c in calls] == [True]


def test_segments_head_ple_takes_uniform_windows() -> None:
    calls: list[dict] = []
    self = _fake_backbone(calls)
    self.layers = [_Layer(calls) for _ in range(3)]
    for layer in self.layers:
        layer.layer_type = "linear_attention"
    segment_call = SimpleNamespace(
        head_groups=[[1, 2]], head=lambda h, x: x, mk_head_set=None
    )
    ids = torch.zeros(ROWS, dtype=torch.int32)
    out = Backbone.forward_segments(self, ids, ids, segment_call, **_inputs())
    assert out.shape == (ROWS, HIDDEN * HC)
    assert [c.get("uniform_windows") for c in calls] == [True]
