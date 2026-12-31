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
"""Tests of a DSA layer's kept selections (the DFly draft reads them)."""

from types import SimpleNamespace

import torch
from torch import nn


def test_select_keeps_each_tokens_words_in_the_snapshot(monkeypatch):
    from vllm_torchtpu.models.hy_v4_flash import attention

    metadata = object()
    words = torch.arange(5 * 128, dtype=torch.int32).view(5, 1, 128)

    def indexer(hidden_states, q_c, attn_metadata):
        assert attn_metadata is metadata
        return words

    monkeypatch.setattr(
        attention,
        "get_attention_context",
        lambda name: (metadata, None, None, None) if name == "layer" else None,
    )
    snapshot = torch.full((8, 1, 256), -1, dtype=torch.int32)
    layer = SimpleNamespace(
        compressed_indexer=indexer,
        mla_attn=SimpleNamespace(layer_name="layer"),
        selection_snapshot=snapshot,
    )

    got = attention.HyFlashAttention._select(layer, torch.zeros(5, 4), None)

    assert got is words
    assert torch.equal(snapshot[:5, :, :128], words)
    # Rows past the step's tokens and words past its width keep their values.
    assert (snapshot[5:] == -1).all() and (snapshot[:, :, 128:] == -1).all()


def test_keep_selections_adds_a_buffer_outside_the_state_dict():
    from vllm_torchtpu.models.hy_v4_flash.attention import HyFlashAttention

    # A layer as `HyFlashAttention` defines it, without its submodules.
    layer = HyFlashAttention.__new__(HyFlashAttention)
    nn.Module.__init__(layer)
    layer.compressed_indexer = object()
    layer.register_buffer("inv_freq", torch.zeros(32), persistent=False)

    HyFlashAttention.keep_selections(layer, 16, 256)

    snapshot = layer.selection_snapshot
    assert snapshot.shape == (16, 1, 256) and snapshot.dtype == torch.int32
    assert "selection_snapshot" not in layer.state_dict()
