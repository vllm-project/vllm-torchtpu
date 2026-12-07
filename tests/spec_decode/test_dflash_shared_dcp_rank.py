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
"""Sharded draft DCP: every sharded draft layer holds the same
``draft_dcp_rank`` tensor (`enable_sharded_draft_dcp` ``rank_buffer``, chained
by `DFlashProposer.load_model`), so the compiled draft step takes one rank
input; a buffer holding another rank is refused."""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.layers.adapter import attention as attention_mod
from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackendImpl
from vllm_torchtpu.spec_decode import dflash


@pytest.fixture(autouse=True)
def light_ops(monkeypatch):
    monkeypatch.setattr(
        attention_mod._cp_draft_attention, "build_ops", lambda **kw: "ops"
    )
    monkeypatch.setattr(attention_mod, "get_dcp_kv_head_group", lambda n: n)


def make_layer(sliding_window=128):
    impl = object.__new__(PallasAttentionBackendImpl)
    impl.sliding_window = sliding_window
    impl.kv_cache_quantized_dtype = None
    impl.scale = 1.0
    impl.use_causal_mask = False
    impl.sharded_draft_dcp = None
    impl.initialize_kernel = lambda layer: None
    layer = torch.nn.Module()
    layer.register_buffer("_k_scale", torch.tensor(1.0))
    layer.impl = impl
    return layer


def enable(layer, rank, rank_buffer=None, **extra):
    kw = {} if rank_buffer is None else {"rank_buffer": rank_buffer}
    layer.impl.enable_sharded_draft_dcp(
        layer, dcp=4, dcp_rank=rank, kv_head_replicas=2, max_query_len=16,
        **kw, **extra,
    )


def test_rank_buffer_shared():
    first, second = make_layer(), make_layer()
    enable(first, 3)
    assert first.draft_dcp_rank.dtype == torch.int32
    assert first.draft_dcp_rank.tolist() == [3]
    enable(second, 3, rank_buffer=first.draft_dcp_rank)
    assert second.draft_dcp_rank is first.draft_dcp_rank
    assert second.impl._sharded_draft_dcp_args(second)["dcp_rank"] is (
        first.draft_dcp_rank
    )
    # Not a persistent buffer: no rank in the state dict.
    assert "draft_dcp_rank" not in second.state_dict()


def test_rank_buffer_other_rank_raises():
    first, second = make_layer(), make_layer()
    enable(first, 1)
    with pytest.raises(ValueError):
        enable(second, 2, rank_buffer=first.draft_dcp_rank)


def test_no_rank_buffer_own_tensor():
    first, second = make_layer(), make_layer()
    enable(first, 2)
    enable(second, 2)
    assert second.draft_dcp_rank is not first.draft_dcp_rank
    assert second.draft_dcp_rank.tolist() == [2]


def test_load_model_shares_one_rank(monkeypatch):
    """`DFlashProposer.load_model` hands the first sharded layer's rank buffer
    to every later one (layers without attention or not sharded skipped)."""
    sharded = [make_layer() for _ in range(4)]
    whole = make_layer(sliding_window=None)  # full attention: not sharded
    layers = [
        SimpleNamespace(self_attn=SimpleNamespace(attn=sharded[0])),
        SimpleNamespace(self_attn=None),
        SimpleNamespace(self_attn=SimpleNamespace(attn=sharded[1])),
        SimpleNamespace(self_attn=SimpleNamespace(attn=whole)),
        SimpleNamespace(self_attn=SimpleNamespace(attn=sharded[2])),
        SimpleNamespace(self_attn=SimpleNamespace(attn=sharded[3])),
    ]
    model = SimpleNamespace(
        layers=layers, get_draft_attn_causal=lambda: [False] * len(layers)
    )
    monkeypatch.setattr(dflash, "get_layers_from_vllm_config", lambda *a: {})
    monkeypatch.setattr(dflash, "maybe_share_embeddings", lambda *a, **k: None)
    monkeypatch.setattr(dflash, "maybe_share_lm_head", lambda *a, **k: None)
    monkeypatch.setattr(
        dflash, "set_vllm_model_wrapper_context",
        lambda **kw: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        dflash, "get_dcp_group", lambda: SimpleNamespace(rank_in_group=3)
    )
    proposer = SimpleNamespace(
        _target_layer_ids=[0, 1],
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=4)
        ),
        _load_draft_model=lambda: None,
        draft_model=SimpleNamespace(model=model),
        _draft_tp_matches_target=True,
        _draft_replicated=False,
        _force_share_target_embeddings=True,
        runner=SimpleNamespace(mesh=None),
        _shards_draft_kv_over_dcp=lambda impl: impl.sliding_window is not None,
        _draft_kv_head_replicas=lambda: 2,
        block_size=16,
    )
    target = SimpleNamespace(set_aux_hidden_state_layers=lambda layers: None)
    dflash.DFlashProposer.load_model(proposer, target)
    rank = sharded[0].draft_dcp_rank
    assert rank.tolist() == [3] and rank.dtype == torch.int32
    for layer in sharded[1:]:
        assert layer.draft_dcp_rank is rank
    assert not hasattr(whole, "draft_dcp_rank")
