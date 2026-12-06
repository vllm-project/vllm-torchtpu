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
"""CPU tests for the temporary DeepSeek-V4.1 dummy ``model.py`` / sublayers.

Everything here pins placeholder behaviour (dense-linear dummy attention and
MoE, ``NotImplementedError`` guards on the placeholder target model). Drop or
rewrite this file when the real attention, MoE, and ``model.py`` land.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
import torch
import torch.nn as nn

from tests.models.vllm.deepseek_v41.test_dspark import (
    _make_stub_dspark_vllm_config,
    _patch_stub_dspark_submodules,
    _seed_model_params,
    _StubDsparkAttention,
)
from vllm_torchtpu.models.vllm.deepseek_v41 import (
    DeepseekV41DecoderLayer,
    DeepseekV41ForCausalLM,
    DeepseekV41Model,
    DSparkDeepseekV41ForCausalLM,
)
from vllm_torchtpu.models.vllm.deepseek_v41 import (
    dspark as dspark_mod,
)
from vllm_torchtpu.models.vllm.deepseek_v41 import (
    model as model_mod,
)


def test_dummy_model_and_sublayer_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_stub_dspark_submodules(monkeypatch, patch_decoder_sublayers=False)
    monkeypatch.setattr(model_mod, "DeepseekV41Attention", _StubDsparkAttention)

    cfg = _make_stub_dspark_vllm_config()
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    layer0 = cast(DeepseekV41DecoderLayer, dspark.model.layers[0])
    x = torch.zeros((2, 16), dtype=torch.float32)
    ids = torch.tensor([1, 2], dtype=torch.int32)
    pos = torch.arange(2, dtype=torch.int32)
    # Dummy MoE is a shape-preserving dense projection, not a raising stub.
    assert layer0.ffn(x).shape == x.shape
    with pytest.raises(NotImplementedError, match="does not wire Engram"):
        DeepseekV41DecoderLayer(cfg, "layers.0", engram_layout=cast(Any, object()))
    with pytest.raises(
        NotImplementedError, match="does not capture auxiliary backbone"
    ):
        layer0(x, pos, capture_previous_aux=True)

    # Default prefix selects backbone expert count while draft layers use dspark_*.
    assert model_mod._DummyMoE(cfg).n_routed_experts == 8
    assert cast(model_mod._DummyMoE, layer0.ffn).n_routed_experts == 4

    # Placeholder target backbone and CausalLM stubs expose proposer hooks and
    # fail fast on forward/embedding calls until full model.py lands.
    dummy_lm = DeepseekV41ForCausalLM(vllm_config=cfg, prefix="target")
    assert isinstance(dummy_lm.model, DeepseekV41Model)
    dummy_lm.set_aux_hidden_state_layers((2, 3))
    assert dummy_lm.aux_hidden_state_layers == (2, 3)
    assert dummy_lm.model.aux_hidden_state_layers == (2, 3)
    with pytest.raises(NotImplementedError, match="Placeholder DeepseekV41Model"):
        dummy_lm.get_input_embeddings(ids)
    with pytest.raises(NotImplementedError, match="Placeholder DeepseekV41Model"):
        dummy_lm.embed_input_ids(ids)
    with pytest.raises(NotImplementedError, match="Placeholder DeepseekV41Model"):
        dummy_lm.model(ids, pos)
    with pytest.raises(NotImplementedError, match="Placeholder DeepseekV41ForCausalLM"):
        dummy_lm(ids, pos)


def test_dummy_sublayers_load_sink_and_mhc_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-tree dummy attention wires ``load_attention_sink`` for ``attn_sink``.

    Runs at TP=1, so no slicing happens here; the TP=2 sink slice is covered by
    ``test_dspark_pad_shared_expert_and_routed_expert_weight_loading``.
    """
    _patch_stub_dspark_submodules(monkeypatch, patch_decoder_sublayers=False)
    cfg = _make_stub_dspark_vllm_config()
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    layer0 = cast(DeepseekV41DecoderLayer, dspark.model.layers[0])
    sink_vals = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    loaded = dspark.load_weights(
        [
            ("mtp.0.attn.attn_sink", sink_vals),
            ("mtp.2.hc_attn_fn", torch.ones_like(layer0.hc_attn_fn)),
        ]
    )
    assert loaded == {"model.layers.0.attn.attn_sink", "model.layers.2.hc_attn_fn"}
    assert torch.equal(layer0.attn.attn_sink, sink_vals)


def test_dspark_end_to_end_on_in_tree_dummy_sublayers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DSpark runs precompute, forward, and mHC finalization on in-tree dummies."""
    _patch_stub_dspark_submodules(monkeypatch, patch_decoder_sublayers=False)
    cfg = _make_stub_dspark_vllm_config()
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    dspark.model.embed_tokens = nn.Embedding(32, 16)
    _seed_model_params(dspark, 2026, torch.device("cpu"))

    layers = [cast(DeepseekV41DecoderLayer, layer) for layer in dspark.model.layers]
    assert len(layers) == 3
    for layer in layers:
        # No monkeypatching: the decoder layers own the src dummy sublayers.
        assert type(layer.attn) is dspark_mod.DeepseekV41Attention
        assert type(layer.ffn) is model_mod._DummyMoE
        assert layer.attn.non_causal_multi_token_decode
        assert layer.attn.dspark_block_size == cfg.num_lookahead_tokens

    num_tokens, hidden_size = 4, 16
    positions = torch.arange(num_tokens, dtype=torch.int32)
    aux = torch.randn(
        (num_tokens, hidden_size * len(dspark.model.target_layer_ids)),
        generator=torch.Generator().manual_seed(7),
    )
    expected_main = dspark.combine_hidden_states(aux)
    for kv_caches in (None, [None] * len(layers)):
        got = dspark.precompute_and_store_context_kv(aux, positions, kv_caches)
        torch.testing.assert_close(got, expected_main)
    for layer in layers:
        kv_latent = layer.attn.project_context_kv(expected_main)
        # The stub hf_config has no head_dim, so the KV latent keeps hidden_size.
        assert kv_latent.shape == (num_tokens, hidden_size)
        assert torch.equal(layer.attn.rotate(kv_latent, positions), kv_latent)

    ids = torch.tensor([1, 5, 9, 13], dtype=torch.int32)
    out = dspark(ids, positions)
    assert out.shape == (num_tokens, hidden_size)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(dspark(ids, positions), out)

    # Finalized broadcast mHC weights switch layer 0 to the 2D GEMM path and
    # must keep the forward numerically identical.
    assert layers[0].hc_attn_fn_broadcast is None
    dspark.process_weights_after_loading()
    assert layers[0].hc_attn_fn_broadcast is not None
    torch.testing.assert_close(dspark(ids, positions), out, rtol=1e-4, atol=1e-4)
