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
"""Dynamo traceability of the GLM-5.3-Flash ``dsa`` sparse MLA token selection.

The model backbone is captured with ``torch.compile``; a graph break or an
untraceable call (logging, host syncs, Python state reads that are not
constants) in the dsa forward path fails startup on TPU. These tests capture
``Glm5NextMLAAttention._select_tokens`` and the real ``Glm53DsaIndexer``
forward with ``fullgraph=True``, with fake device ops.
"""

import dataclasses
import types

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from vllm_torchtpu.glm53_dsa_pool_layout import glm53_dsa_pool_layout
from vllm_torchtpu.layers.adapter.custom_ops import glm53_dsa_indexer_op
from vllm_torchtpu.models.vllm.glm5_next import dsa_indexer
from vllm_torchtpu.models.vllm.glm5_next import model as glm5_next_model

HIDDEN = 64
Q_LORA = 48
TOKENS = 5
WIDTH = 2048 + 128


class _Linear(nn.Module):
    """Stand-in for vLLM's ReplicatedLinear: returns ``(y, None)``."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features, dtype=torch.bfloat16) * 0.05,
            requires_grad=False,
        )

    def forward(self, x):
        return F.linear(x, self.weight), None


@dataclasses.dataclass
class _Metadata:
    seq_lens: torch.Tensor
    block_tables: torch.Tensor
    query_start_loc: torch.Tensor
    request_distribution: torch.Tensor


class _FakeIndexerOp:
    """``pallas.jax_op`` stand-in: the write op bumps the donated owner, the
    select op returns rows."""

    def __init__(self, name, fn, donate_argnums=(), **mesh_kwargs):
        self.donates = bool(donate_argnums)

    def register_fake(self, fn):
        return fn

    def __call__(self, aux, q, *args):
        if self.donates:
            return aux + 1
        return torch.zeros((q.shape[0], WIDTH), dtype=torch.int32)


class _MlaStub(nn.Module):
    def __init__(self, buffer, aux):
        super().__init__()
        self.layer_name = "model.layers.3.self_attn.attn"
        self.topk_indices_buffer = buffer
        self.glm53_dsa_aux = aux


def _update(buf, rows):
    out = buf.clone()
    out[: rows.shape[0]] = rows
    return out


@pytest.fixture
def dsa_layer(monkeypatch):
    monkeypatch.setattr(glm53_dsa_indexer_op.pallas, "jax_op", _FakeIndexerOp)
    monkeypatch.setattr(dsa_indexer, "ReplicatedLinear", _make_linear)
    monkeypatch.setattr(glm5_next_model, "_TOPK_ROWS_UPDATE_OP", _update)
    layout = glm53_dsa_pool_layout(
        block_size=1024, kda_local_heads=8, kda_head_dim=128, kda_conv_kernel_size=4
    )
    config = types.SimpleNamespace(
        hidden_size=HIDDEN,
        index_n_heads=32,
        index_head_dim=128,
        index_kpool=4,
        index_topk=2048,
        index_kpool_always_select_tail=True,
    )
    torch.manual_seed(0)
    indexer = dsa_indexer.Glm53DsaIndexer(
        config,
        q_lora_rank=Q_LORA,
        layout=layout,
        max_model_len=8192,
        prefix="model.layers.3.self_attn.indexer",
    )
    nn.init.normal_(indexer.index_kpool_compress_gate, std=0.05)
    indexer.process_weights_after_loading()
    aux = torch.zeros((4, layout.aux_rows, 128), dtype=torch.int32)
    buffer = torch.full((16, WIDTH), -1, dtype=torch.int32)
    attn = object.__new__(glm5_next_model.Glm5NextMLAAttention)
    nn.Module.__init__(attn)
    attn.prefix = "model.layers.3.self_attn"
    attn.indexer = indexer
    attn.mla_attn = _MlaStub(buffer, aux)
    attn.skip_topk = False
    metadata = _Metadata(
        seq_lens=torch.tensor([3, 2], dtype=torch.int32),
        block_tables=torch.tensor([[1], [2]], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 3, 5], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 2], dtype=torch.int32),
    )
    cache = (torch.zeros((4, 1024, 128)), torch.zeros((4, 128, 128)))
    monkeypatch.setattr(
        glm5_next_model,
        "get_attention_context",
        lambda name: (metadata, None, cache, None),
    )
    return attn


def _make_linear(in_features, out_features, **kwargs):
    return _Linear(in_features, out_features)


def _inputs():
    hidden = torch.randn(TOKENS, HIDDEN, dtype=torch.bfloat16)
    q_lora = torch.randn(TOKENS, Q_LORA, dtype=torch.bfloat16)
    positions = torch.arange(TOKENS, dtype=torch.int64)
    return hidden, q_lora, positions


def _compile(attn):
    torch._dynamo.reset()

    def select(hidden, q_lora, positions):
        return attn._select_tokens(hidden, q_lora, positions)

    return torch.compile(select, backend="eager", fullgraph=True)


def test_dsa_select_tokens_traces_with_fullgraph(dsa_layer):
    attn = dsa_layer
    aux = attn.mla_attn.glm53_dsa_aux
    calls = dsa_indexer.Glm53DsaIndexer.calls
    rows = _compile(attn)(*_inputs())
    assert rows.shape == (TOKENS, WIDTH) and rows.dtype == torch.int32
    # The donated owner is updated in place and the buffer gets the rows.
    assert int(aux.max()) == 1
    assert attn.mla_attn.topk_indices_buffer[:TOKENS].eq(0).all()
    assert attn.mla_attn.topk_indices_buffer[TOKENS:].eq(-1).all()
    # The eager-only launch counter does not run inside the compiled region.
    assert dsa_indexer.Glm53DsaIndexer.calls == calls
    attn._select_tokens(*_inputs())
    assert dsa_indexer.Glm53DsaIndexer.calls == calls + 1


def test_dsa_skip_topk_traces_with_fullgraph(dsa_layer):
    """MTP draft steps 1+: no indexer launch, step 0's rows are reused."""
    attn = dsa_layer
    attn.skip_topk = True
    attn.mla_attn.topk_indices_buffer[:TOKENS] = 7
    aux = attn.mla_attn.glm53_dsa_aux
    rows = _compile(attn)(*_inputs())
    assert rows.eq(7).all() and rows.shape == (TOKENS, WIDTH)
    assert int(aux.max()) == 0


@pytest.mark.parametrize("skip_topk", (False, True))
def test_mtp_topk_buffer_accepts_2048_token_bucket(dsa_layer, skip_topk):
    """Regression test: tracing MTP `Glm5NextMLAAttention` at `num_tokens=48`
    must not record an `s <= 2047` guard that rejects compile bucket `2048`.
    """
    from vllm_torchtpu.compilation import shape_variants

    attn = dsa_layer
    attn.skip_topk = skip_topk
    # Mirrors `Glm5NextMTPDecoderLayer` (`max_rows + 16 = 2064`).
    attn.mla_attn.topk_indices_buffer = torch.full(
        (2048 + 16, WIDTH), -1, dtype=torch.int32
    )
    captured = []

    def backend(gm, example_inputs):
        captured.append(gm)
        return gm.forward

    torch._dynamo.reset()
    fn = torch.compile(
        lambda h, q, p: attn._select_tokens(h, q, p),
        backend=backend,
        dynamic=False,
        fullgraph=True,
    )
    hidden = torch.randn(48, HIDDEN, dtype=torch.bfloat16)
    q_lora = torch.randn(48, Q_LORA, dtype=torch.bfloat16)
    positions = torch.arange(48, dtype=torch.int64)
    for t in (hidden, q_lora, positions):
        torch._dynamo.mark_dynamic(t, 0)
    fn(hidden, q_lora, positions)
    assert len(captured) == 1
    env = shape_variants.trace_shape_env(captured[0])
    for bucket in (16, 32, 48, 64, 128, 256, 512, 1024, 2048):
        assert shape_variants.unsupported_reason(env, bucket) is None
