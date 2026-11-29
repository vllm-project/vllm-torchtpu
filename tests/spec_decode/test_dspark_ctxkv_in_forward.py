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
"""DSpark context K/V write inside the target forward
(TPU_MINIMAX_M3_DSPARK_CTXKV_IN_FORWARD)."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch._dynamo

from vllm_torchtpu import envs
from vllm_torchtpu.models.minimax_m3 import dspark
from vllm_torchtpu.models.minimax_m3.model import MiniMaxM3Model
from vllm_torchtpu.spec_decode import dflash as dflash_module
from vllm_torchtpu.spec_decode.dflash import DFlashProposer, _ContextKVInForward

HEAD_DIM = 128
HIDDEN = 64
LAYERS = 3
NAMES = [f"draft.layers.{i}.attn" for i in range(LAYERS)]


def _draft_model(seen):
    """A MiniMax DSpark draft whose `store_context_kv` is the real one over
    random weights; the write ops record what they are handed."""

    class _Norm(torch.nn.Module):
        def __init__(self, scale):
            super().__init__()
            self.scale = scale

        def forward(self, x):
            return (x.float() * self.scale).to(x.dtype)

    class _Rope:
        def __call__(self, positions, k, q):
            return k * (1 + positions[:, None].to(k.dtype)), q

    def make_layer(i):
        attn = torch.nn.Module()
        w = torch.randn(HIDDEN, 3 * HEAD_DIM).to(torch.bfloat16)
        attn.qkv_proj = lambda x, w=w: (x @ w, None)
        attn.q_size, attn.kv_size, attn.head_dim = HEAD_DIM, HEAD_DIM, HEAD_DIM
        attn.k_norm = _Norm(0.5 + i)
        attn.rotary_emb = _Rope()

        def write(layer, k, v, cache, md, i=i):
            seen.append(("layer", i, k.clone(), v.clone(), cache, md))

        impl = SimpleNamespace(
            sharded_draft_dcp=dict(dcp=4, kv_head_replicas=2, k_scale=1.0, v_scale=1.0),
            num_kv_heads=1,
            head_size=HEAD_DIM,
            write_sharded_draft_kv=write,
        )
        attn.attn = SimpleNamespace(
            impl=impl,
            kv_cache=torch.zeros(4, 2),
            draft_dcp_rank=torch.tensor([1], dtype=torch.int32),
            layer_name=NAMES[i],
        )
        return SimpleNamespace(self_attn=attn)

    fc_w = torch.randn(5 * HIDDEN, HIDDEN).to(torch.bfloat16)
    inner = SimpleNamespace(
        layers=[make_layer(i) for i in range(LAYERS)],
        fc=lambda x: x @ fc_w,
        hidden_norm=_Norm(0.25),
        _one_kv_write_op=None,
        context_kv_weight=None,
    )
    for name in ("_layers_context_kv", "_write_context_kv_one_op", "store_context_kv"):
        setattr(inner, name, getattr(dspark.MiniMaxM3DSparkModel, name).__get__(inner))
    outer = SimpleNamespace(model=inner)
    outer.tpu_precompute_and_store_context_kv = (
        dspark.MiniMaxM3DSparkForCausalLM.tpu_precompute_and_store_context_kv.__get__(
            outer
        )
    )
    return outer


def _proposer(draft_model, dp=1, pp=1):
    proposer = DFlashProposer.__new__(DFlashProposer)
    proposer.draft_model = draft_model
    proposer.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=dp, pipeline_parallel_size=pp
        )
    )
    proposer.runner = SimpleNamespace(mesh=None, _dp_lockstep_enabled=lambda: False)
    proposer._context_kv_in_forward = False
    return proposer


def _inputs(num_tokens=11):
    aux = [torch.randn(num_tokens, HIDDEN).to(torch.bfloat16) for _ in range(5)]
    positions = torch.arange(100, 100 + num_tokens)
    md = SimpleNamespace(tag="draft")
    metadata = {"target.layers.0.attn": SimpleNamespace(tag="target")}
    metadata.update({name: md for name in NAMES})
    return aux, positions, metadata


def _assert_same_writes(got, want):
    assert len(got) == len(want) > 0
    for g, w in zip(got, want, strict=True):
        assert g[0] == w[0]
        for a, b in zip(g[1:], w[1:], strict=True):
            if isinstance(a, torch.Tensor):
                assert a.dtype == b.dtype and a.shape == b.shape
                assert torch.equal(a, b)
            else:
                assert a is b or a == b


def test_env_default_off():
    assert envs.TPU_MINIMAX_M3_DSPARK_CTXKV_IN_FORWARD is False


@pytest.mark.parametrize("one_op", [False, True])
def test_writer_equals_separate_program(monkeypatch, one_op):
    """The writer hands the draft's write op bit-identical K/V, caches and
    metadata to the separate program's (`_update_draft_kv_cache_from_target`)."""
    monkeypatch.setattr(dspark, "get_tensor_model_parallel_world_size", lambda: 1)
    torch.manual_seed(0)
    seen: list = []
    draft = _draft_model(seen)
    if one_op:
        draft.model._one_kv_write_op = "op"

        def fake_write_layers(*, keys, values, kv_caches, attn_metadata, dcp_rank, op):
            seen.append(("all", keys.clone(), values.clone(), tuple(kv_caches),
                         attn_metadata, dcp_rank, op))

        monkeypatch.setattr(
            dspark.cp_draft_attention, "write_layers_with_dcp", fake_write_layers
        )
    proposer = _proposer(draft)
    aux, positions, metadata = _inputs()

    # Separate program, run eagerly.
    proposer._tpu_precompute_and_update_kv_cache = torch._dynamo.disable(
        DFlashProposer._tpu_precompute_and_update_kv_cache
    ).__get__(proposer)
    chunk = SimpleNamespace(
        aux_hidden_states=aux,
        position_ids=torch.cat([positions, torch.zeros(5, dtype=positions.dtype)]),
        attn_metadata=metadata,
    )
    with mock.patch.object(dflash_module, "set_vllm_model_wrapper_context"):
        proposer._update_draft_kv_cache_from_target(chunk)
    want, seen[:] = list(seen), []

    # In the forward.
    writer = _ContextKVInForward(proposer)
    fwd_ctx = SimpleNamespace(attn_metadata=metadata)
    with mock.patch.object(dflash_module, "get_forward_context", lambda: fwd_ctx):
        writer(aux, positions)
    _assert_same_writes(seen, want)
    assert len(want) == (1 if one_op else LAYERS)


def test_writer_skips_profiling_and_rejects_missing_layer():
    seen: list = []
    proposer = _proposer(_draft_model(seen))
    writer = _ContextKVInForward(proposer)
    aux, positions, metadata = _inputs()
    with mock.patch.object(
        dflash_module, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None)
    ):
        writer(aux, positions)
    for layer in proposer.draft_model.model.layers:
        layer.self_attn.attn.kv_cache = torch.tensor([])
    ctx = SimpleNamespace(attn_metadata=metadata)
    with mock.patch.object(dflash_module, "get_forward_context", lambda: ctx):
        writer(aux, positions)
    assert seen == []
    for layer in proposer.draft_model.model.layers:
        layer.self_attn.attn.kv_cache = torch.zeros(4, 2)
    del metadata[NAMES[1]]
    with mock.patch.object(dflash_module, "get_forward_context", lambda: ctx), \
            pytest.raises(RuntimeError, match="No attention metadata"):
        writer(aux, positions)


@pytest.mark.parametrize("enabled", [False, True])
def test_fold_install_and_context_skip(monkeypatch, enabled):
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_DSPARK_CTXKV_IN_FORWARD", enabled)
    proposer = _proposer(_draft_model([]))
    target = SimpleNamespace(model=SimpleNamespace(context_kv_writer=None))
    proposer._fold_context_kv(target)
    assert proposer._context_kv_in_forward is enabled
    assert (target.model.context_kv_writer is not None) is enabled
    proposer._update_draft_kv_cache_from_target = mock.Mock()
    chunk = SimpleNamespace(aux_hidden_states=[torch.zeros(2, 2)])
    assert proposer._update_context_kv([chunk, chunk]) == 0
    assert proposer._update_draft_kv_cache_from_target.call_count == (
        0 if enabled else 2
    )


@pytest.mark.parametrize(
    "dp,pp,hook,writer_attr",
    [(2, 1, True, True), (1, 2, True, True), (1, 1, False, True), (1, 1, True, False)],
)
def test_fold_blockers(monkeypatch, dp, pp, hook, writer_attr):
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_DSPARK_CTXKV_IN_FORWARD", True)
    draft = _draft_model([])
    if not hook:
        del draft.tpu_precompute_and_store_context_kv
    proposer = _proposer(draft, dp=dp, pp=pp)
    backbone = SimpleNamespace(context_kv_writer=None) if writer_attr else SimpleNamespace()
    proposer._fold_context_kv(SimpleNamespace(model=backbone))
    assert proposer._context_kv_in_forward is False
    assert getattr(backbone, "context_kv_writer", None) is None


@pytest.mark.parametrize("with_writer", [False, True])
def test_backbone_forward_calls_writer(with_writer):
    """`MiniMaxM3Model.forward` hands the writer its aux states and positions
    after the final norm; without a writer the outputs are unchanged."""
    calls = []
    embeds = torch.randn(6, HIDDEN)
    positions = torch.arange(6)
    model = SimpleNamespace(
        aux_hidden_state_layers=(0,),
        sp_mode="off",
        index_reuse=False,
        layers=[],
        norm=lambda h, r: (h * 2, None),
        context_kv_writer=(lambda aux, pos: calls.append((aux, pos)))
        if with_writer
        else None,
    )
    hidden, aux = MiniMaxM3Model.forward(model, None, positions, embeds)
    assert torch.equal(hidden, embeds * 2)
    assert len(aux) == 1 and aux[0] is embeds
    if with_writer:
        assert len(calls) == 1 and calls[0][0] is aux and calls[0][1] is positions
    else:
        assert calls == []
