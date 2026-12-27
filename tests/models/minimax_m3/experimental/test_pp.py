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
"""MiniMax M3 pipeline parallelism (`pp.py`, model plan slots
pp_layer_partition / pp_dspark_carry), on CPU.

A small `MiniMaxM3Model` (real decoder-layer and stage-loop code over
stand-in attention, FFN and norms) runs once whole and once as pipeline
stages, each stage a separate model object over its layer slice, handed on
as the runtime does (`pp_wave`: hidden_states + residual summed in the model
dtype, residual zero, side tensors as they are). The last stage's hidden
states and DSpark aux states must equal the whole model's bit for bit, and
the carried fc partial sum must equal fc(concat(aux)) up to bf16 rounding.
"""

import types
import zlib

import pytest
import torch
from torch import nn

pytest.importorskip("torch_tpu")

from vllm_torchtpu.models.minimax_m3.experimental import model as mm  # noqa: E402
from vllm_torchtpu.models.minimax_m3.experimental import (
    plan as model_plan,  # noqa: E402
)
from vllm_torchtpu.models.minimax_m3.experimental import pp  # noqa: E402
from vllm_torchtpu.platforms import pp_validation  # noqa: E402

T, H, L, EPS = 24, 64, 7, 1e-6


def _gen(*seed):
    return torch.Generator().manual_seed(zlib.crc32(repr(seed).encode()))


def _randn(shape, seed, scale=1.0):
    return torch.randn(shape, generator=_gen(*seed)) * scale


class _Norm(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.weight = _randn(H, seed, 0.1).to(torch.bfloat16)

    def _norm(self, x):
        xf = x.float()
        var = xf.pow(2).mean(-1, keepdim=True)
        return (xf * torch.rsqrt(var + EPS) * (1.0 + self.weight.float())).to(x.dtype)

    def forward(self, x, residual=None):
        if residual is None:
            return self._norm(x)
        x = x + residual
        return self._norm(x), x


class _Attn(nn.Module):
    """Causal running mean of tanh(x A) (attention mixes rows), then B."""

    def __init__(self, seed):
        super().__init__()
        self.a = _randn((H, H), (*seed, "a"), H**-0.5).to(torch.bfloat16)
        self.b = _randn((H, H), (*seed, "b"), H**-0.5).to(torch.bfloat16)
        self.qkv_proj = None
        self.index_reuse_full = None

    def forward(self, positions, x, index_reuse=None):
        h = torch.tanh((x @ self.a).float()).cumsum(0)
        h = (h / torch.arange(1, h.shape[0] + 1).unsqueeze(1)).to(x.dtype)
        return h @ self.b


class _FFN(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.a = _randn((H, 2 * H), (*seed, "a"), H**-0.5).to(torch.bfloat16)
        self.b = _randn((2 * H, H), (*seed, "b"), (2 * H) ** -0.5).to(torch.bfloat16)

    def forward(self, x):
        return torch.tanh(x @ self.a) @ self.b


def _layer(idx):
    layer = object.__new__(mm.MiniMaxM3DecoderLayer)
    nn.Module.__init__(layer)
    layer.is_moe_layer = idx >= 2
    layer.tp_size = 1
    layer.self_attn = _Attn((idx, "attn"))
    if layer.is_moe_layer:
        layer.block_sparse_moe = _FFN((idx, "moe"))
    else:
        layer.mlp = _FFN((idx, "mlp"))
    layer.input_layernorm = _Norm((idx, "in"))
    layer.post_attention_layernorm = _Norm((idx, "post"))
    return layer


_LAYERS = None


def _layers():
    global _LAYERS
    if _LAYERS is None:
        _LAYERS = nn.ModuleList(_layer(i) for i in range(L))
    return _LAYERS


def _base_model():
    model = object.__new__(mm.MiniMaxM3Model)
    nn.Module.__init__(model)
    model.config = types.SimpleNamespace(hidden_size=H)
    model.layers = _layers()
    model.norm = _Norm(("final",))
    model.aux_hidden_state_layers = ()
    model.tp_size = 1
    model.sp_mode = "off"
    model.index_reuse = False
    model.residual_ar_armed = False
    return model


def _whole(targets):
    model = _base_model()
    model.aux_hidden_state_layers = tuple(targets)
    return model


def _stage(plan, rank, fc_weight):
    model = _base_model()
    model.stage_plan = plan
    model.pp_rank = rank
    model.is_first_stage = rank == 0
    model.is_last_stage = rank == plan.num_stages - 1
    model.start_layer, model.end_layer = plan.bounds(rank)
    model.dspark_owned = plan.owned_targets(rank) if plan.carry == "fc_partial" else ()
    model.dspark_fc_parts = None
    if model.dspark_owned:
        model.set_dspark_fc_parts(
            pp.fc_parts(fc_weight, plan.targets, model.dspark_owned)
        )
    return model


def _handoff(out, rows):
    """What `pp_wave` gives the next stage."""
    tensors = dict(out.tensors)
    tensors["hidden_states"] = tensors["hidden_states"] + tensors.pop("residual")
    tensors["residual"] = torch.zeros_like(tensors["hidden_states"])
    return type(out)(tensors)


def _run_pipeline(plan, x, positions, fc_weight):
    carried = None
    for rank in range(plan.num_stages):
        model = _stage(plan, rank, fc_weight)
        out = mm.MiniMaxM3Model.forward(
            model,
            None,
            positions,
            inputs_embeds=x if rank == 0 else None,
            intermediate_tensors=carried,
        )
        if rank < plan.num_stages - 1:
            keys = set(out.tensors)
            assert keys == {"hidden_states", "residual", *plan.intermediate_keys()}
            empty = mm.MiniMaxM3Model.make_empty_intermediate_tensors(
                model, 1, torch.bfloat16, "cpu"
            )
            assert set(empty.tensors) == keys
            carried = _handoff(out, T)
    return out


def _inputs():
    return _randn((T, H), ("x",)).to(torch.bfloat16), torch.arange(T)


# Entries: the embedding (0), the outputs of layers 1, 3 (a stage edge in
# some splits) and 6 (the last layer, on the last stage).
TARGETS = (0, 2, 4, 7)


def _fc_weight():
    return _randn((H, len(TARGETS) * H), ("fc",), (len(TARGETS) * H) ** -0.5).to(
        torch.bfloat16
    )


@pytest.mark.parametrize("partition", [(3, 4), (2, 2, 3), (1, 3, 1, 2), (4, 3)])
@pytest.mark.parametrize("mode", ["fc_partial", "aux"])
def test_pipeline_equals_whole_model(partition, mode):
    x, positions = _inputs()
    fc_weight = _fc_weight()
    hidden_ref, aux_ref = mm.MiniMaxM3Model.forward(
        _whole(TARGETS), None, positions, inputs_embeds=x
    )
    assert len(aux_ref) == len(TARGETS)
    plan = pp.StagePlan(partition, mode, TARGETS)
    hidden, aux = _run_pipeline(plan, x, positions, fc_weight)
    torch.testing.assert_close(hidden, hidden_ref, rtol=0, atol=0)
    concat = torch.cat(aux_ref, dim=-1)
    if mode == "aux":
        assert len(aux) == len(TARGETS)
        for got, want in zip(aux, aux_ref):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        return
    (partial,) = aux
    assert partial.dtype == torch.float32 and partial.shape == (T, H)
    exact = concat.float() @ fc_weight.float().t()
    served = (concat @ fc_weight.t()).float()  # the drafter's one bf16 matmul
    # Each stage rounds its products to bf16 once: within a few bf16 ulps of
    # the exact sum, like the one-matmul path.
    tol = dict(rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(partial, exact, **tol)
    torch.testing.assert_close(served, exact, **tol)
    err_pp = (partial - exact).norm() / exact.norm()
    err_one = (served - exact).norm() / exact.norm()
    assert err_pp < 4 * err_one + 1e-3, (float(err_pp), float(err_one))


def test_pipeline_without_dspark_returns_hidden_states():
    x, positions = _inputs()
    hidden_ref = mm.MiniMaxM3Model.forward(_whole(()), None, positions, inputs_embeds=x)
    out = _run_pipeline(pp.StagePlan((2, 3, 2), "off", ()), x, positions, None)
    torch.testing.assert_close(out, hidden_ref, rtol=0, atol=0)


# ----------------------------------------------------------------- the split
def test_stage_plan_slots():
    plan = pp.StagePlan((2, 2, 3), "aux", TARGETS)
    assert [plan.bounds(r) for r in range(3)] == [(0, 2), (2, 4), (4, 7)]
    assert plan.owned_targets(0) == (0, 2)
    assert plan.owned_targets(1) == (4,)
    assert plan.owned_targets(2) == (7,)
    assert plan.aux_slots == (0, 2, 4)
    assert plan.intermediate_keys() == ("dspark_aux_0", "dspark_aux_2", "dspark_aux_4")
    fc = pp.StagePlan((2, 2, 3), "fc_partial", TARGETS)
    assert fc.intermediate_keys() == (pp.CONTEXT_PARTIAL_KEY,)


def test_balanced_partition_minimizes_the_costliest_stage():
    targets = (4, 18, 32, 46, 60)  # MiniMax-M3.1 dspark_target_layer_ids + 1
    freq = [0] * 3 + [1] * 57
    for mode in ("fc_partial", "aux"):
        costs = pp.layer_costs(60, freq, targets, mode)
        tail = pp.tail_cost(mode, True)
        split = pp.balanced_partition(costs, 8, tail)
        assert sum(split) == 60 and len(split) == 8 and min(split) >= 1

        def worst(parts, costs=costs, tail=tail):
            edges = [0]
            for n in parts:
                edges.append(edges[-1] + n)
            stage = [sum(costs[a:b]) for a, b in zip(edges, edges[1:])]
            stage[-1] += tail
            return max(stage)

        # No worse than vLLM's even split or the hand split 8,8,8,7,7,7,7,8.
        assert worst(split) <= worst([7, 7, 7, 8, 8, 8, 8, 7]) + 1e-9
        assert worst(split) <= worst([8, 8, 8, 7, 7, 7, 7, 8]) + 1e-9
    assert pp.balanced_partition([1.0] * 8, 4) == [2, 2, 2, 2]
    assert pp.balanced_partition([1.0, 1.0, 1.0, 1.0, 1.0], 2, tail=1.0) == [3, 2]
    with pytest.raises(ValueError):
        pp.parse_partition("8,8", 60, 8)
    assert pp.parse_partition("8,8,8,7,7,7,7,8", 60, 8) == [8, 8, 8, 7, 7, 7, 7, 8]


def test_fc_parts_sum_to_fc():
    w = _fc_weight()
    hs = [_randn((T, H), ("h", i)) for i in range(len(TARGETS))]
    parts = pp.fc_parts(w.float(), TARGETS, TARGETS)
    total = sum(h @ p for h, p in zip(hs, parts))
    torch.testing.assert_close(
        total, torch.cat(hs, -1) @ w.float().t(), rtol=1e-4, atol=1e-4
    )
    # A stage's subset in its own order.
    sub = pp.fc_parts(w.float(), TARGETS, (4,))
    torch.testing.assert_close(sub[0], w.float()[:, 2 * H : 3 * H].t())


# ------------------------------------------------- the validation hook
def _config(
    pp_size=8, method="dspark", producer=True, profile="agentx-disagg-prefill-pp"
):
    spec = types.SimpleNamespace(
        method=method,
        num_speculative_tokens=7,
        draft_model_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(dspark_target_layer_ids=[3, 17, 31, 45, 59])
        ),
    )
    return types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(
            pipeline_parallel_size=pp_size,
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
        ),
        scheduler_config=types.SimpleNamespace(async_scheduling=False),
        speculative_config=spec,
        kv_transfer_config=types.SimpleNamespace(
            is_kv_producer=producer,
            kv_connector="TPURaidenConnector",
            kv_connector_extra_config={},
        ),
        model_config=types.SimpleNamespace(
            architectures=["MiniMaxM3SparseForConditionalGeneration"],
            hf_text_config=types.SimpleNamespace(num_hidden_layers=60),
        ),
        additional_config={"model_plan": {"profile": profile}},
    )


def test_dspark_producer_admission(monkeypatch):
    monkeypatch.setattr(pp_validation, "_PP_DSPARK_PRODUCERS", {})
    cfg = _config()
    assert not pp_validation.admits_pp_dspark_producer(cfg)  # nothing registered
    pp_validation.register_pp_dspark_producer(
        "vllm_torchtpu.models.minimax_m3.experimental.pp:admits_dspark_producer",
        "MiniMaxM3SparseForConditionalGeneration",
    )
    assert pp_validation.admits_pp_dspark_producer(cfg)
    assert not pp_validation.admits_pp_dspark_producer(_config(producer=False))
    assert not pp_validation.admits_pp_dspark_producer(_config(method="mtp"))
    # The prefill profile (no carry) keeps DSpark off pipelines.
    assert not pp_validation.admits_pp_dspark_producer(
        _config(profile="agentx-disagg-prefill")
    )
    monkeypatch.setattr(pp_validation, "_legacy_ray_executor", lambda: False)
    monkeypatch.setattr("vllm_torchtpu.distributed.pp_push.ring_handoff", lambda: False)
    # the producer setting bundle has its own tests (test_pp_validation)
    monkeypatch.setattr(
        pp_validation, "pipeline_producer_setting_gaps", lambda config: []
    )
    pp_validation.validate_pipeline_parallel_config(cfg)  # admitted
    with pytest.raises(NotImplementedError, match="speculative decoding"):
        pp_validation.validate_pipeline_parallel_config(
            _config(profile="agentx-disagg-prefill")
        )


def test_draft_kv_head_major_registration(monkeypatch):
    monkeypatch.setattr(pp_validation, "_PP_DRAFT_KV_HEAD_MAJOR", {})
    cfg = _config()
    assert not pp_validation.pp_draft_kv_head_major(cfg)  # nothing registered
    pp_validation.register_pp_draft_kv_head_major(
        "vllm_torchtpu.models.minimax_m3.experimental.pp:draft_kv_head_major",
        "MiniMaxM3SparseForConditionalGeneration",
    )
    assert pp_validation.pp_draft_kv_head_major(cfg)
    assert not pp_validation.pp_draft_kv_head_major(_config(pp_size=1))
    assert not pp_validation.pp_draft_kv_head_major(
        _config(profile="agentx-disagg-prefill")
    )


def test_pp_profile_pins_tp1_paths_off():
    values = model_plan.knob_values(_config())
    assert values["msa_local_kv_heads"] is True
    assert values["pp_layer_partition"] == "cost"
    assert values["pp_dspark_carry"] == "fc_partial"
    assert values["pp_draft_kv_head_major"] is True
    assert values["sp_mode"] == "off"
    assert values["fused_residual_ar"] == 0
    assert values["mega_moe_max_tokens"] == 0
    assert values["shared_in_combine"] is False
    assert values["msa_index_reuse_decode"] == ""
    assert values["dcp_exchange_async"] is False
    # Kernel levers of the prefill profile stay.
    prefill = model_plan.knob_values(_config(profile="agentx-disagg-prefill"))
    assert values["msa_prefill_precision"] == prefill["msa_prefill_precision"]


def test_registered_class_passes_vllm_supports_pp():
    # vLLM rejects --pipeline-parallel-size > 1 at config time unless the
    # registered class itself passes supports_pp (attributes + forward kw).
    from vllm.model_executor.models.interfaces import supports_pp

    from vllm_torchtpu.models.minimax_m3.experimental.model import (
        MiniMaxM3SparseForCausalLM,
    )

    assert supports_pp(MiniMaxM3SparseForCausalLM)
