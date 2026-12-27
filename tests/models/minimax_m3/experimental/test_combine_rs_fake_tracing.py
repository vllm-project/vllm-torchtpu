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
"""combine_rs under Dynamo: an SP MoE layer's fused combine
reduce-scatter path (`MiniMaxM3MoE.combine_rs_armed` ->
`fused_moe_gmm_shared(reduce_scatter=...)`) traces with
``torch.compile(fullgraph=True)`` over meta tensors once its op is prebuilt.
The prebuilt op is a stand-in custom op of the same signature; nothing lowers
or runs. The armed layout table is numpy, which Dynamo traces as a tensor:
building the op in the trace failed the server's warmup ("Could not extract
specialized integer from data-dependent expression")."""

import types

import numpy as np
import pytest
import torch

pytest.importorskip("torch_tpu")

T, H, E, TOPK, KS = 8192, 6144, 16, 4, 384
ACT = "swigluoai_uninterleave"


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


@pytest.fixture
def armed(monkeypatch):
    from vllm_torchtpu.distributed import pallas_all_reduce as par
    from vllm_torchtpu.layers.adapter import fused_moe as fm

    rec = par._Armed(
        ranks=tuple(range(8)),
        op=None,
        rank=torch.zeros(1, 1, dtype=torch.int32),
        qrs_tab=np.arange(48, dtype=np.int32).reshape(6, 8),
        qrs_min_rows=4096,
    )
    monkeypatch.setattr(par, "_ARMED", rec)
    monkeypatch.setattr(fm, "_fused_moe_shared_rs_cache", {})
    return rec


def _stand_in_op():
    lib = torch.library.Library("combine_rs_fake_tracing", "FRAGMENT")
    lib.define(
        "rs(Tensor x, Tensor w1, Tensor w2, Tensor s1, Tensor s2, Tensor tw, "
        "Tensor ti, Tensor es, Tensor act, Tensor sw, Tensor ss, Tensor xs, "
        "Tensor rank) -> Tensor"
    )
    torch.library.register_fake("combine_rs_fake_tracing::rs", lib=lib)(
        lambda x, *args: x.new_empty(
            (x.shape[0] // 8, x.shape[1]), dtype=torch.bfloat16
        )
    )
    return lib, torch.ops.combine_rs_fake_tracing.rs


def test_fused_path_traces_fullgraph(armed):
    from vllm_torchtpu.layers.adapter import fused_moe as fm
    from vllm_torchtpu.models.minimax_m3.experimental import moe

    lib, op = _stand_in_op()
    key = fm._fused_moe_shared_rs_key(topk=TOPK, activation=ACT)
    fm._fused_moe_shared_rs_cache[key] = op
    routed = types.SimpleNamespace(
        moe_config=types.SimpleNamespace(experts_per_token=TOPK),
        w13_weight=torch.empty(E, 1, 1, device="meta"),
    )
    layer = types.SimpleNamespace(
        _combine_rs_min_tokens=T, experts=types.SimpleNamespace(routed_experts=routed)
    )

    def step(q8, scale, sw, ss, w1, w2, s1, s2, tw, ti, es, act):
        route = moe.GatherRoute(tw, ti, None, (sw, ss))
        rec = moe.MiniMaxM3MoE.combine_rs_armed(layer, (q8, scale), route, range(8))
        assert rec is armed
        return fm.fused_moe_gmm_shared(
            hidden_states=q8,
            w1=w1,
            w2=w2,
            w1_scale=s1,
            w2_scale=s2,
            topk_weights=tw,
            topk_ids=ti,
            experts_start=es,
            shared_act=act,
            shared_w=sw,
            shared_scale=ss,
            topk=TOPK,
            activation=ACT,
            reduce_scatter=rec,
            hidden_scale=scale,
        )

    def meta(*shape, dtype=torch.bfloat16):
        return torch.empty(*shape, dtype=dtype, device="meta")

    f8 = torch.float8_e4m3fn
    args = (
        meta(T, H, dtype=f8),
        meta(T, 1, dtype=torch.float32),
        meta(KS, H, dtype=f8),
        meta(H, dtype=torch.float32),
        meta(E, 2, 2),
        meta(E, 2, 2),
        meta(E, 2),
        meta(E, 2),
        meta(T, TOPK, dtype=torch.float32),
        meta(T, TOPK, dtype=torch.int32),
        meta((), dtype=torch.int32),
        meta(T, KS),
    )
    torch._dynamo.reset()
    out = torch.compile(step, fullgraph=True, backend="eager")(*args)
    assert tuple(out.shape) == (T // 8, H)
    # Below the layer's floor (`tc_combine_min_tokens`) the step keeps two ops.
    layer._combine_rs_min_tokens = T + 1
    route = moe.GatherRoute(args[8], args[9], None, (args[2], args[3]))
    assert moe.MiniMaxM3MoE.combine_rs_armed(layer, args[:2], route, range(8)) is None
    del lib


def test_unbuilt_op_refuses(armed):
    from vllm_torchtpu.layers.adapter import fused_moe as fm

    with pytest.raises(RuntimeError, match="not prebuilt"):
        fm._get_fused_moe_shared_rs_op(topk=TOPK, activation=ACT)
