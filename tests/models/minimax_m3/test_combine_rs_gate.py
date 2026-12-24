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
"""Which SP steps TPU_MINIMAX_M3_COMBINE_RS fuses: the MoE layer hands the
fused combine reduce-scatter the steps whose combine is the shared-in-combine
TensorCore combine and whose reduce-scatter is qar_reduce_scatter; every
other step keeps both ops."""

import types

import jax.numpy as jnp
import numpy as np
import pytest
import torch

pytest.importorskip("torch_tpu")

from vllm_torchtpu import envs  # noqa: E402
from vllm_torchtpu.distributed import pallas_all_reduce as par  # noqa: E402
from vllm_torchtpu.layers.core import fused_moe_gmm as fmg  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import moe as mm  # noqa: E402

H, TOPK, KS, SLOTS, NATIVE = 6144, 4, 384, 18, 16
FP8 = jnp.float8_e4m3fn


@pytest.fixture(autouse=True)
def served_flags(monkeypatch):
    monkeypatch.setattr(envs, "USE_MOE_SPARSE_CORE", True)
    monkeypatch.setattr(envs, "TPU_MOE_TC_COMBINE", True)
    monkeypatch.setattr(envs, "ONEHOT_MOE_PERMUTE_THRESHOLD", 2048)


@pytest.mark.parametrize("t", [4096, 8192])
@pytest.mark.parametrize("parts", [2, 4])
def test_served_steps_fuse(t, parts):
    """Above the replica route cap the combine plans for the 16 native slots."""
    assert fmg.combine_rs_applies(t, H, TOPK, SLOTS, NATIVE, KS, FP8, parts)


def test_other_steps_keep_both_ops():
    # One-hot permute range; rank chunks of part of a 256-row tile; 18 slots
    # (no native count): tc_combine_shared's VMEM refuses it.
    assert not fmg.combine_rs_applies(256, H, TOPK, SLOTS, NATIVE, KS, FP8, 4)
    assert not fmg.combine_rs_applies(1024, H, TOPK, SLOTS, NATIVE, KS, FP8, 4)
    assert not fmg.combine_rs_applies(8192, H, TOPK, SLOTS, None, KS, FP8, 4)


def test_combine_pieces_keep_both_ops(monkeypatch):
    """TPU_MOE_TC_COMBINE_PIECES splits the combine into calls the fused
    kernel does not take: those steps keep the chain."""
    monkeypatch.setattr(envs, "TPU_MOE_TC_COMBINE_PIECES", 2)
    assert not fmg.combine_rs_applies(8192, H, TOPK, SLOTS, NATIVE, KS, FP8, 4)


def _armed(qrs: bool):
    return par._Armed(
        ranks=tuple(range(8)),
        op=None,
        rank=torch.zeros((1, 1), dtype=torch.int32),
        qrs_tab=np.zeros((6, 8), np.int32) if qrs else None,
        qrs_min_rows=4096,
    )


def _moe(armed_shape=True, shared_in_combine=True):
    moe = object.__new__(mm.MiniMaxM3MoE)
    torch.nn.Module.__init__(moe)
    moe.experts = types.SimpleNamespace(
        moe_config=types.SimpleNamespace(experts_per_token=TOPK)
    )
    moe._combine_rs_shape = (
        (SLOTS, NATIVE, KS, torch.float8_e4m3fn) if armed_shape else None
    )
    moe._shared_in_combine = lambda n: shared_in_combine
    return moe


def test_combine_rs_armed(monkeypatch):
    ranks = list(range(8))
    rec = _armed(qrs=True)
    monkeypatch.setattr(par, "_ARMED", rec)
    assert _moe().combine_rs_armed(8192, H, ranks) is rec
    assert _moe().combine_rs_armed(4096, H, ranks) is rec
    # Below the qrs minimum the reduce-scatter op runs psum_scatter.
    assert _moe().combine_rs_armed(2048, H, ranks) is None
    # Not armed for this layer (flag off, or not the shared-in-combine layer).
    assert _moe(armed_shape=False).combine_rs_armed(8192, H, ranks) is None
    # This step does not take the shared-in-combine path.
    assert _moe(shared_in_combine=False).combine_rs_armed(8192, H, ranks) is None
    # Another group, or the reduce-scatter op is not qar_reduce_scatter.
    assert _moe().combine_rs_armed(8192, H, list(range(4))) is None
    monkeypatch.setattr(par, "_ARMED", _armed(qrs=False))
    assert _moe().combine_rs_armed(8192, H, ranks) is None


def test_combine_rs_armed_traces_with_a_dynamic_token_dim(monkeypatch):
    """The decision is made in the traced forward (model.py `_ffn_sp`) on the
    token count Dynamo marks dynamic: it specializes per bucket instead of
    breaking the graph."""
    rec = _armed(qrs=True)
    monkeypatch.setattr(par, "_ARMED", rec)
    moe = _moe()
    ranks = list(range(8))

    def fn(x):
        if moe.combine_rs_armed(*x.shape, ranks) is not None:
            return x * 2
        return x

    for t, fused in ((8192, True), (2048, False)):
        torch._dynamo.reset()
        x = torch.ones((t, H), dtype=torch.bfloat16)
        torch._dynamo.mark_dynamic(x, 0)
        out = torch.compile(fn, fullgraph=True, backend="eager")(x)
        assert bool((out == (2 if fused else 1)).all())
    torch._dynamo.reset()
