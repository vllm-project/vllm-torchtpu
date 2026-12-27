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
"""The decode DP attention jax_ops (`ops.msa_dp`: the step plan and the DP
MSA op; `ops.msa.get_msa_local_heads_op`) as torch_tpu ``jax_op``s: they
build (signature check) and their fakes give the expected outputs with a
symbolic token count under ``FakeTensorMode``. Nothing lowers or runs."""

import types

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import (
    DimDynamic,
    ShapeEnv,
    StatelessSymbolicContext,
)

pytest.importorskip("torch_tpu")

GROUP, SEQS, WIDTH, PAGE, D, G, HG, TOPK = 8, 16, 12, 128, 128, 4, 16, 16
TOKENS = 128  # hint of the symbolic token count
# MiniMax M3's MSA config: scale, top-k, init and local blocks.
MSA = (D**-0.5, TOPK, 1, 1)
I32, BF16, U8, F32 = torch.int32, torch.bfloat16, torch.uint8, torch.float32


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


def _mode_and_tokens():
    mode = FakeTensorMode(shape_env=ShapeEnv())
    seed = mode.from_tensor(
        torch.empty(TOKENS),
        symbolic_context=StatelessSymbolicContext(dynamic_sizes=[DimDynamic.DYNAMIC]),
    )
    return mode, seed


def _metadata(mode, positions):
    e = torch.empty
    return types.SimpleNamespace(
        query_start_loc=mode.from_tensor(e(SEQS + 1, dtype=I32)),
        seq_lens=mode.from_tensor(e(SEQS, dtype=I32)),
        block_tables=mode.from_tensor(e(SEQS * WIDTH, dtype=I32)),
        request_distribution=mode.from_tensor(e(3, dtype=I32)),
    )


def _caches(mode, pages=40):
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_fp4

    e = torch.empty
    return (
        mode.from_tensor(e((pages, PAGE // 8, 4, 2 * G * D), dtype=U8)),
        mode.from_tensor(e((pages, PAGE // 8 + 1, 4, D), dtype=U8)),
        mode.from_tensor(e((pages, msa_fp4.scale_rows(G), PAGE), dtype=F32)),
    )


@pytest.mark.parametrize("max_reqs", [0, 3])
def test_dp_plan_op_fake(max_reqs):
    from vllm_torchtpu.models.minimax_m3.experimental import dp_plan
    from vllm_torchtpu.models.minimax_m3.experimental.ops import msa_dp

    op = msa_dp.get_dp_plan_op(GROUP, max_reqs)
    mode, seed = _mode_and_tokens()
    with mode:
        t = seed.shape[0]
        positions = torch.empty(t, dtype=I32)
        plan = op(positions, _metadata(mode, positions), 40)
    cap = TOKENS // GROUP
    s_r = dp_plan.owner_slots(SEQS, cap, max_reqs)
    assert set(plan) == set(msa_dp.PLAN_KEYS)
    assert isinstance(plan["row_dst"].shape[0], torch.SymInt)
    shapes = {k: tuple(int(d) for d in v.shape) for k, v in plan.items()}
    assert shapes == {
        "row_src": (GROUP * cap,),
        "row_dst": (TOKENS,),
        "seq_lens": (GROUP, s_r),
        "block_tables": (GROUP, s_r * WIDTH),
        "query_start_loc": (GROUP, s_r + 1),
        "distribution": (GROUP, 3),
    }


@pytest.mark.parametrize("shared", [False, True])
def test_msa_dp_op_fake(shared):
    from vllm_torchtpu.models.minimax_m3.experimental.ops import msa_dp

    op = msa_dp.get_msa_dp_op(*MSA, shared)
    mode, seed = _mode_and_tokens()
    with mode:
        rows = seed.shape[0] // GROUP
        q = torch.empty((rows, G * HG, D), dtype=BF16)
        k = torch.empty((rows, G, D), dtype=BF16)
        v = torch.empty((rows, G, D), dtype=BF16)
        iq = torch.empty((rows, G, D), dtype=BF16)
        ik = torch.empty((rows, D), dtype=BF16)
        kv, idx, sc = _caches(mode)
        rank = torch.zeros((1,), dtype=I32)
        s_r = SEQS
        plan = {
            "seq_lens": torch.empty((GROUP, s_r), dtype=I32),
            "block_tables": torch.empty((GROUP, s_r * WIDTH), dtype=I32),
            "query_start_loc": torch.empty((GROUP, s_r + 1), dtype=I32),
            "distribution": torch.empty((GROUP, 3), dtype=I32),
        }
        cand_in = torch.empty((rows, G * 2 * TOPK), dtype=F32) if shared else None
        out, cand = op(q, k, v, iq, ik, kv, idx, sc, rank, plan, cand_in)
    assert out.shape == q.shape and out.dtype == BF16
    assert tuple(cand.shape) == (rows, G * 2 * TOPK) and cand.dtype == F32
    assert isinstance(out.shape[0], torch.SymInt)


@pytest.mark.parametrize("fp4", [False, True])
def test_msa_local_heads_op_fake(fp4):
    from vllm_torchtpu.models.minimax_m3.experimental.ops.msa import (
        get_msa_local_heads_op,
    )

    op = get_msa_local_heads_op(*MSA, G, fp4=fp4)
    mode, seed = _mode_and_tokens()
    with mode:
        t = seed.shape[0]
        q = torch.empty((t, G * HG, D), dtype=BF16)
        k = torch.empty((t, G, D), dtype=BF16)
        iq = torch.empty((t, G, D), dtype=BF16)
        ik = torch.empty((t, D), dtype=BF16)
        kv, idx, sc = _caches(mode)
        meta = _metadata(mode, None)
        extra = {"scale_cache": sc} if fp4 else {}
        out = op(q, k, torch.empty_like(k), iq, ik, kv, idx, meta, **extra)
    assert out.shape == q.shape and isinstance(out.shape[0], torch.SymInt)
