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
"""k29_glue / sp_quant_pallas under Dynamo:
the 4-bit DCP4 op over two KV heads with the overlap-indexer path and the
head-major group gather ("kvhm") traces with ``torch.compile(fullgraph=True)``
over meta tensors at a head-parallel token count, and the SP quantize op
likewise. The route logs live in the JAX bodies only, which Dynamo never
runs. Nothing lowers or runs."""

import pytest
import torch

from tests.models.minimax_m3.experimental import test_msa_index_reuse_fake_tracing as ft
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan

pytest.importorskip("torch_tpu")

SHAPE = dict(ft.SERVED["c64"], dcp=4, g=2)
ENVS = {
    "hp_exchange_overlap_indexer": "1",
    "k29_glue": "unrot2d+rs8+kvhm",
    "sp_quant_pallas": "2k",
}
HP_TOKENS = 4096  # >= HEAD_PARALLEL_MIN_TOKENS: the head-parallel path
_SCALE = ft.SCALE * 2.875  # unique op names in this process


@pytest.fixture(scope="module")
def op():
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.experimental.ops import msa as msa_ops

    real = dcp_mod.get_dcp_group
    mp = pytest.MonkeyPatch()
    for k, v in ENVS.items():
        model_plan.pin_value(k, v, mp)
    dcp_mod.get_dcp_group = lambda: ft._Group(SHAPE["dcp"])
    try:
        built = msa_ops.get_msa_dcp_op(
            _SCALE, ft.TOPK, 0, 1, SHAPE["dcp"], SHAPE["reps"], fp4=True, decode_rows=4
        )
    finally:
        dcp_mod.get_dcp_group = real
    yield built, mp
    mp.undo()
    msa_ops.get_msa_dcp_op.cache_clear()


def test_kvhm_indexed_path_dynamo(op, monkeypatch):
    from vllm_torchtpu.models.minimax_m3.experimental.ops import msa as msa_ops

    built, _ = op
    calls = []
    real_hm = msa_ops.gather_group_kv_head_major

    def spy(*args, **kwargs):
        calls.append(tuple(args[0].shape))
        return real_hm(*args, **kwargs)

    def no_old(*args):
        raise AssertionError("token-major gather on the kvhm path")

    monkeypatch.setattr(msa_ops, "gather_group_kv_head_major", spy)
    monkeypatch.setattr(msa_ops, "gather_group_kv", no_old)
    for k, v in ENVS.items():
        model_plan.pin_value(k, v, monkeypatch)
    num = HP_TOKENS
    meta = ft._Metadata(
        *[t.to("meta") for t in ft._meta(SHAPE)], ft._empty((3,), ft.I32).to("meta")
    )
    args = [
        ft._empty((num, SHAPE["heads"], ft.HEAD_DIM), ft.BF16),
        ft._empty((num, 1, ft.HEAD_DIM), ft.BF16),
        ft._empty((num, 1, ft.HEAD_DIM), ft.BF16),
        ft._empty((num, 1, ft.HEAD_DIM), ft.BF16),
        ft._empty((num, ft.HEAD_DIM), ft.BF16),
    ]
    args = [a.to("meta") for a in args]
    caches = [ft._kv(SHAPE).to("meta"), ft._index(SHAPE).to("meta")]
    extra = dict(
        dcp_rank=ft._empty((1,), ft.I32).to("meta"),
        scale_cache=ft._scale(SHAPE).to("meta"),
        hadamard=ft._empty((ft.HEAD_DIM, ft.HEAD_DIM), ft.BF16).to("meta"),
    )
    torch._dynamo.reset()

    def fn(q, k, v, iq, ik):
        return built(q, k, v, iq, ik, *caches, meta, **extra) + 1

    out = torch.compile(fn, backend="eager", fullgraph=True)(*args)
    assert out.shape == (num, SHAPE["heads"], ft.HEAD_DIM)
    assert calls, "kvhm head-major gather not taken"

    # `row_amax`: the indexed op's output rows' amax beside it, lane-dense.
    def fn_amax(q, k, v, iq, ik):
        out, amax = built(q, k, v, iq, ik, *caches, meta, row_amax=True, **extra)
        return out + 1, amax

    torch._dynamo.reset()
    out, amax = torch.compile(fn_amax, backend="eager", fullgraph=True)(*args)
    assert out.shape == (num, SHAPE["heads"], ft.HEAD_DIM)
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import sp_quant_rows

    assert amax.shape == sp_quant_rows.amax_shape(num) and amax.dtype == torch.float32


def test_sp_quantize_op_dynamo(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.experimental import sp_o_proj

    for k, v in ENVS.items():
        model_plan.pin_value(k, v, monkeypatch)
    x = torch.empty((HP_TOKENS, 1024), dtype=torch.bfloat16).to("meta")
    torch._dynamo.mark_dynamic(x, 0)
    torch._dynamo.reset()
    q, s = torch.compile(lambda x: sp_o_proj._quantize_op(x), backend="eager", fullgraph=True)(x)
    assert q.shape == (HP_TOKENS, 1024) and q.dtype == torch.float8_e4m3fn
    assert s.shape == (HP_TOKENS, 1)


def test_sched_group_layer_ops_dynamo(monkeypatch):
    """sc_exchange_sched_group (r5 1cc334c832): under the SparseCore page
    exchange `prepare_layer` builds the layer's own indexer ops (scheduling
    group layer id + 1, its own op name) and the op traces with its
    ``layer_id``; with the knob off layers share the op."""
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.experimental.ops import msa as msa_ops

    pins = {
        **ENVS,
        "dcp_exchange_sc": "2",
        "dcp_exchange_scales": "1",
        "sc_exchange_sched_group": "1",
        "idx_prefill_picks_v2": "1",
    }
    for k, v in pins.items():
        model_plan.pin_value(k, v, monkeypatch)
    names = []
    real_ix = msa_ops._get_msa_dcp_heads_indexed_op

    def spy(*a, **kw):
        names.append(kw.get("scheduling_group"))
        return real_ix(*a, **kw)

    monkeypatch.setattr(msa_ops, "_get_msa_dcp_heads_indexed_op", spy)
    real = dcp_mod.get_dcp_group
    dcp_mod.get_dcp_group = lambda: ft._Group(SHAPE["dcp"])
    try:
        built = msa_ops.get_msa_dcp_op(
            _SCALE * 1.25, ft.TOPK, 0, 1, SHAPE["dcp"], SHAPE["reps"], fp4=True,
            decode_rows=4,
        )  # fmt: skip
        assert names == [None, None]  # the shared token-major and kvhm ops
        built.prepare_layer(5)
        assert names[2:] == [6, 6]
        model_plan.pin_value("sc_exchange_sched_group", "0", monkeypatch)
        built.prepare_layer(7)
        assert len(names) == 4
        model_plan.pin_value("sc_exchange_sched_group", "1", monkeypatch)
    finally:
        dcp_mod.get_dcp_group = real
    num = HP_TOKENS
    meta = ft._Metadata(
        *[t.to("meta") for t in ft._meta(SHAPE)], ft._empty((3,), ft.I32).to("meta")
    )
    args = [
        ft._empty((num, SHAPE["heads"], ft.HEAD_DIM), ft.BF16),
        *(ft._empty((num, 1, ft.HEAD_DIM), ft.BF16) for _ in range(3)),
        ft._empty((num, ft.HEAD_DIM), ft.BF16),
    ]
    args = [a.to("meta") for a in args]
    caches = [ft._kv(SHAPE).to("meta"), ft._index(SHAPE).to("meta")]
    extra = dict(
        dcp_rank=ft._empty((1,), ft.I32).to("meta"),
        scale_cache=ft._scale(SHAPE).to("meta"),
        hadamard=ft._empty((ft.HEAD_DIM, ft.HEAD_DIM), ft.BF16).to("meta"),
        layer_id=5,
    )
    torch._dynamo.reset()

    def fn(q, k, v, iq, ik):
        return built(q, k, v, iq, ik, *caches, meta, **extra) + 1

    out = torch.compile(fn, backend="eager", fullgraph=True)(*args)
    assert out.shape == (num, SHAPE["heads"], ft.HEAD_DIM)


def test_kv_first_query_fence_dynamo(monkeypatch):
    """sp_kv_first_min_tokens (r5 1c0f03f749): on a kv-first step the kvhm
    head-parallel path holds the queries with the group KV gather behind the
    pair barrier; below the size it does not."""
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.layers.adapter.custom_ops import (
        optimization_barrier_op as barrier,
    )
    from vllm_torchtpu.models.minimax_m3.experimental.ops import msa as msa_ops

    for k, v in {**ENVS, "sp_kv_first_min_tokens": str(HP_TOKENS)}.items():
        model_plan.pin_value(k, v, monkeypatch)
    real_pair = barrier.optimization_barrier_pair_op()
    fenced = []

    def pair(q, kvq):
        fenced.append((tuple(q.shape), tuple(kvq.shape)))
        return real_pair(q, kvq)

    monkeypatch.setattr(barrier, "optimization_barrier_pair_op", lambda: pair)
    real = dcp_mod.get_dcp_group
    dcp_mod.get_dcp_group = lambda: ft._Group(SHAPE["dcp"])
    try:
        built = msa_ops.get_msa_dcp_op(
            _SCALE * 1.5, ft.TOPK, 0, 1, SHAPE["dcp"], SHAPE["reps"], fp4=True,
            decode_rows=4,
        )  # fmt: skip
    finally:
        dcp_mod.get_dcp_group = real
    meta = ft._Metadata(
        *[t.to("meta") for t in ft._meta(SHAPE)], ft._empty((3,), ft.I32).to("meta")
    )
    caches = [ft._kv(SHAPE).to("meta"), ft._index(SHAPE).to("meta")]
    extra = dict(
        dcp_rank=ft._empty((1,), ft.I32).to("meta"),
        scale_cache=ft._scale(SHAPE).to("meta"),
        hadamard=ft._empty((ft.HEAD_DIM, ft.HEAD_DIM), ft.BF16).to("meta"),
    )

    def run(num):
        args = [
            ft._empty((num, SHAPE["heads"], ft.HEAD_DIM), ft.BF16),
            ft._empty((num, 1, ft.HEAD_DIM), ft.BF16),
            ft._empty((num, 1, ft.HEAD_DIM), ft.BF16),
            ft._empty((num, 1, ft.HEAD_DIM), ft.BF16),
            ft._empty((num, ft.HEAD_DIM), ft.BF16),
        ]
        args = [a.to("meta") for a in args]
        torch._dynamo.reset()

        def fn(q, k, v, iq, ik):
            return built(q, k, v, iq, ik, *caches, meta, **extra) + 1

        return torch.compile(fn, backend="eager", fullgraph=True)(*args)

    out = run(HP_TOKENS)
    assert out.shape == (HP_TOKENS, SHAPE["heads"], ft.HEAD_DIM)
    assert len(fenced) == 1, "kv-first query fence not taken"
    model_plan.pin_value("sp_kv_first_min_tokens", str(2 * HP_TOKENS), monkeypatch)
    run(HP_TOKENS)
    assert len(fenced) == 1, "fence taken below sp_kv_first_min_tokens"
