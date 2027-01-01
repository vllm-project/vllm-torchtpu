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
"""Size dispatch of the TP all-reduce kernel at hidden 6144 over 8 ranks: the
cap values that admit each decode bucket, and the libtpu flags the arm log
reports."""

import pytest

from vllm_torchtpu.kernels.collectives import tp_all_reduce as kernel

HIDDEN, N = 6144, 8


@pytest.mark.parametrize("rows", [8, 16, 24, 32, 48, 96, 128, 256])
def test_decode_buckets_need_no_padding(rows):
    padded, m, w = kernel.view_shape(rows, HIDDEN, N)
    assert padded == rows
    assert m * w == rows * HIDDEN


@pytest.mark.parametrize(
    "cap,largest", [(524288, 40), (589824, 48), (1572864, 128)]
)
def test_cap_admits_up_to(cap, largest):
    assert kernel.view_bytes(largest, HIDDEN, N) <= cap
    assert kernel.view_bytes(largest + 8, HIDDEN, N) > cap


def test_collective_flags_last_value_wins():
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    args = (
        " --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false"
        " --xla_tpu_dvfs_p_state=7"
        " --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=true"
        " --xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes=16777216"
    )
    got = par.collective_flags(args)
    assert got["xla_tpu_enable_sparse_core_collective_offload_reduce_scatter"] == "true"
    assert got["xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes"] == "16777216"
    assert got["xla_tpu_enable_sparse_core_hierarchical_all_reduce"] == "default"
    assert set(par.collective_flags("")) == set(got)


@pytest.mark.parametrize(
    "rows,direct_rows,want",
    [(32, 16, True), (24, 16, False), (24, 8, True), (8, 8, True), (12, 4, False), (32, 0, False)],
)
def test_direct_layout_gate(rows, direct_rows, want):
    assert kernel.direct_ok(rows, HIDDEN, N, direct_rows) is want
    # 6144 / 8 = 768 lanes per rank chunk: whole lane tiles.
    assert not kernel.direct_ok(rows, 6144 + 128, N, 8)


@pytest.mark.parametrize(
    "rows,qar_min,want",
    [
        (8, 1024, "pallas"),  # decode bucket under the cap: Pallas, direct rows
        (512, 1024, "psum"),  # between the cap and the qar minimum
        (1024, 1024, "qar"),
        (8192, 1024, "qar"),
        (8192, 0, "psum"),  # qar off
    ],
)
def test_size_routing_with_qar_and_direct_rows(monkeypatch, rows, qar_min, want):
    """The op picks one path per static size: Pallas (keeping direct_rows),
    psum, or qar at >= TPU_TP_QAR_MIN_TOKENS rows."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    calls = []
    monkeypatch.setattr(
        par.kernel, "all_reduce", lambda x, r, n, d=0, e=False: calls.append(("pallas", d)) or x
    )
    monkeypatch.setattr(par.qar, "all_reduce_v2", lambda x, r, t: calls.append(("qar",)) or x)
    monkeypatch.setattr(par.lax, "psum", lambda x, a: calls.append(("psum",)) or x)
    tab = object() if qar_min else None
    body = par._body(N, 589824, "x", direct_rows=8, qar_min_rows=qar_min, qar_tab=tab)
    import numpy as np

    body(np.zeros((rows, HIDDEN), np.float32), None)
    assert [c[0] for c in calls] == [want]
    if want == "pallas":
        assert calls[0][1] == 8


def test_qar_layout_from_abstract_device_ids():
    """Serving meshes hold id-only devices; the id layout must give a valid
    ring (siblings share a chip, ring neighbours are on adjacent chips)."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    import numpy as np

    class _Dev:
        def __init__(self, i):
            self.id = i

    class _Mesh:
        devices = np.array([_Dev(i) for i in range(8)], dtype=object)

    devs = par._qar_devices(_Mesh())
    tab = par.qar.layout_table(devs)
    for i, d in enumerate(devs):
        sib = devs[tab[par.qar.SIB, i]]
        assert sib.coords == d.coords and sib.core_on_chip != d.core_on_chip
        nxt = devs[tab[par.qar.CW_NEXT, i]]
        assert nxt.core_on_chip == d.core_on_chip
        assert sum(abs(a - b) for a, b in zip(nxt.coords, d.coords)) == 1


def test_ring_layout_table_independent_of_qrs_tab():
    """`ring_layout_table` builds the 8-core ring table without TPU_MINIMAX_M3_SP_QRS
    and refuses non-rank-ordered, missing-mesh, or non-8-rank records."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    import numpy as np

    class _Dev:
        def __init__(self, i):
            self.id = i

    class _Mesh:
        devices = np.array([_Dev(i) for i in range(8)], dtype=object)

    mesh = _Mesh()
    armed = par._Armed(
        ranks=tuple(range(8)),
        op=None,
        rank=None,
        rank_ordered=True,
        qrs_tab=None,
        mesh=mesh,
    )
    tab = par.ring_layout_table(armed)
    assert tab is not None
    assert tab.shape == (6, 8)
    expected = par.qrs.layout_table(par._qar_devices(mesh))
    assert np.array_equal(tab, expected)

    # Existing qrs_tab is reused directly.
    sentinel = np.zeros((6, 8), dtype=np.int32)
    armed_with_qrs = par._Armed(
        ranks=tuple(range(8)),
        op=None,
        rank=None,
        rank_ordered=True,
        qrs_tab=sentinel,
        mesh=mesh,
    )
    assert par.ring_layout_table(armed_with_qrs) is sentinel

    # Guard rejections: non-rank-ordered, missing mesh, non-8-rank TP group.
    assert (
        par.ring_layout_table(
            par._Armed(
                ranks=tuple(range(8)),
                op=None,
                rank=None,
                rank_ordered=False,
                mesh=mesh,
            )
        )
        is None
    )
    assert (
        par.ring_layout_table(
            par._Armed(
                ranks=tuple(range(8)),
                op=None,
                rank=None,
                rank_ordered=True,
                mesh=None,
            )
        )
        is None
    )
    assert (
        par.ring_layout_table(
            par._Armed(
                ranks=tuple(range(4)),
                op=None,
                rank=None,
                rank_ordered=True,
                mesh=mesh,
            )
        )
        is None
    )


def test_compliant_env_defaults(monkeypatch):
    """Non-compliant lossy/int8 collective and one-row synthetic shortcuts
    must default off."""
    from vllm_torchtpu import envs

    checked = {
        "TPU_MINIMAX_M3_SP_FP4_GATHER": False,
        "TPU_MINIMAX_M3_COMBINE_RS": False,
        "TPU_MINIMAX_M3_DCP_HEADS_MERGE_RH_I8_MIN_TOKENS": 0,
        "TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY": False,
        "TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER": True,
        "TPU_TP_QAR_MIN_TOKENS": 0,
        "TPU_MINIMAX_M3_SP_QRS": False,
        "TPU_MINIMAX_M3_MSA_INDEX_REUSE_DECODE": "",
    }
    for key in checked:
        monkeypatch.delenv(key, raising=False)
    for key, want in checked.items():
        assert getattr(envs, key) == want, f"{key} default changed"


def test_sp_ag_qkv_arms_without_sp_qrs(monkeypatch):
    """`sp_ag_qkv.arm` uses `pallas_all_reduce.ring_layout_table` so it still
    arms when TPU_MINIMAX_M3_SP_QRS=0 (qrs_tab=None), and skips when not
    rank-ordered."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    sp_ag_qkv = pytest.importorskip("vllm_torchtpu.models.minimax_m3.sp_ag_qkv")
    attn_mod = pytest.importorskip("vllm_torchtpu.models.minimax_m3.attention")
    quant = pytest.importorskip("vllm_torchtpu.models.minimax_m3.quant")
    import types

    import numpy as np
    import torch

    class _Dev:
        def __init__(self, i):
            self.id = i

    class _Mesh:
        devices = np.array([_Dev(i) for i in range(8)], dtype=object)

    class _FakeAttn(attn_mod.MiniMaxM3SparseAttention):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.num_heads = 4
            self.num_kv_heads = 1
            self.head_dim = 128
            self.q_size = 512
            self.q_norm = types.SimpleNamespace(variance_epsilon=1e-6)
            self.qkv_proj = types.SimpleNamespace(
                quant_method=quant.MiniMaxM3Mxfp8LinearMethod(True),
                weight=torch.empty((6144, 1024), dtype=torch.float8_e4m3fn),
            )

    model = torch.nn.Sequential(_FakeAttn())
    fake_tp = types.SimpleNamespace(
        ranks=list(range(8)), world_size=8, cpu_group=object()
    )
    monkeypatch.setattr(sp_ag_qkv, "get_tp_group", lambda: fake_tp)
    monkeypatch.setattr(sp_ag_qkv, "_OPS", {})
    monkeypatch.setattr(sp_ag_qkv, "_NORM_OPS", {})
    monkeypatch.setattr(sp_ag_qkv.sp_o_proj, "local_weight", lambda lin: lin.weight)
    monkeypatch.setenv("TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS", "3072")
    monkeypatch.setenv("TPU_MINIMAX_M3_SP_E4M3_QKV", "1")
    monkeypatch.setenv("TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER", "1")

    built_tabs = []
    monkeypatch.setattr(
        sp_ag_qkv,
        "_make_op",
        lambda mesh, widths, tab, norm=None: built_tabs.append((widths, tab))
        or object(),
    )
    monkeypatch.setattr(sp_ag_qkv, "_selftest", lambda *a, **kw: 0.0)
    monkeypatch.setattr(sp_ag_qkv, "_selftest_kv_norm", lambda *a, **kw: True)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda dst, obj, group=None: dst.__setitem__(slice(None), [obj] * len(dst)),
    )

    mesh = _Mesh()
    # qrs_tab is None (SP_QRS=0) but rank_ordered=True on 8 ranks -> arms!
    armed = par._Armed(
        ranks=tuple(range(8)),
        op=None,
        rank=torch.zeros((1, 1), dtype=torch.int32),
        rank_ordered=True,
        qrs_tab=None,
        mesh=mesh,
    )
    monkeypatch.setattr(par, "armed_for", lambda ranks: armed)
    assert sp_ag_qkv.arm(model) == 1
    assert len(built_tabs) == 3
    assert all(tab.shape == (6, 8) for _, tab in built_tabs)

    # Not rank-ordered -> refuses to arm.
    monkeypatch.setattr(sp_ag_qkv, "_OPS", {})
    monkeypatch.setattr(sp_ag_qkv, "_NORM_OPS", {})
    armed_unordered = par._Armed(
        ranks=tuple(range(8)),
        op=None,
        rank=torch.zeros((1, 1), dtype=torch.int32),
        rank_ordered=False,
        qrs_tab=None,
        mesh=mesh,
    )
    monkeypatch.setattr(par, "armed_for", lambda ranks: armed_unordered)
    assert sp_ag_qkv.arm(model) == 0
