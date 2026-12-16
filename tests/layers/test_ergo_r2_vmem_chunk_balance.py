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
"""Pure-CPU tests for opt-in ERGO_R2_VMEM_CHUNK_BALANCE=1 (default off)."""

from __future__ import annotations

import ast
import os
import pathlib

import numpy as np

_FUSED_MOE_GMM_PY = (
    pathlib.Path(__file__).resolve().parents[2]
    / "src"
    / "vllm_torchtpu"
    / "layers"
    / "core"
    / "fused_moe_gmm.py"
)


def _load_helpers():
    src = _FUSED_MOE_GMM_PY.read_text()
    tree = ast.parse(src)
    wanted = {
        "_env_ergo_ep_submesh_r2",
        "_ergo_r2_vmem_chunk_balance",
        "build_ergo_replica_shifts",
        "build_ergo_replica_owners",
    }
    nodes = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted
    ]
    assert {n.name for n in nodes} == wanted
    ns: dict[str, object] = {"os": os}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(_FUSED_MOE_GMM_PY), "exec"), ns)
    return ns, src


def _run_lpt_balancer(
    weights: np.ndarray, owners: list[tuple[int, ...]], ep_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Reference mirror of the SMEM 2-pass LPT + local-search balancer."""
    e_tot = len(weights)
    r_cnt = len(owners[0])
    loads = np.zeros(ep_size, dtype=np.int32)
    act_e: list[int] = []
    act_k: list[int] = []
    for cond_heavy in (True, False):
        for e in range(e_tot):
            w = int(weights[e])
            if (w > 1) if cond_heavy else (w == 1):
                best_k = 0
                best_r = owners[e][0]
                best_l = int(loads[best_r])
                for k in range(1, r_cnt):
                    rk = owners[e][k]
                    lk = int(loads[rk])
                    if lk < best_l:
                        best_k = k
                        best_r = rk
                        best_l = lk
                loads[best_r] += w
                act_e.append(e)
                act_k.append(best_k)
    for i in range(len(act_e)):
        e = act_e[i]
        w = int(weights[e])
        ck = act_k[i]
        cr = owners[e][ck]
        best_k = ck
        best_r = cr
        best_l = int(loads[cr]) - w
        for k in range(r_cnt):
            rk = owners[e][k]
            lk = int(loads[rk])
            if k != ck and lk < best_l:
                best_k = k
                best_r = rk
                best_l = lk
        if best_k != ck:
            loads[cr] -= w
            loads[best_r] += w
            act_k[i] = best_k
    assigned_rank = np.full(e_tot, -1, dtype=np.int32)
    for e, k in zip(act_e, act_k):
        assigned_rank[e] = owners[e][k]
    return loads, assigned_rank


def test_flag_default_off_and_kernel_wiring(monkeypatch):
    ns, src = _load_helpers()
    monkeypatch.delenv("ERGO_R2_VMEM_CHUNK_BALANCE", raising=False)
    assert ns["_ergo_r2_vmem_chunk_balance"]() is False
    monkeypatch.setenv("ERGO_R2_VMEM_CHUNK_BALANCE", "1")
    assert ns["_ergo_r2_vmem_chunk_balance"]() is True
    assert src.count("def _assign_if(cond_heavy: bool):") == 3
    assert "global_active = (global_cnt + m_tile - 1) // m_tile" in src


def test_chunk_weighted_balancer_reduces_makespan_and_partitions_exactly():
    """Verify every active expert maps to exactly one replica rank and chunk-
    weighted LPT strictly reduces max-rank chunk makespan at T=432/576."""
    ns, _ = _load_helpers()
    ep_size = 16
    e_tot = 256
    r_cnt = 2
    m_tile = 64
    owners = ns["build_ergo_replica_owners"](e_tot, ep_size, r_cnt)

    rng = np.random.default_rng(42)
    counts = rng.integers(5, 25, size=e_tot, dtype=np.int32)
    hot_experts = [0, 1, 2, 3, 4, 5, 16, 17, 18, 19, 32, 33]
    for idx, e in enumerate(hot_experts):
        counts[e] = 135 if idx % 2 == 0 else 75  # 3 chunks or 2 chunks

    chunks = (counts + m_tile - 1) // m_tile
    unit_w = (counts > 0).astype(np.int32)

    _, assigned_unit = _run_lpt_balancer(unit_w, owners, ep_size)
    real_loads_old = np.zeros(ep_size, dtype=np.int32)
    for e in range(e_tot):
        assert assigned_unit[e] in owners[e]
        real_loads_old[assigned_unit[e]] += chunks[e]

    loads_new, assigned_new = _run_lpt_balancer(chunks, owners, ep_size)
    real_loads_new = np.zeros(ep_size, dtype=np.int32)
    for e in range(e_tot):
        assert assigned_new[e] in owners[e]
        real_loads_new[assigned_new[e]] += chunks[e]

    np.testing.assert_array_equal(loads_new, real_loads_new)
    assert int(real_loads_new.sum()) == int(chunks.sum())
    assert int(real_loads_new.max()) < int(real_loads_old.max())
