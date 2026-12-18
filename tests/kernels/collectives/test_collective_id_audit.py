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
"""CPU tests of the static collective_id audit (no TPU)."""

import os
import textwrap

import vllm_torchtpu
from vllm_torchtpu.kernels.collectives import collective_id_audit as audit

ROOT = os.path.dirname(vllm_torchtpu.__file__)

_TP_WIDE = """
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

COLLECTIVE_ID = 0

def _call(n):
    def kernel(x_ref, o_ref):
        barrier = pltpu.get_barrier_semaphore()
        for d in range(n):
            pl.semaphore_signal(barrier, inc=1, device_id=(d,),
                                device_id_type=pl.DeviceIdType.MESH)
        pl.semaphore_wait(barrier, n)
    return pl.pallas_call(
        kernel, compiler_params=pltpu.CompilerParams(collective_id=COLLECTIVE_ID))
"""

_SUBGROUP = """
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from pkg import tpwide

_ID = {cid}

def _call(axis, n):
    def kernel(x_ref, o_ref):
        barrier = pltpu.get_barrier_semaphore()
        for d in range(n):
            pl.semaphore_signal(barrier, inc=1, device_id={{axis: d}},
                                device_id_type=pl.DeviceIdType.MESH)
        pl.semaphore_wait(barrier, n)
    return pl.pallas_call(
        kernel, compiler_params=pltpu.CompilerParams(collective_id=_ID))

def _dyn(collective_id):
    return pltpu.CompilerParams(collective_id=collective_id)
"""


def _make_pkg(tmp_path, cid: str):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "tpwide.py").write_text(textwrap.dedent(_TP_WIDE))
    (pkg / "sub.py").write_text(textwrap.dedent(_SUBGROUP.format(cid=cid)))
    index = audit.Index(str(pkg), package="pkg")
    sites = audit.scan(index)
    inferred = audit.infer_scopes(index)
    return sites, inferred


def test_synthetic_subgroup_on_tp_wide_id_fails(tmp_path):
    # The subgroup kernel's id is a cross-module alias of the TP-wide id 0.
    sites, inferred = _make_pkg(tmp_path, "tpwide.COLLECTIVE_ID")
    assert inferred == {"tpwide": "all", "sub": "subgroup:axis"}
    values = {(s.family, s.expr): s.value for s in sites}
    assert values[("sub", "_ID")] == 0
    assert values[("sub", "collective_id")] == audit.DYNAMIC
    assert values[("tpwide", "COLLECTIVE_ID")] == 0
    clashes, unresolved = audit.find_clashes(sites, inferred)
    assert clashes == [audit.Clash(0, "sub", ("tpwide",))]
    assert [s.family for s in unresolved] == ["sub"]  # the dynamic id


def test_synthetic_own_id_passes(tmp_path):
    sites, inferred = _make_pkg(tmp_path, "tpwide.COLLECTIVE_ID + 9")
    assert {(s.family, s.value) for s in sites if s.value != audit.DYNAMIC} == {
        ("sub", 9), ("tpwide", 0)}
    clashes, _ = audit.find_clashes(sites, inferred)
    assert clashes == []


def test_current_tree_state():
    sites, inferred, clashes, unresolved = audit.audit(ROOT)
    by_id = {}
    for s in sites:
        if s.family not in audit.NOT_CORESIDENT:
            by_id.setdefault(s.value, set()).add(s.family)
    # The MKB DCP-4 stage owns id 11, axis_all_gather id 13, rows_all_to_all id 7.
    assert by_id[11] == {"kernels.experimental.mkb.dcp4_stage"}
    assert by_id[13] == {"kernels.collectives.axis_all_gather"}
    assert by_id[7] == {"kernels.collectives.rows_all_to_all"}
    assert by_id[5] == {"kernels.collectives.tp_all_reduce:group_exchange"}
    assert by_id[3] == {"kernels.collectives.qar_all_reduce",
                        "kernels.collectives.qar_reduce_scatter"}
    # Megakernel pool calls use no barrier.
    assert by_id[None] == {"megakernel.pool.gather", "megakernel.pool.scatter"}
    # Aliases resolve.
    expr_value = {(s.module, s.expr): s.value for s in sites}
    assert expr_value[("kernels.collectives.residual_ar", "ar.COLLECTIVE_ID")] == 0
    assert expr_value[("models.minimax_m3.kernels.msa_dcp_fused4", "_COLLECTIVE_ID")] == 0
    assert expr_value[("kernels.collectives.qar_reduce_scatter", "COLLECTIVE_ID")] == 3
    # kimi_k3 takes its ids through arguments.
    assert {s.value for s in sites if s.module == "kernels.kimi_k3.collectives"} == {
        audit.DYNAMIC}
    assert unresolved == []
    # The per-subgroup id-0 kernels are reported, not passed.
    assert {(c.cid, c.subgroup_family) for c in clashes} == audit.KNOWN_CLASHES
    for c in clashes:
        assert "kernels.collectives.tp_all_reduce" in c.others
    assert audit.main(["--root", ROOT]) == 1
    assert audit.main(["--root", ROOT, "--allow-known"]) == 0


def test_unresolved_only_fails_unless_allowed(monkeypatch):
    # Only dynamic sites, no clash: default fails; --allow-unresolved and
    # --allow-known (which implies it) pass.
    fake = type("S", (), dict(family="x", path="x.py", line=1, expr="collective_id",
                              note="argument"))()
    monkeypatch.setattr(audit, "audit", lambda root: ([], {}, [], [fake]))
    monkeypatch.setattr(audit, "format_table", lambda sites, inferred: "")
    assert audit.main([]) == 1
    assert audit.main(["--allow-unresolved"]) == 0
    assert audit.main(["--allow-known"]) == 0
