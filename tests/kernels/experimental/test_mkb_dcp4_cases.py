# SPDX-License-Identifier: Apache-2.0
"""The MKB DCP-4 decode attention bench cases (mkb/tools/cases_dcp4.py) at smoke size: one DCP group of 4 CPU
devices (of 8), Pallas interpret mode, the served c48 env (served_env.C48). Each arm builds, runs one call and one
chained call; the trace-time body record says what its chain ran (pair loop or not, merge, fused4 engaged); the
fused4 arms match their all-to-all-merge references bit for bit, the served bf16 reduce-scatter merge differs from
them in the last bits only; the early q gather is bitwise to the served chain. Plus the eligibility fix
(msa_dcp_fused4.eligible read a constant msa_dcp no longer has once pair is off)."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mkb_dcp4_worker.py")


def _run(t, arms, pairs=(), sets=(), timeout=10800):
    env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=8",
               PYTHONPATH=f"{ROOT}/src")
    res = subprocess.run([sys.executable, _WORKER, str(t), ",".join(arms), ",".join(":".join(p) for p in pairs),
                          *sets], cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    line = [x for x in res.stdout.splitlines() if x.startswith("RESULT ")]
    assert res.returncode == 0 and line, (res.stdout[-3000:], res.stderr[-6000:])
    return json.loads(line[-1][len("RESULT "):])


def _body(r, arm):
    return r["arms"][arm]["body"]


def _check_arms(r):
    for arm, rec in r["arms"].items():
        assert rec["finite"] and rec["o_absmax"] > 0, (arm, rec)
        assert rec["chain_ok"], arm


def _bitwise(r, a, b):
    nd = r["pairs"][f"{a}:{b}"]["ndiff"]
    assert all(v == 0 for v in nd.values()), (a, b, r["pairs"][f"{a}:{b}"])


def _close(r, a, b, maxabs=0.05):
    p = r["pairs"][f"{a}:{b}"]
    for k, det in p["detail"].items():
        assert det.get("maxabs", 0.0) < maxabs, (a, b, k, det)


def test_core_fused4_vs_served_merge_t16():
    """Step 4 alone: served (pair + rows, bf16 RS merge), pair off with the a2a merge, fused4."""
    arms = ("served_core", "served_core_nopair", "served_core_nopair_a2a", "fused4")
    r = _run(16, arms, [("served_core_nopair_a2a", "fused4"), ("served_core_nopair", "fused4"),
                        ("served_core", "served_core_nopair")])
    _check_arms(r)
    b = _body(r, "served_core")
    assert b["pair"] and b["pair_rows"] and b["pair_loop_traced"] and not b["fused4_engaged"], b
    assert b["merge"] == "rs" and not b["calls"].get("weight_partials"), b  # K25 kernel from 64 rows
    b = _body(r, "served_core_nopair")
    assert not b["pair"] and not b["pair_loop_traced"] and not b["fused4_engaged"], b
    b = _body(r, "served_core_nopair_a2a")
    assert b["merge"] == "a2a" and b["calls"].get("_merge_partials_a2a"), b
    b = _body(r, "fused4")
    assert b["fused4_engaged"] and b["fused4_eligible"] is True and not b["calls"].get("_dcp_attend"), b
    _bitwise(r, "served_core_nopair_a2a", "fused4")
    _close(r, "served_core_nopair", "fused4")  # bf16 RS merge vs f32 a2a merge: last bits
    _bitwise(r, "served_core", "served_core_nopair")  # the pair loop computes the same tiles


# about 1.5 h in interpret mode (25 GB RSS): nightly only
@pytest.mark.nightly
def test_chain_arms_t16():
    """The full served chain (norm/rope, K/V gather, write + indexer, attention + merge) and its variants."""
    arms = ("served_heads", "served_heads_nopair", "served_heads_nopair_a2a", "served_heads_earlyq", "fused4_idx")
    r = _run(16, arms, [("served_heads_nopair_a2a", "fused4_idx"), ("served_heads_nopair", "fused4_idx"),
                        ("served_heads", "served_heads_nopair"), ("served_heads", "served_heads_earlyq")])
    _check_arms(r)
    b = _body(r, "served_heads")
    assert b["pair"] and b["pair_loop_traced"] and b["merge"] == "rs", b
    assert b["calls"]["_dcp_attend"] == 2 and not b["calls"].get("dcp_attend_q_gathered"), b  # 2 layers
    b = _body(r, "served_heads_earlyq")
    assert b["calls"].get("dcp_attend_q_gathered") == 2, b
    b = _body(r, "fused4_idx")
    assert b["fused4_engaged"] and b["calls"]["fused_attend_and_merge"] == 2, b
    _bitwise(r, "served_heads_nopair_a2a", "fused4_idx")  # o and both layers' caches
    _close(r, "served_heads_nopair", "fused4_idx")
    _bitwise(r, "served_heads", "served_heads_earlyq")
    _bitwise(r, "served_heads", "served_heads_nopair")


# about 1.5 h in interpret mode (25 GB RSS): nightly only
@pytest.mark.nightly
def test_local_collective_arms_t16():
    """Exposed-comm variants: each collective replaced by a local stand-in is found and replaced (once per layer;
    the RS merge = LSE all-gather + reduce-scatter), the rest of the chain runs as served."""
    arms = ("served_heads_local_agq", "served_heads_local_agcand", "served_heads_local_rs",
            "served_heads_local_agkv", "served_heads_local_all", "served_heads_nopair_a2a_local_a2a",
            "served_heads_nopair_a2a_local_all")
    r = _run(16, arms)
    _check_arms(r)
    want = {"served_heads_local_agq": {"agq": 2}, "served_heads_local_agcand": {"agcand": 2},
            "served_heads_local_rs": {"aglse": 2, "rs": 2}, "served_heads_local_agkv": {"agkv": 2},
            "served_heads_local_all": {"agq": 2, "agcand": 2, "aglse": 2, "rs": 2, "agkv": 2},
            "served_heads_nopair_a2a_local_a2a": {"a2a": 4},
            "served_heads_nopair_a2a_local_all": {"agq": 2, "agcand": 2, "a2a": 4, "agkv": 2}}
    for arm, used in want.items():
        assert _body(r, arm)["local"] == used, (arm, _body(r, arm))


def test_pieces_t16():
    """Every piece sub-chain builds, runs and chains."""
    from_mod = ("piece_norm_rope", "piece_gather_kv", "piece_score", "piece_indexer", "piece_rotate_q",
                "piece_ag_q", "piece_ag_cand", "piece_attend", "piece_attend_nopair", "piece_merge_rs",
                "piece_merge_a2a", "piece_ag_cand_attend", "piece_ag_cand_attend_nopair", "piece_indexer_agq",
                "piece_ag_lse", "piece_rs", "piece_a2a", "piece_merge_rs_local", "piece_merge_a2a_local")
    r = _run(16, from_mod, [("piece_attend", "piece_attend_nopair"), ("piece_indexer", "piece_indexer_agq")],
             sets=("layers=1",))
    _check_arms(r)
    assert _body(r, "piece_attend")["pair_loop_traced"] and not _body(r, "piece_attend_nopair")["pair_loop_traced"]
    _bitwise(r, "piece_attend", "piece_attend_nopair")
    _bitwise(r, "piece_indexer", "piece_indexer_agq")  # same candidates


def test_core_fused4_wide_t136():
    """A step past 128 rows (wide decode groups, the transposed candidate merge): fused4 engages with pair off
    and stays bitwise to the a2a merge (the eligibility fix)."""
    r = _run(136, ("served_core_nopair_a2a", "fused4"), [("served_core_nopair_a2a", "fused4")],
             sets=("max_seqs=17", "ctx=1500:3000"))
    _check_arms(r)
    assert _body(r, "fused4")["fused4_engaged"]
    _bitwise(r, "served_core_nopair_a2a", "fused4")


@pytest.mark.parametrize("t,sets", [(16, ()), (136, ("max_seqs=17", "ctx=1500:3000"))])
def test_mkb_stage_chain(t, sets):
    """mkb.dcp4_stage.attend_merged as the heads op (2 layers: scale rows 0 and 4): bitwise to the served chain
    with the a2a merge (o and both layers' caches; the RS merge's last-bit gap: mkb_dcp4_spmd.py)."""
    arms = ("served_heads_a2a", "mkb_idx")
    r = _run(t, arms, [("served_heads_a2a", "mkb_idx")], sets=sets, timeout=6000)
    _check_arms(r)
    assert _body(r, "served_heads_a2a")["merge"] == "a2a"
    assert not _body(r, "mkb_idx")["calls"].get("_dcp_attend"), _body(r, "mkb_idx")
    _bitwise(r, "served_heads_a2a", "mkb_idx")


def test_fused4_eligible_without_pair(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused4
    e = msa_dcp_fused4.eligible
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_DECODE_OPT", "")
    assert e(128, 256, dcp=4) and e(136, 256, dcp=4) and e(192, 256, dcp=4)
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_DECODE_OPT", "rows")  # no kernel change, but a non-empty decode_opt
    assert e(128, 256, dcp=4) and not e(136, 256, dcp=4)
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_DECODE_OPT", "pair+rows")  # served c48: never
    assert not e(96, 256, dcp=4) and not e(192, 256, dcp=4)


def test_step_meta_geometry():
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases_dcp4 as K
    cfg = C.Cfg(n=8, dcp_mesh=4, max_seqs=64, pages_per_seq=2048)
    (sl, bt, cu, dist), pages = K.step_meta(192, cfg, 0)
    assert sl.shape == (64,) and bt.shape == (64 * 2048,) and cu[24] == 192 and dist[2] == 24
    assert (sl[:24] >= 40008).all() and (sl[24:] == 0).all()
    assert pages == int(np.sum(-(-sl[:24] // 512))) + 2
