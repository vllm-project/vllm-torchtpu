# SPDX-License-Identifier: Apache-2.0
"""The served 4-bit DCP-4 MSA op set (c48 / c56: 2 KV heads a DCP group, 2
replicas a head) on layer-stacked caches (TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK)
bit for bit against the per-layer op set, under the served c48 / c56
attention env, on a 4-rank DCP mesh of 8 CPU devices (Pallas interpret mode;
one subprocess per case, worker `kv_stack_dcp4_spmd.py`):

- decode T96 / T192 (12 / 24 requests of 8 verify rows): the score op (write
  + packed candidates, candidate slots) and the head-parallel op's
  DCP-attention step; c48 T96 takes the DCP4_STAGE_MAX_TOKENS stage (checked:
  called with the layer stacked, without it per layer), T192 and c56 the
  `_dcp_attend` path;
- a head-parallel step (decode rows + a 120-token chunk, T144): the K29
  "kvhm" head-major write op and the indexed op (the indexer under the page
  exchange, prefill rounds on the exchanged pages, the decode rows' merge);
- shared scale pages (2 layers a page): odd layers at row0 4, even at 0;
- writes: the layer's stack rows equal the per-layer caches, the other rows
  are untouched; a wrong layer differs (negative control).

Interpret mode runs the page exchange synchronously (no SparseCore /
asynchronous exchange: their stacked forms are in
test_msa_dcp_heads_stacked.py)."""

import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kv_stack_dcp4_spmd.py")


def _ctx(n):
    return ",".join(str(700 + (i * 2731) % 5600) for i in range(n))


def _run(profile, mode, q_lens, ctx, layer, timeout=5400):
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT}/src")
    res = subprocess.run(
        [sys.executable, _WORKER, profile, mode, q_lens, ctx, str(layer)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout,
    )  # fmt: skip
    assert res.returncode == 0 and "OK" in res.stdout, res.stdout[-3000:] + res.stderr[-5000:]
    return res.stdout


@pytest.mark.parametrize(
    "profile,reqs,layer",
    [("c48", 12, 1), ("c48", 24, 2), ("c56", 12, 3)],
    ids=["c48_t96_stage_l1", "c48_t192_l2", "c56_t96_l3"],
)
def test_decode_stacked(profile, reqs, layer):
    out = _run(profile, "decode", ",".join(["8"] * reqs), _ctx(reqs), layer)
    stage = profile == "c48" and reqs * 8 <= 96
    assert ("stage [False] [True]" in out) == stage, out


@pytest.mark.parametrize("profile,layer", [("c48", 3), ("c56", 0)])
def test_head_parallel_stacked(profile, layer):
    _run(profile, "hp", "8,8,8,120", "900,3000,40,200", layer)
