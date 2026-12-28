# SPDX-License-Identifier: Apache-2.0
"""`mkb.dcp4_stage` (the DCP-4 decode gathers, attention and merge in one
Pallas call) on a 4-rank mesh of 8 CPU devices (a subprocess: the device count
is fixed at JAX start-up; worker `mkb_dcp4_spmd.py`), under the served c48 /
c56 decode options (pair + rows, one call, work list kernel): the partials bit
for bit against the served program, `attend_merged` against the all-to-all
merge, and TPU_MINIMAX_M3_DCP4_STAGE_MAX_TOKENS routing `attend_and_merge`."""

import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mkb_dcp4_spmd.py")
_ENV = {
    "TPU_MINIMAX_M3_MSA_DECODE_OPT": "pair+rows",
    "TPU_MINIMAX_M3_MSA_DECODE_ONE_CALL": "1",
    "TPU_MINIMAX_M3_MSA_DECODE_WORK_LIST_KERNEL": "1",
}


def _run(*argv, timeout=3000, worker=_WORKER, env=None):
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_force_host_platform_device_count=8",
        PYTHONPATH=f"{ROOT}:{ROOT}/src",
        **_ENV,
        **(env or {}),
    )
    res = subprocess.run(
        [sys.executable, worker, *argv],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert res.returncode == 0 and "OK" in res.stdout, res.stderr[-4000:]
    return res.stdout


def _ctx(n):
    return ",".join(str(700 + (i * 2731) % 5600) for i in range(n))


def test_partials_and_merge_t32():
    _run("5000,3000,700,4000", "0", "empty,control,mutate,merge")


def test_route_t32():
    out = _run("5000,3000,700,4000", "0", "route")
    assert "DCP4_STAGE_MAX_TOKENS@T32" in out


@pytest.mark.parametrize("reqs,pad", [(4, 0), (22, 16)])
def test_route_xla_q(reqs, pad):
    """TPU_MINIMAX_M3_DCP4_STAGE_XLA_Q_MIN_TOKENS: the stage on query heads XLA
    gathered ahead of it (T32, and T192 with padding rows), bitwise to the
    flag-off path."""
    ctx = "5000,3000,700,4000" if reqs == 4 else _ctx(reqs)
    out = _run(ctx, str(pad), "route_xq", timeout=6000)
    assert "+xla_q" in out and "OK route_xq" in out


@pytest.mark.parametrize("reqs,pad", [(11, 8), (16, 0), (22, 16), (32, 0), (34, 16)])
def test_served_buckets(reqs, pad):
    """T96 / 128 / 192 / 256 / 288 (padding rows at 96, 192, 288)."""
    _run(_ctx(reqs), str(pad), "empty,control,mutate,merge", timeout=6000)


_LANES_WORKER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "mkb_dcp4_lanes_spmd.py"
)


@pytest.mark.parametrize("reqs,pad", [(4, 0), (11, 8)])
def test_lane_parts(reqs, pad):
    """``lanes=2``: each rank's split-scoring parts of both lanes' heads,
    exchanged over the lanes in the call, against ``lanes=1`` on each lane's
    merged lists (T32, and T96 with padding rows), bitwise; routed through
    `attend_and_merge` (TPU_MINIMAX_M3_DCP4_STAGE_MAX_TOKENS)."""
    ctx = "5000,3000,700,4000" if reqs == 4 else _ctx(reqs)
    out = _run(
        ctx,
        str(pad),
        "control,route",
        timeout=6000,
        worker=_LANES_WORKER,
        env={"TPU_MINIMAX_M3_DCP4_STAGE_MAX_TOKENS": "512"},
    )
    assert "OK lanes" in out


def test_eligible_whole_sublane_steps(monkeypatch):
    """c48's decode buckets (8 query heads a rank, 2 KV heads a DCP group):
    every bucket takes the stage except T48, whose grid steps of 3 tiles
    (24 rows) the stage cannot send (it hung on tpu7x)."""
    for k, v in _ENV.items():
        monkeypatch.setenv(k, v)
    from vllm_torchtpu.kernels.experimental.mkb import dcp4_stage

    def takes(t):
        return dcp4_stage.eligible(
            t, 512, dcp=4, scale_cache=object(), num_kv=2, num_heads=8
        )

    assert dcp4_stage.step_rows(48, 2, 8) == 24
    assert not takes(48)
    for t in (16, 32, 64, 96, 128, 192, 256, 288, 384, 448, 480, 512):
        assert takes(t), t
