# SPDX-License-Identifier: Apache-2.0
"""c32b served EP MoE microbench case (mkb/tools/c32b_cases.py): the case builds at the served c32 geometry with the
served per-bucket forms, and a reduced-geometry CPU interpret run gives finite outputs, identical on all ranks."""

import jax
import numpy as np
import pytest

from vllm_torchtpu.kernels.experimental.mkb.tools import c32b_cases as cc
from vllm_torchtpu.kernels.experimental.mkb.tools import cases


@pytest.mark.parametrize("t", [32, 48, 64, 96])
def test_case_builds_served_geometry(t):
    case = cc.served_ep_c32(t, cases.served())
    shp = {o.name: (o.shape, np.dtype(o.dtype).name, o.sharded) for o in case.operands}
    assert shp["xa"] == ((t, 6144), "bfloat16", True)
    assert shp["residual"] == ((t, 6144), "bfloat16", True)  # sharded: the chain carries outputs as P("x")
    assert shp["gate_w_00"] == ((128, 6144), "float32", False)
    assert shp["bias_00"] == ((128,), "float32", False)
    assert shp["sh_w1_00"][:2] == ((6144, 768), "float8_e4m3fn")
    assert shp["sh_w2_00"][:2] == ((384, 6144), "float8_e4m3fn")
    assert shp["ep_w13_00"][:2] == ((18, 6144, 6144), "float4_e2m1fn")
    assert shp["ep_w2_00"][:2] == ((18, 3072, 6144), "float4_e2m1fn")
    assert shp["ep_s13_00"][:2] == ((18, 48, 1, 3072), "int32")
    assert shp["ep_s2_00"][:2] == ((18, 24, 1, 3072), "int32")
    assert shp["ep_rx_moves_00"][0] == (32,)
    assert case.outputs == ("moe_out", "residual")
    assert case.carry == {"moe_out": "xa", "residual": "residual"}
    # the served forms of this bucket (served_ep_moe_map_c32.md)
    assert case.meta["ar"] == cc.EXPECTED_AR[t]
    gu, dn = case.meta["shared"]
    assert gu == "split_vmem"
    assert dn == ("split_bf16" if t == 32 else "split_vmem")


def test_moves_table():
    g = cc.Geom()
    mv = cc.moves(g).reshape(-1, 2)
    assert mv.shape == (16, 2)
    assert set(mv[:, 1] % 18) == {16, 17}           # physical: the two redundant slots of each rank
    assert all(lg // 16 != ph // 18 for lg, ph in mv)  # each copy sits off its home rank


def test_interpret_reduced_finite():
    """Reduced geometry (H 1024, F 512, 128 experts / 18 slots, shared slice 128), T32 with 3 padded rows."""
    from jax.sharding import Mesh
    from vllm_torchtpu.kernels.experimental.mkb.tools import harness
    if len(jax.devices()) < 8:
        pytest.skip("needs 8 host devices (XLA_FLAGS=--xla_force_host_platform_device_count=8)")
    t, valid = 32, 29
    cfg = cases.smoke(n=8, h=1024, is_=128)
    case = cc.served_ep_c32(t, cfg, valid=valid)
    mesh = Mesh(np.array(jax.devices()[:8]), ("x",))
    args = harness.Pool(mesh, 0).args(case)
    one, _, outs, _ = harness.programs(case, mesh, donate=False)
    res = dict(zip(outs, one(*args)))
    mo = np.asarray(res["moe_out"], np.float32).reshape(8, t, -1)
    r = np.asarray(res["residual"], np.float32).reshape(8, t, -1)
    assert mo.shape == (8, t, 1024) and np.isfinite(mo).all() and np.isfinite(r).all()
    assert np.abs(mo).max() > 0
    assert all(np.array_equal(mo[0], mo[i]) for i in range(8))  # every rank holds the reduced sum
