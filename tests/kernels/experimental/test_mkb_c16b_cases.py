# SPDX-License-Identifier: Apache-2.0
"""c16b served EP MoE microbench case (mkb/tools/c16b_cases.py): the case builds at the served c16 geometry with the
served per-bucket forms, and a reduced-geometry CPU interpret run gives finite outputs, identical on all ranks.
Run in its own process: c16b_cases forces the c16 env at import (never together with test_mkb_c32b_cases.py)."""

import jax
import numpy as np
import pytest

from vllm_torchtpu.kernels.experimental.mkb.tools import c16b_cases as cc
from vllm_torchtpu.kernels.experimental.mkb.tools import cases


@pytest.mark.parametrize("t", cc.TOKENS)
def test_case_builds_served_geometry(t):
    case = cc.served_ep_c16(t, cases.served())
    assert case.name == "served_ep_c16"
    shp = {o.name: (o.shape, np.dtype(o.dtype).name, o.sharded) for o in case.operands}
    assert shp["xa"] == ((t, 6144), "bfloat16", True)
    assert shp["residual"] == ((t, 6144), "bfloat16", True)
    assert shp["gate_w_00"] == ((128, 6144), "float32", False)
    assert shp["bias_00"] == ((128,), "float32", False)
    assert shp["sh_w1_00"][:2] == ((6144, 768), "float8_e4m3fn")
    assert shp["sh_s1_00"][:2] == ((768,), "float32")
    assert shp["sh_w2_00"][:2] == ((384, 6144), "float8_e4m3fn")
    assert shp["ep_w13_00"][:2] == ((18, 6144, 6144), "float4_e2m1fn")
    assert shp["ep_w2_00"][:2] == ((18, 3072, 6144), "float4_e2m1fn")
    assert shp["ep_s13_00"][:2] == ((18, 48, 1, 6144), "float32")
    assert shp["ep_s2_00"][:2] == ((18, 24, 1, 6144), "float32")
    assert shp["ep_rx_moves_00"][0] == (32,)
    assert case.outputs == ("moe_out", "residual")
    assert case.carry == {"moe_out": "xa", "residual": "residual"}
    assert case.meta["ar"] == cc.EXPECTED_AR[t]
    assert case.meta["shared"] == cc.EXPECTED_SHARED
    mk = cc.mkb_ep_block_c16(t, cases.served())
    assert mk.name == "mkb_ep_block_c16" and [o.name for o in mk.operands] == [o.name for o in case.operands]
    assert cc.served_ep_c16_fused(t, cases.served()).name == "served_ep_c16_fused"


def test_c16_env_flags():
    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.adapter import moe_redundant
    assert moe_redundant.MOVES_REFINE == 0
    assert not envs.TPU_MOE_SKIP_PADDED_TOKENS
    assert envs.TPU_MOE_DENSE_FP4_MAX_TOKENS == 0
    assert envs.MOE_REQUANTIZE_SCALE_DTYPE == "float32"


def _run(case, t):
    from jax.sharding import Mesh
    from vllm_torchtpu.kernels.experimental.mkb.tools import harness
    mesh = Mesh(np.array(jax.devices()[:8]), ("x",))
    args = harness.Pool(mesh, 0).args(case)
    one, _, outs, _ = harness.programs(case, mesh, donate=False)
    res = dict(zip(outs, one(*args)))
    return (np.asarray(res["moe_out"], np.float32).reshape(8, t, -1),
            np.asarray(res["residual"], np.float32).reshape(8, t, -1))


@pytest.mark.parametrize("t", [8, 24])
def test_interpret_reduced_finite(t):
    """Reduced geometry (H 1024, F 512, 128 experts / 18 slots, shared slice 128)."""
    if len(jax.devices()) < 8:
        pytest.skip("needs 8 host devices (XLA_FLAGS=--xla_force_host_platform_device_count=8)")
    mo, r = _run(cc.served_ep_c16(t, cases.smoke(n=8, h=1024, is_=128)), t)
    assert mo.shape == (8, t, 1024) and np.isfinite(mo).all() and np.isfinite(r).all()
    assert np.abs(mo).max() > 0
    assert all(np.array_equal(mo[0], mo[i]) for i in range(8))  # every rank holds the reduced sum


def _run_front(case, t):
    from jax.sharding import Mesh
    from vllm_torchtpu.kernels.experimental.mkb.tools import harness
    mesh = Mesh(np.array(jax.devices()[:8]), ("x",))
    args = harness.Pool(mesh, 0).args(case)
    one, _, outs, _ = harness.programs(case, mesh, donate=False)
    res = dict(zip(outs, one(*args)))
    return np.asarray(res["qkv"], np.float32), np.asarray(res["residual"], np.float32)


def test_front_arms_interpret_reduced():
    """qkvn x hier trade arms: Kernel A qkvn (flat) vs ep_moe + XLA front give the same residual and a close qkv;
    the served block + front runs."""
    if len(jax.devices()) < 8:
        pytest.skip("needs 8 host devices (XLA_FLAGS=--xla_force_host_platform_device_count=8)")
    cfg = cases.smoke(n=8, h=1024, is_=128)
    q_k, r_k = _run_front(cc.mkb_ep_c16_flat_qkvn(8, cfg), 8)
    q_x, r_x = _run_front(cc.mkb_ep_c16_hier_front(8, cfg), 8)
    q_s, r_s = _run_front(cc.served_ep_c16_front(8, cfg), 8)
    assert np.array_equal(r_k, r_x)
    assert np.isfinite(q_k).all() and np.isfinite(q_s).all() and np.abs(q_k).max() > 0
    rel = np.abs(q_k - q_x).max() / np.abs(q_x).max()
    assert rel < 1e-2, rel  # measured 3.4e-3..6.8e-3 max (bf16 rounding: qkvn rsqrt after the contraction)
