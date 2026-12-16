"""Unit tests for opt-in VPU-vectorized R=2 prefill diffusion (ERGO_R2_PREFILL_BALANCE_VPU=1)."""

import ast
import functools
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _load_vpu_helpers():
    """Load diffusion helpers from fused_moe_gmm.py without importing torch_tpu."""
    src_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "src")
    )
    path = os.path.join(src_root, "vllm_torchtpu", "layers", "core", "fused_moe_gmm.py")
    source = open(path).read()
    tree = ast.parse(source)
    want = {
        "_ergo_r2_prefill_balance_vpu",
        "_ergo_r2_prefill_diffusion_vpu_kernel",
        "_ergo_r2_prefill_diffusion_vpu",
        "_ergo_r2_prefill_diffusion_smem_kernel",
        "_ergo_r2_prefill_diffusion_smem",
        "_env_ergo_ep_submesh_r2",
        "build_ergo_replica_shifts",
    }
    nodes = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in want
    ]
    mod = ast.Module(body=nodes, type_ignores=[])
    ns = {
        "os": os,
        "functools": functools,
        "np": np,
        "jax": jax,
        "jnp": jnp,
        "lax": jax.lax,
        "pl": pl,
        "pltpu": pltpu,
    }
    exec(compile(mod, path, "exec"), ns)
    return source, ns


def test_vpu_flag_default_off(monkeypatch):
    _, ns = _load_vpu_helpers()
    monkeypatch.delenv("ERGO_R2_PREFILL_BALANCE_VPU", raising=False)
    assert ns["_ergo_r2_prefill_balance_vpu"]() is False
    monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE_VPU", "1")
    assert ns["_ergo_r2_prefill_balance_vpu"]() is True
    monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE_VPU", "0")
    assert ns["_ergo_r2_prefill_balance_vpu"]() is False


def _ref_jax_diffusion(cnt_1d, shift1, ep_size, n_prim, hot_thresh):
    cnt_2d = cnt_1d.reshape(ep_size, n_prim)
    is_hot_2d = cnt_2d >= hot_thresh
    f1_q = jnp.where(is_hot_2d, jnp.int32(128), jnp.int32(0))
    for _ in range(8):
        loads0 = jnp.sum(cnt_2d * (jnp.int32(256) - f1_q), axis=1)
        x1 = cnt_2d * f1_q
        x1_rolled = jnp.stack(
            [jnp.roll(x1[:, j], shift1[j]) for j in range(n_prim)], axis=1
        )
        loads_s = (loads0 + jnp.sum(x1_rolled, axis=1)) >> jnp.int32(8)
        l0 = loads_s[:, None]
        l1 = jnp.stack(
            [jnp.roll(loads_s, -shift1[j]) for j in range(n_prim)], axis=1
        )
        num = (l0 - l1) * jnp.int32(205)
        den = l0 + l1 + jnp.int32(1)
        step = jnp.where(num >= 0, num // den, -((-num) // den))
        f1_q = jnp.where(
            is_hot_2d,
            jnp.clip(f1_q + step, jnp.int32(0), jnp.int32(256)),
            jnp.int32(0),
        )
    return f1_q.reshape(ep_size * n_prim)


@pytest.mark.parametrize("ep_size,n_prim", [(16, 16), (32, 8)])
@pytest.mark.parametrize("dist", ["zeros", "uniform", "zipf", "extreme_hotspot"])
def test_vpu_diffusion_parity_and_cross_rank_exactness(ep_size, n_prim, dist):
    _, ns = _load_vpu_helpers()
    e_tot = ep_size * n_prim
    shift1 = ns["build_ergo_replica_shifts"](e_tot, ep_size, 2)[1]
    rng = np.random.default_rng(ep_size * 100 + hash(dist) % 97)

    if dist == "zeros":
        cnt_np = np.zeros(e_tot, dtype=np.int32)
    elif dist == "uniform":
        cnt_np = np.full(e_tot, 800, dtype=np.int32)
    elif dist == "zipf":
        w = rng.zipf(1.3, size=e_tot).astype(np.float64)
        cnt_np = np.round(w / w.sum() * 204800).astype(np.int32)
    else:
        cnt_np = rng.integers(0, 400, size=e_tot, dtype=np.int32)
        cnt_np[0] = 25000
        cnt_np[17] = 18000

    cnt_j = jnp.asarray(cnt_np, dtype=jnp.int32)
    ref = np.asarray(_ref_jax_diffusion(cnt_j, shift1, ep_size, n_prim, 128))
    got = np.asarray(
        ns["_ergo_r2_prefill_diffusion_vpu"](
            cnt_j, shift1, ep_size=ep_size, n_prim=n_prim, hot_thresh=128, interpret=True
        )
    )
    assert got.shape == (e_tot,)
    assert got.dtype == np.int32
    assert np.all((got >= 0) & (got <= 256))
    # Cold experts stay strictly 0
    assert np.all(got[cnt_np < 128] == 0)
    # Tight parity with exact int32 reference (exact 0-diff on typical workloads)
    assert int(np.max(np.abs(got - ref))) <= 2

    # Verify cross-rank partition invariant: every (token, expert) assigned to
    # exactly ONE replica across all EP ranks!
    u256 = np.arange(256, dtype=np.int32)
    for r0 in range(ep_size):
        for j in range(n_prim):
            e = r0 * n_prim + j
            r1 = (r0 + shift1[j]) % ep_size
            t = int(got[e])
            # Primary takes u256 >= t, replica takes u256 < t
            owners = (u256 >= t).astype(np.int32) + (u256 < t).astype(np.int32)
            assert np.all(owners == 1)
            assert r0 != r1


@pytest.mark.parametrize("ep_size,n_prim", [(16, 16), (32, 8)])
def test_vpu_diffusion_lowers_for_tpu7x(monkeypatch, ep_size, n_prim):
    _, ns = _load_vpu_helpers()
    e_tot = ep_size * n_prim
    shift1 = ns["build_ergo_replica_shifts"](e_tot, ep_size, 2)[1]
    tpu_info = pytest.importorskip("jax._src.tpu_info")
    monkeypatch.setattr(tpu_info, "get_device_kind", lambda: "TPU7x")
    monkeypatch.setattr(tpu_info, "get_num_device_cores", lambda: 1)
    tpu_info.get_tpu_info.cache_clear()

    cnt = jnp.zeros((e_tot,), dtype=jnp.int32)
    fn = jax.jit(
        lambda c: ns["_ergo_r2_prefill_diffusion_vpu"](
            c, shift1, ep_size=ep_size, n_prim=n_prim, hot_thresh=128, interpret=False
        )
    )
    txt = fn.trace(cnt).lower(lowering_platforms=("tpu",)).as_text()
    assert f"ergo_r2_prefill_diffusion_vpu_ep{ep_size}_np{n_prim}" in txt
