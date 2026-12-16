"""Unit tests for ERGO_SP_OVERLAP_SHARED_GATHER=pre_gmm (Barrier 1 only)."""

from __future__ import annotations

import os
import sys
import types

import jax
import jax.numpy as jnp
from jax._src.mesh import AbstractDevice
from jax.sharding import AbstractMesh, use_abstract_mesh
import numpy as np


def _import_fused_moe_gmm():
    for pkg in (
        "vllm_torchtpu",
        "vllm_torchtpu.layers",
        "vllm_torchtpu.layers.core",
        "vllm_torchtpu.kernels",
        "vllm_torchtpu.kernels.megablox",
    ):
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = [os.path.join("src", *pkg.split("."))]
            sys.modules[pkg] = m
    from vllm_torchtpu.layers.core import fused_moe_gmm as fm

    return fm


def test_post_gmm_barrier_env_parsing(monkeypatch):
    fm = _import_fused_moe_gmm()
    for val, expected in [
        ("0", True),
        ("1", True),
        ("true", True),
        ("pre_gmm", False),
        ("PRE_GMM", False),
        ("pre-gmm", False),
        ("b1", False),
        ("barrier1", False),
    ]:
        monkeypatch.setenv("ERGO_SP_OVERLAP_SHARED_GATHER", val)
        assert fm._ergo_sp_overlap_post_gmm_barrier() is expected


def test_fused_moe_overlap_jaxpr_pre_gmm_skips_barrier2(monkeypatch):
    """Verify pre_gmm emits Barrier 1 before gmm1 and returns overlap_out directly."""
    fm = _import_fused_moe_gmm()
    monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE", "1")
    monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE_SMEM", "1")
    monkeypatch.setenv("RAGGED_GATHER_REDUCE_VERSION", "v3")

    # Stub moe_gmm so we can inspect exact Barrier 1 vs Barrier 2 wiring fast on CPU
    # without full Mosaic codegen, AND verify real moe_gmm Barrier 2 guard directly.
    calls = []

    def fake_moe_gmm(x, *args, **kwargs):
        ov = kwargs.get("overlap_tensor", None)
        calls.append(ov is not None)
        out = jnp.zeros((kwargs["num_tokens"], x.shape[-1]), dtype=x.dtype)
        if ov is not None and fm._ergo_sp_overlap_post_gmm_barrier():
            out, ov = jax.lax.optimization_barrier((out, ov))
            return out, ov
        if ov is not None:
            return out, ov
        return out

    monkeypatch.setattr(fm, "moe_gmm", fake_moe_gmm)
    # Disable VMEM small-batch shortcut so we exercise the prefill GMM path.
    monkeypatch.setattr(fm, "_ERGO_SMALL_BATCH_VMEM_MOE", False)

    t, h, inter, e_local, topk = 64, 128, 128, 4, 2
    x = jnp.ones((t, h), dtype=jnp.bfloat16)
    w1 = jnp.ones((e_local, h, inter), dtype=jnp.bfloat16)
    w2 = jnp.ones((e_local, inter, h), dtype=jnp.bfloat16)
    tw = jnp.ones((t, topk), dtype=jnp.float32) * 0.5
    tids = jnp.zeros((t, topk), dtype=jnp.int32)
    estart = jnp.int32(0)
    norm_s = jnp.ones((e_local, h), dtype=jnp.bfloat16)
    overlap = jnp.arange(t * h, dtype=jnp.bfloat16).reshape(t, h)

    def _trace(mode: str):
        monkeypatch.setenv("ERGO_SP_OVERLAP_SHARED_GATHER", mode)
        fn = lambda x_, ov_: fm._fused_moe_func_impl(
            x_,
            w1,
            w2,
            None,
            None,
            None,
            None,
            tw,
            tids,
            experts_start=estart,
            row_info=None,
            expert_output_norm_scale=norm_s,
            overlap_tensor=ov_,
            topk=topk,
            activation="relu2_no_mul",
            use_ep=False,
            use_sparse_core=False,
            onehot_moe_permute_threshold=512,
            rhs_quant_dtype=None,
            skip_padded_tokens=False,
            topk_weights_float32=True,
            return_rows=False,
            expert_output_norm_eps=1e-6,
            ep_num_replicas=1,
            ep_size=1,
        )
        jaxpr = jax.make_jaxpr(fn)(x, overlap)
        out_x, ov_out = fn(x, overlap)
        return jaxpr, out_x, ov_out

    calls.clear()
    jp_full, out_full, ov_full = _trace("1")
    barriers_full = [
        eq for eq in jp_full.jaxpr.eqns if eq.primitive.name == "optimization_barrier"
    ]
    assert len(barriers_full) == 2
    assert calls == [True, True]

    calls.clear()
    jp_pre, out_pre, ov_pre = _trace("pre_gmm")
    barriers_pre = [
        eq for eq in jp_pre.jaxpr.eqns if eq.primitive.name == "optimization_barrier"
    ]
    assert len(barriers_pre) == 1
    assert calls == [False, False]
    # Verify output #1 (overlap_out) IS directly the second outvar of Barrier 1!
    assert jp_pre.jaxpr.outvars[1] == barriers_pre[0].outvars[1]
    np.testing.assert_array_equal(
        np.asarray(ov_pre.view(jnp.uint16)), np.asarray(overlap.view(jnp.uint16))
    )
    np.testing.assert_array_equal(
        np.asarray(out_pre.view(jnp.uint16)), np.asarray(out_full.view(jnp.uint16))
    )


def test_real_moe_gmm_barrier2_guard_tpu7x(monkeypatch):
    """Verify real fused_moe_func_overlap traces cleanly on TPU7x under pre_gmm."""
    fm = _import_fused_moe_gmm()
    class _StubLogger:
        def info(self, *a, **kw): pass
        def info_once(self, *a, **kw): pass
        def warning(self, *a, **kw): pass
        def warning_once(self, *a, **kw): pass
        def debug(self, *a, **kw): pass
    monkeypatch.setattr(fm, "logger", _StubLogger())
    monkeypatch.setenv("ERGO_SP_OVERLAP_SHARED_GATHER", "pre_gmm")
    monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE", "1")
    monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE_SMEM", "1")
    monkeypatch.setenv("RAGGED_GATHER_REDUCE_VERSION", "v3")

    mesh = AbstractMesh(
        (16,),
        ("model",),
        abstract_device=AbstractDevice(device_kind="TPU7x", num_cores=2, platform="tpu"),
    )
    t = 1024
    x = jax.ShapeDtypeStruct((t, 8192), jnp.bfloat16)
    w1 = jax.ShapeDtypeStruct((32, 8192, 4096), jnp.float4_e2m1fn)
    w2 = jax.ShapeDtypeStruct((32, 4096, 8192), jnp.float4_e2m1fn)
    w1_s = jax.ShapeDtypeStruct((32, 8192 // 32, 4096), jnp.uint8)
    w2_s = jax.ShapeDtypeStruct((32, 4096 // 32, 8192), jnp.uint8)
    tw = jax.ShapeDtypeStruct((t, 8), jnp.float32)
    tids = jax.ShapeDtypeStruct((t, 8), jnp.int32)
    estart = jax.ShapeDtypeStruct((), jnp.int32)
    norm_s = jax.ShapeDtypeStruct((32, 8192), jnp.bfloat16)
    overlap = jax.ShapeDtypeStruct((t, 8192), jnp.bfloat16)

    with use_abstract_mesh(mesh):
        fn = lambda x_, w1_, w2_, w1s_, w2s_, tw_, tids_, es_, ns_, ov_: fm.fused_moe_func_overlap(
            x_,
            w1_,
            w2_,
            w1s_,
            w2s_,
            None,
            None,
            tw_,
            tids_,
            es_,
            None,
            ns_,
            ov_,
            topk=8,
            activation="relu2_no_mul",
            use_ep=True,
            use_sparse_core=True,
            onehot_moe_permute_threshold=512,
            rhs_quant_dtype=jnp.float4_e2m1fn,
            skip_padded_tokens=True,
            topk_weights_float32=True,
            return_rows=False,
            expert_output_norm_eps=1e-6,
            ep_num_replicas=2,
            ep_size=16,
        )
        jp = jax.make_jaxpr(fn)(x, w1, w2, w1_s, w2_s, tw, tids, estart, norm_s, overlap)
        # Recursively find all optimization_barrier eqns inside pjit body
        barriers = []

        def _collect(jaxpr):
            for eq in jaxpr.eqns:
                if eq.primitive.name == "optimization_barrier":
                    barriers.append(eq)
                for p in eq.params.values():
                    if hasattr(p, "jaxpr"):
                        _collect(p.jaxpr)
                    elif hasattr(p, "eqns"):
                        _collect(p)

        _collect(jp.jaxpr)
        assert len(barriers) == 1, f"Expected exactly 1 barrier (Barrier 1), got {len(barriers)}"
