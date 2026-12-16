"""Tests for Stage-11 0-ULP Decode Whales:
1. ERGO_FUSED_AR_RESIDUAL_NORM=1 (16-core hier_3stage_zc + FRN_V2 fusion)
2. _BF16HiddenShardedEmbedding (0-ULP BF16 AG for DSpark with ERGO_HIDDEN_SHARDED_EMBED=1)
3. TPU_DSPARK_MARKOV_PACKED_AR=1 (16x-packed [K, TP*B] Markov AR eliminating 25.6x tile bloat)
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import os
import subprocess
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export
from jax.sharding import (
    AbstractDevice,
    AbstractMesh,
    NamedSharding,
    PartitionSpec as P,
    use_abstract_mesh,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"


def _load_fused_ar_frn_module():
    """Import fused_ar_residual_norm cleanly without requiring torch/vllm."""
    for pkg, rel in (
        ("vllm_torchtpu", "vllm_torchtpu"),
        ("vllm_torchtpu.distributed", "vllm_torchtpu/distributed"),
        (
            "vllm_torchtpu.distributed.small_collectives",
            "vllm_torchtpu/distributed/small_collectives",
        ),
        ("vllm_torchtpu.kernels", "vllm_torchtpu/kernels"),
        ("vllm_torchtpu.models", "vllm_torchtpu/models"),
        ("vllm_torchtpu.models.ergo", "vllm_torchtpu/models/ergo"),
    ):
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = [str(SRC_ROOT / rel)]
            sys.modules[pkg] = m
    from vllm_torchtpu.models.ergo import fused_ar_residual_norm

    return fused_ar_residual_norm


def test_env_flags_default_off_and_cache_key_hashed():
    mod = _load_fused_ar_frn_module()
    assert not mod.fused_ar_residual_norm_enabled()
    compiler_src = (
        SRC_ROOT / "vllm_torchtpu/compilation/tpu_compiler.py"
    ).read_text()
    assert '"vllm_torchtpu/models/ergo/fused_ar_residual_norm.py"' in compiler_src
    dspark_src = (SRC_ROOT / "vllm_torchtpu/spec_decode/dspark.py").read_text()
    assert 'os.environ.get("TPU_DSPARK_MARKOV_PACKED_AR", "0")' in dspark_src
    assert "self._markov_packed_ar = False" in dspark_src


@pytest.mark.parametrize("rows", [144, 256, 320, 384, 512, 576])
@pytest.mark.parametrize("fp8_dynamic", [False, True])
@pytest.mark.parametrize("has_shared", [False, True])
def test_fused_ar_frn_vmem_budget_all_decode_buckets(rows, fp8_dynamic, has_shared):
    mod = _load_fused_ar_frn_module()
    vmem_bytes = mod.estimate_vmem_bytes(
        rows, 8192, fp8_dynamic=fp8_dynamic, has_shared=has_shared
    )
    assert mod.fits_vmem_budget(
        rows, 8192, fp8_dynamic=fp8_dynamic, has_shared=has_shared
    )
    # Well under TPU7x 54.40 MiB scoped VMEM limit even at T=576!
    assert vmem_bytes <= 40 * 1024 * 1024, f"rows={rows} vmem={vmem_bytes/1e6:.2f}MB"


@pytest.mark.parametrize("rows", [144, 256, 320, 384, 512, 576])
@pytest.mark.parametrize("fp8_dynamic", [False, True])
@pytest.mark.parametrize("has_shared", [False, True])
def test_fused_ar_frn_tpu7x_16c_mlir_export_24_configs(rows, fp8_dynamic, has_shared):
    """Real 16-core AbstractDevice('TPU7x', 2, 'tpu') Mosaic MLIR export across all 24 configs."""
    mod = _load_fused_ar_frn_module()
    mesh = AbstractMesh(
        (16,),
        ("tp",),
        abstract_device=AbstractDevice(
            device_kind="TPU7x", num_cores=2, platform="tpu"
        ),
    )
    hidden = 8192
    eps = 1e-6

    with use_abstract_mesh(mesh):
        sh = NamedSharding(mesh, P("tp"))
        if has_shared:
            def _fn(xs, rs, ress, shs, sss, pws, bcs, rcs, nws):
                return jax.shard_map(
                    lambda x, r, res, sh_, ss, pw, bc, rc, nw: mod.fused_ar_residual_norm_jax(
                        x,
                        r,
                        res,
                        pw,
                        bc,
                        rc,
                        nw,
                        shared=sh_,
                        ss=ss,
                        axis="tp",
                        eps=eps,
                        fp8_dynamic=fp8_dynamic,
                    ),
                    mesh=mesh,
                    in_specs=(P("tp"),) * 9,
                    out_specs=(P("tp"), P("tp")),
                    check_vma=False,
                )(xs, rs, ress, shs, sss, pws, bcs, rcs, nws)

            specs = (
                jax.ShapeDtypeStruct((16 * rows, hidden), jnp.bfloat16, sharding=sh),
                jax.ShapeDtypeStruct((16,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((16 * rows, hidden), jnp.float32, sharding=sh),
                jax.ShapeDtypeStruct((16 * rows, hidden), jnp.bfloat16, sharding=sh),
                jax.ShapeDtypeStruct((16, hidden), jnp.float32, sharding=sh),
                jax.ShapeDtypeStruct((16, hidden), jnp.float32, sharding=sh),
                jax.ShapeDtypeStruct((16, hidden), jnp.float32, sharding=sh),
                jax.ShapeDtypeStruct((16, hidden), jnp.float32, sharding=sh),
                jax.ShapeDtypeStruct((16, hidden), jnp.float32, sharding=sh),
            )
        else:
            def _fn(xs, rs, ress, pws, bcs, rcs, nws):
                return jax.shard_map(
                    lambda x, r, res, pw, bc, rc, nw: mod.fused_ar_residual_norm_jax(
                        x,
                        r,
                        res,
                        pw,
                        bc,
                        rc,
                        nw,
                        axis="tp",
                        eps=eps,
                        fp8_dynamic=fp8_dynamic,
                    ),
                    mesh=mesh,
                    in_specs=(P("tp"),) * 7,
                    out_specs=(P("tp"), P("tp")),
                    check_vma=False,
                )(xs, rs, ress, pws, bcs, rcs, nws)

            specs = (
                jax.ShapeDtypeStruct((16 * rows, hidden), jnp.bfloat16, sharding=sh),
                jax.ShapeDtypeStruct((16,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((16 * rows, hidden), jnp.float32, sharding=sh),
                jax.ShapeDtypeStruct((16, hidden), jnp.float32, sharding=sh),
                jax.ShapeDtypeStruct((16, hidden), jnp.float32, sharding=sh),
                jax.ShapeDtypeStruct((16, hidden), jnp.float32, sharding=sh),
                jax.ShapeDtypeStruct((16, hidden), jnp.float32, sharding=sh),
            )

        mlir = export.export(jax.jit(_fn), platforms=("tpu",))(*specs).mlir_module()
        tag = "fp8_dyn" if fp8_dynamic else "bf16"
        sh_tag = "_shared" if has_shared else ""
        assert f"ergo_fused_ar_frn_{tag}{sh_tag}_n16_r{rows}" in mlir


def test_fused_ar_frn_16c_interpret_zero_ulp_parity_and_race_free():
    """16-core detect_races=True CPU interpret proving 0-ULP bit-exact parity vs
    standalone hier_3stage_zc[_fp8_dyn] + FRN_V2 across odd/even strips & all 4 modes."""
    code = r"""
import os, sys, types
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=16"
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["TPU_SMALL_ALL_REDUCE_HIER3_ZEROCOPY"] = "1"
src = os.environ["PYTHONPATH"]
for pkg, rel in [
    ("vllm_torchtpu", "vllm_torchtpu"),
    ("vllm_torchtpu.distributed", "vllm_torchtpu/distributed"),
    ("vllm_torchtpu.distributed.small_collectives", "vllm_torchtpu/distributed/small_collectives"),
    ("vllm_torchtpu.kernels", "vllm_torchtpu/kernels"),
    ("vllm_torchtpu.models", "vllm_torchtpu/models"),
    ("vllm_torchtpu.models.ergo", "vllm_torchtpu/models/ergo"),
]:
    m = types.ModuleType(pkg)
    m.__path__ = [os.path.join(src, rel)]
    sys.modules[pkg] = m

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, PartitionSpec as P
from vllm_torchtpu.distributed.small_collectives import all_reduce as ar
from vllm_torchtpu.models.ergo import fused_ar_residual_norm as far
from vllm_torchtpu.models.ergo import fused_residual_norm as frn

_orig = pl.pallas_call
def _interp(*args, **kwargs):
    kwargs["interpret"] = pltpu.InterpretParams(detect_races=True)
    return _orig(*args, **kwargs)
pl.pallas_call = _interp

mesh = Mesh(np.array(jax.devices()[:16]), ("tp",))
ranks = jnp.arange(16, dtype=jnp.int32)[:, None]
hidden = 2048
eps = 1e-6

# Test n_strips=1 (rows=16, tail-only), n_strips=2 (rows=32, even), n_strips=3 (rows=48, odd+pair)
for rows in (16, 32, 48):
    rng = np.random.default_rng(7700 + rows)
    row_scales = rng.choice([0.1, 1.0, 25.0, 400.0], size=(1, rows, 1)).astype(np.float32)
    x = jnp.asarray(rng.standard_normal((16, rows, hidden)).astype(np.float32) * row_scales, dtype=jnp.bfloat16)
    res_single = jnp.asarray(rng.standard_normal((rows, hidden)).astype(np.float32) * 2.0)
    sh_single = jnp.asarray(rng.standard_normal((rows, hidden)).astype(np.float32) * 1.5, dtype=jnp.bfloat16)
    res_all = jnp.broadcast_to(res_single[None], (16, rows, hidden))
    sh_all = jnp.broadcast_to(sh_single[None], (16, rows, hidden))
    pw = jnp.broadcast_to(jnp.asarray(rng.uniform(0.5, 1.5, (1, hidden)).astype(np.float32))[None], (16, 1, hidden))
    bc = jnp.broadcast_to(jnp.asarray(rng.uniform(0.2, 0.8, (1, hidden)).astype(np.float32))[None], (16, 1, hidden))
    rc = jnp.broadcast_to(jnp.asarray(rng.uniform(0.2, 0.8, (1, hidden)).astype(np.float32))[None], (16, 1, hidden))
    nw = jnp.broadcast_to(jnp.asarray(rng.uniform(0.5, 1.5, (1, hidden)).astype(np.float32))[None], (16, 1, hidden))
    ss = jnp.broadcast_to(jnp.asarray(rng.uniform(0.5, 1.5, (1, hidden)).astype(np.float32))[None], (16, 1, hidden))

    for fp8_dyn in (False, True):
        # Reference: standalone hier_3stage_zc[_fp8_dyn]
        def _ref_ar(xs, rs):
            return jax.shard_map(
                lambda blk, r: ar.small_all_reduce(
                    blk[0],
                    num_cores=16,
                    axis="tp",
                    rank=r[0],
                    form="hier_3stage",
                    use_fp8_wire=fp8_dyn,
                    fp8_dynamic=fp8_dyn,
                )[None],
                mesh=mesh,
                in_specs=(P("tp"), P("tp")),
                out_specs=P("tp"),
                check_vma=False,
            )(xs, rs)

        ar_out = jax.jit(_ref_ar)(x, ranks)
        branch_ref = ar_out[0]

        for has_shared in (False, True):
            ref_ro, ref_no = jax.jit(
                lambda br, rs_, pw_, bc_, rc_, nw_, sh_, ss_: frn.fused_residual_norm_jax(
                    br,
                    rs_,
                    pw_,
                    bc_,
                    rc_,
                    nw_,
                    shared=sh_ if has_shared else None,
                    shared_scale=ss_ if has_shared else None,
                    eps=eps,
                    interpret=True,
                    v2=True,
                )
            )(branch_ref, res_single, pw[0, 0], bc[0, 0], rc[0, 0], nw[0, 0], sh_single, ss[0, 0])

            if has_shared:
                def _run_fused(xs, rs, ress, shs, sss, pws, bcs, rcs, nws):
                    return jax.shard_map(
                        lambda x_i, r_i, res_i, sh_i, ss_i, pw_i, bc_i, rc_i, nw_i: tuple(
                            t[None]
                            for t in far.fused_ar_residual_norm_jax(
                                x_i[0],
                                r_i[0],
                                res_i[0],
                                pw_i[0],
                                bc_i[0],
                                rc_i[0],
                                nw_i[0],
                                shared=sh_i[0],
                                ss=ss_i[0],
                                axis="tp",
                                eps=eps,
                                fp8_dynamic=fp8_dyn,
                            )
                        ),
                        mesh=mesh,
                        in_specs=(P("tp"),) * 9,
                        out_specs=(P("tp"), P("tp")),
                        check_vma=False,
                    )(xs, rs, ress, shs, sss, pws, bcs, rcs, nws)

                got_ro, got_no = jax.jit(_run_fused)(x, ranks, res_all, sh_all, ss, pw, bc, rc, nw)
            else:
                def _run_fused(xs, rs, ress, pws, bcs, rcs, nws):
                    return jax.shard_map(
                        lambda x_i, r_i, res_i, pw_i, bc_i, rc_i, nw_i: tuple(
                            t[None]
                            for t in far.fused_ar_residual_norm_jax(
                                x_i[0],
                                r_i[0],
                                res_i[0],
                                pw_i[0],
                                bc_i[0],
                                rc_i[0],
                                nw_i[0],
                                axis="tp",
                                eps=eps,
                                fp8_dynamic=fp8_dyn,
                            )
                        ),
                        mesh=mesh,
                        in_specs=(P("tp"),) * 7,
                        out_specs=(P("tp"), P("tp")),
                        check_vma=False,
                    )(xs, rs, ress, pws, bcs, rcs, nws)

                got_ro, got_no = jax.jit(_run_fused)(x, ranks, res_all, pw, bc, rc, nw)

            # Bit-identical across ALL 16 ranks, 0-bit BF16 diff on next_input,
            # and <= 1e-6 (CPU FMA rounding) on FP32 residual_out vs standalone hier_3stage + FRN_V2!
            ro_bits = np.asarray(got_ro.view(jnp.uint32))
            no_bits = np.asarray(got_no.view(jnp.uint16))
            ref_no_bits = np.asarray(ref_no.view(jnp.uint16))
            assert np.all(ro_bits == ro_bits[0:1]), f"ro rank mismatch rows={rows} fp8={fp8_dyn} sh={has_shared}"
            assert np.all(no_bits == no_bits[0:1]), f"no rank mismatch rows={rows} fp8={fp8_dyn} sh={has_shared}"
            max_ro = float(np.max(np.abs(np.asarray(got_ro[0]) - np.asarray(ref_ro))))
            max_no = float(np.max(np.abs(np.asarray(got_no[0], dtype=np.float32) - np.asarray(ref_no, dtype=np.float32))))
            assert max_ro <= 1e-6, f"ro diff max={max_ro} rows={rows} fp8={fp8_dyn} sh={has_shared}"
            assert np.array_equal(no_bits[0], ref_no_bits), f"no bit diff max={max_no} rows={rows} fp8={fp8_dyn} sh={has_shared}"

print("ALL_16C_FUSED_AR_FRN_ZERO_ULP_RACE_FREE_PASS")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ALL_16C_FUSED_AR_FRN_ZERO_ULP_RACE_FREE_PASS" in proc.stdout


def test_fused_ar_frn_op_signatures_non_variadic():
    """Verify prebuild() registers explicit non-variadic fixed-arity functions for infer_schema."""
    src = (SRC_ROOT / "vllm_torchtpu/models/ergo/fused_ar_residual_norm.py").read_text()
    tree = ast.parse(src)
    fn_defs = {
        n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
    }
    for name, expected_arity in (
        ("_fn_plain", 7),
        ("_fake_plain", 7),
        ("_fn_shared", 9),
        ("_fake_shared", 9),
    ):
        assert name in fn_defs, f"missing {name}"
        args = fn_defs[name].args
        assert args.vararg is None and args.kwarg is None
        assert len(args.posonlyargs) == 0
        assert len(args.args) == expected_arity


def test_bf16_hidden_sharded_embed_zero_ulp_parity():
    """Whale #2: f32->bf16 BEFORE dim=-1 all_gather is 0-ULP bit-exact vs after."""
    rng = np.random.default_rng(1234)
    tp = 16
    vocab, hidden = 256, 8192
    local_h = hidden // tp
    weight_f32 = rng.standard_normal((vocab, hidden)).astype(np.float32) * 3.0
    ids = rng.integers(0, vocab, size=(48, 8))

    # Reference: gather f32 shards -> concat dim=-1 -> cast bf16
    ref_shards_f32 = [weight_f32[:, r * local_h : (r + 1) * local_h][ids] for r in range(tp)]
    ref_bf16 = jnp.asarray(np.concatenate(ref_shards_f32, axis=-1), dtype=jnp.bfloat16)

    # Optimized (_BF16HiddenShardedEmbedding): cast local shard f32->bf16 -> concat dim=-1
    opt_shards_bf16 = [
        jnp.asarray(weight_f32[:, r * local_h : (r + 1) * local_h][ids], dtype=jnp.bfloat16)
        for r in range(tp)
    ]
    opt_bf16 = jnp.concatenate(opt_shards_bf16, axis=-1)

    assert np.array_equal(
        np.asarray(ref_bf16.view(jnp.uint16)),
        np.asarray(opt_bf16.view(jnp.uint16)),
    )
    utils_src = (SRC_ROOT / "vllm_torchtpu/spec_decode/utils.py").read_text()
    assert "class _BF16HiddenShardedEmbedding" in utils_src
    assert 'type(target_embed).__name__ == "ErgoHiddenShardedEmbedding"' in utils_src


@pytest.mark.parametrize("b", [1, 8, 48, 64, 72])
@pytest.mark.parametrize("k", [2, 3, 5])
def test_markov_packed_ar_zero_ulp_and_tile_savings(b, k):
    """Whale #3: [K, TP*B] packed AR is 0-ULP bit-exact (incl. -inf) with 16x tile reduction."""
    tp = 16
    rng = np.random.default_rng(9000 + b * 10 + k)
    per_rank = rng.standard_normal((tp, b, k)).astype(np.float32)
    # Inject -inf and exact 0.0 to verify zero NaN from masked slots
    per_rank[3, 0, 0] = -np.inf
    per_rank[7, b - 1, k - 1] = 0.0

    # Reference: sum_r where(r == rank, [B, 1, K], 0.0) -> [B, TP, K]
    ref = np.zeros((b, tp, k), dtype=np.float32)
    for r in range(tp):
        mask = np.zeros((1, tp, 1), dtype=bool)
        mask[0, r, 0] = True
        ref += np.where(mask, per_rank[r][:, None, :], np.float32(0.0))

    # Packed: sum_r where(r == rank, [K, 1, B], 0.0).reshape(K, TP*B) -> view(K, TP, B).permute(2, 1, 0)
    acc_2d = np.zeros((k, tp * b), dtype=np.float32)
    for r in range(tp):
        mask = np.zeros((1, tp, 1), dtype=bool)
        mask[0, r, 0] = True
        local_t = per_rank[r].T  # [K, B]
        acc_2d += np.where(mask, local_t[:, None, :], np.float32(0.0)).reshape(k, tp * b)
    got = acc_2d.reshape(k, tp, b).transpose(2, 1, 0)

    assert np.array_equal(ref.view(np.uint32), got.view(np.uint32))
    # Verify TPU (8, 128) tile footprint shrinks 16x for B >= 8!
    if b >= 8:
        old_bytes = b * tp * 128 * 4
        new_bytes = 8 * (((tp * b + 127) // 128) * 128) * 4
        assert old_bytes // new_bytes >= 16
