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
"""Tests for In-Band E8M0 per-row dynamic FP8 wire in 16-core hierrs_tc."""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))


def _ensure_stubs() -> None:
    for pkg_name, pkg_path in [
        ("vllm_torchtpu", _SRC_ROOT / "vllm_torchtpu"),
        ("vllm_torchtpu.kernels", _SRC_ROOT / "vllm_torchtpu" / "kernels"),
        (
            "vllm_torchtpu.kernels.collectives",
            _SRC_ROOT / "vllm_torchtpu" / "kernels" / "collectives",
        ),
        (
            "vllm_torchtpu.kernels.collectives.hierrs_tc",
            _SRC_ROOT / "vllm_torchtpu" / "kernels" / "collectives" / "hierrs_tc",
        ),
    ]:
        if pkg_name not in sys.modules:
            mod = types.ModuleType(pkg_name)
            mod.__path__ = [str(pkg_path)]
            sys.modules[pkg_name] = mod


_ensure_stubs()

from vllm_torchtpu.kernels import fp8_wire  # noqa: E402
from vllm_torchtpu.kernels.collectives.hierrs_tc import (  # noqa: E402
    kernel_stream_16 as ks16,
)


def test_e8m0_quant_dequant_wide_dynamic_range_no_clipping() -> None:
    """Verify per-row E8M0 handles 1e-5..4000.0 ReLU^2 outliers with zero clipping."""
    rng = np.random.default_rng(42)
    scales = np.array(
        [0.0, 1e-5, 1e-3, 0.05, 1.0, 20.0, 150.0, 448.0, 1200.0, 4000.0]
        + [0.5, 50.0, 250.0, 800.0, 2500.0, 1e-4],
        dtype=np.float32,
    )
    x_np = rng.standard_normal((16, 2816)).astype(np.float32) * scales[:, None]
    x = jnp.asarray(x_np, dtype=jnp.bfloat16)

    q_u8, e_u8 = fp8_wire.e8m0_quantize_rows(x, lane_align=128)
    assert q_u8.shape == (16, 2816) and q_u8.dtype == jnp.uint8
    assert e_u8.shape == (16, 128) and e_u8.dtype == jnp.uint8
    out = fp8_wire.e8m0_dequantize_rows(q_u8, e_u8)
    assert out.shape == (16, 2816) and out.dtype == jnp.bfloat16

    x_f32 = np.asarray(x, dtype=np.float32)
    out_f32 = np.asarray(out, dtype=np.float32)
    # Zero row stays exact zero
    assert np.all(out_f32[0] == 0.0)
    # Every non-zero row from 1e-5 to 4000.0 has < 3.5% rel L2 error & > 0.999 cosine
    for r in range(1, 16):
        rel = float(np.linalg.norm(out_f32[r] - x_f32[r]) / np.linalg.norm(x_f32[r]))
        cos = float(
            np.dot(out_f32[r], x_f32[r])
            / (np.linalg.norm(out_f32[r]) * np.linalg.norm(x_f32[r]))
        )
        assert rel < 0.035, f"row {r} (scale={scales[r]}): rel_l2={rel:.4f}"
        assert cos > 0.999, f"row {r} (scale={scales[r]}): cos={cos:.6f}"


def test_hierrs_16_e8m0_vmem_budget_and_block_rows() -> None:
    """Confirm H=8192 fits VMEM cleanly with block_rows=16 (+0.33 MiB vs static FP8)."""
    b_static = ks16.scratch_bytes_16(8192, 2, 16, fp8_comm=True, fp8_dynamic=False)
    b_dyn = ks16.scratch_bytes_16(8192, 2, 16, fp8_comm=True, fp8_dynamic=True)
    assert b_dyn > b_static
    assert (b_dyn - b_static) < (1 << 20), f"overhead too large: {b_dyn - b_static}"
    assert b_dyn < (25 << 20), f"expected ~23.3 MiB, got {b_dyn / (1 << 20):.2f} MiB"
    for T in (1024, 2048, 9216, 17408, 25600):
        assert ks16.supports_stream_16(T, 8192, 2, fp8_comm=True, fp8_dynamic=True)
        assert ks16.pick_block_rows_16(T, 8192, 2, fp8_comm=True, fp8_dynamic=True) == 16
    # T=512 (chunk=32, 2 blocks of 16 or 4 blocks of 8 -> picks 8 for 4 slots)
    assert ks16.supports_stream_16(512, 8192, 2, fp8_comm=True, fp8_dynamic=True)


def test_hierrs_16_e8m0_16c_interpret_parity_and_race_free() -> None:
    """16-core detect_races=True check with extreme ReLU^2 shared-expert outliers."""
    code = r"""
import os, sys, types
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=16"
os.environ["JAX_PLATFORMS"] = "cpu"
src = os.environ["PYTHONPATH"]
for pkg, rel in [
    ("vllm_torchtpu", "vllm_torchtpu"),
    ("vllm_torchtpu.kernels", "vllm_torchtpu/kernels"),
    ("vllm_torchtpu.kernels.collectives", "vllm_torchtpu/kernels/collectives"),
    ("vllm_torchtpu.kernels.collectives.hierrs_tc", "vllm_torchtpu/kernels/collectives/hierrs_tc"),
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
from vllm_torchtpu.kernels.collectives.hierrs_tc import kernel_stream_16 as ks16

_orig = pl.pallas_call
def _interp(*args, **kwargs):
    kwargs["interpret"] = pltpu.InterpretParams(detect_races=True)
    return _orig(*args, **kwargs)
pl.pallas_call = _interp

mesh = Mesh(np.array(jax.devices()[:16]), ("x",))
# Realistic Ergo shared_down_proj mix: normal rows + massive ReLU^2 outliers (up to ~600)
# that would catastrophically clip under static scale=16.0 (+-28.0)!
rows_per_dev = 1024  # chunk_rows = 64 -> 4 pipeline blocks of 16
hidden = 1152        # 3 strips of 384 (multiple of 128)
rng = np.random.default_rng(7)
row_scales = rng.choice([0.05, 1.0, 25.0, 150.0, 600.0], size=(1, rows_per_dev, 1)).astype(np.float32)
x_np = rng.standard_normal((16, rows_per_dev, hidden)).astype(np.float32) * row_scales
x_bf16 = jnp.asarray(x_np, dtype=jnp.bfloat16)

# Also test non-identity Gray-code chip mapping & permutation order!
m2p = (0, 1, 3, 2, 4, 5, 7, 6)
order = tuple(reversed(range(16)))

def run_rs(x, *, fp8_dynamic, order=None, m2p=None):
    def fn(xs):
        return jax.shard_map(
            lambda part: ks16.reduce_scatter_stream_16_local(
                part[0],
                axis_name="x",
                fp8_comm=True,
                fp8_dynamic=fp8_dynamic,
                fp8_static_scale=16.0,
                order=order,
                mesh_to_phys_chip=m2p,
            )[None],
            mesh=mesh,
            in_specs=P("x"),
            out_specs=P("x"),
            check_vma=False,
        )(xs)
    return jax.jit(fn)(x)

# 1. Identity order + identity topology
out_dyn = run_rs(x_bf16, fp8_dynamic=True)
out_dyn2 = run_rs(x_bf16, fp8_dynamic=True)
assert np.array_equal(np.asarray(out_dyn.view(jnp.uint16)), np.asarray(out_dyn2.view(jnp.uint16)))

# Compare against FP32 reference sum across all 16 ranks
ref = np.sum(np.asarray(x_bf16, dtype=np.float32), axis=0).reshape(16, 64, hidden)
got_dyn = np.asarray(out_dyn, dtype=np.float32)
rel_dyn = float(np.linalg.norm(got_dyn - ref) / np.linalg.norm(ref))
cos_dyn = float(np.dot(got_dyn.ravel(), ref.ravel()) / (np.linalg.norm(got_dyn) * np.linalg.norm(ref)))
assert rel_dyn < 0.035, f"dynamic rel_l2 too high: {rel_dyn}"
assert cos_dyn > 0.9994, f"dynamic cos too low: {cos_dyn}"

# Verify static scale=16.0 indeed fails badly on this same ReLU^2 distribution!
out_static = np.asarray(run_rs(x_bf16, fp8_dynamic=False), dtype=np.float32)
rel_static = float(np.linalg.norm(out_static - ref) / np.linalg.norm(ref))
assert rel_static > 0.50, f"expected static scale=16 to clip heavily; got rel={rel_static}"

# 2. Permuted order + Gray-code mesh_to_phys_chip
out_perm = np.asarray(run_rs(x_bf16, fp8_dynamic=True, order=order, m2p=m2p), dtype=np.float32)
ref_perm = np.stack([ref[order[m]] for m in range(16)], axis=0)
rel_perm = float(np.linalg.norm(out_perm - ref_perm) / np.linalg.norm(ref_perm))
assert rel_perm < 0.035, f"permuted dynamic rel_l2 too high: {rel_perm}"
print(f"HIERRS16_E8M0_INTERPRET_OK rel_dyn={rel_dyn:.4f} cos_dyn={cos_dyn:.6f} rel_static_clipped={rel_static:.4f}")
"""
    env = dict(os.environ, PYTHONPATH=str(_SRC_ROOT))
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "HIERRS16_E8M0_INTERPRET_OK" in proc.stdout


def test_hierrs_16_e8m0_tpu7x_mlir_export_all_prefill_buckets() -> None:
    """Verify TPU7x Mosaic lowering across T=512..25600 at H=8192."""
    from jax.sharding import (
        AbstractDevice,
        AbstractMesh,
        NamedSharding,
        PartitionSpec as P,
        use_abstract_mesh,
    )

    mesh = AbstractMesh(
        (16,),
        ("ep",),
        abstract_device=AbstractDevice(device_kind="TPU7x", num_cores=2, platform="tpu"),
    )
    sharding = NamedSharding(mesh, P("ep", None))
    for T in (512, 1024, 2048, 9216, 17408, 25600):
        x = jax.ShapeDtypeStruct((16 * T, 8192), jnp.bfloat16, sharding=sharding)
        with use_abstract_mesh(mesh):
            fn = jax.jit(
                jax.shard_map(
                    lambda part: ks16.reduce_scatter_stream_16_local(
                        part,
                        axis_name="ep",
                        fp8_comm=True,
                        fp8_dynamic=True,
                    ),
                    mesh=mesh,
                    in_specs=P("ep", None),
                    out_specs=P("ep", None),
                    check_vma=False,
                )
            )
            mlir = jax.export.export(fn, platforms=("tpu",))(x).mlir_module()
        expected_br = 8 if T == 512 else 16
        assert f"hier_rs_stream16_r{expected_br}_fp8_dyn" in mlir


def test_sp_hierrs_fp8_mode_parsing_and_routing() -> None:
    """Verify ERGO_SP_HIERRS_FP8 mode parsing & call routing (default off preserved)."""
    import ast

    layers_path = _SRC_ROOT / "vllm_torchtpu/models/ergo/layers.py"
    src = layers_path.read_text()
    tree = ast.parse(src)
    fn_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_sp_hierrs_fp8_mode"
    )
    ns = {"os": os}
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(layers_path), "exec"), ns)
    parse_mode = ns["_sp_hierrs_fp8_mode"]

    old = os.environ.get("ERGO_SP_HIERRS_FP8")
    try:
        for val, exp in [
            (None, "off"),
            ("0", "off"),
            ("routed", "routed"),
            ("routed_shared_dyn", "routed_shared_dyn"),
            ("shared_dyn", "routed_shared_dyn"),
            ("all_dyn", "all_dyn"),
            ("dynamic", "all_dyn"),
            ("all", "all"),
            ("1", "all"),
        ]:
            if val is None:
                os.environ.pop("ERGO_SP_HIERRS_FP8", None)
            else:
                os.environ["ERGO_SP_HIERRS_FP8"] = val
            assert parse_mode() == exp
    finally:
        if old is None:
            os.environ.pop("ERGO_SP_HIERRS_FP8", None)
        else:
            os.environ["ERGO_SP_HIERRS_FP8"] = old

    model_src = (_SRC_ROOT / "vllm_torchtpu/models/ergo/model.py").read_text()
    assert "_sp_reduce_scatter(t, sp_hierrs_tc, shared=True)" in model_src
