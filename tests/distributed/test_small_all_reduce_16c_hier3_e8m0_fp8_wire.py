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
"""Tests for In-Band E8M0 per-row dynamic FP8 wire in 16-core hier_3stage AR."""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import types

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))


def _ensure_stubs() -> None:
    for pkg_name, pkg_path in [
        ("vllm_torchtpu", _SRC_ROOT / "vllm_torchtpu"),
        ("vllm_torchtpu.distributed", _SRC_ROOT / "vllm_torchtpu" / "distributed"),
        (
            "vllm_torchtpu.distributed.small_collectives",
            _SRC_ROOT / "vllm_torchtpu" / "distributed" / "small_collectives",
        ),
        ("vllm_torchtpu.kernels", _SRC_ROOT / "vllm_torchtpu" / "kernels"),
    ]:
        if pkg_name not in sys.modules:
            mod = types.ModuleType(pkg_name)
            mod.__path__ = [str(pkg_path)]
            sys.modules[pkg_name] = mod


_ensure_stubs()

from vllm_torchtpu.distributed.small_collectives import all_reduce as ar  # noqa: E402


def test_hier_3stage_e8m0_vmem_plan_single_shot_up_to_864() -> None:
    hidden, itemsize, G = 8192, 2, 4
    # 60,416 B/row on G=4, P=2 -> single-shot all the way through T=864 (49.78 MiB <= 50 MiB).
    for rows in (144, 256, 384, 432, 512, 576, 640, 720, 864):
        assert ar._hier_3stage_tile_plan(
            rows, hidden, itemsize, G, fp8_wire_enabled=True, fp8_dynamic=True, P=2
        ) == (1, rows, 0)
    # T=872 exceeds 50 MiB -> n_chunks >= 2 (clean fallback to BF16 tiled).
    n_chunks, _, _ = ar._hier_3stage_tile_plan(
        872, hidden, itemsize, G, fp8_wire_enabled=True, fp8_dynamic=True, P=2
    )
    assert n_chunks >= 2


def test_hier_3stage_e8m0_16c_interpret_parity_outliers_and_race_free() -> None:
    """Verify 16-core detect_races=True on mixed wo / ReLU^2 outliers (1e-4..1500.0)."""
    code = r"""
import os, sys, types
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=16"
os.environ["JAX_PLATFORMS"] = "cpu"
src = os.environ["PYTHONPATH"]
for pkg, rel in [
    ("vllm_torchtpu", "vllm_torchtpu"),
    ("vllm_torchtpu.distributed", "vllm_torchtpu/distributed"),
    ("vllm_torchtpu.distributed.small_collectives", "vllm_torchtpu/distributed/small_collectives"),
    ("vllm_torchtpu.kernels", "vllm_torchtpu/kernels"),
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

_orig = pl.pallas_call
def _interp(*args, **kwargs):
    kwargs["interpret"] = pltpu.InterpretParams(detect_races=True)
    return _orig(*args, **kwargs)
pl.pallas_call = _interp

mesh = Mesh(np.array(jax.devices()[:16]), ("tp",))
ranks = jnp.arange(16, dtype=jnp.int32)[:, None]

def run_ar(x, *, fp8_dynamic):
    def fn(xs, rs):
        return jax.shard_map(
            lambda blk, r: ar.small_all_reduce(
                blk[0],
                num_cores=16,
                axis="tp",
                rank=r[0],
                form="hier_3stage",
                use_fp8_wire=True,
                fp8_dynamic=fp8_dynamic,
                fp8_scale=16.0,
            )[None],
            mesh=mesh,
            in_specs=(P("tp"), P("tp")),
            out_specs=P("tp"),
            check_vma=False,
        )(xs, rs)
    return jax.jit(fn)(x, ranks)

# 1. Exactness check on power-of-2 values BOTH small (0.125) and huge (1024.0)!
for val in (0.125, 1024.0):
    x_exact = jnp.full((16, 48, 2048), val, dtype=jnp.bfloat16)
    out_exact = run_ar(x_exact, fp8_dynamic=True)
    assert np.all(np.asarray(out_exact, dtype=np.float32) == 16.0 * val), f"inexact for val={val}"
    u16 = np.asarray(out_exact.view(jnp.uint16))
    assert np.all(u16 == u16[0:1])

# 2. Extreme mixed wo / ReLU^2 outliers across rows & ranks (1e-4 .. 1200.0)
for rows in (16, 48, 144):
    rng = np.random.default_rng(2000 + rows)
    row_scales = rng.choice([0.0, 1e-4, 0.25, 10.0, 180.0, 1200.0], size=(1, rows, 1)).astype(np.float32)
    x_np = rng.standard_normal((16, rows, 2048)).astype(np.float32) * row_scales
    x = jnp.asarray(x_np, dtype=jnp.bfloat16)

    out_dyn = run_ar(x, fp8_dynamic=True)
    out_dyn2 = run_ar(x, fp8_dynamic=True)
    u1 = np.asarray(out_dyn.view(jnp.uint16))
    u2 = np.asarray(out_dyn2.view(jnp.uint16))
    assert np.array_equal(u1, u2), f"non-deterministic at rows={rows}"
    assert np.all(u1 == u1[0:1]), f"rank mismatch at rows={rows}"

    ref = np.sum(np.asarray(x, dtype=np.float32), axis=0)
    got = np.asarray(out_dyn[0], dtype=np.float32)
    rel = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
    cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref)))
    # 3-hop E4M3FN rounding theory: sqrt(3) * ~2.6% ~= 4.5% rel_l2, >0.9985 cosine
    assert rel < 0.055, f"E8M0 rel_l2={rel} at rows={rows}"
    assert cos > 0.9985, f"E8M0 cos={cos} at rows={rows}"

    # Verify static scale=16.0 clips catastrophically on these exact outliers
    out_static = np.asarray(run_ar(x, fp8_dynamic=False)[0], dtype=np.float32)
    rel_static = float(np.linalg.norm(out_static - ref) / np.linalg.norm(ref))
    assert rel_static > 0.70, f"expected static clipping; got {rel_static}"
print("HIER3_E8M0_INTERPRET_OK")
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
    assert "HIER3_E8M0_INTERPRET_OK" in proc.stdout


def test_hier_3stage_e8m0_tpu7x_mlir_export_10_buckets_and_fallbacks() -> None:
    """Verify TPU7x Mosaic lowering across decode buckets T=144..864 + fallbacks."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import (
        AbstractDevice,
        AbstractMesh,
        NamedSharding,
        PartitionSpec as P,
        use_abstract_mesh,
    )

    mesh = AbstractMesh(
        (16,),
        ("tp",),
        abstract_device=AbstractDevice(device_kind="TPU7x", num_cores=2, platform="tpu"),
    )
    sharding = NamedSharding(mesh, P("tp"))
    rank = jax.ShapeDtypeStruct((16, 1), jnp.int32, sharding=sharding)

    def _export(rows: int) -> str:
        x = jax.ShapeDtypeStruct((16, rows, 8192), jnp.bfloat16, sharding=sharding)
        with use_abstract_mesh(mesh):
            fn = jax.jit(
                jax.shard_map(
                    lambda blk, r: ar.small_all_reduce(
                        blk[0],
                        num_cores=16,
                        axis="tp",
                        rank=r[0],
                        form="hier_3stage",
                        use_fp8_wire=True,
                        fp8_dynamic=True,
                    )[None],
                    mesh=mesh,
                    in_specs=(P("tp"), P("tp")),
                    out_specs=P("tp"),
                    check_vma=False,
                )
            )
            return jax.export.export(fn, platforms=("tpu",))(x, rank).mlir_module()

    for rows in (144, 256, 384, 432, 512, 576, 640, 720, 800, 864):
        mlir = _export(rows)
        assert f"small_all_reduce_hier_3stage_zc_fp8_dyn_n16_g4_r{rows}" in mlir

    # Non-multiple-of-8 (T=9) and >864 (T=872) fall back cleanly to BF16.
    assert "zc_fp8_dyn" not in _export(9)
    assert "zc_fp8_dyn" not in _export(872)


def test_small_all_reduce_op_e8m0_routing_guards() -> None:
    """Verify all_dyn routes wo+routed, excludes DSpark, and enforces DP>1 rank guard."""
    code = r"""
import os, sys, types

src = os.environ["PYTHONPATH"]
for pkg, rel in [
    ("vllm_torchtpu", "vllm_torchtpu"),
    ("vllm_torchtpu.distributed", "vllm_torchtpu/distributed"),
    ("vllm_torchtpu.distributed.small_collectives", "vllm_torchtpu/distributed/small_collectives"),
    ("vllm_torchtpu.compilation", "vllm_torchtpu/compilation"),
]:
    m = types.ModuleType(pkg)
    m.__path__ = [os.path.join(src, rel)]
    sys.modules[pkg] = m

torch_mod = types.ModuleType("torch")
torch_mod.bfloat16 = "bf16"
torch_mod.int32 = "i32"
class _Compiler:
    @staticmethod
    def is_compiling(): return True
torch_mod.compiler = _Compiler
class _FakeTensor:
    def __init__(self, rows, cols=8192, dtype="bf16"):
        self.shape = (rows, cols)
        self.dtype = dtype
    def dim(self): return 2
torch_mod.Tensor = _FakeTensor
sys.modules["torch"] = torch_mod

sv_mod = types.ModuleType("vllm_torchtpu.compilation.shape_variants")
sv_mod.aot_cache_tag = lambda: "warmup"
sys.modules["vllm_torchtpu.compilation.shape_variants"] = sv_mod

ep_mod = types.ModuleType("vllm_torchtpu.distributed.ep_mesh")
ep_mod.EP_AXIS_NAME = "ep"
ep_mod.build_ep_mesh = lambda: None
ep_mod.ep_mesh_index = lambda: 0
ep_mod.get_ep_group = lambda: None
sys.modules["vllm_torchtpu.distributed.ep_mesh"] = ep_mod

log_mod = types.ModuleType("vllm_torchtpu.logger")
log_mod.init_logger = lambda name: None
sys.modules["vllm_torchtpu.logger"] = log_mod

bridge_mod = types.ModuleType("vllm_torchtpu.distributed.sharded_jax_op")
bridge_mod.sharded_jax_op = lambda *a, **kw: None
sys.modules["vllm_torchtpu.distributed.sharded_jax_op"] = bridge_mod

from vllm_torchtpu.distributed import small_all_reduce_op as op

for val, exp in [
    ("all_dyn", "all_dyn"),
    ("dynamic", "all_dyn"),
    ("dyn", "all_dyn"),
    ("routed_dyn", "routed_dyn"),
]:
    os.environ["TPU_SMALL_ALL_REDUCE_HIER3_FP8_WIRE"] = val
    assert op._configured_fp8_wire_mode() == exp

# Configure armed state with all_dyn
op._CORES = 16
op._MESH_RANKS = tuple(range(16))
op._RANK = "rank0"
op.MAX_ROWS = 576
op.MIN_ROWS = 0
op.FP8_WIRE_MODE = "all_dyn"
op.FP8_WIRE_MIN_ROWS = 128
op._AR_OP = lambda x, r: ("bf16", x.shape[0])
op._AR_FP8_OP = lambda x, r: ("fp8_dyn", x.shape[0])

# Backbone wo/dense (all_reduce_or) & routed (all_reduce_routed) hit fp8_dyn at T>=128
assert op.all_reduce_or(_FakeTensor(144), range(16), lambda x: ("fb",)) == ("fp8_dyn", 144)
assert op.all_reduce_routed(_FakeTensor(512), ranks=range(16)) == ("fp8_dyn", 512)
# Below MIN_ROWS (T=64) stays BF16
assert op.all_reduce_or(_FakeTensor(64), range(16), lambda x: ("fb",)) == ("bf16", 64)
assert op.all_reduce_routed(_FakeTensor(64), ranks=range(16)) is None
# DP>1 mismatched ranks rejected cleanly
assert op.all_reduce_routed(_FakeTensor(144), ranks=range(8)) is None
assert op.all_reduce_or(_FakeTensor(144), range(8), lambda x: ("fb",)) == ("fb",)
# DSpark drafter context (allow_small_all_reduce) stays BF16!
with op.allow_small_all_reduce(max_rows=576):
    assert op.all_reduce_or(_FakeTensor(512), range(16), lambda x: ("fb",)) == ("bf16", 512)
    assert op.all_reduce_routed(_FakeTensor(512), ranks=range(16)) is None
print("OP_E8M0_ROUTING_OK")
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
    assert "OP_E8M0_ROUTING_OK" in proc.stdout
