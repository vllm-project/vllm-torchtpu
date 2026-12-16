"""Unit tests for opt-in cross-chip FP8 wire in 16-core zero-copy hier_3stage."""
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


def test_hier_3stage_fp8_wire_vmem_plan_single_shot_up_to_912() -> None:
    hidden, itemsize, G = 8192, 2, 4
    # 3.50x VMEM on G=4: single-shot all the way through T=912 (49.875 MiB <= 50 MiB).
    for rows in (144, 432, 448, 512, 576, 640, 648, 688, 720, 800, 912):
        assert ar._hier_3stage_tile_plan(
            rows, hidden, itemsize, G, fp8_wire_enabled=True
        ) == (1, rows, 0)
        single_bytes = (13 * G + 4) * rows * hidden * itemsize // (4 * G)
        assert single_bytes <= ar.HIER_3STAGE_SINGLE_SHOT_MAX_BYTES

    # T=920 exceeds 50 MiB -> n_chunks > 1 (kernel falls back cleanly to BF16 tiled).
    n_chunks, _, _ = ar._hier_3stage_tile_plan(
        920, hidden, itemsize, G, fp8_wire_enabled=True
    )
    assert n_chunks >= 2


def test_hier_3stage_fp8_wire_16c_interpret_parity_and_race_free() -> None:
    """Verify 16-core detect_races=True, exactness on FP8 values, and RMSNorm parity."""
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

_orig_pallas_call = pl.pallas_call
def _interp_call(*args, **kwargs):
    kwargs["interpret"] = pltpu.InterpretParams(detect_races=True)
    return _orig_pallas_call(*args, **kwargs)
pl.pallas_call = _interp_call

mesh = Mesh(np.array(jax.devices()[:16]), ("tp",))
ranks = jnp.arange(16, dtype=jnp.int32)[:, None]

def run_fp8(x, scale=16.0):
    def fn(xs, rs):
        return jax.shard_map(
            lambda blk, r: ar.small_all_reduce(
                blk[0],
                num_cores=16,
                axis="tp",
                rank=r[0],
                form="hier_3stage",
                use_fp8_wire=True,
                fp8_scale=scale,
            )[None],
            mesh=mesh,
            in_specs=(P("tp"), P("tp")),
            out_specs=P("tp"),
            check_vma=False,
        )(xs, rs)
    return jax.jit(fn)(x, ranks)

# 1. Exactness check on small power-of-two multiples (0 rounding error in FP8 E4M3FN)
x_exact = jnp.full((16, 48, 2048), 0.125, dtype=jnp.bfloat16)
out_exact = run_fp8(x_exact, scale=16.0)
assert np.all(np.asarray(out_exact, dtype=np.float32) == 2.0)
# Bitwise identical across all 16 cores
u16 = np.asarray(out_exact.view(jnp.uint16))
assert np.all(u16 == u16[0:1])

# 2. Realistic post-RMSNorm routed MoE distribution across rows in {16, 48, 144}
#    (144 exercises r_blk=16; 48 exercises r_blk=16; 32 exercises r_blk=32)
for rows in (16, 32, 48, 144):
    rng = np.random.default_rng(1000 + rows)
    # Simulate sparse routed MoE partials (each core contributes ~1/8 of tokens, O(1) RMS)
    x_np = (rng.standard_normal((16, rows, 2048)) * 0.25).astype(np.float32)
    x = jnp.asarray(x_np, dtype=jnp.bfloat16)
    out = run_fp8(x, scale=16.0)
    out2 = run_fp8(x, scale=16.0)
    # Deterministic & bitwise identical across all 16 cores
    u1 = np.asarray(out.view(jnp.uint16))
    u2 = np.asarray(out2.view(jnp.uint16))
    assert np.array_equal(u1, u2), f"non-deterministic at rows={rows}"
    assert np.all(u1 == u1[0:1]), f"rank mismatch at rows={rows}"

    ref = np.sum(np.asarray(x, dtype=np.float32), axis=0)
    got = np.asarray(out[0], dtype=np.float32)
    cos = float(np.dot(ref.ravel(), got.ravel()) / (np.linalg.norm(ref) * np.linalg.norm(got)))
    rel_l2 = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
    assert cos > 0.998, f"low cosine {cos} at rows={rows}"
    assert rel_l2 < 0.06, f"high rel_l2 {rel_l2} at rows={rows}"
print("INTERPRET_FP8_PARITY_OK")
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
    assert "INTERPRET_FP8_PARITY_OK" in proc.stdout


def test_hier_3stage_fp8_wire_tpu7x_mlir_export_11_buckets_and_fallbacks() -> None:
    """Verify TPU7x Mosaic lowering across all 11 decode buckets T=144..912 + fallbacks."""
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

    def _export_mlir(rows: int, *, use_fp8: bool, zc_env: str = "1") -> str:
        old = os.environ.get("TPU_SMALL_ALL_REDUCE_HIER3_ZEROCOPY")
        os.environ["TPU_SMALL_ALL_REDUCE_HIER3_ZEROCOPY"] = zc_env
        try:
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
                            use_fp8_wire=use_fp8,
                        )[None],
                        mesh=mesh,
                        in_specs=(P("tp"), P("tp")),
                        out_specs=P("tp"),
                        check_vma=False,
                    )
                )
                return jax.export.export(fn, platforms=("tpu",))(x, rank).mlir_module()
        finally:
            if old is None:
                os.environ.pop("TPU_SMALL_ALL_REDUCE_HIER3_ZEROCOPY", None)
            else:
                os.environ["TPU_SMALL_ALL_REDUCE_HIER3_ZEROCOPY"] = old

    # All 11 target decode buckets T=144..912 emit single-shot _zc_fp8_ kernel.
    for rows in (144, 432, 448, 512, 576, 640, 648, 688, 720, 800, 912):
        mlir = _export_mlir(rows, use_fp8=True)
        assert f"small_all_reduce_hier_3stage_zc_fp8_n16_g4_r{rows}" in mlir

    # Non-multiple-of-8 rows (e.g. T=9) and >912 (T=920) fall back cleanly to BF16.
    mlir_r9 = _export_mlir(9, use_fp8=True, zc_env="1")
    assert "small_all_reduce_hier_3stage_zc_n16_g4_r9" in mlir_r9
    assert "zc_fp8" not in mlir_r9

    mlir_r920 = _export_mlir(920, use_fp8=True, zc_env="1")
    assert "small_all_reduce_hier_3stage_n16_g4_r920_c" in mlir_r920
    assert "zc_fp8" not in mlir_r920


def test_small_all_reduce_op_fp8_routing_guards() -> None:
    """Verify routed-only excludes packed_ar/attention/DSpark and min_rows=128 hits T=144."""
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

# Minimal torch & vllm_torchtpu stubs to exercise real small_all_reduce_op logic.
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
ep_mod.EP_AXIS_NAME = "model"
ep_mod.build_ep_mesh = lambda: None
ep_mod.ep_mesh_index = lambda: 0
ep_mod.get_ep_group = lambda: None
sys.modules["vllm_torchtpu.distributed.ep_mesh"] = ep_mod

sjo_mod = types.ModuleType("vllm_torchtpu.distributed.sharded_jax_op")
sjo_mod.sharded_jax_op = lambda *a, **k: None
sys.modules["vllm_torchtpu.distributed.sharded_jax_op"] = sjo_mod

log_mod = types.ModuleType("vllm_torchtpu.logger")
import logging
log_mod.init_logger = logging.getLogger
sys.modules["vllm_torchtpu.logger"] = log_mod

from vllm_torchtpu.distributed import small_all_reduce_op as op

calls = []
op._AR_OP = lambda x, r: (calls.append(("bf16", x.shape[0])), "bf16")[1]
op._AR_FP8_OP = lambda x, r: (calls.append(("fp8", x.shape[0])), "fp8")[1]
op._RANK = 0
op._CORES = 16
op._MESH_RANKS = tuple(range(16))
op.MIN_ROWS = 0
op.MAX_ROWS = 640
ranks = list(range(16))
fallback = lambda x: (calls.append(("xla", x.shape[0])), "xla")[1]

# 1. mode=off: both routed and non-routed stay BF16
op.FP8_WIRE_MODE = "off"
op.FP8_WIRE_MIN_ROWS = 128
assert op.all_reduce_routed(_FakeTensor(144)) is None
assert op.all_reduce_or(_FakeTensor(144), ranks, fallback) == "bf16"

# 2. mode=routed, min_rows=128: routed fires at T=144 (accuracy gate!) & T=576;
#    packed_ar / attention (all_reduce_or) stays BF16; T=72 & T=9 stay BF16;
#    DSpark (allow_small_all_reduce) stays BF16 even for routed!
op.FP8_WIRE_MODE = "routed"
op.FP8_WIRE_MIN_ROWS = 128
assert op.all_reduce_routed(_FakeTensor(144), ranks=ranks) == "fp8"
assert op.all_reduce_routed(_FakeTensor(144), ranks=list(range(8))) is None  # DP>1 guard
assert op.all_reduce_routed(_FakeTensor(576), ranks=ranks) == "fp8"
assert op.all_reduce_routed(_FakeTensor(72)) is None
assert op.all_reduce_routed(_FakeTensor(145)) is None  # not multiple of 8
assert op.all_reduce_or(_FakeTensor(144), ranks, fallback) == "bf16"
assert op.all_reduce_or(_FakeTensor(576), ranks, fallback) == "bf16"
with op.allow_small_all_reduce(max_rows=576):
    assert op.all_reduce_routed(_FakeTensor(576)) is None
    assert op.all_reduce_or(_FakeTensor(576), ranks, fallback) == "bf16"

# 3. mode=all: both routed and non-routed fire FP8 >= 128, but DSpark stays BF16!
op.FP8_WIRE_MODE = "all"
assert op.all_reduce_routed(_FakeTensor(144)) == "fp8"
assert op.all_reduce_or(_FakeTensor(144), ranks, fallback) == "fp8"
assert op.all_reduce_or(_FakeTensor(72), ranks, fallback) == "bf16"
with op.allow_small_all_reduce(max_rows=576):
    assert op.all_reduce_or(_FakeTensor(576), ranks, fallback) == "bf16"

print("ROUTING_BEHAVIOR_OK")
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
    assert "ROUTING_BEHAVIOR_OK" in proc.stdout

    model_path = _SRC_ROOT / "vllm_torchtpu" / "models" / "ergo" / "model.py"
    mtext = model_path.read_text(encoding="utf-8")
    assert "self._tp_all_reduce(torch.cat([routed, shared], dim=0))" in mtext
    assert "self._tp_all_reduce(routed, routed=True)" in mtext
    assert "small_all_reduce_op.all_reduce_routed(" in mtext
