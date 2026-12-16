"""Unit tests for opt-in zero-copy single-shot 16-core hier_3stage small_all_reduce."""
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
    ]:
        if pkg_name not in sys.modules:
            mod = types.ModuleType(pkg_name)
            mod.__path__ = [str(pkg_path)]
            sys.modules[pkg_name] = mod


_ensure_stubs()

from vllm_torchtpu.distributed.small_collectives import all_reduce as ar  # noqa: E402


def test_hier_3stage_zerocopy_vmem_plan_single_shot_up_to_768() -> None:
    hidden, itemsize, G = 8192, 2, 4
    # Default off leaves existing tile plan untouched.
    assert not ar._hier_3stage_zerocopy()
    assert ar._hier_3stage_tile_plan(616, hidden, itemsize, G, zerocopy=False)[0] == 2
    assert ar._hier_3stage_tile_plan(648, hidden, itemsize, G, zerocopy=False) == (3, 216, 0)

    # Zero-copy cuts VMEM 5.5x -> 4.0x: single-shot all the way through T=768 (48.0 MiB)!
    for rows in (1, 9, 72, 144, 288, 384, 432, 448, 480, 512, 544, 576, 616, 648, 720, 768):
        assert ar._hier_3stage_tile_plan(rows, hidden, itemsize, G, zerocopy=True) == (1, rows, 0)
        single_bytes = (7 * G + 4) * rows * hidden * itemsize // (2 * G)
        assert single_bytes <= ar.HIER_3STAGE_SINGLE_SHOT_MAX_BYTES

    # Larger batches (e.g. 832 = 52 MiB) still tile cleanly under 46 MiB.
    n_chunks, chunk_rows, pad_rows = ar._hier_3stage_tile_plan(832, hidden, itemsize, G, zerocopy=True)
    assert n_chunks == 2 and chunk_rows == 416 and pad_rows == 0
    tiled_bytes = (11 * G + 4) * chunk_rows * hidden * itemsize // (2 * G)
    assert tiled_bytes <= ar.HIER_3STAGE_TILED_MAX_BYTES


def test_hier_3stage_zerocopy_16c_interpret_bit_exact_and_race_free() -> None:
    """Verify 0-ULP bitwise identity vs stock hier_3stage AND detect_races=True on 16 cores."""
    code = r"""
import os, sys, types
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=16"
os.environ["JAX_PLATFORMS"] = "cpu"
src = os.environ["PYTHONPATH"]
for pkg, rel in [
    ("vllm_torchtpu", "vllm_torchtpu"),
    ("vllm_torchtpu.distributed", "vllm_torchtpu/distributed"),
    ("vllm_torchtpu.distributed.small_collectives", "vllm_torchtpu/distributed/small_collectives"),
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

def run_both(rows, force_tiled=False):
    if force_tiled:
        # 4.0 * 4096 = 16384 B/row -> threshold 20 rows forces 2x16 / 2x16(pad) tiled path
        ar.HIER_3STAGE_SINGLE_SHOT_MAX_BYTES = 20 * 16384
        ar.HIER_3STAGE_TILED_MAX_BYTES = 16 * 24576
    else:
        ar.HIER_3STAGE_SINGLE_SHOT_MAX_BYTES = 50 * 1024 * 1024
        ar.HIER_3STAGE_TILED_MAX_BYTES = 46 * 1024 * 1024

    rng = np.random.default_rng(700 + rows + (1 if force_tiled else 0))
    x = jnp.asarray(rng.standard_normal((16, rows, 2048)).astype(np.float32), dtype=jnp.bfloat16)

    def make_fn(zc_flag):
        def fn(xs, rs):
            os.environ["TPU_SMALL_ALL_REDUCE_HIER3_ZEROCOPY"] = zc_flag
            return jax.shard_map(
                lambda blk, r: ar.small_all_reduce(
                    blk[0], num_cores=16, axis="tp", rank=r[0], form="hier_3stage"
                )[None],
                mesh=mesh,
                in_specs=(P("tp"), P("tp")),
                out_specs=P("tp"),
                check_vma=False,
            )(xs, rs)
        return jax.jit(fn)

    out_ref = make_fn("0")(x, ranks)
    out_zc1 = make_fn("1")(x, ranks)
    out_zc2 = make_fn("1")(x, ranks)
    assert np.array_equal(np.asarray(out_zc1.view(jnp.uint16)), np.asarray(out_zc2.view(jnp.uint16)))
    assert np.array_equal(np.asarray(out_zc1.view(jnp.uint16)), np.asarray(out_ref.view(jnp.uint16)))
    for c in range(1, 16):
        assert np.array_equal(np.asarray(out_zc1[0].view(jnp.uint16)), np.asarray(out_zc1[c].view(jnp.uint16)))
    print(f"BIT_EXACT_OK rows={rows} tiled={force_tiled}")

for r in (9, 72):
    run_both(r, force_tiled=False)
for r in (32, 25):
    run_both(r, force_tiled=True)
"""
    env = dict(os.environ, JAX_PLATFORMS="cpu", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    env["PYTHONPATH"] = str(_SRC_ROOT)
    env.pop("XLA_FLAGS", None)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, (proc.stdout[-2000:], proc.stderr[-2000:])
    assert "BIT_EXACT_OK rows=9 tiled=False" in proc.stdout
    assert "BIT_EXACT_OK rows=72 tiled=False" in proc.stdout
    assert "BIT_EXACT_OK rows=32 tiled=True" in proc.stdout
    assert "BIT_EXACT_OK rows=25 tiled=True" in proc.stdout


def test_hier_3stage_zerocopy_tpu7x_mosaic_export_all_buckets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full Mosaic TPU7x MLIR export for T=72..768 single-shot with NO_BOUNDS_CHECK=1."""
    import jax
    import jax.numpy as jnp
    from jax._src.mesh import AbstractDevice
    from jax.sharding import AbstractMesh, NamedSharding, PartitionSpec as P, use_abstract_mesh

    monkeypatch.setenv("TPU_SMALL_ALL_REDUCE_HIER3_ZEROCOPY", "1")
    monkeypatch.setenv("TPU_SMALL_COLLECTIVES_NO_BOUNDS_CHECK", "1")

    mesh = AbstractMesh(
        (16,),
        ("tp",),
        abstract_device=AbstractDevice(device_kind="TPU7x", num_cores=2, platform="tpu"),
    )
    tp_sharding = NamedSharding(mesh, P("tp"))
    rank = jax.ShapeDtypeStruct((16, 1), jnp.int32, sharding=tp_sharding)
    with use_abstract_mesh(mesh):
        for rows in (72, 288, 576, 616, 648, 688, 720, 768, 832):
            x = jax.ShapeDtypeStruct((16, rows, 8192), jnp.bfloat16, sharding=tp_sharding)
            fn = jax.jit(
                jax.shard_map(
                    lambda blk, r: ar.small_all_reduce(
                        blk[0], num_cores=16, axis="tp", rank=r[0], form="hier_3stage"
                    )[None],
                    mesh=mesh,
                    in_specs=(P("tp"), P("tp")),
                    out_specs=P("tp"),
                    check_vma=False,
                )
            )
            exp = jax.export.export(fn, platforms=("tpu",))(x, rank)
            mlir = exp.mlir_module()
            if rows <= 800:
                assert f"small_all_reduce_hier_3stage_zc_n16_g4_r{rows}" in mlir
            else:
                # rows > 800 cleanly falls back to stock tiled kernel (never windowed o_ref remote DMA).
                assert f"small_all_reduce_hier_3stage_n16_g4_r{rows}_c" in mlir
                assert f"small_all_reduce_hier_3stage_zc_n16_g4_r{rows}" not in mlir
