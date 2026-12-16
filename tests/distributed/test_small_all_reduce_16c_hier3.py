"""Unit tests for opt-in 16-core hier_3stage small_all_reduce on TPU7x 2x2x2."""
from __future__ import annotations

import json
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


def test_dispatch_form_16_cores_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    hidden = 8192
    # Default: preserves existing hier_2stage on 16 cores.
    assert ar.FORM_16 == "hier_2stage"
    for rows in (9, 36, 72, 144, 216, 432, 576):
        assert ar.dispatch_form_for(rows, hidden, 2, 16) == "hier_2stage"
    assert ar.dispatch_form_for(1, hidden, 2, 16) == "oneshot"

    # Opt-in hier_3stage.
    monkeypatch.setattr(ar, "FORM_16", "hier_3stage")
    for rows in (9, 36, 72, 144, 216, 432, 576):
        assert ar.dispatch_form_for(rows, hidden, 2, 16) == "hier_3stage"
    assert ar.dispatch_form_for(1, hidden, 2, 16) == "oneshot"

    # Opt-in auto switches at HIER_3STAGE_MIN_ROWS_16 (48).
    monkeypatch.setattr(ar, "FORM_16", "auto")
    assert ar.dispatch_form_for(9, hidden, 2, 16) == "hier_2stage"
    assert ar.dispatch_form_for(47, hidden, 2, 16) == "hier_2stage"
    assert ar.dispatch_form_for(48, hidden, 2, 16) == "hier_3stage"
    assert ar.dispatch_form_for(144, hidden, 2, 16) == "hier_3stage"
    assert ar.dispatch_form_for(576, hidden, 2, 16) == "hier_3stage"

    # Non-16-core dispatch untouched.
    assert ar.dispatch_form_for(9, hidden, 2, 8) == "twoshot"
    assert ar.dispatch_form_for(72, hidden, 2, 8) == "hier_2stage"


def test_hier_3stage_16_cores_interpret_with_s6_reuse() -> None:
    script = _REPO_ROOT / "tests" / "distributed" / "small_ar_interpret_check.py"
    env = dict(os.environ, JAX_PLATFORMS="cpu", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    env["PYTHONPATH"] = str(_SRC_ROOT)
    env.pop("XLA_FLAGS", None)
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--cores",
            "16",
            "--forms",
            "hier_3stage",
            "--rows",
            "9,72",
            "--hidden",
            "2048",
            "--rank-operand",
            "1",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, (proc.stdout[-2000:], proc.stderr[-2000:])
    lines = [json.loads(s) for s in proc.stdout.splitlines() if s.startswith("{")]
    assert len(lines) == 2
    assert all(r["ok"] and r["det"] and r["same_all_cores"] for r in lines)


def test_hier_3stage_tile_plan_vmem_bounds() -> None:
    hidden, itemsize, G = 8192, 2, 4
    # All rows <= 576 stay single-shot (bit-identical to untiled c1ee9bf).
    for rows in (1, 9, 36, 72, 144, 216, 288, 384, 432, 512, 576):
        assert ar._hier_3stage_tile_plan(rows, hidden, itemsize, G) == (1, rows, 0)

    # c=72 (T=648) -> 3x216 (25.31 MiB), c=80 (T=720) -> 2x360 (42.19 MiB),
    # T=768 -> 2x384 (45.00 MiB).
    assert ar._hier_3stage_tile_plan(648, hidden, itemsize, G) == (3, 216, 0)
    assert ar._hier_3stage_tile_plan(720, hidden, itemsize, G) == (2, 360, 0)
    assert ar._hier_3stage_tile_plan(768, hidden, itemsize, G) == (2, 384, 0)

    # Non-divisible prime*8 rows (e.g. 584 = 8*73) pad cleanly into 2 chunks <= 46 MiB.
    n_chunks, chunk_rows, pad_rows = ar._hier_3stage_tile_plan(584, hidden, itemsize, G)
    assert n_chunks == 2 and chunk_rows == 296 and pad_rows == 8
    assert n_chunks * chunk_rows == 584 + pad_rows
    tiled_vmem = (7 * G + 2) * chunk_rows * hidden * itemsize // G
    assert tiled_vmem <= ar.HIER_3STAGE_TILED_MAX_BYTES


def test_hier_3stage_16_cores_row_tiled_interpret_race_free() -> None:
    """Exercise grid=(n_chunks,) multi-chunk barrier + DMA path in Pallas TPU
    interpret mode on 16 virtual cores (both exact-divisible and padded, with
    rank_operand=True matching the torch bridge)."""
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

# Patch pl.pallas_call to run in TPU interpret mode with race detection.
_orig_pallas_call = pl.pallas_call
def _interp_call(*args, **kwargs):
    kwargs["interpret"] = pltpu.InterpretParams(detect_races=True)
    return _orig_pallas_call(*args, **kwargs)
pl.pallas_call = _interp_call

# Force multi-chunk tiling on small rows (hidden=2048, bf16):
# single-shot factor = 5.5 * 4096 B = 22528 B/row -> threshold 20 rows = 450 KiB.
# tiled factor = 7.5 * 4096 B = 30720 B/row -> max_chunk = 16 rows -> 491 KiB.
ar.HIER_3STAGE_SINGLE_SHOT_MAX_BYTES = 20 * 22528
ar.HIER_3STAGE_TILED_MAX_BYTES = 16 * 30720

mesh = Mesh(np.array(jax.devices()[:16]), ("tp",))
ranks = jnp.arange(16, dtype=jnp.int32)[:, None]

for rows, expect_chunks, expect_pad in [(32, 2, 0), (48, 3, 0), (25, 2, 7)]:
    plan = ar._hier_3stage_tile_plan(rows, 2048, 2, 4)
    assert plan[0] == expect_chunks and plan[2] == expect_pad, (rows, plan)
    rng = np.random.default_rng(100 + rows)
    x_np = rng.standard_normal((16, rows, 2048)).astype(np.float32)
    x = jnp.asarray(x_np, dtype=jnp.bfloat16)
    ref = jnp.sum(x.astype(jnp.float32), axis=0)

    def run(xs, rs):
        return jax.shard_map(
            lambda blk, r: ar.small_all_reduce(
                blk[0], num_cores=16, axis="tp", rank=r[0], form="hier_3stage"
            )[None],
            mesh=mesh,
            in_specs=(P("tp"), P("tp")),
            out_specs=P("tp"),
            check_vma=False,
        )(xs, rs)

    out1 = jax.jit(run)(x, ranks)
    out2 = jax.jit(run)(x, ranks)
    out1_np = np.asarray(out1, dtype=np.float32)
    out2_np = np.asarray(out2, dtype=np.float32)
    assert np.array_equal(out1_np, out2_np), f"non-deterministic for rows={rows}"
    for c in range(1, 16):
        assert np.array_equal(out1_np[0], out1_np[c]), f"core mismatch rows={rows}"
    diff = out1_np[0] - np.asarray(ref, dtype=np.float32)
    snr = 10.0 * np.log10(np.sum(np.asarray(ref) ** 2) / max(np.sum(diff ** 2), 1e-12))
    assert snr > 44.0, f"low SNR {snr:.2f} dB for rows={rows}"
    print(f"OK rows={rows} plan={plan} snr={snr:.2f}dB")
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
    assert "OK rows=32" in proc.stdout
    assert "OK rows=48" in proc.stdout
    assert "OK rows=25" in proc.stdout
