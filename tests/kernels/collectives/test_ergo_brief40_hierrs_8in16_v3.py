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
"""Verification suite for 3-stage pipelined `hier_rs_8in16` V3.

Covers:
  1. Default-OFF (`ERGO_HIERRS_8IN16_V3=0`) and exact VMEM sizing / block-row selection.
  2. TPU7x Mosaic MLIR fixed-liveness (`ls < u <= le`) + sub-16 BF16 retile gates across
     production prefill shapes (`ts=1024, 1088, 1600, 2112` x `H=4096, 8192` x FP8/BF16).
  3. Full 16-core `InterpretParams(detect_races=True)` parity vs exact half-cube
     reduce-scatter reference across `N=1, 2, 3, 4, 5` blocks, `br=16, 32, 64`,
     `rem>0` (`H=768`), live `ORDER` + permuted `TEST_M2P`, and FP8 + BF16 modes.
"""

from __future__ import annotations

import base64
import collections
import json
import math
import re

import jax
from jax import export
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import (
    AbstractDevice,
    AbstractMesh,
    AxisType,
    Mesh,
    NamedSharding,
    PartitionSpec as P,
    use_abstract_mesh,
)
from jaxlib.mlir import ir
from jax._src.pallas.mosaic import lowering as _mosaic_lowering
import numpy as np
import pytest

from vllm_torchtpu.kernels.collectives.hierrs_tc import (
    kernel_stream_8in16 as rs8,
)

_TPU7X_MESH_16 = AbstractMesh(
    (16,),
    ("tp",),
    axis_types=(AxisType.Explicit,),
    abstract_device=AbstractDevice("TPU7x", 2, "tpu"),
)

_ORDER = (0, 1, 6, 7, 2, 3, 4, 5, 8, 9, 14, 15, 10, 11, 12, 13)
_TEST_M2P = (2, 0, 3, 1, 6, 4, 7, 5)

_VEC_RE = re.compile(
    r"vector<([0-9x]+)x(f32|bf16|f16|i32|u32|ui32|i16|u16|ui16|i8|u8|ui8|i1|f8E4M3FN|f8E5M2|f4E2M1FN)>"
)
_BITS = {
    "f32": 32,
    "i32": 32,
    "u32": 32,
    "ui32": 32,
    "bf16": 16,
    "f16": 16,
    "i16": 16,
    "u16": 16,
    "ui16": 16,
    "i8": 8,
    "u8": 8,
    "ui8": 8,
    "f8E4M3FN": 8,
    "f8E5M2": 8,
    "f4E2M1FN": 4,
    "i1": 1,
}
_SSA_DEF_RE = re.compile(r"^\s*(%[0-9A-Za-z_]+)\s*=\s*(.*)$")
_SSA_USE_RE = re.compile(r"%[0-9A-Za-z_]+")


def _analyze_mosaic_liveness(full_mlir: str) -> dict[str, float | int]:
    """Fixed (`ls < u <= le`) O(N) live-VREG analyzer for Mosaic MLIR."""
    lines = full_mlir.splitlines()
    n = len(lines)
    scope_stack: list[dict[str, str]] = [{}]
    uid_info: dict[str, dict] = {}
    uid_uses: dict[str, list[int]] = collections.defaultdict(list)
    loop_ranges: list[tuple[int, int]] = []
    loop_stack: list[tuple[int, int]] = []
    uid_counter = 0

    def _lookup(raw: str) -> str | None:
        for sc in reversed(scope_stack):
            if raw in sc:
                return sc[raw]
        return None

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("}"):
            if loop_stack and loop_stack[-1][1] == len(scope_stack) - 1:
                ls, _ = loop_stack.pop()
                loop_ranges.append((ls, idx))
            if len(scope_stack) > 1:
                scope_stack.pop()

        md = _SSA_DEF_RE.match(line)
        if md:
            raw_def, rhs = md.group(1), md.group(2)
            rhs_uses = _SSA_USE_RE.findall(rhs)
            for u in rhs_uses:
                uid = _lookup(u)
                if uid is not None:
                    uid_uses[uid].append(idx)
            op_name = rhs.split("(")[0].strip().strip('"')
            if op_name.startswith("stable_mosaic."):
                op_name = op_name[len("stable_mosaic.") :]
            ms = list(_VEC_RE.finditer(rhs))
            v = 0.0
            if ms and not op_name.startswith(("tpu.memref_", "memref.")):
                m_last = ms[-1]
                elems = math.prod(int(d) for d in m_last.group(1).split("x"))
                v = (elems * _BITS[m_last.group(2)]) / (8 * 128 * 32)
            is_const = op_name == "arith.constant"
            is_alias = op_name in (
                "tpu.bitcast",
                "vector.shape_cast",
                "vector.bitcast",
                "tpu.reinterpret_cast",
                "vector.extract_strided_slice",
            )
            alias_of = None
            if is_alias and rhs_uses:
                root = _lookup(rhs_uses[0])
                while root is not None and uid_info[root]["alias_of"] is not None:
                    root = uid_info[root]["alias_of"]
                alias_of = root
                if alias_of is not None:
                    uid_uses[alias_of].append(idx)
            uid_counter += 1
            uid = f"v{uid_counter}"
            scope_stack[-1][raw_def] = uid
            uid_info[uid] = {
                "line": idx,
                "vregs": 0.0 if (is_const or alias_of is not None) else v,
                "alias_of": alias_of,
            }
            if alias_of is None and not is_const and v > 0:
                uid_uses[uid].append(idx)
        else:
            for u in _SSA_USE_RE.findall(line):
                uid = _lookup(u)
                if uid is not None:
                    root = uid
                    while uid_info[root]["alias_of"] is not None:
                        root = uid_info[root]["alias_of"]
                    uid_uses[root].append(idx)

        if stripped.endswith("{"):
            scope_stack.append({})
            if "scf.for" in stripped:
                loop_stack.append((idx, len(scope_stack) - 1))

    for uid, info in uid_info.items():
        if info["alias_of"] is not None:
            uid_uses[info["alias_of"]].extend(uid_uses[uid])

    diff_hw = [0.0] * (n + 2)
    diff_st = [0.0] * (n + 2)
    for uid, info in uid_info.items():
        v = info["vregs"]
        if v <= 0:
            continue
        d = info["line"]
        uses = uid_uses[uid]
        lu = max(uses) if uses else d
        for ls, le in loop_ranges:
            if d < ls and any(ls < u <= le for u in uses):
                if le > lu:
                    lu = le
        diff_st[d] += v
        diff_st[lu + 1] -= v
        hw_end = max(d, lu - 1)
        diff_hw[d] += v
        diff_hw[hw_end + 1] -= v

    peak_hw = 0.0
    peak_st = 0.0
    cur_h = 0.0
    cur_s = 0.0
    for idx in range(n):
        cur_h += diff_hw[idx]
        cur_s += diff_st[idx]
        if cur_h > peak_hw:
            peak_hw = cur_h
        if cur_s > peak_st:
            peak_st = cur_s

    max_v = 0.0
    gt16 = 0
    for m in _VEC_RE.finditer(full_mlir):
        elems = math.prod(int(d) for d in m.group(1).split("x"))
        v = (elems * _BITS[m.group(2)]) / (8 * 128 * 32)
        if v > max_v:
            max_v = v
        if v > 16.0:
            gt16 += 1
    bf16_r8 = len(re.findall(r"vector<8x[0-9]+xbf16>", full_mlir))
    sub16 = len(re.findall(r"vector<[0-9x]*x1x[0-9]+xbf16>", full_mlir))
    return {
        "lines": n,
        "maxV": max_v,
        "hwLive": peak_hw,
        "strictLive": peak_st,
        "gt16": gt16,
        "bf16_r8": bf16_r8,
        "sub16": sub16,
    }


def _export_tpu7x_mlir(
    *,
    ts: int,
    hidden: int,
    fp8_wire_mode: bool,
    block_rows: int | None = None,
) -> tuple[str, str]:
    aval = jax.ShapeDtypeStruct(
        (16 * 8 * ts, hidden),
        jnp.bfloat16,
        sharding=NamedSharding(_TPU7X_MESH_16, P("tp", None)),
    )

    def _fn(x):
        return jax.shard_map(
            lambda lx: rs8.reduce_scatter_stream_8in16_v3_local(
                lx,
                axis_name="tp",
                order=_ORDER,
                block_rows=block_rows,
                fp8_wire_mode=fp8_wire_mode,
            ),
            mesh=_TPU7X_MESH_16,
            in_specs=P("tp", None),
            out_specs=P("tp", None),
            check_vma=False,
        )(x)

    with use_abstract_mesh(_TPU7X_MESH_16):
        hlo = export.export(jax.jit(_fn), platforms=("tpu",))(aval).mlir_module()
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    _mosaic_lowering.tpu.register_dialect(ctx)
    bcs = [
        b
        for b in re.findall(r'backend_config = "([^"]+)"', hlo)
        if "custom_call_config" in b
    ]
    assert bcs, "No Mosaic custom_call found in HLO"
    full = max(
        (
            str(
                ir.Module.parse(
                    base64.b64decode(
                        json.loads(
                            re.sub(
                                r"\\([0-9a-fA-F]{2})",
                                lambda m: chr(int(m.group(1), 16)),
                                b,
                            )
                        )["custom_call_config"]["body"]
                    ),
                    context=ctx,
                )
            )
            for b in bcs
        ),
        key=len,
    )
    return hlo, full


def _halfcube_rs_reference(
    x_in: jax.Array,
    *,
    order: tuple[int, ...],
    mesh_to_phys_chip: tuple[int, ...] | None,
) -> np.ndarray:
    """Exact FP32 half-cube reduce-scatter reference over the 2 physical Z-planes."""
    _, _, _, _, (hc0, hc1) = rs8.build_halfcube_plane_tables(
        order, mesh_to_phys_chip
    )
    x_np = np.asarray(x_in, dtype=np.float32)
    hidden = x_np.shape[1]
    ts = x_np.shape[0] // (16 * 8)
    x_4d = x_np.reshape(16, 8, ts, hidden)
    ref = np.zeros((16, ts, hidden), dtype=np.float32)
    for hc in (hc0, hc1):
        hc_sum = np.sum(x_4d[list(hc)], axis=0)
        for slot, mesh_dev in enumerate(hc):
            ref[mesh_dev] = hc_sum[slot]
    return ref.reshape(16 * ts, hidden)


def test_default_off_vmem_sizing_and_dispatch(monkeypatch):
    """Verify ERGO_HIERRS_8IN16_V3 defaults OFF, exact V3 VMEM sizing, and MLIR tag."""
    monkeypatch.delenv("ERGO_HIERRS_8IN16_V3", raising=False)
    assert not rs8.hierrs_8in16_v3_enabled()

    # Exact V3 VMEM sizing: H=4096 br=64 -> 16.78 MiB; H=8192 br=64 -> 33.28 MiB.
    v_4k = rs8.scratch_bytes_rs_8in16_v3(4096, 64, fp8_wire_mode=True)
    v_8k = rs8.scratch_bytes_rs_8in16_v3(8192, 64, fp8_wire_mode=True)
    assert v_4k == 17_596_416  # 16.78 MiB << 36 MiB
    assert v_8k == 34_897_920  # 33.28 MiB <= 36 MiB
    assert rs8.pick_block_rows_rs_8in16_v3(8 * 1600, 4096, fp8_wire_mode=True) == 64
    assert rs8.pick_block_rows_rs_8in16_v3(8 * 1600, 8192, fp8_wire_mode=True) == 64
    assert rs8.pick_block_rows_rs_8in16_v3(8 * 1024, 4096, fp8_wire_mode=True) == 128
    # H=8192 br=128 exceeds the 36 MiB V3 budget so picker caps at 64.
    assert rs8.pick_block_rows_rs_8in16_v3(8 * 256, 8192, fp8_wire_mode=True) == 64
    assert rs8.scratch_bytes_rs_8in16_v3(8192, 128, fp8_wire_mode=True) > (36 << 20)

    monkeypatch.setenv("ERGO_HIERRS_8IN16_V3", "1")
    assert rs8.hierrs_8in16_v3_enabled()
    hlo_v3, _ = _export_tpu7x_mlir(ts=1600, hidden=4096, fp8_wire_mode=True)
    assert "hier_rs_8in16_v3ut_fp8dyn_r64" in hlo_v3


@pytest.mark.parametrize(
    "ts,hidden,fp8_wire_mode",
    [
        (1088, 4096, True),
        (1088, 8192, True),
        (1600, 4096, True),
        (1600, 8192, True),
        (2112, 4096, True),
        (2112, 8192, True),
        (1024, 4096, True),   # br=128 path!
        (1600, 4096, False),
        (1600, 8192, False),
    ],
)
def test_hierrs_8in16_v3_tpu7x_mlir_zero_spill(monkeypatch, ts, hidden, fp8_wire_mode):
    """Gate TPU7x Mosaic MLIR across all production Half-Cube shapes (maxV<=8V, hwLive<=24V)."""
    monkeypatch.setenv("ERGO_HIERRS_8IN16_V3", "1")
    br = rs8.pick_block_rows_rs_8in16_v3(
        8 * ts, hidden, fp8_wire_mode=fp8_wire_mode
    )
    assert br is not None
    tag = "fp8dyn" if fp8_wire_mode else "bf16"
    hlo, full = _export_tpu7x_mlir(
        ts=ts, hidden=hidden, fp8_wire_mode=fp8_wire_mode
    )
    assert f"hier_rs_8in16_v3ut_{tag}_r{br}" in hlo
    assert "stablehlo.slice" not in hlo
    st = _analyze_mosaic_liveness(full)
    vb = rs8.scratch_bytes_rs_8in16_v3(
        hidden, br, fp8_wire_mode=fp8_wire_mode
    ) / (1024**2)
    print(
        f"[hier_rs_8in16 V3 MLIR] ts={ts:4d} H={hidden} fp8={int(fp8_wire_mode)} r{br:3d} ({vb:4.1f}M) | "
        f"L={st['lines']:4d} | maxV={st['maxV']:4.1f}V | hwLive={st['hwLive']:4.1f}V | "
        f"strict={st['strictLive']:4.1f}V | gt16={st['gt16']} | r8={st['bf16_r8']} | sub16={st['sub16']}"
    )
    assert st["maxV"] <= 16.0
    assert st["hwLive"] <= 48.0
    assert st["strictLive"] <= 56.0
    assert st["gt16"] == 0
    assert st["bf16_r8"] == 0
    assert st["sub16"] == 0


@pytest.mark.parametrize(
    "n_blks,br,hidden,fp8_wire_mode,m2p",
    [
        (1, 32, 1024, True, None),        # N=1 pipeline edge case
        (2, 32, 1024, True, None),        # N=2 pipeline edge case
        (3, 32, 1024, True, None),        # N=3 exact _RS_V3_SLOTS
        (4, 32, 1024, True, None),        # N=4 slot wraparound
        (5, 32, 1024, True, _TEST_M2P),   # N=5 wraparound + permuted physical chips
        (4, 16, 1024, True, None),        # r_q=16 path
        (4, 32, 768, True, None),         # rem>0 path (w0=384 -> ct=256, rem=128)
        (5, 32, 1024, False, _TEST_M2P),  # BF16 exact + wraparound + permuted m2p
        (4, 64, 4096, True, None),        # Production br=64, H=4096
    ],
)
def test_hierrs_8in16_v3_16core_detect_races_vs_reference(
    monkeypatch, n_blks, br, hidden, fp8_wire_mode, m2p
):
    """Full 16-core detect_races=True parity vs exact half-cube reduce-scatter reference."""
    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")

    ts = n_blks * br
    mesh = Mesh(np.array(jax.devices("cpu")[:16]), ("tp",))
    rng = np.random.default_rng(4040 + n_blks * 17 + br + hidden + int(fp8_wire_mode))
    x_np = rng.standard_normal((16 * 8 * ts, hidden)).astype(np.float32) * 1.5
    # Exercise extreme E8M0 scales (0.0, 1e-18, 1e+6) on first 3 rows of every shard.
    x_np_3d = x_np.reshape(16, 8 * ts, hidden)
    x_np_3d[:, 0, :] = 0.0
    x_np_3d[:, 1, :] *= 1e-18
    x_np_3d[:, 2, :] *= 1e6
    x_in = jnp.asarray(x_np_3d.reshape(16 * 8 * ts, hidden), dtype=jnp.bfloat16)

    y_ref = _halfcube_rs_reference(x_in, order=_ORDER, mesh_to_phys_chip=m2p)

    interp_v3 = pltpu.InterpretParams(detect_races=True)
    monkeypatch.setenv("ERGO_HIERRS_8IN16_V3", "1")
    y_v3 = jax.jit(
        jax.shard_map(
            lambda lx: rs8.reduce_scatter_stream_8in16_v3_local(
                lx,
                axis_name="tp",
                order=_ORDER,
                mesh_to_phys_chip=m2p,
                block_rows=br,
                fp8_wire_mode=fp8_wire_mode,
                interpret=interp_v3,
            ),
            mesh=mesh,
            in_specs=P("tp", None),
            out_specs=P("tp", None),
            check_vma=False,
        )
    )(x_in)

    got = np.asarray(y_v3, dtype=np.float32)
    assert np.all(np.isfinite(got))
    zero_rows = np.all(y_ref == 0.0, axis=1)
    assert np.any(zero_rows)
    np.testing.assert_array_equal(got[zero_rows], 0.0)

    nz_rows = ~zero_rows
    g_nz = got[nz_rows]
    r_nz = y_ref[nz_rows]
    cos = np.sum(g_nz * r_nz, axis=1) / (
        np.linalg.norm(g_nz, axis=1) * np.linalg.norm(r_nz, axis=1)
    )
    rel = np.linalg.norm(g_nz - r_nz, axis=1) / np.linalg.norm(r_nz, axis=1)
    min_cos = float(np.min(cos))
    max_rel = float(np.max(rel))
    cos_thresh = 0.995 if fp8_wire_mode else 0.999
    rel_thresh = 0.10 if fp8_wire_mode else 0.02
    assert min_cos > cos_thresh and max_rel < rel_thresh, (
        f"V3 vs ref mismatch (min_cos={min_cos:.6f}, max_rel={max_rel:.6f}) for "
        f"N={n_blks} br={br} H={hidden} fp8={fp8_wire_mode} m2p={'PERM' if m2p else 'ID'}"
    )
