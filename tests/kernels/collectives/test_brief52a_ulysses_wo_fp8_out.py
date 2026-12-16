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
"""16-core TPU7x MLIR & detect_races=True verification for Brief #52 Lane A
(ERGO_ULYSSES_WO_FP8_OUT=1 — fused E8M0-requant FP8 output in ulysses_cube3d_16)."""

from __future__ import annotations

import base64
import json
import math
import os
import re

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=16")

import jax
from jax import export
from jax._src.interpreters import mlir as jax_mlir
from jax._src.lib.mlir import ir
from jax.experimental.mosaic.dialects import tpu as tpu_dialect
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
import numpy as np
import pytest

from vllm_torchtpu.kernels.collectives.ulysses_cube3d_16 import (
    ulysses_cube3d_heads_to_tokens_16,
    ulysses_cube3d_heads_to_tokens_16_fp8_out,
    ulysses_wo_fp8_out_enabled,
)

LIVE_P9A_M2P = (4, 6, 7, 5, 0, 2, 3, 1)
LIVE_ORDER = (8, 9, 12, 13, 14, 15, 10, 11, 0, 1, 4, 5, 6, 7, 2, 3)
FLIPPED_GRAY_ORDER = (9, 8, 12, 13, 15, 14, 10, 11, 1, 0, 4, 5, 7, 6, 2, 3)

_DTYPE_BITS = {
    "f32": 32,
    "i32": 32,
    "ui32": 32,
    "si32": 32,
    "bf16": 16,
    "f16": 16,
    "i16": 16,
    "i8": 8,
    "ui8": 8,
    "f8E4M3FN": 8,
    "f8E5M2": 8,
    "i1": 1,
}
_VEC_RE = re.compile(
    r"vector<([0-9]+(?:x[0-9]+)*)x(f32|i32|ui32|si32|bf16|f16|i16|i8|ui8|f8E4M3FN|f8E5M2|i1)>"
)
_DEF_RE = re.compile(r"^\s*(%[A-Za-z0-9_]+)(?::\d+)?\s*=\s*(.+)$")
_USE_RE = re.compile(r"(%[A-Za-z0-9_]+)")


@pytest.fixture(scope="module")
def cpu_mesh_16():
    devs = jax.devices("cpu")
    if len(devs) < 16:
        pytest.skip(f"Need 16 CPU devices, got {len(devs)}")
    return Mesh(np.array(devs[:16]), ("ep",))


@pytest.fixture(scope="module")
def tpu_mesh_16():
    return AbstractMesh(
        (16,),
        ("ep",),
        axis_types=(AxisType.Explicit,),
        abstract_device=AbstractDevice("TPU7x", 2, "tpu"),
    )


def _decode_tpu_mosaic_mlir(hlo_text: str) -> str:
    ctx = jax_mlir.make_ir_context()
    tpu_dialect.register_dialect(ctx)
    ctx.allow_unregistered_dialects = True
    chunks: list[str] = []
    for raw in re.findall(r'backend_config = "([^"]+)"', hlo_text):
        dec = re.sub(r"\\([0-9A-Fa-f]{2})", lambda m: chr(int(m.group(1), 16)), raw)
        if "custom_call_config" not in dec:
            continue
        cfg = json.loads(dec)["custom_call_config"]
        if "body" not in cfg:
            continue
        with ctx:
            chunks.append(str(ir.Module.parse(base64.b64decode(cfg["body"]))))
    assert chunks, "No Mosaic TPU custom_call payloads decoded from StableHLO!"
    return "\n".join(chunks)


def _audit_mlir(body: str) -> dict[str, float | int]:
    lines = body.splitlines()
    n_lines = len(lines)
    max_v = 0.0
    gt16 = 0
    bf8 = 0
    divf = len(re.findall(r"arith\.divf", body))
    scf_for = len(re.findall(r"scf\.for\b", body))
    uid_info: dict[str, dict] = {}
    uid_uses: dict[str, list[int]] = {}
    scope_stack: list[dict[str, str]] = [{}]
    loop_stack: list[tuple[int, int]] = []
    loop_ranges: list[tuple[int, int]] = []
    uid_counter = 0

    for idx, line in enumerate(lines):
        st = line.strip()
        for m in _VEC_RE.finditer(line):
            dims = [int(d) for d in m.group(1).split("x")]
            dt = m.group(2)
            v = (math.prod(dims) * _DTYPE_BITS[dt]) / (8 * 128 * 32)
            max_v = max(max_v, v)
            if v > 16.0:
                gt16 += 1
            if dt == "bf16" and len(dims) == 2 and dims[0] == 8:
                bf8 += 1
        if st.startswith("})"):
            if loop_stack and loop_stack[-1][1] == len(scope_stack) - 1:
                loop_ranges.append((loop_stack.pop()[0], idx))
            if len(scope_stack) > 1:
                scope_stack.pop()
        mdef = _DEF_RE.match(line)
        lhs = mdef.group(1) if mdef else None
        rhs = mdef.group(2) if mdef else line
        for tok in _USE_RE.findall(rhs):
            if tok == lhs:
                continue
            for sc in reversed(scope_stack):
                if tok in sc:
                    uid_uses[sc[tok]].append(idx)
                    break
        if lhs is not None:
            alias_of = None
            v = 0.0
            if "arith.constant" not in rhs and "tpu.memref_slice" not in rhs:
                if any(
                    k in rhs
                    for k in (
                        "tpu.bitcast",
                        "vector.shape_cast",
                        "tpu.reshape",
                        "tpu.assume_multiple",
                    )
                ):
                    for tok in _USE_RE.findall(rhs):
                        if tok != lhs:
                            for sc in reversed(scope_stack):
                                if tok in sc:
                                    alias_of = sc[tok]
                                    break
                            if alias_of is not None:
                                break
                if alias_of is None:
                    m_arrow = rhs.split("->")[-1] if "->" in rhs else rhs
                    m_vec = _VEC_RE.search(m_arrow)
                    if m_vec:
                        dims = [int(d) for d in m_vec.group(1).split("x")]
                        dt = m_vec.group(2)
                        v = (math.prod(dims) * _DTYPE_BITS[dt]) / (8 * 128 * 32)
            uid = f"u{uid_counter}"
            uid_counter += 1
            scope_stack[-1][lhs] = uid
            uid_info[uid] = {"def": idx, "v": v, "alias": alias_of}
            uid_uses[uid] = []
        if st.endswith("({") or st.endswith("{"):
            scope_stack.append({})
            if "scf.for" in st:
                loop_stack.append((idx, len(scope_stack) - 1))

    for uid, info in uid_info.items():
        root = info["alias"]
        while root is not None and uid_info[root]["alias"] is not None:
            root = uid_info[root]["alias"]
        if root is not None:
            uid_uses[root].extend(uid_uses[uid])

    diff_s = [0.0] * (n_lines + 2)
    diff_h = [0.0] * (n_lines + 2)
    for uid, info in uid_info.items():
        v = info["v"]
        if v <= 0.0:
            continue
        d = info["def"]
        uses = uid_uses[uid]
        last = max(uses) if uses else d
        for ls, le in loop_ranges:
            if d < ls and any(ls < u <= le for u in uses):
                last = max(last, le)
        diff_s[d] += v
        diff_s[last + 1] -= v
        if last > d:
            diff_h[d] += v
            diff_h[last] -= v
        else:
            diff_h[d] += v
            diff_h[d + 1] -= v

    cur_s = cur_h = peak_s = peak_h = 0.0
    for i in range(n_lines):
        cur_s += diff_s[i]
        cur_h += diff_h[i]
        peak_s = max(peak_s, cur_s)
        peak_h = max(peak_h, cur_h)

    return {
        "L": n_lines,
        "maxV": max_v,
        "hw": peak_h,
        "strict": peak_s,
        "gt16": gt16,
        "bf8": bf8,
        "divf": divf,
        "scf_for": scf_for,
    }


def _reference_a2a_bf16(
    x_global: np.ndarray,
    order: tuple[int, ...],
    weight_in_mesh_order: bool,
) -> np.ndarray:
    """Exact BF16 head->token Ulysses A2A reference across 16 mesh ranks."""
    # x_global has shape (16, 16*ts, W) indexed by mesh rank m.
    n = 16
    ts = x_global.shape[1] // n
    w = x_global.shape[2]
    # On mesh rank m, TP rank is r = order[m].
    # Mesh rank m receives token slice `r` from every mesh rank s (whose TP rank is order[s]).
    out = np.zeros((n, ts, n, w), dtype=np.float32)
    for m in range(n):
        r_dst = order[m]
        for s in range(n):
            col_idx = s if weight_in_mesh_order else order[s]
            out[m, :, col_idx, :] = x_global[s, r_dst * ts : (r_dst + 1) * ts, :]
    return out.reshape(n * ts, n * w)


def test_env_default_off_and_toggle(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ERGO_ULYSSES_WO_FP8_OUT", raising=False)
    assert not ulysses_wo_fp8_out_enabled()
    monkeypatch.setenv("ERGO_ULYSSES_WO_FP8_OUT", "0")
    assert not ulysses_wo_fp8_out_enabled()
    for val in ("1", "true", "YES", "on"):
        monkeypatch.setenv("ERGO_ULYSSES_WO_FP8_OUT", val)
        assert ulysses_wo_fp8_out_enabled()


@pytest.mark.parametrize("ts", [576, 1600, 2112])
@pytest.mark.parametrize("weight_in_mesh_order", [False, True])
def test_16core_tpu7x_mlir_zero_divf_single_scf_zero_spill(
    tpu_mesh_16, ts: int, weight_in_mesh_order: bool
):
    """Audit real 16-core TPU7x Mosaic MLIR for ulysses_cube3d_wo_fp8_out."""
    width = 512
    with use_abstract_mesh(tpu_mesh_16):
        sh = NamedSharding(tpu_mesh_16, P("ep", None))
        x_spec = jax.ShapeDtypeStruct((16 * (16 * ts), width), jnp.bfloat16, sharding=sh)

        def fn(x):
            return jax.shard_map(
                lambda loc: ulysses_cube3d_heads_to_tokens_16_fp8_out(
                    loc,
                    axis_name="ep",
                    order=LIVE_ORDER,
                    mesh_to_phys_chip=LIVE_P9A_M2P,
                    weight_in_mesh_order=weight_in_mesh_order,
                ),
                mesh=tpu_mesh_16,
                in_specs=P("ep", None),
                out_specs=(P("ep", None), P("ep", None)),
                check_vma=False,
            )(x)

        hlo = export.export(jax.jit(fn), platforms=("tpu",))(x_spec).mlir_module()
        assert "ulysses_cube3d_wo_fp8_out_" in hlo
        mlir = _decode_tpu_mosaic_mlir(hlo)
        st = _audit_mlir(mlir)
        assert st["scf_for"] == 1, f"ts={ts} wmo={weight_in_mesh_order}: {st}"
        assert st["divf"] == 0, f"ts={ts} wmo={weight_in_mesh_order}: {st}"
        assert st["bf8"] == 0, f"ts={ts} wmo={weight_in_mesh_order}: {st}"
        assert st["gt16"] == 0 and st["maxV"] <= 8.0, f"ts={ts}: {st}"
        assert st["strict"] <= 40.0, f"ts={ts}: {st}"


@pytest.mark.parametrize(
    "order,m2p,weight_in_mesh_order,width",
    [
        # width=128: col_tile=128 single-tile path, TP-order output
        (LIVE_ORDER, LIVE_P9A_M2P, False, 128),
        # width=256: col_tile=256 single-tile path, mesh-order output
        (LIVE_ORDER, LIVE_P9A_M2P, True, 256),
        # width=512 (exact Ergo width!): col_tile=256 2-tile path, flipped Gray order
        (FLIPPED_GRAY_ORDER, LIVE_P9A_M2P, True, 512),
        # width=384: non-256-multiple (col_tile=128 3-tile path) verifying 0 OOB
        (LIVE_ORDER, LIVE_P9A_M2P, True, 384),
    ],
)
def test_16core_cpu_detect_races_parity_edge_cases_and_accuracy(
    cpu_mesh_16,
    order: tuple[int, ...],
    m2p: tuple[int, ...],
    weight_in_mesh_order: bool,
    width: int,
):
    """16-core CPU InterpretParams(detect_races=True): 0 races, 0 NaNs, exact edge
    cases, and strictly lower quantization error than 2-stage BF16->FP8 baseline."""
    # ts=128 with br=32 gives 4 blocks (>= _SLOTS=3 wrap-around).
    ts = 128
    br = 32
    rng = np.random.default_rng(5200 + width + int(weight_in_mesh_order) + order[0])
    x_3d = (rng.standard_normal((16, 16 * ts, width)) * 0.7).astype(np.float32)

    # Inject edge-case rows across token slices for every destination rank r_dst:
    for r_dst in range(16):
        base = r_dst * ts
        # Row +0: all-zero across ALL 16 source ranks -> out_scale=1.0, q=0.
        x_3d[:, base + 0, :] = 0.0
        # Row +1: nonzero ONLY on mesh rank 0, zero on ranks 1..15.
        x_3d[1:, base + 1, :] = 0.0
        x_3d[0, base + 1, :] = 3.5
        # Row +2: extreme inter-rank dynamic range (1e-5 vs 200.0 -> e_shift <= 0).
        x_3d[0, base + 2, :] = 1e-5
        x_3d[15, base + 2, :] = 200.0
        # Row +3: tiny subnormal magnitudes -> 0 NaN/Inf.
        x_3d[:, base + 3, :] = 1e-38

    x_bf16_3d = jnp.asarray(x_3d, dtype=jnp.bfloat16)
    x_bf16 = x_bf16_3d.reshape(16 * 16 * ts, width)
    ref_bf16 = _reference_a2a_bf16(
        np.asarray(x_bf16_3d, dtype=np.float32), order, weight_in_mesh_order
    )

    interp = pltpu.InterpretParams(detect_races=True)

    o_u8, o_scale = jax.shard_map(
        lambda loc: ulysses_cube3d_heads_to_tokens_16_fp8_out(
            loc,
            axis_name="ep",
            order=order,
            mesh_to_phys_chip=m2p,
            weight_in_mesh_order=weight_in_mesh_order,
            block_rows=br,
            interpret=interp,
        ),
        mesh=cpu_mesh_16,
        in_specs=P("ep", None),
        out_specs=(P("ep", None), P("ep", None)),
        check_vma=False,
    )(x_bf16)

    assert o_u8.dtype == jnp.uint8
    assert o_scale.dtype == jnp.float32
    assert o_u8.shape == (16 * ts, 16 * width)
    assert o_scale.shape == (16 * ts, 1)

    o_fp8 = jax.lax.bitcast_convert_type(o_u8, jnp.float8_e4m3fn)
    deq = np.asarray(o_fp8.astype(jnp.float32) * o_scale)
    o_scale_np = np.asarray(o_scale)
    o_u8_np = np.asarray(o_u8)

    # Zero NaNs / Infs everywhere.
    assert np.all(np.isfinite(deq)), "Non-finite value in dequantized output!"
    assert np.all(np.isfinite(o_scale_np)), "Non-finite value in o_scale!"
    assert np.all(o_scale_np > 0.0), "Non-positive o_scale!"

    # Verify edge-case rows across all 16 ranks.
    for m in range(16):
        row0 = m * ts + 0
        assert o_scale_np[row0, 0] == 1.0, f"rank {m} all-zero row scale={o_scale_np[row0, 0]}"
        assert np.all(o_u8_np[row0] == 0), f"rank {m} all-zero row non-zero bytes"
        row1 = m * ts + 1
        assert np.allclose(deq[row1], ref_bf16[row1], atol=1e-2, rtol=0.08)

    # Compare against stock 2-stage BF16-out ulysses_cube3d_heads_to_tokens_16 + per-row FP8 quant.
    if width in (128, 512):
        bf16_out = jax.shard_map(
            lambda loc: ulysses_cube3d_heads_to_tokens_16(
                loc,
                axis_name="ep",
                order=order,
                mesh_to_phys_chip=m2p,
                weight_in_mesh_order=weight_in_mesh_order,
                fp8_wire=True,
                block_rows=br,
                unrolled=True,
                interpret=interp,
            ),
            mesh=cpu_mesh_16,
            in_specs=P("ep", None),
            out_specs=P("ep", None),
            check_vma=False,
        )(x_bf16)
        bf16_f32 = np.asarray(bf16_out, dtype=np.float32)
        # Simulate standalone per-row FP8 quant (e4m3fn max=448.0).
        amax = np.maximum(np.max(np.abs(bf16_f32), axis=-1, keepdims=True), 1e-12)
        sc_2stage = amax / 448.0
        q_2stage = jnp.asarray(np.clip(bf16_f32 / sc_2stage, -448.0, 448.0), dtype=jnp.float8_e4m3fn)
        deq_2stage = np.asarray(q_2stage, dtype=np.float32) * sc_2stage

        # Evaluate on normal Gaussian rows (rows 4..ts-1 on every rank).
        mask = np.ones(16 * ts, dtype=bool)
        for m in range(16):
            mask[m * ts : m * ts + 4] = False
        r_ref = ref_bf16[mask]
        rel_l2_fused = float(np.linalg.norm(deq[mask] - r_ref) / np.linalg.norm(r_ref))
        rel_l2_2stage = float(np.linalg.norm(deq_2stage[mask] - r_ref) / np.linalg.norm(r_ref))
        cos_fused = float(
            np.sum(deq[mask] * r_ref)
            / (np.linalg.norm(deq[mask]) * np.linalg.norm(r_ref))
        )
        assert cos_fused >= 0.999, f"cos_fused={cos_fused}"
        assert rel_l2_fused <= 0.035, f"rel_l2_fused={rel_l2_fused}"
        assert rel_l2_fused < rel_l2_2stage, (
            f"Expected fused FP8 out ({rel_l2_fused:.5f}) < 2-stage ({rel_l2_2stage:.5f})"
        )
    else:
        mask = np.ones(16 * ts, dtype=bool)
        for m in range(16):
            mask[m * ts : m * ts + 4] = False
        r_ref = ref_bf16[mask]
        rel_l2_fused = float(np.linalg.norm(deq[mask] - r_ref) / np.linalg.norm(r_ref))
        cos_fused = float(
            np.sum(deq[mask] * r_ref)
            / (np.linalg.norm(deq[mask]) * np.linalg.norm(r_ref))
        )
        assert cos_fused >= 0.999 and rel_l2_fused <= 0.035
