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
"""TPU7x Mosaic MLIR & CPU detect_races=True tests for Zero-Spill V2
(`ERGO_VMEM_MOE_ZERO_SPILL_V2=core|full`, default OFF) with:
  1. `subtile=512` unlocked for `ib >= 1024` (`T=144..384`),
  2. Compare-before-slice 256-wide `pos_256` gather/scatter (`bad_dyn == 0` AND
     zero out-of-first-tile `{1, 128}` vector slices, `maxV <= 32, gt32 == 0`).
"""

from __future__ import annotations

import base64
import importlib.util
import json
import re
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export
from jax._src.lib.mlir import ir
from jax._src.pallas.mosaic import lowering as _ml
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

_FMG_PATH = (
    Path(__file__).resolve().parents[3]
    / "src"
    / "vllm_torchtpu"
    / "layers"
    / "core"
    / "fused_moe_gmm.py"
)

_BASE_ENV = {
    "ERGO_SMALL_BATCH_VMEM_MOE": "1",
    "ERGO_VMEM_MOE_MAX_TOKENS": "768",
    "ERGO_VMEM_MOE_SPARSE_ROW": "1",
    "ERGO_VMEM_MOE_SPARSE_ROW_MAX_TOKENS": "768",
    "ERGO_VMEM_MOE_SPARSE_ROW_TILE": "auto",
    "ERGO_VMEM_MOE_SPARSE_ROW_TILE64_MIN_T": "200",
    "ERGO_VMEM_MOE_IN_KERNEL_CHUNKS": "1",
    "ERGO_VMEM_MOE_SUBTILE": "auto",
    "ERGO_VMEM_MOE_SPARSE_ROW_HBM_OUT": "auto",
    "ERGO_VMEM_MOE_SCALE_STRIDE0": "1",
    "ERGO_R2_VMEM_CHUNK_BALANCE": "1",
    "ERGO_VMEM_MOE_IKC_UNROLLED_BF16_OUT": "1",
    "ERGO_VMEM_MOE_IB": "0",
    "ERGO_VMEM_MOE_ZERO_SPILL": "0",
    "ERGO_VMEM_MOE_ZERO_SPILL_V2": "0",
}


def _load_fmg(tag: str, overrides: dict[str, str], monkeypatch: pytest.MonkeyPatch):
    for k, v in _BASE_ENV.items():
        monkeypatch.setenv(k, v)
    for k, v in overrides.items():
        monkeypatch.setenv(k, str(v))
    mod_name = f"_fmg_zsv2_{tag}"
    spec = importlib.util.spec_from_file_location(mod_name, str(_FMG_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _parse_tpu_mlir(hlo_text: str) -> dict[str, int | str]:
    bcs = [
        b
        for b in re.findall(r'backend_config = "([^"]+)"', hlo_text)
        if "custom_call_config" in b
    ]
    assert bcs, "No Mosaic custom_call_config found in HLO"
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    _ml.tpu.register_dialect(ctx)
    best = None
    for bc in bcs:
        cfg = re.sub(
            r"\\([0-9a-fA-F]{2})", lambda m: chr(int(m.group(1), 16)), bc
        )
        txt = str(
            ir.Module.parse(
                base64.b64decode(json.loads(cfg)["custom_call_config"]["body"]),
                context=ctx,
            )
        )
        if best is None or len(txt) > len(best):
            best = txt
    assert best is not None
    txt = best
    m_name = re.search(r"module @([^\s{]+)", txt)
    kname = m_name.group(1) if m_name else "anon"
    scf = len(re.findall(r"\bscf\.for\b", txt))
    vld = len(re.findall(r"(?:vector\.load|tpu\.vector_load)", txt))
    bf8 = sub16 = max_v = gt32 = w64 = bad_dyn = bad_1x_slice = 0
    consts = set()
    for ln in txt.splitlines():
        mc = re.match(
            r'\s*(%[a-zA-Z0-9_]+)\s*=\s*"stable_mosaic\.arith\.constant"', ln
        )
        if mc:
            consts.add(mc.group(1))
        if "load" in ln:
            ml = re.search(
                r'"([^"]*load[^"]*)"\(([^)]+)\).*:\s*\(memref<(\d+)x(\d+)x[a-zA-Z0-9_]+[^>]*>[^)]*\)\s*->\s*vector<(\d+)x(\d+)x([a-zA-Z0-9_]+)>',
                ln,
            )
            if ml:
                _, args, _, mem_c, rs_l, cs_l, _ = ml.groups()
                arglist = [a.strip() for a in args.split(",")]
                if any(a not in consts for a in arglist[1:]):
                    if int(mem_c) > 128 and int(rs_l) == 1 and int(cs_l) <= 128:
                        bad_dyn += 1
        if "extract_strided_slice" in ln and "vector<1x" in ln:
            ms = re.search(r"offsets\s*=\s*\[(\d+),\s*(\d+)\]", ln)
            if ms and int(ms.group(2)) >= 128:
                bad_1x_slice += 1
    for rs, cs, dt in re.findall(r"vector<(\d+)x(\d+)x([a-zA-Z0-9_]+)>", txt):
        r, c = int(rs), int(cs)
        if dt in ("f32", "i32", "ui32"):
            bits, ru = 32, 8
        elif dt in ("bf16", "f16", "i16", "ui16"):
            bits, ru = 16, 16
        elif dt in ("f8E4M3FN", "f8E5M2", "f8E8M0FNU", "i8", "ui8"):
            bits, ru = 8, 32
        else:
            bits, ru = 32, 8
        if bits == 8 and r % 32 != 0:
            bf8 += 1
        if bits == 16 and r % 16 != 0:
            sub16 += 1
        v = ((r + ru - 1) // ru) * ((c + 127) // 128)
        if v > max_v:
            max_v = v
        if v > 32:
            gt32 += 1
        if dt == "bf16" and r == 256 and c == 512:
            w64 += 1
    return dict(
        name=kname,
        scf=scf,
        vld=vld,
        maxV=max_v,
        gt32=gt32,
        bf8=bf8,
        sub16=sub16,
        w64=w64,
        bad_dyn=bad_dyn,
        bad_1x_slice=bad_1x_slice,
    )


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-30))


def test_v2_flag_default_off_and_subtile_unlock(monkeypatch: pytest.MonkeyPatch):
    fmg = _load_fmg("v2_flag", {}, monkeypatch)
    monkeypatch.delenv("ERGO_VMEM_MOE_ZERO_SPILL_V2", raising=False)
    assert fmg._ergo_vmem_moe_zero_spill_v2_mode() == "off"
    assert fmg._resolve_ergo_vmem_moe_subtile(2048, use_sparse_row=True, m_tile=64) == 256
    assert fmg._resolve_ergo_vmem_moe_subtile(1024, use_sparse_row=True, m_tile=64) == 256
    assert fmg._resolve_ergo_vmem_moe_subtile(512, use_sparse_row=True, m_tile=64) == 512
    assert fmg._resolve_ergo_vmem_moe_subtile(1024, use_sparse_row=True, m_tile=16) == 1024
    for val, expected in [
        ("1", "core"),
        ("core", "core"),
        ("2", "full"),
        ("full", "full"),
        ("all", "full"),
    ]:
        monkeypatch.setenv("ERGO_VMEM_MOE_ZERO_SPILL_V2", val)
        assert fmg._ergo_vmem_moe_zero_spill_v2_mode() == expected
        assert fmg._resolve_ergo_vmem_moe_subtile(2048, use_sparse_row=True, m_tile=64) == 512
        assert fmg._resolve_ergo_vmem_moe_subtile(1024, use_sparse_row=True, m_tile=64) == 512
        assert fmg._resolve_ergo_vmem_moe_subtile(1024, use_sparse_row=True, m_tile=32) == 512
        assert fmg._resolve_ergo_vmem_moe_subtile(1024, use_sparse_row=True, m_tile=16) == 1024


@pytest.mark.parametrize(
    "T",
    [
        144,
        256,
        320,  # odd 128-col tail (m_p_pad=384)
        384,  # odd 128-col tail (m_p_pad=384)
        512,
        576,  # odd 128-col tail (m_p_pad=640)
        640,  # odd 128-col tail (m_p_pad=640)
        704,
        768,
    ],
)
def test_v2_tpu7x_mlir(monkeypatch: pytest.MonkeyPatch, T: int):
    fmg = _load_fmg(f"v2_mlir_T{T}", {}, monkeypatch)
    mesh = AbstractMesh(
        (1,), ("x",), abstract_device=AbstractDevice("TPU7x", 2, "tpu")
    )
    E_LOC, EP, R, H, I, K = 32, 16, 2, 8192, 4096, 8
    specs = (
        jax.ShapeDtypeStruct((T, H), jnp.bfloat16),
        jax.ShapeDtypeStruct((E_LOC, H, I), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((E_LOC, I, H), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((E_LOC, H // 32, I), jnp.uint8),
        jax.ShapeDtypeStruct((E_LOC, I // 32, H), jnp.uint8),
        jax.ShapeDtypeStruct((E_LOC, H), jnp.float32),
        jax.ShapeDtypeStruct((T, K), jnp.int32),
        jax.ShapeDtypeStruct((T, K), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.int32),
    )

    for v2_mode, exp_tag in (("core", "_zs2c"), ("full", "_zs2f")):
        monkeypatch.setenv("ERGO_VMEM_MOE_ZERO_SPILL_V2", v2_mode)
        with use_abstract_mesh(mesh):
            assert fmg.can_use_ergo_small_batch_vmem_moe(
                specs[0],
                specs[1],
                specs[2],
                specs[3],
                specs[4],
                None,
                None,
                specs[5],
                activation="relu2_no_mul",
                rhs_quant_dtype=jnp.float4_e2m1fn,
                topk=K,
            ), f"can_use returned False for T={T} mode={v2_mode}"

            def _fn(x, w1, w2, s1, s2, ns, ids, wts, rank):
                return fmg.ergo_small_batch_vmem_moe(
                    x,
                    w1,
                    w2,
                    s1,
                    s2,
                    wts,
                    ids,
                    expert_output_norm_scale=ns,
                    eps=1e-12,
                    ep_size=EP,
                    ep_num_replicas=R,
                    my_ep_rank=rank,
                )

            hlo = export.export(jax.jit(_fn), platforms=("tpu",))(*specs).mlir_module()
        st = _parse_tpu_mlir(hlo)
        assert exp_tag in str(st["name"]), st
        assert "_st512_" in str(st["name"]) or str(st["name"]).endswith("_st512"), st
        assert st["scf"] <= 9, st
        assert st["bf8"] == 0, st
        assert st["sub16"] == 0, st
        assert st["w64"] == 0, st
        assert st["bad_dyn"] == 0, st
        assert st["bad_1x_slice"] == 0, st
        if v2_mode == "full":
            assert st["gt32"] == 0 and int(st["maxV"]) <= 32, st


def test_v2_small_m_fallback_and_vmem_sync(monkeypatch: pytest.MonkeyPatch):
    """T=80 (m_p_pad=128) must fall back to _zs2c with bad_dyn=0, and can_use
    at ib=512 must charge pair_s2_32 consistently across ZERO_SPILL_V2 modes
    while rejecting sub-32-row uint8 s2_hbm DMAs when IKC is disabled."""
    fmg = _load_fmg("v2_fb_vmem", {}, monkeypatch)
    mesh = AbstractMesh(
        (1,), ("x",), abstract_device=AbstractDevice("TPU7x", 2, "tpu")
    )
    E_LOC, EP, R, H, I, K, T = 32, 16, 2, 8192, 4096, 8, 80
    specs = (
        jax.ShapeDtypeStruct((T, H), jnp.bfloat16),
        jax.ShapeDtypeStruct((E_LOC, H, I), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((E_LOC, I, H), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((E_LOC, H // 32, I), jnp.uint8),
        jax.ShapeDtypeStruct((E_LOC, I // 32, H), jnp.uint8),
        jax.ShapeDtypeStruct((E_LOC, H), jnp.float32),
        jax.ShapeDtypeStruct((T, K), jnp.int32),
        jax.ShapeDtypeStruct((T, K), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.int32),
    )
    monkeypatch.setenv("ERGO_VMEM_MOE_ZERO_SPILL_V2", "full")
    with use_abstract_mesh(mesh):
        hlo = export.export(
            jax.jit(
                lambda x, w1, w2, s1, s2, ns, ids, wts, rank: fmg.ergo_small_batch_vmem_moe(
                    x, w1, w2, s1, s2, wts, ids,
                    expert_output_norm_scale=ns, eps=1e-12,
                    ep_size=EP, ep_num_replicas=R, my_ep_rank=rank,
                )
            ),
            platforms=("tpu",),
        )(*specs).mlir_module()
    st = _parse_tpu_mlir(hlo)
    assert "_zs2c" in str(st["name"]) and "_zs2f" not in str(st["name"]), st
    assert st["bad_dyn"] == 0 and st["bad_1x_slice"] == 0, st

    # VMEM estimator check for ib=512: pair_s2_32 is always active for IKC ib=512
    # (0 B delta between ZERO_SPILL_V2=0 and core), and non-IKC ib=512 with uint8
    # s2_hbm (<32 rows) is rejected.
    fmg_ib512 = _load_fmg("v2_est_ib512", {"ERGO_VMEM_MOE_IB": "512"}, monkeypatch)
    x512 = jax.ShapeDtypeStruct((512, H), jnp.bfloat16)

    class _FakeInfo:
        def __init__(self, cap):
            self.vmem_capacity_bytes = cap

    def _min_cap(v2_mode: str) -> int:
        monkeypatch.setenv("ERGO_VMEM_MOE_IN_KERNEL_CHUNKS", "1")
        monkeypatch.setenv("ERGO_VMEM_MOE_ZERO_SPILL", "0")
        monkeypatch.setenv("ERGO_VMEM_MOE_ZERO_SPILL_V2", v2_mode)
        lo, hi = 1 << 20, 128 << 20
        while lo < hi:
            mid = (lo + hi) // 2
            monkeypatch.setattr(fmg_ib512.pltpu, "get_tpu_info", lambda m=mid: _FakeInfo(m))
            ok = fmg_ib512.can_use_ergo_small_batch_vmem_moe(
                x512, specs[1], specs[2], specs[3], specs[4], None, None, specs[5],
                activation="relu2_no_mul", rhs_quant_dtype=jnp.float4_e2m1fn, topk=8,
            )
            if ok:
                hi = mid
            else:
                lo = mid + 1
        return lo

    cap_core = _min_cap("core")
    cap_off = _min_cap("0")
    assert cap_core <= 64 << 20, f"ib=512 core VMEM cap {cap_core} exceeds 64 MiB"
    d_v2 = int(round((cap_core - cap_off) * 0.85))
    assert abs(d_v2) <= 4, f"Expected 0 B delta between v2 core and off (pair_s2_32 always on), got {d_v2}"

    monkeypatch.setenv("ERGO_VMEM_MOE_IN_KERNEL_CHUNKS", "0")
    monkeypatch.setattr(fmg_ib512.pltpu, "get_tpu_info", lambda: _FakeInfo(128 << 20))
    assert not fmg_ib512.can_use_ergo_small_batch_vmem_moe(
        x512, specs[1], specs[2], specs[3], specs[4], None, None, specs[5],
        activation="relu2_no_mul", rhs_quant_dtype=jnp.float4_e2m1fn, topk=8,
    )


@pytest.mark.parametrize(
    "label,R,EP,E_LOC,T,H,I,empty",
    [
        ("R1_T9_dense", 1, 1, 8, 9, 1024, 1024, False),
        ("R2_T80_fallback", 2, 4, 8, 80, 1024, 2048, False),
        ("R1_T144_pp_parity", 1, 4, 4, 144, 1024, 2048, False),
        ("R2_T320_odd_tail384", 2, 4, 8, 320, 1024, 2048, False),
        ("R2_T576_odd_tail640", 2, 4, 8, 576, 1024, 2048, False),
        ("R2_T144_empty", 2, 4, 8, 144, 1024, 2048, True),
    ],
)
def test_v2_cpu_detect_races_parity(
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    R: int,
    EP: int,
    E_LOC: int,
    T: int,
    H: int,
    I: int,
    empty: bool,
):
    fmg = _load_fmg(f"v2_par_{label}", {}, monkeypatch)
    interp = pltpu.InterpretParams(detect_races=True)
    rng = np.random.default_rng(5300 + T + R)
    K = 4 if E_LOC >= 8 else 2
    x = jnp.asarray(rng.standard_normal((T, H)).astype(np.float32) * 0.4, dtype=jnp.bfloat16)
    w1 = jnp.asarray(rng.standard_normal((E_LOC, H, I)).astype(np.float32) * 0.6, dtype=jnp.float4_e2m1fn)
    w2 = jnp.asarray(rng.standard_normal((E_LOC, I, H)).astype(np.float32) * 0.6, dtype=jnp.float4_e2m1fn)
    s1 = jnp.asarray(rng.integers(123, 128, (E_LOC, H // 32, I), dtype=np.uint8))
    s2 = jnp.asarray(rng.integers(123, 128, (E_LOC, I // 32, H), dtype=np.uint8))
    ns = jnp.asarray(rng.uniform(0.5, 1.5, (E_LOC, H)).astype(np.float32))
    e_tot = (E_LOC // R) * EP if R > 1 else E_LOC
    if empty:
        ids = jnp.full((T, K), -1, dtype=jnp.int32)
        wts = jnp.zeros((T, K), dtype=jnp.float32)
    else:
        ids_np = np.argsort(rng.random((T, e_tot)), axis=1)[:, :K].astype(np.int32)
        ids = jnp.asarray(ids_np)
        wts = jnp.asarray(rng.uniform(0.1, 1.0, (T, K)).astype(np.float32))
        wts = wts.at[-2:].set(0.0)
    rank = jnp.asarray(1, dtype=jnp.int32) if R > 1 else None

    def _run(zs: str, zv2: str, ib_val: int, st_val: int) -> np.ndarray:
        fmg._ERGO_VMEM_MOE_IB = ib_val
        fmg._ERGO_VMEM_MOE_SUBTILE = st_val
        monkeypatch.setenv("ERGO_VMEM_MOE_ZERO_SPILL", zs)
        monkeypatch.setenv("ERGO_VMEM_MOE_ZERO_SPILL_V2", zv2)
        return np.asarray(
            fmg.ergo_small_batch_vmem_moe(
                x, w1, w2, s1, s2, wts, ids, ns, 1e-12,
                interpret=interp, ep_num_replicas=R, ep_size=EP, my_ep_rank=rank,
            )
        )

    ref_c = _run("core", "0", 512, 256)
    ref_f = _run("full", "0", 512, 256)
    for tag, zv2, ib_v in [
        ("v2_core_ib512", "core", 512),
        ("v2_full_ib512", "full", 512),
        ("v2_core_ib1024", "core", 1024),
        ("v2_full_ib1024", "full", 1024),
    ]:
        got = _run("0", zv2, ib_v, 0)
        assert np.all(np.isfinite(got)), f"Non-finite in {label} {tag}"
        ref = ref_f if (zv2 == "full" and T >= 144) else ref_c
        if empty:
            assert np.array_equal(got.view(np.uint16), ref.view(np.uint16))
            assert np.all(got == 0)
        else:
            cs = _cos(ref, got)
            max_abs = float(np.max(np.abs(ref.astype(np.float32) - got.astype(np.float32))))
            assert cs > 0.999999 and max_abs <= 0.05, f"{label} {tag}: cos={cs} max_abs={max_abs}"
            if T <= 128 and zv2 == "full":
                got_c = _run("0", "core", ib_v, 0)
                assert np.array_equal(got.view(np.uint16), got_c.view(np.uint16)), (
                    f"{label} {tag}: T<=128 full must be 0-bit identical to core"
                )
