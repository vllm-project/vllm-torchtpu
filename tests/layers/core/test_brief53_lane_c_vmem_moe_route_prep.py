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
"""Brief #53 Lane C verification (`ERGO_VMEM_MOE_FUSED_ROUTE_PREP=1`, default OFF)."""

from __future__ import annotations

import base64
import json
import os
import re
import sys
import types
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

_SRC_ROOT = Path(__file__).resolve().parents[3] / "src"
for _mn in (
    "torch",
    "torch.nn",
    "torch.distributed",
    "torch_xla",
    "vllm",
    "vllm.distributed",
    "vllm_torchtpu",
    "vllm_torchtpu.layers",
    "vllm_torchtpu.layers.core",
):
    if _mn not in sys.modules:
        _m = types.ModuleType(_mn)
        if _mn.startswith("vllm_torchtpu"):
            _m.__path__ = [str(_SRC_ROOT.joinpath(*_mn.split(".")))]
        sys.modules[_mn] = _m

import jax
import jax.export
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.lib.mlir import ir
from jax._src.pallas.mosaic import lowering as _ml
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh

from vllm_torchtpu.layers.core import fused_moe_gmm as fmg
from vllm_torchtpu.layers.core.vmem_moe_route_prep import (
    fused_vmem_moe_route_prep,
    supports_vmem_moe_fused_route_prep,
    vmem_moe_fused_route_prep_enabled,
)

ALL_DECODE_BUCKETS = (1, 8, 9, 144, 256, 320, 384, 512, 576, 640, 704, 768)


def _parse_route_prep_mlir(hlo_text: str) -> dict[str, int | str]:
    bcs = [b for b in re.findall(r'backend_config = "([^"]+)"', hlo_text) if "custom_call_config" in b]
    assert len(bcs) == 1, f"Expected 1 tpu_custom_call, got {len(bcs)}"
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    _ml.tpu.register_dialect(ctx)
    cfg = re.sub(r"\\([0-9a-fA-F]{2})", lambda m: chr(int(m.group(1), 16)), bcs[0])
    txt = str(ir.Module.parse(base64.b64decode(json.loads(cfg)["custom_call_config"]["body"]), context=ctx))
    kname = (re.search(r"module @([^\s{]+)", txt) or [None, "anon"])[1]
    const_vals = set(re.findall(r"(%\w+)\s*=\s*(?:arith\.constant|\"stable_mosaic\.arith\.constant\")", txt))
    scf = len(re.findall(r"\bscf\.for\b", txt))
    bf8 = sub16 = maxV = gt32 = w64 = dyn_1x128 = 0
    for line in txt.splitlines():
        if "vector.load" in line:
            m_ld = re.search(r'vector\.load"\([^,]+,\s*(%\w+),', line)
            for rs, cs, dt in re.findall(r"vector<(\d+)x(\d+)x([a-zA-Z0-9_]+)>", line):
                if dt in ("i32", "ui32", "f32") and int(rs) == 1 and int(cs) == 128:
                    if not (m_ld and m_ld.group(1) in const_vals):
                        dyn_1x128 += 1
        for rs, cs, dt in re.findall(r"vector<(\d+)x(\d+)x([a-zA-Z0-9_]+)>", line):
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
            if c == 64:
                w64 += 1
            v = ((r + ru - 1) // ru) * ((c + 127) // 128)
            maxV = max(maxV, v)
            if v > 32:
                gt32 += 1
    return dict(
        kname=kname, scf=scf, bf8=bf8, sub16=sub16, w64=w64,
        dyn1x128=dyn_1x128, maxV=maxV, gt32=gt32,
    )


def _stock_route_prep(
    local_ids, topk_weights, my_expert_ids, *,
    num_tokens, m, m_p_pad, experts, e_pad, e_tot, m_tile, chunk_balance, compute_global,
):
    valid = (local_ids >= 0) & (local_ids < e_tot) & (topk_weights != 0)
    safe_ids = jnp.where(valid, local_ids, 0)
    safe_w = jnp.where(valid, topk_weights.astype(jnp.float32), 0.0)
    match = valid[:, :, None] & (safe_ids[:, :, None] == my_expert_ids[None, None, :])
    coeff = jnp.sum(jnp.where(match, safe_w[:, :, None], 0.0), axis=1)
    coeff_pad_sp = jnp.pad(coeff, ((0, m - num_tokens), (0, e_pad - experts)))
    e_cnt, pos_pad, _ = fmg._build_sparse_vmem_pos_table(
        coeff, local_ids.shape[1], m_p_pad=m_p_pad, m_tile=m_tile
    )
    if compute_global:
        if chunk_balance:
            global_cnt = jnp.sum(
                (valid[:, :, None] & (safe_ids[:, :, None] == jnp.arange(e_tot, dtype=jnp.int32)[None, None, :])).astype(jnp.int32),
                axis=(0, 1),
            )
            global_active = (global_cnt + m_tile - 1) // m_tile
        else:
            global_active = jnp.any(
                valid[:, :, None] & (safe_ids[:, :, None] == jnp.arange(e_tot, dtype=jnp.int32)[None, None, :]),
                axis=(0, 1),
            ).astype(jnp.int32)
    else:
        global_active = None
    return coeff_pad_sp, e_cnt, pos_pad, global_active


def test_default_off_and_supports_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ERGO_VMEM_MOE_FUSED_ROUTE_PREP", raising=False)
    assert vmem_moe_fused_route_prep_enabled() is False
    monkeypatch.setenv("ERGO_VMEM_MOE_FUSED_ROUTE_PREP", "1")
    assert vmem_moe_fused_route_prep_enabled() is True
    assert supports_vmem_moe_fused_route_prep(256, 8, 32, 256, 64, compute_global=True) is True
    assert supports_vmem_moe_fused_route_prep(1, 8, 32, 256, 32, compute_global=True) is True
    assert supports_vmem_moe_fused_route_prep(0, 8, 32, 256, 32, compute_global=True) is False
    assert supports_vmem_moe_fused_route_prep(2048, 8, 32, 256, 64, compute_global=True) is False
    assert supports_vmem_moe_fused_route_prep(256, 8, 32, 300, 64, compute_global=True) is False
    assert supports_vmem_moe_fused_route_prep(256, 8, 32, 256, 48, compute_global=True) is False


@pytest.mark.parametrize(
    "mode_tag,experts,e_tot,comp_g,cb",
    [
        ("R2_cb1", 32, 256, True, True),
        ("R2_cb0", 32, 256, True, False),
        ("R1", 16, 16, False, False),
    ],
)
@pytest.mark.parametrize("T", ALL_DECODE_BUCKETS)
def test_tpu7x_mlir_all_12_decode_buckets(
    mode_tag: str, experts: int, e_tot: int, comp_g: bool, cb: bool, T: int
) -> None:
    abs_mesh = AbstractMesh((1,), ("x",), abstract_device=AbstractDevice("TPU7x", 2, "tpu"))
    m = max(16, -(-T // 16) * 16)
    m_p_pad = max(128, -(-m // 128) * 128)
    m_tile = 32 if T < 200 else 64
    with jax.sharding.use_abstract_mesh(abs_mesh):
        ids_s = jax.ShapeDtypeStruct((T, 8), jnp.int32)
        w_s = jax.ShapeDtypeStruct((T, 8), jnp.float32)
        me_s = jax.ShapeDtypeStruct((experts,), jnp.int32)

        def _fn(ids, w, me):
            return fused_vmem_moe_route_prep(
                ids, w, me,
                num_tokens=T, m=m, m_p_pad=m_p_pad,
                experts=experts, e_pad=128, e_tot=e_tot,
                m_tile=m_tile, chunk_balance=cb, compute_global=comp_g,
            )

        exp = jax.export.export(jax.jit(_fn), platforms=("tpu",))(ids_s, w_s, me_s)
        st = _parse_route_prep_mlir(exp.mlir_module())
        assert st["scf"] == 0, f"{mode_tag} T={T}: scf={st['scf']}"
        assert st["maxV"] <= 16 and st["gt32"] == 0, f"{mode_tag} T={T}: maxV={st['maxV']} gt32={st['gt32']}"
        assert st["bf8"] == 0 and st["sub16"] == 0 and st["w64"] == 0 and st["dyn1x128"] == 0, f"{mode_tag} T={T}: {st}"


@pytest.mark.parametrize(
    "mode_tag,experts,e_tot,comp_g,cb",
    [
        ("R2_cb1", 32, 256, True, True),
        ("R2_cb0", 32, 256, True, False),
        ("R1", 16, 16, False, False),
    ],
)
@pytest.mark.parametrize("T", [1, 8, 9, 19, 137, 144, 256, 320, 576, 704])
def test_cpu_detect_races_zero_bit_parity(
    mode_tag: str, experts: int, e_tot: int, comp_g: bool, cb: bool, T: int
) -> None:
    rng = np.random.default_rng(777 + T * 13 + experts)
    interp = pltpu.InterpretParams(detect_races=True)
    my_e = (
        jnp.asarray(rng.choice(e_tot, size=experts, replace=False), dtype=jnp.int32)
        if comp_g
        else jnp.arange(experts, dtype=jnp.int32)
    )
    m = max(16, -(-T // 16) * 16)
    m_p_pad = max(128, -(-m // 128) * 128)
    m_tile = 32 if T < 200 else 64
    ids_uniq = np.stack([rng.choice(e_tot, size=8, replace=False) for _ in range(T)], axis=0).astype(np.int32)
    w = rng.uniform(0.05, 1.0, size=(T, 8)).astype(np.float32)
    if T >= 5:
        ids_uniq[1, 0] = -1
        ids_uniq[2, 7] = e_tot + 2
        w[3, :] = 0.0
        w[4, 2] = 0.0
    ids_j, w_j = jnp.asarray(ids_uniq), jnp.asarray(w)

    c_ref, ec_ref, pos_ref, ga_ref = _stock_route_prep(
        ids_j, w_j, my_e,
        num_tokens=T, m=m, m_p_pad=m_p_pad, experts=experts, e_pad=128,
        e_tot=e_tot, m_tile=m_tile, chunk_balance=cb, compute_global=comp_g,
    )
    c_got, ec_got, pos_got, ga_got = fused_vmem_moe_route_prep(
        ids_j, w_j, my_e,
        num_tokens=T, m=m, m_p_pad=m_p_pad, experts=experts, e_pad=128,
        e_tot=e_tot, m_tile=m_tile, chunk_balance=cb, compute_global=comp_g,
        interpret=interp,
    )
    assert np.array_equal(np.asarray(c_got).view(np.uint32), np.asarray(c_ref).view(np.uint32))
    assert np.array_equal(np.asarray(ec_got), np.asarray(ec_ref))
    assert np.array_equal(np.asarray(pos_got), np.asarray(pos_ref))
    if comp_g:
        assert np.array_equal(np.asarray(ga_got), np.asarray(ga_ref))


def test_e2e_vmem_moe_zero_bit_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(2026)
    interp = pltpu.InterpretParams(detect_races=True)
    monkeypatch.setattr(fmg, "_ERGO_SMALL_BATCH_VMEM_MOE", True)
    monkeypatch.setattr(fmg, "_ERGO_VMEM_MOE_MAX_TOKENS", 768)
    monkeypatch.setattr(fmg, "_ERGO_VMEM_MOE_SPARSE_ROW", True)
    monkeypatch.setattr(fmg, "_ERGO_VMEM_MOE_SPARSE_ROW_MAX_TOKENS", 768)
    monkeypatch.setattr(fmg, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE", 0)
    monkeypatch.setattr(fmg, "_ERGO_VMEM_MOE_SPARSE_ROW_TILE64_MIN_T", 200)
    monkeypatch.setattr(fmg, "_ERGO_VMEM_MOE_SPARSE_ROW_HBM_OUT_RAW", "auto")
    monkeypatch.setattr(fmg, "_ERGO_VMEM_MOE_SUBTILE", 0)
    monkeypatch.setattr(fmg, "_ERGO_VMEM_MOE_IB", 512)
    monkeypatch.setattr(fmg, "_ERGO_EXPERT_REPLICAS_MAX_TOKENS", 768)
    monkeypatch.setenv("ERGO_VMEM_MOE_IN_KERNEL_CHUNKS", "1")
    monkeypatch.setenv("ERGO_VMEM_MOE_IKC_UNROLLED_BF16_OUT", "1")
    monkeypatch.setenv("ERGO_VMEM_MOE_ZERO_SPILL", "core")
    monkeypatch.setenv("ERGO_R2_VMEM_CHUNK_BALANCE", "1")

    H_E, I_E = 1024, 1024
    for r_cnt, ep_sz, e_loc, e_tot in [(1, 1, 8, 8), (2, 16, 16, 128)]:
        w1 = jnp.asarray(rng.standard_normal((e_loc, H_E, I_E)) * 0.5, dtype=jnp.float4_e2m1fn)
        w2 = jnp.asarray(rng.standard_normal((e_loc, I_E, H_E)) * 0.5, dtype=jnp.float4_e2m1fn)
        s1 = jnp.asarray(rng.integers(124, 128, size=(e_loc, H_E // 32, I_E)), dtype=jnp.uint8)
        s2 = jnp.asarray(rng.integers(124, 128, size=(e_loc, I_E // 32, H_E)), dtype=jnp.uint8)
        ns = jnp.asarray(rng.uniform(0.7, 1.3, size=(e_loc, H_E)), dtype=jnp.float32)
        for T in (1, 9, 144, 256):
            x = jnp.asarray(rng.standard_normal((T, H_E)) * 0.5, dtype=jnp.bfloat16)
            ids = jnp.asarray(np.stack([rng.choice(e_tot, size=4, replace=False) for _ in range(T)], axis=0), dtype=jnp.int32)
            tw = jnp.asarray(rng.uniform(0.1, 1.0, size=(T, 4)), dtype=jnp.float32)
            monkeypatch.setenv("ERGO_VMEM_MOE_FUSED_ROUTE_PREP", "0")
            ref = fmg.ergo_small_batch_vmem_moe(
                x, w1, w2, s1, s2, tw, ids, ns, 1e-12,
                ep_num_replicas=r_cnt, ep_size=ep_sz, my_ep_rank=jnp.int32(0), interpret=interp,
            )
            monkeypatch.setenv("ERGO_VMEM_MOE_FUSED_ROUTE_PREP", "1")
            got = fmg.ergo_small_batch_vmem_moe(
                x, w1, w2, s1, s2, tw, ids, ns, 1e-12,
                ep_num_replicas=r_cnt, ep_size=ep_sz, my_ep_rank=jnp.int32(0), interpret=interp,
            )
            assert np.array_equal(np.asarray(got).view(np.uint16), np.asarray(ref).view(np.uint16)), (
                f"E2E bit mismatch R={r_cnt} T={T}"
            )
