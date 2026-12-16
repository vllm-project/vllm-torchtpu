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
"""Unit tests for Research Brief #36 Lane B: dspark_direct_kv_write_l5 V2."""

from __future__ import annotations

import base64
import json
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export as jexp
from jax._src.lib.mlir import ir
from jax._src.pallas.mosaic import lowering as _ml
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu.spec_decode import dflash_direct_kv_write as dkv


def _audit_tpu7x_mlir(fn, shape_specs) -> dict[str, int | float | str | bool]:
    """Export fn via Mosaic TPU7x backend and decode & audit the full Mosaic MLIR body."""
    mesh = AbstractMesh((1,), ("x",), abstract_device=AbstractDevice("TPU7x", 2, "tpu"))
    with use_abstract_mesh(mesh):
        exported = jexp.export(jax.jit(fn), platforms=("tpu",))(*shape_specs)
    hlo_txt = exported.mlir_module()
    assert "dspark_direct_kv_write_v2" in hlo_txt, "Missing V2 kernel name in StableHLO"

    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    _ml.tpu.register_dialect(ctx)
    bcs = [
        b
        for b in re.findall(r'backend_config = "([^"]+)"', hlo_txt)
        if "custom_call_config" in b
    ]
    assert bcs, "No Mosaic custom_call_config found in exported StableHLO"
    cfg = re.sub(r"\\([0-9a-fA-F]{2})", lambda m: chr(int(m.group(1), 16)), bcs[0])
    mlir = str(
        ir.Module.parse(
            base64.b64decode(json.loads(cfg)["custom_call_config"]["body"]),
            context=ctx,
        )
    )

    max_v = 0.0
    gt16 = 0
    for dims_s, dt in re.findall(
        r"vector<([0-9x]+)x(f32|bf16|f16|i32|u32|i16|u16|i8|u8|i1|f8E4M3FN|f8E5M2)>",
        mlir,
    ):
        elems = 1
        for d in dims_s.split("x"):
            elems *= int(d)
        bits = {
            "f32": 32,
            "i32": 32,
            "u32": 32,
            "bf16": 16,
            "f16": 16,
            "i16": 16,
            "u16": 16,
            "i8": 8,
            "u8": 8,
            "f8E4M3FN": 8,
            "f8E5M2": 8,
            "i1": 1,
        }[dt]
        vregs = (elems * bits) / (8.0 * 128.0 * 32.0)
        if vregs > max_v:
            max_v = vregs
        if vregs > 16.0:
            gt16 += 1

    bf16_r8 = len(re.findall(r"vector<8x[0-9]+xbf16>", mlir))
    divf = len(re.findall(r"\barith\.divf\b", mlir))
    hbm_decl = len(re.findall(r"#tpu\.memory_space<hbm>", mlir))
    has_assume_128 = "tpu.assume_multiple" in mlir and "multiple = 128" in mlir
    has_vmem_4d = bool(re.search(r"memref<5x2x32x\d+xi32,\s*#tpu\.memory_space<vmem>>", mlir))
    return {
        "hlo_txt": hlo_txt,
        "mlir": mlir,
        "lines": mlir.count("\n"),
        "maxV": max_v,
        "gt16": gt16,
        "bf16_r8": bf16_r8,
        "divf": divf,
        "hbm_decl": hbm_decl,
        "has_assume_128": has_assume_128,
        "has_vmem_4d": has_vmem_4d,
        "has_vmem_limit_16m": "16777216" in cfg,
    }


def _run_parity_case(
    rng: np.random.Generator,
    q_lens: list[int],
    kv_starts: list[int],
    t_tot: int,
    *,
    num_layers: int = 5,
    page_size: int = 512,
    n_pages: int = 384,
    max_pages_per_seq: int = 8,
    max_seqs: int | None = None,
    k_scales: tuple[float, ...] | None = None,
    v_scales: tuple[float, ...] | None = None,
    alias_mode: str = "none",
    n_seqs_override: int | None = None,
) -> None:
    n_seqs = len(q_lens)
    if max_seqs is None:
        max_seqs = max(80, n_seqs)
    if k_scales is None:
        k_scales = (1.0,) * num_layers
    if v_scales is None:
        v_scales = (1024.0,) * num_layers

    kc_init = tuple(
        jnp.asarray(
            rng.uniform(-4.0, 4.0, size=(n_pages, 2, 32, 4, page_size))
        ).astype(jnp.float8_e4m3fn)
        for _ in range(num_layers)
    )
    all_k = jnp.asarray(
        rng.standard_normal((num_layers, t_tot, 1, 128)).astype(np.float32)
    ).astype(jnp.bfloat16)
    all_v = jnp.asarray(
        rng.standard_normal((num_layers, t_tot, 1, 128)).astype(np.float32) * 50.0
    ).astype(jnp.bfloat16)

    cu_q = np.zeros((max_seqs + 1,), dtype=np.int32)
    seq_lens = np.zeros((max_seqs,), dtype=np.int32)
    block_tables = np.zeros((max_seqs, max_pages_per_seq), dtype=np.int32)

    cur_q = 0
    next_page = 0
    for s in range(n_seqs):
        cu_q[s] = cur_q
        cur_q += q_lens[s]
        cu_q[s + 1] = cur_q
        seq_lens[s] = kv_starts[s] + q_lens[s]
        if alias_mode == "intra_batch" and s in (1, 2):
            block_tables[s, :] = block_tables[0, :]
        elif alias_mode == "cross_slot" and s == 5:
            # Slot 0 has seq 0..3; Slot 1 has seq 4..7 -> seq 5 aliases seq 1 in prev_slot!
            block_tables[s, :] = block_tables[1, :]
        else:
            for p in range(max_pages_per_seq):
                block_tables[s, p] = next_page % n_pages
                next_page += 1
    for s in range(n_seqs, max_seqs):
        cu_q[s + 1] = cur_q

    active_n = n_seqs if n_seqs_override is None else n_seqs_override
    rd = jnp.asarray([active_n, active_n, active_n], dtype=jnp.int32)

    out_v1 = dkv.dspark_direct_kv_write_multilayer_jax(
        kc_init,
        all_k,
        all_v,
        jnp.asarray(seq_lens),
        jnp.asarray(block_tables.reshape(-1)),
        jnp.asarray(cu_q),
        rd,
        k_scales=k_scales,
        v_scales=v_scales,
        use_v2=False,
        interpret=True,
    )
    out_v2 = dkv.dspark_direct_kv_write_multilayer_jax(
        kc_init,
        all_k,
        all_v,
        jnp.asarray(seq_lens),
        jnp.asarray(block_tables.reshape(-1)),
        jnp.asarray(cu_q),
        rd,
        k_scales=k_scales,
        v_scales=v_scales,
        use_v2=True,
        interpret=True,
    )
    for li in range(num_layers):
        b1 = np.asarray(out_v1[li]).view(np.uint8)
        b2 = np.asarray(out_v2[li]).view(np.uint8)
        assert int(np.sum(b1 != b2)) == 0, f"Byte mismatch on layer {li}"


def test_env_flag_default_off(monkeypatch):
    monkeypatch.delenv("TPU_DFLASH_DIRECT_KV_WRITE_V2", raising=False)
    assert not dkv.dflash_direct_kv_write_v2_enabled()
    monkeypatch.setenv("TPU_DFLASH_DIRECT_KV_WRITE_V2", "1")
    assert dkv.dflash_direct_kv_write_v2_enabled()
    monkeypatch.setenv("TPU_DFLASH_DIRECT_KV_WRITE_V2", "0")
    assert not dkv.dflash_direct_kv_write_v2_enabled()


def test_v2_decode_c16_straddles_and_zero():
    rng = np.random.default_rng(2027)
    q = [9, 0, 5, 9, 1, 8, 9, 3, 9, 7, 9, 9, 2, 9, 6, 9]
    ks = [125, 100, 509, 250, 0, 127, 511, 64, 1020, 380, 128, 255, 510, 800, 1023, 400]
    _run_parity_case(rng, q, ks, t_tot=144)


def test_v2_decode_c78_and_c96_production():
    rng = np.random.default_rng(2028)
    q78 = [int(x) for x in rng.integers(1, 10, size=78)]
    ks78 = [int(x) for x in rng.integers(0, 2000, size=78)]
    _run_parity_case(rng, q78, ks78, t_tot=704, max_seqs=80)

    q96 = [int(x) for x in rng.integers(1, 10, size=96)]
    ks96 = [int(x) for x in rng.integers(0, 2000, size=96)]
    _run_parity_case(rng, q96, ks96, t_tot=864, max_seqs=96, n_pages=768)


def test_v2_worklist_straddle_bound_128_seqs():
    """Straddle worklist bound regression: max_seqs=128, T=512 -> 257 blocks > 256 in VMEM mode."""
    rng = np.random.default_rng(2029)
    # 1 seq with q=130 straddling 2 boundaries (3 blks) + 127 seqs with q=3 straddling 1 (254 blks) = 257 > 256!
    q = [130] + [3] * 127
    ks = [127] * 128
    _run_parity_case(
        rng,
        q,
        ks,
        t_tot=512,
        num_layers=1,
        max_seqs=128,
        n_pages=256,
        max_pages_per_seq=2,
    )


def test_v2_empty_batch_noop():
    rng = np.random.default_rng(2030)
    _run_parity_case(rng, [9, 9], [10, 20], t_tot=64, n_seqs_override=0)


def test_v2_mixed_prefill_decode_vmem():
    rng = np.random.default_rng(2031)
    q = [512, 300, 128, 9, 7, 257]
    ks = [0, 50, 128, 510, 125, 100]
    _run_parity_case(rng, q, ks, t_tot=1536)


def test_v2_large_prefill_hbm_and_multiflush():
    """t_pad > 2048 -> HBM pl.ANY + 5-layer concurrent path + multi-chunk worklist."""
    rng = np.random.default_rng(2032)
    q = [1024, 900, 350, 9]
    ks = [0, 64, 510, 1020]
    _run_parity_case(rng, q, ks, t_tot=2304)


def test_v2_adversarial_same_page_aliasing():
    """Verifies SMEM alias guard for both intra-batch and cross-slot page aliasing."""
    rng = np.random.default_rng(2033)
    # Intra-batch aliasing: seqs 0, 1, 2 share same page & 128-tok tile
    _run_parity_case(rng, [4, 4, 4, 9, 9], [10, 14, 18, 125, 250], t_tot=64, alias_mode="intra_batch")
    # Cross-slot aliasing: seq 5 (slot 1) aliases seq 1 (slot 0 in-flight writeback!)
    _run_parity_case(
        rng,
        [4, 4, 4, 4, 4, 4, 4, 4],
        [10, 20, 30, 40, 50, 24, 70, 80],
        t_tot=64,
        alias_mode="cross_slot",
    )


def test_v2_heterogeneous_per_layer_scales():
    rng = np.random.default_rng(2034)
    q = [9, 7, 5, 9, 3]
    ks = [125, 510, 0, 255, 1020]
    _run_parity_case(
        rng,
        q,
        ks,
        t_tot=144,
        k_scales=(0.5, 1.0, 2.0, 0.25, 4.0),
        v_scales=(256.0, 512.0, 1024.0, 2048.0, 128.0),
    )


@pytest.mark.parametrize(
    "t_tokens,expect_vmem",
    [
        (144, True),
        (704, True),
        (832, True),
        (864, True),
        (896, True),
        (9216, False),
        (25600, False),
        (33792, False),
    ],
)
def test_v2_tpu7x_mlir_xray(t_tokens: int, expect_vmem: bool):
    k_scales = (1.0,) * 5
    v_scales = (1024.0,) * 5
    kcs = [jax.ShapeDtypeStruct((512, 2, 32, 4, 512), jnp.float8_e4m3fn) for _ in range(5)]
    specs = kcs + [
        jax.ShapeDtypeStruct((5, t_tokens, 1, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((5, t_tokens, 1, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((96,), jnp.int32),
        jax.ShapeDtypeStruct((96 * 64,), jnp.int32),
        jax.ShapeDtypeStruct((97,), jnp.int32),
        jax.ShapeDtypeStruct((3,), jnp.int32),
    ]
    res = _audit_tpu7x_mlir(
        lambda k0, k1, k2, k3, k4, ak, av, sl, bt, qs, rd: dkv.dspark_direct_kv_write_multilayer_jax(
            (k0, k1, k2, k3, k4),
            ak,
            av,
            sl,
            bt,
            qs,
            rd,
            k_scales=k_scales,
            v_scales=v_scales,
            use_v2=True,
        ),
        specs,
    )
    assert res["maxV"] <= 4.0 and res["gt16"] == 0, f"T={t_tokens}: VREG spill maxV={res['maxV']}"
    assert res["bf16_r8"] == 0, f"T={t_tokens}: bf16_r8={res['bf16_r8']}"
    assert res["divf"] == 0, f"T={t_tokens}: divf={res['divf']}"
    assert res["hbm_decl"] == 0, f"T={t_tokens}: pltpu.HBM leaked ({res['hbm_decl']})"
    assert res["has_assume_128"], f"T={t_tokens}: missing tpu.assume_multiple 128"
    assert res["has_vmem_limit_16m"], f"T={t_tokens}: missing 16 MiB vmem_limit_bytes"
    if expect_vmem:
        assert res["has_vmem_4d"], f"T={t_tokens}: expected 4D VMEM memref<5x2x32x...xi32>"
    expected_tag = "vmem" if expect_vmem else "hbm"
    assert f"dspark_direct_kv_write_v2_l5_{expected_tag}" in res["hlo_txt"]
