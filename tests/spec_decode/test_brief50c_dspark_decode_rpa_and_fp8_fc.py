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
"""TPU7x MLIR, detect_races=True 0-bit parity, and multi-scale FP8 accuracy tests
for Research Brief #50 Lane C:
  - C1: TPU_BATCHED_RPA_DECODE_ONLY_DRAFT=1 (decode_only=True in batched_rpa/wrapper.py
        & layers/adapter/attention.py -> 0 stablehlo.if/case, 0 RPAm, 0-bit diff)
  - C2: TPU_DFLASH_FC_FP8=1 (zero-cat per-block FP8 DFlash.fc -> +335.5 MiB/core,
        0 stablehlo.concatenate/DUS, cos > 0.999 beating monolithic FP8).
"""
from __future__ import annotations

import ast
import os
import py_compile
import re
import sys
import types

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
from jax import export as jexport
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

_SRC_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "src", "vllm_torchtpu")
)


def _ensure_stub_pkgs() -> None:
    """Import batched_rpa & quantized_matmul without importing torch-dependent root."""
    for mod_name in (
        "vllm_torchtpu",
        "vllm_torchtpu.kernels",
        "vllm_torchtpu.kernels.experimental",
        "vllm_torchtpu.kernels.experimental.batched_rpa",
        "vllm_torchtpu.kernels.quantized_matmul",
    ):
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__path__ = [os.path.join(_SRC_ROOT, *mod_name.split(".")[1:])]
            sys.modules[mod_name] = m


_ensure_stub_pkgs()
from vllm_torchtpu.kernels.experimental.batched_rpa import configs, kernel as rpa_kernel_mod, wrapper
from vllm_torchtpu.kernels.quantized_matmul import util as qmm_util


def test_syntax_and_default_off_guards():
    """All 3 modified files compile cleanly and default OFF."""
    for rel in (
        "kernels/experimental/batched_rpa/wrapper.py",
        "layers/adapter/attention.py",
        "spec_decode/dflash.py",
    ):
        p = os.path.join(_SRC_ROOT, rel)
        py_compile.compile(p, doraise=True)

    dflash_src = open(os.path.join(_SRC_ROOT, "spec_decode/dflash.py")).read()
    assert 'os.environ.get(\n            "TPU_BATCHED_RPA_DECODE_ONLY_DRAFT", "0"' in dflash_src
    assert 'os.environ.get("TPU_DFLASH_FC_FP8", "0")' in dflash_src

    # Verify decode_only defaults to False in wrapper.py and attention.py
    wrapper_src = open(os.path.join(_SRC_ROOT, "kernels/experimental/batched_rpa/wrapper.py")).read()
    assert "decode_only: bool = False" in wrapper_src
    attn_src = open(os.path.join(_SRC_ROOT, "layers/adapter/attention.py")).read()
    assert "decode_only: bool = False" in attn_src
    # Verify decode_only is part of config_key, registry_key, and entry_kwargs in attention.py
    assert attn_src.count("self.decode_only") == 3
    # Verify dflash.py resets decode_only=False around context prefill fallback
    assert "orig_decode_only = getattr(attn_impl, \"decode_only\", False)" in dflash_src
    # Parse AST cleanly
    ast.parse(dflash_src)
    ast.parse(attn_src)
    ast.parse(wrapper_src)


@pytest.mark.parametrize("T", [144, 256, 384, 576, 704])
def test_c1_tpu7x_mlir_zero_cond_zero_rpam(T: int, monkeypatch: pytest.MonkeyPatch):
    """Exact Ergo DSpark Draft geometry: decode_only=True eliminates both lax.cond
    branches (2 -> 0), dead MIXED schedule (2 -> 1), and dead RPAm (1 -> 0)."""
    monkeypatch.setenv("TPU_BATCHED_RPA_LONG_SWA_DECODE_BKV_SZ", "9728")
    monkeypatch.setenv("TPU_BATCHED_RPA_SKIP_EMPTY_PASS", "1")
    monkeypatch.setenv("TPU_BATCHED_RPA_SKIP_KV_ZERO_INIT", "1")
    monkeypatch.setenv("TPU_BATCHED_RPA_UNMASKED_INTERIOR", "1")

    tpu7x_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: tpu7x_info)

    nq, nkv, hd = 4, 1, 128
    num_pages, page_size, max_seqs, max_pps = 12197, 512, 72, 96
    kv_shape = wrapper.get_kv_cache_shape(
        num_pages,
        page_size,
        nkv,
        hd,
        jnp.float8_e4m3fn,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        chip_version=pltpu.ChipVersion.TPU_7X,
    )
    tpu1 = AbstractMesh((1,), ("d",), abstract_device=AbstractDevice("TPU7x", 2, "tpu"))
    sh1 = NamedSharding(tpu1, P())
    q_s = jax.ShapeDtypeStruct((T, nq, hd), jnp.bfloat16, sharding=sh1)
    k_s = jax.ShapeDtypeStruct((T, nkv, hd), jnp.float8_e4m3fn, sharding=sh1)
    v_s = jax.ShapeDtypeStruct((T, nkv, hd), jnp.float8_e4m3fn, sharding=sh1)
    kv_s = jax.ShapeDtypeStruct(kv_shape, jnp.float8_e4m3fn, sharding=sh1)
    kvl_s = jax.ShapeDtypeStruct((max_seqs,), jnp.int32, sharding=sh1)
    pi_s = jax.ShapeDtypeStruct((max_seqs * max_pps,), jnp.int32, sharding=sh1)
    cql_s = jax.ShapeDtypeStruct((max_seqs + 1,), jnp.int32, sharding=sh1)
    dist_s = jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh1)

    def _lower(decode_only: bool):
        def fn(q, k, v, kv, kvl, pi, cql, dist):
            return wrapper.ragged_paged_attention(
                q, k, v, kv, kvl, pi, cql, dist,
                sm_scale=1.0 / np.sqrt(hd),
                sliding_window=32768,
                k_scale=1.0,
                v_scale=1024.0,
                kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
                decode_query_size=9,
                skip_empty_pass=True,
                unmasked_interior_prefill=True,
                skip_kv_zero_init=True,
                decode_only=decode_only,
            )

        with jax.sharding.use_abstract_mesh(tpu1):
            exp = jexport.export(jax.jit(fn, donate_argnums=(3,)), platforms=("tpu",))(
                q_s, k_s, v_s, kv_s, kvl_s, pi_s, cql_s, dist_s
            )
        txt = exp.mlir_module()
        return (
            len(re.findall(r"stablehlo\.(?:if|case)\b", txt)),
            txt.count("tpu_custom_call"),
            len(re.findall(r"rpa_metadata_schedule", txt)),
            len(re.findall(r"RPAd-", txt)),
            len(re.findall(r"RPAm-", txt)),
        )

    c0, cc0, s0, d0, m0 = _lower(False)
    c1, cc1, s1, d1, m1 = _lower(True)
    assert c0 == 2 and cc0 == 4 and m0 > 0
    assert c1 == 0 and cc1 == 2 and m1 == 0 and d1 > 0 and s1 == s0 // 2


@pytest.mark.parametrize("n_live", [0, 1, 2, 4])
def test_c1_real_schedule_detect_races_0bit_parity(n_live: int, monkeypatch: pytest.MonkeyPatch):
    """Real Pallas schedule generator under InterpretParams(detect_races=True):
    0-bit diff between decode_only=True and decode_only=False across n_live=0..4."""
    monkeypatch.setenv("TPU_BATCHED_RPA_LONG_SWA_DECODE_BKV_SZ", "0")
    tpu7x_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: tpu7x_info)

    orig_pallas_call = pl.pallas_call

    def _cpu_pallas_call(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(detect_races=True)
        return orig_pallas_call(*args, **kwargs)

    traced_modes = []

    def _oracle_rpa_kernel(
        cu_q_lens, q_offsets, kv_cache_lens, kv_new_lens, schedule_hbm,
        o_hbm_alias_q_hbm, new_kv_hbm, kv_cache, lse_hbm_in, *, cfgs, computer_cls
    ):
        traced_modes.append(cfgs.mode)
        steps = schedule_hbm.actual_steps[0]
        leaves = jax.tree_util.tree_leaves(schedule_hbm)
        sig = (
            sum(jnp.sum(x.astype(jnp.float32)) for x in leaves[:3]) * 1e-6
        ).astype(o_hbm_alias_q_hbm.dtype)
        o_mod = jnp.where(steps > 0, o_hbm_alias_q_hbm + sig, o_hbm_alias_q_hbm)
        return o_mod, kv_cache, lse_hbm_in

    monkeypatch.setattr(pl, "pallas_call", _cpu_pallas_call)
    monkeypatch.setattr(rpa_kernel_mod, "rpa_kernel", _oracle_rpa_kernel)

    rng = np.random.default_rng(42 + n_live)
    T_p, nq_p, nkv_p, hd_p = 32, 4, 1, 128
    ps_p, npg_p, mseq_p, mpps_p = 128, 32, 4, 4
    dec_bs = configs.BlockSizes(bq_sz=8, bq_c_sz=8, bkv_sz=256, batch_size=2)
    pre_bs = configs.BlockSizes(bq_sz=128, bq_c_sz=128, bkv_sz=128, batch_size=1)
    kv_shape_p = wrapper.get_kv_cache_shape(
        npg_p, ps_p, nkv_p, hd_p, jnp.float8_e4m3fn,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        chip_version=pltpu.ChipVersion.TPU_7X,
    )
    q_arr = jnp.array(rng.standard_normal((T_p, nq_p, hd_p)), dtype=jnp.bfloat16)
    k_arr = jnp.array(np.clip(rng.standard_normal((T_p, nkv_p, hd_p)), -4, 4), dtype=jnp.float8_e4m3fn)
    v_arr = jnp.array(np.clip(rng.standard_normal((T_p, nkv_p, hd_p)), -4, 4), dtype=jnp.float8_e4m3fn)
    kv_np = np.clip(rng.standard_normal(kv_shape_p), -4, 4)
    q_lens = [8 if i < n_live else 0 for i in range(mseq_p)]
    cu_q = np.cumsum([0] + q_lens).astype(np.int32)
    kv_lens = np.array(
        [32 + 17 * i + q_lens[i] if i < n_live else 0 for i in range(mseq_p)],
        dtype=np.int32,
    )
    pi = np.arange(mseq_p * mpps_p, dtype=np.int32) % npg_p
    dist = np.array([n_live, n_live, n_live], dtype=np.int32)

    o_ref, kv_ref = wrapper.ragged_paged_attention(
        q_arr, k_arr, v_arr, jnp.array(kv_np, dtype=jnp.float8_e4m3fn),
        jnp.array(kv_lens), jnp.array(pi), jnp.array(cu_q), jnp.array(dist),
        sm_scale=1.0 / np.sqrt(hd_p), sliding_window=32768, k_scale=1.0, v_scale=1.0,
        decode_block_sizes=dec_bs, prefill_block_sizes=pre_bs,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE, decode_query_size=8,
        skip_empty_pass=True, skip_kv_zero_init=True, decode_only=False,
    )
    traced_modes.clear()
    o_new, kv_new = wrapper.ragged_paged_attention(
        q_arr, k_arr, v_arr, jnp.array(kv_np, dtype=jnp.float8_e4m3fn),
        jnp.array(kv_lens), jnp.array(pi), jnp.array(cu_q), jnp.array(dist),
        sm_scale=1.0 / np.sqrt(hd_p), sliding_window=32768, k_scale=1.0, v_scale=1.0,
        decode_block_sizes=dec_bs, prefill_block_sizes=pre_bs,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE, decode_query_size=8,
        skip_empty_pass=True, skip_kv_zero_init=True, decode_only=True,
    )
    assert configs.RpaCase.MIXED not in traced_modes
    assert np.array_equal(np.asarray(o_ref).view(np.uint16), np.asarray(o_new).view(np.uint16))
    assert np.array_equal(np.asarray(kv_ref).view(np.uint8), np.asarray(kv_new).view(np.uint8))


def _quant_kn(w_kn: jax.Array):
    wf = w_kn.astype(jnp.float32)
    amax = jnp.max(jnp.abs(wf), axis=0)
    sc = jnp.where(amax > 0.0, amax * (1.0 / 448.0), jnp.ones_like(amax))
    inv = jnp.where(amax > 0.0, 448.0 / amax, jnp.zeros_like(amax))
    wq = jnp.clip(wf * inv[None, :], -448.0, 448.0).astype(jnp.float8_e4m3fn)
    return wq, sc


def _run_block_fp8(hs, wqs, wscs):
    acc = None
    for h_i, wq, wsc in zip(hs, wqs, wscs):
        xq, xsc = qmm_util.quantize_tensor(h_i, jnp.float8_e4m3fn)
        part = qmm_util.xla_prequantized_matmul(xq, xsc, wq, wsc, out_dtype=jnp.float32)
        acc = part if acc is None else (acc + part)
    return acc.astype(jnp.bfloat16)


@pytest.mark.parametrize("T_m", [256, 384, 576, 704, 1600])
def test_c2_full_size_mlir_zero_cat_five_fp8_dots(T_m: int):
    """Exact Ergo-dspark [T, 8192] x 5 blocks -> 0 concat, 0 DUS, 5 FP8 dots."""
    hs_s = [jax.ShapeDtypeStruct((T_m, 8192), jnp.bfloat16) for _ in range(5)]
    wqs_s = [jax.ShapeDtypeStruct((8192, 8192), jnp.float8_e4m3fn) for _ in range(5)]
    wscs_s = [jax.ShapeDtypeStruct((8192,), jnp.float32) for _ in range(5)]
    ml = jax.jit(_run_block_fp8).lower(hs_s, wqs_s, wscs_s).as_text()
    assert ml.count("stablehlo.concatenate") == 0
    assert ml.count("stablehlo.dynamic_update_slice") == 0
    assert ml.count("dot_general") == 5
    assert "f8E4M3FN" in ml


def test_c2_multiscale_accuracy_beats_monolithic_fp8():
    """Realistic 5-layer aux hidden states (4x RMS spread): per-block FP8 achieves
    cos > 0.999 and strictly lower L2 error than monolithic FP8."""
    rng = np.random.default_rng(123)
    H_in, H_out = 512, 512
    layer_rms = [0.6, 1.0, 1.5, 2.2, 3.0]
    w_rms = [1.8, 1.2, 1.0, 0.7, 0.45]
    h_list = [jnp.array(rng.standard_normal((256, H_in)) * r, dtype=jnp.bfloat16) for r in layer_rms]
    w_blocks = [jnp.array(rng.standard_normal((H_in, H_out)) * r / np.sqrt(H_in), dtype=jnp.bfloat16) for r in w_rms]
    w_full = jnp.concatenate(w_blocks, axis=0)

    ref = jnp.matmul(jnp.concatenate(h_list, axis=-1), w_full, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    w_q_blks, w_sc_blks = zip(*[_quant_kn(wb) for wb in w_blocks])
    w_q_mono, w_sc_mono = _quant_kn(w_full)

    out_blk = _run_block_fp8(h_list, w_q_blks, w_sc_blks)
    cat = jnp.concatenate(h_list, axis=-1)
    xq_m, xsc_m = qmm_util.quantize_tensor(cat, jnp.float8_e4m3fn)
    out_mono = qmm_util.xla_prequantized_matmul(xq_m, xsc_m, w_q_mono, w_sc_mono, out_dtype=jnp.bfloat16)

    def _l2_cos(a, b):
        af, bf = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
        return float(np.linalg.norm(af - bf) / np.linalg.norm(bf)), float(
            np.sum(af * bf) / (np.linalg.norm(af) * np.linalg.norm(bf))
        )

    l2_blk, cos_blk = _l2_cos(out_blk, ref)
    l2_mono, cos_mono = _l2_cos(out_mono, ref)
    assert cos_blk > 0.999 and l2_blk < l2_mono
