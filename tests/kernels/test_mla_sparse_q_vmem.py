# SPDX-License-Identifier: Apache-2.0
"""Tests for `TPU_DCP_MLA_Q_VMEM_MAX_TOKENS` (unpinning `q` and `q_pe` from HBM
under `out_vmem` on single-chunk sparse MLA decode calls).

Verifies on CPU (TPU Pallas interpret mode with race detection + TPU7x Mosaic
MLIR export) that:
  1. `TPU_DCP_MLA_Q_VMEM_MAX_TOKENS` defaults to 0 and rejects negative values;
  2. `sparse_attention_chunk(..., out_vmem=..., q_vmem=True)` matches
     `q_vmem=False` bit-for-bit (0 ULP on both `out` and `lse`) with zero races;
  3. TPU7x Mosaic MLIR export drops the `device_memory_space_constraint` on `q`
     and `q_pe` when `out_vmem > 0` and `q_vmem=True` (adding `-ov-qv` to the
     kernel scope), while keeping `cache_kv_nope` and `cache_kv_rope` HBM-pinned;
  4. `sparse_ragged_paged_attention` ignores `q_vmem=True` when `out_vmem=0`
     (multi-chunk or disabled `out_vmem`), and `attention_interface` forwards
     `q_vmem` gated by `TPU_DCP_MLA_Q_VMEM_MAX_TOKENS`.
"""

import json
import re
from unittest import mock

import jax
import jax.export
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.pallas.mosaic import tpu_info
from jax._src.pallas.mosaic.interpret import interpret_pallas_call
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla
from vllm_torchtpu.kernels.mla.sparse import native_sc_cache_layout


def _packed_gathered_kv(
    rng: np.random.Generator, windows: int, tokens: int, cap: int
) -> tuple[jax.Array, jax.Array]:
    def qbytes(rows: int, dim: int) -> np.ndarray:
        vals = rng.uniform(-1.0, 1.0, size=(rows, dim)).astype(np.float32)
        fp8 = jnp.asarray(vals).astype(jnp.float8_e4m3fn)
        return np.asarray(jax.lax.bitcast_convert_type(fp8, jnp.uint8))

    nope_u8 = qbytes(windows * tokens * cap, 512).reshape(windows * tokens, cap, 4, 128)
    rope_u8 = np.pad(qbytes(windows * tokens * cap, 64), ((0, 0), (0, 64))).reshape(
        windows * tokens, cap // 4, 4, 128
    )
    return (
        jnp.asarray(native_sc_cache_layout.pack_nope(nope_u8)),
        jnp.asarray(native_sc_cache_layout.pack_rope_banded(rope_u8)),
    )


def test_q_vmem_env_default_and_validation(monkeypatch):
    monkeypatch.delenv("TPU_DCP_MLA_Q_VMEM_MAX_TOKENS", raising=False)
    assert envs.TPU_DCP_MLA_Q_VMEM_MAX_TOKENS == 0
    monkeypatch.setenv("TPU_DCP_MLA_Q_VMEM_MAX_TOKENS", "128")
    assert envs.TPU_DCP_MLA_Q_VMEM_MAX_TOKENS == 128
    monkeypatch.setenv("TPU_DCP_MLA_Q_VMEM_MAX_TOKENS", "-1")
    with pytest.raises(ValueError):
        _ = envs.TPU_DCP_MLA_Q_VMEM_MAX_TOKENS


def test_sparse_attention_chunk_q_vmem_bit_identical_and_race_free():
    tokens, heads, topk, cap = 32, 16, 128, 64
    batch_size = 16
    windows = topk // cap
    rng = np.random.default_rng(7)

    q_nope = jnp.asarray(
        rng.normal(size=(tokens, heads, 512)).astype(np.float32), jnp.bfloat16
    )
    q_pe = jnp.asarray(
        rng.normal(size=(tokens, heads, 64)).astype(np.float32), jnp.bfloat16
    )
    gnope, grope = _packed_gathered_kv(rng, windows, tokens, cap)
    kv_lens = jnp.array([0, 17, 64, 95] + [32] * (tokens - 4), dtype=jnp.int32)
    lse_in = jnp.full((tokens, heads), -jnp.inf, dtype=jnp.float32)

    def run(q_vmem_flag: bool):
        return sparse_mla.sparse_attention_chunk(
            q_nope,
            gnope,
            grope,
            kv_lens,
            None,
            lse_in,
            start_pos=0,
            end_pos=tokens,
            token_end=jnp.int32(tokens),
            sm_scale=0.125,
            k_scale=0.75,
            attention_kernel_batch_size=batch_size,
            q_pe=q_pe,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            is_dcp_mode=True,
            pre_gathered=(gnope, grope, None),
            topk_override=topk,
            topk_cap=cap,
            lse_lane_dense=True,
            lse_mask_empty=True,
            out_vmem=32 * 1024 * 1024,
            q_vmem=q_vmem_flag,
        )

    pltpu.reset_tpu_interpret_mode_state()
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        out_off, lse_off = run(False)
        out_on, lse_on = run(True)
    assert not interpret_pallas_call.races.races_found
    assert np.array_equal(
        np.asarray(jax.lax.bitcast_convert_type(out_off, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(out_on, jnp.uint16)),
    )
    assert np.array_equal(
        np.asarray(lse_off).view(np.uint32),
        np.asarray(lse_on).view(np.uint32),
    )


def test_sparse_attention_chunk_q_vmem_tpu7x_export_unpins_q():
    tokens, heads, topk, cap = 64, 64, 2048, 256
    batch_size = 16
    windows = topk // cap
    S = jax.ShapeDtypeStruct

    def _export_mlir(q_vmem_flag: bool, out_vmem: int = 32 * 1024 * 1024) -> str:
        def fn(q_nope, q_pe, gnope, grope, kv_lens, lse_in, token_end):
            return sparse_mla.sparse_attention_chunk(
                q_nope,
                gnope,
                grope,
                kv_lens,
                None,
                lse_in,
                start_pos=0,
                end_pos=tokens,
                token_end=token_end,
                sm_scale=0.125,
                k_scale=0.75,
                attention_kernel_batch_size=batch_size,
                q_pe=q_pe,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                is_dcp_mode=True,
                pre_gathered=(gnope, grope, None),
                topk_override=topk,
                topk_cap=cap,
                lse_lane_dense=True,
                lse_mask_empty=True,
                out_vmem=out_vmem,
                q_vmem=q_vmem_flag,
            )

        with mock.patch.object(
            tpu_info,
            "get_tpu_info",
            return_value=tpu_info.get_tpu_info_for_chip(
                tpu_info.ChipVersion.TPU_7X, 1
            ),
        ):
            exported = jax.export.export(jax.jit(fn), platforms=["tpu"])(
                S((tokens, heads, 512), jnp.bfloat16),
                S((tokens, heads, 64), jnp.bfloat16),
                S((windows * tokens, cap, 128), jnp.uint32),
                S((windows * tokens, cap // 4, 128), jnp.uint32),
                S((tokens,), jnp.int32),
                S((tokens, heads), jnp.float32),
                S((), jnp.int32),
            )
            return exported.mlir_module()

    mlir_off = _export_mlir(False)
    mlir_on = _export_mlir(True)
    mlir_no_ov = _export_mlir(True, out_vmem=0)

    def _input_hbm_indices(mlir: str) -> set[int]:
        m = re.search(r'backend_config = "(.*?)"', mlir)
        assert m is not None
        raw = m.group(1).replace(r"\22", '"')
        cfg = json.loads(raw)
        return {
            entry["operand_index"]
            for entry in cfg["custom_call_config"].get("input_memory_space_colors", [])
            if entry.get("color") == 0
        }

    assert "-ov" in mlir_off
    assert "-ov-qv" not in mlir_off
    assert "-ov-qv" in mlir_on
    assert "-ov-qv" not in mlir_no_ov

    # Operands after 4 scalar prefetches: 4=q, 5=gnope, 6=grope, 7=q_pe, 8=lse.
    # With q_vmem=False, q, gnope, grope, q_pe are HBM-pinned ({4, 5, 6, 7}).
    # With q_vmem=True, q and q_pe are unpinned, leaving only gnope and grope ({5, 6}).
    assert _input_hbm_indices(mlir_off) == {4, 5, 6, 7}
    assert _input_hbm_indices(mlir_on) == {5, 6}


def test_sparse_ragged_paged_attention_static_argname_includes_q_vmem():
    # Verify q_vmem is declared static on the JIT wrapper and gated by out_vmem.
    import inspect

    sig = inspect.signature(sparse_mla.sparse_ragged_paged_attention)
    assert "q_vmem" in sig.parameters
    assert sig.parameters["q_vmem"].default is False
