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
            return_value=tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion.TPU_7X, 1),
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


def _attention_input_hbm_indices(mlir: str) -> set[int]:
    for m in re.finditer(r'backend_config = "(.*?)"', mlir):
        raw = m.group(1).replace(r"\22", '"')
        if "output_memory_space_colors" not in raw:
            continue
        cfg = json.loads(raw)
        return {
            entry["operand_index"]
            for entry in cfg["custom_call_config"].get("input_memory_space_colors", [])
            if entry.get("color") == 0
        }
    raise AssertionError(
        "attention custom_call with output_memory_space_colors not found"
    )


def test_sparse_ragged_paged_attention_q_vmem_static_and_gating():
    """Real `jax.export.export` through `sparse_ragged_paged_attention` verifies
    `q_vmem` is in `static_argnames` and gated by `out_vmem > 0` and single-chunk."""
    tokens, heads, topk, cap = 64, 32, 2048, 512
    pages, page_size = 32, 256
    S = jax.ShapeDtypeStruct

    def _export_wrapper(*, out_vmem: int, q_vmem: bool, chunk_size: int = 512) -> str:
        def fn(q, nope, rope, topk_idx, block_tables, cu_q_lens, dist, q_pe):
            return sparse_mla.sparse_ragged_paged_attention(
                q,
                nope,
                rope,
                topk_idx,
                block_tables,
                cu_q_lens,
                dist,
                sm_scale=0.125,
                k_scale=0.75,
                return_lse=True,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                gather_and_attention_chunk_size=chunk_size,
                topk_cap=cap,
                small_chunk_batch_size=4,
                small_chunk_tokens=32,
                q_pe=q_pe,
                lse_lane_dense=True,
                lse_mask_empty=True,
                is_dcp_mode=True,
                fused_window_prep=True,
                decode_row_widths=(128, 256, 384),
                decode_body_levers=sparse_mla.DECODE_BODY_DEFAULT,
                out_vmem=out_vmem,
                q_vmem=q_vmem,
            )

        from jax._src import tpu_info as jax_tpu_info

        info_7x = tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion.TPU_7X, 1)
        with (
            mock.patch.object(jax_tpu_info, "get_tpu_info", return_value=info_7x),
            mock.patch.object(jax_tpu_info, "is_tpu_device", return_value=True),
            mock.patch.object(tpu_info, "get_tpu_info", return_value=info_7x),
            mock.patch.object(tpu_info, "is_tpu_device", return_value=True),
            mock.patch.object(pltpu, "get_tpu_info", return_value=info_7x),
        ):
            exported = jax.export.export(jax.jit(fn), platforms=["tpu"])(
                S((tokens, heads, 512), jnp.bfloat16),
                S((pages, page_size, 128), jnp.uint32),
                S((pages, page_size // 4, 128), jnp.uint32),
                S((tokens, topk), jnp.int32),
                S((pages * 16,), jnp.int32),
                S((17,), jnp.int32),
                S((3,), jnp.int32),
                S((tokens, heads, 64), jnp.bfloat16),
            )
            return exported.mlir_module()

    ov = 32 * 1024 * 1024
    mlir_ov_off = _export_wrapper(out_vmem=ov, q_vmem=False)
    mlir_ov_on = _export_wrapper(out_vmem=ov, q_vmem=True)
    mlir_no_ov = _export_wrapper(out_vmem=0, q_vmem=True)
    mlir_multi = _export_wrapper(out_vmem=ov, q_vmem=True, chunk_size=32)

    assert "-ov" in mlir_ov_off and "-ov-qv" not in mlir_ov_off
    assert "-ov-qv" in mlir_ov_on
    assert "-ov" not in mlir_no_ov and "-ov-qv" not in mlir_no_ov
    assert "-ov" not in mlir_multi and "-ov-qv" not in mlir_multi
    # q and q_pe are unpinned when q_vmem=True under single-chunk out_vmem.
    assert len(_attention_input_hbm_indices(mlir_ov_on)) == (
        len(_attention_input_hbm_indices(mlir_ov_off)) - 2
    )


def test_sparse_mla_attention_dcp_forwards_q_vmem(monkeypatch):
    """`sparse_mla_attention_dcp` forwards `q_vmem` gated by
    `TPU_DCP_MLA_Q_VMEM_MAX_TOKENS` and warns once if it exceeds
    `TPU_DCP_MLA_OUT_VMEM_MAX_TOKENS`."""
    from jax.sharding import NamedSharding, PartitionSpec

    from vllm_torchtpu.kernels.deepseek_v4 import streamindex_topk
    from vllm_torchtpu.kernels.mla import kv_cache_utils
    from vllm_torchtpu.layers.core import attention_interface

    tokens, dcp_size, heads, topk = 64, 2, 16, 128
    pages, page_size = 8, 256
    nope_spec = kv_cache_utils.SparseMLAKVCacheSpec.create(
        kv_cache_utils.KVCacheType.NOPE,
        kv_cache_utils.KVCacheLayout.SPARSECORE,
        num_pages=pages,
        page_size=page_size,
        head_dim=512,
    )
    rope_spec = kv_cache_utils.SparseMLAKVCacheSpec.create(
        kv_cache_utils.KVCacheType.ROPE,
        kv_cache_utils.KVCacheLayout.SPARSECORE,
        num_pages=pages,
        page_size=page_size,
        head_dim=64,
    )
    dcp_axis = streamindex_topk.DCP_AXIS_NAME
    mesh = jax.sharding.AbstractMesh((dcp_size,), (dcp_axis,))
    sharded = NamedSharding(mesh, PartitionSpec(dcp_axis))
    replicated = NamedSharding(mesh, PartitionSpec())
    S = jax.ShapeDtypeStruct

    recorded: list[dict] = []
    warnings: list[tuple] = []

    def _fake_attn(q, *args, **kwargs):
        recorded.append({"out_vmem": kwargs["out_vmem"], "q_vmem": kwargs["q_vmem"]})
        out = jnp.zeros((q.shape[0], q.shape[1], 512), q.dtype)
        lse = jnp.zeros((q.shape[0], q.shape[1]), jnp.float32)
        return (out, lse)

    monkeypatch.setattr(
        attention_interface.sparse_mla_kernel,
        "sparse_ragged_paged_attention",
        _fake_attn,
    )
    monkeypatch.setattr(
        attention_interface,
        "update_sparse_mla_kv_cache_dcp",
        lambda nope, rope, *a, **kw: (nope, rope),
    )
    monkeypatch.setattr(
        attention_interface.logger, "warning_once", lambda *a: warnings.append(a)
    )
    monkeypatch.setenv("TPU_MLA_KV_WRITE_IN_GATHER", "0")
    monkeypatch.setenv("TPU_DCP_MLA_OUT_VMEM_MAX_TOKENS", "64")

    def _trace(q_vmem_max: int):
        recorded.clear()
        monkeypatch.setenv("TPU_DCP_MLA_Q_VMEM_MAX_TOKENS", str(q_vmem_max))
        jax.eval_shape(
            lambda ql, qp, kvc, kpe, cn, cr, ti, sl, bt, qsl, dist: (
                attention_interface.sparse_mla_attention_dcp(
                    ql,
                    qp,
                    kvc,
                    kpe,
                    cn,
                    cr,
                    ti,
                    sl,
                    bt,
                    qsl,
                    dist,
                    mesh=mesh,
                    nope_spec=nope_spec,
                    rope_spec=rope_spec,
                    dcp_size=dcp_size,
                    interleave_size=1,
                )
            ),
            S((tokens, heads, 512), jnp.bfloat16, sharding=replicated),
            S((tokens, heads, 64), jnp.bfloat16, sharding=replicated),
            S((tokens, 512), jnp.bfloat16, sharding=replicated),
            S((tokens, 64), jnp.bfloat16, sharding=replicated),
            S(
                (dcp_size * nope_spec.shape[0], *nope_spec.shape[1:]),
                nope_spec.jax_dtype,
                sharding=sharded,
            ),
            S(
                (dcp_size * rope_spec.shape[0], *rope_spec.shape[1:]),
                rope_spec.jax_dtype,
                sharding=sharded,
            ),
            S((dcp_size * tokens, topk), jnp.int32, sharding=sharded),
            S((16,), jnp.int32, sharding=replicated),
            S((pages * 16,), jnp.int32, sharding=replicated),
            S((17,), jnp.int32, sharding=replicated),
            S((3,), jnp.int32, sharding=replicated),
        )
        assert len(recorded) == 1
        return recorded[0]

    assert _trace(0)["q_vmem"] is False
    assert _trace(64)["q_vmem"] is True
    assert _trace(32)["q_vmem"] is False
    assert warnings == []

    # Setting q_vmem cutoff above out_vmem cutoff triggers warning_once.
    assert _trace(128)["q_vmem"] is True
    assert len(warnings) == 1
    assert warnings[0][1:3] == (128, 64)
