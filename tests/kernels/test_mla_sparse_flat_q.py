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
"""`TPU_MLA_SPARSE_FLAT_Q`: 2D flat `[T, H * 256]` q into `absorb_q` and sparse MLA.

Verifies on CPU (TPU Pallas interpret mode with race detection + TPU7x Mosaic
MLIR export) that:
  1. `sparse_attention_chunk` with 2D `q_pe` (`[T, H * 256]`) + `q_rope_table`
     matches 3D `q_pe` (`[T, H, 256]`) and XLA `rope_reference` bit-for-bit
     (0 ULP on both output and LSE) across empty rows (`kv_len == 0`), partial
     windows, full windows, capped overflow fix-up (`kv_len > topk_cap`),
     default `"pair"` / `"fxskip"` mixed body levers, and small-chunk decode
     fallback;
  2. unused `q_nope` lanes (`0:128`) poisoned with `NaN` in 2D `q_pe` do not
     contaminate `out` or `lse`, while positive-control faults (`skip_q_rope`,
     `rope_swap`) fail;
  3. TPU7x Mosaic MLIR lowering of the combined 4K step (`absorb_q` +
     `sparse_ragged_paged_attention`) consumes `%arg0` (`bf16[4096, 16384]`)
     directly with `dense<[1, 0]>` layout in both kernels without any 3D
     reshape/transpose on `%arg0`.
"""

from unittest import mock

import jax
import jax.export
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.pallas.mosaic import tpu_info
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla.absorb_q import absorb_q
from vllm_torchtpu.kernels.mla.sparse import (
    kernel as sparse_mla,
)
from vllm_torchtpu.kernels.mla.sparse import (
    native_sc_cache_layout,
)


def _bits16(x: jax.Array) -> np.ndarray:
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint16))


def _bits32(x: jax.Array) -> np.ndarray:
    return np.asarray(x).view(np.uint32)


def _rope_tab_and_ref(q_raw: jax.Array, cs: jax.Array) -> tuple[jax.Array, jax.Array]:
    cos, sin = cs[:, :32], cs[:, 32:]
    tab = jnp.stack(
        [
            jnp.concatenate([cos, cos, cos, cos], -1).astype(jnp.float32),
            jnp.concatenate([-sin, sin, -sin, sin], -1).astype(jnp.float32),
        ],
        1,
    )
    x = q_raw[..., 192:]
    q_pe_roped = jnp.concatenate(
        [
            x[..., :32] * cos[:, None, :] - x[..., 32:] * sin[:, None, :],
            x[..., 32:] * cos[:, None, :] + x[..., :32] * sin[:, None, :],
        ],
        -1,
    )
    return tab, q_pe_roped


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


@pytest.mark.parametrize(
    ("heads", "use_live_group_levers"),
    [(16, False), (32, True)],
    ids=["plain_capped_h16", "live_group_pair_fxskip_h32_multichunk"],
)
def test_sparse_attention_chunk_flat_q_pe_cpu_interpret(
    heads: int,
    use_live_group_levers: bool,
):
    tokens, topk, cap = 32, 128, 64
    batch_size = 16
    windows = topk // cap
    rng = np.random.default_rng(100 + heads + int(use_live_group_levers))

    q_nope = jnp.asarray(
        rng.normal(size=(tokens, heads, 512)).astype(np.float32), jnp.bfloat16
    )
    q_raw = jnp.asarray(
        rng.normal(size=(tokens, heads, 256)).astype(np.float32), jnp.bfloat16
    )
    cs = jnp.asarray(rng.normal(size=(tokens, 64)).astype(np.float32), jnp.bfloat16)
    tab, q_pe_roped = _rope_tab_and_ref(q_raw, cs)
    gnope, grope = _packed_gathered_kv(rng, windows, tokens, cap)

    # Row 0: empty (0 -> -inf LSE); row 1: partial (17); row 2: full window (64);
    # row 3: overflow (95 > 64 -> triggers `fixup_capped_overflow`!).
    kv_lens = jnp.array([0, 17, 64, 95] + [32] * (tokens - 4), dtype=jnp.int32)
    lse_in = jnp.full((tokens, heads), -jnp.inf, dtype=jnp.float32)

    live_views = None
    group_tab = None
    group_levers: tuple[str, ...] = ()
    if use_live_group_levers:
        atom = sparse_mla.GATHER_ATOM_ROWS  # 64
        num_groups = tokens // batch_size  # 2
        # All atoms live at group offsets 0, 1 (window 0's two 8-token groups).
        group_tab = jnp.array([1] * num_groups + list(range(num_groups)), jnp.int32)
        block = batch_size * atom
        live_views = (
            gnope.reshape(tokens * topk // block, batch_size, atom, 128),
            grope.reshape(tokens * topk // block, batch_size, atom // 4, 128),
        )
        group_levers = sparse_mla.MIXED_BODY_DEFAULT + sparse_mla.MIXED_KERNEL_V2_LEVERS

    def run(*, q_pe_in, rope_tab=None, fault=None):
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
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            is_dcp_mode=True,
            topk_cap=cap,
            topk_override=topk,
            q_pe=q_pe_in,
            q_rope_table=rope_tab,
            prologue_fault=fault,
            lse_lane_dense=True,
            lse_mask_empty=True,
            group_tab=group_tab,
            group_levers=group_levers,
            pre_gathered=(gnope, grope, live_views),
        )

    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        ref_o, ref_l = run(q_pe_in=q_pe_roped)
        o3d, l3d = run(q_pe_in=q_raw, rope_tab=tab)
        o2d, l2d = run(q_pe_in=q_raw.reshape(tokens, heads * 256), rope_tab=tab)

        # Poison unused q_nope lanes [0:128] with NaN in 2D q_pe.
        q_poison = q_raw.at[:, :, :128].set(jnp.nan).reshape(tokens, heads * 256)
        o2d_poison, l2d_poison = run(q_pe_in=q_poison, rope_tab=tab)

        # Positive controls: skipping or swapping RoPE must fail.
        for bad_fault in ("skip_q_rope", "rope_swap"):
            obad, _ = run(
                q_pe_in=q_raw.reshape(tokens, heads * 256),
                rope_tab=tab,
                fault=bad_fault,
            )
            assert not np.array_equal(_bits16(obad), _bits16(o2d)), bad_fault

    assert jnp.isfinite(o2d).all()
    assert np.isneginf(np.asarray(l2d[0])).all()
    assert np.isfinite(np.asarray(l2d[1:])).all()
    np.testing.assert_array_equal(_bits16(o3d), _bits16(ref_o))
    np.testing.assert_array_equal(_bits32(l3d), _bits32(ref_l))
    np.testing.assert_array_equal(_bits16(o2d), _bits16(o3d))
    np.testing.assert_array_equal(_bits32(l2d), _bits32(l3d))
    np.testing.assert_array_equal(_bits16(o2d_poison), _bits16(o3d))
    np.testing.assert_array_equal(_bits32(l2d_poison), _bits32(l3d))


def test_sparse_attention_chunk_small_chunk_decode_fallback_cpu_interpret():
    """Small decode chunks (`small_chunk=True`, `batch_size=4`) reshape 2D `q_pe`
    cleanly onto the 3D decode path with 0-ULP bit-identity."""
    tokens, heads, topk, cap = 8, 8, 128, 64
    rng = np.random.default_rng(77)
    q_nope = jnp.asarray(
        rng.normal(size=(tokens, heads, 512)).astype(np.float32), jnp.bfloat16
    )
    q_raw = jnp.asarray(
        rng.normal(size=(tokens, heads, 256)).astype(np.float32), jnp.bfloat16
    )
    cs = jnp.asarray(rng.normal(size=(tokens, 64)).astype(np.float32), jnp.bfloat16)
    tab, _ = _rope_tab_and_ref(q_raw, cs)
    gnope, grope = _packed_gathered_kv(rng, topk // cap, tokens, cap)
    kv_lens = jnp.array([0, 32, 64, 80, 16, 16, 0, 0], dtype=jnp.int32)

    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        o3d, l3d = sparse_mla.sparse_attention_chunk(
            q_nope,
            gnope,
            grope,
            kv_lens,
            None,
            None,
            start_pos=0,
            end_pos=tokens,
            token_end=jnp.int32(6),
            sm_scale=0.125,
            k_scale=0.75,
            small_chunk_tokens=16,
            small_chunk_batch_size=4,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            is_dcp_mode=True,
            topk_cap=cap,
            topk_override=topk,
            q_pe=q_raw,
            q_rope_table=tab,
            lse_lane_dense=True,
            lse_mask_empty=True,
            lse_fill=True,
            pre_gathered=(gnope, grope, None),
        )
        o2d, l2d = sparse_mla.sparse_attention_chunk(
            q_nope,
            gnope,
            grope,
            kv_lens,
            None,
            None,
            start_pos=0,
            end_pos=tokens,
            token_end=jnp.int32(6),
            sm_scale=0.125,
            k_scale=0.75,
            small_chunk_tokens=16,
            small_chunk_batch_size=4,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            is_dcp_mode=True,
            topk_cap=cap,
            topk_override=topk,
            q_pe=q_raw.reshape(tokens, heads * 256),
            q_rope_table=tab,
            lse_lane_dense=True,
            lse_mask_empty=True,
            lse_fill=True,
            pre_gathered=(gnope, grope, None),
        )
    np.testing.assert_array_equal(_bits16(o2d), _bits16(o3d))
    np.testing.assert_array_equal(_bits32(l2d), _bits32(l3d))


def test_sparse_ragged_paged_attention_flat_q_pe_validation():
    q = jnp.zeros((16, 8, 512), jnp.bfloat16)
    nope = jnp.zeros((4, 256, 128), jnp.uint32)
    rope = jnp.zeros((4, 64, 128), jnp.uint32)
    topk = jnp.zeros((16, 128), jnp.int32)
    ptab = jnp.zeros((4,), jnp.int32)
    cu = jnp.array([0, 16], jnp.int32)
    dist = jnp.array([0, 0, 1], jnp.int32)
    tab = jnp.zeros((16, 2, 128), jnp.float32)

    # 2D q_pe without q_rope_table must raise.
    with pytest.raises(ValueError, match="q_pe"):
        sparse_mla.sparse_ragged_paged_attention(
            q,
            nope,
            rope,
            topk,
            ptab,
            cu,
            dist,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            q_pe=jnp.zeros((16, 8 * 64), jnp.bfloat16),
        )
    # 2D q_pe with wrong width must raise.
    with pytest.raises(ValueError, match="q_rope_table needs"):
        sparse_mla.sparse_ragged_paged_attention(
            q,
            nope,
            rope,
            topk,
            ptab,
            cu,
            dist,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            q_pe=jnp.zeros((16, 8 * 192), jnp.bfloat16),
            q_rope_table=tab,
        )


def test_combined_4k_tpu7x_mosaic_export_zero_q_relayout():
    """At 4K (`T = 4096, H = 64`), `%arg0` (`bf16[4096, 16384]`) feeds `absorb_q`
    and all 8 `MLA-sparsecore` chunk calls directly with `dense<[1, 0]>` layout
    and zero intermediate reshape/transpose on `%arg0`."""
    info_7x = tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion.TPU_7X, 1)

    def combined_4k(
        q_flat, w_uk_t, nope_cache, rope_cache, topk_idx, page_tab, cu_q, dist, tab_4k
    ):
        ql_nope = absorb_q(q_flat, w_uk_t)
        out, lse = sparse_mla.sparse_ragged_paged_attention(
            ql_nope,
            nope_cache,
            rope_cache,
            topk_idx,
            page_tab,
            cu_q,
            dist,
            sm_scale=0.125,
            k_scale=0.75,
            return_lse=True,
            is_dcp_mode=True,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            gather_and_attention_chunk_size=512,
            topk_cap=512,
            small_chunk_batch_size=4,
            small_chunk_tokens=16,
            lse_lane_dense=True,
            lse_mask_empty=True,
            fused_window_prep=True,
            mixed_live_gather=True,
            mixed_live_widths=(256, 384),
            mixed_body_levers=(
                sparse_mla.MIXED_BODY_DEFAULT + sparse_mla.MIXED_KERNEL_V2_LEVERS
            ),
            mixed_fused_prep=True,
            q_pe=q_flat,
            q_rope_table=tab_4k,
        )
        return out, lse

    with (
        mock.patch("jax._src.tpu_info.get_tpu_info", return_value=info_7x),
        mock.patch.object(tpu_info, "get_tpu_info", return_value=info_7x),
        mock.patch.object(tpu_info, "is_tpu_device", return_value=True),
        mock.patch.object(pltpu, "get_tpu_info", return_value=info_7x),
    ):
        exp = jax.export.export(jax.jit(combined_4k), platforms=("tpu",))(
            jax.ShapeDtypeStruct((4096, 64 * 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((64, 192, 512), jnp.bfloat16),
            jax.ShapeDtypeStruct((64, 256, 128), jnp.uint32),
            jax.ShapeDtypeStruct((64, 64, 128), jnp.uint32),
            jax.ShapeDtypeStruct((4096, 2048), jnp.int32),
            jax.ShapeDtypeStruct((64,), jnp.int32),
            jax.ShapeDtypeStruct((9,), jnp.int32),
            jax.ShapeDtypeStruct((3,), jnp.int32),
            jax.ShapeDtypeStruct((4096, 2, 128), jnp.float32),
        )
    mlir_txt = exp.mlir_module()
    flat_q_lines = [
        ln.strip() for ln in mlir_txt.splitlines() if "tensor<4096x16384xbf16>" in ln
    ]
    custom_calls = [
        ln for ln in flat_q_lines if "stablehlo.custom_call @tpu_custom_call" in ln
    ]
    non_call_ops = [
        ln
        for ln in flat_q_lines
        if "stablehlo.custom_call @tpu_custom_call" not in ln
        and not ln.startswith("func.func ")
        and "call @sparse_ragged_paged_attention(" not in ln
        and "%arg" not in ln.split(":")[0]
    ]
    # 1 absorb_q (`_kernel_flat`) + 8 `MLA-sparsecore` chunk calls = 9 custom calls,
    # and zero reshape/transpose/bitcast ops on `tensor<4096x16384xbf16>`!
    assert len(custom_calls) == 9, len(custom_calls)
    assert non_call_ops == [], non_call_ops
    assert any('kernel_name = "_kernel_flat"' in ln for ln in custom_calls)
    for ln in custom_calls:
        assert "dense<[1, 0]> : tensor<2xindex>" in ln, ln


@pytest.mark.parametrize(
    ("heads", "use_live_group_levers"),
    [(16, False), (32, True)],
    ids=["plain_capped_h16", "live_group_q128_pair_fxskip_h32"],
)
def test_sparse_attention_chunk_flat_ql_nope_and_q_pe128_cpu_interpret(
    heads: int,
    use_live_group_levers: bool,
):
    """2D ql_nope `[T, H * 512]` + 2D q_pe `[T, H * 128]` from
    `fused_qb_absorb(..., flat_out=True)` matches the 3D path bit-for-bit
    (0 ULP on output and LSE) across empty, partial, full, and overflow rows."""
    tokens, topk, cap = 32, 128, 64
    batch_size = 16
    windows = topk // cap
    rng = np.random.default_rng(400 + heads + int(use_live_group_levers))

    q_nope_3d = jnp.asarray(
        rng.normal(size=(tokens, heads, 512)).astype(np.float32), jnp.bfloat16
    )
    q_raw = jnp.asarray(
        rng.normal(size=(tokens, heads, 256)).astype(np.float32), jnp.bfloat16
    )
    q_tail_3d = q_raw[:, :, 128:]
    cs = jnp.asarray(rng.normal(size=(tokens, 64)).astype(np.float32), jnp.bfloat16)
    tab, q_pe_roped = _rope_tab_and_ref(q_raw, cs)
    gnope, grope = _packed_gathered_kv(rng, windows, tokens, cap)

    kv_lens = jnp.array([0, 17, 64, 95] + [32] * (tokens - 4), dtype=jnp.int32)
    lse_in = jnp.full((tokens, heads), -jnp.inf, dtype=jnp.float32)

    live_views = None
    group_tab = None
    group_levers: tuple[str, ...] = ()
    if use_live_group_levers:
        atom = sparse_mla.GATHER_ATOM_ROWS
        num_groups = tokens // batch_size
        group_tab = jnp.array([1] * num_groups + list(range(num_groups)), jnp.int32)
        block = batch_size * atom
        live_views = (
            gnope.reshape(tokens * topk // block, batch_size, atom, 128),
            grope.reshape(tokens * topk // block, batch_size, atom // 4, 128),
        )
        group_levers = sparse_mla.MIXED_BODY_DEFAULT + sparse_mla.MIXED_KERNEL_V2_LEVERS

    def run(*, q_in, q_pe_in, rope_tab=None, small_decode=False):
        return sparse_mla.sparse_attention_chunk(
            q_in,
            gnope,
            grope,
            kv_lens,
            None,
            None if small_decode else lse_in,
            start_pos=0,
            end_pos=tokens,
            token_end=jnp.int32(tokens),
            sm_scale=0.125,
            k_scale=0.75,
            attention_kernel_batch_size=batch_size,
            small_chunk_tokens=64 if small_decode else 0,
            small_chunk_batch_size=4 if small_decode else None,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            is_dcp_mode=True,
            topk_cap=cap,
            topk_override=topk,
            q_pe=q_pe_in,
            q_rope_table=rope_tab,
            lse_lane_dense=True,
            lse_mask_empty=True,
            lse_fill=small_decode,
            group_tab=None if small_decode else group_tab,
            group_levers=() if small_decode else group_levers,
            pre_gathered=(gnope, grope, None if small_decode else live_views),
        )

    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        ref_o, ref_l = run(q_in=q_nope_3d, q_pe_in=q_pe_roped)
        o3d, l3d = run(q_in=q_nope_3d, q_pe_in=q_tail_3d, rope_tab=tab)
        o2d, l2d = run(
            q_in=q_nope_3d.reshape(tokens, heads * 512),
            q_pe_in=q_tail_3d.reshape(tokens, heads * 128),
            rope_tab=tab,
        )
        # Small-chunk decode fallback (`batch_size=4`) with 2D ql_nope + 2D q_pe128.
        odec3, ldec3 = run(
            q_in=q_nope_3d, q_pe_in=q_tail_3d, rope_tab=tab, small_decode=True
        )
        odec2, ldec2 = run(
            q_in=q_nope_3d.reshape(tokens, heads * 512),
            q_pe_in=q_tail_3d.reshape(tokens, heads * 128),
            rope_tab=tab,
            small_decode=True,
        )
        # Poison non-RoPE prefix lanes [0:64] of the 128-lane tail: must be ignored!
        q_tail_poison = q_tail_3d.at[:, :, :64].set(jnp.nan).reshape(
            tokens, heads * 128
        )
        o2d_poison, l2d_poison = run(
            q_in=q_nope_3d.reshape(tokens, heads * 512),
            q_pe_in=q_tail_poison,
            rope_tab=tab,
        )

    assert o2d.shape == (tokens, heads, 512)
    assert l2d.shape == (tokens, heads)
    np.testing.assert_array_equal(_bits16(o3d), _bits16(ref_o))
    np.testing.assert_array_equal(_bits32(l3d), _bits32(ref_l))
    np.testing.assert_array_equal(_bits16(o2d), _bits16(o3d))
    np.testing.assert_array_equal(_bits32(l2d), _bits32(l3d))
    np.testing.assert_array_equal(_bits16(odec2), _bits16(odec3))
    np.testing.assert_array_equal(_bits32(ldec2), _bits32(ldec3))
    np.testing.assert_array_equal(_bits16(o2d_poison), _bits16(o3d))
    np.testing.assert_array_equal(_bits32(l2d_poison), _bits32(l3d))


def test_sparse_ragged_paged_attention_flat_q_validation():
    nope = jnp.zeros((4, 256, 128), jnp.uint32)
    rope = jnp.zeros((4, 64, 128), jnp.uint32)
    topk = jnp.zeros((16, 128), jnp.int32)
    ptab = jnp.zeros((4,), jnp.int32)
    cu = jnp.array([0, 16], jnp.int32)
    dist = jnp.array([0, 0, 1], jnp.int32)
    tab = jnp.zeros((16, 2, 128), jnp.float32)

    with pytest.raises(ValueError, match="multiple of 512"):
        sparse_mla.sparse_ragged_paged_attention(
            jnp.zeros((16, 8 * 512 + 128), jnp.bfloat16),
            nope,
            rope,
            topk,
            ptab,
            cu,
            dist,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            q_pe=jnp.zeros((16, 8 * 128), jnp.bfloat16),
            q_rope_table=tab,
        )
    with pytest.raises(ValueError, match="q_rope_table needs"):
        sparse_mla.sparse_ragged_paged_attention(
            jnp.zeros((16, 8 * 512), jnp.bfloat16),
            nope,
            rope,
            topk,
            ptab,
            cu,
            dist,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            q_pe=jnp.zeros((16, 12 * 128), jnp.bfloat16),
            q_rope_table=tab,
        )


@pytest.mark.parametrize("tokens", [2048, 4096])
def test_chained_fused_qb_absorb_flat_to_sparse_mla_tpu7x_aot_zero_relayout(
    tokens, monkeypatch
):
    """Deviceless tpu7x:2x2x2 AoT compile of chained `fused_qb_absorb(...,
    flat_out=True) -> sparse_ragged_paged_attention(...)` produces zero bf16 HLO
    `copy(` relayout ops, whereas reshaping to 3D between them forces >= 2."""
    import re
    from jax.experimental import topologies

    from vllm_torchtpu.kernels.mla.absorb_q import fused_qb_absorb

    monkeypatch.setenv("TPU_ALLOW_MULTIPLE_LIBTPU_LOAD", "true")
    topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x:2x2x2")
    mesh = jax.sharding.Mesh(topo.devices, ("dcp",))
    pspec = jax.sharding.PartitionSpec()
    rep = jax.sharding.NamedSharding(mesh, pspec)
    info_7x = tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion.TPU_7X, 1)
    bf16_copy_re = re.compile(r"\bbf16\[[^\n]*\bcopy\(")

    def _sds(shape, dtype):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=rep)

    def _compile_step(reshape_between: bool) -> str:
        def step(
            q_q, q_s, w_qb, s_qb, w_uk, nope_cache, rope_cache, topk, ptab, cu, dist, rt
        ):
            ql_nope, q_pe = fused_qb_absorb(
                q_q, q_s, w_qb, s_qb, w_uk, flat_out=True
            )
            if reshape_between:
                ql_nope = ql_nope.reshape(tokens, 64, 512)
                q_pe = q_pe.reshape(tokens, 64, 128)
            return sparse_mla.sparse_ragged_paged_attention(
                ql_nope,
                nope_cache,
                rope_cache,
                topk,
                ptab,
                cu,
                dist,
                sm_scale=0.125,
                k_scale=0.75,
                return_lse=True,
                is_dcp_mode=True,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                gather_and_attention_chunk_size=512,
                topk_cap=512,
                small_chunk_batch_size=4,
                small_chunk_tokens=16,
                lse_lane_dense=True,
                lse_mask_empty=True,
                fused_window_prep=True,
                mixed_live_gather=True,
                mixed_live_widths=(192, 256, 384),
                mixed_body_levers=(
                    sparse_mla.MIXED_BODY_DEFAULT + sparse_mla.MIXED_KERNEL_V2_LEVERS
                ),
                mixed_fused_prep=True,
                q_pe=q_pe,
                q_rope_table=rt,
            )

        sharded_step = jax.shard_map(
            step,
            mesh=mesh,
            in_specs=(pspec,) * 12,
            out_specs=(pspec, pspec),
            check_vma=False,
        )
        with (
            mock.patch("jax._src.tpu_custom_call.ir_version_override", lambda: 16),
            mock.patch("jax._src.tpu_info.get_tpu_info", return_value=info_7x),
            mock.patch.object(tpu_info, "get_tpu_info", return_value=info_7x),
            mock.patch.object(tpu_info, "is_tpu_device", return_value=True),
            mock.patch.object(pltpu, "get_tpu_info", return_value=info_7x),
        ):
            compiled = (
                jax.jit(sharded_step, out_shardings=(rep, rep))
                .lower(
                    _sds((tokens, 1536), jnp.float8_e4m3fn),
                    _sds((tokens, 1), jnp.float32),
                    _sds((1536, 64 * 256), jnp.float8_e4m3fn),
                    _sds((64 * 256,), jnp.float32),
                    _sds((64, 192, 512), jnp.bfloat16),
                    _sds((64, 256, 128), jnp.uint32),
                    _sds((64, 64, 128), jnp.uint32),
                    _sds((tokens, 2048), jnp.int32),
                    _sds((64,), jnp.int32),
                    _sds((9,), jnp.int32),
                    _sds((3,), jnp.int32),
                    _sds((tokens, 2, 128), jnp.float32),
                )
                .compile()
            )
            return compiled.as_text()

    hlo_direct = _compile_step(reshape_between=False)
    assert bf16_copy_re.findall(hlo_direct) == []

    # Positive control: reshaping flat 2D outputs back to 3D forces XLA HBM copies.
    hlo_ctrl = _compile_step(reshape_between=True)
    assert len(bf16_copy_re.findall(hlo_ctrl)) >= 2


def _packed_tq_gathered_kv(
    rng: np.random.Generator, windows: int, tokens: int, cap: int
) -> tuple[jax.Array, jax.Array]:
    from vllm_torchtpu.kernels.mla import kv_cache_utils
    from vllm_torchtpu.kernels.mla.sparse import native_sc_gather
    from vllm_torchtpu.layers.core import attention_interface
    from vllm_torchtpu.layers.core import turboquant as tq

    tables = tq.make_mla_latent_tables()
    total = windows * tokens
    lat = jnp.asarray(
        rng.standard_normal((total, cap, 512)).astype(np.float32), jnp.bfloat16
    )
    k_pe = jnp.asarray(
        rng.standard_normal((total, cap, 64)).astype(np.float32) * 0.5,
        jnp.float32,
    ).astype(jnp.float8_e4m3fn)
    nopes, ropes = [], []
    for r in range(total):
        codes, rope_row = attention_interface._tq_pack_sparse_mla_latent(
            lat[r], k_pe[r], tables
        )
        nw = kv_cache_utils.pack_tokens(codes, tq.MLA_TQ_NOPE_BYTES)
        rw = kv_cache_utils.pack_tokens(rope_row, 128)
        x, y = native_sc_gather._delta_swap(
            nw[0::2], nw[1::2], 16, jnp.uint32(0x0000FFFF)
        )
        nopes.append(jnp.concatenate([x, y], axis=-1))
        quads = native_sc_gather.transpose_quad([rw[j::4] for j in range(4)])
        ropes.append(jnp.concatenate(quads, axis=-1))
    return jnp.stack(nopes), jnp.stack(ropes)


@pytest.mark.parametrize("pipeline", [False, True], ids=["tq_loop", "tq_pipelined"])
@pytest.mark.parametrize(
    "use_live_group_levers", [False, True], ids=["plain_capped", "live_group_q128"]
)
def test_turboquant_sparse_attention_chunk_flat_q_cpu_interpret(
    pipeline: bool,
    use_live_group_levers: bool,
):
    """TurboQuant (`turboquant=True`) 2D `ql_nope` `[T, H * 512]` + 2D `q_pe`
    `[T, H * 128]` matches 3D `ql_nope` + 3D `q_pe` and `q_pe_roped` bit-for-bit
    (0 ULP on output and LSE) across `TPU_SPARSE_MLA_TQ_PIPELINE=0` and `1`,
    empty/partial/full/overflow rows, NaN-poisoned non-RoPE prefix lanes, and
    small decode chunks (`T <= 16`)."""
    from vllm_torchtpu.layers.core import attention_interface
    from vllm_torchtpu.layers.core import turboquant as tq

    tokens, heads, topk, cap = 32, 16, 256, 128
    batch_size = 16
    windows = topk // cap
    rng = np.random.default_rng(
        700 + 4 * int(pipeline) + int(use_live_group_levers)
    )

    q_nope_3d = jnp.asarray(
        rng.normal(size=(tokens, heads, 512)).astype(np.float32), jnp.bfloat16
    )
    q_raw = jnp.asarray(
        rng.normal(size=(tokens, heads, 256)).astype(np.float32), jnp.bfloat16
    )
    q_tail_3d = q_raw[:, :, 128:]
    cs = jnp.asarray(rng.normal(size=(tokens, 64)).astype(np.float32), jnp.bfloat16)
    tab, q_pe_roped = _rope_tab_and_ref(q_raw, cs)
    gnope, grope = _packed_tq_gathered_kv(rng, windows, tokens, cap)

    # Check `_tq_rotate` 0-ULP equivalence on flat 2D `[T, H * 512]` vs 3D.
    tables = tq.make_mla_latent_tables()
    rot_3d = attention_interface._tq_rotate(q_nope_3d, tables)
    rot_2d = attention_interface._tq_rotate(
        q_nope_3d.reshape(tokens, heads * 512), tables
    )
    assert rot_2d.shape == (tokens, heads * 512)
    np.testing.assert_array_equal(
        _bits16(rot_2d), _bits16(rot_3d.reshape(tokens, heads * 512))
    )

    kv_lens = jnp.array([0, 19, 128, 195] + [64] * (tokens - 4), dtype=jnp.int32)
    lse_in = jnp.full((tokens, heads), -jnp.inf, dtype=jnp.float32)

    live_views = None
    group_tab = None
    group_widths: tuple[int, ...] = ()
    group_levers: tuple[str, ...] = ()
    if use_live_group_levers:
        atom = sparse_mla.GATHER_ATOM_ROWS
        num_groups = tokens // batch_size
        group_tab = jnp.array([2, 1] + list(range(num_groups)), jnp.int32)
        block = batch_size * atom
        live_views = (
            gnope.reshape(tokens * topk // block, batch_size, atom // 2, 128),
            grope.reshape(tokens * topk // block, batch_size, atom // 4, 128),
        )
        group_widths = (64,)
        group_levers = (
            sparse_mla.MIXED_BODY_DEFAULT + sparse_mla.MIXED_KERNEL_V2_LEVERS
        )

    def run(*, q_in, q_pe_in, rope_tab=None, small_decode=False):
        n_tok = q_in.shape[0]
        return sparse_mla.sparse_attention_chunk(
            q_in,
            gnope[: windows * n_tok] if small_decode else gnope,
            grope[: windows * n_tok] if small_decode else grope,
            kv_lens[:n_tok],
            None,
            None if small_decode else lse_in,
            start_pos=0,
            end_pos=n_tok,
            token_end=jnp.int32(n_tok),
            sm_scale=0.125,
            k_scale=0.8,
            attention_kernel_batch_size=batch_size,
            small_chunk_tokens=16 if small_decode else 0,
            small_chunk_batch_size=4 if small_decode else None,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            is_dcp_mode=True,
            topk_cap=cap,
            topk_override=topk,
            q_pe=q_pe_in,
            q_rope_table=rope_tab,
            lse_lane_dense=True,
            lse_mask_empty=True,
            lse_fill=small_decode,
            group_tab=None if small_decode else group_tab,
            group_widths=() if small_decode else group_widths,
            group_levers=() if small_decode else group_levers,
            pre_gathered=(
                (gnope[: windows * n_tok], grope[: windows * n_tok], None)
                if small_decode
                else (gnope, grope, live_views)
            ),
            turboquant=True,
            turboquant_pipeline=pipeline,
        )

    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        ref_o, ref_l = run(q_in=q_nope_3d, q_pe_in=q_pe_roped)
        o3d, l3d = run(q_in=q_nope_3d, q_pe_in=q_tail_3d, rope_tab=tab)
        o2d, l2d = run(
            q_in=q_nope_3d.reshape(tokens, heads * 512),
            q_pe_in=q_tail_3d.reshape(tokens, heads * 128),
            rope_tab=tab,
        )
        # Small chunk (`T = 16`, `small_chunk=True`, `batch_size = 4`).
        gnope16, grope16 = _packed_tq_gathered_kv(rng, windows, 16, cap)
        odec3, ldec3 = sparse_mla.sparse_attention_chunk(
            q_nope_3d[:16],
            gnope16,
            grope16,
            kv_lens[:16],
            None,
            None,
            start_pos=0,
            end_pos=16,
            token_end=jnp.int32(14),
            sm_scale=0.125,
            k_scale=0.8,
            small_chunk_tokens=16,
            small_chunk_batch_size=4,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            is_dcp_mode=True,
            topk_cap=cap,
            topk_override=topk,
            q_pe=q_tail_3d[:16],
            q_rope_table=tab[:16],
            lse_lane_dense=True,
            lse_mask_empty=True,
            lse_fill=True,
            pre_gathered=(gnope16, grope16, None),
            turboquant=True,
            turboquant_pipeline=pipeline,
        )
        odec2, ldec2 = sparse_mla.sparse_attention_chunk(
            q_nope_3d[:16].reshape(16, heads * 512),
            gnope16,
            grope16,
            kv_lens[:16],
            None,
            None,
            start_pos=0,
            end_pos=16,
            token_end=jnp.int32(14),
            sm_scale=0.125,
            k_scale=0.8,
            small_chunk_tokens=16,
            small_chunk_batch_size=4,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            is_dcp_mode=True,
            topk_cap=cap,
            topk_override=topk,
            q_pe=q_tail_3d[:16].reshape(16, heads * 128),
            q_rope_table=tab[:16],
            lse_lane_dense=True,
            lse_mask_empty=True,
            lse_fill=True,
            pre_gathered=(gnope16, grope16, None),
            turboquant=True,
            turboquant_pipeline=pipeline,
        )
        # Poison non-RoPE prefix lanes [0:64] of 128-lane tail: must be ignored.
        q_tail_poison = q_tail_3d.at[:, :, :64].set(jnp.nan).reshape(
            tokens, heads * 128
        )
        o2d_poison, l2d_poison = run(
            q_in=q_nope_3d.reshape(tokens, heads * 512),
            q_pe_in=q_tail_poison,
            rope_tab=tab,
        )

    assert o2d.shape == (tokens, heads, 512)
    assert l2d.shape == (tokens, heads)
    assert np.isneginf(np.asarray(l2d[0])).all()
    assert np.isfinite(np.asarray(l2d[1:])).all()
    np.testing.assert_array_equal(_bits16(o3d), _bits16(ref_o))
    np.testing.assert_array_equal(_bits32(l3d), _bits32(ref_l))
    np.testing.assert_array_equal(_bits16(o2d), _bits16(o3d))
    np.testing.assert_array_equal(_bits32(l2d), _bits32(l3d))
    np.testing.assert_array_equal(_bits16(odec2), _bits16(odec3))
    np.testing.assert_array_equal(_bits32(ldec2), _bits32(ldec3))
    np.testing.assert_array_equal(_bits16(o2d_poison), _bits16(o3d))
    np.testing.assert_array_equal(_bits32(l2d_poison), _bits32(l3d))


@pytest.mark.parametrize(
    ("tokens", "pipeline"),
    [
        pytest.param(2048, False, id="t2048_tq_loop"),
        pytest.param(4096, False, id="t4096_tq_loop"),
        pytest.param(512, True, id="t512_tq_pipelined"),
    ],
)
def test_chained_fused_qb_absorb_flat_to_turboquant_sparse_mla_tpu7x_aot_zero_relayout(
    tokens: int,
    pipeline: bool,
    monkeypatch,
):
    """Deviceless `tpu7x:2x2x1` AoT compile of chained `fused_qb_absorb(...,
    flat_out=True) -> sparse_ragged_paged_attention(..., turboquant=True)`
    emits zero bf16 HLO `copy(` relayout ops across both `turboquant_pipeline`
    modes, whereas reshaping back to 3D between them forces >= 2 copies."""
    import re
    from jax.experimental import topologies

    from vllm_torchtpu.kernels.mla.absorb_q import fused_qb_absorb

    monkeypatch.setenv("TPU_ALLOW_MULTIPLE_LIBTPU_LOAD", "true")
    topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x:2x2x1")
    mesh = jax.sharding.Mesh(topo.devices, ("dcp",))
    pspec = jax.sharding.PartitionSpec()
    rep = jax.sharding.NamedSharding(mesh, pspec)
    info_7x = tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion.TPU_7X, 1)
    bf16_copy_re = re.compile(r"\bbf16\[[^\n]*\bcopy\(")

    def _sds(shape, dtype):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=rep)

    def _compile_step(reshape_between: bool) -> str:
        def step(
            q_q, q_s, w_qb, s_qb, w_uk, nope_cache, rope_cache, topk, ptab, cu, dist, rt
        ):
            ql_nope, q_pe = fused_qb_absorb(
                q_q, q_s, w_qb, s_qb, w_uk, flat_out=True
            )
            if reshape_between:
                ql_nope = ql_nope.reshape(tokens, 64, 512)
                q_pe = q_pe.reshape(tokens, 64, 128)
            return sparse_mla.sparse_ragged_paged_attention(
                ql_nope,
                nope_cache,
                rope_cache,
                topk,
                ptab,
                cu,
                dist,
                sm_scale=0.125,
                k_scale=0.8,
                return_lse=True,
                is_dcp_mode=True,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                gather_and_attention_chunk_size=512,
                topk_cap=512,
                small_chunk_batch_size=4,
                small_chunk_tokens=16,
                lse_lane_dense=True,
                lse_mask_empty=True,
                fused_window_prep=True,
                mixed_live_gather=True,
                mixed_live_widths=(192, 256, 384),
                mixed_body_levers=(
                    sparse_mla.MIXED_BODY_DEFAULT + sparse_mla.MIXED_KERNEL_V2_LEVERS
                ),
                mixed_fused_prep=True,
                q_pe=q_pe,
                q_rope_table=rt,
                turboquant=True,
                turboquant_pipeline=pipeline,
            )

        sharded_step = jax.shard_map(
            step,
            mesh=mesh,
            in_specs=(pspec,) * 12,
            out_specs=(pspec, pspec),
            check_vma=False,
        )
        with (
            mock.patch("jax._src.tpu_custom_call.ir_version_override", lambda: 16),
            mock.patch("jax._src.tpu_info.get_tpu_info", return_value=info_7x),
            mock.patch.object(tpu_info, "get_tpu_info", return_value=info_7x),
            mock.patch.object(tpu_info, "is_tpu_device", return_value=True),
            mock.patch.object(pltpu, "get_tpu_info", return_value=info_7x),
        ):
            compiled = (
                jax.jit(sharded_step, out_shardings=(rep, rep))
                .lower(
                    _sds((tokens, 1536), jnp.float8_e4m3fn),
                    _sds((tokens, 1), jnp.float32),
                    _sds((1536, 64 * 256), jnp.float8_e4m3fn),
                    _sds((64 * 256,), jnp.float32),
                    _sds((64, 192, 512), jnp.bfloat16),
                    _sds((64, 128, 128), jnp.uint32),
                    _sds((64, 64, 128), jnp.uint32),
                    _sds((tokens, 2048), jnp.int32),
                    _sds((64,), jnp.int32),
                    _sds((9,), jnp.int32),
                    _sds((3,), jnp.int32),
                    _sds((tokens, 2, 128), jnp.float32),
                )
                .compile()
            )
            return compiled.as_text()

    hlo_direct = _compile_step(reshape_between=False)
    assert bf16_copy_re.findall(hlo_direct) == []

    hlo_ctrl = _compile_step(reshape_between=True)
    assert len(bf16_copy_re.findall(hlo_ctrl)) >= 2

