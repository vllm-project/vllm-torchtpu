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
"""CPU parity, brute-force VMEM scatter, and TPU7x Mosaic lowering tests for ERGO_GMM_FOLDED_RMS_NORM."""

import importlib.util
import re
import sys
import types
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, PartitionSpec as P, use_abstract_mesh

from vllm_torchtpu.kernels.megablox import gmm_v2


class _StubLogger:
    def info(self, *a, **k): pass
    def info_once(self, *a, **k): pass
    def warning(self, *a, **k): pass
    def warning_once(self, *a, **k): pass
    def debug(self, *a, **k): pass


def _import_fused_moe_gmm():
    """Import fused_moe_gmm without pulling in torch/vllm package __init__."""
    mod_name = "vllm_torchtpu.layers.core.fused_moe_gmm"
    if mod_name in sys.modules:
        mod = sys.modules[mod_name]
        mod.logger = _StubLogger()
        return mod
    repo_src = Path(__file__).resolve().parents[2] / "src"
    for pkg in ("vllm_torchtpu", "vllm_torchtpu.layers", "vllm_torchtpu.layers.core"):
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = [str(repo_src / pkg.replace(".", "/"))]
            sys.modules[pkg] = m
    spec = importlib.util.spec_from_file_location(
        mod_name,
        repo_src / "vllm_torchtpu/layers/core/fused_moe_gmm.py",
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    mod.logger = _StubLogger()
    return mod


def _make_mxfp4_weights(rng: np.random.Generator, g: int, k: int, n: int, qbs: int = 32):
    w_raw = rng.normal(0.0, 0.5, size=(g, k, n)).astype(np.float32)
    w_fp4 = jnp.asarray(w_raw).astype(jnp.float4_e2m1fn)
    s_u8 = rng.integers(123, 130, size=(g, k // qbs, n), dtype=np.uint8)
    s_f32 = np.ldexp(1.0, s_u8.astype(np.int32) - 127).astype(np.float32)
    w_f32 = (
        np.asarray(w_fp4.astype(jnp.float32)).reshape(g, k // qbs, qbs, n)
        * s_f32[:, :, None, :]
    ).reshape(g, k, n)
    return w_fp4, jnp.asarray(s_u8), w_f32


def _run_gmm_v2_folded_cpu_interpret(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    rhs_scale: jax.Array,
    norm_scale: jax.Array,
    *,
    tile_info: gmm_v2.TileSizes,
) -> tuple[jax.Array, jax.Array]:
    """Drive gmm_v2's real make_gmm_configs, fill_metadata, and inner_kernel on CPU interpret."""
    import jax._src.tpu_info as _tpu_info

    with (
        mock.patch.object(_tpu_info, "get_device_kind", return_value="TPU7x"),
        mock.patch.object(_tpu_info, "get_num_device_cores", return_value=2),
    ):
        size_m = lhs.shape[0]
        sl = gmm_v2._get_lhs_sublane_size(lhs.dtype, size_m)
        padded_m = gmm_v2.align_to(size_m, sl)
        if padded_m != size_m:
            lhs = jnp.pad(lhs, ((0, padded_m - size_m), (0, 0)))
        group_offset = jnp.array([0], dtype=jnp.int32)
        norm_3d = norm_scale.astype(jnp.float32)[:, None, :]
        cfgs = gmm_v2.make_gmm_configs(
            lhs,
            rhs,
            rhs_scale,
            None,
            group_sizes,
            group_offset,
            tile_info=tile_info,
            vmem_limit_bytes=int(64 * 1024 * 1024 * 0.9),
            out_dtype=jnp.bfloat16,
            acc_dtype=jnp.float32,
            maybe_quantize_lhs=False,
            zero_initialize=False,
            fuse_act=None,
            rhs_quant_dtype=jnp.float4_e2m1fn,
            out_rms_norm_scale=norm_3d,
            return_row_sum_sq=True,
        )
        dims = cfgs.dims
        tiles = cfgs.tiles
        n_sq_blocks = pl.cdiv(dims.size_m, 1024) + 1
        max_num_gm = dims.size_group + pl.cdiv(dims.size_m, tiles.tile_m) - 1
        num_k = pl.cdiv(dims.size_k, tiles.tile_k)
        num_n = pl.cdiv(cfgs.out_size_n, tiles.tile_n)

        def driver(gs_ref, go_ref, lhs_ref, w_ref, s_ref, ns_ref, out_ref, sq_ref,
                   partial_ref, acc_ref, meta_ref):
            num_gm = gmm_v2.fill_metadata(gs_ref, go_ref, meta_ref, cfgs=cfgs)
            z8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for b in range(n_sq_blocks):
                sq_ref[b] = z8
            tile_sl = tiles.tile_m // sl
            lhs_3d = lhs_ref.reshape(-1, sl, dims.size_k)
            out_3d = out_ref.reshape(-1, sl, dims.size_n)

            def n_body(n_id, _):
                def gm_body(gm_id, _):
                    g_id = meta_ref.gm_id_to_group_id[gm_id]
                    m_start = meta_ref.gm_id_to_m_offset[gm_id]
                    m_off = m_start - m_start % sl
                    m_sl_start = m_off // sl

                    def k_body(k_id, _):
                        def _tile_step(
                            t_lhs, t_w, t_s, t_ns, t_out, p_out, acc, meta, sq_r
                        ):
                            with (
                                mock.patch.object(
                                    pl,
                                    "program_id",
                                    side_effect=lambda ax: (n_id, gm_id, k_id)[ax],
                                ),
                                mock.patch.object(
                                    pl,
                                    "num_programs",
                                    side_effect=lambda ax: (num_n, num_gm, num_k)[ax],
                                ),
                            ):
                                rhs_w = gmm_v2.WeightsRef(
                                    weight=t_w,
                                    scale=t_s,
                                    bias=None,
                                    global_scale=None,
                                    norm_scale=t_ns,
                                )
                                gmm_v2.inner_kernel(
                                    t_lhs,
                                    rhs_w,
                                    t_out,
                                    p_out,
                                    acc,
                                    meta,
                                    cfgs=cfgs,
                                    lhs_scale_ref=None,
                                    row_sum_sq_ref=sq_r,
                                )

                        k_sl = pl.ds(k_id * tiles.tile_k, tiles.tile_k)
                        n_sl = pl.ds(n_id * tiles.tile_n, tiles.tile_n)
                        kb_sl = pl.ds(
                            k_id * cfgs.num_quant_blocks_per_tile_k,
                            cfgs.num_quant_blocks_per_tile_k,
                        )
                        m_sl = pl.ds(m_sl_start, tile_sl)
                        _tile_step(
                            lhs_3d.at[m_sl, :, k_sl],
                            w_ref.at[g_id, k_sl, n_sl],
                            s_ref.at[g_id, kb_sl, n_sl],
                            ns_ref.at[g_id, :, n_sl],
                            out_3d.at[m_sl, :, n_sl],
                            partial_ref,
                            acc_ref,
                            meta_ref,
                            sq_ref,
                        )

                    jax.lax.fori_loop(0, num_k, k_body, None)

                jax.lax.fori_loop(0, num_gm, gm_body, None)

            jax.lax.fori_loop(0, num_n, n_body, None)

        lhs_padded_driver = jnp.pad(lhs, ((0, tiles.tile_m), (0, 0)))
        out_mat, out_sq = pl.pallas_call(
            driver,
            out_shape=(
                jax.ShapeDtypeStruct((dims.size_m + tiles.tile_m, dims.size_n), jnp.bfloat16),
                jax.ShapeDtypeStruct((n_sq_blocks, 8, 128), jnp.float32),
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                in_specs=[
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                ],
                out_specs=(
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                ),
                scratch_shapes=[
                    pltpu.VMEM((sl, tiles.tile_n), jnp.bfloat16),
                    pltpu.VMEM((tiles.tile_m, tiles.tile_n), jnp.float32),
                    gmm_v2.MetadataRef(
                        gm_id_to_group_id=pltpu.SMEM((max_num_gm,), jnp.int32),
                        gm_id_to_m_offset=pltpu.SMEM((max_num_gm + 1,), jnp.int32),
                    ),
                ],
            ),
            interpret=True,
        )(group_sizes, group_offset, lhs_padded_driver, rhs, rhs_scale, norm_3d)
        return out_mat[:size_m], out_sq.reshape(-1)[:size_m]


def test_add_row_sum_sq_vmem_brute_force_offsets_and_accumulation():
    """Verify _add_row_sum_sq_vmem matches exact scatter-add across offsets & bucket_m<=896."""
    rng = np.random.default_rng(7)
    n_blocks = 3
    total = n_blocks * 1024

    for bm in (16, 32, 64, 128, 192, 256, 512, 896):
        # Sample critical boundary offsets + dense stride covering all (r_off, c_off) pairs
        offsets = sorted(
            set(
                list(range(0, 140, 7))
                + [127, 128, 255, 256, 511, 512, 895, 896, 1022, 1023, 1024, 1025, 1031]
            )
        )
        vals = rng.uniform(0.5, 5.0, size=(bm, 1)).astype(np.float32)

        @jax.jit
        def run_one(off_arr, sq_arr, init_arr):
            def k(off_r, sq_r, init_r, out_r):
                for b in range(n_blocks):
                    out_r[b] = init_r[b]
                gmm_v2._add_row_sum_sq_vmem(out_r, off_r[0], sq_r[...], bm)
                # Accumulate a second time at the same offset to verify += semantics
                gmm_v2._add_row_sum_sq_vmem(out_r, off_r[0], sq_r[...], bm)

            return pl.pallas_call(
                k,
                out_shape=jax.ShapeDtypeStruct((n_blocks, 8, 128), jnp.float32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    in_specs=[
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                    ],
                    out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                ),
                interpret=True,
            )(off_arr, sq_arr, init_arr)

        init_np = rng.uniform(0.1, 1.0, size=(total,)).astype(np.float32)
        init_j = jnp.asarray(init_np.reshape(n_blocks, 8, 128))
        sq_j = jnp.asarray(vals)
        for off in offsets:
            got = np.asarray(
                run_one(jnp.array([off], dtype=jnp.int32), sq_j, init_j)
            ).reshape(-1)
            ref = init_np.copy()
            ref[off : off + bm] += 2.0 * vals[:, 0]
            np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("stream_dequant", [False, True])
def test_gmm_v2_folded_rms_norm_cpu_interpret_parity(stream_dequant):
    """End-to-end CPU interpret parity for real gmm_v2 folded RMSNorm + weighted combine."""
    rng = np.random.default_rng(42)
    # 6 groups summing to M=1408 (crosses 1024-row VMEM block + irregular sublane boundaries!)
    group_sizes_np = np.array([37, 291, 0, 419, 383, 278], dtype=np.int32)
    m = int(group_sizes_np.sum())
    assert m == 1408
    g = len(group_sizes_np)
    k = 256
    n = 1024  # 4 N-tiles of tn=256!
    eps = 1e-6

    lhs_bf16 = jnp.asarray(rng.normal(0.0, 0.7, size=(m, k)), dtype=jnp.bfloat16)
    w_fp4, s_u8, w_f32 = _make_mxfp4_weights(rng, g, k, n, qbs=32)
    norm_scale_np = rng.uniform(0.5, 2.0, size=(g, n)).astype(np.float32)
    norm_scale = jnp.asarray(norm_scale_np, dtype=jnp.bfloat16)

    # Exact FP32 reference for pre-scale Y, sum_sq, and RMSNorm(Y) * scale
    lhs_f32 = np.asarray(lhs_bf16.astype(jnp.float32))
    ref_y = np.zeros((m, n), dtype=np.float32)
    ref_norm = np.zeros((m, n), dtype=np.float32)
    off = 0
    for gid, gs in enumerate(group_sizes_np):
        gs_i = int(gs)
        if gs_i > 0:
            y = lhs_f32[off : off + gs_i] @ w_f32[gid]
            ref_y[off : off + gs_i] = y
            rstd = 1.0 / np.sqrt(np.mean(y * y, axis=1, keepdims=True) + eps)
            ref_norm[off : off + gs_i] = y * rstd * np.asarray(norm_scale[gid].astype(jnp.float32))[None, :]
            off += gs_i
    ref_sum_sq = np.sum(ref_y * ref_y, axis=1)

    tile_info = gmm_v2.TileSizes(tile_m=256, tile_k=256, tile_n=256, bucket_base=64)
    scfg = (128, 128, 256) if stream_dequant else None
    with mock.patch.object(gmm_v2, "_stream_dequant_config", return_value=scfg):
        out_scaled, got_sum_sq = _run_gmm_v2_folded_cpu_interpret(
            lhs_bf16,
            w_fp4,
            jnp.asarray(group_sizes_np),
            s_u8,
            norm_scale,
            tile_info=tile_info,
        )

    got_sq_np = np.asarray(got_sum_sq)
    # 1. Exact sum_sq parity across all 4 N-tiles and across 1024-row block boundary
    np.testing.assert_allclose(got_sq_np, ref_sum_sq, rtol=2e-3, atol=1e-2)

    # 2. Reconstructed RMSNorm(Y) * scale via folded rstd matches reference within BF16 precision
    got_rstd = 1.0 / np.sqrt(got_sq_np / float(n) + eps)
    got_norm = np.asarray(out_scaled.astype(jnp.float32)) * got_rstd[:, None]
    cos = float(np.sum(got_norm * ref_norm) / (np.linalg.norm(got_norm) * np.linalg.norm(ref_norm)))
    assert cos > 0.99995, f"cosine too low: {cos}"

    # 3. Weighted combine parity (simulating ragged_gather_reduce_v3)
    num_tokens = m // 8
    perm = rng.permutation(m)
    w_routes = rng.uniform(0.05, 0.3, size=(num_tokens, 8)).astype(np.float32)
    valid = rng.uniform(0.0, 1.0, size=(num_tokens, 8)) > 0.2
    ref_comb = np.sum(
        ref_norm[perm].reshape(num_tokens, 8, n)
        * (w_routes * valid)[:, :, None],
        axis=1,
    )
    eff_w = w_routes * np.where(valid, got_rstd[perm].reshape(num_tokens, 8), 0.0)
    got_comb = np.sum(
        np.asarray(out_scaled.astype(jnp.float32))[perm].reshape(num_tokens, 8, n)
        * eff_w[:, :, None],
        axis=1,
    )
    cos_comb = float(np.sum(got_comb * ref_comb) / (np.linalg.norm(got_comb) * np.linalg.norm(ref_comb)))
    assert cos_comb > 0.99995, f"combine cosine too low: {cos_comb}"


@pytest.mark.parametrize("tokens", [576, 1024, 2048, 9216, 17408, 25600])
def test_gmm_v2_folded_rms_tpu7x_lowering_matches_stock_tiling(tokens):
    """Verify gmm_v2_with_row_sum_sq keeps exact stock tk=4096 tiling (never tn=8192/tk=2048)."""
    mesh = AbstractMesh(
        (1,), ("x",), abstract_device=AbstractDevice(device_kind="TPU7x", num_cores=2, platform="tpu")
    )
    m = tokens * 8
    e = 32
    k = 4096
    n = 8192
    with use_abstract_mesh(mesh):
        lhs = jax.ShapeDtypeStruct((m, k), jnp.bfloat16)
        w2 = jax.ShapeDtypeStruct((e, k, n), jnp.float4_e2m1fn)
        s2 = jax.ShapeDtypeStruct((e, k // 32, n), jnp.uint8)
        gs = jax.ShapeDtypeStruct((e,), jnp.int32)
        go = jax.ShapeDtypeStruct((1,), jnp.int32)
        ns = jax.ShapeDtypeStruct((e, 1, n), jnp.float32)

        fn_stock = jax.jit(
            lambda l, w, s, g, o: gmm_v2.gmm_v2(
                lhs=l,
                rhs=w,
                rhs_scale=s,
                group_sizes=g,
                group_offset=o[0],
                zero_initialize=False,
                preferred_element_type=jnp.bfloat16,
                maybe_quantize_lhs=False,
                rhs_quant_dtype=jnp.float4_e2m1fn,
                expected_m=m // 16,
            )
        )
        mlir_stock = jax.export.export(fn_stock, platforms=("tpu",))(lhs, w2, s2, gs, go).mlir_module()

        fn = jax.jit(
            lambda l, w, s, g, o, sc: gmm_v2.gmm_v2_with_row_sum_sq(
                lhs=l,
                rhs=w,
                rhs_scale=s,
                group_sizes=g,
                group_offset=o[0],
                zero_initialize=False,
                preferred_element_type=jnp.bfloat16,
                maybe_quantize_lhs=False,
                rhs_quant_dtype=jnp.float4_e2m1fn,
                out_rms_norm_scale=sc,
                expected_m=m // 16,
            )
        )
        mlir = jax.export.export(fn, platforms=("tpu",))(lhs, w2, s2, gs, go, ns).mlir_module()
        import re
        m_stock = re.search(r"gmm_v2-g_32-m_\d+-k_4096-act_None-n_8192-tm_\d+-tk_\d+-tn_\d+", mlir_stock)
        assert m_stock is not None
        expected_scope = m_stock.group(0) + "-sumsq"
        assert expected_scope in mlir, f"T={tokens}: expected exact stock tiling {expected_scope}"
        assert "-tk_4096-" in expected_scope, f"T={tokens}: unexpected split-K in {expected_scope}"
        assert "-tn_8192" not in mlir
        assert re.search(r"gmm_v2[^\"/\s]*-rms\b", mlir) is None


@pytest.mark.parametrize("tokens", [1024, 2048, 9216, 17408, 25600])
@pytest.mark.parametrize("fp8_lhs", [False, True])
def test_fused_moe_folded_rms_tpu7x_end_to_end_lowering(monkeypatch, tokens, fp8_lhs):
    """End-to-end 16-device TPU7x lowering: folded RMSNorm skips expert_major_rms_norm cleanly."""
    fm = _import_fused_moe_gmm()
    monkeypatch.setenv("ERGO_GMM_FOLDED_RMS_NORM", "1")
    monkeypatch.setenv("ERGO_SP_OVERLAP_SHARED_GATHER", "pre_gmm")
    monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE", "1")
    monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE_SMEM", "1")
    monkeypatch.setattr(fm, "ragged_gather_reduce", fm.ragged_gather_reduce_v3)

    mesh = AbstractMesh(
        (16,),
        ("model",),
        abstract_device=AbstractDevice(device_kind="TPU7x", num_cores=2, platform="tpu"),
    )
    w1 = jax.ShapeDtypeStruct((32, 8192, 4096), jnp.float4_e2m1fn)
    w2 = jax.ShapeDtypeStruct((32, 4096, 8192), jnp.float4_e2m1fn)
    w1s = jax.ShapeDtypeStruct((32, 256, 1, 4096), jnp.uint8)
    w2s = jax.ShapeDtypeStruct((32, 128, 1, 8192), jnp.uint8)
    ns = jax.ShapeDtypeStruct((32, 8192), jnp.bfloat16)
    es = jax.ShapeDtypeStruct((), jnp.int32)
    tw = jax.ShapeDtypeStruct((tokens, 8), jnp.float32)
    ti = jax.ShapeDtypeStruct((tokens, 8), jnp.int32)
    ov = jax.ShapeDtypeStruct((tokens, 8192), jnp.bfloat16)

    with use_abstract_mesh(mesh):
        if fp8_lhs:
            x_q = jax.ShapeDtypeStruct((tokens, 8192), jnp.uint8)
            x_s = jax.ShapeDtypeStruct((tokens, 1), jnp.float32)
            fn = jax.jit(
                jax.shard_map(
                    lambda xq, xs, w1, w2, w1s, w2s, tw, ti, es, ns, ov: fm.fused_moe_func_overlap_fp8_lhs(
                        xq, w1, w2, w1s, w2s, None, None, tw, ti, es, None, ns, xs, ov,
                        topk=8, activation="relu2_no_mul", use_ep=True, use_sparse_core=True,
                        onehot_moe_permute_threshold=512, rhs_quant_dtype=jnp.float4_e2m1fn,
                        skip_padded_tokens=False, topk_weights_float32=True,
                        expert_output_norm_eps=1e-6, ep_num_replicas=2, ep_size=16,
                    ),
                    mesh=mesh,
                    in_specs=(P(),) * 11,
                    out_specs=(P(), P()),
                    check_vma=False,
                )
            )
            mlir = jax.export.export(fn, platforms=("tpu",))(
                x_q, x_s, w1, w2, w1s, w2s, tw, ti, es, ns, ov
            ).mlir_module()
            assert "-fp8lhs" in mlir
        else:
            x_bf = jax.ShapeDtypeStruct((tokens, 8192), jnp.bfloat16)
            fn = jax.jit(
                jax.shard_map(
                    lambda x, w1, w2, w1s, w2s, tw, ti, es, ns, ov: fm.fused_moe_func_overlap(
                        x, w1, w2, w1s, w2s, None, None, tw, ti, es, None, ns, ov,
                        topk=8, activation="relu2_no_mul", use_ep=True, use_sparse_core=True,
                        onehot_moe_permute_threshold=512, rhs_quant_dtype=jnp.float4_e2m1fn,
                        skip_padded_tokens=False, topk_weights_float32=True,
                        expert_output_norm_eps=1e-6, ep_num_replicas=2, ep_size=16,
                    ),
                    mesh=mesh,
                    in_specs=(P(),) * 10,
                    out_specs=(P(), P()),
                    check_vma=False,
                )
            )
            mlir = jax.export.export(fn, platforms=("tpu",))(
                x_bf, w1, w2, w1s, w2s, tw, ti, es, ns, ov
            ).mlir_module()

        assert "-tk_4096-" in mlir and "-sumsq" in mlir
        assert "-tn_8192" not in mlir
        assert re.search(r"gmm_v2[^\"/\s]*-rms\b", mlir) is None
        assert "ergo_expert_major_rms_norm" not in mlir
        assert "sc_ragged_gather_v2" in mlir
        assert "sc_ragged_gather_reduce_v3" in mlir


def test_gmm_v2_folded_rms_validation_errors():
    """Guard invalid combinations with explicit ValueError / NotImplementedError."""
    mesh = AbstractMesh(
        (1,), ("x",), abstract_device=AbstractDevice(device_kind="TPU7x", num_cores=2, platform="tpu")
    )
    with use_abstract_mesh(mesh):
        lhs = jax.ShapeDtypeStruct((128, 256), jnp.bfloat16)
        w = jax.ShapeDtypeStruct((2, 256, 512), jnp.bfloat16)
        gs = jax.ShapeDtypeStruct((2,), jnp.int32)
        go = jax.ShapeDtypeStruct((1,), jnp.int32)

        with pytest.raises(NotImplementedError, match="gated fuse_act"):
            jax.export.export(
                jax.jit(lambda l, w, g, o: gmm_v2.gmm_v2_with_row_sum_sq(
                    l, w, g, group_offset=o[0], fuse_act="silu"
                )),
                platforms=("tpu",),
            )(lhs, w, gs, go)

        with pytest.raises(ValueError, match="tile_m <= 896"):
            jax.export.export(
                jax.jit(lambda l, w, g, o: gmm_v2.gmm_v2_with_row_sum_sq(
                    l, w, g, group_offset=o[0],
                    tile_info=gmm_v2.TileSizes(tile_m=1024, tile_k=256, tile_n=256, bucket_base=1024),
                )),
                platforms=("tpu",),
            )(jax.ShapeDtypeStruct((1024, 256), jnp.bfloat16), w, gs, go)

        with pytest.raises(ValueError, match="divisible by tile_n"):
            jax.export.export(
                jax.jit(lambda l, w, g, o: gmm_v2.gmm_v2_with_row_sum_sq(
                    l, w, g, group_offset=o[0],
                    tile_info=gmm_v2.TileSizes(tile_m=128, tile_k=256, tile_n=384, bucket_base=128),
                )),
                platforms=("tpu",),
            )(lhs, w, gs, go)

        # _can_use_folded_gmm_rms_norm rejects non-FP32 topk_weights_dtype
        import os
        fmg = _import_fused_moe_gmm()
        w2_s = jax.ShapeDtypeStruct((32, 4096, 8192), jnp.float4_e2m1fn)
        ns_s = jax.ShapeDtypeStruct((32, 8192), jnp.bfloat16)
        with mock.patch.dict(os.environ, {"ERGO_GMM_FOLDED_RMS_NORM": "1"}):
            assert fmg._can_use_folded_gmm_rms_norm(
                w2_s, ns_s, topk_weights_dtype=jnp.float32
            )
            assert not fmg._can_use_folded_gmm_rms_norm(
                w2_s, ns_s, topk_weights_dtype=jnp.bfloat16
            )
            assert not fmg._can_use_folded_gmm_rms_norm(
                w2_s, ns_s, return_sorted=True, topk_weights_dtype=jnp.float32
            )

        # Verify bal=0 (expected_m = m // 8, tm=512) lowering also succeeds
        for tok in (17408, 25600):
            m_b = tok * 8
            mlir_b0 = jax.export.export(
                jax.jit(
                    lambda l, w, s, g, o, sc: gmm_v2.gmm_v2_with_row_sum_sq(
                        lhs=l,
                        rhs=w,
                        rhs_scale=s,
                        group_sizes=g,
                        group_offset=o[0],
                        zero_initialize=False,
                        preferred_element_type=jnp.bfloat16,
                        maybe_quantize_lhs=False,
                        rhs_quant_dtype=jnp.float4_e2m1fn,
                        out_rms_norm_scale=sc,
                        expected_m=m_b // 8,
                    )
                ),
                platforms=("tpu",),
            )(
                jax.ShapeDtypeStruct((m_b, 4096), jnp.bfloat16),
                jax.ShapeDtypeStruct((32, 4096, 8192), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((32, 4096 // 32, 8192), jnp.uint8),
                jax.ShapeDtypeStruct((32,), jnp.int32),
                jax.ShapeDtypeStruct((1,), jnp.int32),
                jax.ShapeDtypeStruct((32, 1, 8192), jnp.float32),
            ).mlir_module()
            assert "-tk_4096-" in mlir_b0 and "-sumsq" in mlir_b0


def test_ragged_gather_reduce_v3_source_scales_cpu_parity():
    """Verify source_scales matches pre-scaled weights on CPU (incl. odd rows & all-invalid)."""
    from vllm_torchtpu.kernels.sparse_core import ragged_gather_reduce_v3 as v3

    rng = np.random.default_rng(123)
    for num_tokens, extra_rows in ((16, 0), (17, 1)):
        topk = 8
        h = 128
        m = num_tokens * topk + extra_rows
        x = jnp.asarray(rng.standard_normal((m, h)), dtype=jnp.bfloat16)
        indices = jnp.asarray(rng.permutation(num_tokens * topk), dtype=jnp.int32)
        topk_weights = jnp.asarray(
            rng.uniform(0.05, 0.5, size=(num_tokens * topk,)), dtype=jnp.float32
        )
        valid_mask = jnp.asarray(rng.random((num_tokens * topk,)) > 0.35, dtype=jnp.bool_)
        # Force first token all-invalid to test empty-token edge case.
        valid_mask = valid_mask.at[:topk].set(False)
        source_scales = jnp.asarray(rng.uniform(0.2, 2.5, size=(m,)), dtype=jnp.float32)

        got = v3.ragged_gather_reduce(
            x, indices, topk_weights, valid_mask, reduce_group_size=topk,
            source_scales=source_scales,
        )
        ref = v3.ragged_gather_reduce(
            x, indices, topk_weights * source_scales[indices], valid_mask,
            reduce_group_size=topk,
        )
        np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

    with pytest.raises(ValueError, match="source_scales must be 1-D"):
        v3.ragged_gather_reduce(
            jnp.zeros((16, 128), dtype=jnp.bfloat16),
            jnp.zeros((16,), dtype=jnp.int32),
            jnp.ones((16,), dtype=jnp.float32),
            jnp.ones((16,), dtype=jnp.bool_),
            reduce_group_size=8,
            source_scales=jnp.ones((8,), dtype=jnp.float32),
        )


@pytest.mark.parametrize("T", [576, 1024, 9216, 17408, 25600])
def test_moe_gmm_folded_rms_zero_extra_gather_tpu7x_mlir(T):
    """Prove folded RMSNorm via SC v3 source_scales emits ZERO extra 1D gather on TPU7x."""
    import os
    from vllm_torchtpu.kernels.sparse_core import ragged_gather_reduce_v3 as v3

    fmg = _import_fused_moe_gmm()
    mesh = AbstractMesh((1,), ("ep",), abstract_device=AbstractDevice("TPU7x", 2, "tpu"))
    H, I, G, K = 8192, 4096, 32, 8
    M = T * K
    specs = (
        jax.ShapeDtypeStruct((M, H), jnp.bfloat16),
        jax.ShapeDtypeStruct((G, H // 8, I), jnp.uint32),
        jax.ShapeDtypeStruct((G, H // 32, 1, I), jnp.float8_e8m0fnu),
        jax.ShapeDtypeStruct((G, I // 8, H), jnp.uint32),
        jax.ShapeDtypeStruct((G, I // 32, 1, H), jnp.float8_e8m0fnu),
        jax.ShapeDtypeStruct((G,), jnp.int32),
        jax.ShapeDtypeStruct((M,), jnp.int32),
        jax.ShapeDtypeStruct((M,), jnp.float32),
        jax.ShapeDtypeStruct((M,), jnp.bool_),
        jax.ShapeDtypeStruct((M,), jnp.int32),
        jax.ShapeDtypeStruct((G, H), jnp.bfloat16),
        jax.ShapeDtypeStruct((T // 16, H), jnp.bfloat16),
    )

    def _run_export(folded_val: str) -> str:
        with (
            use_abstract_mesh(mesh),
            mock.patch.object(fmg, "ragged_gather_reduce", v3.ragged_gather_reduce),
            mock.patch.dict(os.environ, {"ERGO_GMM_FOLDED_RMS_NORM": folded_val}),
        ):
            return jax.export.export(
                jax.jit(
                    lambda x, w1, s1, w2, s2, gs, rev, tw, vm, tid, nsc, ov: fmg.moe_gmm(
                        x, w1, s1, None, w2, s2, None, gs, rev, tw, vm, tid,
                        activation="relu2_no_mul",
                        num_tokens=T,
                        topk=K,
                        use_ep=True,
                        use_sparse_core=True,
                        onehot_moe_permute_threshold=0,
                        rhs_quant_dtype=jnp.float4_e2m1fn,
                        expert_output_norm_scale=nsc,
                        expert_output_norm_eps=1e-12,
                        expected_m=max(1, M // 16),
                        overlap_tensor=ov,
                        return_sorted=False,
                    )
                ),
                platforms=("tpu",),
            )(*specs).mlir_module()

    mlir_off = _run_export("0")
    mlir_on = _run_export("1")
    gathers_off = [l for l in mlir_off.splitlines() if "stablehlo.gather" in l]
    gathers_on = [l for l in mlir_on.splitlines() if "stablehlo.gather" in l]
    assert len(gathers_on) == len(gathers_off), (
        f"Expected zero extra gathers at T={T}, got off={len(gathers_off)} on={len(gathers_on)}"
    )
    assert not any(f"tensor<{M}xf32>" in l for l in gathers_on)
    assert "sc_ragged_gather_reduce_v3_scaled" in mlir_on
    assert "sc_ragged_gather_reduce_v3_scaled" not in mlir_off
    assert "ergo_expert_major_rms_norm" not in mlir_on
    assert "ergo_expert_major_rms_norm" in mlir_off

