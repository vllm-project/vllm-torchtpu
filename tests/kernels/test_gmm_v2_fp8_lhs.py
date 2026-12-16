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
"""CPU parity and TPU7x Mosaic lowering tests for FP8-LHS gmm_v2."""

import inspect
import os
import sys
import types
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, PartitionSpec as P, use_abstract_mesh

from vllm_torchtpu.kernels.megablox import gmm_v2


def _make_mxfp4_weights(rng: np.random.Generator, g: int, k: int, n: int, qbs: int = 32):
    """Create random MXFP4 (E2M1 + UE8M0) weights and their exact FP32 values."""
    w_raw = rng.normal(0.0, 0.5, size=(g, k, n)).astype(np.float32)
    w_fp4 = jnp.asarray(w_raw).astype(jnp.float4_e2m1fn)
    # Exponents in [123, 129] -> scales in [2^-4, 2^2] (safe dynamic range).
    s_u8 = rng.integers(123, 130, size=(g, k // qbs, n), dtype=np.uint8)
    s_f32 = np.ldexp(1.0, s_u8.astype(np.int32) - 127).astype(np.float32)
    w_f32 = (
        np.asarray(w_fp4.astype(jnp.float32)).reshape(g, k // qbs, qbs, n)
        * s_f32[:, :, None, :]
    ).reshape(g, k, n)
    return w_fp4, jnp.asarray(s_u8), w_f32


def _ref_grouped_matmul(
    lhs_f32: np.ndarray,
    w_f32: np.ndarray,
    group_sizes: np.ndarray,
    fuse_act: str | None = "relu2_no_mul",
) -> np.ndarray:
    m, _ = lhs_f32.shape
    _, _, n = w_f32.shape
    out = np.zeros((m, n), dtype=np.float32)
    offset = 0
    for g_id, gs in enumerate(group_sizes):
        gs_int = int(gs)
        if gs_int > 0:
            acc = lhs_f32[offset : offset + gs_int] @ w_f32[g_id]
            if fuse_act == "relu2_no_mul":
                acc_bf16 = np.asarray(
                    jnp.asarray(acc, dtype=jnp.bfloat16), dtype=np.float32
                )
                acc = np.square(np.maximum(acc_bf16, 0.0))
            out[offset : offset + gs_int] = acc
            offset += gs_int
    return np.asarray(jnp.asarray(out, dtype=jnp.bfloat16), dtype=np.float32)


def _run_gmm_v2_cpu_interpret(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    rhs_scale: jax.Array,
    *,
    lhs_scale: jax.Array | None,
    tile_info: gmm_v2.TileSizes,
    fuse_act: str | None = "relu2_no_mul",
) -> jax.Array:
    """Execute the real gmm_v2 metadata + inner_kernel on CPU via Pallas interpret.

    JAX's CPU interpret backend does not support HBM ReshapeTransform inside
    emit_pipeline DMAs, so we drive gmm_v2's own ``make_gmm_configs``,
    ``fill_metadata``, ``IndexMaps``, and ``inner_kernel`` directly tile-by-tile
    in VMEM under ``interpret=True``.
    """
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
        vmem_limit = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9)
        cfgs = gmm_v2.make_gmm_configs(
            lhs,
            rhs,
            rhs_scale,
            None,
            group_sizes,
            group_offset,
            tile_info=tile_info,
            vmem_limit_bytes=vmem_limit,
            out_dtype=jnp.bfloat16,
            acc_dtype=None,
            maybe_quantize_lhs=False,
            zero_initialize=False,
            fuse_act=fuse_act,
            has_lhs_scale=lhs_scale is not None,
        )
        dims, tiles = cfgs.dims, cfgs.tiles
        max_num_gm = dims.size_group + pl.cdiv(dims.size_m, tiles.tile_m) - 1

        # 1. Run real gmm_v2.fill_metadata in Pallas interpret mode.
        def _meta_kern(gs_ref, go_ref, gid_out, moff_out, ngm_out):
            mref = gmm_v2.MetadataRef(
                gm_id_to_group_id=gid_out, gm_id_to_m_offset=moff_out
            )
            ngm_out[0] = gmm_v2.fill_metadata(gs_ref, go_ref, mref, cfgs=cfgs)

        gid_arr, moff_arr, ngm_arr = pl.pallas_call(
            _meta_kern,
            out_shape=(
                jax.ShapeDtypeStruct((max_num_gm,), jnp.int32),
                jax.ShapeDtypeStruct((max_num_gm + 1,), jnp.int32),
                jax.ShapeDtypeStruct((1,), jnp.int32),
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=2),
            interpret=True,
        )(group_sizes, group_offset)
        num_gm = int(ngm_arr[0])

        # 2. Prepare padded 3D lhs_scale identical to gmm_v2().
        lhs_scale_3d: jax.Array | None = None
        if lhs_scale is not None:
            n_scale_blocks = pl.cdiv(dims.size_m, 1024) + 1
            ls_flat = lhs_scale.reshape(-1).astype(jnp.float32)
            pad_len = n_scale_blocks * 1024 - size_m
            if pad_len > 0:
                ls_flat = jnp.pad(ls_flat, (0, pad_len))
            lhs_scale_3d = ls_flat.reshape(n_scale_blocks, 8, 128)

        lhs_3d = lhs.reshape(-1, sl, dims.size_k)
        out_3d = np.zeros((dims.size_m // sl, sl, dims.size_n), dtype=np.float32)
        num_n = pl.cdiv(cfgs.out_size_n, tiles.tile_n)
        num_k = pl.cdiv(dims.size_k, tiles.tile_k)
        tile_sl = tiles.tile_m // sl

        # 3. Execute real gmm_v2.inner_kernel across the exact (num_n, num_gm, num_k) grid.
        for n_id in range(num_n):
            partial_out = jnp.zeros((sl, tiles.tile_n), dtype=cfgs.out_dtype)
            for gm_id in range(num_gm):
                acc = jnp.zeros((tiles.tile_m, tiles.tile_n), dtype=cfgs.acc_dtype)
                g_id = int(gid_arr[gm_id])
                m_start = int(moff_arr[gm_id])
                m_end = int(moff_arr[gm_id + 1])
                row_start = m_start // sl
                row_end_lhs = pl.cdiv(m_end, sl)
                row_sz = row_end_lhs - row_start
                is_last_gm = gm_id == (num_gm - 1)
                row_end_out = row_end_lhs if is_last_gm else (m_end // sl)
                out_sz = row_end_out - row_start

                for k_id in range(num_k):
                    k0 = k_id * tiles.tile_k
                    n0 = n_id * tiles.tile_n
                    lhs_tile = jnp.zeros((tile_sl, sl, tiles.tile_k), dtype=lhs.dtype)
                    lhs_tile = lhs_tile.at[:row_sz].set(
                        lhs_3d[row_start:row_end_lhs, :, k0 : k0 + tiles.tile_k]
                    )
                    w_tile = rhs[g_id, k0 : k0 + tiles.tile_k, n0 : n0 + tiles.tile_n]
                    qbs = cfgs.rhs_cfgs.quant_block_size
                    kb0 = k0 // qbs
                    kb1 = kb0 + cfgs.num_quant_blocks_per_tile_k
                    s_tile = rhs_scale[g_id, kb0:kb1, n0 : n0 + tiles.tile_n]

                    def _step_kern(
                        l_ref,
                        w_ref,
                        s_ref,
                        ls_ref,
                        gid_ref,
                        moff_ref,
                        p_in_ref,
                        a_in_ref,
                        out_ref,
                        p_out_ref,
                        a_out_ref,
                    ):
                        p_out_ref[...] = p_in_ref[...]
                        a_out_ref[...] = a_in_ref[...]
                        rhs_ref = gmm_v2.WeightsRef(
                            weight=w_ref, scale=s_ref, bias=None
                        )
                        mref = gmm_v2.MetadataRef(
                            gm_id_to_group_id=gid_ref, gm_id_to_m_offset=moff_ref
                        )
                        gmm_v2.inner_kernel(
                            l_ref,
                            rhs_ref,
                            out_ref,
                            p_out_ref,
                            a_out_ref,
                            mref,
                            cfgs=cfgs,
                            lhs_scale_ref=ls_ref,
                        )

                    # Patch program_id / num_programs for this (n_id, gm_id, k_id) tile.
                    def _pid(axis, _n=n_id, _gm=gm_id, _k=k_id):
                        return jnp.int32((_n, _gm, _k)[axis])

                    def _nprog(axis, _nn=num_n, _ngm=num_gm, _nk=num_k):
                        return (_nn, _ngm, _nk)[axis]

                    with (
                        mock.patch.object(pl, "program_id", side_effect=_pid),
                        mock.patch.object(pl, "num_programs", side_effect=_nprog),
                    ):
                        out_tile, partial_out, acc = pl.pallas_call(
                            _step_kern,
                            out_shape=(
                                jax.ShapeDtypeStruct(
                                    (tile_sl, sl, tiles.tile_n), cfgs.out_dtype
                                ),
                                jax.ShapeDtypeStruct(
                                    (sl, tiles.tile_n), cfgs.out_dtype
                                ),
                                jax.ShapeDtypeStruct(
                                    (tiles.tile_m, tiles.tile_n), cfgs.acc_dtype
                                ),
                            ),
                            in_specs=[
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                (
                                    pl.BlockSpec(memory_space=pltpu.VMEM)
                                    if lhs_scale_3d is not None
                                    else None
                                ),
                                pl.BlockSpec(memory_space=pltpu.SMEM),
                                pl.BlockSpec(memory_space=pltpu.SMEM),
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                            ],
                            interpret=True,
                        )(
                            lhs_tile,
                            w_tile,
                            s_tile,
                            lhs_scale_3d,
                            gid_arr,
                            moff_arr,
                            partial_out,
                            acc,
                        )
                    if k_id == num_k - 1 and out_sz > 0:
                        out_3d[row_start:row_end_out, :, n0 : n0 + tiles.tile_n] = (
                            np.asarray(out_tile[:out_sz], dtype=np.float32)
                        )
        return jnp.asarray(out_3d.reshape(dims.size_m, dims.size_n)[:size_m], dtype=jnp.bfloat16)


@pytest.mark.parametrize("stream_dequant", [False, True])
@pytest.mark.parametrize("fuse_act", ["relu2_no_mul", None])
def test_gmm_v2_fp8_lhs_cpu_interpret_parity(
    monkeypatch: pytest.MonkeyPatch,
    stream_dequant: bool,
    fuse_act: str | None,
) -> None:
    """Verify FP8 LHS + VMEM lhs_scale matches exact FP32 reference across
    arbitrary m_offset % 128 in {0, 32, 64, 96} and 1024-row block boundaries."""
    monkeypatch.setattr(gmm_v2, "_ERGO_GMM_STREAM_DEQUANT", stream_dequant)
    rng = np.random.default_rng(7 if stream_dequant else 19)

    # M = 1408 crosses the 1024-row scale block boundary; irregular group sizes
    # hit unaligned sublane/lane offsets (rem 0, 32, 64, 96) and partial tiles.
    group_sizes_np = np.array([17, 47, 93, 211, 0, 355, 421, 139], dtype=np.int32)
    valid_m = int(group_sizes_np.sum())  # 1283
    size_m = 1408  # tail rows [1283:1408] stay unvisited
    g, k, n = len(group_sizes_np), 1024 if stream_dequant else 128, 256

    x_bf16 = rng.normal(0.0, 2.0, size=(size_m, k)).astype(np.float32)
    # Simulate per-row dynamic FP8 quantization.
    amax = np.max(np.abs(x_bf16), axis=1, keepdims=True)
    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    lhs_scale_np = np.where(amax == 0.0, 1.0, amax / fp8_max).astype(np.float32).reshape(-1)
    lhs_fp8 = jnp.asarray(x_bf16 / lhs_scale_np[:, None]).astype(jnp.float8_e4m3fn)
    lhs_exact_f32 = np.asarray(lhs_fp8.astype(jnp.float32)) * lhs_scale_np[:, None]

    w_fp4, w_scale_u8, w_f32 = _make_mxfp4_weights(rng, g, k, n, qbs=32)

    tile_info = gmm_v2.TileSizes(tile_m=256, tile_k=k, tile_n=256, bucket_base=64)
    out_fp8_lhs = _run_gmm_v2_cpu_interpret(
        lhs_fp8,
        w_fp4,
        jnp.asarray(group_sizes_np),
        w_scale_u8,
        lhs_scale=jnp.asarray(lhs_scale_np),
        tile_info=tile_info,
        fuse_act=fuse_act,
    )
    assert out_fp8_lhs.dtype == jnp.bfloat16
    assert out_fp8_lhs.shape == (size_m, n)

    ref = _ref_grouped_matmul(lhs_exact_f32, w_f32, group_sizes_np, fuse_act=fuse_act)
    got = np.asarray(out_fp8_lhs, dtype=np.float32)

    # Active rows must match FP32 reference within BF16 precision (no intermediate
    # BF16 dequant rounding on LHS!).
    np.testing.assert_allclose(got[:valid_m], ref[:valid_m], rtol=1.5e-2, atol=1e-2)

    # Also compare directly against BF16 dequantized gmm_v2 path.
    lhs_deq_bf16 = jnp.asarray(lhs_exact_f32, dtype=jnp.bfloat16)
    out_bf16_lhs = _run_gmm_v2_cpu_interpret(
        lhs_deq_bf16,
        w_fp4,
        jnp.asarray(group_sizes_np),
        w_scale_u8,
        lhs_scale=None,
        tile_info=tile_info,
        fuse_act=fuse_act,
    )
    got_bf16 = np.asarray(out_bf16_lhs, dtype=np.float32)
    cos = float(
        np.dot(got[:valid_m].ravel(), got_bf16[:valid_m].ravel())
        / (
            np.linalg.norm(got[:valid_m].ravel())
            * np.linalg.norm(got_bf16[:valid_m].ravel())
            + 1e-12
        )
    )
    assert cos > 0.99995, f"Expected cosine > 0.99995 vs BF16 gmm_v2, got {cos}"


@pytest.mark.parametrize(
    ("num_tokens", "exp_tm"),
    [
        (1024, 128),
        (2048, 256),
        (9216, 256),
        (17408, 512),
        (25600, 512),
    ],
)
def test_gmm_v2_fp8_lhs_tpu7x_lowering_ergo_prefill_buckets(
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
    exp_tm: int,
) -> None:
    """Confirm gmm_v2 with FP8 LHS + VMEM lhs_scale lowers cleanly on TPU7x
    across all Ergo R=2 SP prefill buckets (1K/2K non-streamed + 9K/17K/25K streamed)."""
    mesh = AbstractMesh((1,), ("ep",), abstract_device=AbstractDevice("TPU7x", 2, "tpu"))
    monkeypatch.setattr(gmm_v2, "_ERGO_GMM_STREAM_DEQUANT", True)
    with use_abstract_mesh(mesh):
        m_pad = num_tokens * 8
        g, k, n, qbs = 32, 8192, 4096, 32
        lhs = jax.ShapeDtypeStruct((m_pad, k), jnp.float8_e4m3fn)
        lhs_scale = jax.ShapeDtypeStruct((m_pad,), jnp.float32)
        rhs = jax.ShapeDtypeStruct((g, k, n), jnp.float4_e2m1fn)
        rhs_scale = jax.ShapeDtypeStruct((g, k // qbs, n), jnp.uint8)
        group_sizes = jax.ShapeDtypeStruct((g,), jnp.int32)

        lowered = jax.jit(
            lambda l, ls, r, gs, rs: gmm_v2.gmm_v2(
                l,
                r,
                gs,
                rhs_scale=rs,
                lhs_scale=ls,
                expected_m=num_tokens,
                fuse_act="relu2_no_mul",
                preferred_element_type=jnp.bfloat16,
                maybe_quantize_lhs=False,
                zero_initialize=False,
            )
        ).lower(lhs, lhs_scale, rhs, group_sizes, rhs_scale)
        ir = lowered.as_text()
        assert f"gmm_v2-g_32-m_{m_pad}-k_8192-act_relu2_no_mul-n_4096-tm_{exp_tm}-" in ir
        assert "-fp8lhs" in ir
        assert "tpu_custom_call" in ir


def _import_fused_moe_gmm_lightweight():
    """Import fused_moe_gmm without requiring vLLM/torch in CPU-only venv."""
    if "vllm_torchtpu.layers.core.fused_moe_gmm" in sys.modules:
        return sys.modules["vllm_torchtpu.layers.core.fused_moe_gmm"]
    for pkg in (
        "vllm_torchtpu",
        "vllm_torchtpu.layers",
        "vllm_torchtpu.layers.core",
        "vllm_torchtpu.kernels",
        "vllm_torchtpu.kernels.megablox",
    ):
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = [os.path.join("src", *pkg.split("."))]
            sys.modules[pkg] = m
    if "vllm_torchtpu.logger" not in sys.modules:
        logger_mod = types.ModuleType("vllm_torchtpu.logger")

        class _DummyLogger:
            def info(self, *a, **k): ...
            def info_once(self, *a, **k): ...
            def warning(self, *a, **k): ...
            def warning_once(self, *a, **k): ...
            def debug(self, *a, **k): ...

        logger_mod.init_logger = lambda name: _DummyLogger()  # type: ignore[attr-defined]
        sys.modules["vllm_torchtpu.logger"] = logger_mod
    import vllm_torchtpu.layers.core.fused_moe_gmm as mod

    return mod


@pytest.mark.parametrize("with_overlap", [False, True])
@pytest.mark.parametrize("num_tokens", [1024, 2048, 9216, 17408, 25600])
def test_fused_moe_fp8_lhs_tpu7x_end_to_end_lowering(
    monkeypatch: pytest.MonkeyPatch,
    with_overlap: bool,
    num_tokens: int,
) -> None:
    """Confirm end-to-end fused_moe_func_{overlap_}fp8_lhs lowers on 16-device
    TPU7x with int8 sc_ragged_gather_v2, -fp8lhs gmm1, and concrete
    non-Union return annotations."""
    fmg = _import_fused_moe_gmm_lightweight()
    monkeypatch.setattr(gmm_v2, "_ERGO_GMM_STREAM_DEQUANT", True)

    # Verify concrete non-Union return annotations for torch_tpu pallas._verify_signature.
    ret_single = inspect.signature(fmg.fused_moe_func_fp8_lhs).return_annotation
    ret_overlap = inspect.signature(fmg.fused_moe_func_overlap_fp8_lhs).return_annotation
    assert ret_single is jax.Array
    assert ret_overlap == tuple[jax.Array, jax.Array]

    mesh = AbstractMesh((16,), ("ep",), abstract_device=AbstractDevice("TPU7x", 2, "tpu"))
    h, inter, g_local, topk, qbs = 8192, 4096, 32, 8, 32

    with use_abstract_mesh(mesh):
        x_u8 = jax.ShapeDtypeStruct((num_tokens, h), jnp.uint8)
        x_scale = jax.ShapeDtypeStruct((num_tokens, 1), jnp.float32)
        w1 = jax.ShapeDtypeStruct((g_local, h, inter), jnp.float4_e2m1fn)
        w2 = jax.ShapeDtypeStruct((g_local, inter, h), jnp.float4_e2m1fn)
        w1_s = jax.ShapeDtypeStruct((g_local, h // qbs, inter), jnp.uint8)
        w2_s = jax.ShapeDtypeStruct((g_local, inter // qbs, h), jnp.uint8)
        topk_w = jax.ShapeDtypeStruct((num_tokens, topk), jnp.float32)
        topk_ids = jax.ShapeDtypeStruct((num_tokens, topk), jnp.int32)
        experts_start = jax.ShapeDtypeStruct((), jnp.int32)
        norm_s = jax.ShapeDtypeStruct((g_local, h), jnp.float32)
        overlap = jax.ShapeDtypeStruct((num_tokens, h), jnp.bfloat16)

        if with_overlap:
            def _step(xu, xs, w1_, w2_, w1s_, w2s_, tw, ti, es, ns, ov):
                return fmg.fused_moe_func_overlap_fp8_lhs(
                    xu,
                    w1_,
                    w2_,
                    w1s_,
                    w2s_,
                    None,
                    None,
                    tw,
                    ti,
                    es,
                    None,
                    ns,
                    xs,
                    ov,
                    topk=topk,
                    activation="relu2_no_mul",
                    use_ep=True,
                    use_sparse_core=True,
                    onehot_moe_permute_threshold=512,
                    skip_padded_tokens=True,
                    topk_weights_float32=True,
                    expert_output_norm_eps=1e-6,
                    ep_num_replicas=2,
                    ep_size=16,
                )

            fn = jax.jit(
                jax.shard_map(
                    _step,
                    mesh=mesh,
                    in_specs=(P(),) * 11,
                    out_specs=(P(), P()),
                    check_vma=False,
                )
            )
            lowered = fn.lower(
                x_u8, x_scale, w1, w2, w1_s, w2_s, topk_w, topk_ids, experts_start, norm_s, overlap
            )
            out_avals = lowered.out_info
            assert out_avals[0].dtype == jnp.bfloat16
            assert out_avals[0].shape == (num_tokens, h)
            assert out_avals[1].dtype == jnp.bfloat16
            assert out_avals[1].shape == (num_tokens, h)
        else:
            def _step(xu, xs, w1_, w2_, w1s_, w2s_, tw, ti, es, ns):
                return fmg.fused_moe_func_fp8_lhs(
                    xu,
                    w1_,
                    w2_,
                    w1s_,
                    w2s_,
                    None,
                    None,
                    tw,
                    ti,
                    es,
                    None,
                    ns,
                    xs,
                    topk=topk,
                    activation="relu2_no_mul",
                    use_ep=True,
                    use_sparse_core=True,
                    onehot_moe_permute_threshold=512,
                    skip_padded_tokens=True,
                    topk_weights_float32=True,
                    expert_output_norm_eps=1e-6,
                    ep_num_replicas=2,
                    ep_size=16,
                )

            fn = jax.jit(
                jax.shard_map(
                    _step,
                    mesh=mesh,
                    in_specs=(P(),) * 10,
                    out_specs=P(),
                    check_vma=False,
                )
            )
            lowered = fn.lower(
                x_u8, x_scale, w1, w2, w1_s, w2_s, topk_w, topk_ids, experts_start, norm_s
            )
            out_aval = lowered.out_info
            assert out_aval.dtype == jnp.bfloat16
            assert out_aval.shape == (num_tokens, h)

        ir = lowered.as_text()
        assert "sc_ragged_gather_v2" in ir
        assert "-fp8lhs" in ir
        assert "bitcast_convert" in ir or "bitcast" in ir


def test_gmm_v2_fp8_lhs_validation_errors() -> None:
    """Reject mismatched lhs_scale length and tile_m > 896 cleanly."""
    mesh = AbstractMesh((1,), ("ep",), abstract_device=AbstractDevice("TPU7x", 2, "tpu"))
    with use_abstract_mesh(mesh):
        lhs = jax.ShapeDtypeStruct((256, 128), jnp.float8_e4m3fn)
        rhs = jax.ShapeDtypeStruct((2, 128, 256), jnp.float4_e2m1fn)
        rs = jax.ShapeDtypeStruct((2, 4, 256), jnp.uint8)
        gs = jax.ShapeDtypeStruct((2,), jnp.int32)

        bad_scale = jax.ShapeDtypeStruct((128,), jnp.float32)
        with pytest.raises(ValueError, match="lhs_scale must have 256 elements"):
            jax.jit(
                lambda l, ls, r, g, s: gmm_v2.gmm_v2(
                    l,
                    r,
                    g,
                    rhs_scale=s,
                    lhs_scale=ls,
                    preferred_element_type=jnp.bfloat16,
                    maybe_quantize_lhs=False,
                )
            ).lower(lhs, bad_scale, rhs, gs, rs)

        ok_scale = jax.ShapeDtypeStruct((1024,), jnp.float32)
        lhs_big = jax.ShapeDtypeStruct((1024, 128), jnp.float8_e4m3fn)
        huge_tile = gmm_v2.TileSizes(tile_m=1024, tile_k=128, tile_n=256, bucket_base=256)
        with pytest.raises(ValueError, match="tile_m <= 896"):
            jax.jit(
                lambda l, ls, r, g, s: gmm_v2.gmm_v2(
                    l,
                    r,
                    g,
                    rhs_scale=s,
                    lhs_scale=ls,
                    tile_info=huge_tile,
                    preferred_element_type=jnp.bfloat16,
                    maybe_quantize_lhs=False,
                )
            ).lower(lhs_big, ok_scale, rhs, gs, rs)

        with pytest.raises(NotImplementedError, match="gated fuse_act"):
            jax.jit(
                lambda l, ls, r, g, s: gmm_v2.gmm_v2(
                    l,
                    r,
                    g,
                    rhs_scale=s,
                    lhs_scale=ls,
                    fuse_act="silu",
                    preferred_element_type=jnp.bfloat16,
                    maybe_quantize_lhs=False,
                )
            ).lower(lhs_big, ok_scale, rhs, gs, rs)

