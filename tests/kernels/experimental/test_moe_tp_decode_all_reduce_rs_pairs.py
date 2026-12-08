# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""2-stage chip-paired reduce-scatter (fast pairs, bf16 wire) and K3 decode
schedule tests (compact_rows=16, w2_n_chunk, m=112 fixed rows)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.experimental import moe_tp_decode_nvfp4 as nvfp4_pkg
from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce
from vllm_torchtpu.kernels.experimental.moe_tp_decode_nvfp4 import (
    kernel as nvfp4_kernel,
)


def _tpu7x():
    return pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)


def _glm52_ep2tp4_shapes(m: int):
    sds = jax.ShapeDtypeStruct
    e, el, h, i, fs = 256, 128, 6144, 512, 256
    return (
        sds((m, h), jnp.bfloat16),
        sds((m, e), jnp.float32),
        sds((e,), jnp.float32),
        sds((el, h, 2 * i), jnp.float4_e2m1fn),
        sds((el, i, h), jnp.float4_e2m1fn),
        sds((el, h // 512, 1, 2 * i), jnp.float32),
        sds((el, i // 512, 1, h), jnp.float32),
        sds((h, 2 * fs), jnp.float8_e4m3fn),
        sds((2 * fs,), jnp.float32),
        sds((fs, h), jnp.float8_e4m3fn),
        sds((h,), jnp.float32),
    )


# ---------------------------------------------------------------------------
# Spec, naming, VMEM, and admission checks
# ---------------------------------------------------------------------------


def test_make_spec_rs_pairs_and_ag_pairs_threshold(monkeypatch):
    """AG_PAIRS=48 disables chip-paired AG at m=16, 32; AG_PAIRS=16 enables it.
    rs_pair_rows clamps cleanly to {0, tile_rows, m} and needs fast_pairs."""
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)

    # AG_PAIRS=48 leaves m=16, 32 flat; AG_PAIRS=16 activates chip-paired AG.
    for m in (16, 32):
        s48 = all_reduce.make_spec(8, m, 6144, pair_rows=48, piece_rows=16)
        s16 = all_reduce.make_spec(8, m, 6144, pair_rows=16, piece_rows=16)
        assert s48.pair_rows == 0 and not s48.pairs(m)
        assert s16.pair_rows == 16 and s16.pairs(m)

    # rs_pair_rows clamping
    s_off = all_reduce.make_spec(
        8, 32, 6144, pair_rows=16, rs_pair_rows=64, fast_pairs=True
    )
    assert s_off.rs_pair_rows == 0 and not s_off.fast_pairs

    s_trim = all_reduce.make_spec(
        8, 96, 6144, pair_rows=16, piece_rows=16, rs_pair_rows=16, fast_pairs=True
    )
    assert s_trim.rs_pair_rows == 16
    assert s_trim.rs_pairs(16) and s_trim.rs_pairs(96) and not s_trim.rs_pairs(8)
    assert all_reduce.kernel_name(s_trim).endswith("-rspairs_16_fp-pairs_16-pieces_16")

    s_full = all_reduce.make_spec(8, 96, 6144, rs_pair_rows=48, fast_pairs=True)
    assert s_full.rs_pair_rows == 96
    assert not s_full.rs_pairs(16) and s_full.rs_pairs(96)
    assert all_reduce.kernel_name(s_full).endswith("-rspairs_96_fp")

    with pytest.raises(ValueError, match="needs fast_pairs"):
        all_reduce.make_spec(8, 96, 6144, rs_pair_rows=16)
    with pytest.raises(ValueError, match="even n"):
        all_reduce.make_spec(3, 96, 1536, rs_pair_rows=16, fast_pairs=True)


def test_compact_fixed_rows_and_vmem_plan_m112_m128(monkeypatch):
    """compact_fixed_rows keeps 8 rows through m=128; compact_rows=16 with the
    fast-pairs RS keeps nb=4 through m=128 at GLM-5.2 EP2xTP4."""
    info = _tpu7x()
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)

    for m in (16, 32, 48, 64, 80, 96, 112, 128):
        assert nvfp4_kernel.compact_fixed_rows(m) == 8
        assert nvfp4_kernel.compact_fixed_rows(m, 16) == 8
    assert nvfp4_kernel.compact_fixed_rows(160) == 16
    assert nvfp4_kernel.compact_fixed_rows(192) == 16
    assert nvfp4_kernel.compact_fixed_rows(160, 16) == 16

    for m in (16, 32, 64, 80, 96, 112, 128):
        shapes = _glm52_ep2tp4_shapes(m)
        assert nvfp4_pkg.can_use_moe_tp_decode_nvfp4(
            *shapes,
            topk=8,
            n_ranks=8,
            w2_n_chunk=1024,
            ag_pairs=16,
            exchange_pieces=16,
            rs_pairs=16,
            ar_fast_pairs=True,
            row_buckets=nvfp4_pkg.EXTENDED_ROW_BUCKETS,
            compact=True,
            compact_rows=16,
        ), m
        spec_k3 = all_reduce.make_spec(8, m, 6144, 16, 16, 16, fast_pairs=True)
        plan_k3 = nvfp4_kernel._select_vmem_plan(
            m,
            6144,
            512,
            12,
            1,
            1,
            256,
            256,
            info,
            spec_k3,
            compact=True,
            compact_rows=16,
            local_experts=128,
        )
        assert plan_k3 is not None
        assert plan_k3[0] == 4, (m, plan_k3)

    # Invalid compact_rows refused cleanly.
    assert not nvfp4_pkg.can_use_moe_tp_decode_nvfp4(
        *_glm52_ep2tp4_shapes(96),
        topk=8,
        n_ranks=8,
        compact=True,
        compact_rows=24,
    )


def test_fast_pairs_spec_and_tpu7x_lowering(monkeypatch):
    """Verify fast_pairs spec/naming and TPU7x lowering for 8c & 16c."""
    info = _tpu7x()
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    s_fp = all_reduce.make_spec(8, 48, 6144, 32, 0, 32, fast_pairs=True)
    assert s_fp.fast_pairs
    assert "-rspairs_48_fp-pairs_48" in all_reduce.kernel_name(s_fp)

    # fast_pairs=True without rs_pairs clamps cleanly to False.
    s_off = all_reduce.make_spec(8, 48, 6144, 48, 16, 0, fast_pairs=True)
    assert not s_off.fast_pairs

    mesh = Mesh(np.asarray(jax.devices()[:1]), ("d",))
    sds = jax.ShapeDtypeStruct
    specs = (P("d"), P("d"), P(), P(), P(), P()) + (P("d"),) * 8
    cases = ((8, 32, False), (8, 48, True), (8, 96, True), (16, 96, True))
    for n_ranks, m, cp in cases:
        x, sc, b, *w = _glm52_ep2tp4_shapes(m)
        sc_i32 = sds((), jnp.int32)
        fn = jax.jit(
            jax.shard_map(
                lambda x_, sc_, b_, nv_, rk_, e0_, *w_, nr=n_ranks, c=cp: (
                    nvfp4_pkg.moe_tp_decode_nvfp4(
                        x_,
                        sc_,
                        b_,
                        nv_,
                        rk_,
                        *w_,
                        e0_,
                        routed_scale=2.5,
                        topk=8,
                        n_ranks=nr,
                        fast=True,
                        w2_n_chunk=1024,
                        ag_pairs=32,
                        exchange_pieces=0,
                        rs_pairs=32,
                        ar_fast_pairs=True,
                        compact=c,
                        compact_rows=16,
                    )
                ),
                mesh=mesh,
                in_specs=specs,
                out_specs=P("d"),
                check_vma=False,
            )
        )
        hlo = (
            fn.trace(x, sc, b, sc_i32, sc_i32, sc_i32, *w)
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
        assert "tpu_custom_call" in hlo
        assert "_fp-" in hlo
