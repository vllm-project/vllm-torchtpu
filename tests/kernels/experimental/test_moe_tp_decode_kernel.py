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
"""moe_tp_decode: admission, and the fused kernel and the adapter's op body on
16 CPU devices.

The 16-device checks run this file as a script in two subprocesses, because
the host device count (XLA_FLAGS) must be set before JAX starts. They use TPU
interpret mode with the race detector, so they check routing, the DMA and
semaphore protocols and the arithmetic (against an f32 reference and against
_expected, the kernel's roundings in plain JAX ops), not Mosaic lowering,
VMEM limits or TPU timing.
"""

import contextlib
import dataclasses
import functools
import io
import json
import math
import os
import subprocess
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental import moe_tp_decode as kernel
from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce
from vllm_torchtpu.kernels.experimental.moe_tp_decode import kernel as kernel_impl
from vllm_torchtpu.kernels.experimental.moe_tp_decode.kernel import _quantize_blocks
from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul

F8, BF16, F32 = jnp.float8_e4m3fn, jnp.bfloat16, jnp.float32
FP8_MAX = float(jnp.finfo(F8).max)
# gmm_v2's activation quantization block (its quant_block_size).
Q_BLOCK = 512
N_RANKS = 16
# One rank's slice of GLM-5.2 at TP16.
GLM52_TP16 = dict(h=6144, e=256, i=128, fs=128, topk=8)
# h / 16 = 256: two lane groups per chunk, so the fold path exists (8 rows).
# Few experts keep interpret mode fast; 8 active experts still refill the
# ring (6 slots).
SMALL = dict(h=4096, e=8, i=128, fs=128, topk=4)
ROUTED_SCALE = 2.5
# Expert range on EP x TP weights: EP 4 x TP 4 over 16 ranks (groups of 4
# consecutive ranks, as TPU_MOE_EP_TP_SIZE=4 splits them). Each rank holds
# e / ep = 4 experts at i = 256 columns, i.e. two 128-column ring items per
# expert; routing still covers all 16 experts.
SMALL_EP = dict(h=2048, e=16, i=256, fs=128, topk=4, ep=4)
# GLM-5.2-FP8 at EP 4 x TP 4 (TPU_MOE_EP_TP_SIZE=4 on 16 ranks): 64 experts
# per rank at I = 2048 / 4 = 512.
GLM52_EP4TP4 = dict(h=6144, e=256, i=512, fs=128, topk=8, ep=4)
EP_CASES = ((16, 16), (32, 12), (64, 33), (16, 0))
# (rows, n_valid) called directly: zero and full for 16 rows; fold, trim and
# full for 32; fold (8, the most rows that fold), trim (16) and full with
# padding (33, the fewest tokens only this bucket serves) for 64. Zero and
# unpadded full run the same code at every row count, so 64 rows skip them
# (the worker runs under a timeout); arming's all-reduce self-test runs both
# at 64 rows on the device. The 16-row fold path runs through the adapter's
# op body (BODY_CASE), which derives n_valid from a padding mask.
CASES = (
    (16, 0),
    (16, 16),
    (32, 1),
    (32, 12),
    (32, 32),
    (64, 8),
    (64, 16),
    (64, 33),
)
BODY_CASE = (16, 7)
# fast=True (TPU_MOE_TP_DECODE_FAST) on the plain-TP path (one ring item per
# expert): bitwise against fast=False.
FAST_CASES = ((16, 0), (16, 16), (32, 12))
# A token count the kernel does not admit: the op body's psum path.
CHAIN_ROWS = 128
# (rows, n_valid) between two kernel sizes, through the op body with
# TPU_MOE_TP_DECODE_PAD_ROWS: the kernel runs on the next size (32, 64). 48:36
# is a batch-9 decode step (9 requests x 4 tokens) in a 48-token bucket.
PAD_CASES = ((24, 20), (48, 36))
# Row 0 of OUTLIER_CASE gets OUTLIER at OUTLIER_COLUMN (inside the second
# 512-column block), and every weight on that column is zeroed, so it moves
# nothing but quantization scales.
OUTLIER_CASE = (16, 16)
OUTLIER_COLUMN = Q_BLOCK + 7
OUTLIER = 2.0**20
# Kernel vs an f32 reference with dequantized weights and unquantized
# activations, i.e. the kernel's FP8 activations and bf16 roundings: measured
# rel-L2 0.044 to 0.046 and cos >= 0.9989 on these inputs.
TOLERANCE = dict(rel_l2=0.06, cos=0.998)
# Kernel vs _expected, the same arithmetic in plain JAX ops: measured rel-L2
# 0 to 5e-5 (a few elements one bf16 ulp apart); one scale per row of the
# routed x instead of per 512 columns gives 0.19 on the outlier case.
EXPECTED_REL_L2 = 1e-3
# TPU_MOE_TP_DECODE_HALF_N_CHUNK (A) and _GATHER_DOWN (B): bitwise against the
# base kernel. h = 1024, so a half chunk changes the chunk count (2 -> 4); 32
# experts at top-4, so routes can stay inside few 8-row groups (clustered) or
# put every expert in every group (spread); 4 ranks, since neither flag
# touches the all-reduce. n_valid 96 on 64 rows is clamped to 64.
FLAGS = dict(h=1024, e=32, i=128, fs=128, topk=4)
FLAG_RANKS = 4
FLAG_ROWS = (64, 96, 112, 128)
FLAG_CASES = tuple(
    (rows, n_valid)
    for rows in FLAG_ROWS
    for n_valid in dict.fromkeys((rows, 96, 17, 5))
)
FLAG_ROUTES = ("random", "one_expert", "clustered", "spread")
FLAG_VARIANTS = {
    "A": dict(half_n_chunk=True),
    "B": dict(gather_down=True),
    "A+B": dict(half_n_chunk=True, gather_down=True),
}
# TPU_MOE_TP_DECODE_MXU_ORDER (M), alone and with half chunks: bitwise against
# the base kernel on the same cases. Apart from FLAG_VARIANTS since it adds
# VMEM (the staged row scales). At these shapes h / _Q_BLOCK = 2 gate_up
# blocks pair with 2 (M) or 4 (M+A) second-matmul chunks per ring step; the
# routes give both ring loops (more hit experts than _NUM_BUFFERS) and the
# drain loop alone (n_valid 5, clustered: 4 experts).
MXU_ORDER_VARIANTS = {
    "M": dict(mxu_order=True),
    "M+A": dict(mxu_order=True, half_n_chunk=True),
}
ALL_FLAG_VARIANTS = {**FLAG_VARIANTS, **MXU_ORDER_VARIANTS}
# The same comparison on the incumbent schedule (fast=False).
FLAG_SLOW_CASES = ((128, 128, "random"), (112, 17, "spread"))


def _tpu7x():
    return pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)


def _shapes(m, h, e, i, fs, *, w_dtype=jnp.float8_e4m3fn, score_experts=None):
    sds = jax.ShapeDtypeStruct
    f32 = jnp.float32
    return (
        sds((m, h), jnp.bfloat16),
        sds((m, score_experts or e), f32),
        sds((score_experts or e,), f32),
        sds((e, h, 2 * i), w_dtype),
        sds((e, i, h), w_dtype),
        sds((e, 1, 1, 2 * i), f32),
        sds((e, 1, 1, h), f32),
        sds((h, 2 * fs), w_dtype),
        sds((2 * fs,), f32),
        sds((fs, h), w_dtype),
        sds((h,), f32),
    )


def _glm52_shapes(rows, **kwargs):
    c = GLM52_TP16
    return _shapes(rows, c["h"], c["e"], c["i"], c["fs"], **kwargs)


def _glm52_ep_shapes(rows, ep=4):
    c = GLM52_EP4TP4
    return _shapes(rows, c["h"], c["e"] // ep, c["i"], c["fs"], score_experts=c["e"])


@pytest.mark.parametrize(
    "rows, admitted", [(16, True), (32, True), (64, True), (48, False)]
)
def test_admits_an_expert_range_at_glm52_ep4_tp4_shapes(monkeypatch, rows, admitted):
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    shapes = _glm52_ep_shapes(rows)
    assert kernel.can_use_moe_tp_decode(*shapes, topk=8, n_ranks=N_RANKS) is admitted


def test_refuses_an_expert_block_that_does_not_tile_the_router(monkeypatch):
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    c = GLM52_EP4TP4
    shapes = _shapes(16, c["h"], 48, c["i"], c["fs"], score_experts=c["e"])
    assert not kernel.can_use_moe_tp_decode(*shapes, topk=8, n_ranks=N_RANKS)


def test_expert_range_kernel_name(monkeypatch):
    assert kernel.kernel_name(64, 16, 6144, 512, 128, 16, 256).endswith("-ne_256")
    assert kernel.kernel_name(256, 16, 6144, 128, 128, 16, 256) == (
        kernel.kernel_name(256, 16, 6144, 128, 128, 16)
    )


def test_half_n_chunk_applies_above_64_rows_and_names_the_kernel():
    n_chunk = kernel_impl._n_chunk
    assert [n_chunk(m, True) for m in (16, 64, 80, 128)] == [512, 512, 256, 256]
    assert [n_chunk(m, False) for m in (64, 128)] == [512, 512]
    name = functools.partial(kernel.kernel_name, 256, h=6144, i=128, shared_inter=128)
    assert name(m=128, n_ranks=16, half_n_chunk=True).endswith("-hnc")
    # Where it changes nothing the kernel is the base kernel, name included.
    assert name(m=64, n_ranks=16, half_n_chunk=True) == name(m=64, n_ranks=16)
    assert not name(m=128, n_ranks=16).endswith("-hnc")


def test_gather_down_names_the_kernel():
    name = functools.partial(kernel.kernel_name, 256, h=6144, i=128, shared_inter=128)
    assert name(m=64, n_ranks=16, gather_down=True).endswith("-gd")
    assert name(m=128, n_ranks=16, half_n_chunk=True, gather_down=True).endswith(
        "-hnc-gd"
    )


def test_mxu_order_names_the_kernel():
    name = functools.partial(kernel.kernel_name, 256, h=6144, i=128, shared_inter=128)
    assert name(m=64, n_ranks=16, mxu_order=True).endswith("-mo")
    assert name(m=128, n_ranks=16, half_n_chunk=True, mxu_order=True).endswith(
        "-hnc-mo"
    )
    # gather_down keeps its own second matmul, so mxu_order changes nothing.
    gd = dict(m=128, n_ranks=16, gather_down=True)
    assert name(**gd, mxu_order=True) == name(**gd)


def test_gathered_second_matmul_rows_round_as_the_full_matmul():
    # The flag workers compare gather_down with the base kernel bit for bit
    # in interpret mode, where the matmuls run on this host's XLA. The MXU
    # gives a row the same K-dot whatever the other rows are; XLA:CPU does
    # only at some shapes (an FP8 [32, 128] x [128, 512] matmul is summed
    # over K in two halves, a [64, 128] x [128, 512] one in K order). So the
    # gathered chunks ([32, 128] x [128, _GATHER_N_CHUNK]) must round as the
    # full matmul's chunks do at every flag row count, or those checks would
    # fail on the host's matmul alone.
    rng = np.random.default_rng(0)
    i, gn, rows = FLAGS["i"], kernel_impl._GATHER_N_CHUNK, 32
    lhs = jnp.asarray(rng.standard_normal((max(FLAG_ROWS), i)) * 100, F8)
    rhs = jnp.asarray(rng.standard_normal((i, kernel_impl._N_CHUNK)) * 50, F8)
    matmul = jax.jit(lambda a, b: jnp.matmul(a, b, preferred_element_type=F32))
    gathered = np.asarray(matmul(lhs[:rows], rhs[:, :gn])).view(np.uint32)
    for m in FLAG_ROWS:
        for half in (False, True):
            n_chunk = kernel_impl._n_chunk(m, half)
            full = np.asarray(matmul(lhs[:m], rhs[:, :n_chunk]))
            assert np.array_equal(full[:rows, :gn].view(np.uint32), gathered), (
                m,
                n_chunk,
            )


def _group_lists(wtab):
    """Per column, the 8-row groups holding a nonzero weight (numpy)."""
    groups = wtab.reshape(wtab.shape[0] // 8, 8, wtab.shape[1])
    hit = (groups != 0).any(axis=1)
    return [np.flatnonzero(hit[:, col]).tolist() for col in range(wtab.shape[1])]


@pytest.mark.parametrize("rows", [16, 80, 112, 128])
def test_group_table_lists_each_columns_groups_then_the_dummy(rows):
    rng = np.random.default_rng(rows)
    e, slots = 256, kernel_impl._group_slots(rows)
    wtab = np.zeros((rows, e), np.float32)
    for r in range(rows):
        wtab[r, rng.choice(e, 8, replace=False)] = rng.uniform(0.05, 0.3, 8)
    wtab[:, 7] = 0.5  # every group
    wtab[:, 9] = 0.0  # no group
    wtab[3, 9] = -0.0  # a signed zero is no weight
    wtab[rows - 1, 11] = np.nan  # NaN is a nonzero coefficient
    table = np.full((slots + 1, e), -1, np.int32)
    kernel_impl._store_group_table(jnp.asarray(wtab), table)
    for col, want in enumerate(_group_lists(wtab)):
        count = int(table[slots, col])
        assert count == len(want), col
        assert table[:count, col].tolist() == want, col
        assert (table[count:slots, col] == rows // 8).all(), col
    assert table[slots, 7] == rows // 8 and table[slots, 9] == 0
    assert table[slots, 11] >= 1


@pytest.mark.parametrize("variant", ["base", *FLAG_VARIANTS])
def test_vmem_plan_admits_128_rows_with_each_flag(monkeypatch, variant):
    # GLM-5.2 TP16 at 128 rows. half_n_chunk adds no VMEM; gather_down adds
    # the owner's dummy group, the gathered rows' source and the group table.
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    gather_down = FLAG_VARIANTS.get(variant, {}).get("gather_down", False)
    shapes = _glm52_shapes(128)
    assert kernel.can_use_moe_tp_decode(
        *shapes, topk=8, n_ranks=N_RANKS, gather_down=gather_down
    )
    c, info = GLM52_TP16, _tpu7x()
    spec = all_reduce.make_spec(N_RANKS, 128, c["h"])
    plan = functools.partial(
        kernel_impl._vmem_plan, 128, c["h"], c["i"], c["e"], c["fs"], info, spec
    )
    need, limit = plan(gather_down)
    base_need, _ = plan(False)
    extra = 8 * c["h"] * 4 + 136 * c["i"] * 4 + 24 * 256 * 4
    assert need - base_need == (extra if gather_down else 0)
    assert limit <= info.vmem_capacity_bytes * kernel_impl.VMEM_FRACTION


def test_vmem_plan_admits_128_rows_with_mxu_order(monkeypatch):
    # mxu_order adds its staged row scales, one [rows, 128] f32 plane, with or
    # without half chunks; with gather_down it does nothing (no plane).
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    assert kernel.can_use_moe_tp_decode(
        *_glm52_shapes(128), topk=8, n_ranks=N_RANKS, mxu_order=True
    )
    c, info = GLM52_TP16, _tpu7x()
    spec = all_reduce.make_spec(N_RANKS, 128, c["h"])
    plan = functools.partial(
        kernel_impl._vmem_plan, 128, c["h"], c["i"], c["e"], c["fs"], info, spec
    )
    need, limit = plan(False, True)
    assert need - plan(False, False)[0] == 128 * 128 * 4
    assert plan(True, True) == plan(True, False)
    assert limit <= info.vmem_capacity_bytes * kernel_impl.VMEM_FRACTION


@pytest.mark.parametrize(
    "rows, admitted",
    [(16, True), (32, True), (64, True), (128, True), (8, False), (48, False)],
)
def test_admits_the_decode_buckets_at_glm52_shapes(monkeypatch, rows, admitted):
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    shapes = _glm52_shapes(rows)
    assert kernel.can_use_moe_tp_decode(*shapes, topk=8, n_ranks=N_RANKS) is admitted


def test_extra_rows_add_decode_buckets(monkeypatch):
    monkeypatch.setenv("TPU_MOE_TP_DECODE_EXTRA_ROWS", "96,150,224")
    assert kernel.row_buckets() == (16, 32, 64, 80, 96, 112, 128, 160, 192, 224)


@pytest.mark.parametrize(
    "rows, admitted",
    [(96, True), (128, True), (160, True), (192, True), (224, False)],
)
def test_row_gathered_admits_at_glm52_ep16_shapes(monkeypatch, rows, admitted):
    from vllm_torchtpu.kernels.experimental.moe_tp_decode import kernel_rg

    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    monkeypatch.setenv("TPU_MOE_TP_DECODE_EXTRA_ROWS", "224")
    monkeypatch.setenv("TPU_MOE_TP_DECODE_VMEM_FRACTION", "1.0")
    shapes = _shapes(rows, 6144, 16, 2048, 128, score_experts=256)
    got = kernel_rg.can_use_moe_tp_decode_rg(
        *shapes, topk=8, n_ranks=N_RANKS, ag_pairs=96, exchange_pieces=96
    )
    assert got is admitted
    # Packed FP4 (uint8) routed weights are served by their own kernel, never kernel_rg.
    fp4_shapes = list(shapes)
    fp4_shapes[3] = jax.ShapeDtypeStruct((16, 3072, 4096), jnp.uint8)
    fp4_shapes[4] = jax.ShapeDtypeStruct((16, 1024, 6144), jnp.uint8)
    assert not kernel_rg.can_use_moe_tp_decode_rg(*fp4_shapes, topk=8, n_ranks=N_RANKS)
    # Odd rank counts cannot use chip-pair all-gather when ag_pairs <= rows.
    assert not kernel_rg.can_use_moe_tp_decode_rg(
        *_shapes(96, 3840, 16, 2048, 128, score_experts=240),
        topk=8,
        n_ranks=15,
        ag_pairs=96,
    )


def test_row_gathered_vmem_headroom_admits_224_rows(monkeypatch):
    from vllm_torchtpu.kernels.experimental.moe_tp_decode import kernel_rg

    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    monkeypatch.setenv("TPU_MOE_TP_DECODE_EXTRA_ROWS", "224")
    monkeypatch.setenv("TPU_MOE_TP_DECODE_VMEM_FRACTION", "1.0")
    monkeypatch.setenv("TPU_MOE_TP_DECODE_RG_VMEM_HEADROOM", "1.15")
    shapes = _shapes(224, 6144, 16, 2048, 128, score_experts=256)
    assert kernel_rg.can_use_moe_tp_decode_rg(*shapes, topk=8, n_ranks=N_RANKS)


@pytest.mark.parametrize(
    ("ag_pairs", "pieces", "suffix"),
    [(0, 0, ""), (96, 96, "-pairs_160-pieces_160"), (16, 0, "-pairs_16")],
)
def test_row_gathered_kernel_takes_chip_pairs_and_pieces(
    monkeypatch, ag_pairs, pieces, suffix
):
    from vllm_torchtpu.kernels.experimental.moe_tp_decode import kernel_rg

    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    monkeypatch.setenv("TPU_MOE_TP_DECODE_VMEM_FRACTION", "1.0")
    m, h = 160, GLM52_TP16["h"]
    shapes = _shapes(m, h, 16, 2048, 128, score_experts=256)
    x, scores, bias, *weights = (jnp.zeros(s.shape, s.dtype) for s in shapes)
    run = jax.jit(
        lambda *a: kernel_rg.moe_tp_decode_rg(
            *a,
            routed_scale=ROUTED_SCALE,
            topk=8,
            n_ranks=N_RANKS,
            ag_pairs=ag_pairs,
            exchange_pieces=pieces,
        )
    )
    text = str(jax.make_jaxpr(run)(x, scores, bias, m, 3, *weights, 48))
    served = kernel_rg.kernel_name(16, m, h, 2048, 128, N_RANKS, 256)
    assert f"{served}{suffix}" in text
    assert ("-pairs_" in text) == bool(ag_pairs)
    assert ("-pieces_" in text) == bool(pieces)


@pytest.mark.parametrize("rows", [96, 128, 160, 192])
def test_row_gathered_tpu7x_lowering(monkeypatch, rows):
    from jax.sharding import (
        AbstractDevice,
        AbstractMesh,
        NamedSharding,
        use_abstract_mesh,
    )
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.kernels.experimental.moe_tp_decode import kernel_rg

    monkeypatch.setenv("TPU_MOE_TP_DECODE_VMEM_FRACTION", "1.0")
    tpu7x_dev = AbstractDevice(device_kind="TPU7x", num_cores=1, platform="tpu")
    amesh = AbstractMesh((N_RANKS,), ("d",), abstract_device=tpu7x_dev)
    h, e_loc, i, fs, e_tot = GLM52_TP16["h"], 16, 2048, 128, 256
    with use_abstract_mesh(amesh):
        assert kernel_rg.can_use_moe_tp_decode_rg(
            *_shapes(rows, h, e_loc, i, fs, score_experts=e_tot),
            topk=8,
            n_ranks=N_RANKS,
            ag_pairs=96,
            exchange_pieces=96,
        )
        sh_d, sh_r = NamedSharding(amesh, P("d")), NamedSharding(amesh, P())
        specs = (P("d"), P("d"), P(), P(), P("d"), P("d")) + (P("d"),) * 8

        def lower_body(x, s, b, nv, rk, e0, *w):
            return kernel_rg.moe_tp_decode_rg(
                x,
                s,
                b,
                nv[0],
                rk.reshape(()),
                *w,
                e0.reshape(()),
                routed_scale=ROUTED_SCALE,
                topk=8,
                n_ranks=N_RANKS,
                hbm_operands=True,
                ag_pairs=96,
                exchange_pieces=96,
            )

        fn = jax.jit(
            jax.shard_map(
                lower_body,
                mesh=amesh,
                in_specs=specs,
                out_specs=P("d"),
                check_vma=False,
            ),
            out_shardings=sh_d,
        )
        l_args = (
            jax.ShapeDtypeStruct((N_RANKS * rows, h), BF16, sharding=sh_d),
            jax.ShapeDtypeStruct((N_RANKS * rows, e_tot), F32, sharding=sh_d),
            jax.ShapeDtypeStruct((e_tot,), F32, sharding=sh_r),
            jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh_r),
            jax.ShapeDtypeStruct((N_RANKS, 1), jnp.int32, sharding=sh_d),
            jax.ShapeDtypeStruct((N_RANKS, 1), jnp.int32, sharding=sh_d),
            jax.ShapeDtypeStruct((N_RANKS * e_loc, h, 2 * i), F8, sharding=sh_d),
            jax.ShapeDtypeStruct((N_RANKS * e_loc, i, h), F8, sharding=sh_d),
            jax.ShapeDtypeStruct((N_RANKS * e_loc, 1, 1, 2 * i), F32, sharding=sh_d),
            jax.ShapeDtypeStruct((N_RANKS * e_loc, 1, 1, h), F32, sharding=sh_d),
            jax.ShapeDtypeStruct((N_RANKS * h, 2 * fs), F8, sharding=sh_d),
            jax.ShapeDtypeStruct((N_RANKS * 2 * fs,), F32, sharding=sh_d),
            jax.ShapeDtypeStruct((N_RANKS * fs, h), F8, sharding=sh_d),
            jax.ShapeDtypeStruct((N_RANKS * h,), F32, sharding=sh_d),
        )
        mlir = fn.trace(*l_args).lower(lowering_platforms=("tpu",)).as_text()
        assert "tpu_custom_call" in mlir
        assert f"-rg32-e_16-m_{rows}-" in mlir
        assert f"-pairs_{rows}-pieces_{rows}" in mlir


@pytest.mark.parametrize(
    "info, shapes, n_ranks",
    [
        pytest.param(
            lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_V6E, 1),
            _glm52_shapes(16),
            16,
            id="no-fp8-mxu",
        ),
        pytest.param(
            _tpu7x, _glm52_shapes(16, w_dtype=jnp.bfloat16), 16, id="bf16-weights"
        ),
        pytest.param(
            _tpu7x, _glm52_shapes(16, score_experts=128), 16, id="not-every-expert"
        ),
        pytest.param(_tpu7x, _glm52_shapes(16), 1, id="one-rank"),
        pytest.param(_tpu7x, _glm52_shapes(16), 32, id="chunk-not-lane-aligned"),
    ],
)
def test_refuses(monkeypatch, info, shapes, n_ranks):
    monkeypatch.setattr(pltpu, "get_tpu_info", info)
    assert not kernel.can_use_moe_tp_decode(*shapes, topk=8, n_ranks=n_ranks)


def test_row_paths_at_glm52_shapes(monkeypatch):
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    h = GLM52_TP16["h"]
    # 6144 / 16 = 3 lane groups per chunk, so up to 16 // 3 = 5 rows fold.
    assert all_reduce.selftest_row_counts(all_reduce.make_spec(16, 16, h)) == [16, 5, 0]
    assert all_reduce.selftest_row_counts(all_reduce.make_spec(16, 32, h)) == [
        32,
        5,
        16,
        0,
    ]
    assert all_reduce.selftest_row_counts(all_reduce.make_spec(16, 64, h)) == [
        64,
        5,
        16,
        0,
    ]


def test_chip_pair_spec_and_pairing_check(monkeypatch):
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    h = GLM52_TP16["h"]
    # The pair rows round up to the paths that exist: the 16-row trim (or
    # 16-row full) path, the full path, or none.
    rounded = [all_reduce.make_spec(16, 64, h, p).pair_rows for p in (0, 1, 16, 17)]
    assert rounded == [0, 16, 16, 64]
    assert all_reduce.make_spec(16, 64, h, 65).pair_rows == 0
    assert all_reduce.make_spec(16, 16, h, 32).pair_rows == 0
    spec = all_reduce.make_spec(16, 64, h, 32)
    assert all_reduce.kernel_name(spec).endswith("-pairs_64")
    assert not spec.pairs(16) and spec.pairs(64)
    assert kernel.kernel_name(256, 64, h, 128, 128, 16, pair_rows=64).endswith(
        "-pairs_64"
    )

    paired = [((i // 2 % 2, i // 4, 0), i % 2) for i in range(8)]
    all_reduce.check_chip_pairs(paired)
    for wrong in (
        paired[1:] + paired[:1],
        [paired[i] for i in (0, 2, 1, 3, 4, 5, 6, 7)],
    ):
        with pytest.raises(ValueError, match="2i and 2i \\+ 1"):
            all_reduce.check_chip_pairs(wrong)
    with pytest.raises(ValueError, match="2i and 2i \\+ 1"):
        all_reduce.check_chip_pairs([((), None)] * 8)


def test_selftest_inputs_have_exact_sums_that_expose_a_wrong_chunk(monkeypatch):
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    spec = all_reduce.make_spec(N_RANKS, 16, GLM52_TP16["h"])
    x = all_reduce.selftest_inputs(spec)
    total = x.sum(0)
    assert np.array_equal(total.astype(jnp.bfloat16).astype(np.float32), total)
    assert all_reduce.selftest_ok(spec, x, total, 16)
    assert not all_reduce.selftest_ok(spec, x, np.roll(total, 128, axis=1), 16)
    padded = total.copy()
    padded[3:] = -0.0
    assert not all_reduce.selftest_ok(spec, x, padded, 3)


def test_routed_x_scales_per_512_column_block_as_gmm_v2():
    rows, h, lanes = 16, 4 * Q_BLOCK, 128

    def quantize(x):
        q = np.zeros((rows, h), F8)
        scales = np.zeros((h // Q_BLOCK, rows, lanes), BF16)
        _quantize_blocks(jnp.asarray(x), q, scales)
        return q.view(np.uint8), scales

    x = np.asarray(jax.random.normal(jax.random.key(1), (rows, h)), BF16)
    x[1, 2 * Q_BLOCK : 3 * Q_BLOCK] = 0  # row 1, block 2
    q, scales = quantize(x)
    for b, (want_q, want_s) in enumerate(_gmm_v2_quantize(jnp.asarray(x))):
        block = slice(b * Q_BLOCK, (b + 1) * Q_BLOCK)
        assert np.array_equal(q[:, block], np.asarray(want_q).view(np.uint8))
        assert np.array_equal(scales[b], np.broadcast_to(want_s, (rows, lanes)))
    # An all-zero block keeps scale 0 and quantizes to 0, where quantize_block
    # would use scale 1.
    assert not scales[2, 1].any() and not q[1, 2 * Q_BLOCK : 3 * Q_BLOCK].any()
    # One outlier changes its own block's scale and FP8 values, nothing else;
    # one scale per row would carry it to row 0's other blocks.
    x[0, OUTLIER_COLUMN] = OUTLIER
    q_out, scales_out = quantize(x)
    changed = np.zeros((rows, h // Q_BLOCK), bool)
    changed[0, OUTLIER_COLUMN // Q_BLOCK] = True
    assert np.array_equal(scales_out[:, :, 0].T != scales[:, :, 0].T, changed)
    q_changed = (q_out != q).reshape(rows, h // Q_BLOCK, Q_BLOCK).any(axis=2)
    assert np.array_equal(q_changed, changed)


def _run_worker(part):
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        # bf16 rounded after every op in the interpreted kernel too, as on the
        # TPU and in _expected; XLA:CPU may otherwise keep f32 in between.
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={N_RANKS}"
        " --xla_allow_excess_precision=false",
    )
    proc = subprocess.run(
        [sys.executable, __file__, part],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads(lines[-1][len("RESULT ") :])


# Two worker processes, so that each stays well inside the timeouts: "a" runs
# the race-detector control, the 16- and 32-row cases and the op body's kernel
# case; "b" the 64-row cases, the outlier case, the op body's psum path and
# the all-reduce self-test.
@pytest.fixture(scope="module")
def on_16_devices():
    return _run_worker("a")


@pytest.fixture(scope="module")
def on_16_devices_b():
    return _run_worker("b")


def test_race_detector_is_live(on_16_devices):
    assert on_16_devices["race_control"] == {"racy": True, "clean": False}


@pytest.mark.parametrize("rows, n_valid", CASES)
def test_kernel_on_16_devices(request, rows, n_valid):
    worker = "on_16_devices_b" if rows == 64 else "on_16_devices"
    case = request.getfixturevalue(worker)["cases"][f"{rows}:{n_valid}"]
    assert case["ranks_identical"], case
    assert case["padding_rows_positive_zero"], case
    assert not case["races_found"], case
    if n_valid:
        assert case["nan"] == 0, case
        assert case["rel_l2"] <= TOLERANCE["rel_l2"], case
        assert case["cos"] >= TOLERANCE["cos"], case
        assert case["expected_rel_l2"] <= EXPECTED_REL_L2, case


def test_routed_x_outlier_on_16_devices(on_16_devices_b):
    case = on_16_devices_b["outlier"]
    assert case["ranks_identical"], case
    assert not case["races_found"], case
    assert case["nan"] == 0, case
    assert case["expected_rel_l2"] <= EXPECTED_REL_L2, case
    # With one scale per row of x, row 0's other blocks flush to zero.
    assert case["per_row_rel_l2"] >= 100 * EXPECTED_REL_L2, case


@pytest.mark.parametrize("rows, n_valid", FAST_CASES)
def test_fast_schedule_is_bitwise(on_16_devices, rows, n_valid):
    # fast=True reschedules the same arithmetic: the output bits equal
    # fast=False on the plain-TP path too.
    got = on_16_devices["fast"][f"{rows}:{n_valid}"]
    assert got["bitwise"] and not got["races_found"], got


def _route_inputs(kind, rows=16, e=256, seed=0):
    """(scores, bias) whose biased scores tie, as a bf16 router does."""
    rng = np.random.default_rng(seed)
    bias = np.zeros((e,), np.float32)
    if kind == "bf16_logits":  # sigmoid of bf16 logits, bias 0 (dummy-weight twin)
        logits = (rng.standard_normal((rows, e)) * 2.3e-3).astype(jnp.bfloat16)
        scores = np.asarray(jax.nn.sigmoid(jnp.asarray(logits, jnp.float32)))
    elif kind == "coarse":  # many-way ties at every pick
        scores = (rng.integers(0, 12, (rows, e)) / 16).astype(np.float32)
    elif kind == "boundary":  # the 8th and 9th largest tie, high column first
        scores = rng.uniform(0, 0.4, (rows, e)).astype(np.float32)
        for r in range(rows):
            cols = rng.choice(e, 10, replace=False)
            scores[r, cols[:7]] = np.linspace(0.99, 0.93, 7)
            scores[r, np.sort(cols[7:])[::-1]] = 0.9
    elif kind == "signed_zero":  # -0.0 == +0.0 is a tie
        scores = rng.choice(np.array([0.0, -0.0, -0.25], np.float32), (rows, e))
    elif kind == "nan":  # NaN scores clamp to ROUTER_NEG
        scores = rng.uniform(0, 1, (rows, e)).astype(np.float32)
        scores[3, :200] = np.nan
    else:  # "wide": picks spread over more ordinals than the key keeps
        scores = (rng.uniform(0, 1, (rows, e)) ** 40).astype(np.float32)
    return jnp.asarray(scores), jnp.asarray(bias)


@pytest.mark.parametrize(
    "kind", ["bf16_logits", "coarse", "boundary", "signed_zero", "nan"]
)
@pytest.mark.parametrize("n_valid", [16, 5])
def test_fast_route_breaks_ties_as_the_exact_route(kind, n_valid):
    # The keyed pick takes tied columns lowest first, as _route does, so tied
    # rows need no fallback and the weights (and the pick-order wsum) match.
    scores, bias = _route_inputs(kind)
    want = kernel_impl._route(scores, bias, n_valid, topk=8)
    got, flag = kernel_impl._route_fast(scores, bias, n_valid, topk=8)
    assert float(flag[0, 0]) == 0.0
    assert np.array_equal(
        np.asarray(got).view(np.uint32), np.asarray(want).view(np.uint32)
    )


def test_fast_route_flags_picks_beyond_the_key_window():
    # Picks spread over more f32 ordinals than the key keeps raise the flag,
    # so the kernel reruns _route; rows >= n_valid never raise it.
    scores, bias = _route_inputs("wide")
    _, flag = kernel_impl._route_fast(scores, bias, 16, topk=8)
    assert float(flag[0, 0]) == 1.0
    _, flag = kernel_impl._route_fast(scores, bias, 0, topk=8)
    assert float(flag[0, 0]) == 0.0


def test_op_body_runs_the_kernel_with_n_valid_from_the_padding_mask(on_16_devices):
    rows, n_valid = BODY_CASE
    case = on_16_devices["body_kernel"]
    assert case["ranks_identical"], case
    assert case["padding_rows_positive_zero"], case
    assert not case["races_found"], case
    assert case["nan"] == 0, case
    assert case["rel_l2"] <= TOLERANCE["rel_l2"], case
    assert case["cos"] >= TOLERANCE["cos"], case
    assert case["expected_rel_l2"] <= EXPECTED_REL_L2, case


def test_op_body_psums_the_usual_path_at_other_token_counts(on_16_devices_b):
    # The usual path is stubbed with ones on real rows: the psum over 16 ranks
    # gives exactly 16 there and 0 on padded rows.
    assert on_16_devices_b["body_chain_exact"]


@pytest.fixture(scope="module")
def on_16_devices_c():
    return _run_worker("c")


@pytest.mark.parametrize("rows, n_valid", PAD_CASES)
def test_op_body_pads_between_kernel_sizes_on_16_devices(
    on_16_devices_c, rows, n_valid
):
    case = on_16_devices_c["pad"][f"{rows}:{n_valid}"]
    assert case["ranks_identical"], case
    assert case["padding_rows_positive_zero"], case
    assert not case["races_found"], case
    assert case["nan"] == 0, case
    assert case["rel_l2"] <= TOLERANCE["rel_l2"], case
    assert case["cos"] >= TOLERANCE["cos"], case
    assert case["expected_rel_l2"] <= EXPECTED_REL_L2, case
    # Main's path: the same rows in the next bucket's call (more padding rows
    # after them) give the same output bits.
    assert case["bitwise_vs_next_bucket"], case


def test_op_body_keeps_the_usual_path_between_sizes_by_default(on_16_devices_c):
    assert on_16_devices_c["pad_off_chain_exact"]


def test_all_reduce_selftest_on_16_devices(on_16_devices_b):
    # 32 rows: one call per row path (full, fold, trim, zero).
    assert on_16_devices_b["selftest_ok"]


def test_chip_pair_all_gather_is_bitwise_on_16_devices(on_16_devices_b):
    # 32 rows with pair_rows 16: the trim and full paths gather by chip pairs,
    # fold stays flat; every path's output bits equal the flat all-reduce's,
    # on the self-test inputs and on random partials.
    assert on_16_devices_b["selftest_pairs"] == {
        "exact": True,
        "bitwise": True,
        "races_found": False,
    }


@pytest.fixture(scope="module")
def ep_on_16_devices():
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={N_RANKS}",
    )
    proc = subprocess.run(
        [sys.executable, __file__, "ep"],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.mark.parametrize("rows, n_valid", EP_CASES)
def test_expert_range_kernel_on_16_devices(ep_on_16_devices, rows, n_valid):
    case = ep_on_16_devices["cases"][f"{rows}:{n_valid}"]
    assert case["ranks_identical"], case
    assert case["padding_rows_positive_zero"], case
    assert not case["races_found"], case
    if n_valid:
        assert case["nan"] == 0, case
        assert case["rel_l2"] <= TOLERANCE["rel_l2"], case
        assert case["cos"] >= TOLERANCE["cos"], case


@pytest.mark.parametrize("case", [f"{r}:{n}" for r, n in EP_CASES] + ["tie"])
def test_expert_range_fast_schedule_is_bitwise(ep_on_16_devices, case):
    # fast=True (TPU_MOE_TP_DECODE_FAST) reschedules the same arithmetic: the
    # output bits equal fast=False, ties included (the keyed tie-break).
    got = ep_on_16_devices["fast"][case]
    assert got["bitwise"] and not got["races_found"], got
    if case == "tie":
        assert got["tie"], got


def test_expert_range_wrong_offset_fails_the_oracle(ep_on_16_devices):
    # Positive control: every rank reads the next group's routing columns.
    case = ep_on_16_devices["wrong_offset"]
    assert case["rel_l2"] > TOLERANCE["rel_l2"], case


def test_expert_range_op_body_psums_the_ep_path(ep_on_16_devices):
    # A token count the kernel does not admit: the EP routed path
    # (fused_moe_func use_ep, experts_start) + shared expert, psummed over
    # every rank, against the f32 reference. Then the kernel through the op
    # body at 16 rows, against the same path at 16 rows.
    # (Padded rows are not zero on this path: the shared expert runs on them,
    # as in production; only the kernel zeroes them.)
    case = ep_on_16_devices["body_chain"]
    assert case["ranks_identical"], case
    assert case["rel_l2"] <= TOLERANCE["rel_l2"], case
    assert ep_on_16_devices["ep_calls_all_use_ep"]
    case = ep_on_16_devices["body_kernel_vs_chain"]
    assert case["rel_l2_vs_chain"] <= TOLERANCE["rel_l2"], case
    assert case["rel_l2"] <= TOLERANCE["rel_l2"], case


def _run_flag_workers():
    """The flag worker once per row count, in parallel processes on
    FLAG_RANKS CPU devices each; their merged results."""
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={FLAG_RANKS}"
        " --xla_allow_excess_precision=false",
    )
    procs = [
        subprocess.Popen(
            [sys.executable, __file__, "flags", str(rows)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for rows in FLAG_ROWS
    ]
    merged = {"cases": {}, "slow": {}, "reference": {}}
    for proc in procs:
        out, err = proc.communicate(timeout=3000)
        lines = [ln for ln in out.splitlines() if ln.startswith("RESULT ")]
        assert proc.returncode == 0 and lines, out[-3000:] + err[-3000:]
        for key, value in json.loads(lines[-1][len("RESULT ") :]).items():
            merged[key].update(value)
    return merged


@pytest.fixture(scope="module")
def flags_on_4_devices():
    return _run_flag_workers()


@pytest.mark.parametrize("variant", list(FLAG_VARIANTS))
@pytest.mark.parametrize("route", FLAG_ROUTES)
@pytest.mark.parametrize("rows, n_valid", FLAG_CASES)
def test_flag_is_bitwise_against_the_base_kernel(
    flags_on_4_devices, rows, n_valid, route, variant
):
    case = flags_on_4_devices["cases"][f"{rows}:{n_valid}:{route}"]
    assert case["base"]["ranks_identical"], case
    assert case["base"]["padding_rows_positive_zero"], case
    assert not case["base"]["races_found"], case
    got = case[variant]
    assert got["bitwise"] and not got["races_found"], case


@pytest.mark.parametrize("variant", list(FLAG_VARIANTS))
@pytest.mark.parametrize("rows, n_valid, route", FLAG_SLOW_CASES)
def test_flag_is_bitwise_on_the_incumbent_schedule(
    flags_on_4_devices, rows, n_valid, route, variant
):
    got = flags_on_4_devices["slow"][f"{rows}:{n_valid}:{route}"][variant]
    assert got["bitwise"] and not got["races_found"], got


@pytest.mark.parametrize("variant", list(MXU_ORDER_VARIANTS))
@pytest.mark.parametrize("route", FLAG_ROUTES)
@pytest.mark.parametrize("rows, n_valid", FLAG_CASES)
def test_mxu_order_is_bitwise_against_the_base_kernel(
    flags_on_4_devices, rows, n_valid, route, variant
):
    case = flags_on_4_devices["cases"][f"{rows}:{n_valid}:{route}"]
    got = case[variant]
    assert got["bitwise"] and not got["races_found"], case


@pytest.mark.parametrize("variant", list(MXU_ORDER_VARIANTS))
@pytest.mark.parametrize("rows, n_valid, route", FLAG_SLOW_CASES)
def test_mxu_order_is_bitwise_on_the_incumbent_schedule(
    flags_on_4_devices, rows, n_valid, route, variant
):
    got = flags_on_4_devices["slow"][f"{rows}:{n_valid}:{route}"][variant]
    assert got["bitwise"] and not got["races_found"], got


@pytest.mark.parametrize("rows", FLAG_ROWS)
def test_base_kernel_matches_the_references_at_flag_shapes(flags_on_4_devices, rows):
    # The kernel the flags are compared against, at every flag row count:
    # against the f32 reference and against _expected (its roundings).
    case = flags_on_4_devices["reference"][str(rows)]
    assert case["nan"] == 0, case
    assert case["rel_l2"] <= TOLERANCE["rel_l2"], case
    assert case["cos"] >= TOLERANCE["cos"], case
    assert case["expected_rel_l2"] <= EXPECTED_REL_L2, case


def test_packed_fp4_admission_tpu7x_lowering_and_interpret(monkeypatch):
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.sharding import (
        AbstractDevice,
        AbstractMesh,
        Mesh,
        NamedSharding,
        use_abstract_mesh,
    )
    from jax.sharding import (
        PartitionSpec as P,
    )

    from vllm_torchtpu.layers.core.fused_moe_gmm import quantize_to_native_fp4_kmajor

    # 1. TPU7x admission + Mosaic MLIR lowering at GLM-5.2 TP16 shapes
    tpu7x_dev = AbstractDevice(device_kind="TPU7x", num_cores=1, platform="tpu")
    amesh = AbstractMesh((N_RANKS,), ("d",), abstract_device=tpu7x_dev)
    c = GLM52_TP16
    with use_abstract_mesh(amesh):
        for rows in (16, 32, 64, 96, 128, 160):
            assert kernel.can_use_moe_tp_decode(
                jax.ShapeDtypeStruct((rows, c["h"]), BF16),
                jax.ShapeDtypeStruct((rows, c["e"]), F32),
                jax.ShapeDtypeStruct((c["e"],), F32),
                jax.ShapeDtypeStruct((c["e"], c["h"] // 2, 2 * c["i"]), jnp.uint8),
                jax.ShapeDtypeStruct((c["e"], c["i"] // 2, c["h"]), jnp.uint8),
                jax.ShapeDtypeStruct((c["e"], c["h"] // Q_BLOCK, 1, 2 * c["i"]), F32),
                jax.ShapeDtypeStruct((c["e"], 1, 1, c["h"]), F32),
                jax.ShapeDtypeStruct((c["h"], 2 * c["fs"]), F8),
                jax.ShapeDtypeStruct((2 * c["fs"],), F32),
                jax.ShapeDtypeStruct((c["fs"], c["h"]), F8),
                jax.ShapeDtypeStruct((c["h"],), F32),
                topk=c["topk"],
                n_ranks=N_RANKS,
            )
        sh_d, sh_r = NamedSharding(amesh, P("d")), NamedSharding(amesh, P())
        specs = (P("d"), P("d"), P(), P(), P("d")) + (P("d"),) * 8

        def lower_body(x, s, b, nv, rk, *w):
            return kernel.moe_tp_decode(
                x,
                s,
                b,
                nv[0],
                rk.reshape(()),
                *w,
                routed_scale=ROUTED_SCALE,
                topk=c["topk"],
                n_ranks=N_RANKS,
                fast=True,
                hbm_operands=True,
            )

        fn = jax.jit(
            jax.shard_map(
                lower_body,
                mesh=amesh,
                in_specs=specs,
                out_specs=P("d"),
                check_vma=False,
            ),
            out_shardings=sh_d,
        )
        l_args = (
            jax.ShapeDtypeStruct((N_RANKS * 64, c["h"]), BF16, sharding=sh_d),
            jax.ShapeDtypeStruct((N_RANKS * 64, c["e"]), F32, sharding=sh_d),
            jax.ShapeDtypeStruct((c["e"],), F32, sharding=sh_r),
            jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh_r),
            jax.ShapeDtypeStruct((N_RANKS, 1), jnp.int32, sharding=sh_d),
            jax.ShapeDtypeStruct(
                (N_RANKS * c["e"], c["h"] // 2, 2 * c["i"]), jnp.uint8, sharding=sh_d
            ),
            jax.ShapeDtypeStruct(
                (N_RANKS * c["e"], c["i"] // 2, c["h"]), jnp.uint8, sharding=sh_d
            ),
            jax.ShapeDtypeStruct(
                (N_RANKS * c["e"], c["h"] // Q_BLOCK, 1, 2 * c["i"]),
                F32,
                sharding=sh_d,
            ),
            jax.ShapeDtypeStruct((N_RANKS * c["e"], 1, 1, c["h"]), F32, sharding=sh_d),
            jax.ShapeDtypeStruct((N_RANKS * c["h"], 2 * c["fs"]), F8, sharding=sh_d),
            jax.ShapeDtypeStruct((N_RANKS * 2 * c["fs"],), F32, sharding=sh_d),
            jax.ShapeDtypeStruct((N_RANKS * c["fs"], c["h"]), F8, sharding=sh_d),
            jax.ShapeDtypeStruct((N_RANKS * c["h"],), F32, sharding=sh_d),
        )
        mlir = fn.trace(*l_args).lower(lowering_platforms=("tpu",)).as_text()
        assert "-fp4" in mlir

    # 2. CPU Pallas interpret + race detector + bitwise schedule parity
    devices = jax.devices("cpu")
    if len(devices) < 4:
        return
    n = 4
    mesh = Mesh(np.asarray(devices[:n]), ("d",))
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    h, e, i, fs, topk, rows, n_valid = 1024, 8, 128, 128, 4, 32, 19
    keys = jax.random.split(jax.random.key(7), n + 3)
    ranks_u8, ranks_f8 = [], []
    for r in range(n):
        k13, k2, ks13, ks2 = jax.random.split(keys[r], 4)
        w13_f = jax.random.normal(k13, (e, h, 2 * i), F32) / math.sqrt(h)
        w2_f = jax.random.normal(k2, (e, i, h), F32) / math.sqrt(n * i)
        w13_u8, s13 = quantize_to_native_fp4_kmajor(w13_f, block=Q_BLOCK, pack=True)
        w13_f4, _ = quantize_to_native_fp4_kmajor(w13_f, block=Q_BLOCK, pack=False)
        w2_u8, s2 = quantize_to_native_fp4_kmajor(w2_f, block=i, pack=True)
        w2_f4, _ = quantize_to_native_fp4_kmajor(w2_f, block=i, pack=False)
        sw13, ss13 = _fp8_columns(
            jax.random.normal(ks13, (h, 2 * fs), F32) / math.sqrt(h)
        )
        sw2, ss2 = _fp8_columns(
            jax.random.normal(ks2, (fs, h), F32) / math.sqrt(n * fs)
        )
        ranks_u8.append((w13_u8, w2_u8, s13, s2, sw13, ss13, sw2, ss2))
        ranks_f8.append(
            (w13_f4.astype(F8), w2_f4.astype(F8), s13, s2, sw13, ss13, sw2, ss2)
        )

    x = jax.random.normal(keys[-3], (rows, h), BF16)
    scores = jax.nn.sigmoid(jax.random.normal(keys[-2], (rows, e), F32))
    bias = jax.random.uniform(keys[-1], (e,), F32, -0.05, 0.05)
    stacked = [jnp.concatenate(ws, axis=0) for ws in zip(*ranks_u8, strict=True)]
    specs = (P("d"), P("d"), P(), P(), P("d")) + (P("d"),) * 8
    ops = [
        jax.device_put(a, NamedSharding(mesh, s))
        for a, s in zip(
            (
                jnp.tile(x, (n, 1)),
                jnp.tile(scores, (n, 1)),
                bias,
                jnp.asarray([n_valid], jnp.int32),
                jnp.arange(n, dtype=jnp.int32).reshape(n, 1),
                *stacked,
            ),
            specs,
            strict=True,
        )
    ]

    outs = {}
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        for label, kw in [("slow", dict(fast=False)), ("fast", dict(fast=True))]:

            def run_k(x_, s_, b_, nv_, rk_, *w_, _kw=kw):
                return kernel.moe_tp_decode(
                    x_,
                    s_,
                    b_,
                    nv_[0],
                    rk_.reshape(()),
                    *w_,
                    routed_scale=ROUTED_SCALE,
                    topk=topk,
                    n_ranks=n,
                    **_kw,
                )

            jfn = jax.jit(
                jax.shard_map(
                    run_k, mesh=mesh, in_specs=specs, out_specs=P("d"), check_vma=False
                )
            )
            pltpu.reset_tpu_interpret_mode_state()
            got = np.asarray(jax.block_until_ready(jfn(*ops))).reshape(n, rows, h)
            assert not interpret_pallas_call.races.races_found
            for r in range(1, n):
                assert np.array_equal(got[0].view(np.uint16), got[r].view(np.uint16))
            assert np.all(got[0, n_valid:].view(np.uint16) == 0)
            outs[label] = got[0]

    assert np.array_equal(outs["slow"].view(np.uint16), outs["fast"].view(np.uint16))


# ---------------------------------------------------------------------------
# The 16-device worker (this file run as a script).
# ---------------------------------------------------------------------------
def _fp8_columns(w):
    """Per-output-channel FP8 of [..., K, N]: (fp8, f32 scale [..., N])."""
    f8 = jnp.float8_e4m3fn
    s = jnp.max(jnp.abs(w), axis=-2) / float(jnp.finfo(f8).max)
    s = jnp.where(s == 0, 1.0, s)
    return (w / s[..., None, :]).astype(f8), s


def _rank_weights(key, c):
    h, e, i, fs = c["h"], c["e"], c["i"], c["fs"]
    k13, k2, ks13, ks2 = jax.random.split(key, 4)
    f32 = jnp.float32
    w13, s13 = _fp8_columns(jax.random.normal(k13, (e, h, 2 * i), f32) / math.sqrt(h))
    w2, s2 = _fp8_columns(jax.random.normal(k2, (e, i, h), f32) / math.sqrt(16 * i))
    sw13, ss13 = _fp8_columns(jax.random.normal(ks13, (h, 2 * fs), f32) / math.sqrt(h))
    sw2, ss2 = _fp8_columns(jax.random.normal(ks2, (fs, h), f32) / math.sqrt(16 * fs))
    return (
        w13,
        w2,
        s13.reshape(e, 1, 1, 2 * i),
        s2.reshape(e, 1, 1, h),
        sw13,
        ss13,
        sw2,
        ss2,
    )


def _reference(x, scores, bias, n_valid, ranks, c, starts=None):
    """f32 sum over ranks of shared + scale * routed, dequantized weights.
    `starts[r]`: rank r's first global expert (expert range), else 0."""
    f32 = jnp.float32
    x = x.astype(f32)
    _, ids = jax.lax.top_k(scores + bias, c["topk"])
    w = jnp.take_along_axis(scores, ids, axis=-1)
    w = w / jnp.sum(w, axis=-1, keepdims=True)
    coef = jnp.sum(jax.nn.one_hot(ids, c["e"], dtype=f32) * w[..., None], axis=1)
    out = jnp.zeros(x.shape, f32)
    for r, (w13, w2, s13, s2, sw13, ss13, sw2, ss2) in enumerate(ranks):
        e0 = 0 if starts is None else starts[r]
        gu = jnp.einsum("nh,ehk->enk", x, w13.astype(f32) * s13[:, 0])
        act = jax.nn.silu(gu[..., : c["i"]]) * gu[..., c["i"] :]
        y = jnp.einsum("eni,eih->enh", act, w2.astype(f32) * s2[:, 0])
        routed = jnp.einsum("ne,enh->nh", coef[:, e0 : e0 + w13.shape[0]], y)
        sgu = x @ (sw13.astype(f32) * ss13)
        sact = jax.nn.silu(sgu[:, : c["fs"]]) * sgu[:, c["fs"] :]
        out = out + sact @ (sw2.astype(f32) * ss2) + ROUTED_SCALE * routed
    return np.asarray(out[:n_valid])


def _gmm_v2_quantize(x, width=Q_BLOCK):
    """gmm_v2's LHS quantization (its quantized matmul path): per row per
    `width` columns a bf16 scale, amax / FP8 max, and its inverse (0 for an
    all-zero block); x * inverse in bf16, no clip. [(FP8 block, scales)]."""
    blocks = []
    for k in range(0, x.shape[1], width):
        block = x[:, k : k + width]
        scale = jnp.max(jnp.abs(block), axis=1, keepdims=True) / FP8_MAX
        inv = jnp.where(scale == 0, 0, 1 / scale)
        blocks.append(((block * inv).astype(F8), scale))
    return blocks


def _expected(x, scores, bias, n_valid, ranks, c, *, x_block=Q_BLOCK):
    """The kernel's arithmetic in plain JAX ops run one at a time (so bf16 is
    rounded after every op), each part as the path it replaces computes it:
    routing as select_experts (top-k of scores + bias; the picked unbiased
    scores over their pick-order sum, in bf16); the routed gate_up as gmm_v2
    (x quantized per row per x_block columns; per block a partial product
    rounded to bf16, times the block's scales, then the weight scales in
    bf16, summed in bf16; SiLU(gate) * up in bf16); the second matmul with
    the intermediate times the route weight quantized to FP8 per row; the
    shared expert as xla_quantized_matmul twice around SiluAndMul; shared +
    scale * routed in bf16; the f32 sum of the ranks' bf16 partials in rank
    order, in bf16, as all_reduce. x_block=h is the per-row control."""
    i, fs = c["i"], c["fs"]
    _, ids = jax.lax.top_k(scores + bias, c["topk"])
    picked = jnp.take_along_axis(scores, ids, axis=-1)
    wsum = picked[:, :1]
    for j in range(1, c["topk"]):
        wsum = wsum + picked[:, j : j + 1]
    # select_experts' clamp(sum, min=1e-20).
    w = (picked / jnp.maximum(wsum, 1e-20)).astype(BF16).astype(F32)
    coef = jnp.sum(jax.nn.one_hot(ids, c["e"], dtype=F32) * w[..., None], axis=1)
    blocks = _gmm_v2_quantize(x, x_block)
    total = None
    for w13, w2, s13, s2, sw13, ss13, sw2, ss2 in ranks:
        routed = jnp.zeros(x.shape, F32)
        for e in range(c["e"]):
            acc = jnp.zeros((x.shape[0], 2 * i), BF16)
            for b, (q, scale) in enumerate(blocks):
                rows = slice(b * x_block, (b + 1) * x_block)
                part = jnp.matmul(q, w13[e, rows], preferred_element_type=F32)
                acc = acc + part.astype(BF16) * scale * s13[e, 0].astype(BF16)
            act = jax.nn.silu(acc[:, :i]) * acc[:, i:]
            coeff = coef[:, e : e + 1]
            mid = jnp.where(coeff != 0, act.astype(F32) * coeff, 0.0)
            ms = jnp.max(jnp.abs(mid), axis=1, keepdims=True) / FP8_MAX
            mq = (mid * jnp.where(ms == 0, 0.0, 1.0 / ms)).astype(F8)
            for n in range(0, x.shape[1], 512):
                cols = slice(n, n + 512)
                y = jnp.matmul(mq, w2[e][:, cols], preferred_element_type=F32)
                routed = routed.at[:, cols].add(y * s2[e, 0, :, cols] * ms)
        gate_up = xla_quantized_matmul(x, sw13, ss13)
        act = jax.nn.silu(gate_up[:, :fs].astype(F32)).astype(BF16)
        shared = xla_quantized_matmul(act * gate_up[:, fs:], sw2, ss2)
        partial = (shared + routed.astype(BF16) * ROUTED_SCALE).astype(F32)
        total = partial if total is None else total + partial
    return np.asarray(total.astype(BF16)[:n_valid]).astype(np.float32)


def _interpret(fn, *args):
    """fn(*args) with fresh interpreter state; (out, whether races were found)."""
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call

    pltpu.reset_tpu_interpret_mode_state()
    with contextlib.redirect_stdout(io.StringIO()):
        out = np.asarray(jax.block_until_ready(fn(*args)))
    return out, bool(interpret_pallas_call.races.races_found)


def _selftest_results(mesh, rank_ids, h, key):
    """The all-reduce self-test at 32 rows on the 16 devices: (whether every
    row path gives the exact sums, and the chip-pair all-gather against the
    flat one: exact sums, output bits on the self-test inputs and on random
    partials, races)."""
    from jax.sharding import PartitionSpec as P

    def run_selftest(spec):
        call = all_reduce.standalone(spec)

        def selftest(x, rank, n_valid):
            return call(jnp.stack([n_valid.reshape(()), rank.reshape(())]), x)

        return jax.jit(
            jax.shard_map(
                selftest,
                mesh=mesh,
                in_specs=(P("d"), P("d"), P()),
                out_specs=P("d"),
                check_vma=False,
            )
        )

    spec = all_reduce.make_spec(N_RANKS, 32, h)
    pairs = all_reduce.make_spec(N_RANKS, 32, h, 16)
    flat_run, pairs_run = run_selftest(spec), run_selftest(pairs)
    partials = all_reduce.selftest_inputs(spec)
    noise = jax.random.normal(key, partials.shape).astype(jnp.bfloat16)
    ok = True
    paired = dict(exact=True, bitwise=True, races_found=False)
    for n_valid in all_reduce.selftest_row_counts(spec):
        for x in (jnp.asarray(partials, jnp.bfloat16), noise):
            operands = (
                x.reshape(N_RANKS * 32, -1),
                rank_ids,
                jnp.asarray([n_valid], jnp.int32),
            )
            out, races = _interpret(flat_run, *operands)
            got, pair_races = _interpret(pairs_run, *operands)
            out, got = out.reshape(N_RANKS, 32, -1), got.reshape(N_RANKS, 32, -1)
            paired["bitwise"] &= bool(
                np.array_equal(out.view(np.uint16), got.view(np.uint16))
            )
            paired["races_found"] |= pair_races
            if x is noise:
                continue
            ok &= not races and all(
                all_reduce.selftest_ok(spec, partials, out[r], n_valid)
                for r in range(N_RANKS)
            )
            paired["exact"] &= all(
                all_reduce.selftest_ok(pairs, partials, got[r], n_valid)
                for r in range(N_RANKS)
            )
    return bool(ok), paired


def _race_control():
    """The detector on a kernel that reads a DMA target before its wait."""
    from jax.experimental import pallas as pl

    def make(read_early):
        def body(x_hbm, o_ref, buf, sem):
            copy = pltpu.make_async_copy(x_hbm, buf, sem)
            copy.start()
            if read_early:
                o_ref[...] = buf[...]
            copy.wait()
            if not read_early:
                o_ref[...] = buf[...]

        return pl.pallas_call(
            body,
            out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=[
                pltpu.VMEM((8, 128), jnp.float32),
                pltpu.SemaphoreType.DMA(()),
            ],
        )

    x = jnp.ones((8, 128), jnp.float32)
    return {
        "racy": _interpret(make(True), x)[1],
        "clean": _interpret(make(False), x)[1],
    }


def _worker(part):
    from jax._src.pallas.mosaic import tpu_info
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    pltpu.get_tpu_info = _tpu7x
    tpu_info.get_tpu_info = _tpu7x
    c = SMALL
    devices = sorted(jax.devices("cpu"), key=lambda d: d.id)
    assert len(devices) == N_RANKS, devices
    mesh = Mesh(np.asarray(devices), ("d",))
    keys = jax.random.split(jax.random.key(0), N_RANKS + 3)
    ranks = [_rank_weights(keys[r], c) for r in range(N_RANKS)]
    stacked = [jnp.concatenate(ws, axis=0) for ws in zip(*ranks, strict=True)]
    gate = jax.random.normal(keys[-1], (c["e"], c["h"])) / math.sqrt(c["h"])
    bias = jax.random.uniform(keys[-2], (c["e"],), jnp.float32, -0.05, 0.05)
    rank_ids = jnp.arange(N_RANKS, dtype=jnp.int32).reshape(N_RANKS, 1)
    specs = (P("d"), P("d"), P(), P(), P("d")) + (P("d"),) * 8

    def body(x, scores, b, n_valid, rank, *weights, fast=False):
        return kernel.moe_tp_decode(
            x,
            scores,
            b,
            n_valid[0],
            rank.reshape(()),
            *weights,
            routed_scale=ROUTED_SCALE,
            topk=c["topk"],
            n_ranks=N_RANKS,
            fast=fast,
        )

    run = jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=specs, out_specs=P("d"), check_vma=False
        )
    )
    run_fast = jax.jit(
        jax.shard_map(
            lambda *a: body(*a, fast=True),
            mesh=mesh,
            in_specs=specs,
            out_specs=P("d"),
            check_vma=False,
        )
    )

    def inputs(rows):
        x = jax.random.normal(keys[-3], (rows, c["h"])).astype(jnp.bfloat16)
        return x, jax.nn.sigmoid(x.astype(jnp.float32) @ gate.T)

    def rel_l2(got, want):
        got, want = got.astype(np.float64), want.astype(np.float64)
        return float(np.linalg.norm(got - want) / np.linalg.norm(want))

    cache = {}

    def references(key, x, scores, rows, weights):
        # Every row of these inputs: a valid row's result is independent of
        # n_valid, so cases with the same inputs share them.
        if key not in cache:
            cache[key] = (
                _reference(x, scores, bias, rows, weights, c),
                _expected(x, scores, bias, rows, weights, c),
            )
        return cache[key]

    def checks(out, x, scores, rows, n_valid, races, start, key, weights=ranks):
        out = out.reshape(N_RANKS, rows, c["h"]).astype(np.float32)
        bits = out.view(np.uint32)
        pad = out[:, n_valid:]
        case = dict(
            seconds=round(time.monotonic() - start, 1),
            ranks_identical=bool((bits == bits[0]).all()),
            padding_rows_positive_zero=bool(np.all((pad == 0) & ~np.signbit(pad))),
            races_found=races,
            nan=int(np.isnan(out).sum()),
        )
        if n_valid:
            got = out[0, :n_valid]
            want, exp = references(key, x, scores, rows, weights)
            want, exp = want[:n_valid].astype(np.float64), exp[:n_valid]
            case.update(
                rel_l2=rel_l2(got, want),
                cos=float(
                    np.vdot(got, want) / (np.linalg.norm(got) * np.linalg.norm(want))
                ),
                max_abs=float(np.max(np.abs(got - want))),
                expected_rel_l2=rel_l2(got, exp),
                expected_max_abs=float(np.max(np.abs(got - exp))),
                expected_equal=float(np.mean(got == exp)),
            )
        return case

    def put(operands, in_specs):
        return [
            jax.device_put(a, NamedSharding(mesh, s))
            for a, s in zip(operands, in_specs, strict=True)
        ]

    # The adapter's op body: the operands moe_tp_decode_forward passes, with a
    # padding mask longer than the token count, as the runner's is.
    from vllm_torchtpu.layers.adapter import moe_tp_decode as adapter

    statics = adapter._OpStatics(
        topk=c["topk"],
        routed_scale=ROUTED_SCALE,
        activation="silu",
        use_sparse_core=False,
        onehot_threshold=0,
    )
    body_specs = (P("d"), P("d"), P(), P()) + (P("d"),) * 10
    run_body = jax.jit(
        jax.shard_map(
            adapter._op_body(statics, N_RANKS, "d"),
            mesh=mesh,
            in_specs=body_specs,
            out_specs=P("d"),
            check_vma=False,
        )
    )

    def body_operands(x, scores, n_valid):
        pad_mask = jnp.arange(CHAIN_ROWS) >= n_valid
        return put(
            (
                jnp.tile(x, (N_RANKS, 1)),
                jnp.tile(scores, (N_RANKS, 1)),
                bias,
                pad_mask,
                *stacked,
                rank_ids,
                jnp.zeros((N_RANKS, 1), jnp.int32),  # experts_start: plain TP
            ),
            body_specs,
        )

    result = {"cases": {}, "fast": {}}
    if part == "c":
        run_body_pad = jax.jit(
            jax.shard_map(
                adapter._op_body(
                    dataclasses.replace(statics, pad_rows=True), N_RANKS, "d"
                ),
                mesh=mesh,
                in_specs=body_specs,
                out_specs=P("d"),
                check_vma=False,
            )
        )
        result["pad"] = {}
        for rows, n_valid in PAD_CASES:
            bucket = adapter._kernel_rows(rows, True)
            x, scores = inputs(rows)
            start = time.monotonic()
            out, races = _interpret(run_body_pad, *body_operands(x, scores, n_valid))
            case = checks(out, x, scores, rows, n_valid, races, start, f"pad{rows}")
            more_x, more_scores = inputs(bucket)
            x_next = jnp.concatenate([x, more_x[rows:]])
            scores_next = jnp.concatenate([scores, more_scores[rows:]])
            main, _ = _interpret(run_body, *body_operands(x_next, scores_next, n_valid))
            mine = np.asarray(out).reshape(N_RANKS, rows, c["h"])
            main = np.asarray(main).reshape(N_RANKS, bucket, c["h"])[:, :rows]
            case["bitwise_vs_next_bucket"] = bool(
                np.array_equal(mine.view(np.uint16), main.view(np.uint16))
            )
            result["pad"][f"{rows}:{n_valid}"] = case

        def ones_on_real_rows(x, scores, bias, is_pad, *weights_and_statics):
            return jnp.where(is_pad[:, None], 0.0, 1.0).astype(x.dtype) * jnp.ones_like(
                x
            )

        adapter._tp_chain = ones_on_real_rows
        rows, n_valid = PAD_CASES[-1]
        x, scores = inputs(rows)
        out = np.asarray(
            jax.block_until_ready(run_body(*body_operands(x, scores, n_valid)))
        ).astype(np.float32)
        want = np.zeros((rows, c["h"]), np.float32)
        want[:n_valid] = N_RANKS
        result["pad_off_chain_exact"] = bool(
            np.array_equal(
                out.reshape(N_RANKS, rows, c["h"]),
                np.broadcast_to(want, (N_RANKS, rows, c["h"])),
            )
        )
        print("RESULT " + json.dumps(result))
        return
    if part == "a":
        result["race_control"] = _race_control()
    for rows, n_valid in CASES:
        if (rows == 64) != (part == "b"):
            continue
        x, scores = inputs(rows)
        operands = (
            jnp.tile(x, (N_RANKS, 1)),
            jnp.tile(scores, (N_RANKS, 1)),
            bias,
            jnp.asarray([n_valid], jnp.int32),
            rank_ids,
            *stacked,
        )
        start = time.monotonic()
        out, races = _interpret(run, *put(operands, specs))
        result["cases"][f"{rows}:{n_valid}"] = checks(
            out, x, scores, rows, n_valid, races, start, rows
        )
        if (rows, n_valid) in FAST_CASES:
            fast, fast_races = _interpret(run_fast, *put(operands, specs))
            result["fast"][f"{rows}:{n_valid}"] = dict(
                bitwise=bool(np.array_equal(fast.view(np.uint32), out.view(np.uint32))),
                races_found=fast_races,
            )

    if part == "a":
        rows, n_valid = BODY_CASE
        x, scores = inputs(rows)
        start = time.monotonic()
        out, races = _interpret(run_body, *body_operands(x, scores, n_valid))
        result["body_kernel"] = checks(
            out, x, scores, rows, n_valid, races, start, rows
        )
        print("RESULT " + json.dumps(result))
        return

    # The routed x per 512-column block: an outlier in row 0, on a column no
    # weight reads, so it moves nothing but quantization scales.
    rows, n_valid = OUTLIER_CASE
    x, scores = inputs(rows)
    x = x.at[0, OUTLIER_COLUMN].set(OUTLIER)
    zeroed = [
        (w13.at[:, OUTLIER_COLUMN].set(0), w2, s13, s2)
        + (sw13.at[OUTLIER_COLUMN].set(0), ss13, sw2, ss2)
        for w13, w2, s13, s2, sw13, ss13, sw2, ss2 in ranks
    ]
    operands = (
        jnp.tile(x, (N_RANKS, 1)),
        jnp.tile(scores, (N_RANKS, 1)),
        bias,
        jnp.asarray([n_valid], jnp.int32),
        rank_ids,
        *[jnp.concatenate(ws, axis=0) for ws in zip(*zeroed, strict=True)],
    )
    start = time.monotonic()
    out, races = _interpret(run, *put(operands, specs))
    case = checks(out, x, scores, rows, n_valid, races, start, "outlier", zeroed)
    per_row = _expected(x, scores, bias, n_valid, zeroed, c, x_block=c["h"])
    got = out.reshape(N_RANKS, rows, c["h"])[0, :n_valid].astype(np.float32)
    case["per_row_rel_l2"] = rel_l2(got, per_row)
    result["outlier"] = case

    def ones_on_real_rows(x, scores, bias, is_pad, *weights_and_statics):
        return jnp.where(is_pad[:, None], 0.0, 1.0).astype(x.dtype) * jnp.ones_like(x)

    adapter._tp_chain = ones_on_real_rows
    n_valid = CHAIN_ROWS - 5
    x, scores = inputs(CHAIN_ROWS)
    # No Pallas call at this token count, so no interpreter state to reset.
    out = np.asarray(
        jax.block_until_ready(run_body(*body_operands(x, scores, n_valid)))
    )
    out = out.reshape(N_RANKS, CHAIN_ROWS, c["h"]).astype(np.float32)
    want = np.zeros((CHAIN_ROWS, c["h"]), np.float32)
    want[:n_valid] = N_RANKS
    result["body_chain_exact"] = bool(
        np.array_equal(out, np.broadcast_to(want, out.shape))
    )
    result["selftest_ok"], result["selftest_pairs"] = _selftest_results(
        mesh, rank_ids, c["h"], keys[-3]
    )
    print("RESULT " + json.dumps(result))


def ep_layout(c, n_ranks):
    """(local experts, per-rank first global expert): EP groups of
    n_ranks // ep consecutive ranks, TP inside a group (moe_hierarchical)."""
    ep = c["ep"]
    local = c["e"] // ep
    tp = n_ranks // ep
    return local, [(r // tp) * local for r in range(n_ranks)]


def _ep_worker():
    """Expert range on 16 CPU devices: EP 4 x TP 4 weights (SMALL_EP)."""
    try:  # newer jax keeps a second copy outside pallas
        from jax._src import tpu_info as jax_tpu_info
    except ImportError:
        jax_tpu_info = None
    from jax._src.pallas.mosaic import tpu_info
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.layers.adapter import moe_tp_decode as adapter

    pltpu.get_tpu_info = _tpu7x
    tpu_info.get_tpu_info = _tpu7x
    # The EP path's grouped matmul pipeline asks jax's own copy.
    if jax_tpu_info is not None:
        jax_tpu_info.get_tpu_info = _tpu7x
    c = SMALL_EP
    devices = sorted(jax.devices("cpu"), key=lambda d: d.id)
    mesh = Mesh(np.asarray(devices), ("d",))
    local, starts = ep_layout(c, N_RANKS)
    keys = jax.random.split(jax.random.key(1), N_RANKS + 3)
    ranks = [_rank_weights(keys[r], dict(c, e=local)) for r in range(N_RANKS)]
    stacked = [jnp.concatenate(ws, axis=0) for ws in zip(*ranks, strict=True)]
    gate = jax.random.normal(keys[-1], (c["e"], c["h"])) / math.sqrt(c["h"])
    bias = jax.random.uniform(keys[-2], (c["e"],), jnp.float32, -0.05, 0.05)
    rank_ids = jnp.arange(N_RANKS, dtype=jnp.int32).reshape(N_RANKS, 1)
    e0s = jnp.asarray(starts, jnp.int32).reshape(N_RANKS, 1)
    wrong = jnp.asarray([(s + local) % c["e"] for s in starts], jnp.int32).reshape(
        N_RANKS, 1
    )
    specs = (P("d"), P("d"), P(), P(), P("d")) + (P("d"),) * 9

    def body(x, scores, b, n_valid, rank, *weights_e0, fast=False):
        *weights, e0 = weights_e0
        return kernel.moe_tp_decode(
            x,
            scores,
            b,
            n_valid[0],
            rank.reshape(()),
            *weights,
            e0.reshape(()),
            routed_scale=ROUTED_SCALE,
            topk=c["topk"],
            n_ranks=N_RANKS,
            fast=fast,
        )

    run = jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=specs, out_specs=P("d"), check_vma=False
        )
    )
    run_fast = jax.jit(
        jax.shard_map(
            lambda *a: body(*a, fast=True),
            mesh=mesh,
            in_specs=specs,
            out_specs=P("d"),
            check_vma=False,
        )
    )

    def put(operands, in_specs):
        return [
            jax.device_put(a, NamedSharding(mesh, s))
            for a, s in zip(operands, in_specs, strict=True)
        ]

    def inputs(rows):
        x = jax.random.normal(keys[-3], (rows, c["h"])).astype(jnp.bfloat16)
        return x, jax.nn.sigmoid(x.astype(jnp.float32) @ gate.T)

    def summary(out, x, scores, rows, n_valid, races=False):
        out = out.reshape(N_RANKS, rows, c["h"]).astype(np.float32)
        bits = out.view(np.uint32)
        pad = out[:, n_valid:]
        case = dict(
            ranks_identical=bool((bits == bits[0]).all()),
            padding_rows_positive_zero=bool(np.all((pad == 0) & ~np.signbit(pad))),
            races_found=races,
            nan=int(np.isnan(out).sum()),
        )
        if n_valid:
            got = out[0, :n_valid].astype(np.float64)
            want = _reference(x, scores, bias, n_valid, ranks, c, starts)
            want = want.astype(np.float64)
            case.update(
                rel_l2=float(np.linalg.norm(got - want) / np.linalg.norm(want)),
                cos=float(
                    np.vdot(got, want) / (np.linalg.norm(got) * np.linalg.norm(want))
                ),
            )
        return case, out

    result = {"cases": {}, "fast": {}}
    for rows, n_valid in EP_CASES:
        x, scores = inputs(rows)
        ops = (
            jnp.tile(x, (N_RANKS, 1)),
            jnp.tile(scores, (N_RANKS, 1)),
            bias,
            jnp.asarray([n_valid], jnp.int32),
            rank_ids,
            *stacked,
            e0s,
        )
        out, races = _interpret(run, *put(ops, specs))
        result["cases"][f"{rows}:{n_valid}"] = summary(
            out, x, scores, rows, n_valid, races
        )[0]
        fast, fast_races = _interpret(run_fast, *put(ops, specs))
        result["fast"][f"{rows}:{n_valid}"] = dict(
            bitwise=bool(np.array_equal(fast.view(np.uint32), out.view(np.uint32))),
            races_found=fast_races,
        )
        if (rows, n_valid) == (16, 16):
            bad, _ = _interpret(run, *put((*ops[:-1], wrong), specs))
            result["wrong_offset"] = summary(bad, x, scores, rows, n_valid)[0]

    # The fast schedule's exact fallback: two columns of row 0 tie on their
    # biased score inside the top-k, so the fast pick takes both at once and
    # the kernel must rerun the exact routing.
    x, scores = inputs(16)
    tied = np.asarray(scores).copy()
    b_np = np.asarray(bias)
    tied[0, 1] = 0.99
    tied[0, 9] = np.float32(np.float32(0.99) + b_np[1]) - b_np[9]
    ops = (
        jnp.tile(x, (N_RANKS, 1)),
        jnp.tile(jnp.asarray(tied), (N_RANKS, 1)),
        bias,
        jnp.asarray([16], jnp.int32),
        rank_ids,
        *stacked,
        e0s,
    )
    out, _ = _interpret(run, *put(ops, specs))
    fast, fast_races = _interpret(run_fast, *put(ops, specs))
    result["fast"]["tie"] = dict(
        tie=bool(tied[0, 1] + b_np[1] == tied[0, 9] + b_np[9]),
        bitwise=bool(np.array_equal(fast.view(np.uint32), out.view(np.uint32))),
        races_found=fast_races,
    )

    # The op body: kernel at 16 rows, the EP routed path elsewhere. The EP
    # path's grouped matmuls do not run in interpret mode (the TPU check runs
    # them for real), so fused_moe_func is a dense stand-in with its EP
    # contract: global ids minus experts_start, non-local picks dropped.
    ep_calls = []

    def dense_fused_moe(x, w1, w2, s1, s2, b1, b2, w, ids, experts_start, **kw):
        ep_calls.append((kw["use_ep"], experts_start is not None))
        f32 = jnp.float32
        n_local, _, two_i = w1.shape
        local_ids = ids - experts_start
        keep = (local_ids >= 0) & (local_ids < n_local)
        coef = jnp.sum(
            jax.nn.one_hot(jnp.where(keep, local_ids, n_local), n_local, dtype=f32)
            * w.astype(f32)[..., None],
            axis=1,
        )
        gu = jnp.einsum("nh,ehk->enk", x.astype(f32), w1.astype(f32) * s1[:, 0])
        act = jax.nn.silu(gu[..., : two_i // 2]) * gu[..., two_i // 2 :]
        y = jnp.einsum("eni,eih->enh", act, w2.astype(f32) * s2[:, 0])
        return jnp.einsum("ne,enh->nh", coef, y).astype(x.dtype)

    adapter.fused_moe_func = dense_fused_moe
    statics = adapter._OpStatics(
        topk=c["topk"],
        routed_scale=ROUTED_SCALE,
        activation="silu",
        use_sparse_core=False,
        onehot_threshold=0,
        use_ep=True,
        router_bias=False,
    )
    body_specs = (P("d"), P("d"), P(), P()) + (P("d"),) * 10

    def run_body(rows, n_valid, chain_only=False):
        st = statics
        fn = adapter._op_body(st, N_RANKS, "d")
        if chain_only:
            # The psum path at a kernel row count: the EP x TP reference.
            def fn(x, scores, b, pad_mask, *rest):  # noqa: F811
                *weights, _rank, e0 = rest
                is_pad = pad_mask[: x.shape[0]]
                partial = adapter._tp_chain(
                    x, scores, b, is_pad, *weights, st, e0.reshape(())
                )
                return jax.lax.psum(partial, "d")

        x, scores = inputs(rows)
        pad_mask = jnp.arange(CHAIN_ROWS) >= n_valid
        ops = put(
            (
                jnp.tile(x, (N_RANKS, 1)),
                jnp.tile(scores, (N_RANKS, 1)),
                bias,
                pad_mask,
                *stacked,
                rank_ids,
                e0s,
            ),
            body_specs,
        )
        sharded = jax.jit(
            jax.shard_map(
                fn, mesh=mesh, in_specs=body_specs, out_specs=P("d"), check_vma=False
            )
        )
        out, _ = _interpret(sharded, *ops)
        return summary(out, x, scores, rows, n_valid)

    result["body_chain"] = run_body(CHAIN_ROWS, CHAIN_ROWS - 5)[0]
    case, got = run_body(16, 11)
    _, ref = run_body(16, 11, chain_only=True)
    a, b = got[0, :11].astype(np.float64), ref[0, :11].astype(np.float64)
    case["rel_l2_vs_chain"] = float(np.linalg.norm(a - b) / np.linalg.norm(b))
    case["max_abs_vs_chain"] = float(np.max(np.abs(a - b)))
    result["body_kernel_vs_chain"] = case
    result["ep_calls_all_use_ep"] = bool(ep_calls) and all(a and b for a, b in ep_calls)
    print("RESULT " + json.dumps(result))


def _flag_route(route, x, gate, rows, c, seed=0):
    """(scores, bias) for the flag checks. random: sigmoid of x @ gate with
    a small random bias. Otherwise every row's top-k is set by hand (distinct
    values, no ties): one_expert, every row picks expert 0 (the rest at
    random), so expert 0 has rows in every 8-row group; clustered, every row
    of 8-row group g picks the same k experts (k g + j) % e, so an expert
    has rows in few groups; spread, row r picks (k r + j) % e, so with
    e = 8 k every expert has exactly one row in every group."""
    e, k = c["e"], c["topk"]
    rng = np.random.default_rng(seed)
    if route == "random":
        bias = rng.uniform(-0.05, 0.05, (e,)).astype(np.float32)
        return jax.nn.sigmoid(x.astype(jnp.float32) @ gate.T), jnp.asarray(bias)
    scores = rng.uniform(0.0, 0.5, (rows, e)).astype(np.float32)
    top = (0.9 + 0.01 * np.arange(k)).astype(np.float32)
    for r in range(rows):
        if route == "one_expert":
            cols = [0, *rng.choice(np.arange(1, e), k - 1, replace=False)]
        elif route == "clustered":
            cols = [(k * (r // 8) + j) % e for j in range(k)]
        else:
            cols = [(k * r + j) % e for j in range(k)]
        scores[r, cols] = top
    return jnp.asarray(scores), jnp.zeros((e,), jnp.float32)


def _flags_worker(rows):
    """ALL_FLAG_VARIANTS against the base kernel at one row count, on
    FLAG_RANKS CPU devices: every (n_valid, route) of FLAG_CASES x
    FLAG_ROUTES on the fast schedule, FLAG_SLOW_CASES on the incumbent one,
    and the base kernel against the references."""
    from jax._src.pallas.mosaic import tpu_info
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    pltpu.get_tpu_info = _tpu7x
    tpu_info.get_tpu_info = _tpu7x
    c, n = FLAGS, FLAG_RANKS
    devices = sorted(jax.devices("cpu"), key=lambda d: d.id)
    assert len(devices) == n, devices
    mesh = Mesh(np.asarray(devices), ("d",))
    keys = jax.random.split(jax.random.key(3), n + 3)
    ranks = [_rank_weights(keys[r], c) for r in range(n)]
    stacked = [jnp.concatenate(ws, axis=0) for ws in zip(*ranks, strict=True)]
    gate = jax.random.normal(keys[-1], (c["e"], c["h"])) / math.sqrt(c["h"])
    rank_ids = jnp.arange(n, dtype=jnp.int32).reshape(n, 1)
    specs = (P("d"), P("d"), P(), P(), P("d")) + (P("d"),) * 8

    def build(fast, **flag):
        def body(x, scores, b, n_valid, rank, *weights):
            return kernel.moe_tp_decode(
                x,
                scores,
                b,
                n_valid[0],
                rank.reshape(()),
                *weights,
                routed_scale=ROUTED_SCALE,
                topk=c["topk"],
                n_ranks=n,
                fast=fast,
                **flag,
            )

        return jax.jit(
            jax.shard_map(
                body, mesh=mesh, in_specs=specs, out_specs=P("d"), check_vma=False
            )
        )

    runs = {
        fast: {
            "base": build(fast),
            **{v: build(fast, **f) for v, f in ALL_FLAG_VARIANTS.items()},
        }
        for fast in (True, False)
    }
    x = jax.random.normal(keys[-3], (rows, c["h"])).astype(jnp.bfloat16)

    def operands(route, n_valid):
        scores, bias = _flag_route(route, x, gate, rows, c)
        ops = (
            jnp.tile(x, (n, 1)),
            jnp.tile(scores, (n, 1)),
            bias,
            jnp.asarray([n_valid], jnp.int32),
            rank_ids,
            *stacked,
        )
        return (
            scores,
            bias,
            [
                jax.device_put(a, NamedSharding(mesh, s))
                for a, s in zip(ops, specs, strict=True)
            ],
        )

    def compare(fast, route, n_valid):
        _, _, ops = operands(route, n_valid)
        base, races = _interpret(runs[fast]["base"], *ops)
        out = base.reshape(n, rows, c["h"]).astype(np.float32)
        bits = out.view(np.uint32)
        pad = out[:, min(n_valid, rows) :]
        case = {
            "base": dict(
                ranks_identical=bool((bits == bits[0]).all()),
                padding_rows_positive_zero=bool(np.all((pad == 0) & ~np.signbit(pad))),
                races_found=races,
            )
        }
        for variant in ALL_FLAG_VARIANTS:
            got, got_races = _interpret(runs[fast][variant], *ops)
            case[variant] = dict(
                bitwise=bool(np.array_equal(got.view(np.uint16), base.view(np.uint16))),
                races_found=got_races,
            )
        return case, base

    result = {"cases": {}, "slow": {}, "reference": {}}
    for case_rows, n_valid in FLAG_CASES:
        if case_rows != rows:
            continue
        for route in FLAG_ROUTES:
            case, base = compare(True, route, n_valid)
            result["cases"][f"{rows}:{n_valid}:{route}"] = case
            if (route, n_valid) == ("random", rows):
                scores, bias, _ = operands(route, n_valid)
                got = base.reshape(n, rows, c["h"])[0].astype(np.float64)
                want = _reference(x, scores, bias, rows, ranks, c).astype(np.float64)
                exp = _expected(x, scores, bias, rows, ranks, c).astype(np.float64)
                result["reference"][str(rows)] = dict(
                    nan=int(np.isnan(got).sum()),
                    rel_l2=float(np.linalg.norm(got - want) / np.linalg.norm(want)),
                    cos=float(
                        np.vdot(got, want)
                        / (np.linalg.norm(got) * np.linalg.norm(want))
                    ),
                    expected_rel_l2=float(
                        np.linalg.norm(got - exp) / np.linalg.norm(exp)
                    ),
                )
    for case_rows, n_valid, route in FLAG_SLOW_CASES:
        if case_rows == rows:
            result["slow"][f"{rows}:{n_valid}:{route}"] = compare(
                False, route, n_valid
            )[0]
    print("RESULT " + json.dumps(result))


def test_row_gathered_interpret_matches_fast_schedule():
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        TPU_MOE_TP_DECODE_VMEM_FRACTION="1.0",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count=4"
        " --xla_allow_excess_precision=false",
    )
    proc = subprocess.run(
        [sys.executable, __file__, "rg"],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    res = json.loads(lines[-1][len("RESULT ") :])
    for name, case in res.items():
        assert case["ranks_identical"], (name, case)
        assert case["padding_rows_positive_zero"], (name, case)
        assert not case["races_found"], (name, case)
        if name.startswith("m32"):
            assert case["bitwise"], (name, case)
        else:
            assert case["rel_l2"] <= 1e-4, (name, case)


def _rg_worker():
    from jax.experimental.pallas import tpu as tpu_info
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.kernels.experimental.moe_tp_decode import kernel_rg

    pltpu.get_tpu_info = _tpu7x
    tpu_info.get_tpu_info = _tpu7x
    n = 4
    devices = sorted(jax.devices("cpu"), key=lambda d: d.id)
    assert len(devices) == n, devices
    mesh = Mesh(np.asarray(devices), ("d",))
    rank_ids = jnp.arange(n, dtype=jnp.int32).reshape(n, 1)
    specs = (P("d"), P("d"), P(), P(), P("d")) + (P("d"),) * 8 + (P("d"),)

    def run_case(rows, n_valid, *, ep=False, hot=False, ag_pairs=0, pieces=0):
        experts = 16
        c = dict(
            h=1024,
            e=experts // 2 if ep else experts,
            i=256 if ep else 128,
            fs=128,
            topk=4,
        )
        keys = jax.random.split(
            jax.random.key(rows + int(ep) * 7 + int(hot) * 13), n + 3
        )
        ranks = [_rank_weights(keys[r], c) for r in range(n)]
        stacked = [jnp.concatenate(ws, axis=0) for ws in zip(*ranks, strict=True)]
        gate = jax.random.normal(keys[-1], (experts, c["h"])) / math.sqrt(c["h"])
        bias = jax.random.uniform(keys[-2], (experts,), jnp.float32, -0.05, 0.05)
        x = jax.random.normal(keys[-3], (rows, c["h"])).astype(jnp.bfloat16)
        scores = jax.nn.sigmoid(x.astype(jnp.float32) @ gate.T)
        if hot:
            scores = scores.at[:, 2].set(1.0)
        starts = (
            jnp.asarray([0, 0, c["e"], c["e"]], dtype=jnp.int32)
            if ep
            else jnp.zeros(n, dtype=jnp.int32)
        )
        ops = (
            jnp.tile(x, (n, 1)),
            jnp.tile(scores, (n, 1)),
            bias,
            jnp.asarray([n_valid], jnp.int32),
            rank_ids,
            *stacked,
            starts,
        )
        sharded_ops = [
            jax.device_put(a, NamedSharding(mesh, s))
            for a, s in zip(ops, specs, strict=True)
        ]

        def build(fn, **kw):
            def body(x_b, s_b, b_b, nv_b, rk_b, *rest):
                *w_b, e0_b = rest
                return fn(
                    x_b,
                    s_b,
                    b_b,
                    nv_b[0],
                    rk_b.reshape(()),
                    *w_b,
                    e0_b.reshape(()),
                    routed_scale=ROUTED_SCALE,
                    topk=c["topk"],
                    n_ranks=n,
                    **kw,
                )

            return jax.jit(
                jax.shard_map(
                    body, mesh=mesh, in_specs=specs, out_specs=P("d"), check_vma=False
                )
            )

        want, _ = _interpret(
            build(
                kernel.moe_tp_decode,
                fast=True,
                ag_pairs=ag_pairs,
                exchange_pieces=pieces,
            ),
            *sharded_ops,
        )
        pltpu.reset_tpu_interpret_mode_state()
        got, races = _interpret(
            build(
                kernel_rg.moe_tp_decode_rg,
                ag_pairs=ag_pairs,
                exchange_pieces=pieces,
            ),
            *sharded_ops,
        )
        out = got.reshape(n, rows, c["h"]).astype(np.float32)
        bits = out.view(np.uint32)
        pad = out[:, min(n_valid, rows) :]
        a = got.reshape(n, rows, c["h"])[0].astype(np.float64)
        b = want.reshape(n, rows, c["h"])[0].astype(np.float64)
        denom = max(float(np.linalg.norm(b)), 1e-12)
        return dict(
            ranks_identical=bool((bits == bits[0]).all()),
            padding_rows_positive_zero=bool(np.all((pad == 0) & ~np.signbit(pad))),
            races_found=races,
            bitwise=bool(np.array_equal(got.view(np.uint16), want.view(np.uint16))),
            rel_l2=float(np.linalg.norm(a - b) / denom),
        )

    out = {
        "m32_tp_pairs_pieces": run_case(32, 27, ag_pairs=16, pieces=16),
        "m32_ep_multichunk": run_case(32, 32, ep=True, ag_pairs=16, pieces=16),
        "m64_hot_overflow": run_case(64, 58, ep=True, hot=True, ag_pairs=16, pieces=16),
    }
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    # Around everything: pallas_call reads the mode when it is built.
    with pltpu.force_tpu_interpret_mode(
        pltpu.InterpretParams(detect_races=True, on_race="warn")
    ):
        if sys.argv[1:] == ["ep"]:
            _ep_worker()
        elif sys.argv[1:] == ["rg"]:
            _rg_worker()
        elif sys.argv[1:2] == ["flags"]:
            _flags_worker(int(sys.argv[2]))
        else:
            _worker(sys.argv[1])
