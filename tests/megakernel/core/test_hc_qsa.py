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
"""Unit tests for `modules/{hc,qsa_attn,qsa_out}` declarations and math."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from tests.megakernel.core.megakernel_fakes import (
    TINY_TILES,
    FakeFFNModule,
    FakeGeometry,
    FakeMixerModule,
)
from vllm_torchtpu.megakernel.core import planner, vmem
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.core.modules.hc import (
    RESIDUAL_OUT,
    HCSublayer,
    hc_combine,
    hc_mix,
    hc_sublayer_reference,
)
from vllm_torchtpu.megakernel.core.modules.hc.comm import (
    hc_comm_params,
    hc_comm_scratch,
    hc_fold,
)
from vllm_torchtpu.megakernel.core.modules.qsa_attn.block import (
    MICRO,
    TILE,
    QSASparseAttnBlock,
    attend_row,
    reference_rows,
)
from vllm_torchtpu.megakernel.core.modules.qsa_out import ATTN_INPUT, QSAOutBlock
from vllm_torchtpu.megakernel.core.ops import BF16, F32, FP8, I32, round_bf16
from vllm_torchtpu.megakernel.core.spec import LayerType, ModelSpec


def test_hc_reference_math_identities_and_sublayer_composition():
    """`hc_mix`, `hc_combine`, and `hc_sublayer_reference` match closed-form math."""
    nhc, h, lr, t_rows, eps = 4, 128, 32, 6, 1e-6
    width = nhc * h
    keys = jax.random.split(jax.random.PRNGKey(17), 5)
    x = jax.random.normal(keys[0], (t_rows, width), dtype=F32).astype(BF16).astype(F32)

    # Zero weights: zero-centered norm = unit weight; up_logits = 0 -> sigmoid = 0.5;
    # inj logits = 0 -> 2 * sigmoid(0) = 1.0.
    p_zero = {
        "norm": jnp.zeros((width,), dtype=F32),
        "down": jnp.zeros((width, lr), dtype=F32),
        "up": jnp.zeros((lr, width), dtype=F32),
        "inj": jnp.zeros((width, nhc), dtype=F32),
    }
    mixed_z, xn_z = hc_mix(x, p_zero, nhc=nhc, eps=eps)
    assert mixed_z.shape == (t_rows, h)
    assert xn_z.shape == (t_rows, width)
    expected_mixed = round_bf16(
        sum(0.5 * xn_z[:, b * h : (b + 1) * h] for b in range(nhc)) / nhc
    )
    np.testing.assert_allclose(mixed_z, expected_mixed, rtol=0, atol=0)

    delta = jax.random.normal(keys[1], (t_rows, h), dtype=F32) * 0.4
    out_z = hc_combine(delta, x, xn_z, p_zero, nhc=nhc)
    expected_out = jnp.concatenate(
        [round_bf16(x[:, b * h : (b + 1) * h] + round_bf16(delta)) for b in range(nhc)],
        axis=-1,
    )
    np.testing.assert_allclose(out_z, expected_out, rtol=0, atol=0)

    # General random weights: `hc_sublayer_reference` equals `combine(fn(mix(x)), x)`.
    p_rand = {
        "norm": jax.random.normal(keys[1], (width,), dtype=F32) * 0.1,
        "down": jax.random.normal(keys[2], (width, lr), dtype=F32) * 0.2,
        "up": jax.random.normal(keys[3], (lr, width), dtype=F32) * 0.2,
        "inj": jax.random.normal(keys[4], (width, nhc), dtype=F32) * 0.2,
    }
    mixed_r, xn_r = hc_mix(x, p_rand, nhc=nhc, eps=eps)
    sub_fn = lambda m: m * 0.75 + 0.1  # noqa: E731
    y_ref = hc_sublayer_reference(x, p_rand, sub_fn, nhc=nhc, eps=eps)
    y_manual = hc_combine(sub_fn(mixed_r), x, xn_r, p_rand, nhc=nhc)
    np.testing.assert_allclose(y_ref, y_manual, rtol=0, atol=0)
    assert float(jnp.max(jnp.abs(y_ref - x))) > 0.05


def test_hc_fold_comm_params_and_vmem_skips_core_ring():
    """`hc_fold`, `hc_comm_params`, and `HCSublayer` skip core AR ring scratch."""
    # Folding triggers when B < MR, MR % B == 0, and (h // fold) % 128 == 0.
    ex_fold = ExecSpec(B=4, T=1, R=8, tiles=dataclasses.replace(TINY_TILES, hier=2))
    assert ex_fold.MR == 8
    assert hc_fold(ex_fold, 512) == 2
    assert hc_fold(ex_fold, 256) == 2
    assert hc_fold(ex_fold, 128) == 1  # 128 // 2 = 64 not divisible by 128

    cp_h2 = hc_comm_params(ex_fold, 512)
    assert cp_h2.HPC == 2 and cp_h2.PC == 256 and cp_h2.WAR is False
    assert cp_h2.HIER == 2 and cp_h2.AR_ROUNDS == (0, 1, 2)

    # When (pc // 2) % 128 != 0, hier=2 falls back to hier=1.
    cp_h1 = hc_comm_params(ex_fold, 256)
    assert cp_h1.HPC == 2 and cp_h1.PC == 128 and cp_h1.HIER == 1

    # On R != 8, hier in (1, 2) falls back to 0.
    ex_r4 = ExecSpec(B=8, T=1, R=4, tiles=dataclasses.replace(TINY_TILES, hier=2))
    cp_r4 = hc_comm_params(ex_r4, 512)
    assert cp_r4.HPC == 1 and cp_r4.WAR is True and cp_r4.HIER == 0

    req_names = {r.name for r in hc_comm_scratch(ex_fold, 512)}
    assert {
        "hc_send",
        "hc_recv",
        "hc_ag_send",
        "hc_ag_recv",
        "hc_s2_send",
        "hc_s2_recv",
    } <= req_names

    # Full ModelSpec with HCSublayer slots only -> no core AR ring or stage scratch!
    gi = FakeGeometry(L=2, att_every=1, H=256, NH=8, NKV=2, HD=128, I=1024, IS=1024)
    g_outer = FakeGeometry(
        L=2, att_every=1, H=512, NH=8, NKV=2, HD=128, I=1024, IS=1024
    )
    hc_mix_blk = HCSublayer(
        FakeMixerModule(),
        inner_geometry=gi,
        nhc=2,
        lowrank=64,
        allreduce=True,
        ar_slot=0,
        fp8_weights=True,
    )
    hc_ffn_blk = HCSublayer(
        FakeFFNModule(),
        inner_geometry=gi,
        nhc=2,
        lowrank=64,
        allreduce=True,
        emit_residual=True,
        ar_slot=1,
    )
    ms = ModelSpec(
        "hc_model",
        config=g_outer,
        layer_type=LayerType("hc_lt", slots=(hc_mix_blk, hc_ffn_blk)),
    )
    ex = ExecSpec(
        B=8,
        T=1,
        R=8,
        tiles=dataclasses.replace(TINY_TILES, hier=2, vmem_mib=62),
    )
    p = planner.plan(ms, ex)
    assert all(i is None for i in p.slot_ar_index)
    assert any(o.name == RESIDUAL_OUT for o in hc_ffn_blk.outputs(g_outer, ex))
    _, scr = vmem.build_scratch(ms, ex, p)
    for core_ring_buf in ("send", "recv", "ag_send", "ag_recv", "s2_send", "s2_recv"):
        assert core_ring_buf not in scr
    assert "part" not in scr
    assert "hc_send" in scr and "hc_recv" in scr and "hc_part" in scr


def test_qsa_out_and_sparse_attn_declarations_and_vmem():
    """`QSAOutBlock` and `QSASparseAttnBlock` declare shapes and packed `qa_ring`."""
    g = FakeGeometry(L=1, att_every=1, H=256, NH=4, NKV=1, HD=256)
    ex = ExecSpec(B=4, T=1, R=2, tiles=dataclasses.replace(TINY_TILES, vmem_mib=62))

    qsa_out = QSAOutBlock()
    assert qsa_out.k_dim(g, ex) == 512
    assert qsa_out.extra_inputs(g, ex)[0].name == ATTN_INPUT
    attn = jax.random.normal(jax.random.PRNGKey(3), (2, 4, 512), dtype=BF16)
    w_o = jax.random.normal(jax.random.PRNGKey(4), (2, 512, 256), dtype=BF16)
    y_ref, st = qsa_out.reference({"attn": attn, "o_proj": w_o}, None)
    assert st is None and y_ref.shape == (4, 256)
    expected = jnp.einsum("rtk,rkn->tn", attn.astype(F32), w_o.astype(F32))
    np.testing.assert_allclose(y_ref, expected, rtol=1e-5, atol=1e-5)

    qsa_sparse = QSASparseAttnBlock(budget=64, slots=8)
    ms = ModelSpec(
        "qsa_sparse",
        config=g,
        layer_type=LayerType("qsa_lt", slots=(qsa_sparse,)),
    )
    cp, scr = vmem.build_scratch(ms, ex)
    assert "qa_ring" in scr
    assert cp.vmem_shapes["qa_ring"] == ((8, TILE, 1, 4, 256), FP8)
    # Packed FP8 page buffer: 8 * 256 * 1 * 4 * 256 * 1 B = 2.00 MiB (not 16.00 MiB).
    assert vmem._vmem_buffer_bytes("qa_ring", (8, TILE, 1, 4, 256), FP8) == 2 << 20


@pytest.mark.parametrize("fold", [False, True], ids=["unfolded", "folded"])
def test_qsa_attend_row_matches_reference_rows_in_pallas(fold: bool):
    """`attend_row` matches `reference_rows` on multi-tile, partial, and zero rows."""
    n_rows, nh, dim, n_pages, slots = 3, 2, 256, 8, 2
    per_page = 128 // MICRO  # 32 micro-pages per page
    n_micro = n_pages * per_page
    ncols = 96  # up to 384 tokens -> spans 2 tiles of 256

    keys = jax.random.split(jax.random.PRNGKey(202 + int(fold)), 6)
    pool = (
        jax.random.normal(keys[0], (n_pages, 128, 1, 4, dim), dtype=F32) * 1.5
    ).astype(FP8)
    q = (jax.random.normal(keys[1], (n_rows, nh, dim), dtype=F32) * 1.5).astype(BF16)
    gate = (jax.random.normal(keys[2], (n_rows, nh, dim), dtype=F32) * 0.5).astype(BF16)
    pages = jax.random.randint(keys[3], (n_rows, ncols), 0, n_micro, dtype=I32)
    # Row 0: 300 tokens (> TILE=256, multi-tile); Row 1: 0 tokens; Row 2: 37 tokens
    kv_len = jnp.array([300, 0, 37], dtype=I32)
    off = jnp.array([1], dtype=I32)
    scales = jnp.array([0.4, 0.6], dtype=F32)
    sm_scale = float(dim**-0.5)

    def body(
        pool_ref,
        q_ref,
        gate_ref,
        pages_ref,
        kv_len_ref,
        off_ref,
        scales_ref,
        out_ref,
        ring_ref,
        sems_ref,
    ):
        g0 = jnp.int32(0)
        pre = jnp.int32(0)
        for r in range(n_rows):
            out_r, g0, pre = attend_row(
                jnp.int32(r),
                g0,
                pre,
                nrows=n_rows,
                pool=pool_ref,
                ring=ring_ref,
                sems=sems_ref,
                pages=pages_ref,
                kv_len=kv_len_ref,
                q=q_ref[r],
                gate=gate_ref[r],
                off=off_ref[0],
                scale_k=scales_ref[0],
                scale_v=scales_ref[1],
                sm_scale=sm_scale,
                interpret=True,
                fold=fold,
            )
            out_ref[r] = out_r

    call = pl.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct((n_rows, nh, dim), F32),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.VMEM((slots, TILE, 1, 4, dim), FP8),
            pltpu.SemaphoreType.DMA((slots,)),
        ],
        interpret=pltpu.InterpretParams(),
    )
    got = jax.jit(call)(pool, q, gate, pages, kv_len, off, scales)
    ref = reference_rows(
        q,
        gate,
        pool,
        pages,
        kv_len,
        off=off[0],
        scale_k=scales[0],
        scale_v=scales[1],
        sm_scale=sm_scale,
    )
    assert float(jnp.max(jnp.abs(ref[0]))) > 0.05
    np.testing.assert_array_equal(got[1], 0.0)
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)
