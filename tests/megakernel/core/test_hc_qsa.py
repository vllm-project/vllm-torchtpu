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
"""Unit tests for `modules/{hc,qsa_attn}` declarations, math, and core hooks."""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh

from tests.megakernel.core.megakernel_fakes import (
    TINY_TILES,
    FakeFFNModule,
    FakeGeometry,
    FakeMixerModule,
)
from vllm_torchtpu.megakernel.core import kernel, planner, vmem
from vllm_torchtpu.megakernel.core.collectives import (
    HIER_AR2D,
    HIER_EXACT_WIDTH,
    AllReduceRing,
)
from vllm_torchtpu.megakernel.core.errors import MegakernelConfigError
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
from vllm_torchtpu.megakernel.core.modules.hc.reference import hc_normalize
from vllm_torchtpu.megakernel.core.modules.qsa_attn.block import (
    MICRO,
    TILE,
    attend_row,
    reference_rows,
)
from vllm_torchtpu.megakernel.core.ops import BF16, F32, FP8, I32, round_bf16
from vllm_torchtpu.megakernel.core.spec import (
    LayerType,
    ModelSpec,
    Module,
    ScratchReq,
    SwitchSlot,
    WeightDecl,
)
from vllm_torchtpu.megakernel.core.weights.spec_pack import pack_spec_logical_weights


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

    # General random weights: compare against independent NumPy closed-form math.
    p_rand = {
        "norm": jax.random.normal(keys[1], (width,), dtype=F32) * 0.1,
        "down": jax.random.normal(keys[2], (width, lr), dtype=F32) * 0.2,
        "up": jax.random.normal(keys[3], (lr, width), dtype=F32) * 0.2,
        "inj": jax.random.normal(keys[4], (width, nhc), dtype=F32) * 0.2,
    }
    mixed_r, _ = hc_mix(x, p_rand, nhc=nhc, eps=eps)
    sub_fn = lambda m: m * 0.75 + 0.1  # noqa: E731
    y_ref = hc_sublayer_reference(x, p_rand, sub_fn, nhc=nhc, eps=eps)

    x_np = np.asarray(x, dtype=np.float32)
    norm_np = np.asarray(p_rand["norm"], dtype=np.float32)
    down_np = np.asarray(p_rand["down"], dtype=np.float32)
    up_np = np.asarray(p_rand["up"], dtype=np.float32)
    inj_np = np.asarray(p_rand["inj"], dtype=np.float32)
    xn_parts = []
    for b in range(nhc):
        xb = x_np[:, b * h : (b + 1) * h]
        wb = norm_np[b * h : (b + 1) * h]
        rms = np.sqrt(np.mean(xb * xb, axis=-1, keepdims=True) + eps)
        xn_parts.append((xb / rms) * (1.0 + wb))
    xn_np = np.concatenate(xn_parts, axis=-1)
    dn_np = (xn_np @ down_np) / nhc
    g_np = dn_np / (1.0 + np.exp(-dn_np))  # silu
    up_sig = 1.0 / (1.0 + np.exp(-(g_np @ up_np)))
    mixed_np = (
        sum(
            up_sig[:, b * h : (b + 1) * h] * xn_np[:, b * h : (b + 1) * h]
            for b in range(nhc)
        )
        / nhc
    )
    delta_np = mixed_np * 0.75 + 0.1
    inj_sig = 2.0 / (1.0 + np.exp(-(xn_np @ inj_np) / nhc))
    y_np = np.concatenate(
        [
            x_np[:, b * h : (b + 1) * h] + delta_np * inj_sig[:, b : b + 1]
            for b in range(nhc)
        ],
        axis=-1,
    )
    np.testing.assert_allclose(mixed_r, mixed_np, rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(y_ref, y_np, rtol=2e-2, atol=2e-2)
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

    # Unsupported hier=6 raises MegakernelConfigError instead of silently failing.
    ex_h6 = ExecSpec(B=8, T=1, R=8, tiles=dataclasses.replace(TINY_TILES, hier=6))
    with pytest.raises(MegakernelConfigError, match="hier=6"):
        hc_comm_params(ex_h6, 512)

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


def test_hc_e7_comm_fused_up_and_xlayer_prefetch():
    """Verify HC comm (`hier=4/5`, `ar2d_any16`), paired FP8 up, xlayer_prefetch."""
    # HIER_EXACT_WIDTH=5: uneven tile ownership [384x4, 256x4] for h=2560, R=8.
    ex_h5 = ExecSpec(
        B=16, T=1, R=8, tiles=dataclasses.replace(TINY_TILES, hier=HIER_EXACT_WIDTH)
    )
    cp_h5 = hc_comm_params(ex_h5, 2560)
    assert cp_h5.HIER == HIER_EXACT_WIDTH and cp_h5.CW == 384 and cp_h5.AR_PEERS == 8
    req_h5 = {r.name for r in hc_comm_scratch(ex_h5, 2560)}
    assert {"hc_send", "hc_recv", "hc_ag_send", "hc_ag_recv"} <= req_h5

    # HIER_AR2D=4: B=48 falls back to hier=5 unless ar2d_any16=True.
    ex_48_off = ExecSpec(
        B=48,
        T=1,
        R=8,
        tiles=dataclasses.replace(TINY_TILES, hier=HIER_AR2D, ar2d_any16=False),
    )
    assert hc_comm_params(ex_48_off, 2560).HIER == HIER_EXACT_WIDTH
    ex_48_on = ExecSpec(
        B=48,
        T=1,
        R=8,
        tiles=dataclasses.replace(TINY_TILES, hier=HIER_AR2D, ar2d_any16=True),
    )
    cp_48 = hc_comm_params(ex_48_on, 2560)
    assert cp_48.HIER == HIER_AR2D and len(cp_48.AR_ROUNDS) == 10
    req_h6 = {r.name for r in hc_comm_scratch(ex_48_on, 2560)}
    assert {"hc_s2_send", "hc_s2_recv", "hc_ar2d_bf"} <= req_h6

    # HCSublayer paired FP8 up-projections (HC_MOE_FUSED): declares 2 paired streams.
    gi = FakeGeometry(L=2, att_every=1, H=256, NH=8, NKV=2, HD=128, I=1024, IS=1024)
    g_outer = FakeGeometry(
        L=2, att_every=1, H=1024, NH=8, NKV=2, HD=128, I=1024, IS=1024
    )
    hc_fused = HCSublayer(
        FakeFFNModule(),
        inner_geometry=gi,
        nhc=4,
        lowrank=64,
        fp8_weights=True,
        fused_up=True,
        ar_slot=1,
    )
    ex_big_bank = ExecSpec(
        B=8, T=1, R=1, tiles=dataclasses.replace(TINY_TILES, bank=2 << 20, vmem_mib=62)
    )
    assert hc_fused.paired_fp8_up_for(ex_big_bank)
    # Pairing must be rejected when nhc // 2 exceeds dense ring depth (nbd).
    hc_6 = HCSublayer(
        FakeFFNModule(),
        inner_geometry=gi,
        nhc=6,
        lowrank=64,
        fp8_weights=True,
        fused_up=True,
        ar_slot=1,
    )
    ex_small_nbd = ExecSpec(
        B=8,
        T=1,
        R=1,
        tiles=dataclasses.replace(TINY_TILES, bank=2 << 20, nbd=2, vmem_mib=62),
    )
    assert not hc_6.paired_fp8_up_for(ex_small_nbd)
    ex_nbd3 = ExecSpec(
        B=8,
        T=1,
        R=1,
        tiles=dataclasses.replace(TINY_TILES, bank=2 << 20, nbd=3, vmem_mib=62),
    )
    assert hc_6.paired_fp8_up_for(ex_nbd3)
    # Pairing must use tiled storage_size, not raw byte count: for h=672, lowrank=384,
    # bank=512 KiB, raw bytes 384*1344=516096 <= 524288, but tiled storage is 540672.
    gi_672 = FakeGeometry(L=2, att_every=1, H=672, NH=8, NKV=2, HD=128, I=1024, IS=1024)
    hc_672 = HCSublayer(
        FakeFFNModule(),
        inner_geometry=gi_672,
        nhc=2,
        lowrank=384,
        fp8_weights=True,
        fused_up=True,
        ar_slot=1,
    )
    ex_512k = ExecSpec(
        B=8,
        T=1,
        R=1,
        tiles=dataclasses.replace(TINY_TILES, bank=512 << 10, vmem_mib=62),
    )
    assert not hc_672.paired_fp8_up_for(ex_512k)
    w_names = [w.name for w in hc_fused.weights(g_outer, ex_big_bank)]
    assert "fake_moe_hup_p0" in w_names and "fake_moe_hup_p1" in w_names
    assert "fake_moe_hup0" not in w_names

    # Packed `qa_ring` VMEM sizing (2 MiB packed vs 16 MiB unpacked).
    assert (
        vmem._vmem_buffer_bytes("qa_ring", (8, TILE, 1, 4, 256), FP8, packed=True)
        == 2 << 20
    )

    # `Tiles.xlayer_prefetch=True` dispatches `slot0.prefetch_next` on l < L - 1.
    class _PrefetchProbeSlot0(Module):
        name = "probe_s0"
        reduction = "custom"
        owns_part = True

        def scratch(self, g: Any, ex: ExecSpec, plan: Any) -> list[ScratchReq]:
            del g, ex, plan
            return [ScratchReq("pf_cnt", pltpu.SMEM((1,), I32))]

        def init_buffers(self, ctx: Any) -> None:
            ctx.scr["pf_cnt"][0] = jnp.int32(0)

        def prefetch_next(self, ctx: Any, l: Any) -> None:  # noqa: E741
            ctx.scr["pf_cnt"][0] = ctx.scr["pf_cnt"][0] + (l + 10)

        def emit(self, ctx: Any, l: Any, slot: Any) -> Any:  # noqa: E741
            del l, slot
            v = ctx.scr["pf_cnt"][0].astype(F32)
            row = jnp.zeros((1, 128), F32).at[0, 0].set(v).at[0, 1].set(1.0)
            ctx.scr["res"][0:1, :] = row
            return None

    class _TriggerSlot1(Module):
        name = "probe_s1"
        reduction = "custom"
        owns_part = True
        emits_xlayer_prefetch = True

        def emit(self, ctx: Any, l: Any, slot: Any) -> Any:  # noqa: E741
            del slot
            if ctx.xlayer_prefetch is not None:
                ctx.xlayer_prefetch(ctx, l)
            return None

    g_pf = FakeGeometry(L=3, att_every=1, H=128, NH=2, NKV=1, HD=128, I=128, IS=128)
    ms_pf = ModelSpec(
        "xlayer_pf",
        config=g_pf,
        layer_type=LayerType("pf_lt", slots=(_PrefetchProbeSlot0(), _TriggerSlot1())),
    )
    mesh = Mesh(np.array(jax.devices("cpu")[:1]), ("tp",))
    for enabled, expected in ((False, 0.0), (True, 23.0)):
        # L=3: prefetch_next fires for l+1 in {1, 2} -> (1+10) + (2+10) = 23;
        # slot0 writes pf_cnt at layer l=2 before l=2's trigger skips l+1==3.
        ex_pf = ExecSpec(
            B=1,
            T=1,
            R=1,
            tiles=dataclasses.replace(TINY_TILES, xlayer_prefetch=enabled),
            interpret=True,
        )
        step_fn, info = kernel.make_step(mesh, ms_pf, ex_pf, donate_states=False)
        pos = jnp.zeros((1,), I32)
        hid = jnp.zeros((ex_pf.M, g_pf.H), BF16)
        weights = {k: jnp.zeros((1, *sh), dt) for k, (sh, dt) in info["wshape"].items()}
        out_hid, _ = step_fn(pos, hid, weights, {})
        # RMSNorm preserves column ratios, so col 0 / col 1 recovers exact `pf_cnt`.
        ratio = float(out_hid[0, 0]) / float(out_hid[0, 1])
        assert ratio == pytest.approx(expected, rel=1e-2, abs=1e-2)


@pytest.mark.parametrize(
    "mode",
    ["switch_slot_1", "switch_slot_2", "hc_wrapped"],
)
def test_xlayer_prefetch_switch_slot_and_hc_sublayer(mode: str):
    """Cross-layer prefetch dispatches through `SwitchSlot` and `HCSublayer`."""
    gi = FakeGeometry(L=3, att_every=1, H=128, NH=2, NKV=1, HD=128, I=128, IS=128)
    seen_inner_ctx: list[tuple[bool, bool, bool]] = []

    class _PrefetchProbeSlot0(Module):
        reduction = "custom"
        owns_part = True

        def __init__(self, mod_name: str, offset: int = 10) -> None:
            self.name = mod_name
            self._offset = offset

        def scratch(self, g: Any, ex: ExecSpec, plan: Any) -> list[ScratchReq]:
            del g, ex, plan
            return [ScratchReq("pf_cnt", pltpu.SMEM((1,), I32))]

        def init_buffers(self, ctx: Any) -> None:
            ctx.scr["pf_cnt"][0] = jnp.int32(0)

        def prefetch_next(self, ctx: Any, l: Any) -> None:  # noqa: E741
            if mode == "hc_wrapped":
                seen_inner_ctx.append(
                    (
                        ctx.g is gi,
                        ctx.scr["xb"] is ctx.scr["hc_xb"],
                        ctx.scr["part"] is ctx.scr["hc_part"],
                    )
                )
            ctx.scr["pf_cnt"][0] = ctx.scr["pf_cnt"][0] + (l * self._offset)

        def emit(self, ctx: Any, l: Any, slot: Any) -> Any:  # noqa: E741
            del l, slot
            v = ctx.scr["pf_cnt"][0].astype(F32)
            row = jnp.zeros((1, 128), F32).at[0, 0].set(v).at[0, 1].set(1.0)
            ctx.scr["res"][0:1, :128] = row
            return None

    class _TriggerSlot1(Module):
        name = "probe_s1"
        reduction = "custom"
        owns_part = True
        emits_xlayer_prefetch = True

        def emit(self, ctx: Any, l: Any, slot: Any) -> Any:  # noqa: E741
            del slot
            if ctx.xlayer_prefetch is not None:
                ctx.xlayer_prefetch(ctx, l)
            return None

    if mode == "switch_slot_1":
        g_cfg = gi
        slot0: Any = SwitchSlot(
            name="pf_sw1",
            branches=(_PrefetchProbeSlot0("probe_s0"),),
            branch_counts=(1,),
        )
        slot1: Any = _TriggerSlot1()
        expected_on = 30.0  # nl=1 -> 1*10, nl=2 -> 2*10
    elif mode == "switch_slot_2":
        g_cfg = gi
        slot0 = SwitchSlot(
            name="pf_sw2",
            branches=(
                _PrefetchProbeSlot0("probe_s0a", offset=10),
                _PrefetchProbeSlot0("probe_s0b", offset=100),
            ),
            branch_counts=(1, 1),
        )
        slot1 = _TriggerSlot1()
        # nl=1 selects branch 1 (1 * 100 = 100); nl=2 selects branch 0 (2 * 10 = 20).
        # Swapping branches would yield 1 * 10 + 2 * 100 = 210 != 120.
        expected_on = 120.0
    else:
        g_cfg = dataclasses.replace(gi, H=256)
        hc_s0 = HCSublayer(
            _PrefetchProbeSlot0("probe_s0"),
            inner_geometry=gi,
            nhc=2,
            lowrank=64,
            mix=False,
            allreduce=False,
        )
        hc_s1 = HCSublayer(
            _TriggerSlot1(),
            inner_geometry=gi,
            nhc=2,
            lowrank=64,
            mix=False,
            allreduce=False,
        )
        assert hc_s0.emits_xlayer_prefetch is False
        assert hc_s1.emits_xlayer_prefetch is True
        slot0 = hc_s0
        slot1 = hc_s1
        expected_on = 30.0  # nl=1 -> 1*10, nl=2 -> 2*10

    ms_pf = ModelSpec(
        f"xlayer_pf_{mode}",
        config=g_cfg,
        layer_type=LayerType("pf_lt", slots=(slot0, slot1)),
    )
    mesh = Mesh(np.array(jax.devices("cpu")[:1]), ("tp",))
    for enabled, expected in ((False, 0.0), (True, expected_on)):
        seen_inner_ctx.clear()
        ex_pf = ExecSpec(
            B=1,
            T=1,
            R=1,
            tiles=dataclasses.replace(TINY_TILES, xlayer_prefetch=enabled),
            interpret=True,
        )
        step_fn, info = kernel.make_step(mesh, ms_pf, ex_pf, donate_states=False)
        pos = jnp.zeros((1,), I32)
        hid = jnp.zeros((ex_pf.M, g_cfg.H), BF16)
        weights = {k: jnp.zeros((1, *sh), dt) for k, (sh, dt) in info["wshape"].items()}
        out_hid, _ = step_fn(pos, hid, weights, {})
        ratio = float(out_hid[0, 0]) / float(out_hid[0, 1])
        assert ratio == pytest.approx(expected, rel=1e-2, abs=1e-2)
        if mode == "hc_wrapped" and enabled:
            assert seen_inner_ctx and all(
                ok_g and ok_xb and ok_part for ok_g, ok_xb, ok_part in seen_inner_ctx
            )


@pytest.mark.parametrize("fold", [False, True], ids=["unfolded", "folded"])
@pytest.mark.parametrize("off_val", [0, 1], ids=["off0", "off1"])
def test_qsa_attend_row_matches_reference_rows_in_pallas(fold: bool, off_val: int):
    """`attend_row` matches `reference_rows` across cross-row prefetch and zero rows."""
    n_rows, nh, dim, n_pages, slots = 4, 2, 256, 8, 2
    per_page = 128 // MICRO  # 32 micro-pages per page
    n_micro = n_pages * per_page
    ncols = 96  # up to 384 tokens -> spans 2 tiles of 256

    keys = jax.random.split(jax.random.PRNGKey(202 + 2 * int(fold) + off_val), 6)
    pool = (
        jax.random.normal(keys[0], (n_pages, 128, 1, 4, dim), dtype=F32) * 1.5
    ).astype(FP8)
    q = (jax.random.normal(keys[1], (n_rows, nh, dim), dtype=F32) * 1.5).astype(BF16)
    gate = (jax.random.normal(keys[2], (n_rows, nh, dim), dtype=F32) * 0.5).astype(BF16)
    pages = jax.random.randint(keys[3], (n_rows, ncols), 0, n_micro, dtype=I32)
    # Row 0 (300 tokens, ntiles=2 >= slots-1) followed by non-empty Row 1 (270)
    # exercises cross-row prefetch and pre > 0; Row 2 is empty; Row 3 is partial.
    kv_len = jnp.array([300, 270, 0, 37], dtype=I32)
    off = jnp.array([off_val], dtype=I32)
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
    assert float(jnp.max(jnp.abs(ref[1]))) > 0.05
    np.testing.assert_array_equal(got[2], 0.0)
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)


def test_qsa_attend_row_table_and_recent_in_pallas():
    """`attend_row` handles `table` indirection and `recent` tokens (incl. kv_len=0)."""
    n_rows, nh, dim, n_pages, slots = 3, 2, 256, 6, 2
    per_page = 128 // MICRO  # 32 micro-pages per page
    pages_per_seq = 3
    ncols = 64
    n_recent = 4
    rows_per_req = 2
    table_row_base = 1

    keys = jax.random.split(jax.random.PRNGKey(303), 8)
    pool = (
        jax.random.normal(keys[0], (n_pages, 128, 1, 4, dim), dtype=F32) * 1.2
    ).astype(FP8)
    q = (jax.random.normal(keys[1], (n_rows, nh, dim), dtype=F32) * 1.2).astype(BF16)
    gate = (jax.random.normal(keys[2], (n_rows, nh, dim), dtype=F32) * 0.5).astype(BF16)
    # Table has 3 request rows; table_row_base=1 selects rows 1 and 2.
    table = jnp.array([[0, 1, 2], [2, 4, 1], [5, 3, 0]], dtype=I32)
    pages = jax.random.randint(
        keys[3], (n_rows, ncols), 0, pages_per_seq * per_page, dtype=I32
    )
    # Row 0: pool + recent; Row 1: recent-only (kv_len=0); Row 2: pool + empty recent
    kv_len = jnp.array([35, 0, 20], dtype=I32)
    rk = (
        (jax.random.normal(keys[4], (n_recent, dim), dtype=F32) * 0.8)
        .astype(FP8)
        .astype(F32)
    )
    rv = (
        (jax.random.normal(keys[5], (n_recent, dim), dtype=F32) * 0.8)
        .astype(FP8)
        .astype(F32)
    )
    recent_mask = jnp.array(
        [
            [True, True, False, False],
            [True, False, True, False],
            [False, False, False, False],
        ]
    )
    scales = jnp.array([0.5, 0.7], dtype=F32)
    sm_scale = float(dim**-0.5)

    def body(
        pool_ref,
        q_ref,
        gate_ref,
        pages_ref,
        kv_len_ref,
        table_ref,
        rk_ref,
        rv_ref,
        rmask_ref,
        scales_ref,
        out_ref,
        ring_ref,
        sems_ref,
    ):
        g0 = jnp.int32(0)
        pre = jnp.int32(0)
        for r in range(n_rows):
            ok = rmask_ref[r]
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
                off=jnp.int32(0),
                scale_k=scales_ref[0],
                scale_v=scales_ref[1],
                sm_scale=sm_scale,
                interpret=True,
                fold=True,
                table=table_ref,
                rows_per_req=rows_per_req,
                table_row_base=table_row_base,
                recent=(rk_ref[...], rv_ref[...], ok[None, :], ok[:, None]),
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
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.VMEM((slots, TILE, 1, 4, dim), FP8),
            pltpu.SemaphoreType.DMA((slots,)),
        ],
        interpret=pltpu.InterpretParams(),
    )
    got = jax.jit(call)(
        pool, q, gate, pages, kv_len, table, rk, rv, recent_mask, scales
    )

    # Pure-JAX reference resolving table indirection + merging recent tokens.
    micro = pool.reshape(-1, MICRO, 4, dim)
    refs = []
    for r in range(n_rows):
        phys = table[
            table_row_base + r // rows_per_req, pages[r] // per_page
        ] * per_page + (pages[r] % per_page)
        rows = micro[phys].reshape(-1, 4, dim)
        k_pool = rows[:, 0].astype(F32) * scales[0]
        v_pool = rows[:, 1].astype(F32) * scales[1]
        vis_pool = jnp.arange(len(rows)) < kv_len[r]
        k_all = jnp.concatenate([k_pool, rk * scales[0]], axis=0)
        v_all = jnp.concatenate([v_pool, rv * scales[1]], axis=0)
        vis_all = jnp.concatenate([vis_pool, recent_mask[r]], axis=0)
        score = jnp.einsum("hd,td->ht", q[r].astype(F32), k_all) * sm_scale
        score = jnp.where(vis_all[None], score, -jnp.inf)
        prob = jax.nn.softmax(score, axis=-1)
        prob = jnp.where(jnp.isnan(prob), 0.0, prob)
        attn = prob @ jnp.where(vis_all[:, None], v_all, 0.0)
        g = jax.nn.sigmoid(gate[r].astype(F32)).astype(BF16).astype(F32)
        refs.append((attn.astype(BF16).astype(F32) * g).astype(BF16).astype(F32))
    ref = jnp.stack(refs)
    assert float(jnp.max(jnp.abs(ref[1]))) > 0.05  # recent-only row is attended
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    ("mix", "fused_up", "h"),
    [(True, False, 128), (True, True, 128), (True, True, 640), (False, False, 128)],
    ids=[
        "mix_per_stream",
        "mix_fused_paired_fp8",
        "mix_fused_multi_chunk",
        "no_mix",
    ],
)
def test_hc_sublayer_emit_matches_reference_in_pallas(
    mix: bool, fused_up: bool, h: int
):
    """`HCSublayer.emit` + `emit_residual` match `hc_sublayer_reference`."""
    nhc, lr, B = 2, 64, 4
    width = nhc * h
    n_down = 128
    k_up = 128

    class _InnerLinear(Module):
        name = "hc_lin"
        reduction = "allreduce"
        input_norm = None

        def weights(self, g: Any, ex: ExecSpec) -> list[WeightDecl]:
            del ex
            return [
                WeightDecl("lin_w1", K=g.H, N=128, dtype=BF16, stream_ring="static"),
                WeightDecl("lin_w2", K=128, N=g.H, dtype=BF16, stream_ring="static"),
            ]

        def shared_widths(self, g: Any, ex: ExecSpec) -> dict[str, int]:
            del ex
            return {"acc": g.H, "xb2": 128}

        def emit(self, ctx: Any, l: Any, slot: Any) -> Any:  # noqa: E741
            del l, slot
            if not mix:
                ctx.scr["xb"][...] = ctx.scr["res"][:, : ctx.g.H].astype(BF16)
            with ctx.stream.segment(lazy=True):
                mid = ctx.stream.dmatmul("lin_w1", ctx.scr["xb"], 128)
                ctx.scr["xb2"][:, :128] = mid.astype(BF16)
                return ctx.stream.dmatmul("lin_w2", ctx.scr["xb2"], ctx.g.H)

    g_inner = FakeGeometry(L=1, att_every=1, H=h, NH=2, NKV=1, HD=128, I=128, IS=128)
    g_outer = dataclasses.replace(g_inner, H=width)
    hc_blk = HCSublayer(
        _InnerLinear(),
        inner_geometry=g_inner,
        nhc=nhc,
        lowrank=lr,
        mix=mix,
        allreduce=True,
        emit_residual=True,
        ar_slot=0,
        fp8_weights=True,
        fused_up=fused_up,
    )
    ex = ExecSpec(
        B=B,
        T=1,
        R=1,
        tiles=dataclasses.replace(TINY_TILES, bank=256 << 10, vmem_mib=62),
        interpret=True,
    )
    if mix and fused_up:
        assert hc_blk.paired_fp8_up_for(ex)

    ms = ModelSpec(
        "hc_emit_test",
        config=g_outer,
        layer_type=LayerType("hc_lt", slots=(hc_blk,)),
    )
    mesh = Mesh(np.array(jax.devices("cpu")[:1]), ("tp",))
    step_fn, _ = kernel.make_step(mesh, ms, ex, donate_states=False)

    keys = jax.random.split(jax.random.PRNGKey(404 + int(mix) * 2 + int(fused_up)), 10)
    hid = (jax.random.normal(keys[0], (ex.M, width), dtype=F32) * 0.5).astype(BF16)
    w1_scale = 0.2 * (128 / h) ** 0.5
    w1 = (jax.random.normal(keys[1], (1, h, 128), dtype=F32) * w1_scale).astype(BF16)
    w2 = (jax.random.normal(keys[2], (1, 128, h), dtype=F32) * 0.2).astype(BF16)
    hcn = jax.random.normal(keys[3], (1, width), dtype=F32) * 0.1
    inj = jax.random.normal(keys[4], (width, nhc), dtype=F32) * 0.2

    logical: dict[str, Any] = {
        "lin_w1": w1,
        "lin_w2": w2,
        "hc_lin_hcn": hcn,
        "final_norm": jnp.zeros((width,), dtype=F32),
    }
    if mix:
        down_q = (jax.random.normal(keys[5], (width, lr), dtype=F32) * 0.4).astype(FP8)
        inj_q = inj.astype(FP8)
        hdn_pad = jnp.zeros((width, n_down), dtype=FP8)
        hdn_pad = hdn_pad.at[:, :lr].set(down_q).at[:, lr : lr + nhc].set(inj_q)
        hdn_s = 0.25 + 0.5 * jax.random.uniform(keys[7], (1, n_down), dtype=F32)
        up_q = (jax.random.normal(keys[6], (lr, width), dtype=F32) * 0.4).astype(FP8)
        up_pad = jnp.zeros((k_up, width), dtype=FP8).at[:lr, :].set(up_q)
        hup_s = 0.25 + 0.5 * jax.random.uniform(keys[8], (1, width), dtype=F32)
        logical["hc_lin_hdn"] = hdn_pad[None]
        logical["hc_lin_hdn_s"] = hdn_s
        logical["hc_lin_hup_s"] = hup_s
        if hc_blk.paired_fp8_up_for(ex):
            logical["hc_lin_hup_p0"] = up_pad[None]
        else:
            for b in range(nhc):
                logical[f"hc_lin_hup{b}"] = up_pad[None, :, b * h : (b + 1) * h]
        p_ref = {
            "norm": hcn[0],
            "down": down_q.astype(F32) * hdn_s[0, :lr],
            "up": up_q.astype(F32) * hup_s[0],
            "inj": inj_q.astype(F32) * hdn_s[0, lr : lr + nhc],
        }
    else:
        hinj_pad = jnp.zeros((width, 128), dtype=BF16).at[:, :nhc].set(inj.astype(BF16))
        logical["hc_lin_hinj"] = hinj_pad[None]
        p_ref = {"norm": hcn[0], "inj": inj.astype(BF16).astype(F32)}

    packed = pack_spec_logical_weights(ms, ex, logical)
    pos = jnp.zeros((B,), I32)
    _, states_out = step_fn(pos, hid, packed, {})
    got_res = states_out[RESIDUAL_OUT][:B].astype(F32)

    def _sub_fn(m: jax.Array) -> jax.Array:
        mid = (m.astype(BF16).astype(F32) @ w1[0].astype(F32)).astype(BF16).astype(F32)
        return mid @ w2[0].astype(F32)

    x_in = hid[:B].astype(F32)
    if mix:
        ref_res = hc_sublayer_reference(x_in, p_ref, _sub_fn, nhc=nhc, eps=g_outer.eps)
    else:
        xn = hc_normalize(x_in, p_ref["norm"], nhc=nhc, eps=g_outer.eps)
        ref_res = hc_combine(_sub_fn(x_in[:, :h]), x_in, xn, p_ref, nhc=nhc)

    # `mix=True` uses FP8 matmul + F32 post-scaling in the kernel vs. BF16-rounded
    # pre-scaled weights in `hc_sublayer_reference`, so allow a slightly wider margin.
    tol = 5e-2 if mix else 2e-2
    assert float(jnp.max(jnp.abs(ref_res - x_in))) > 0.1
    np.testing.assert_allclose(got_res, ref_res, rtol=tol, atol=tol)


def test_hc_sublayer_rejects_duplicate_ar_slot_across_sequential_slots():
    """Sequential communicating HCSublayers must use distinct `ar_slot` values,
    while mutually exclusive `SwitchSlot` branches or `allreduce=False` may share."""
    nhc, h, lr = 4, 128, 32
    g_inner = FakeGeometry(L=2, att_every=2, H=h, NH=8, NKV=8, HD=128, I=1024, IS=1024)
    g_outer = dataclasses.replace(g_inner, H=nhc * h)
    ex = ExecSpec(B=4, T=1, R=8, tiles=dataclasses.replace(TINY_TILES, bank=512 << 10))

    class _NamedMixer(FakeMixerModule):
        def __init__(self, mod_name: str):
            self.name = mod_name

        def weights(self, g: Any, ex: ExecSpec) -> list[Any]:
            return [
                dataclasses.replace(w, name=f"{self.name}_{w.name}")
                for w in super().weights(g, ex)
            ]

        def states(self, g: Any, ex: ExecSpec) -> list[Any]:
            return [
                dataclasses.replace(s, name=f"{self.name}_{s.name}")
                for s in super().states(g, ex)
            ]

        def outputs(self, g: Any, ex: ExecSpec) -> list[Any]:
            return [
                dataclasses.replace(o, name=f"{self.name}_{o.name}")
                for o in super().outputs(g, ex)
            ]

    def _wrap(mod: Module, **kw: Any) -> HCSublayer:
        return HCSublayer(mod, inner_geometry=g_inner, nhc=nhc, lowrank=lr, **kw)

    # Sequential communicating wrappers both defaulting to ar_slot=0 -> rejected.
    ms_dup = ModelSpec(
        "hc_dup",
        config=g_outer,
        layer_type=LayerType(
            "lt",
            slots=(_wrap(FakeMixerModule()), _wrap(FakeFFNModule())),
        ),
    )
    with pytest.raises(MegakernelConfigError, match="share ar_slot=0"):
        planner.plan(ms_dup, ex)

    # Distinct ar_slot across sequential slots + shared ar_slot across mutually
    # exclusive SwitchSlot branches -> accepted.
    sw = SwitchSlot(
        name="mix_sw",
        branches=(
            _wrap(_NamedMixer("m0"), ar_slot=0),
            _wrap(_NamedMixer("m1"), ar_slot=0),
        ),
        branch_counts=(1, 1),
    )
    ms_ok = ModelSpec(
        "hc_ok",
        config=g_outer,
        layer_type=LayerType("lt", slots=(sw, _wrap(FakeFFNModule(), ar_slot=1))),
    )
    assert planner.plan(ms_ok, ex) is not None

    # Non-communicating wrapper sharing ar_slot=0 with a communicating one -> accepted.
    ms_nocomm = ModelSpec(
        "hc_nocomm",
        config=g_outer,
        layer_type=LayerType(
            "lt",
            slots=(
                _wrap(FakeMixerModule(), allreduce=False, ar_slot=0),
                _wrap(FakeFFNModule(), allreduce=True, ar_slot=0),
            ),
        ),
    )
    assert planner.plan(ms_nocomm, ex) is not None

    # SwitchSlot mixing ar_slots or allreduce across active branches -> rejected.
    sw_mixed_slot = SwitchSlot(
        name="mix_sw_bad_slot",
        branches=(
            _wrap(_NamedMixer("m0"), ar_slot=0),
            _wrap(_NamedMixer("m1"), ar_slot=1),
        ),
        branch_counts=(1, 1),
    )
    ms_bad_slot = ModelSpec(
        "hc_bad_sw_slot",
        config=g_outer,
        layer_type=LayerType("lt", slots=(sw_mixed_slot,)),
    )
    with pytest.raises(MegakernelConfigError, match="mixes communicating"):
        planner.plan(ms_bad_slot, ex)

    sw_mixed_ar = SwitchSlot(
        name="mix_sw_bad_ar",
        branches=(
            _wrap(_NamedMixer("m0"), allreduce=False, ar_slot=0),
            _wrap(_NamedMixer("m1"), allreduce=True, ar_slot=0),
        ),
        branch_counts=(1, 1),
    )
    ms_bad_ar = ModelSpec(
        "hc_bad_sw_ar",
        config=g_outer,
        layer_type=LayerType("lt", slots=(sw_mixed_ar,)),
    )
    with pytest.raises(MegakernelConfigError, match="mixes communicating"):
        planner.plan(ms_bad_ar, ex)


def test_hc_sublayer_ar_parity_single_vs_two_comm_slots(
    monkeypatch: pytest.MonkeyPatch,
):
    """Single communicating HC slot alternates `ar_slot` by layer parity on R>1, L>1."""
    nhc, h, lr, B, L, R = 2, 128, 64, 4, 3, 2
    width = nhc * h
    g_inner = FakeGeometry(L=L, att_every=1, H=h, NH=2, NKV=1, HD=128, I=256, IS=256)
    g_outer = dataclasses.replace(g_inner, H=width)
    ex = ExecSpec(
        B=B,
        T=1,
        R=R,
        tiles=dataclasses.replace(TINY_TILES, bank=256 << 10, vmem_mib=62),
        interpret=True,
    )

    class _TinyLinear(Module):
        reduction = "allreduce"
        input_norm = None

        def __init__(self, mod_name: str, weight_name: str) -> None:
            self.name = mod_name
            self._weight_name = weight_name

        def weights(self, g: Any, ex: ExecSpec) -> list[WeightDecl]:
            del ex
            return [
                WeightDecl(
                    self._weight_name, K=g.H, N=128, dtype=BF16, stream_ring="static"
                ),
            ]

        def emit(self, ctx: Any, l: Any, slot: Any) -> Any:  # noqa: E741
            del l, slot
            ctx.scr["xb"][...] = ctx.scr["res"][:, : ctx.g.H].astype(BF16)
            with ctx.stream.segment(lazy=True):
                return ctx.stream.dmatmul(self._weight_name, ctx.scr["xb"], ctx.g.H)

    recorded: list[tuple[int, bool]] = []
    orig_allreduce = AllReduceRing.allreduce

    def _spy_allreduce(self: Any, ar_slot: Any, part: Any, first: Any) -> Any:
        jax.debug.callback(
            lambda s, f: recorded.append((int(s), bool(f))),
            ar_slot,
            first,
        )
        return orig_allreduce(self, ar_slot, part, first)

    monkeypatch.setattr(AllReduceRing, "allreduce", _spy_allreduce)
    mesh = Mesh(np.array(jax.devices("cpu")[:R]), ("tp",))

    def _run(ms: ModelSpec) -> list[tuple[int, bool]]:
        recorded.clear()
        step_fn, info = kernel.make_step(mesh, ms, ex, donate_states=False)
        pos = jnp.zeros((B,), I32)
        hid = jnp.zeros((R * ex.M, width), BF16)
        weights = {k: jnp.zeros((R, *sh), dt) for k, (sh, dt) in info["wshape"].items()}
        out_hid, _ = step_fn(pos, hid, weights, {})
        jax.block_until_ready(out_hid)
        jax.effects_barrier()
        return list(recorded)

    # Two communicating HC slots with R=2, L=2 -> `_single_comm_slot` is False and
    # emit keeps each slot's fixed `ar_slot` with `first=(l == 0)`.
    g_inner_two = dataclasses.replace(g_inner, L=2)
    g_outer_two = dataclasses.replace(g_inner_two, H=width)
    blk0 = HCSublayer(
        _TinyLinear("hc_parity_lin0", "pl_w0"),
        inner_geometry=g_inner_two,
        nhc=nhc,
        lowrank=lr,
        mix=False,
        allreduce=True,
        ar_slot=0,
    )
    blk1 = HCSublayer(
        _TinyLinear("hc_parity_lin1", "pl_w1"),
        inner_geometry=g_inner_two,
        nhc=nhc,
        lowrank=lr,
        mix=False,
        allreduce=True,
        ar_slot=1,
    )
    ms_two = ModelSpec(
        "hc_two_comm",
        config=g_outer_two,
        layer_type=LayerType("lt", slots=(blk0, blk1)),
    )
    got_two = _run(ms_two)
    assert blk0._single_comm_slot is False
    assert blk1._single_comm_slot is False
    expected_two = [(0, True), (1, True), (0, False), (1, False)]
    assert sorted(got_two) == sorted(expected_two * R)

    # Single communicating HC slot with R=2, L=3 -> `ar_parity` passes `slot=l%2`
    # and `first=(l < 2)` to `AllReduceRing.allreduce`.
    hc_one = HCSublayer(
        _TinyLinear("hc_parity_lin", "pl_w1"),
        inner_geometry=g_inner,
        nhc=nhc,
        lowrank=lr,
        mix=False,
        allreduce=True,
        ar_slot=0,
    )
    ms_one = ModelSpec(
        "hc_one_comm",
        config=g_outer,
        layer_type=LayerType("lt", slots=(hc_one,)),
    )
    got_one = _run(ms_one)
    assert hc_one._single_comm_slot is True

    # Each of the R=2 ranks runs l=0, 1, 2 -> (0, True), (1, True), (0, False).
    expected_per_rank = [(0, True), (1, True), (0, False)]
    assert sorted(got_one) == sorted(expected_per_rank * R)
