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
"""Unit tests for `modules/gdn/{states,conv,recurrence}` Pallas helpers."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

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
    MiniCtx,
)
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.core.modules.gdn.conv import conv_step, gdn_in
from vllm_torchtpu.megakernel.core.modules.gdn.params import (
    GDNParams,
    GDNTunables,
    derive_params,
)
from vllm_torchtpu.megakernel.core.modules.gdn.recurrence import (
    gdn_rec,
    gdn_rec_chunked,
)
from vllm_torchtpu.megakernel.core.modules.gdn.reference import gdn_reference
from vllm_torchtpu.megakernel.core.modules.gdn.states import (
    conv_out_src,
    gdn_accept,
    gdn_init_logical_states,
    gdn_next_logical_states,
    gdn_pack_logical_states,
    gdn_unpack_kernel_states,
    rec_drain,
    rec_in,
)
from vllm_torchtpu.megakernel.core.ops import BF16, F32, FP8, round_up
from vllm_torchtpu.megakernel.core.planner import plan
from vllm_torchtpu.megakernel.core.pool import (
    CacheExec,
    PoolBackend,
    PoolLayout,
    allocate_test_layout,
    states_to_pool,
)
from vllm_torchtpu.megakernel.core.spec import LayerType, ModelSpec, SmallField


def test_gdn_logical_state_pack_unpack_and_accept():
    """GDN state helpers pack/unpack rank-folded states and select accepted tokens."""
    g = FakeGeometry(
        L=2, att_every=2, H=256, KH=4, VH=4, KD=128, VD=128, NH=4, NKV=2, HD=128
    )
    ex_d = ExecSpec(B=4, T=1, R=2, ctx=256, tiles=TINY_TILES)
    st_d = gdn_init_logical_states(
        jax.random.PRNGKey(0), g, ex_d, n_layers=1, conv_taps=3
    )
    assert st_d["conv"].shape == (2, 1, 4, 3, 768)
    assert st_d["rec"].shape == (2, 1, 4, 2, 128, 128)
    packed_d = gdn_pack_logical_states(st_d, g, ex_d, conv_taps=3)
    unpacked_d = gdn_unpack_kernel_states(packed_d, g, ex_d, conv_taps=3)
    next_d = gdn_next_logical_states(unpacked_d, g, ex_d, conv_taps=3)
    np.testing.assert_allclose(next_d["conv"], st_d["conv"], rtol=0, atol=0)
    np.testing.assert_allclose(next_d["rec"], st_d["rec"], rtol=0, atol=0)

    ex_v = ExecSpec(B=8, T=4, R=2, ctx=256, tiles=TINY_TILES)
    st_v = gdn_init_logical_states(
        jax.random.PRNGKey(1), g, ex_v, n_layers=1, conv_taps=3
    )
    packed_v = gdn_pack_logical_states(st_v, g, ex_v, conv_taps=3)
    c_ckpt = jnp.arange(2 * 2 * 8 * 768, dtype=F32).reshape(2, 2, 8, 768)
    r_ckpt = jnp.arange(2 * (2 * 4 * 2) * 128 * 128, dtype=F32).astype(BF16)
    r_ckpt = r_ckpt.reshape(2, 2 * 4 * 2, 128, 128)
    r_ckpt_unflat = r_ckpt.reshape(2, 2, 4, 2, 128, 128)
    ckpts = {"conv_ckpt": c_ckpt, "rec_ckpt": r_ckpt}
    acc = jnp.array([2, 4], dtype=jnp.int32)
    accepted = gdn_accept(packed_v, ckpts, acc, T=4, vh=2, taps=3)
    np.testing.assert_array_equal(accepted["conv"][:, 0, :3], c_ckpt[:, 0, 2:5])
    np.testing.assert_array_equal(accepted["conv"][:, 1, :3], c_ckpt[:, 1, 4:7])
    acc_rec = accepted["rec"].reshape(2, 2, 2, 128, 128)
    np.testing.assert_array_equal(acc_rec[:, 0], r_ckpt_unflat[:, 0, 1])
    np.testing.assert_array_equal(acc_rec[:, 1], r_ckpt_unflat[:, 1, 3])

    # acc == 0 keeps the sequence's previous rec state
    acc_zero = jnp.array([0, 3], dtype=jnp.int32)
    accepted_z = gdn_accept(packed_v, ckpts, acc_zero, T=4, vh=2, taps=3)
    np.testing.assert_array_equal(accepted_z["conv"][:, 0, :3], c_ckpt[:, 0, 0:3])
    acc_z_rec = accepted_z["rec"].reshape(2, 2, 2, 128, 128)
    prev_rec = packed_v["rec"].reshape(2, 2, 2, 128, 128)
    np.testing.assert_array_equal(acc_z_rec[:, 0], prev_rec[:, 0])
    np.testing.assert_array_equal(acc_z_rec[:, 1], r_ckpt_unflat[:, 1, 2])

    # Unpadded 5-D logical layout infers `taps=3` when `taps=None`
    c_ckpt_5d = c_ckpt[:, None, :, :7, :]
    r_ckpt_5d = r_ckpt[:, None]
    accepted_5d = gdn_accept(
        st_v, {"conv_ckpt": c_ckpt_5d, "rec_ckpt": r_ckpt_5d}, acc, T=4, vh=2
    )
    np.testing.assert_array_equal(accepted_5d["conv"][:, 0, 0, :3], c_ckpt[:, 0, 2:5])
    acc_5d_rec = accepted_5d["rec"].reshape(2, 1, 2, 2, 128, 128)
    np.testing.assert_array_equal(acc_5d_rec[:, 0, 0], r_ckpt_unflat[:, 0, 1])
    np.testing.assert_array_equal(acc_5d_rec[:, 0, 1], r_ckpt_unflat[:, 1, 3])

    with pytest.raises(ValueError, match="requires explicit `taps`"):
        gdn_accept(packed_v, ckpts, acc, T=4, vh=2, taps=None)


def _gdn_core_scratch(gp: GDNParams, ex: ExecSpec, sm_width: int) -> dict[str, Any]:
    scr: dict[str, Any] = {
        "xb": pltpu.VMEM((ex.MB, gp.H), BF16),
        "ybuf": pltpu.VMEM((ex.MB, gp.NLI), F32),
        "mix": pltpu.VMEM((ex.MB, gp.Z), F32),
        "sm": pltpu.VMEM((1, 1, sm_width), F32),
        "recb": (
            pltpu.VMEM((gp.NRB, gp.CBV, gp.KD, gp.VD), BF16)
            if gp.GCH
            else pltpu.VMEM((ex.B * gp.vh, gp.KD, gp.VD), BF16)
        ),
        "sbuf": pltpu.VMEM((gp.vh, gp.KD, gp.VD), F32),
        "convb": pltpu.VMEM((ex.NS, gp.HR, gp.QKV) if ex.VER else (gp.CR, gp.QKV), F32),
        "st_sem": pltpu.SemaphoreType.DMA((4,)),
    }
    if ex.VER and not gp.GCH:
        scr["ub"] = pltpu.VMEM((ex.NS, round_up(ex.T, 8), gp.QKV), F32)
        scr["rin_sem"] = pltpu.SemaphoreType.DMA((ex.NS,))
    if gp.GCH:
        scr["rec_sem"] = pltpu.SemaphoreType.DMA((2, gp.NRB))
        if gp.GPR:
            scr["gpr_rec"] = pltpu.VMEM(
                (
                    gp.NRB,
                    gp.CB // ex.T,
                    gp.REC_PAGES,
                    *gp.pool_layout.kv_page_shape,
                ),
                FP8,
            )
            scr["gpr_conv"] = pltpu.VMEM(
                (ex.NS, gp.GCONV_ROWS, *gp.pool_layout.kv_page_shape[2:]), FP8
            )
            if not gp.conv_is_f32:
                scr["convb16"] = pltpu.VMEM((ex.NS, gp.HR, gp.QKV), BF16)
    return scr


class _FakeGDNStream:
    """Minimal stream stub providing `dmatmul` and `sp.lay` for GDN Pallas tests."""

    def __init__(self, w_in_ref: Any, lay: dict[str, tuple[int, int]]) -> None:
        self._w_in_ref = w_in_ref
        self.sp = SimpleNamespace(lay=lay)

    def dmatmul(self, kind: str, x_vmem: Any, n_cols: int) -> Any:
        assert kind == "lin_in"
        return x_vmem[...].astype(F32) @ self._w_in_ref[0, :, :n_cols].astype(F32)


def _run_gdn_pallas_case(
    *,
    T: int,
    B: int,
    chunked: bool,
    head_major: bool,
    gdn_bufs: int,
    gpr: bool = False,
    conv_dtype: Any = F32,
    vec_rec: bool = False,
    KH: int = 2,
    VH: int = 4,
    interpret: bool = True,
    seed: int | None = None,
) -> tuple[Any, Any, Any]:
    tiles = dataclasses.replace(
        TINY_TILES, bank=512 << 10, wide_rows=4 if chunked else 64
    )
    g = FakeGeometry(
        L=2 if gpr else 1,
        att_every=2 if gpr else 1,
        H=512,
        KH=KH,
        VH=VH,
        KD=128,
        VD=128,
        NH=2,
        NKV=1,
        HD=256,
    )
    pl_layout = None
    ex = ExecSpec(
        B=B,
        T=T,
        R=1,
        ctx=256,
        stack_e=True,
        tiles=tiles,
        interpret=interpret,
    )
    if gpr:
        pl_layout = PoolLayout(
            num_pools=1,
            slots_per_pool=1,
            kh=g.KH,
            vh=g.VH,
            rec_pages_per_slot=4,
            conv_pages_per_slot=1,
            conv_taps=3,
            conv_dtype=conv_dtype,
        )
        ex = dataclasses.replace(
            ex,
            cache=CacheExec(
                paged_kv=True,
                page_size=pl_layout.page_size,
                num_pages=pl_layout.min_num_pages(ex),
                pool_gather=True,
            ),
        )

    class _GDNSmallMixer(FakeMixerModule):
        input_norm = None

        def smalls(self, g: Any, ex: ExecSpec) -> list[SmallField]:
            del ex
            qkv = 2 * g.KH * g.KD + g.VH * g.VD
            return [
                SmallField("conv", 4 * qkv),
                SmallField("alog", 128),
                SmallField("dtb", 128),
                SmallField("gnorm", g.VD),
            ]

    ms = ModelSpec(
        "gdn_core",
        config=g,
        layer_type=LayerType("lt", slots=(_GDNSmallMixer(), FakeFFNModule())),
        cache_backend=(
            PoolBackend(
                layout=pl_layout,
                kernel_names=("gather_pool_states", "scatter_pool_states"),
            )
            if pl_layout is not None
            else None
        ),
    )
    p = plan(ms, ex)
    tt = GDNTunables(
        gdn_rows=8 if chunked else 0,
        gdn_bufs=gdn_bufs if chunked else 1,
        gdn_head_major=head_major,
        vec_rec=vec_rec,
    )
    gp = derive_params(
        g, ex, p, tt, "fake_gqa", gate="silu", in_scaled=False, out_scaled=False
    )
    assert (
        gp.GCH is chunked
        and gp.head_major is head_major
        and gp.GPR is gpr
        and gp.vec_rec is vec_rec
    )

    cp = SimpleNamespace(plan=p, stream=SimpleNamespace(lay=p.smalls_layout), comm=None)
    scratch = _gdn_core_scratch(gp, ex, p.smalls_width)
    s_names = list(scratch.keys())
    conv_out_key = "conv_ckpt" if ex.VER else "conv"
    rec_out_key = "rec_ckpt" if ex.VER else "rec"
    conv_out_dt = BF16 if (gp.GPR and not gp.conv_is_f32) else F32
    conv_sh = (1, ex.NS, gp.HR, gp.QKV) if ex.VER else (1, gp.CR, gp.QKV)
    rec_out_sh = (1, ex.B * gp.vh, gp.KD, gp.VD)

    if gpr:

        def pallas_body(
            x_ref,
            w_in_ref,
            sm_ref,
            pool_ref,
            ckpt_ref,
            roff_ref,
            mix_out_ref,
            conv_out_ref,
            rec_out_ref,
            *scr_refs,
        ):
            scr = dict(zip(s_names, scr_refs))
            scr["xb"][...] = x_ref[...]
            scr["sm"][...] = sm_ref[...]
            scr["mix"][...] = jnp.zeros_like(scr["mix"][...])
            st_refs = {"ckpt_indices": ckpt_ref, "read_offsets": roff_ref}
            out_refs = {conv_out_key: conv_out_ref, rec_out_key: rec_out_ref}
            fake_stream = _FakeGDNStream(w_in_ref, p.smalls_layout)
            ctx = MiniCtx(
                g=g,
                ex=ex,
                core_plan=cp,
                pos_ref=None,
                W={},
                ST=st_refs,
                O=out_refs,
                scr=scr,
                me=jnp.int32(0),
                stream=fake_stream,
                comm=None,
                raw_refs=[pool_ref],
            )
            o = jnp.int32(0)
            slot = jnp.int32(0)
            ybuf = gdn_in(ctx, gp, o, slot)
            conv_step(ctx, gp, o, slot, ybuf)
            gdn_rec_chunked(ctx, gp, o, slot)
            pltpu.make_async_copy(
                conv_out_src(ctx, gp),
                out_refs[conv_out_key].at[o],
                scr["st_sem"].at[2],
            ).wait()
            rec_drain(ctx, gp, o)
            mix_out_ref[...] = scr["mix"][...]

        in_specs = [
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ]
    else:

        def pallas_body(
            x_ref,
            w_in_ref,
            sm_ref,
            conv_in_ref,
            rec_in_ref,
            mix_out_ref,
            conv_out_ref,
            rec_out_ref,
            *scr_refs,
        ):
            scr = dict(zip(s_names, scr_refs))
            scr["xb"][...] = x_ref[...]
            scr["sm"][...] = sm_ref[...]
            scr["mix"][...] = jnp.zeros_like(scr["mix"][...])
            st_refs = {"conv": conv_in_ref, "rec": rec_in_ref}
            out_refs = {conv_out_key: conv_out_ref, rec_out_key: rec_out_ref}
            fake_stream = _FakeGDNStream(w_in_ref, p.smalls_layout)
            ctx = MiniCtx(
                g=g,
                ex=ex,
                core_plan=cp,
                pos_ref=None,
                W={},
                ST=st_refs,
                O=out_refs,
                scr=scr,
                me=jnp.int32(0),
                stream=fake_stream,
                comm=None,
            )
            o = jnp.int32(0)
            slot = jnp.int32(0)
            ybuf = gdn_in(ctx, gp, o, slot)
            u = conv_step(ctx, gp, o, slot, ybuf)
            if gp.GCH:
                gdn_rec_chunked(ctx, gp, o, slot)
            else:
                for d in rec_in(ctx, gp, o):
                    d.wait()
                gdn_rec(ctx, gp, u, ybuf, slot)
                pltpu.make_async_copy(
                    scr["recb"], out_refs[rec_out_key].at[o], scr["st_sem"].at[3]
                ).start()
            pltpu.make_async_copy(
                conv_out_src(ctx, gp),
                out_refs[conv_out_key].at[o],
                scr["st_sem"].at[2],
            ).wait()
            if gp.GCH:
                rec_drain(ctx, gp, o)
            else:
                pltpu.make_async_copy(
                    scr["recb"], out_refs[rec_out_key].at[o], scr["st_sem"].at[3]
                ).wait()
            mix_out_ref[...] = scr["mix"][...]

        in_specs = [
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ]

    call = pl.pallas_call(
        pallas_body,
        out_shape=[
            jax.ShapeDtypeStruct((ex.MB, gp.Z), F32),
            jax.ShapeDtypeStruct(conv_sh, conv_out_dt),
            jax.ShapeDtypeStruct(rec_out_sh, BF16),
        ],
        in_specs=in_specs,
        out_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        scratch_shapes=[scratch[k] for k in s_names],
        interpret=pltpu.InterpretParams() if interpret else False,
    )

    if seed is None:
        seed = 70 + T + B + int(head_major) + int(gpr)
    keys = jax.random.split(jax.random.PRNGKey(seed), 7)
    x_in = jax.random.normal(keys[0], (ex.MB, g.H), dtype=BF16) * 0.6
    w_in = jax.random.normal(keys[1], (1, g.H, gp.NLI), dtype=BF16) * 0.25
    w_out_eye = jnp.broadcast_to(jnp.eye(gp.Z, g.H, dtype=BF16), (1, gp.Z, g.H))
    sm = jnp.zeros((1, 1, p.smalls_width), dtype=F32)
    for fname, base in (("conv", 0.35), ("alog", -1.0), ("dtb", 0.2), ("gnorm", 1.2)):
        o_sm, w_sm = p.smalls_layout[fname]
        sm = sm.at[:, :, o_sm : o_sm + w_sm].set(base)
    sm = sm + jax.random.normal(keys[2], sm.shape, dtype=F32) * 0.05

    st_raw = gdn_init_logical_states(keys[3], g, ex, n_layers=1, conv_taps=3)
    st_log = {
        "conv": st_raw["conv"] * 8.0,
        "rec": (st_raw["rec"].astype(F32) * 8.0).astype(BF16),
    }

    if gpr:
        assert pl_layout is not None
        pt, ckpt, roff, _ = allocate_test_layout(pl_layout, ex)
        # Populate pool from st_log, then mark the last sequence inactive
        st_for_pool = {
            **st_log,
            "kc": jnp.zeros(
                (1, 1, ex.NS, ex.ctx, pl_layout.kvh, pl_layout.hd), dtype=FP8
            ),
            "vc": jnp.zeros(
                (1, 1, ex.NS, ex.ctx, pl_layout.kvh, pl_layout.hd), dtype=FP8
            ),
        }
        pools = states_to_pool(
            pl_layout, ex, st_for_pool, pt, ckpt[..., :1], jnp.maximum(roff, 0)
        )
        ckpt_masked = ckpt.at[:, -1, :].set(0)
        mix_out, conv_out, rec_out = jax.jit(call)(
            x_in, w_in, sm, pools[0], ckpt_masked, roff
        )
        conv_ref_in = (
            st_log["conv"].astype(BF16).astype(F32)
            if not gp.conv_is_f32
            else st_log["conv"]
        )
        st_ref_in = {
            "conv": conv_ref_in.at[:, :, -1].set(0.0),
            "rec": st_log["rec"].at[:, :, -1].set(0.0),
        }
    else:
        st_packed = gdn_pack_logical_states(st_log, g, ex, conv_taps=3)
        mix_out, conv_out, rec_out = jax.jit(call)(
            x_in, w_in, sm, st_packed["conv"], st_packed["rec"]
        )
        st_ref_in = st_log

    ref_params = {"lin_in": w_in, "lin_out": w_out_eye}
    for fname in ("conv", "alog", "dtb", "gnorm"):
        o_sm, w_sm = p.smalls_layout[fname]
        ref_params[fname] = sm[:, 0, o_sm : o_sm + w_sm]
    with jax.default_device(jax.devices("cpu")[0]):
        ref_out, ref_st = gdn_reference(ref_params, x_in[:B], st_ref_in, g=g, ex=ex)

    assert float(jnp.max(jnp.abs(ref_out))) >= 0.25
    assert float(jnp.max(jnp.abs(ref_st[rec_out_key][0].astype(F32)))) >= 0.25

    ref_conv = ref_st[conv_out_key][0]
    if conv_out_dt == BF16:
        ref_conv = ref_conv.astype(BF16)
    # `rec_out`, `mix_out`, and the newly projected `conv_out` rows
    # (`round_bf16(xb @ w_in)`) are quantized to BF16 (unit roundoff 2**-7 =
    # 7.8125e-3), so MXU vs CPU f32 matmuls or JIT-fused vs eager F32 reductions
    # before `round_bf16` can differ by 1-2 BF16 ULPs. Shifted (`T == 1`) or
    # gathered (`T > 1`) history rows are pure copies and must match bit-for-bit
    # (`rtol=0, atol=0`).
    bf16_2ulp = 2.0 * (2.0**-7)
    conv_new_rtol = 1e-5 if interpret else bf16_2ulp
    conv_new_atol = 1e-5 if interpret else 1e-3
    if T == 1:
        np.testing.assert_allclose(
            conv_out[0, : 2 * B].astype(F32),
            ref_conv[: 2 * B].astype(F32),
            rtol=0,
            atol=0,
        )
        np.testing.assert_allclose(
            conv_out[0, 2 * B :].astype(F32),
            ref_conv[2 * B :].astype(F32),
            rtol=conv_new_rtol,
            atol=conv_new_atol,
        )
    else:
        np.testing.assert_allclose(
            conv_out[0, :, :3].astype(F32),
            ref_conv[:, :3].astype(F32),
            rtol=0,
            atol=0,
        )
        np.testing.assert_allclose(
            conv_out[0, :, 3:].astype(F32),
            ref_conv[:, 3:].astype(F32),
            rtol=conv_new_rtol,
            atol=conv_new_atol,
        )
    np.testing.assert_allclose(
        mix_out[:B].astype(F32),
        ref_out[:, : gp.Z].astype(F32),
        rtol=bf16_2ulp,
        atol=1e-2,
    )
    np.testing.assert_allclose(
        rec_out[0].astype(F32),
        ref_st[rec_out_key][0].astype(F32),
        rtol=bf16_2ulp,
        atol=1e-2,
    )
    # Must-fail control: a dropped delta update (keeping initial rec state) must fail
    if T == 1:
        init_rec = st_ref_in["rec"][0, 0].reshape(B * gp.vh, gp.KD, gp.VD).astype(F32)
    else:
        init_rec = (
            jnp.repeat(st_ref_in["rec"][0, 0], T, axis=0)
            .reshape(B * gp.vh, gp.KD, gp.VD)
            .astype(F32)
        )
    assert not jnp.allclose(rec_out[0].astype(F32), init_rec, rtol=bf16_2ulp, atol=1e-2)
    return mix_out[:B], conv_out[0], rec_out[0]


@pytest.mark.parametrize(
    ("T", "B"), [(1, 8), (4, 8)], ids=["decode_t1_b8", "verify_t4_b8"]
)
def test_gdn_default_non_chunked_matches_chunked_bitwise(T: int, B: int) -> None:
    """Default (`vec_rec=False`) non-chunked `gdn_rec` matches default chunked
    `gdn_rec_chunked` (`head_major=False`) bit-for-bit on both `mix` and `rec`.

    Guards against regressions like #4742, where keeping the non-chunked state
    update in registers (`_head_update`) instead of staging it through F32
    `sbuf` drifted by 1 BF16 ULP from the chunked path and pre-#4742 output.
    """
    seed = 70 + T + B
    mix_rec, conv_rec, rec_rec = _run_gdn_pallas_case(
        T=T,
        B=B,
        chunked=False,
        head_major=False,
        gdn_bufs=1,
        vec_rec=False,
        interpret=True,
        seed=seed,
    )
    mix_ch, conv_ch, rec_ch = _run_gdn_pallas_case(
        T=T,
        B=B,
        chunked=True,
        head_major=False,
        gdn_bufs=2,
        vec_rec=False,
        interpret=True,
        seed=seed,
    )
    np.testing.assert_array_equal(np.asarray(mix_rec), np.asarray(mix_ch))
    np.testing.assert_array_equal(np.asarray(conv_rec), np.asarray(conv_ch))
    np.testing.assert_array_equal(
        np.asarray(rec_rec).view(np.uint16), np.asarray(rec_ch).view(np.uint16)
    )


@pytest.mark.parametrize(
    ("T", "B", "chunked", "head_major", "gdn_bufs"),
    [
        (1, 4, False, False, 1),
        (1, 16, True, False, 2),
        (4, 4, False, False, 1),
        (4, 8, True, False, 2),
        (4, 8, True, True, 2),
        (4, 20, True, False, 3),
        (4, 24, True, False, 2),
    ],
    ids=[
        "decode_t1_rec",
        "decode_t1_wide_chunked",
        "verify_t4_rec",
        "verify_t4_chunked",
        "verify_t4_chunked_head_major",
        "verify_t4_b20_multi_chunk_tail",
        "verify_t4_b24_ring_nrb2",
    ],
)
def test_gdn_pallas_core_conv_and_recurrence_match_reference(
    T: int, B: int, chunked: bool, head_major: bool, gdn_bufs: int
):
    """Execute `gdn_in`, `conv_step`, `gdn_rec`, and `gdn_rec_chunked` in Pallas."""
    _run_gdn_pallas_case(
        T=T,
        B=B,
        chunked=chunked,
        head_major=head_major,
        gdn_bufs=gdn_bufs,
        gpr=False,
        interpret=True,
    )


@pytest.mark.parametrize("conv_dtype", [BF16, F32], ids=["bf16_conv", "f32_conv"])
def test_gdn_pallas_core_gpr_gather_matches_reference(conv_dtype: Any):
    """Verify in-kernel gather (`GPR=True`) with bf16/f32 conv and an inactive seq."""
    _run_gdn_pallas_case(
        T=4,
        B=8,
        chunked=True,
        head_major=False,
        gdn_bufs=2,
        gpr=True,
        conv_dtype=conv_dtype,
        interpret=True,
    )


def test_gdn_rec_chunk_in_hook_and_rec_in_recb():
    """Verify `ST['rec_chunk_in']` (GCH=True) and `ST['rec_in_recb']` (GCH=False)."""
    from vllm_torchtpu.megakernel.core.modules.gdn.module import GDNModule

    g = FakeGeometry(
        L=1,
        att_every=1,
        H=512,
        KH=2,
        VH=4,
        KD=128,
        VD=128,
        NH=2,
        NKV=1,
        HD=256,
    )

    class _GDNSmallMixer(FakeMixerModule):
        input_norm = None

        def smalls(self, g: Any, ex: ExecSpec) -> list[SmallField]:
            del ex
            qkv = 2 * g.KH * g.KD + g.VH * g.VD
            return [
                SmallField("conv", 4 * qkv),
                SmallField("alog", 128),
                SmallField("dtb", 128),
                SmallField("gnorm", g.VD),
            ]

    # 1. Chunked `rec_chunk_in` hook: ST omits `rec`, hook copies from a custom ref.
    tiles_ch = dataclasses.replace(TINY_TILES, bank=512 << 10, wide_rows=4)
    ex_ch = ExecSpec(
        B=8, T=4, R=1, ctx=256, stack_e=True, tiles=tiles_ch, interpret=True
    )
    ms_ch = ModelSpec(
        "gdn_hook_ch",
        config=g,
        layer_type=LayerType("lt", slots=(_GDNSmallMixer(), FakeFFNModule())),
    )
    p_ch = plan(ms_ch, ex_ch)
    gp_ch = derive_params(
        g,
        ex_ch,
        p_ch,
        GDNTunables(gdn_rows=8, gdn_bufs=2),
        "fake_gqa",
        gate="silu",
        in_scaled=False,
        out_scaled=False,
    )
    assert gp_ch.GCH is True
    cp_ch = SimpleNamespace(
        plan=p_ch, stream=SimpleNamespace(lay=p_ch.smalls_layout), comm=None
    )
    scr_ch = _gdn_core_scratch(gp_ch, ex_ch, p_ch.smalls_width)
    sn_ch = list(scr_ch.keys())
    hook_calls: list[int] = []

    def body_hook_clean(
        x_ref,
        w_in_ref,
        sm_ref,
        conv_in_ref,
        custom_rec_ref,
        mix_out,
        conv_out,
        rec_out,
        *srefs,
    ):
        scr = dict(zip(sn_ch, srefs))
        scr["xb"][...] = x_ref[...]
        scr["sm"][...] = sm_ref[...]
        scr["mix"][...] = jnp.zeros_like(scr["mix"][...])

        def _chunk_hook(ctx_arg, gp_arg, o_idx, j_idx, s_idx, n_arg):
            hook_calls.append(1)
            ni = n_arg // ctx_arg.ex.T
            ri = (
                j_idx * (gp_arg.CBV // ctx_arg.ex.T)
                if isinstance(j_idx, int)
                else pl.multiple_of(
                    j_idx * (gp_arg.CBV // ctx_arg.ex.T), gp_arg.CBV // ctx_arg.ex.T
                )
            )
            return pltpu.make_async_copy(
                custom_rec_ref.at[o_idx, pl.ds(ri, ni)],
                ctx_arg.scr["recb"].at[s_idx, pl.ds(n_arg - ni, ni)],
                ctx_arg.scr["rec_sem"].at[0, s_idx],
            )

        out_refs = {"conv_ckpt": conv_out, "rec_ckpt": rec_out}
        ctx = MiniCtx(
            g=g,
            ex=ex_ch,
            core_plan=cp_ch,
            pos_ref=None,
            W={},
            ST={"conv": conv_in_ref, "rec_chunk_in": _chunk_hook},
            O=out_refs,
            scr=scr,
            me=jnp.int32(0),
            stream=_FakeGDNStream(w_in_ref, p_ch.smalls_layout),
            comm=None,
        )
        o_i32, sl_i32 = jnp.int32(0), jnp.int32(0)
        ybuf = gdn_in(ctx, gp_ch, o_i32, sl_i32)
        conv_step(ctx, gp_ch, o_i32, sl_i32, ybuf)
        gdn_rec_chunked(ctx, gp_ch, o_i32, sl_i32)
        pltpu.make_async_copy(
            conv_out_src(ctx, gp_ch), conv_out.at[o_i32], scr["st_sem"].at[2]
        ).wait()
        rec_drain(ctx, gp_ch, o_i32)
        mix_out[...] = scr["mix"][...]

    keys = jax.random.split(jax.random.PRNGKey(501), 6)
    x_in = jax.random.normal(keys[0], (ex_ch.MB, g.H), dtype=BF16) * 0.6
    w_in = jax.random.normal(keys[1], (1, g.H, gp_ch.NLI), dtype=BF16) * 0.25
    sm = jnp.zeros((1, 1, p_ch.smalls_width), dtype=F32)
    for fname, base in (("conv", 0.35), ("alog", -1.0), ("dtb", 0.2), ("gnorm", 1.2)):
        o_sm, w_sm = p_ch.smalls_layout[fname]
        sm = sm.at[:, :, o_sm : o_sm + w_sm].set(base)
    st_log = gdn_init_logical_states(keys[2], g, ex_ch, n_layers=1, conv_taps=3)
    st_log = {
        "conv": st_log["conv"] * 8.0,
        "rec": (st_log["rec"].astype(F32) * 8.0).astype(BF16),
    }
    st_packed = gdn_pack_logical_states(st_log, g, ex_ch, conv_taps=3)

    call_ch = pl.pallas_call(
        body_hook_clean,
        out_shape=[
            jax.ShapeDtypeStruct((ex_ch.MB, gp_ch.Z), F32),
            jax.ShapeDtypeStruct((1, ex_ch.NS, gp_ch.HR, gp_ch.QKV), F32),
            jax.ShapeDtypeStruct((1, ex_ch.B * gp_ch.vh, gp_ch.KD, gp_ch.VD), BF16),
        ],
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        scratch_shapes=[scr_ch[k] for k in sn_ch],
        interpret=pltpu.InterpretParams(),
    )
    mix_ch, _, rec_ch = jax.jit(call_ch)(
        x_in, w_in, sm, st_packed["conv"], st_packed["rec"]
    )
    assert len(hook_calls) > 0
    ref_params = {
        "lin_in": w_in,
        "lin_out": jnp.broadcast_to(
            jnp.eye(gp_ch.Z, g.H, dtype=BF16), (1, gp_ch.Z, g.H)
        ),
    }
    for fname in ("conv", "alog", "dtb", "gnorm"):
        o_sm, w_sm = p_ch.smalls_layout[fname]
        ref_params[fname] = sm[:, 0, o_sm : o_sm + w_sm]
    ref_out, ref_st = gdn_reference(ref_params, x_in[: ex_ch.B], st_log, g=g, ex=ex_ch)
    np.testing.assert_allclose(mix_ch[: ex_ch.B], ref_out, rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(
        rec_ch[0].astype(F32), ref_st["rec_ckpt"][0].astype(F32), rtol=2e-2, atol=2e-2
    )

    # 2. Non-chunked `ST["rec_in_recb"] = True` through `GDNModule.emit`:
    # `ST` has NO `"rec"` entry; `scr["recb"]` is pre-populated before `emit`.
    tiles_nc = dataclasses.replace(TINY_TILES, bank=512 << 10, wide_rows=64)
    ex_nc = ExecSpec(
        B=4, T=1, R=1, ctx=256, stack_e=True, tiles=tiles_nc, interpret=True
    )
    gdn_mod = GDNModule(weight_dtypes={"lin_in": "bf16", "lin_out": "bf16"})
    ms_nc = ModelSpec(
        "gdn_recb", config=g, layer_type=LayerType("lt", slots=(gdn_mod,))
    )
    p_nc = plan(ms_nc, ex_nc)
    gp_nc = p_nc.module_params["gdn"]
    assert gp_nc.GCH is False
    cp_nc = SimpleNamespace(
        plan=p_nc,
        stream=SimpleNamespace(lay=p_nc.smalls_layout, module_ord=lambda lyr, n: lyr),
        comm=None,
        module=p_nc.module_params.__getitem__,
    )
    scr_nc = {
        "xb": pltpu.VMEM((ex_nc.MB, g.H), BF16),
        "xb2": pltpu.VMEM((ex_nc.MB, gp_nc.Z), BF16),
        "ybuf": pltpu.VMEM((ex_nc.MB, gp_nc.NLI), F32),
        "mix": pltpu.VMEM((ex_nc.MB, gp_nc.Z), F32),
        "sm": pltpu.VMEM((1, 1, p_nc.smalls_width), F32),
        **gdn_mod.scratch(g, ex_nc, p_nc),
    }
    sn_nc = list(scr_nc.keys())

    class _GDNModStream:
        def __init__(self, w_in_r, w_out_r, sp):
            self._w_in = w_in_r
            self._w_out = w_out_r
            self.sp = sp

        def segment(self, *, lazy: bool = False):
            del lazy
            import contextlib

            return contextlib.nullcontext()

        def dmatmul(self, kind: str, x_vmem: Any, n_cols: int) -> Any:
            w = self._w_in if kind == "lin_in" else self._w_out
            return x_vmem[...].astype(F32) @ w[0, :, :n_cols].astype(F32)

    def body_recb(
        x_ref,
        w_in_ref,
        w_out_ref,
        sm_ref,
        conv_in_ref,
        rec_init_ref,
        part_out,
        conv_out,
        rec_out,
        *srefs,
    ):
        scr = dict(zip(sn_nc, srefs))
        scr["xb"][...] = x_ref[...]
        scr["sm"][...] = sm_ref[...]
        scr["mix"][...] = jnp.zeros_like(scr["mix"][...])
        pltpu.sync_copy(rec_init_ref.at[0], scr["recb"])
        ctx = MiniCtx(
            g=g,
            ex=ex_nc,
            core_plan=cp_nc,
            pos_ref=None,
            W={},
            ST={"conv": conv_in_ref, "rec_in_recb": True},
            O={"conv": conv_out, "rec": rec_out},
            scr=scr,
            me=jnp.int32(0),
            stream=_GDNModStream(w_in_ref, w_out_ref, cp_nc.stream),
            comm=None,
        )
        part_out[...] = gdn_mod.emit(ctx, jnp.int32(0), jnp.int32(0))
        pltpu.make_async_copy(
            conv_out_src(ctx, gp_nc), conv_out.at[0], scr["st_sem"].at[2]
        ).wait()
        pltpu.make_async_copy(scr["recb"], rec_out.at[0], scr["st_sem"].at[3]).wait()

    x_nc = jax.random.normal(keys[3], (ex_nc.MB, g.H), dtype=BF16) * 0.6
    w_in_nc = jax.random.normal(keys[4], (1, g.H, gp_nc.NLI), dtype=BF16) * 0.25
    w_out_nc = jnp.broadcast_to(jnp.eye(gp_nc.Z, g.H, dtype=BF16), (1, gp_nc.Z, g.H))
    sm_nc = jnp.zeros((1, 1, p_nc.smalls_width), dtype=F32)
    for fname, base in (("conv", 0.35), ("alog", -1.0), ("dtb", 0.2), ("gnorm", 1.2)):
        o_sm, w_sm = p_nc.smalls_layout[fname]
        sm_nc = sm_nc.at[:, :, o_sm : o_sm + w_sm].set(base)
    st_nc = gdn_init_logical_states(keys[5], g, ex_nc, n_layers=1, conv_taps=3)
    st_nc = {
        "conv": st_nc["conv"] * 8.0,
        "rec": (st_nc["rec"].astype(F32) * 8.0).astype(BF16),
    }
    st_nc_p = gdn_pack_logical_states(st_nc, g, ex_nc, conv_taps=3)

    call_nc = pl.pallas_call(
        body_recb,
        out_shape=[
            jax.ShapeDtypeStruct((ex_nc.MB, g.H), F32),
            jax.ShapeDtypeStruct((1, gp_nc.CR, gp_nc.QKV), F32),
            jax.ShapeDtypeStruct((1, ex_nc.B * gp_nc.vh, gp_nc.KD, gp_nc.VD), BF16),
        ],
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        scratch_shapes=[scr_nc[k] for k in sn_nc],
        interpret=pltpu.InterpretParams(),
    )
    part_nc, _, rec_nc = jax.jit(call_nc)(
        x_nc, w_in_nc, w_out_nc, sm_nc, st_nc_p["conv"], st_nc_p["rec"]
    )
    ref_params_nc = {"lin_in": w_in_nc, "lin_out": w_out_nc}
    for fname in ("conv", "alog", "dtb", "gnorm"):
        o_sm, w_sm = p_nc.smalls_layout[fname]
        ref_params_nc[fname] = sm_nc[:, 0, o_sm : o_sm + w_sm]
    ref_out_nc, ref_st_nc = gdn_reference(
        ref_params_nc, x_nc[: ex_nc.B], st_nc, g=g, ex=ex_nc
    )
    np.testing.assert_allclose(part_nc[: ex_nc.B], ref_out_nc, rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(
        rec_nc[0].astype(F32), ref_st_nc["rec"][0].astype(F32), rtol=2e-2, atol=2e-2
    )


def test_gdn_rec_in_recb_multilayer_no_deadlock():
    """Verify 2-layer `rec_in_recb=True, GCH=False` avoids `st_sem[3]` deadlock."""
    from vllm_torchtpu.megakernel.core.modules.gdn.module import GDNModule

    g = FakeGeometry(
        L=2,
        att_every=1,
        H=512,
        KH=2,
        VH=4,
        KD=128,
        VD=128,
        NH=2,
        NKV=1,
        HD=256,
    )
    tiles = dataclasses.replace(TINY_TILES, bank=512 << 10, wide_rows=64)
    ex = ExecSpec(B=4, T=1, R=1, ctx=256, stack_e=True, tiles=tiles, interpret=True)
    gdn_mod = GDNModule(weight_dtypes={"lin_in": "bf16", "lin_out": "bf16"})
    ms = ModelSpec(
        "gdn_recb_l2", config=g, layer_type=LayerType("lt", slots=(gdn_mod,))
    )
    p = plan(ms, ex)
    gp = p.module_params["gdn"]
    assert gp.GCH is False
    assert gp.NGDN == 2

    cp = SimpleNamespace(
        plan=p,
        stream=SimpleNamespace(lay=p.smalls_layout, module_ord=lambda lyr, n: lyr),
        comm=None,
        module=p.module_params.__getitem__,
    )
    scr_spec = {
        "xb": pltpu.VMEM((ex.MB, g.H), BF16),
        "xb2": pltpu.VMEM((ex.MB, gp.Z), BF16),
        "ybuf": pltpu.VMEM((ex.MB, gp.NLI), F32),
        "mix": pltpu.VMEM((ex.MB, gp.Z), F32),
        "sm": pltpu.VMEM((2, 1, p.smalls_width), F32),
        **gdn_mod.scratch(g, ex, p),
    }
    s_names = list(scr_spec.keys())

    class _GDNLayerStream:
        def __init__(self, w_in_r: Any, w_out_r: Any, sp: Any) -> None:
            self._w_in = w_in_r
            self._w_out = w_out_r
            self.sp = sp
            self.cur_layer: Any = jnp.int32(0)

        def segment(self, *, lazy: bool = False):
            del lazy
            import contextlib

            return contextlib.nullcontext()

        def dmatmul(self, kind: str, x_vmem: Any, n_cols: int) -> Any:
            w = self._w_in if kind == "lin_in" else self._w_out
            return x_vmem[...].astype(F32) @ w[self.cur_layer, :, :n_cols].astype(F32)

    def body_l2(
        x_ref,
        w_in_ref,
        w_out_ref,
        sm_ref,
        conv_in_ref,
        rec_init_ref,
        part_out,
        conv_out,
        rec_out,
        *srefs,
    ):
        scr = dict(zip(s_names, srefs))
        scr["sm"][...] = sm_ref[...]
        scr["mix"][...] = jnp.zeros_like(scr["mix"][...])
        stream = _GDNLayerStream(w_in_ref, w_out_ref, cp.stream)
        ctx = MiniCtx(
            g=g,
            ex=ex,
            core_plan=cp,
            pos_ref=None,
            W={},
            ST={"conv": conv_in_ref, "rec_in_recb": True},
            O={"conv": conv_out, "rec": rec_out},
            scr=scr,
            me=jnp.int32(0),
            stream=stream,
            comm=None,
        )
        for lyr in range(2):
            o = jnp.int32(lyr)
            stream.cur_layer = o
            scr["xb"][...] = x_ref[lyr]
            if lyr > 0:
                # Pool reader drains layer `lyr - 1`'s `recb -> O["rec"]` write before
                # overwriting `recb`; `gdn_in` must NOT wait `st_sem[3]` a second time.
                pltpu.make_async_copy(
                    scr["recb"], rec_out.at[0], scr["st_sem"].at[3]
                ).wait()
            pltpu.sync_copy(rec_init_ref.at[lyr], scr["recb"])
            part_out[lyr] = gdn_mod.emit(ctx, o, o)
        gdn_mod.epilogue(ctx)

    keys = jax.random.split(jax.random.PRNGKey(612), 6)
    x_in = jax.random.normal(keys[0], (2, ex.MB, g.H), dtype=BF16) * 0.6
    w_in = jax.random.normal(keys[1], (2, g.H, gp.NLI), dtype=BF16) * 0.25
    w_out = jnp.broadcast_to(jnp.eye(gp.Z, g.H, dtype=BF16), (2, gp.Z, g.H))
    sm = jnp.zeros((2, 1, p.smalls_width), dtype=F32)
    for fname, base in (("conv", 0.35), ("alog", -1.0), ("dtb", 0.2), ("gnorm", 1.2)):
        o_sm, w_sm = p.smalls_layout[fname]
        sm = sm.at[:, :, o_sm : o_sm + w_sm].set(base)
    sm = sm + jax.random.normal(keys[2], sm.shape, dtype=F32) * 0.05
    st_log = gdn_init_logical_states(keys[3], g, ex, n_layers=2, conv_taps=3)
    st_log = {
        "conv": st_log["conv"] * 8.0,
        "rec": (st_log["rec"].astype(F32) * 8.0).astype(BF16),
    }
    st_p = gdn_pack_logical_states(st_log, g, ex, conv_taps=3)

    call = pl.pallas_call(
        body_l2,
        out_shape=[
            jax.ShapeDtypeStruct((2, ex.MB, g.H), F32),
            jax.ShapeDtypeStruct((2, gp.CR, gp.QKV), F32),
            jax.ShapeDtypeStruct((2, ex.B * gp.vh, gp.KD, gp.VD), BF16),
        ],
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        scratch_shapes=[scr_spec[k] for k in s_names],
        interpret=pltpu.InterpretParams(),
    )
    part_out, conv_out, rec_out = jax.jit(call)(
        x_in, w_in, w_out, sm, st_p["conv"], st_p["rec"]
    )
    for lyr in range(2):
        ref_params = {"lin_in": w_in[lyr : lyr + 1], "lin_out": w_out[lyr : lyr + 1]}
        for fname in ("conv", "alog", "dtb", "gnorm"):
            o_sm, w_sm = p.smalls_layout[fname]
            ref_params[fname] = sm[lyr : lyr + 1, 0, o_sm : o_sm + w_sm]
        st_l = {
            "conv": st_log["conv"][:, lyr : lyr + 1],
            "rec": st_log["rec"][:, lyr : lyr + 1],
        }
        ref_out, ref_st = gdn_reference(ref_params, x_in[lyr, : ex.B], st_l, g=g, ex=ex)
        np.testing.assert_allclose(part_out[lyr, : ex.B], ref_out, rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(
            conv_out[lyr].astype(F32),
            ref_st["conv"][0].astype(F32),
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            rec_out[lyr].astype(F32),
            ref_st["rec"][0].astype(F32),
            rtol=2e-2,
            atol=2e-2,
        )


@pytest.mark.parametrize(
    ("T", "B", "chunked", "head_major", "gdn_bufs", "KH", "VH"),
    [
        (1, 8, False, False, 1, 2, 4),
        (1, 16, True, False, 2, 2, 4),
        (1, 16, True, True, 2, 2, 4),
        (4, 8, False, False, 1, 2, 4),
        (4, 8, True, False, 2, 2, 4),
        (4, 16, True, False, 2, 2, 4),
        (4, 16, True, True, 2, 2, 4),
        (2, 16, True, True, 2, 2, 4),
        (4, 8, True, True, 2, 1, 2),
        (4, 20, True, False, 3, 2, 4),
    ],
    ids=[
        "vec_rec_t1_whole",
        "vec_rec_t1_chunked",
        "vec_rec_t1_chunked_head_major",
        "vec_rec_t4_whole",
        "vec_rec_t4_chunked_ns2",
        "vec_rec_t4_chunked",
        "vec_rec_t4_chunked_head_major",
        "vec_rec_t2_chunked_head_major_vh_gt_t",
        "vec_rec_t4_chunked_head_major_t_gt_vh",
        "vec_rec_t4_chunked_tail",
    ],
)
def test_gdn_vec_rec_matches_reference(
    T: int, B: int, chunked: bool, head_major: bool, gdn_bufs: int, KH: int, VH: int
):
    """Verify `GDNTunables.vec_rec=True` matches `gdn_reference` across paths."""
    _run_gdn_pallas_case(
        T=T,
        B=B,
        chunked=chunked,
        head_major=head_major,
        gdn_bufs=gdn_bufs,
        vec_rec=True,
        KH=KH,
        VH=VH,
        interpret=True,
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    (
        "T",
        "B",
        "chunked",
        "head_major",
        "gdn_bufs",
        "gpr",
        "conv_dtype",
        "vec_rec",
        "KH",
        "VH",
    ),
    [
        (1, 4, False, False, 1, False, F32, False, 2, 4),
        (4, 4, False, False, 1, False, F32, False, 2, 4),
        (1, 16, True, False, 2, False, F32, False, 2, 4),
        (4, 8, True, True, 2, False, F32, False, 2, 4),
        (4, 16, True, False, 2, False, F32, False, 2, 4),
        (4, 16, True, False, 2, True, BF16, False, 2, 4),
        (4, 16, True, False, 2, True, F32, False, 2, 4),
        (1, 8, False, False, 1, False, F32, True, 2, 4),
        (4, 8, False, False, 1, False, F32, True, 2, 4),
        (4, 16, True, False, 2, False, F32, True, 2, 4),
        (4, 16, True, True, 2, False, F32, True, 2, 4),
        (2, 16, True, True, 2, False, F32, True, 2, 4),
        (4, 8, True, True, 2, False, F32, True, 1, 2),
    ],
    ids=[
        "tpu_decode_t1_rec",
        "tpu_verify_t4_rec",
        "tpu_decode_t1_wide_chunked",
        "tpu_verify_t4_chunked_head_major",
        "tpu_chunked_hbm",
        "tpu_gpr_bf16_conv",
        "tpu_gpr_f32_conv",
        "tpu_vec_rec_t1_whole",
        "tpu_vec_rec_t4_whole",
        "tpu_vec_rec_t4_chunked",
        "tpu_vec_rec_t4_chunked_head_major",
        "tpu_vec_rec_t2_chunked_head_major_vh_gt_t",
        "tpu_vec_rec_t4_chunked_head_major_t_gt_vh",
    ],
)
def test_gdn_pallas_core_on_tpu(
    T: int,
    B: int,
    chunked: bool,
    head_major: bool,
    gdn_bufs: int,
    gpr: bool,
    conv_dtype: Any,
    vec_rec: bool,
    KH: int,
    VH: int,
):
    """Run GDN Pallas conv and recurrence paths on TPU (`interpret=False`)."""
    try:
        tpu_devs = jax.devices("tpu")
    except RuntimeError:
        tpu_devs = []
    if not tpu_devs:
        pytest.skip("TPU device required for interpret=False Pallas execution")
    with jax.default_device(tpu_devs[0]):
        _run_gdn_pallas_case(
            T=T,
            B=B,
            chunked=chunked,
            head_major=head_major,
            gdn_bufs=gdn_bufs,
            gpr=gpr,
            conv_dtype=conv_dtype,
            vec_rec=vec_rec,
            KH=KH,
            VH=VH,
            interpret=False,
        )
