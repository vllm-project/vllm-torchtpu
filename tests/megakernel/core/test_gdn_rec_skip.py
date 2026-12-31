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
"""Unit tests for pad-request recurrence skip (`gdn/recurrence.py`)."""

from __future__ import annotations

import dataclasses
import logging
from types import SimpleNamespace
from typing import Any, cast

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
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec, Tiles
from vllm_torchtpu.megakernel.core.modules.gdn import recurrence as gdn_rec
from vllm_torchtpu.megakernel.core.modules.gdn.conv import (
    conv_out_src,
    conv_step,
    gdn_in,
)
from vllm_torchtpu.megakernel.core.modules.gdn.params import GDNTunables, derive_params
from vllm_torchtpu.megakernel.core.modules.gdn.states import (
    gdn_init_logical_states,
    gdn_pack_logical_states,
    rec_in,
)
from vllm_torchtpu.megakernel.core.ops import BF16, F32, I32, round_up
from vllm_torchtpu.megakernel.core.planner import plan
from vllm_torchtpu.megakernel.core.spec import LayerType, ModelSpec, SmallField


def test_kern_rec_skip_tunable_default_off_and_gate(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gdn_rec, "_WARNED_KSKIP", set())
    tiles_off = Tiles()
    tiles_on = Tiles().with_modules({"gdn": {"kern_rec_skip": True}})
    assert not tiles_off.module("gdn").kern_rec_skip
    assert tiles_on.module("gdn").kern_rec_skip

    extra = {"live_rows": jnp.ones((16,), jnp.int32)}
    ctx_off = SimpleNamespace(
        ex=SimpleNamespace(live_rows=1, VER=True, resolved_tiles=tiles_off),
        extra=extra,
    )
    ctx_on = SimpleNamespace(
        ex=SimpleNamespace(live_rows=1, VER=True, resolved_tiles=tiles_on),
        extra=extra,
    )
    with caplog.at_level(logging.WARNING, logger=gdn_rec.__name__):
        assert not gdn_rec._kern_rec_skip_on(ctx_off)
        assert gdn_rec._kern_rec_skip_on(ctx_on)
        assert gdn_rec._kern_rec_skip_on(
            ctx_off, cast(Any, SimpleNamespace(kern_rec_skip=True))
        )
        assert not gdn_rec._kern_rec_skip_on(
            ctx_on, cast(Any, SimpleNamespace(kern_rec_skip=False))
        )
        assert not caplog.records

        # Requires live_rows == 1, VER == True, and "live_rows" in ctx.extra;
        # each unsatisfied combination logs a warning once and falls back.
        unsatisfied = [
            SimpleNamespace(
                ex=SimpleNamespace(live_rows=0, VER=True, resolved_tiles=tiles_on),
                extra=extra,
            ),
            SimpleNamespace(
                ex=SimpleNamespace(live_rows=1, VER=False, resolved_tiles=tiles_on),
                extra=extra,
            ),
            SimpleNamespace(
                ex=SimpleNamespace(live_rows=1, VER=True, resolved_tiles=tiles_on),
                extra={},
            ),
        ]
        for ctx in unsatisfied:
            assert not gdn_rec._kern_rec_skip_on(ctx)
        assert len(caplog.records) == 3
        assert all(
            "kern_rec_skip=True has no effect" in r.message for r in caplog.records
        )
        # Repeated call with the same unsatisfied condition does not re-warn.
        assert not gdn_rec._kern_rec_skip_on(unsatisfied[0])
        assert len(caplog.records) == 3


class _FakeGDNStream:
    def __init__(self, w_in_ref: Any, sm_lay: dict[str, tuple[int, int]]) -> None:
        self._w_in = w_in_ref
        self.sp = SimpleNamespace(lay=sm_lay)

    def dmatmul(self, kind: str, x_vmem: Any, n_cols: int) -> Any:
        assert kind == "lin_in"
        return x_vmem[...].astype(F32) @ self._w_in[0, :, :n_cols].astype(F32)


def _run_whole_state_verify(
    live_mask: jnp.ndarray, *, kern_rec_skip: bool, interpret: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Run whole-state verify (GCH=False, T=2, live_rows=1)."""
    g = FakeGeometry(
        L=2, att_every=2, H=256, KH=2, VH=2, KD=128, VD=128, NH=4, NKV=2, HD=128
    )
    tiles = dataclasses.replace(TINY_TILES, bank=256 << 10).with_modules(
        {"gdn": {"kern_rec_skip": kern_rec_skip}}
    )
    ex = ExecSpec(B=6, T=2, R=1, ctx=256, tiles=tiles, live_rows=1, interpret=interpret)

    class _GDNSmallMixer(FakeMixerModule):
        input_norm = None

        def smalls(self, g_cfg: Any, ex_cfg: ExecSpec) -> list[SmallField]:
            del ex_cfg
            qkv = 2 * g_cfg.KH * g_cfg.KD + g_cfg.VH * g_cfg.VD
            return [
                SmallField("conv", 4 * qkv),
                SmallField("alog", 128),
                SmallField("dtb", 128),
                SmallField("gnorm", g_cfg.VD),
            ]

    ms = ModelSpec(
        "gdn_rec_skip",
        config=g,
        layer_type=LayerType("lt", slots=(_GDNSmallMixer(), FakeFFNModule())),
    )
    p = plan(ms, ex)
    tt = GDNTunables(gdn_rows=0, gdn_bufs=1, kern_rec_skip=kern_rec_skip)
    gp = derive_params(
        g, ex, p, tt, "fake_gqa", gate="silu", in_scaled=False, out_scaled=False
    )
    assert not gp.GCH and gp.kern_rec_skip is kern_rec_skip

    cp = SimpleNamespace(plan=p, stream=SimpleNamespace(lay=p.smalls_layout), comm=None)
    scratch: dict[str, Any] = {
        "xb": pltpu.VMEM((ex.MB, gp.H), BF16),
        "ybuf": pltpu.VMEM((ex.MB, gp.NLI), F32),
        "mix": pltpu.VMEM((ex.MB, gp.Z), F32),
        "sm": pltpu.VMEM((1, 1, p.smalls_width), F32),
        "recb": pltpu.VMEM((ex.B * gp.vh, gp.KD, gp.VD), BF16),
        "sbuf": pltpu.VMEM((gp.vh, gp.KD, gp.VD), F32),
        "convb": pltpu.VMEM((ex.NS, gp.HR, gp.QKV), F32),
        "ub": pltpu.VMEM((ex.NS, round_up(ex.T, 8), gp.QKV), F32),
        "st_sem": pltpu.SemaphoreType.DMA((4,)),
        "rin_sem": pltpu.SemaphoreType.DMA((ex.NS,)),
    }
    s_names = list(scratch.keys())

    def body(
        x_ref,
        w_in_ref,
        sm_ref,
        conv_in_ref,
        rec_in_ref,
        live_ref,
        mix_out_ref,
        conv_out_ref,
        rec_out_ref,
        *scr_refs,
    ):
        scr = dict(zip(s_names, scr_refs))
        scr["xb"][...] = x_ref[...]
        scr["sm"][...] = sm_ref[...]
        # Pre-fill mix with non-zero sentinel so pad-row zeroing is exercised.
        scr["mix"][...] = jnp.full_like(scr["mix"][...], 7.0)
        ctx = MiniCtx(
            g=g,
            ex=ex,
            core_plan=cp,
            pos_ref=None,
            W={},
            ST={"conv": conv_in_ref, "rec": rec_in_ref},
            O={"conv_ckpt": conv_out_ref, "rec_ckpt": rec_out_ref},
            scr=scr,
            me=jnp.int32(0),
            stream=_FakeGDNStream(w_in_ref, p.smalls_layout),
            comm=None,
            extra={"live_rows": live_ref},
        )
        o = jnp.int32(0)
        slot = jnp.int32(0)
        ybuf = gdn_in(ctx, gp, o, slot)
        u = conv_step(ctx, gp, o, slot, ybuf)
        for d in rec_in(ctx, gp, o):
            d.wait()
        gdn_rec.gdn_rec(ctx, gp, u, ybuf, slot)
        rec_out_cp = pltpu.make_async_copy(
            scr["recb"], rec_out_ref.at[o], scr["st_sem"].at[3]
        )
        rec_out_cp.start()
        pltpu.make_async_copy(
            conv_out_src(ctx, gp),
            conv_out_ref.at[o],
            scr["st_sem"].at[2],
        ).wait()
        rec_out_cp.wait()
        mix_out_ref[...] = scr["mix"][...]

    call = pl.pallas_call(
        body,
        out_shape=[
            jax.ShapeDtypeStruct((ex.MB, gp.Z), F32),
            jax.ShapeDtypeStruct((1, ex.NS, gp.HR, gp.QKV), F32),
            jax.ShapeDtypeStruct((1, ex.B * gp.vh, gp.KD, gp.VD), BF16),
        ],
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        scratch_shapes=[scratch[k] for k in s_names],
        interpret=pltpu.InterpretParams() if interpret else False,
    )

    keys = jax.random.split(jax.random.PRNGKey(4742), 5)
    x_in = jax.random.normal(keys[0], (ex.MB, g.H), dtype=BF16) * 0.6
    w_in = jax.random.normal(keys[1], (1, g.H, gp.NLI), dtype=BF16) * 0.25
    sm = jnp.zeros((1, 1, p.smalls_width), dtype=F32)
    for fname, base in (("conv", 0.35), ("alog", -1.0), ("dtb", 0.2), ("gnorm", 1.2)):
        o_sm, w_sm = p.smalls_layout[fname]
        sm = sm.at[:, :, o_sm : o_sm + w_sm].set(base)
    sm = sm + jax.random.normal(keys[2], sm.shape, dtype=F32) * 0.05
    st_log = gdn_init_logical_states(keys[3], g, ex, n_layers=1, conv_taps=3)
    packed = gdn_pack_logical_states(st_log, g, ex, conv_taps=3)
    mix_out, _conv_out, rec_out = jax.jit(call)(
        x_in, w_in, sm, packed["conv"], packed["rec"], live_mask
    )
    return np.asarray(mix_out), np.asarray(rec_out[0])


def _assert_whole_state_verify(
    monkeypatch: pytest.MonkeyPatch, *, interpret: bool
) -> None:
    live_mask = jnp.array([1, 1, 0, 0, 1, 1], dtype=I32)
    all_live = jnp.ones((6,), dtype=I32)
    traces: list[tuple[int, int, int]] = []
    monkeypatch.setattr(gdn_rec, "GDN_KSKIP_TRACES", traces)
    mix_off, rec_off = _run_whole_state_verify(
        live_mask, kern_rec_skip=False, interpret=interpret
    )
    assert traces == []
    mix_on, rec_on = _run_whole_state_verify(
        live_mask, kern_rec_skip=True, interpret=interpret
    )
    assert traces == [(6, 2, 2)]
    mix_all, rec_all = _run_whole_state_verify(
        all_live, kern_rec_skip=True, interpret=interpret
    )

    # Live sequences 0 (rows 0..1) and 2 (rows 4..5) match skip-off (exact on
    # mix; <= 2 BF16 ULPs across 2 chained verify steps on rec checkpoints) and
    # match all-live skip-on bit-for-bit.
    for row in (0, 1, 4, 5):
        np.testing.assert_array_equal(mix_on[row], mix_off[row])
        np.testing.assert_array_equal(mix_on[row], mix_all[row])
        sl = slice(row * 2, (row + 1) * 2)
        np.testing.assert_array_equal(rec_on[sl], rec_all[sl])
        on_bits = rec_on[sl].view(np.uint16).astype(np.int32)
        off_bits = rec_off[sl].view(np.uint16).astype(np.int32)
        assert int(np.max(np.abs(on_bits - off_bits))) <= 2
    # Padded sequence 1 (rows 2..3): mix is zeroed and recurrence state is not
    # updated to match the skip-off recurrence output.
    np.testing.assert_array_equal(mix_on[2:4], np.zeros_like(mix_on[2:4]))
    assert not np.array_equal(rec_on[4:8], rec_off[4:8])


def test_kern_rec_skip_whole_state_verify_matches_skip_off_and_zeros_pad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interpreted whole-state verify (T=2, live/pad/live) matches skip-off on
    live rows, matches all-live skip-on bit-for-bit, zeroes padded mix, and
    skips padded recurrence updates."""
    _assert_whole_state_verify(monkeypatch, interpret=True)


@pytest.mark.tpu_test
def test_kern_rec_skip_whole_state_verify_on_tpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run pad-request recurrence skip on TPU (`interpret=False`)."""
    try:
        tpu_devs = jax.devices("tpu")
    except RuntimeError:
        tpu_devs = []
    if not tpu_devs:
        pytest.skip("TPU device required for interpret=False Pallas execution")
    with jax.default_device(tpu_devs[0]):
        _assert_whole_state_verify(monkeypatch, interpret=False)
