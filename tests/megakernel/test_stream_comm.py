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
"""Unit tests executing `TwoRing` and `AllReduceRing` in Pallas `interpret=True`."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from tests.megakernel.megakernel_helpers import TINY_TILES, FakeGeometry
from vllm_torchtpu.megakernel import comm, planner, stream, vmem
from vllm_torchtpu.megakernel.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.ops import BF16, F32, I32, rnd
from vllm_torchtpu.megakernel.spec import (
    Block,
    LayerType,
    ModelSpec,
    SwitchSlot,
    WeightDecl,
)


class _TwoTileBlock(Block):
    """Minimal block declaring two static streamed weights for `TwoRing` testing."""

    name = "two_tile"
    reduction = "allreduce"

    def weights(self, g: FakeGeometry, ex: ExecSpec) -> list[WeightDecl]:
        return [
            WeightDecl("w1", K=256, N=128, dtype=BF16, stream_ring="static"),
            WeightDecl("w2", K=128, N=256, dtype=BF16, stream_ring="static"),
        ]

    def shared_widths(self, g: FakeGeometry, ex: ExecSpec) -> dict[str, int]:
        return {"acc": 256, "xb2": 128}


class _AltTileBlock(Block):
    """Alternate branch block for testing hybrid `SwitchSlot` prefetch in `TwoRing`."""

    name = "alt_tile"
    reduction = "allreduce"

    def weights(self, g: FakeGeometry, ex: ExecSpec) -> list[WeightDecl]:
        return [
            WeightDecl("w_alt", K=256, N=256, dtype=BF16, stream_ring="static"),
        ]

    def shared_widths(self, g: FakeGeometry, ex: ExecSpec) -> dict[str, int]:
        return {"acc": 256}


def test_tworing_stream_and_lazy_segment_in_pallas():
    """Execute `TwoRing` (`fetch`, `begin_layer`, `segment`, `dmatmul`) in Pallas."""
    # bank=64 KiB: w1 (256x128 bf16) and w2 (128x256 bf16) are 1 tile each
    tiles = dataclasses.replace(TINY_TILES, bank=64 << 10, nbd=4)
    ex = ExecSpec(B=4, T=1, R=1, ctx=128, tiles=tiles, interpret=True)
    g = FakeGeometry(L=2, H=256)
    ms = ModelSpec(
        "tworing_test", config=g, layer_type=LayerType("lt", slots=(_TwoTileBlock(),))
    )
    cp, scratch = vmem.build_scratch(ms, ex)
    sp = cp.stream
    assert sp.nt["w1"] == 1 and sp.nt["w2"] == 1
    assert sp.T_TOTAL == 2 * (1 + 1)

    s_names = list(scratch.keys())

    def pallas_body(x_ref, w1_ref, w2_ref, out_ref, *scr_refs):
        scr = dict(zip(s_names, scr_refs))
        ring = stream.TwoRing(
            sp, {"w1": w1_ref, "w2": w2_ref}, scr, jnp.int32(0), interpret=True
        )
        for i in range(sp.NBD):
            ring.fetch(jnp.int32(i))

        scr["xb"][...] = x_ref[...].astype(BF16)

        def layer_fn(lyr, _):
            ring.begin_layer(lyr)
            with ring.segment(lazy=True):
                h = ring.dmatmul("w1", scr["xb"], 128)
                scr["xb2"][:, :128] = h.astype(BF16)
                y = ring.dmatmul("w2", scr["xb2"], 256)
            scr["xb"][...] = (scr["xb"][...].astype(F32) + y).astype(BF16)
            return 0

        lax.fori_loop(0, g.L, layer_fn, 0)
        out_ref[...] = scr["xb"][...].astype(F32)

    wsh = planner.weight_shapes(ms, ex, cp.plan)
    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(0), 3)
    x = jax.random.normal(k0, (ex.MB, 256), dtype=BF16)
    w1_full = jax.random.normal(k1, (g.L, 256, 128), dtype=BF16) * 0.1
    w2_full = jax.random.normal(k2, (g.L, 128, 256), dtype=BF16) * 0.1
    w1_tiled = w1_full.reshape(wsh["w1"][0])
    w2_tiled = w2_full.reshape(wsh["w2"][0])

    call = pl.pallas_call(
        pallas_body,
        out_shape=jax.ShapeDtypeStruct((ex.MB, 256), F32),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[scratch[k] for k in s_names],
        interpret=pltpu.InterpretParams(),
    )
    out = jax.jit(call)(x, w1_tiled, w2_tiled)

    # Pure-JAX reference
    ref = x.astype(F32)
    for lyr in range(g.L):
        h = (
            (ref.astype(BF16).astype(F32) @ w1_full[lyr].astype(F32))
            .astype(BF16)
            .astype(F32)
        )
        y = h @ w2_full[lyr].astype(F32)
        ref = (ref.astype(BF16).astype(F32) + y).astype(BF16).astype(F32)

    assert jnp.allclose(out, ref, atol=1e-2, rtol=1e-2)


def test_tworing_hybrid_switch_slot_in_pallas():
    """Verify `TwoRing.fetch` and `cond_branches` decode a 2-branch `SwitchSlot`."""
    tiles = dataclasses.replace(TINY_TILES, bank=64 << 10, nbd=4)
    ex = ExecSpec(B=4, T=1, R=1, ctx=128, tiles=tiles, interpret=True)
    g = FakeGeometry(L=2, att_every=2, H=256)
    sw = SwitchSlot(
        "mixer", branches=(_AltTileBlock(), _TwoTileBlock()), branch_counts=(1, 1)
    )
    ms = ModelSpec("hybrid_tworing", config=g, layer_type=LayerType("lt", slots=(sw,)))
    cp, scratch = vmem.build_scratch(ms, ex)
    sp = cp.stream
    s_names = list(scratch.keys())

    def pallas_body(x_ref, w_alt_ref, w1_ref, w2_ref, out_ref, *scr_refs):
        scr = dict(zip(s_names, scr_refs))
        W = {"w_alt": w_alt_ref, "w1": w1_ref, "w2": w2_ref}
        ring = stream.TwoRing(sp, W, scr, jnp.int32(0), interpret=True)
        for i in range(sp.NBD):
            ring.fetch(jnp.int32(i))

        scr["xb"][...] = x_ref[...].astype(BF16)

        def layer_fn(lyr, _):
            ring.begin_layer(lyr)

            def b0():
                with ring.segment(lazy=False):
                    return ring.dmatmul("w_alt", scr["xb"], 256)

            def b1():
                with ring.segment(lazy=False):
                    h = ring.dmatmul("w1", scr["xb"], 128)
                    scr["xb2"][:, :128] = h.astype(BF16)
                    return ring.dmatmul("w2", scr["xb2"], 256)

            y = ring.cond_branches(lyr % 2 == 0, b0, b1)
            scr["xb"][...] = (scr["xb"][...].astype(F32) + y).astype(BF16)
            return 0

        lax.fori_loop(0, g.L, layer_fn, 0)
        out_ref[...] = scr["xb"][...].astype(F32)

    wsh = planner.weight_shapes(ms, ex, cp.plan)
    k0, k1, k2, k3 = jax.random.split(jax.random.PRNGKey(7), 4)
    x = jax.random.normal(k0, (ex.MB, 256), dtype=BF16)
    w_alt_full = jax.random.normal(k1, (1, 256, 256), dtype=BF16) * 0.1
    w1_full = jax.random.normal(k2, (1, 256, 128), dtype=BF16) * 0.1
    w2_full = jax.random.normal(k3, (1, 128, 256), dtype=BF16) * 0.1

    call = pl.pallas_call(
        pallas_body,
        out_shape=jax.ShapeDtypeStruct((ex.MB, 256), F32),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[scratch[k] for k in s_names],
        interpret=pltpu.InterpretParams(),
    )
    out = jax.jit(call)(
        x,
        w_alt_full.reshape(wsh["w_alt"][0]),
        w1_full.reshape(wsh["w1"][0]),
        w2_full.reshape(wsh["w2"][0]),
    )

    # Layer 0 runs _AltTileBlock; Layer 1 runs _TwoTileBlock
    ref = x.astype(F32)
    y0 = ref.astype(BF16).astype(F32) @ w_alt_full[0].astype(F32)
    ref = (ref + y0).astype(BF16).astype(F32)
    h1 = (ref @ w1_full[0].astype(F32)).astype(BF16).astype(F32)
    y1 = h1 @ w2_full[0].astype(F32)
    ref = (ref + y1).astype(BF16).astype(F32)

    assert jnp.allclose(out, ref, atol=1e-2, rtol=1e-2)


def test_tworing_consumption_order_and_nesting_guards():
    """Verify `TwoRing` rejects out-of-order `dmatmul` calls and nested `segment()`."""
    tiles = dataclasses.replace(TINY_TILES, bank=64 << 10, nbd=4)
    ex = ExecSpec(B=4, T=1, R=1, ctx=128, tiles=tiles, interpret=True)
    g = FakeGeometry(L=2, H=256)
    ms = ModelSpec(
        "guard_test", config=g, layer_type=LayerType("lt", slots=(_TwoTileBlock(),))
    )
    cp, scratch = vmem.build_scratch(ms, ex)
    sp = cp.stream
    s_names = list(scratch.keys())

    def bad_order_body(x_ref, w1_ref, w2_ref, out_ref, *scr_refs):
        scr = dict(zip(s_names, scr_refs))
        ring = stream.TwoRing(
            sp, {"w1": w1_ref, "w2": w2_ref}, scr, jnp.int32(0), interpret=True
        )
        ring.begin_layer(jnp.int32(0))
        # Calling "w2" before "w1" violates declaration order ("w1", "w2")
        ring.dmatmul("w2", x_ref, 256)
        out_ref[...] = scr["acc"][:, :256]

    call_bad_order = pl.pallas_call(
        bad_order_body,
        out_shape=jax.ShapeDtypeStruct((ex.MB, 256), F32),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[scratch[k] for k in s_names],
        interpret=pltpu.InterpretParams(),
    )
    wsh = planner.weight_shapes(ms, ex, cp.plan)
    x = jnp.zeros((ex.MB, 256), dtype=BF16)
    w1 = jnp.zeros(wsh["w1"][0], dtype=BF16)
    w2 = jnp.zeros(wsh["w2"][0], dtype=BF16)
    with pytest.raises(AssertionError, match="Stream consumption order mismatch"):
        jax.jit(call_bad_order)(x, w1, w2)

    # Nested segment() raises AssertionError
    ring_dummy = stream.TwoRing(sp, {}, {}, jnp.int32(0), interpret=True)
    with (
        pytest.raises(AssertionError, match="Nested stream.segment"),
        ring_dummy.segment(lazy=False),
        ring_dummy.segment(lazy=False),
    ):
        pass


@pytest.mark.parametrize(
    "R,hier,rsag",
    [
        (2, 0, False),
        (2, 0, True),
        (8, 0, True),
        (8, 1, False),
        (8, 2, False),
        (8, 3, False),
    ],
)
def test_allreduce_ring_modes_in_pallas(R: int, hier: int, rsag: bool):
    """Execute `AllReduceRing` across `R` ranks and 2 layers in Pallas."""
    devs = jax.devices("cpu")
    assert len(devs) >= R, (
        f"Expected >= {R} CPU devices (check XLA_FLAGS), found {len(devs)}"
    )

    tiles = dataclasses.replace(TINY_TILES, hier=hier, rsag=rsag, war=1, mb8=2)
    ex = ExecSpec(B=4, T=1, R=R, ctx=128, tiles=tiles, interpret=True)
    g = FakeGeometry(L=2, H=1024)
    ms = ModelSpec(
        "ar_test", config=g, layer_type=LayerType("lt", slots=(_TwoTileBlock(),))
    )
    cp, scratch = vmem.build_scratch(ms, ex)
    s_names = list(scratch.keys())

    def pallas_body(x_ref, out_ref, *scr_refs):
        scr = dict(zip(s_names, scr_refs))
        me = lax.axis_index("tp").astype(I32)
        ar = comm.AllReduceRing(cp.comm, scr, me)

        if R > 1:
            barrier = pltpu.get_barrier_semaphore()
            for off in range(1, R):
                pl.semaphore_signal(
                    barrier,
                    1,
                    device_id=(me ^ off,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(barrier, R - 1)

        scr["res"][...] = jnp.zeros((ex.MB, g.H), F32)

        def layer_fn(lyr, _):
            first = lyr == 0
            tot0 = ar.allreduce(0, x_ref[...], first)
            ar.add_residual(tot0)
            tot1 = ar.allreduce(1, x_ref[...], first)
            ar.add_residual(tot1)
            return 0

        lax.fori_loop(0, 2, layer_fn, 0)
        ar.drain_sends()
        out_ref[...] = scr["res"][...]

    call = pl.pallas_call(
        pallas_body,
        out_shape=jax.ShapeDtypeStruct((ex.MB, g.H), F32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[scratch[k] for k in s_names],
        compiler_params=pltpu.CompilerParams(collective_id=0),
        interpret=pltpu.InterpretParams(),
    )

    mesh = Mesh(devs[:R], ("tp",))
    step = jax.jit(
        jax.shard_map(
            lambda x: call(x[0])[None],
            mesh=mesh,
            in_specs=(P("tp"),),
            out_specs=P("tp"),
            check_vma=False,
        )
    )

    x_all = jax.random.normal(
        jax.random.PRNGKey(42), (R, ex.MB, g.H), dtype=BF16
    ).astype(F32)
    out_all = step(x_all)

    expected_one = jnp.sum(x_all[:, : ex.B].astype(BF16).astype(F32), axis=0)
    expected = jnp.zeros_like(expected_one)
    for _ in range(4):
        expected = rnd(expected + rnd(expected_one))
    for r in range(R):
        assert jnp.allclose(out_all[r, : ex.B], expected, atol=2e-1, rtol=2e-2)


def test_borrow_epool_rejected_inside_expert_stream():
    """Verify `TwoRing.borrow_epool` is rejected while `expert_stream` is active."""
    ring = object.__new__(stream.TwoRing)
    ring._ering_busy = False
    ring.scr = {"epool": "EPOOL"}
    assert ring.borrow_epool() == "EPOOL"
    with ring.expert_stream():
        with pytest.raises(AssertionError, match="dynamic expert streaming"):
            ring.borrow_epool()
        with (
            pytest.raises(AssertionError, match="not re-entrant"),
            ring.expert_stream(),
        ):
            pass
    assert ring.borrow_epool() == "EPOOL"


def _ring_outputs(hier: int, B: int, layers: int = 3):
    """Per layer `rnd(allreduce(x_l))` and the raw sum on 8 ranks (WAR, as the HC ring)."""
    R = 8
    devs = jax.devices("cpu")
    assert len(devs) >= R, f"Expected >= {R} CPU devices (check XLA_FLAGS), found {len(devs)}"
    tiles = dataclasses.replace(TINY_TILES, hier=hier, rsag=False, war=1, mb8=2)
    ex = ExecSpec(B=B, T=1, R=R, ctx=128, tiles=tiles, interpret=True)
    g = FakeGeometry(L=2, H=1024)
    ms = ModelSpec("ar_test", config=g, layer_type=LayerType("lt", slots=(_TwoTileBlock(),)))
    cp, scratch = vmem.build_scratch(ms, ex)
    assert cp.comm.HIER == hier and cp.comm.WAR
    s_names = list(scratch.keys())

    def pallas_body(x_ref, rnd_ref, raw_ref, *scr_refs):
        scr = dict(zip(s_names, scr_refs))
        me = lax.axis_index("tp").astype(I32)
        ar = comm.AllReduceRing(cp.comm, scr, me)
        barrier = pltpu.get_barrier_semaphore()
        for off in range(1, R):
            pl.semaphore_signal(barrier, 1, device_id=(me ^ off,),
                                device_id_type=pl.DeviceIdType.MESH)
        pl.semaphore_wait(barrier, R - 1)
        for lyr in range(layers):  # alternating slots, as the HC sublayers
            tot = ar.allreduce(lyr % 2, x_ref[lyr], lyr < 2)
            raw_ref[lyr] = tot
            rnd_ref[lyr] = rnd(tot)  # HCBlock._combine rounds the sum first
        ar.drain_sends()

    shp = jax.ShapeDtypeStruct((layers, ex.MR, g.H), F32)
    call = pl.pallas_call(
        pallas_body,
        out_shape=(shp, shp),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=(pl.BlockSpec(memory_space=pltpu.VMEM),) * 2,
        scratch_shapes=[scratch[k] for k in s_names],
        compiler_params=pltpu.CompilerParams(collective_id=0),
        interpret=pltpu.InterpretParams(),
    )
    mesh = Mesh(devs[:R], ("tp",))
    step = jax.jit(jax.shard_map(
        lambda x: tuple(o[None] for o in call(x[0])), mesh=mesh, in_specs=(P("tp"),),
        out_specs=(P("tp"), P("tp")), check_vma=False))
    x_all = 3.0 * jax.random.normal(jax.random.PRNGKey(7), (R, layers, ex.MR, g.H), F32)
    r, w = step(x_all)
    return np.asarray(r), np.asarray(w), ex.B


@pytest.mark.parametrize("B", [4, 8])
def test_hier1_rounded_sum_bit_identical_to_hier2(B: int):
    """VLLM_TPU_MK_AR_HIER_SMALL: hier=1 (2 rounds, full-width pair sum) and hier=2 (3 rounds,
    half-width pair sum) give byte-identical `rnd(sum)` on every rank: both round each pair
    sum to bf16 and add the 4 pair sums in f32 in pair order; hier=2 only rounds the f32 total
    to bf16 once more, which `rnd` (HCBlock._combine, the only consumer in the whole step)
    does anyway. The raw f32 totals differ only by that rounding."""
    r1, w1, b = _ring_outputs(1, B)
    r2, w2, _ = _ring_outputs(2, B)
    np.testing.assert_array_equal(r1[:, :, :b], r2[:, :, :b])
    np.testing.assert_array_equal(np.asarray(rnd(jnp.asarray(w1[:, :, :b]))), w2[:, :, :b])
    assert (w1[:, :, :b] != w2[:, :, :b]).any()  # hier=1's total is not pre-rounded


def test_hier0_sum_within_bf16_of_hier1():
    """VLLM_TPU_MK_AR_FLAT_ROWS: hier=0 adds the 8 BF16 partials in f32 at once, hier=1
    adds 4 BF16-rounded pair sums, so `rnd(sum)` may differ by the pair rounding
    (tolerance-level): by at most the pair and final roundings (BF16 half-ulps of the
    partials' magnitude and of the result), and hier=0 is no farther from the exact
    sum."""
    B = 4
    r0, _, b = _ring_outputs(0, B)
    r1, _, _ = _ring_outputs(1, B)
    shape = (8, 3) + r0.shape[2:]
    x = 3.0 * jax.random.normal(jax.random.PRNGKey(7), shape, F32)
    xb = np.asarray(x.astype(jnp.bfloat16), np.float64)[:, :, :b]
    exact, mag = xb.sum(axis=0)[None], np.abs(xb).sum(axis=0)[None]
    a, c = r0[:, :, :b].astype(np.float64), r1[:, :, :b].astype(np.float64)
    assert (np.abs(a - c) <= 2.0**-8 * (mag + np.maximum(np.abs(a), np.abs(c)))).all()
    assert np.abs(a - exact).mean() <= np.abs(c - exact).mean()
    assert (a != c).any()  # the pair rounding is visible


def test_ar_hier_small_toggle_picks_hier1_up_to_8_rows(monkeypatch):
    """VLLM_TPU_MK_AR_HIER_SMALL: whole-step buckets <= 8 rows get hier=1, larger keep hier=2;
    off leaves every bucket on hier=2."""
    from vllm_torchtpu.megakernel_runtime import qwen38_wholestep_call as wc

    monkeypatch.delenv("VLLM_TPU_MK_HIER", raising=False)
    monkeypatch.delenv("VLLM_TPU_MK_AR_HIER_SMALL", raising=False)
    assert {B: wc.wholestep_tiles(B).hier for B in (4, 8, 16, 32)} == {4: 2, 8: 2, 16: 2, 32: 2}
    monkeypatch.setenv("VLLM_TPU_MK_AR_HIER_SMALL", "1")
    assert {B: wc.wholestep_tiles(B).hier for B in (4, 8, 16, 32)} == {4: 1, 8: 1, 16: 2, 32: 2}


def test_flat_rows_picks_hier0_up_to_n_rows(monkeypatch):
    """`wholestep_tiles(flat_rows=N)` (VLLM_TPU_MK_AR_FLAT_ROWS of the target call):
    hier=0 up to N rows, the hierarchy above unchanged; the default (MTP draft) as
    before."""
    from vllm_torchtpu.megakernel_runtime import qwen38_wholestep_call as wc

    monkeypatch.delenv("VLLM_TPU_MK_HIER", raising=False)
    monkeypatch.setenv("VLLM_TPU_MK_AR_HIER_SMALL", "1")
    buckets = (4, 8, 16, 32)
    flat = {B: wc.wholestep_tiles(B, 0, 4).hier for B in buckets}
    assert flat == {4: 0, 8: 1, 16: 2, 32: 2}
    draft = {B: wc.wholestep_tiles(B).hier for B in buckets}
    assert draft == {4: 1, 8: 1, 16: 2, 32: 2}
