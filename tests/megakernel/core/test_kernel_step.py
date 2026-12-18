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
"""Model-free unit tests for `kernel.build`, `kernel.make_step`, and helpers."""

from __future__ import annotations

import contextlib
import dataclasses
import logging
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
from jax.experimental.pallas import tpu as pltpu
from jax.extend import backend as jax_backend
from jax.sharding import Mesh

from tests.megakernel import conftest as mk_conftest
from tests.megakernel.conftest import tpu_mesh
from tests.megakernel.core.megakernel_fakes import (
    TINY_TILES,
    FakeFFNModule,
    FakeGeometry,
    SingleARLinearModule,
    make_fake_model_spec,
    single_ar_linear_reference,
)
from tests.megakernel.core.megakernel_synth import synth_hybrid_spec
from vllm_torchtpu.megakernel.core import kernel, planner
from vllm_torchtpu.megakernel.core.errors import MegakernelConfigError
from vllm_torchtpu.megakernel.core.exec_spec import DebugOptions, ExecSpec
from vllm_torchtpu.megakernel.core.geometry import ModelGeometry
from vllm_torchtpu.megakernel.core.modules.moe import MoEModule
from vllm_torchtpu.megakernel.core.ops import BF16, F32, FP8, I32
from vllm_torchtpu.megakernel.core.pool.config import CacheExec
from vllm_torchtpu.megakernel.core.reference import spec_reference_step
from vllm_torchtpu.megakernel.core.spec import (
    LayerType,
    ModelSpec,
    Module,
    SmallField,
    StateDecl,
    SwitchSlot,
    WeightDecl,
)
from vllm_torchtpu.megakernel.core.weights.eplb import (
    default_eplb_cores,
    encode_eplb_ecopy,
)
from vllm_torchtpu.megakernel.core.weights.spec_inputs import (
    pack_spec_inputs,
    random_spec_inputs,
    random_spec_logical_weights,
)
from vllm_torchtpu.megakernel.core.weights.spec_pack import pack_spec_logical_weights


def test_kernel_helpers_fold_unfold_and_unpack_local_weight():
    """`fold`, `unfold`, and `unpack_local_weight` handle rank and tile shapes."""
    x = jnp.arange(2 * 3 * 4, dtype=F32).reshape(2, 3, 4)
    folded = kernel.fold(x)
    assert folded.shape == (6, 4)
    np.testing.assert_array_equal(kernel.unfold(folded, 2), x)

    assert not kernel.is_tupled_weight(((4, 8), F32))
    assert kernel.target_weight_shape(((4, 8), F32)) == (4, 8)
    tup_entry = (jax.ShapeDtypeStruct((4, 8), F32), jax.ShapeDtypeStruct((4, 8), F32))
    assert kernel.is_tupled_weight(tup_entry)
    assert kernel.target_weight_shape(tup_entry) == (4, 8)

    w = jnp.arange(2 * 3 * 4 * 8, dtype=BF16).reshape(2, 3, 4, 8)
    np.testing.assert_array_equal(
        kernel.unpack_local_weight(w, (2, 3, 4, 8), name="w"), w
    )
    np.testing.assert_array_equal(
        kernel.unpack_local_weight(w[None], (2, 3, 4, 8), name="w"), w
    )
    w_merged = w.reshape(2, 12, 8)
    np.testing.assert_array_equal(
        kernel.unpack_local_weight(
            w_merged, (2, 3, 4, 8), name="w", allow_merged_tiles=True
        ),
        w,
    )
    np.testing.assert_array_equal(
        kernel.unpack_local_weight(
            w_merged[None], (2, 3, 4, 8), name="w", allow_merged_tiles=True
        ),
        w,
    )
    with pytest.raises(MegakernelConfigError, match="local shard has shape"):
        kernel.unpack_local_weight(w_merged, (2, 3, 4, 8), name="w")

    # Rank-3 `(nt, tk, N)` target (e.g. per-layer weight with no extra lead dims).
    w3 = jnp.arange(3 * 4 * 8, dtype=BF16).reshape(3, 4, 8)
    w3_merged = w3.reshape(12, 8)
    np.testing.assert_array_equal(
        kernel.unpack_local_weight(
            w3_merged, (3, 4, 8), name="w3", allow_merged_tiles=True
        ),
        w3,
    )
    np.testing.assert_array_equal(
        kernel.unpack_local_weight(
            w3_merged[None], (3, 4, 8), name="w3", allow_merged_tiles=True
        ),
        w3,
    )
    with pytest.raises(MegakernelConfigError, match="local shard has shape"):
        kernel.unpack_local_weight(w3_merged, (3, 4, 8), name="w3")


def test_planned_tk_meets_tpu_bitcast_sublane_alignment():
    """Every planned `tk` is a multiple of 128, meeting TPU HBM sublane-tile
    alignment (8 for f32, 8/16 for bf16, 32 for fp8) so merged-tile reshapes
    lower to zero-copy XLA bitcasts."""
    for dt in (F32, BF16, FP8):
        for k_dim in (128, 256, 512, 1024):
            for bank in (128 << 10, 256 << 10, 512 << 10, 1 << 20):
                try:
                    tk = planner.k_tile(k_dim, 256, dt, bank)
                except MegakernelConfigError:
                    continue
                assert tk > 0 and tk % 128 == 0

    spec = synth_hybrid_spec(L=2, att_every=2, R=2)
    tiles = dataclasses.replace(
        TINY_TILES, bank=128 << 10, ebank=64 << 10
    ).with_modules({"gqa": {"kv_blk": 128, "nkv": 2}})
    ex = ExecSpec(B=4, T=1, R=2, ctx=256, stack_e=False, tiles=tiles, interpret=True)
    p = planner.plan(spec, ex)
    assert any(nt > 1 for nt in p.nt.values())
    for kind, tk in p.tk.items():
        assert tk > 0 and tk % 128 == 0, (kind, tk, jnp.dtype(p.kinds[kind][2]))


@pytest.mark.parametrize(("T", "B"), [(1, 4), (4, 4)], ids=["decode_t1", "verify_t4"])
def test_kernel_make_step_matches_spec_reference_step(T: int, B: int):
    """`kernel.make_step` matches `spec_reference_step` on `synth_hybrid_spec`."""
    R = 2
    spec = synth_hybrid_spec(L=2, att_every=2, R=R)
    tiles = TINY_TILES.with_modules({"gqa": {"kv_blk": 128, "nkv": 2}})
    ex = ExecSpec(B=B, T=T, R=R, ctx=256, stack_e=True, tiles=tiles, interpret=True)
    mesh = Mesh(np.array(jax.devices("cpu")[:R]), ("tp",))

    pos, hid, w_log, st_log = random_spec_inputs(jax.random.PRNGKey(10 + T), spec, ex)
    pos_mk, hid_mk, w_mk, st_mk = pack_spec_inputs(
        pos, hid, w_log, st_log, spec, ex, mesh=mesh
    )

    step, info = kernel.make_step(mesh, spec, ex)
    assert info["exec"].B == B and info["exec"].T == T

    out_hid_mk, out_st_mk = step(pos_mk, hid_mk, w_mk, st_mk)
    jax.block_until_ready(out_hid_mk)

    out_hid_r = out_hid_mk.reshape(R, ex.M, spec.config.H)[:, :B]
    np.testing.assert_array_equal(out_hid_r[0], out_hid_r[1])

    ref_hid, ref_st = spec_reference_step(
        spec, spec.config, ex, pos, hid, w_log, st_log
    )
    np.testing.assert_allclose(
        out_hid_r[0].astype(F32), ref_hid.astype(F32), rtol=2e-2, atol=2e-2
    )

    kc_mk = kernel.unfold(out_st_mk["kc"], R)
    vc_mk = kernel.unfold(out_st_mk["vc"], R)
    np.testing.assert_allclose(
        kc_mk.astype(F32), ref_st["kc"].astype(F32), rtol=2e-2, atol=2e-2
    )
    np.testing.assert_allclose(
        vc_mk.astype(F32), ref_st["vc"].astype(F32), rtol=2e-2, atol=2e-2
    )
    rec_key = "rec_ckpt" if T > 1 else "rec"
    rec_mk = kernel.unfold(out_st_mk[rec_key], R)
    np.testing.assert_allclose(
        rec_mk.astype(F32), ref_st[rec_key].astype(F32), rtol=2e-2, atol=2e-2
    )


def test_kernel_build_ablations_and_scopes():
    """`kernel.make_step` traces every `ABLATIONS` flag and executes state skips."""
    R = 2
    spec = synth_hybrid_spec(L=2, att_every=2, R=R)
    tiles = TINY_TILES.with_modules({"gqa": {"kv_blk": 128, "nkv": 2}})
    mesh = Mesh(np.array(jax.devices("cpu")[:R]), ("tp",))
    base_ex = ExecSpec(
        B=4, T=1, R=R, ctx=256, stack_e=True, tiles=tiles, interpret=True
    )
    pos, hid, w_log, st_log = random_spec_inputs(jax.random.PRNGKey(21), spec, base_ex)
    pos_mk, hid_mk, w_mk, st_mk = pack_spec_inputs(
        pos, hid, w_log, st_log, spec, base_ex, mesh=mesh
    )

    # Every individual ablation lowers through the full Pallas kernel body.
    for abl in kernel.ABLATIONS:
        ex_abl = dataclasses.replace(
            base_ex, debug=DebugOptions(skip=frozenset({abl}), scopes=2)
        )
        step_abl, info_abl = kernel.make_step(mesh, spec, ex_abl)
        assert info_abl["exec"].skip == frozenset({abl})
        assert step_abl.lower(pos_mk, hid_mk, w_mk, st_mk) is not None

    # Execute `skip={"kv"}` alone and `skip={"experts", "attn", "kv"}`: `kc`/`vc`
    # remain byte-identical to `st_mk`, whereas un-skipped KV updates `kc`/`vc`.
    ex_skip_kv = dataclasses.replace(
        base_ex, debug=DebugOptions(skip=frozenset({"kv"}))
    )
    step_kv, _ = kernel.make_step(mesh, spec, ex_skip_kv)
    _, out_st_kv = step_kv(pos_mk, hid_mk, w_mk, st_mk)
    for k in ("kc", "vc"):
        np.testing.assert_array_equal(
            np.asarray(out_st_kv[k]).view(np.uint8),
            np.asarray(st_mk[k]).view(np.uint8),
        )

    ex_skip_eak = dataclasses.replace(
        base_ex,
        debug=DebugOptions(skip=frozenset({"experts", "attn", "kv"}), scopes=2),
    )
    step_eak, _ = kernel.make_step(mesh, spec, ex_skip_eak)
    out_eak, out_st_eak = step_eak(pos_mk, hid_mk, w_mk, st_mk)
    jax.block_until_ready(out_eak)
    assert jnp.all(
        jnp.isfinite(out_eak.reshape(R, base_ex.M, spec.config.H)[:, : base_ex.B])
    )
    for k in ("kc", "vc"):
        np.testing.assert_array_equal(
            np.asarray(out_st_eak[k]).view(np.uint8),
            np.asarray(st_mk[k]).view(np.uint8),
        )

    ex_skip_comm = dataclasses.replace(
        base_ex, debug=DebugOptions(skip=frozenset({"comm"}), scopes=1)
    )
    step_comm, _ = kernel.make_step(mesh, spec, ex_skip_comm)
    out_comm, out_st_comm = step_comm(pos_mk, hid_mk, w_mk, st_mk)
    for k in ("kc", "vc"):
        assert not np.array_equal(
            np.asarray(out_st_comm[k]).view(np.uint8),
            np.asarray(st_mk[k]).view(np.uint8),
        )
    out_comm_r = np.asarray(
        out_comm.reshape(R, base_ex.M, spec.config.H)[:, : base_ex.B]
    )
    assert np.isfinite(out_comm_r.astype(np.float32)).all()
    assert not np.array_equal(out_comm_r[0], out_comm_r[1])

    with pytest.raises(AssertionError):
        kernel.build(
            spec,
            dataclasses.replace(
                base_ex, debug=DebugOptions(skip=frozenset({"not_an_ablation"}))
            ),
        )


def test_spec_inputs_per_layer_key_budget_and_bounded_pos():
    """`random_spec_logical_weights` handles large-`L` `per_layer` modules without
    `StopIteration`, `random_spec_inputs` bounds `pos < ctx`, and `kernel.build`
    requires `g.check`."""

    class _PerLayerNoHFModule(Module):
        name = "per_layer_no_hf"
        reduction = "allreduce"
        input_norm = "in_norm"

        def weights(self, g: FakeGeometry, ex: ExecSpec) -> list[WeightDecl]:
            del ex
            return [
                WeightDecl(
                    "w_pl",
                    K=g.H,
                    N=g.H,
                    dtype=BF16,
                    stream_ring="dynamic",
                    layout="per_layer",
                )
            ]

        def smalls(self, g: FakeGeometry, ex: ExecSpec) -> list[SmallField]:
            del ex
            return [SmallField("in_norm", g.H)]

        def shared_widths(self, g: FakeGeometry, ex: ExecSpec) -> dict[str, int]:
            del ex
            return {"acc": g.H}

    g40 = FakeGeometry(L=40, H=256)
    ms40 = ModelSpec(
        "pl40", config=g40, layer_type=LayerType("lt", (_PerLayerNoHFModule(),))
    )
    ex40 = ExecSpec(B=2, T=1, R=2, ctx=128, stack_e=False, tiles=TINY_TILES)
    w40 = random_spec_logical_weights(jax.random.PRNGKey(7), ms40, ex40)
    assert isinstance(w40["w_pl"], tuple) and len(w40["w_pl"]) == 40

    spec = synth_hybrid_spec(L=2, att_every=2, R=2)
    for b_val, t_val in ((16, 1), (32, 4)):
        ex_hi = ExecSpec(B=b_val, T=t_val, R=2, ctx=128, stack_e=True, tiles=TINY_TILES)
        pos, hid, w_l, st_l = random_spec_inputs(jax.random.PRNGKey(8), spec, ex_hi)
        assert int(jnp.min(pos)) >= 0
        assert int(jnp.max(pos)) < ex_hi.ctx
        ref_y, _ = spec_reference_step(spec, spec.config, ex_hi, pos, hid, w_l, st_l)
        assert jnp.all(jnp.isfinite(ref_y))

    ms_no_check = ModelSpec(
        "no_check",
        config=SimpleNamespace(L=2, H=256),
        layer_type=LayerType("lt", (_PerLayerNoHFModule(),)),
    )
    with pytest.raises(AttributeError, match="check"):
        kernel.build(ms_no_check, ex40)


def test_kernel_per_module_profiling_scopes(monkeypatch):
    """`kernel.build` wraps module hooks in `<module>/<phase>` at `scopes >= 1`
    and keeps finer `ctx.sc` scopes at `scopes >= 2` / `>= 3`."""

    class _ScopedModule(Module):
        name = "scoped_mod"
        reduction = "allreduce"
        input_norm = "in_norm"

        def weights(self, g: FakeGeometry, ex: ExecSpec) -> list[WeightDecl]:
            return [WeightDecl("w", K=g.H, N=g.H, dtype=BF16, stream_ring="static")]

        def smalls(self, g: FakeGeometry, ex: ExecSpec) -> list[SmallField]:
            return [SmallField("in_norm", g.H)]

        def shared_widths(self, g: FakeGeometry, ex: ExecSpec) -> dict[str, int]:
            return {"acc": g.H}

        def emit(self, ctx, lyr, slot):
            del lyr, slot
            with (
                ctx.sc("inner_l2"),
                ctx.sc("inner_l3", 3),
                ctx.stream.segment(lazy=False),
            ):
                return ctx.stream.dmatmul("w", ctx.scr["xb"], ctx.g.H)

    g = FakeGeometry(L=2, H=256)
    ms = ModelSpec(
        "scoped_test", config=g, layer_type=LayerType("lt", (_ScopedModule(),))
    )
    tiles = dataclasses.replace(TINY_TILES, bank=64 << 10, nbd=2)
    mesh = Mesh(jax.devices("cpu")[:1], ("tp",))
    orig_ns = jax.named_scope

    def _trace_scopes(scopes_val: int | bool, *, interpret: bool = True):
        seen: list[str] = []
        traced_vals: list[tuple[str, object]] = []

        @contextlib.contextmanager
        def _spy_ns(name: str):
            seen.append(name)
            with orig_ns(name):
                yield

        monkeypatch.setattr(jax, "named_scope", _spy_ns)
        monkeypatch.setattr(
            pltpu,
            "trace_value",
            lambda label, val: traced_vals.append((label, val)),
        )
        ex = ExecSpec(
            R=1,
            B=4,
            T=1,
            ctx=128,
            tiles=tiles,
            interpret=interpret,
            debug=DebugOptions(scopes=scopes_val),
        )
        p = planner.plan(ms, ex)
        wsh = planner.weight_shapes(ms, ex, p)
        pos = jnp.zeros((ex.B,), dtype=jnp.int32)
        hid = jnp.zeros((ex.R * ex.M, g.H), dtype=BF16)
        weights = {k: jnp.zeros((ex.R, *sh), dtype=dt) for k, (sh, dt) in wsh.items()}
        step, _ = kernel.make_step(mesh, ms, ex)
        if interpret:
            step.lower(pos, hid, weights, {})
        else:
            with pytest.raises(ValueError, match="Only interpret mode"):
                step.lower(pos, hid, weights, {})
        return seen, traced_vals

    s_off, tv_off = _trace_scopes(False, interpret=False)
    assert s_off == [] and tv_off == []

    for s_val in (1, True):
        s_l1, tv_l1 = _trace_scopes(s_val, interpret=False)
        assert set(s_l1) == {
            "scoped_mod/prologue",
            "scoped_mod/init_buffers",
            "scoped_mod/on_layer_start",
            "scoped_mod/emit",
            "scoped_mod/epilogue",
        }
        assert [lbl for lbl, _ in tv_l1] == ["layer"]

    s_l2, _ = _trace_scopes(2)
    assert {"scoped_mod/emit", "inner_l2", "norm_in", "smalls_sync"} <= set(s_l2)
    assert "inner_l3" not in set(s_l2)
    assert "dwait" not in set(s_l2)

    s_l3, _ = _trace_scopes(3)
    assert {"scoped_mod/emit", "inner_l2", "inner_l3", "dwait"} <= set(s_l3)


def test_pack_spec_logical_weights_slices_2d_smalls_along_layer_axis():
    """`pack_spec_logical_weights` slices 2-D `(L, W)` smalls by layer, not column."""
    ms = make_fake_model_spec(L=2, att_every=2, H=256)
    ex = ExecSpec(B=4, T=1, R=2, ctx=256, stack_e=True, tiles=TINY_TILES)
    w_log = random_spec_logical_weights(jax.random.PRNGKey(0), ms, ex)
    assert w_log["in_norm"].shape == (2, 256)
    w_log["in_norm"] = jnp.stack(
        [jnp.full((256,), 1.25, dtype=F32), jnp.full((256,), 2.75, dtype=F32)], axis=0
    )
    packed = pack_spec_logical_weights(ms, ex, w_log)
    o_in, w_in = planner.plan(ms, ex).smalls_layout["in_norm"]
    assert w_in == 256
    np.testing.assert_allclose(packed["smalls"][:, 0, 0, o_in : o_in + w_in], 1.25)
    np.testing.assert_allclose(packed["smalls"][:, 1, 0, o_in : o_in + w_in], 2.75)


def test_allreduce_ring_single_slot_layer_parity_alternation():
    """Drive 1-AR-per-layer alternation through `kernel.make_step` with odd `L=3`."""
    R = 2
    devs = jax.devices("cpu")
    assert len(devs) >= R
    tiles = dataclasses.replace(
        TINY_TILES, bank=64 << 10, nbd=4, hier=0, rsag=False, war=1, mb8=2
    )
    ex = ExecSpec(
        B=4,
        T=1,
        R=R,
        ctx=128,
        tiles=tiles,
        interpret=pltpu.InterpretParams(detect_races=True),
    )
    g = FakeGeometry(L=3, H=256)
    ms = ModelSpec(
        "ar_1slot",
        config=g,
        layer_type=LayerType("lt", slots=(SingleARLinearModule(),)),
    )
    mesh = Mesh(devs[:R], ("tp",))
    step, info = kernel.make_step(mesh, ms, ex)
    assert info["plan"].slot_ar_index == (0,)

    wsh = info["wshape"]
    k0, k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(99), 5)
    pos_pad = jnp.pad(
        jnp.arange(ex.B, dtype=I32), (0, ex.MB - ex.B), constant_values=-1
    )
    pos = kernel.fold(jnp.broadcast_to(pos_pad[None, None, :], (R, 1, ex.MB)))
    hid_0 = jax.random.normal(k0, (ex.M, g.H), dtype=BF16)
    hid = kernel.fold(jnp.broadcast_to(hid_0[None], (R, ex.M, g.H)))
    w1_raw = jax.random.normal(k1, (R, g.L, g.H, 128), dtype=BF16) * 0.1
    w2_raw = jax.random.normal(k2, (R, g.L, 128, g.H), dtype=BF16) * 0.1
    sm_0 = jax.random.normal(k3, (g.L, 1, info["plan"].smalls_width), dtype=F32) * 0.1
    fn_0 = jax.random.normal(k4, (1, g.H), dtype=F32) * 0.1
    weights = {
        "w1": w1_raw.reshape((R, *wsh["w1"][0])),
        "w2": w2_raw.reshape((R, *wsh["w2"][0])),
        "smalls": jnp.broadcast_to(sm_0[None], (R, *wsh["smalls"][0])),
        "final_norm": jnp.broadcast_to(fn_0[None], (R, *wsh["final_norm"][0])),
    }
    out_h, _ = jax.block_until_ready(step(pos, hid, weights, {}))
    assert ipc.races is not None and not ipc.races.races_found
    out_u = kernel.unfold(out_h, R)[:, : ex.B]

    ref = single_ar_linear_reference(g, hid_0, w1_raw, w2_raw, sm_0, fn_0, B=ex.B, R=R)
    for r in range(R):
        assert jnp.allclose(out_u[r], ref, atol=2e-2, rtol=2e-2)


def test_tiles_inplace_aliases_leaf_offsets_and_rejects_multi_rank():
    """`tiles.inplace` populates `info['input_output_aliases']` with flattened
    input/output leaf offsets (including tupled outputs preceding `rw` states)
    and raises `MegakernelConfigError` when `R > 1`."""

    class _TupledOutputBeforeRWModule(Module):
        name = "tupled_out_before_rw"
        reduction = "allreduce"
        input_norm = "in_norm"

        def weights(self, g: FakeGeometry, ex: ExecSpec) -> list[WeightDecl]:
            del ex
            return [WeightDecl("w", K=g.H, N=g.H, dtype=BF16, stream_ring="static")]

        def smalls(self, g: FakeGeometry, ex: ExecSpec) -> list[SmallField]:
            del ex
            return [SmallField("in_norm", g.H)]

        def states(self, g: FakeGeometry, ex: ExecSpec) -> list[StateDecl]:
            del g, ex
            return [
                StateDecl("ro_s", shape=(8, 128), dtype=F32, access="r"),
                StateDecl(
                    "rw_tup", shape=(8, 128), dtype=BF16, access="rw", tupled=True
                ),
                StateDecl("rw_flat", shape=(8, 128), dtype=F32, access="rw"),
            ]

        def outputs(self, g: FakeGeometry, ex: ExecSpec) -> list[StateDecl]:
            del g, ex
            return [
                StateDecl(
                    "tap_tup",
                    shape=(8, 128),
                    dtype=BF16,
                    access="w",
                    tupled=True,
                    role="tap",
                ),
                StateDecl(
                    "rw_tup", shape=(8, 128), dtype=BF16, access="rw", tupled=True
                ),
                StateDecl("rw_flat", shape=(8, 128), dtype=F32, access="rw"),
            ]

        def shared_widths(self, g: FakeGeometry, ex: ExecSpec) -> dict[str, int]:
            return {"acc": g.H}

    # `L = 3`: weights (`w`, `smalls`, `final_norm`) occupy operands 2..4;
    # `ro_s` is operand 5; `rw_tup` (3 leaves) is operands 6..8; `rw_flat` is 9.
    # Outputs: `hidden` is 0; `tap_tup` (3 leaves) is 1..3; `rw_tup` is 4..6;
    # `rw_flat` is 7.
    g_tup = FakeGeometry(L=3, H=256)
    ms_tup = ModelSpec(
        "tup_alias",
        config=g_tup,
        layer_type=LayerType("lt", (_TupledOutputBeforeRWModule(),)),
    )
    tiles_tup = dataclasses.replace(TINY_TILES, bank=64 << 10, nbd=2)
    ex_tup_oop = ExecSpec(B=4, T=1, R=1, ctx=128, tiles=tiles_tup, interpret=False)
    ex_tup_inp = dataclasses.replace(
        ex_tup_oop, tiles=dataclasses.replace(tiles_tup, inplace=True)
    )
    _, info_tup_oop = kernel.build(ms_tup, ex_tup_oop)
    _, info_tup_inp = kernel.build(ms_tup, ex_tup_inp)
    assert info_tup_oop["input_output_aliases"] == {}
    assert info_tup_inp["input_output_aliases"] == {6: 4, 7: 5, 8: 6, 9: 7}

    # Hybrid `synth_hybrid_spec` (`R=1`, `T=1`) on both direct HBM and pooled raw
    # refs (where `raw_pool` is a tupled state before/alongside `conv`/`rec`).
    spec_r1 = synth_hybrid_spec(L=4, att_every=2, R=1)
    tiles_r1 = dataclasses.replace(TINY_TILES, bank=512 << 10).with_modules(
        {"gqa": {"kv_blk": 128, "nkv": 2}}
    )
    for paged_kv in (False, True):
        cache_cfg = CacheExec(paged_kv=True, num_pages=128) if paged_kv else CacheExec()
        ex_oop = ExecSpec(
            B=4,
            T=1,
            R=1,
            ctx=256,
            stack_e=True,
            tiles=tiles_r1,
            interpret=False,
            cache=cache_cfg,
        )
        ex_inp = dataclasses.replace(
            ex_oop, tiles=dataclasses.replace(tiles_r1, inplace=True)
        )
        _, info_oop = kernel.build(spec_r1, ex_oop)
        _, info_inp = kernel.build(spec_r1, ex_inp)
        assert info_oop["input_output_aliases"] == {}
        p = info_inp["plan"]
        wsh, ssh, osh = info_inp["wshape"], info_inp["sshape"], info_inp["oshape"]
        n_w = sum(
            len(wsh[k]) if kernel.is_tupled_weight(wsh[k]) else 1 for k in p.w_names
        )
        want_aliases: dict[int, int] = {}
        for rw_name in ("conv", "rec"):
            s_idx = p.s_names.index(rw_name)
            s_off = sum(
                len(ssh[k]) if p.state_decls[k].tupled else 1 for k in p.s_names[:s_idx]
            )
            o_idx = p.o_names.index(rw_name)
            o_off = sum(
                len(osh[k]) if (k != "hidden" and p.output_decls[k].tupled) else 1
                for k in p.o_names[:o_idx]
            )
            want_aliases[2 + n_w + s_off] = o_off
        assert len(want_aliases) == 2
        assert info_inp["input_output_aliases"] == want_aliases

    devs = jax.devices("cpu")
    mesh = Mesh(devs[:2], ("tp",))
    spec_r2 = synth_hybrid_spec(L=2, att_every=2, R=2)
    ex_bad = ExecSpec(
        B=4,
        T=1,
        R=2,
        ctx=256,
        tiles=dataclasses.replace(tiles_r1, inplace=True),
        interpret=False,
    )
    with pytest.raises(MegakernelConfigError, match=r"tiles\.inplace.*R > 1"):
        kernel.make_step(mesh, spec_r2, ex_bad, donate_states=True)


def test_tpu_mesh_fails_on_a_busy_tpu_and_reraises_other_errors(
    monkeypatch: pytest.MonkeyPatch,
):
    """`tpu_mesh` fails (after the bounded wait) on a busy TPU and re-raises
    other `RuntimeError`s; `tests/megakernel/test_tpu_probe.py` covers the
    retry and the skip without a TPU backend."""
    devs = jax.devices("cpu")
    clock = [0.0]

    def sleep(s: float) -> None:
        clock[0] += s

    monkeypatch.setattr(mk_conftest.time, "sleep", sleep)
    monkeypatch.setattr(mk_conftest.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(jax_backend, "clear_backends", lambda: None)

    def raises(msg: str) -> Any:
        return lambda *a, **kw: (_ for _ in ()).throw(RuntimeError(msg))

    monkeypatch.setattr(
        jax, "devices", raises("RESOURCE_UNAVAILABLE: Device or resource busy")
    )
    with pytest.raises(pytest.fail.Exception, match="still busy after 120s"):
        tpu_mesh(1)

    monkeypatch.setattr(jax, "devices", raises("INTERNAL: broken PjRt plugin"))
    with pytest.raises(RuntimeError, match="broken PjRt plugin"):
        tpu_mesh(1)

    monkeypatch.setattr(jax, "devices", lambda backend=None: [devs[0]])
    monkeypatch.setattr(
        jax,
        "device_put",
        raises("RESOURCE_EXHAUSTED: Device or resource busy (EBUSY)"),
    )
    with pytest.raises(pytest.fail.Exception, match="still busy after 120s"):
        tpu_mesh(1)

    monkeypatch.setattr(jax, "device_put", raises("INTERNAL: HBM transfer failed"))
    with pytest.raises(RuntimeError, match="HBM transfer failed"):
        tpu_mesh(1)


def test_random_spec_logical_weights_eplb_shapes_values_and_subset_layer_rejection():
    """`random_spec_logical_weights` populates EPLB `e_cores`/`ecopy` and copies
    redundant expert slices identically, and rejects EPLB on a subset of layers."""
    R, L, E, ER, EW = 2, 2, 128, 64, 72
    H, inter, IS = 128, 128, 256
    g = ModelGeometry(
        L=L,
        att_every=1,
        H=H,
        NH=4,
        NKV=2,
        HD=256,
        ROT=64,
        KH=2,
        VH=4,
        KD=128,
        VD=128,
        E=E,
        TOPK=2,
        I=inter,
        IS=IS,
        moe_tp=False,
        e_slots=EW,
        theta=10_000_000.0,
        zero_centered_norm=True,
    )
    moe = MoEModule(geometry=g, moe_tp=False, e_slots=EW)
    spec = ModelSpec("eplb_moe", config=g, layer_type=LayerType("lt", slots=(moe,)))
    ex = ExecSpec(B=4, T=1, R=R, ctx=128, stack_e=True, tiles=TINY_TILES)

    w_log = random_spec_logical_weights(jax.random.PRNGKey(42), spec, ex)
    want_cores = default_eplb_cores(g, R)
    want_ecopy = encode_eplb_ecopy(g, R, want_cores)
    assert w_log["e_cores"] == want_cores
    np.testing.assert_array_equal(w_log["ecopy"], want_ecopy)
    assert w_log["ecopy"].shape == (L, E)
    assert w_log["e13"].shape == (R, L, EW, H, 2 * inter)
    assert w_log["e2"].shape == (R, L, EW, inter, H)
    assert w_log["e13_s"].shape == (R, L, EW, 2 * inter)
    assert w_log["e2_s"].shape == (R, L, EW, H)

    w_mk = pack_spec_logical_weights(spec, ex, w_log)
    p = planner.plan(spec, ex)
    wsh = planner.weight_shapes(spec, ex, p)
    assert w_mk["e13"].shape == (R, *wsh["e13"][0])
    assert w_mk["e2"].shape == (R, *wsh["e2"][0])
    assert w_mk["es"].shape == (R, *wsh["es"][0])
    ec_off, ec_w = p.smalls_layout["ecopy"]
    assert ec_w == E
    for r in range(R):
        np.testing.assert_array_equal(
            w_mk["smalls"][r, :, 0, ec_off : ec_off + E], want_ecopy
        )

    # Every redundant slot `(r1, l, s)` holds a bit-identical copy of its primary
    # expert `(r0, l, s0)` in both logical and packed weights.
    for lyr in range(L):
        for r1 in range(R):
            for s in range(ER, EW):
                e_id = want_cores[lyr][r1][s]
                r0, s0 = divmod(e_id, ER)
                for key in ("e13", "e2", "e13_s", "e2_s"):
                    np.testing.assert_array_equal(
                        np.asarray(w_log[key][r1, lyr, s]),
                        np.asarray(w_log[key][r0, lyr, s0]),
                    )
                for key in ("e13", "e2", "es"):
                    np.testing.assert_array_equal(
                        np.asarray(w_mk[key][r1, lyr, s]),
                        np.asarray(w_mk[key][r0, lyr, s0]),
                    )

    # Subset-of-layers EPLB (`n_l == 1 < L` and `1 < n_l < L`) must be rejected
    # cleanly instead of silently mis-broadcasting or crashing on shape mismatch.
    class _AltSlotModule(Module):
        name = "alt_slot"
        reduction = "allreduce"
        input_norm = "post_norm"

        def weights(self, g: Any, ex: ExecSpec) -> list[WeightDecl]:
            del ex
            return [WeightDecl("w_alt", K=g.H, N=g.H, dtype=BF16, stream_ring="static")]

        def smalls(self, g: Any, ex: ExecSpec) -> list[SmallField]:
            del ex
            return [SmallField("post_norm", g.H)]

    for total_l in (2, 4):
        g_sub = dataclasses.replace(g, L=total_l)
        moe_sub = MoEModule(geometry=g_sub, moe_tp=False, e_slots=EW)
        sw = SwitchSlot(
            "ffn", branches=(moe_sub, _AltSlotModule()), branch_counts=(1, 1)
        )
        sub_spec = ModelSpec(
            f"eplb_sub_{total_l}", config=g_sub, layer_type=LayerType("lt", slots=(sw,))
        )
        with pytest.raises(MegakernelConfigError, match=f"requires all L={total_l}"):
            random_spec_logical_weights(jax.random.PRNGKey(43), sub_spec, ex)
        with pytest.raises(
            MegakernelConfigError, match="requires execution on every layer"
        ):
            planner.plan(sub_spec, ex)

        # Second EPLB guard: MoE module without `hf_params` (takes the `ecopy`
        # small-field path directly).
        fake_moe = FakeFFNModule()
        assert not fake_moe.has_hf_params
        sw_no_hf = SwitchSlot(
            "ffn", branches=(fake_moe, _AltSlotModule()), branch_counts=(1, 1)
        )
        sub_no_hf = ModelSpec(
            f"eplb_no_hf_{total_l}",
            config=g_sub,
            layer_type=LayerType("lt", slots=(sw_no_hf,)),
        )
        with pytest.raises(MegakernelConfigError, match=f"requires all L={total_l}"):
            random_spec_logical_weights(jax.random.PRNGKey(44), sub_no_hf, ex)

    # Full-layer non-`hf_params` EPLB module populates `e_cores` and `ecopy`.
    full_no_hf = ModelSpec(
        "eplb_fake_full", config=g, layer_type=LayerType("lt", slots=(FakeFFNModule(),))
    )
    w_fake = random_spec_logical_weights(jax.random.PRNGKey(45), full_no_hf, ex)
    assert w_fake["e_cores"] == want_cores
    np.testing.assert_array_equal(w_fake["ecopy"], want_ecopy)


def test_hbm_io_rejects_mb_neq_m():
    """`Tiles.hbm_io=True` raises `MegakernelConfigError` when `MB != M`."""
    ms = make_fake_model_spec(L=1, att_every=1, H=256)
    ex = ExecSpec(
        B=4,
        T=1,
        R=2,
        ctx=128,
        tiles=dataclasses.replace(TINY_TILES, hbm_io=True, mb8=2),
        interpret=True,
    )
    assert ex.MB != ex.M
    with pytest.raises(MegakernelConfigError, match="hbm_io.*MB.*M"):
        kernel.build(ms, ex)


def test_io_chunk_non_divisible_warns_and_falls_back(caplog: pytest.LogCaptureFixture):
    """Non-divisible `Tiles.io_chunk` logs a warning and falls back to `ex.MB`."""
    ms = make_fake_model_spec(L=1, att_every=1, H=256)
    ex = ExecSpec(
        B=4,
        T=1,
        R=2,
        ctx=128,
        tiles=dataclasses.replace(TINY_TILES, io_chunk=12),
        interpret=True,
    )
    assert ex.MB == 16
    with caplog.at_level(logging.WARNING):
        kernel.build(ms, ex)
    assert any(
        "Tiles.io_chunk=12 does not divide MB=16; falling back to io_chunk=16"
        in r.message
        for r in caplog.records
    )

    ex_neg = dataclasses.replace(ex, tiles=dataclasses.replace(TINY_TILES, io_chunk=-1))
    with pytest.raises(MegakernelConfigError, match="io_chunk must be non-negative"):
        kernel.build(ms, ex_neg)


def test_kernel_make_step_partial_cycle_matches_spec_reference_step():
    """Full megakernel step matches `spec_reference_step` for `L % period != 0`."""
    from vllm_torchtpu.megakernel.core.modules.gdn import GDNModule
    from vllm_torchtpu.megakernel.core.modules.gqa import GQAModule

    R = 2
    B, T = 4, 1
    # L=5 with period=4 (3 GDN + 1 GQA) has a 1-layer partial tail -> 4 GDN + 1 GQA.
    g = FakeGeometry(
        L=5,
        att_every=4,
        H=256,
        NH=2,
        NKV=2,
        HD=256,
        ROT=64,
        KH=2,
        VH=2,
        KD=128,
        VD=128,
        E=128,
        TOPK=2,
        I=256,
        IS=256,
    )
    mixer = SwitchSlot("mixer", (GDNModule(), GQAModule()), (3, 1))
    spec = ModelSpec("synth_partial", g, LayerType("synth_layer", (mixer, MoEModule())))
    tiles = TINY_TILES.with_modules({"gqa": {"kv_blk": 128, "nkv": 2}})
    ex = ExecSpec(B=B, T=T, R=R, ctx=256, stack_e=True, tiles=tiles, interpret=True)
    mesh = Mesh(np.array(jax.devices("cpu")[:R]), ("tp",))

    p = planner.plan(spec, ex)
    assert p.module_layer_counts["gdn"] == 4
    assert p.module_layer_counts["gqa"] == 1

    pos, hid, w_log, st_log = random_spec_inputs(jax.random.PRNGKey(54), spec, ex)
    pos_mk, hid_mk, w_mk, st_mk = pack_spec_inputs(
        pos, hid, w_log, st_log, spec, ex, mesh=mesh
    )

    step, _ = kernel.make_step(mesh, spec, ex)
    out_hid_mk, out_st_mk = step(pos_mk, hid_mk, w_mk, st_mk)
    jax.block_until_ready(out_hid_mk)

    out_hid_r = out_hid_mk.reshape(R, ex.M, spec.config.H)[:, :B]
    np.testing.assert_array_equal(out_hid_r[0], out_hid_r[1])

    ref_hid, ref_st = spec_reference_step(
        spec, spec.config, ex, pos, hid, w_log, st_log
    )
    np.testing.assert_allclose(
        out_hid_r[0].astype(F32), ref_hid.astype(F32), rtol=2e-2, atol=2e-2
    )
    for k in ("kc", "vc", "rec"):
        mk_st = kernel.unfold(out_st_mk[k], R)
        np.testing.assert_allclose(
            mk_st.astype(F32), ref_st[k].astype(F32), rtol=2e-2, atol=2e-2
        )
