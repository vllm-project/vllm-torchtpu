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
"""Unit tests for `vmem`."""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

import jax.numpy as jnp
import pytest
from jax.experimental.pallas import tpu as pltpu

from tests.megakernel.core.megakernel_fakes import (
    TINY_TILES,
    FakeFFNModule,
    FakeGeometry,
    FakeMixerModule,
    make_fake_model_spec,
)
from vllm_torchtpu.megakernel.core import planner, vmem
from vllm_torchtpu.megakernel.core.errors import MegakernelConfigError
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.core.ops import F32, FP8
from vllm_torchtpu.megakernel.core.spec import (
    LayerType,
    ModelSpec,
    Module,
    ScratchReq,
    SmallField,
    WeightDecl,
)


def test_vmem_phase_overlay_and_conflict(fake_ex: ExecSpec):
    """Verify `ScratchReq.phase` overlays, budgets, `build_scratch`, `fitted_plan`."""
    ms_hybrid = make_fake_model_spec(L=4, att_every=4, H=256)
    cp, scr = vmem.build_scratch(ms_hybrid, fake_ex)

    # `branch_tmp` is declared by FakeAltMixerModule and FakeMixerModule -> overlaid!
    assert "branch_tmp" in scr
    assert scr["branch_tmp"].shape == (fake_ex.MR * 2, 128)
    assert cp.phase_map["branch_tmp"] == frozenset({"branch:gdn", "branch:gqa"})

    # Overlaying two SMEM phase buffers preserves SMEM memory space
    smem_scratch: dict[str, Any] = {}
    smem_phases: dict[str, frozenset[str]] = {}
    vmem._merge_scratch(
        smem_scratch,
        smem_phases,
        [
            ScratchReq("smem_tmp", pltpu.SMEM((4,), jnp.int32), phase="branch:a"),
            ScratchReq("smem_tmp", pltpu.SMEM((8,), jnp.int32), phase="branch:b"),
        ],
    )
    assert smem_scratch["smem_tmp"].shape == (8,)
    assert smem_scratch["smem_tmp"].memory_space == pltpu.SMEM
    assert smem_phases["smem_tmp"] == frozenset({"branch:a", "branch:b"})

    # A 3rd request in an already-merged phase must raise MegakernelConfigError
    with pytest.raises(
        MegakernelConfigError, match="Conflicting scratch buffer 'smem_tmp'"
    ):
        vmem._merge_scratch(
            smem_scratch,
            smem_phases,
            [ScratchReq("smem_tmp", pltpu.SMEM((12,), jnp.int32), phase="branch:a")],
        )

    # Persistent name collision must raise MegakernelConfigError
    class CollidingModule(Module):
        name = "colliding"

        def scratch(self, g, ex, plan):
            return [ScratchReq("kbuf", pltpu.VMEM((16, 128), F32), phase="persistent")]

    bad_ms = ModelSpec(
        name="bad",
        config=FakeGeometry(L=2, H=256),
        layer_type=LayerType("bad_layer", slots=(FakeMixerModule(), CollidingModule())),
    )
    with pytest.raises(
        MegakernelConfigError, match="Conflicting scratch buffer 'kbuf'"
    ):
        vmem.build_scratch(bad_ms, fake_ex)

    # Exceeding tiles.vmem_mib raises MegakernelConfigError with per-buffer breakdown
    tiny_budget_ex = dataclasses.replace(
        fake_ex, tiles=dataclasses.replace(TINY_TILES, vmem_mib=1)
    )
    with pytest.raises(MegakernelConfigError, match="exceeds tiles.vmem_mib budget"):
        vmem.build_scratch(ms_hybrid, tiny_budget_ex)

    # Custom module scratch & static-only stream layout (no epool/esem) + fitted_plan
    class CustomMLPModule(Module):
        name = "custom_mlp"
        reduction = "allreduce"

        def weights(self, g: FakeGeometry, ex: ExecSpec) -> list[WeightDecl]:
            return [
                WeightDecl("mlp_up", K=g.H, N=512, dtype=FP8, stream_ring="static"),
                WeightDecl("mlp_down", K=512, N=g.H, dtype=FP8, stream_ring="static"),
            ]

        def smalls(self, g: FakeGeometry, ex: ExecSpec) -> list[SmallField]:
            return [SmallField("mlp_scale", 512)]

        def shared_widths(self, g: FakeGeometry, ex: ExecSpec) -> dict[str, int]:
            return {"acc": 512, "xb2": 512}

        def scratch(self, g: FakeGeometry, ex: ExecSpec, plan) -> dict[str, object]:
            return {"mlp_tmp": pltpu.VMEM((ex.MR, 512), F32)}

    custom_ms = ModelSpec(
        name="custom_model",
        config=FakeGeometry(L=2, H=256),
        layer_type=LayerType(
            "custom_layer", slots=(FakeMixerModule(), CustomMLPModule())
        ),
    )
    p = planner.plan(custom_ms, fake_ex)
    cp_custom, scr_custom = vmem.build_scratch(custom_ms, fake_ex, p)
    assert "mlp_tmp" in scr_custom
    assert "epool" not in scr_custom and "esem" not in scr_custom
    assert cp_custom.NACC >= 512 and cp_custom.KX2 >= 512

    ex_unset = dataclasses.replace(fake_ex, tiles=None)
    fp = vmem.fitted_plan(custom_ms, ex_unset)
    assert fp.ex.tiles is not None
    cp_reused, _ = vmem.build_scratch(custom_ms, ex_unset, fp)
    assert cp_reused.plan == fp

    ex_other = dataclasses.replace(ex_unset, B=fake_ex.B * 2)
    cp_other, _ = vmem.build_scratch(custom_ms, ex_other, fp)
    assert cp_other.plan.ex.B == ex_other.B

    # 1D VMEM buffer is counted with (1, n) tiled storage_size; unmarked 3D bf16
    # with shape[-2] == 2 is NOT guessed packed, while packed=True folds sublane words;
    # unknown scratch raises.
    assert vmem._vmem_storage_bytes((128,), F32) == 8 * 128 * 4
    assert vmem._vmem_storage_bytes((1, 256), F32) == 1024
    assert vmem._vmem_storage_bytes((2, 1, 300), F32) == 2 * 384 * 4
    assert vmem._vmem_storage_bytes((1, 256), jnp.bfloat16) == 1024
    assert vmem._vmem_storage_bytes((3, 2, 128), jnp.bfloat16) == 3 * 16 * 128 * 2
    assert vmem._vmem_storage_bytes((2, 64, 4, 128), FP8, packed=True) == 2 * 256 * 128
    with pytest.raises(MegakernelConfigError, match="Unsupported scratch spec"):
        vmem._merge_scratch({}, {}, [ScratchReq("bad", object(), phase="persistent")])


def test_packed_buffer_counts_agree_in_vmem_bytes_breakdown_and_ring_bytes(
    fake_ex: ExecSpec,
):
    """`vmem_bytes`, breakdown, and `_ring_bytes` agree on packed buffers."""
    import types

    class PackedKVModule(FakeMixerModule):
        name = "packed_kv_gqa"

        def plan_params(self, g: FakeGeometry, ex: ExecSpec, plan):
            del g, ex, plan
            return types.SimpleNamespace(KVE=True, BLK=1024)

        def scratch(self, g: FakeGeometry, ex: ExecSpec, plan: Any) -> list[ScratchReq]:
            del ex, plan
            return [ScratchReq("kvbuf", pltpu.VMEM((2, 2, g.HD // 4, 4, 1024), FP8))]

    kve_ms = ModelSpec(
        name="packed_kv_model",
        config=FakeGeometry(L=2, H=256),
        layer_type=LayerType(
            "packed_kv_layer", slots=(PackedKVModule(), FakeFFNModule())
        ),
    )
    kve_tiles = dataclasses.replace(TINY_TILES, nbe=2, vmem_mib=32)
    ex_kve = dataclasses.replace(fake_ex, interpret=True, tiles=kve_tiles)
    cp_kve, _ = vmem.build_scratch(kve_ms, ex_kve)

    packed_sh = (2, 2, 32, 4, 1024)
    assert cp_kve.vmem_shapes["epool"] == (packed_sh, FP8)
    assert cp_kve.vmem_shapes["kvbuf"] == (packed_sh, FP8)

    packed_sz = 2 * 2 * (32 * 4) * 1024  # 524,288 B = 0.50 MiB
    unpacked_sz = vmem._vmem_storage_bytes(packed_sh, FP8, packed=False)  # 4,194,304 B
    assert vmem._vmem_buffer_bytes("epool", packed_sh, FP8) == packed_sz
    assert vmem._vmem_buffer_bytes("kvbuf", packed_sh, FP8) == packed_sz
    assert unpacked_sz == 8 * packed_sz

    # 1. `vmem_bytes` uses the packed size for both `epool` and `kvbuf`.
    other_bytes = sum(
        vmem._vmem_buffer_bytes(k, sh, dt)
        for k, (sh, dt) in cp_kve.vmem_shapes.items()
        if k not in ("epool", "kvbuf")
    )
    assert cp_kve.vmem_bytes == other_bytes + 2 * packed_sz

    # 2. `_ring_bytes` uses the same packed size for `epool`.
    _, expert_bytes = vmem._ring_bytes(cp_kve)
    ering_bytes = sum(
        vmem._vmem_buffer_bytes(k, sh, dt)
        for k, (sh, dt) in cp_kve.vmem_shapes.items()
        if k.startswith("ering_")
    )
    assert expert_bytes - ering_bytes == packed_sz

    # 3. Over-budget breakdown reports 0.50 MiB (not 4.00 MiB unpacked) for both.
    ex_tight = dataclasses.replace(
        ex_kve, tiles=dataclasses.replace(kve_tiles, vmem_mib=1)
    )
    with pytest.raises(MegakernelConfigError) as exc_info:
        vmem.build_scratch(kve_ms, ex_tight)
    msg = str(exc_info.value)
    assert "epool=0.50MiB (2, 2, 32, 4, 1024) float8_e4m3fn" in msg
    assert "kvbuf=0.50MiB (2, 2, 32, 4, 1024) float8_e4m3fn" in msg


def test_fit_default_tiles_on_fake_model_spec(monkeypatch, caplog):
    """`fit_default_tiles` shrinks ring depths into budget and logs once."""
    from vllm_torchtpu.megakernel.core import exec_spec as exec_spec_mod

    monkeypatch.setattr(vmem, "_LOGGED_FIT_KEYS", set())
    ms_large = make_fake_model_spec(L=60, att_every=4, H=4096, moe_tp=False)
    default_32 = dataclasses.replace(exec_spec_mod.default_tiles(64, R=2), vmem_mib=32)
    monkeypatch.setattr(exec_spec_mod, "default_tiles", lambda B, **kw: default_32)
    ex_64 = ExecSpec(B=64, T=1, R=2, ctx=4096)
    with caplog.at_level(logging.INFO, logger=vmem.__name__):
        fitted = vmem.fit_default_tiles(ms_large, ex_64)
        _ = vmem.fit_default_tiles(ms_large, ex_64)
    assert len(caplog.records) == 1
    assert "fit_default_tiles shrunk ring depths" in caplog.records[0].getMessage()
    assert fitted.tiles is not None
    assert (fitted.tiles.nbd, fitted.tiles.nbe) != (default_32.nbd, default_32.nbe)
    assert fitted.tiles.nbd <= default_32.nbd and fitted.tiles.nbe <= default_32.nbe
    cp, _ = vmem.build_scratch(ms_large, fitted)
    assert cp.vmem_bytes <= vmem.fit_vmem_budget_bytes(fitted.tiles)

    # Every bucket of the same model — including small decode (B=4, T=1) and
    # max-batch MTP verify (B=128 > 64, T=4 > 2) — gets the exact same `nbe`,
    # while `nbd` can stay deeper on smaller buckets.
    fitted_4 = vmem.fit_default_tiles(ms_large, ExecSpec(B=4, T=1, R=2, ctx=4096))
    fitted_128_t4 = vmem.fit_default_tiles(
        ms_large, ExecSpec(B=128, T=4, R=2, ctx=4096)
    )
    assert fitted_4.tiles is not None and fitted_128_t4.tiles is not None
    assert fitted_4.tiles.nbe == fitted.tiles.nbe == fitted_128_t4.tiles.nbe
    assert fitted_4.tiles.nbd >= fitted.tiles.nbd >= fitted_128_t4.tiles.nbd

    # Even when the worst-case B=128 probe does not fit at (nbd=2, nbe=2),
    # `model_nbe` is still pinned to `MIN_RING_DEPTH` across all buckets that fit,
    # and `shrink_nbe=False` never lowers `nbe`.
    default_24 = dataclasses.replace(default_32, vmem_mib=24)
    monkeypatch.setattr(exec_spec_mod, "default_tiles", lambda B, **kw: default_24)
    fit_b4_24 = vmem.fit_default_tiles(ms_large, ExecSpec(B=4, T=1, R=2, ctx=4096))
    fit_b64_24 = vmem.fit_default_tiles(ms_large, ExecSpec(B=64, T=4, R=2, ctx=4096))
    assert fit_b4_24.tiles is not None and fit_b64_24.tiles is not None
    assert fit_b4_24.tiles.nbe == fit_b64_24.tiles.nbe == vmem.MIN_RING_DEPTH
    t_no_shrink, _, t_last_no_shrink = vmem._fit_ring_depths(
        ms_large,
        ExecSpec(B=64, T=1, R=2, ctx=4096),
        default_24,
        vmem.fit_vmem_budget_bytes(default_24),
        shrink_nbe=False,
    )
    assert t_no_shrink is None
    assert t_last_no_shrink.nbe == default_24.nbe
    assert t_last_no_shrink.nbd == vmem.MIN_RING_DEPTH

    ex_explicit = ExecSpec(B=64, T=1, R=2, ctx=4096, tiles=default_32)
    assert vmem.fit_default_tiles(ms_large, ex_explicit) is ex_explicit

    tight = dataclasses.replace(default_32, vmem_mib=8)
    monkeypatch.setattr(exec_spec_mod, "default_tiles", lambda B, **kw: tight)
    with pytest.raises(
        MegakernelConfigError,
        match=(
            r"do not fit the 2\.00 MiB VMEM scratch budget "
            r"\(8 MiB limit - 6 MiB headroom\)"
        ),
    ):
        vmem.fit_default_tiles(ms_large, ExecSpec(B=4, T=1, R=2, ctx=4096))

    # A TypeError raised inside build_scratch propagates rather than being
    # caught by the cache-key hashability check.
    def _bad_build_scratch(*args, **kwargs):
        raise TypeError("internal build_scratch bug")

    monkeypatch.setattr(vmem, "build_scratch", _bad_build_scratch)
    vmem._fit_ring_depths_cached.cache_clear()
    with pytest.raises(TypeError, match="internal build_scratch bug"):
        vmem._fit_ring_depths(ms_large, ex_64, default_32, 1 << 20, shrink_nbe=False)


def test_vmem_skips_unused_dpool_and_owns_part(fake_ex: ExecSpec):
    """Dynamic-only models omit `dpool`; `owns_part` omits `part`; packed FP8 is 1 B."""

    class DynamicOnlyModule(Module):
        name = "dyn_only"
        reduction = "custom"
        owns_part = True

        def weights(self, g: FakeGeometry, ex: ExecSpec) -> list[WeightDecl]:
            del ex
            return [WeightDecl("dyn_w", K=g.H, N=256, dtype=FP8, stream_ring="dynamic")]

    ms_dyn = ModelSpec(
        "dyn_only_model",
        config=FakeGeometry(L=1, att_every=1, H=256),
        layer_type=LayerType("lt", slots=(DynamicOnlyModule(),)),
    )
    ex_tpu = dataclasses.replace(fake_ex, interpret=False)
    p = planner.plan(ms_dyn, ex_tpu)
    assert p.static_kinds == () and p.dynamic_kinds == ("dyn_w",)
    _, scr = vmem.build_scratch(ms_dyn, ex_tpu, p)
    assert "dpool" not in scr
    assert "part" not in scr
    assert "epool" in scr and "esem" in scr
    for ring_buf in ("send", "recv", "ag_send", "ag_recv", "s2_send", "s2_recv"):
        assert ring_buf not in scr

    class SharedPartModule(DynamicOnlyModule):
        name = "shared_part_dyn"
        owns_part = False

    ms_part = ModelSpec(
        "shared_part_model",
        config=FakeGeometry(L=1, att_every=1, H=256),
        layer_type=LayerType("lt", slots=(SharedPartModule(),)),
    )
    _, scr_part = vmem.build_scratch(ms_part, ex_tpu)
    assert "part" in scr_part

    qa_sh = (8, 256, 1, 4, 256)
    assert vmem._vmem_storage_bytes(qa_sh, FP8, packed=True) == 2 << 20
    assert vmem._vmem_storage_bytes(qa_sh, FP8, packed=False) == 16 << 20


def test_vmem_scratch_req_packed_flag(fake_ex: ExecSpec):
    """Module-declared `ScratchReq(..., packed=True)` uses packed VMEM sizing."""
    packed_sh = (8, 256, 1, 4, 256)

    class PackedScratchModule(Module):
        name = "packed_scratch"
        reduction = "custom"
        owns_part = True

        def __init__(self, packed: bool):
            self._packed = packed

        def scratch(self, g: FakeGeometry, ex: ExecSpec, plan: Any) -> list[ScratchReq]:
            del g, ex, plan
            return [
                ScratchReq(
                    "custom_ring",
                    pltpu.VMEM(packed_sh, FP8),
                    packed=self._packed,
                )
            ]

    def _build(packed: bool):
        ms = ModelSpec(
            f"packed_flag_{packed}",
            config=FakeGeometry(L=1, att_every=1, H=256),
            layer_type=LayerType("lt", slots=(PackedScratchModule(packed),)),
        )
        ex = dataclasses.replace(
            fake_ex,
            interpret=True,
            tiles=dataclasses.replace(TINY_TILES, vmem_mib=32),
        )
        return vmem.build_scratch(ms, ex)[0]

    cp_packed = _build(True)
    cp_unpacked = _build(False)
    assert cp_unpacked.vmem_bytes - cp_packed.vmem_bytes == (16 << 20) - (2 << 20)


def test_vmem_switchslot_scratch_alias_reduces_vmem(fake_ex: ExecSpec):
    """`Tiles.scratch_alias=True` aliases disjoint SwitchSlot VMEM onto `gq_pool`."""
    from vllm_torchtpu.megakernel.core.spec import SwitchSlot

    class _GDNBranch(Module):
        name = "gdn_br"
        reduction = "custom"
        owns_part = True

        def scratch(self, g: FakeGeometry, ex: ExecSpec, plan: Any) -> list[ScratchReq]:
            del g, ex, plan
            return [
                ScratchReq("pg_conv", pltpu.VMEM((32, 256), F32)),  # 32 KiB
                ScratchReq("sbuf", pltpu.VMEM((64, 256), F32)),  # 64 KiB
            ]

    class _QSABranch(Module):
        name = "qsa_br"
        reduction = "custom"
        owns_part = True

        def scratch(self, g: FakeGeometry, ex: ExecSpec, plan: Any) -> list[ScratchReq]:
            del g, ex, plan
            return [
                ScratchReq("qi_s", pltpu.VMEM((64, 256), F32)),  # 64 KiB
                ScratchReq("qi_q", pltpu.VMEM((32, 256), F32)),  # 32 KiB
            ]

    ms = ModelSpec(
        "gq_alias",
        config=FakeGeometry(L=4, att_every=4, H=256),
        layer_type=LayerType(
            "lt",
            slots=(
                SwitchSlot(
                    "mix", branches=(_GDNBranch(), _QSABranch()), branch_counts=(3, 1)
                ),
            ),
        ),
    )
    ex_off = dataclasses.replace(
        fake_ex,
        interpret=False,
        tiles=dataclasses.replace(TINY_TILES, scratch_alias=False),
    )
    ex_on = dataclasses.replace(
        fake_ex,
        interpret=False,
        tiles=dataclasses.replace(TINY_TILES, scratch_alias=True),
    )
    cp_off, scr_off = vmem.build_scratch(ms, ex_off)
    cp_on, scr_on = vmem.build_scratch(ms, ex_on)
    assert not cp_off.scratch_aliases and "gq_pool" not in scr_off
    assert "gq_pool" in scr_on and scr_on["gq_pool"].shape == (768, 128)
    assert cp_on.scratch_aliases == (
        ("pg_conv", "gq_pool", 0, 256, (32, 256), jnp.dtype(F32)),
        ("sbuf", "gq_pool", 256, 512, (64, 256), jnp.dtype(F32)),
        ("qi_s", "gq_pool", 0, 512, (64, 256), jnp.dtype(F32)),
        ("qi_q", "gq_pool", 512, 256, (32, 256), jnp.dtype(F32)),
    )
    by_name = {name: (off, nr) for name, _, off, nr, _, _ in cp_on.scratch_aliases}
    for branch_keys in (("pg_conv", "sbuf"), ("qi_s", "qi_q")):
        spans = sorted(by_name[k] for k in branch_keys)
        for (o0, n0), (o1, _) in zip(spans, spans[1:]):
            assert o0 + n0 <= o1
    assert cp_off.vmem_bytes - cp_on.vmem_bytes == 96 * 1024
    # In interpret mode (typed=True), scratch aliasing is disabled.
    cp_interp, scr_interp = vmem.build_scratch(
        ms, dataclasses.replace(ex_on, interpret=True)
    )
    assert not cp_interp.scratch_aliases and "gq_pool" not in scr_interp


def test_vmem_fp4_expert_ring_omits_epool_and_checks_packing_alignment(
    fake_ex: ExecSpec,
):
    """FP4-only dynamic weights allocate packed u32 rings, omit epool, check align."""
    import jax.numpy as jnp

    from vllm_torchtpu.megakernel.core.errors import MegakernelConfigError
    from vllm_torchtpu.megakernel.core.spec import WeightDecl

    class _Fp4DynMod(Module):
        name = "fp4_dyn"

        def __init__(self, k: int, n: int) -> None:
            self._k, self._n = k, n

        def weights(self, g: FakeGeometry, ex: ExecSpec) -> list[WeightDecl]:
            del g, ex
            return [
                WeightDecl(
                    "e_fp4",
                    self._k,
                    self._n,
                    jnp.float4_e2m1fn,
                    stream_ring="dynamic",
                    lead_dims=(4,),
                )
            ]

    ex = dataclasses.replace(
        fake_ex,
        interpret=False,
        tiles=dataclasses.replace(TINY_TILES, ebank=256 << 10, nbe=2),
    )
    ms_ok = ModelSpec(
        "fp4_ok",
        config=FakeGeometry(L=1, att_every=1, H=256),
        layer_type=LayerType("lt", slots=(_Fp4DynMod(128, 128),)),
    )
    _, scr_ok = vmem.build_scratch(ms_ok, ex)
    assert "ering_e_fp4" in scr_ok
    assert scr_ok["ering_e_fp4"].dtype == jnp.uint32
    assert scr_ok["ering_e_fp4"].shape == (2, 128 // 8, 128)
    assert "epool" not in scr_ok

    p_ok = vmem.plan(ms_ok, ex)
    p_bad = dataclasses.replace(p_ok, tk={**p_ok.tk, "e_fp4": 32})
    with pytest.raises(MegakernelConfigError, match="K % 64 == 0 and N % 128 == 0"):
        vmem.build_scratch(ms_ok, ex, p_bad)

