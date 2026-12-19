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
"""Direct CPU unit tests for `vllm_torchtpu.megakernel.core.weights.loader`."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from tests.megakernel.core.megakernel_fakes import TINY_TILES
from vllm_torchtpu.megakernel.core import planner
from vllm_torchtpu.megakernel.core.decls import (
    HFParamDecl,
    ParamTransform,
    VLLMAlias,
)
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.core.geometry import ModelGeometry
from vllm_torchtpu.megakernel.core.model_def import ModelDef
from vllm_torchtpu.megakernel.core.module import Module
from vllm_torchtpu.megakernel.core.modules import MoEModule, Norm
from vllm_torchtpu.megakernel.core.modules.norm import NormModule
from vllm_torchtpu.megakernel.core.ops import BF16, F32, FP8, round_up
from vllm_torchtpu.megakernel.core.spec import (
    LayerType,
    ModelSpec,
    SmallField,
    SwitchSlot,
    WeightDecl,
)
from vllm_torchtpu.megakernel.core.weights.loader import (
    MappingWeightSource,
    load_weights,
)
from vllm_torchtpu.megakernel.core.weights.logical import (
    _resolve_norm_mod,
    load_logical_weights,
    resolve_spec_and_norms,
)
from vllm_torchtpu.megakernel.core.weights.spec_inputs import shard_eplb_hf_params


class _MiniLinearModule(Module):
    """Minimal declarative module covering fusion, sharding, HBM, and padded smalls."""

    name = "mini_linear"
    reduction = "allreduce"
    input_norm = "in_norm"

    def weights(self, g: Any, ex: ExecSpec) -> list[WeightDecl]:
        H = int(g.H)
        hr = H // ex.R
        # `w13` has `N = 2 * H` per rank (`256 x 512` fp8 = 128 KiB) so a 64 KiB
        # bank splits it into `nt == 2, tk == 128` tiles while `w2` (`128 x 256`
        # bf16 = 64 KiB) fits in 1 tile.
        return [
            WeightDecl("w13", K=H, N=2 * H, dtype=FP8, stream_ring="static"),
            WeightDecl("w2", K=hr, N=H, dtype=BF16, stream_ring="static"),
            WeightDecl(
                "ws",
                K=1,
                N=hr,
                dtype=F32,
                stream_ring="hbm",
                lead_dims=(2,),
            ),
        ]

    def smalls(self, g: Any, ex: ExecSpec) -> list[SmallField]:
        H = int(g.H)
        return [
            SmallField("in_norm", H),
            SmallField("w13_s", 2 * H),
            SmallField("bias_pad", 32),
        ]

    def shared_widths(self, g: Any, ex: ExecSpec) -> dict[str, int]:
        del ex
        return {"acc": 2 * int(g.H), "xb2": int(g.H)}

    def hf_params(self, *, g: Any = None) -> list[HFParamDecl]:
        H = int(g.H)
        n_full_half = 2 * H
        return [
            HFParamDecl(
                name="w_gate",
                hf_name="w_gate.weight",
                shape=(H, n_full_half),
                dtype=FP8,
                transform=ParamTransform(shard_axis=-1, fuse_into="w13", fuse_order=0),
                vllm_aliases=(
                    VLLMAlias(
                        source="proj_w13",
                        targets=("w_gate", "w_up"),
                        scale_targets=("w_gate_s", "w_up_s"),
                    ),
                ),
            ),
            HFParamDecl(
                name="w_up",
                hf_name="w_up.weight",
                shape=(H, n_full_half),
                dtype=FP8,
                transform=ParamTransform(shard_axis=-1, fuse_into="w13", fuse_order=1),
            ),
            HFParamDecl(
                name="w_gate_s",
                hf_name="w_gate.weight_scale",
                shape=(n_full_half,),
                dtype=F32,
                transform=ParamTransform(
                    shard_axis=-1,
                    fuse_into="w13_s",
                    fuse_order=0,
                    small_field="w13_s",
                ),
            ),
            HFParamDecl(
                name="w_up_s",
                hf_name="w_up.weight_scale",
                shape=(n_full_half,),
                dtype=F32,
                transform=ParamTransform(
                    shard_axis=-1,
                    fuse_into="w13_s",
                    fuse_order=1,
                    small_field="w13_s",
                ),
            ),
            HFParamDecl(
                name="w2",
                hf_name="w2.weight",
                shape=(H, H),
                dtype=BF16,
                transform=ParamTransform(shard_axis=0),
            ),
            HFParamDecl(
                name="ws",
                hf_name="ws.weight",
                shape=(2, 1, H),
                dtype=F32,
                transform=ParamTransform(shard_axis=-1),
            ),
            HFParamDecl(
                name="bias_pad",
                hf_name="bias_pad.weight",
                shape=(64,),
                dtype=F32,
                transform=ParamTransform(shard_axis=-1, small_field="bias_pad"),
            ),
        ]


_DEFAULT_FINAL_NORM = Norm.bind("norm", zero_centered=True)


def _spec_model_def(
    name: str,
    slots: tuple[Module | SwitchSlot, ...],
    *,
    pre_norm: Any = None,
    post_norm: Any = None,
    final_norm: Any = _DEFAULT_FINAL_NORM,
) -> type[ModelDef]:
    """Build a minimal `ModelDef` subclass wrapping custom `slots` for loader tests."""
    sched = SimpleNamespace(pre_norm=pre_norm, post_norm=post_norm)

    class _Def(ModelDef):
        schedule: Any = sched

        @classmethod
        def to_model_spec(cls, hf_config_or_geom: Any = None, **kw: Any) -> ModelSpec:
            del kw
            return ModelSpec(
                name,
                config=hf_config_or_geom,
                layer_type=LayerType(f"{name}_layer", slots=slots),
            )

    _Def.name = name
    _Def.final_norm = final_norm
    return _Def


_MiniLinearModel = _spec_model_def(
    "test_mini_linear",
    (_MiniLinearModule(),),
    pre_norm=Norm.bind("input_layernorm", zero_centered=True, small_field="in_norm"),
)


def _mini_geom(L: int = 2, H: int = 256, *, e_slots: int = 68) -> ModelGeometry:
    return ModelGeometry(
        L=L,
        att_every=1,
        H=H,
        NH=2,
        NKV=2,
        HD=128,
        ROT=32,
        KH=2,
        VH=2,
        KD=128,
        VD=128,
        E=128,
        TOPK=2,
        I=128,
        IS=256,
        moe_tp=False,
        e_slots=e_slots,
        zero_centered_norm=True,
    )


def _build_mini_logical_and_full(
    *,
    L: int = 2,
    H: int = 256,
    R: int = 2,
    seed: int = 7,
    ws_dtype: Any = np.float32,
    norm_dtype: Any = np.float32,
    rank_final_norm: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct independent ground-truth full arrays and rank-sliced logical map."""
    rng = np.random.default_rng(seed)
    n_full_half = 2 * H
    full_w_gate = jnp.asarray(
        rng.normal(0.0, 0.25, size=(L, H, n_full_half)).astype(np.float32)
    ).astype(FP8)
    full_w_up = jnp.asarray(
        rng.normal(0.0, 0.25, size=(L, H, n_full_half)).astype(np.float32)
    ).astype(FP8)
    full_w_gate_s = rng.uniform(0.01, 0.05, size=(L, n_full_half)).astype(np.float32)
    full_w_up_s = rng.uniform(0.01, 0.05, size=(L, n_full_half)).astype(np.float32)
    full_w2 = jnp.asarray(
        rng.normal(0.0, 0.1, size=(L, H, H)).astype(np.float32)
    ).astype(BF16)
    full_ws = jnp.asarray(
        rng.normal(0.0, 0.2, size=(L, 2, 1, H)).astype(np.float32)
    ).astype(ws_dtype)
    full_bias = jnp.asarray(
        rng.normal(0.0, 0.1, size=(L, 64)).astype(np.float32)
    ).astype(norm_dtype)
    in_norm = jnp.asarray(rng.normal(1.0, 0.05, size=(L, H)).astype(np.float32)).astype(
        norm_dtype
    )
    if rank_final_norm:
        final_norm = jnp.asarray(
            rng.normal(1.0, 0.05, size=(R, H)).astype(np.float32)
        ).astype(norm_dtype)
    else:
        final_norm = jnp.asarray(
            rng.normal(1.0, 0.05, size=(H,)).astype(np.float32)
        ).astype(norm_dtype)

    # Slice full arrays independently across `R` ranks (column-split vs row-split).
    gate_sh = jnp.stack(jnp.split(full_w_gate, R, axis=-1), axis=0)
    up_sh = jnp.stack(jnp.split(full_w_up, R, axis=-1), axis=0)
    gate_s_sh = jnp.stack(jnp.split(jnp.asarray(full_w_gate_s), R, axis=-1), axis=0)
    up_s_sh = jnp.stack(jnp.split(jnp.asarray(full_w_up_s), R, axis=-1), axis=0)
    w2_sh = jnp.stack(jnp.split(full_w2, R, axis=1), axis=0)
    ws_sh = jnp.stack(jnp.split(full_ws, R, axis=-1), axis=0)
    bias_sh = jnp.stack(jnp.split(full_bias, R, axis=-1), axis=0)

    logical = {
        "w_gate": gate_sh,
        "w_up": up_sh,
        "w_gate_s": gate_s_sh,
        "w_up_s": up_s_sh,
        "w2": w2_sh,
        "ws": ws_sh,
        "bias_pad": bias_sh,
        "in_norm": in_norm,
        "final_norm": final_norm,
    }
    full = {
        "w_gate": full_w_gate,
        "w_up": full_w_up,
        "w_gate_s": full_w_gate_s,
        "w_up_s": full_w_up_s,
        "w2": full_w2,
        "ws": full_ws,
        "bias_pad": full_bias,
        "in_norm": in_norm,
        "final_norm": final_norm,
    }
    return logical, full


def test_load_weights_default_vs_merged_tiles_and_multirank_reassembly():
    """Default tiled vs `merged_tiles=True` packing and `R=2` multi-rank
    reassembly match an independent numpy reference bit-for-bit."""
    L, H, R = 2, 256, 2
    g = _mini_geom(L=L, H=H)
    # 64 KiB bank forces `nt == 2, tk == 128` on `w13` (`256 x 512` fp8 = 128 KiB)
    # while `w2` (`128 x 256` bf16 = 64 KiB) fits in 1 tile.
    tiles = dataclasses.replace(TINY_TILES, bank=64 << 10, nbd=4)
    ex = ExecSpec(B=4, T=1, R=R, ctx=128, tiles=tiles, interpret=True)
    logical, full = _build_mini_logical_and_full(L=L, H=H, R=R, seed=11)
    src = MappingWeightSource(logical)

    loaded_tiled = [
        load_weights(_MiniLinearModel, ex, src, g=g, tp_rank=r) for r in range(R)
    ]
    loaded_merged = [
        load_weights(_MiniLinearModel, ex, src, g=g, tp_rank=r, merged_tiles=True)
        for r in range(R)
    ]

    p = loaded_tiled[0]["plan"]
    assert p.nt["w13"] == 2 and p.tk["w13"] == 128
    assert p.nt["w2"] == 1 and p.tk["w2"] == 128

    # Check every per-rank packed tensor against independent numpy construction.
    hr = H // R
    n_w13 = 2 * H
    half_r = H
    for r in range(R):
        wt, wm = loaded_tiled[r], loaded_merged[r]
        # `w13` fuses `[w_gate[r], w_up[r]]` along axis=-1.
        exp_w13 = np.concatenate(
            [
                np.asarray(full["w_gate"][:, :, r * half_r : (r + 1) * half_r]).view(
                    np.uint8
                ),
                np.asarray(full["w_up"][:, :, r * half_r : (r + 1) * half_r]).view(
                    np.uint8
                ),
            ],
            axis=-1,
        )
        assert wt["w13"].shape == (L, 2, 128, n_w13)
        assert wm["w13"].shape == (L, H, n_w13)
        np.testing.assert_array_equal(
            np.asarray(wt["w13"]).view(np.uint8), exp_w13.reshape(L, 2, 128, n_w13)
        )
        np.testing.assert_array_equal(np.asarray(wm["w13"]).view(np.uint8), exp_w13)

        # `w2` is row-sharded along K (`axis=1` of `(L, H, H)`).
        exp_w2 = np.asarray(full["w2"][:, r * hr : (r + 1) * hr, :]).view(np.uint16)
        assert wt["w2"].shape == (L, 1, 128, H)
        assert wm["w2"].shape == (L, hr, H)
        np.testing.assert_array_equal(
            np.asarray(wt["w2"]).view(np.uint16), exp_w2.reshape(L, 1, 128, H)
        )
        np.testing.assert_array_equal(np.asarray(wm["w2"]).view(np.uint16), exp_w2)

        # HBM weight `ws` keeps `(L, 2, 1, hr)` tiled and squeezes `K=1` when merged.
        exp_ws = np.asarray(full["ws"][:, :, :, r * hr : (r + 1) * hr], np.float32)
        assert wt["ws"].shape == (L, 2, 1, hr)
        assert wm["ws"].shape == (L, 2, hr)
        np.testing.assert_array_equal(np.asarray(wt["ws"]), exp_ws)
        np.testing.assert_array_equal(np.asarray(wm["ws"]), exp_ws.reshape(L, 2, hr))

        # `smalls`: check each field offset, exact values, and 128-lane zero padding.
        sm_np = np.asarray(wt["smalls"], dtype=np.float32)
        assert sm_np.shape == (L, 1, p.smalls_width)
        in_o, in_w = p.smalls_layout["in_norm"]
        np.testing.assert_array_equal(
            sm_np[:, 0, in_o : in_o + in_w], np.asarray(full["in_norm"], np.float32)
        )
        w13s_o, w13s_w = p.smalls_layout["w13_s"]
        exp_w13_s = np.concatenate(
            [
                full["w_gate_s"][:, r * half_r : (r + 1) * half_r],
                full["w_up_s"][:, r * half_r : (r + 1) * half_r],
            ],
            axis=-1,
        )
        np.testing.assert_array_equal(sm_np[:, 0, w13s_o : w13s_o + w13s_w], exp_w13_s)
        bp_o, bp_w = p.smalls_layout["bias_pad"]
        assert bp_w == 32
        exp_bp = np.asarray(full["bias_pad"][:, r * 32 : (r + 1) * 32], np.float32)
        np.testing.assert_array_equal(sm_np[:, 0, bp_o : bp_o + bp_w], exp_bp)
        # Padding up to `round_up(32, 128) == 128` must be strictly zero.
        np.testing.assert_array_equal(
            sm_np[:, 0, bp_o + bp_w : bp_o + round_up(bp_w, 128)], 0.0
        )

        # `final_norm` and `w_flat` ordering match `plan.w_names`.
        np.testing.assert_array_equal(
            np.asarray(wt["final_norm"]),
            np.asarray(full["final_norm"], np.float32).reshape(1, H),
        )
        assert len(wt["w_flat"]) == len(p.w_names)
        for arr_flat, k in zip(wt["w_flat"], p.w_names, strict=True):
            np.testing.assert_array_equal(
                np.asarray(arr_flat).view(np.uint8), np.asarray(wt[k]).view(np.uint8)
            )

    # Multi-rank reassembly from untiled rank 0 and rank 1 reproduces full tensors.
    w13_r0 = np.asarray(loaded_tiled[0]["w13"]).reshape(L, H, n_w13).view(np.uint8)
    w13_r1 = np.asarray(loaded_tiled[1]["w13"]).reshape(L, H, n_w13).view(np.uint8)
    reassembled_gate = np.concatenate(
        [w13_r0[:, :, :half_r], w13_r1[:, :, :half_r]], -1
    )
    reassembled_up = np.concatenate([w13_r0[:, :, half_r:], w13_r1[:, :, half_r:]], -1)
    np.testing.assert_array_equal(
        reassembled_gate, np.asarray(full["w_gate"]).view(np.uint8)
    )
    np.testing.assert_array_equal(
        reassembled_up, np.asarray(full["w_up"]).view(np.uint8)
    )

    reassembled_w2 = np.concatenate(
        [
            np.asarray(loaded_tiled[r]["w2"]).reshape(L, hr, H).view(np.uint16)
            for r in range(R)
        ],
        axis=1,
    )
    np.testing.assert_array_equal(
        reassembled_w2, np.asarray(full["w2"]).view(np.uint16)
    )

    reassembled_ws = np.concatenate(
        [np.asarray(loaded_merged[r]["ws"]) for r in range(R)], axis=-1
    )
    np.testing.assert_array_equal(
        reassembled_ws, np.asarray(full["ws"], np.float32).reshape(L, 2, H)
    )

    bp_o, bp_w = p.smalls_layout["bias_pad"]
    reassembled_bp = np.concatenate(
        [
            np.asarray(loaded_tiled[r]["smalls"])[:, 0, bp_o : bp_o + bp_w]
            for r in range(R)
        ],
        axis=-1,
    )
    np.testing.assert_array_equal(
        reassembled_bp, np.asarray(full["bias_pad"], np.float32)
    )


def test_load_weights_eplb_expert_placement_copies_and_per_layer_layout():
    """EPLB path places primary and redundant expert copies across ranks, encodes
    `ecopy` from `e_cores` or explicit `ecopy`, and handles `stack_e=False`."""
    L, H, R, E, inter, IS = 2, 256, 2, 128, 128, 256
    ER, EW = E // R, 68
    ISR = IS // R
    g = _mini_geom(L=L, H=H, e_slots=EW)
    eplb_model = _spec_model_def(
        "test_tiny_eplb_moe",
        (_MiniLinearModule(), MoEModule(geometry=g, moe_tp=False, e_slots=EW)),
        pre_norm=Norm.bind(
            "input_layernorm", zero_centered=True, small_field="in_norm"
        ),
        post_norm=Norm.bind(
            "post_attention_layernorm", zero_centered=True, small_field="post_norm"
        ),
    )
    tiles = dataclasses.replace(TINY_TILES, bank=64 << 10, ebank=64 << 10, nbd=6, nbe=6)
    ex_stacked = ExecSpec(B=4, T=1, R=R, ctx=128, stack_e=True, tiles=tiles)
    ex_per_layer = ExecSpec(B=4, T=1, R=R, ctx=128, stack_e=False, tiles=tiles)

    logical, _ = _build_mini_logical_and_full(L=L, H=H, R=R, seed=23)
    rng = np.random.default_rng(29)

    # Independent full expert bank `[L, E, ...]` and custom per-layer `e_cores`.
    full_e13 = jnp.asarray(
        rng.normal(0.0, 0.25, size=(L, E, H, 2 * inter)).astype(np.float32)
    ).astype(FP8)
    full_e2 = jnp.asarray(
        rng.normal(0.0, 0.25, size=(L, E, inter, H)).astype(np.float32)
    ).astype(FP8)
    full_e13_s = rng.uniform(0.01, 0.05, size=(L, E, 2 * inter)).astype(np.float32)
    full_e2_s = rng.uniform(0.01, 0.05, size=(L, E, H)).astype(np.float32)

    # Layer 0 and layer 1 place distinct redundant copies in slots `ER..EW-1`.
    p0 = list(range(0, ER))
    p1 = list(range(ER, E))
    e_cores = [
        [p0 + [65, 70, 99, 120], p1 + [1, 17, 42, 63]],
        [p0 + [66, 80, 105, 127], p1 + [3, 21, 50, 60]],
    ]
    idx_np = np.asarray(e_cores, dtype=np.int32)  # [L, R, EW]
    l_idx = np.arange(L, dtype=np.int32)[:, None, None]

    def _gather_e(arr: Any) -> Any:
        # Independent numpy gather `[L, R, EW, ...] -> [R, L, EW, ...]`.
        np_a = np.asarray(arr)
        gath = np.transpose(np_a[l_idx, idx_np], (1, 0, *range(2, np_a.ndim + 1)))
        return jnp.asarray(gath)

    logical.update(
        {
            "post_norm": rng.normal(1.0, 0.05, size=(L, H)).astype(np.float32),
            "router": jnp.asarray(
                rng.normal(0.0, 0.1, size=(L, H, E)).astype(np.float32)
            ).astype(BF16),
            "sh_gate": rng.normal(0.0, 0.05, size=(L, H)).astype(np.float32),
            "sh13": jnp.asarray(
                rng.normal(0.0, 0.25, size=(R, L, H, 2 * ISR)).astype(np.float32)
            ).astype(FP8),
            "sh13_s": rng.uniform(0.01, 0.05, size=(R, L, 2 * ISR)).astype(np.float32),
            "sh2": jnp.asarray(
                rng.normal(0.0, 0.25, size=(R, L, ISR, H)).astype(np.float32)
            ).astype(FP8),
            "sh2_s": rng.uniform(0.01, 0.05, size=(R, L, H)).astype(np.float32),
            "e13": _gather_e(full_e13),
            "e2": _gather_e(full_e2),
            "e13_s": _gather_e(full_e13_s),
            "e2_s": _gather_e(full_e2_s),
            "e_cores": e_cores,
        }
    )

    src_ecores = MappingWeightSource(logical)
    loaded = [
        load_weights(eplb_model, ex_stacked, src_ecores, g=g, tp_rank=r)
        for r in range(R)
    ]
    p = loaded[0]["plan"]
    ec_off, ec_w = p.smalls_layout["ecopy"]
    assert ec_w == E

    # Verify primary reassembly + redundant expert copies + encoded `ecopy` rows.
    e13_untiled = [
        np.asarray(loaded[r]["e13"]).reshape(L, EW, H, 2 * inter).view(np.uint8)
        for r in range(R)
    ]
    e2_untiled = [
        np.asarray(loaded[r]["e2"]).reshape(L, EW, inter, H).view(np.uint8)
        for r in range(R)
    ]
    es_loaded = [np.asarray(loaded[r]["es"], np.float32) for r in range(R)]
    full_es = np.concatenate([full_e13_s, full_e2_s], axis=-1)

    # Primary slots `0..ER-1` across ranks reassemble to the full `[L, E, ...]` bank.
    np.testing.assert_array_equal(
        np.concatenate([e13_untiled[r][:, :ER] for r in range(R)], axis=1),
        np.asarray(full_e13).view(np.uint8),
    )
    np.testing.assert_array_equal(
        np.concatenate([e2_untiled[r][:, :ER] for r in range(R)], axis=1),
        np.asarray(full_e2).view(np.uint8),
    )
    np.testing.assert_array_equal(
        np.concatenate([es_loaded[r][:, :ER, 0, :] for r in range(R)], axis=1),
        full_es,
    )

    # Every redundant slot `ER..EW-1` matches its source expert bit-for-bit.
    for lyr in range(L):
        want_ecopy = np.asarray(
            planner.encode_ecopy(E, ER, EW, False, e_cores[lyr]), dtype=np.float32
        )
        for r in range(R):
            sm_r = np.asarray(loaded[r]["smalls"], np.float32)
            np.testing.assert_array_equal(sm_r[lyr, 0, ec_off : ec_off + E], want_ecopy)
            np.testing.assert_array_equal(
                sm_r[lyr, 0, ec_off + E : ec_off + round_up(E, 128)], 0.0
            )
            for s in range(ER, EW):
                src_e = e_cores[lyr][r][s]
                np.testing.assert_array_equal(
                    e13_untiled[r][lyr, s],
                    np.asarray(full_e13[lyr, src_e]).view(np.uint8),
                )
                np.testing.assert_array_equal(
                    e2_untiled[r][lyr, s],
                    np.asarray(full_e2[lyr, src_e]).view(np.uint8),
                )
                np.testing.assert_array_equal(
                    es_loaded[r][lyr, s, 0], full_es[lyr, src_e]
                )

    # Explicit `ecopy` key in mapping overrides `e_cores`; omitting both zero-fills.
    explicit_ecopy = np.arange(L * E, dtype=np.float32).reshape(L, E)
    logical_explicit = {
        **{k: v for k, v in logical.items() if k != "e_cores"},
        "ecopy": explicit_ecopy,
    }
    w_exp = load_weights(
        eplb_model,
        ex_stacked,
        MappingWeightSource(logical_explicit),
        g=g,
        tp_rank=0,
    )
    np.testing.assert_array_equal(
        np.asarray(w_exp["smalls"])[:, 0, ec_off : ec_off + E], explicit_ecopy
    )

    logical_no_ecopy = {k: v for k, v in logical.items() if k != "e_cores"}
    w_zero_ec = load_weights(
        eplb_model,
        ex_stacked,
        MappingWeightSource(logical_no_ecopy),
        g=g,
        tp_rank=0,
    )
    np.testing.assert_array_equal(
        np.asarray(w_zero_ec["smalls"])[:, 0, ec_off : ec_off + E], 0.0
    )

    # `stack_e=False` emits per-layer tuples for dynamic `e13`/`e2`.
    w_pl = load_weights(
        eplb_model,
        ex_per_layer,
        src_ecores,
        g=g,
        tp_rank=0,
        merged_tiles=True,
    )
    assert isinstance(w_pl["e13"], tuple) and len(w_pl["e13"]) == L
    assert isinstance(w_pl["e2"], tuple) and len(w_pl["e2"]) == L
    assert w_pl["e13"][0].shape == (EW, H, 2 * inter)
    assert w_pl["es"].shape == (L, EW, 2 * inter + H)
    np.testing.assert_array_equal(
        np.asarray(w_pl["e13"][1]).view(np.uint8), e13_untiled[0][1]
    )


def test_load_weights_dtype_handling_alias_lookup_and_passthrough():
    """Dtype casting (static, dynamic, HBM, smalls, final_norm), rank-indexed
    `final_norm`, real `vllm_aliases` dispatch, and `supports_passthrough()`."""
    L, H, R = 2, 256, 2
    g = _mini_geom(L=L, H=H)
    tiles = dataclasses.replace(TINY_TILES, bank=64 << 10, nbd=4)
    ex = ExecSpec(B=4, T=1, R=R, ctx=128, tiles=tiles, interpret=True)
    logical, full = _build_mini_logical_and_full(
        L=L,
        H=H,
        R=R,
        seed=41,
        ws_dtype=BF16,
        norm_dtype=jnp.float16,
        rank_final_norm=True,
    )
    # Supply BF16-declared static weight `w2` as F32 to verify `load_weights`
    # casts static weights to `wd.dtype` (matching `pack_spec_logical_weights`).
    rng_w2 = np.random.default_rng(42)
    full_w2_f32 = rng_w2.normal(0.0, 0.1, size=(L, H, H)).astype(np.float32)
    logical_f32_w2 = {
        **logical,
        "w2": jnp.stack(jnp.split(jnp.asarray(full_w2_f32), R, axis=1), axis=0),
    }

    # Build a stub `WeightSource` holding ONLY the fused alias `proj_w13` (+ its
    # scale `proj_w13_s`), with `w_gate`/`w_up`/`w_gate_s`/`w_up_s` removed, and
    # record every `resolve_alias` invocation to prove the `vllm_aliases` branch
    # actually ran.
    half_r = H
    proj_w13_buf = jnp.concatenate([logical["w_gate"], logical["w_up"]], axis=-1)
    proj_w13_s_buf = jnp.concatenate([logical["w_gate_s"], logical["w_up_s"]], axis=-1)
    alias_only_base = {
        k: v
        for k, v in logical_f32_w2.items()
        if k not in ("w_gate", "w_up", "w_gate_s", "w_up_s")
    }
    alias_calls: list[tuple[int, str, tuple[str, ...], tuple[str, ...]]] = []

    class _AliasRecordingSource(MappingWeightSource):
        def has_layer_alias(self, lyr: int, ord_idx: int, source_name: str) -> bool:
            del lyr, ord_idx
            return source_name == "proj_w13"

        def resolve_alias(
            self,
            lyr: int,
            ord_idx: int,
            alias: VLLMAlias,
            target_decls: Any,
            scale_decls: Any,
            *,
            R: int,
            tp_rank: int,
            fuse_groups: Any = None,
        ) -> dict[str, Any]:
            alias_calls.append(
                (
                    lyr,
                    alias.source,
                    tuple(d.name for d in target_decls),
                    tuple(scale_decls),
                )
            )
            if alias.source == "proj_w13":
                w_slice = proj_w13_buf[tp_rank, ord_idx]
                s_slice = proj_w13_s_buf[tp_rank, ord_idx]
                return {
                    "w_gate": w_slice[:, :half_r],
                    "w_up": w_slice[:, half_r:],
                    "w_gate_s": s_slice[:half_r],
                    "w_up_s": s_slice[half_r:],
                }
            return super().resolve_alias(
                lyr,
                ord_idx,
                alias,
                target_decls,
                scale_decls,
                R=R,
                tp_rank=tp_rank,
                fuse_groups=fuse_groups,
            )

    src = _AliasRecordingSource(alias_only_base)
    w0 = load_weights(_MiniLinearModel, ex, src, g=g, tp_rank=0)
    run0_calls = list(alias_calls)
    alias_calls.clear()
    w0_merged = load_weights(
        _MiniLinearModel, ex, src, g=g, tp_rank=0, merged_tiles=True
    )
    w1 = load_weights(_MiniLinearModel, ex, src, g=g, tp_rank=1)

    # Confirm the `proj_w13` alias was chosen once per layer with both target
    # decls and both scale decls, and `w_up`/`w_gate_s`/`w_up_s` were skipped.
    proj_calls = [c for c in run0_calls if c[1] == "proj_w13"]
    assert proj_calls == [
        (0, "proj_w13", ("w_gate", "w_up"), ("w_gate_s", "w_up_s")),
        (1, "proj_w13", ("w_gate", "w_up"), ("w_gate_s", "w_up_s")),
    ]
    assert not any(c[1] in ("w_gate", "w_up", "w_gate_s", "w_up_s") for c in run0_calls)
    # Verify the alias-resolved `w13` and `w13_s` match independent numpy arrays.
    p0 = w0["plan"]
    w13s_o, w13s_w = p0.smalls_layout["w13_s"]
    for r, wr in ((0, w0), (1, w1)):
        exp_w13 = np.concatenate(
            [
                np.asarray(full["w_gate"][:, :, r * half_r : (r + 1) * half_r]).view(
                    np.uint8
                ),
                np.asarray(full["w_up"][:, :, r * half_r : (r + 1) * half_r]).view(
                    np.uint8
                ),
            ],
            axis=-1,
        )
        np.testing.assert_array_equal(
            np.asarray(wr["w13"]).view(np.uint8).reshape(exp_w13.shape), exp_w13
        )
        exp_w13_s = np.concatenate(
            [
                full["w_gate_s"][:, r * half_r : (r + 1) * half_r],
                full["w_up_s"][:, r * half_r : (r + 1) * half_r],
            ],
            axis=-1,
        )
        np.testing.assert_array_equal(
            np.asarray(wr["smalls"])[:, 0, w13s_o : w13s_o + w13s_w], exp_w13_s
        )

    # Static weights keep FP8 and cast F32 `w2` to BF16 (tiled and merged).
    assert jnp.dtype(w0["w13"].dtype) == jnp.dtype(FP8)
    assert jnp.dtype(w0["w2"].dtype) == jnp.dtype(BF16)
    assert jnp.dtype(w0_merged["w2"].dtype) == jnp.dtype(BF16)
    exp_w2_r0_bf16 = np.asarray(
        jnp.asarray(full_w2_f32[:, : H // R, :], dtype=BF16)
    ).view(np.uint16)
    np.testing.assert_array_equal(
        np.asarray(w0["w2"]).view(np.uint16).reshape(exp_w2_r0_bf16.shape),
        exp_w2_r0_bf16,
    )
    np.testing.assert_array_equal(
        np.asarray(w0_merged["w2"]).view(np.uint16), exp_w2_r0_bf16
    )

    # HBM weight (`ws`), `smalls`, and `final_norm` cast BF16/F16 inputs to F32.
    assert jnp.dtype(w0["ws"].dtype) == jnp.dtype(F32)
    assert jnp.dtype(w0["smalls"].dtype) == jnp.dtype(F32)
    assert jnp.dtype(w0["final_norm"].dtype) == jnp.dtype(F32)
    np.testing.assert_array_equal(
        np.asarray(w0["ws"]),
        np.asarray(full["ws"][:, :, :, : H // 2], dtype=np.float32),
    )
    # Rank-indexed `final_norm` `(R, H)` selects the matching rank slice.
    np.testing.assert_array_equal(
        np.asarray(w0["final_norm"]),
        np.asarray(full["final_norm"][0], dtype=np.float32).reshape(1, H),
    )
    np.testing.assert_array_equal(
        np.asarray(w1["final_norm"]),
        np.asarray(full["final_norm"][1], dtype=np.float32).reshape(1, H),
    )

    # `supports_passthrough() == True` passes `per_layer` dynamic weights untiled
    # and casts mismatched dtypes to `wd.dtype`.
    class _DynMod(Module):
        name = "dyn_mod"
        reduction = "allreduce"
        input_norm = "in_norm"

        def __init__(self, dt: Any = FP8) -> None:
            super().__init__()
            self._dt = dt

        def weights(self, g: Any, ex: ExecSpec) -> list[WeightDecl]:
            lay = "stacked" if ex.stack_e else "per_layer"
            return [
                WeightDecl(
                    "edyn",
                    K=int(g.H),
                    N=128,
                    dtype=self._dt,
                    stream_ring="dynamic",
                    layout=lay,
                    lead_dims=(2,),
                )
            ]

        def smalls(self, g: Any, ex: ExecSpec) -> list[SmallField]:
            del ex
            return [SmallField("in_norm", int(g.H))]

        def shared_widths(self, g: Any, ex: ExecSpec) -> dict[str, int]:
            del ex
            return {"acc": int(g.H)}

        def hf_params(self, *, g: Any = None) -> list[HFParamDecl]:
            return [
                HFParamDecl(
                    name="edyn",
                    hf_name="edyn.weight",
                    shape=(2, int(g.H), 128),
                    dtype=self._dt,
                )
            ]

    dyn_model = _spec_model_def(
        "test_dyn_passthrough",
        (_DynMod(FP8),),
        pre_norm=Norm.bind(
            "input_layernorm", zero_centered=True, small_field="in_norm"
        ),
    )

    class _PassthroughSource(MappingWeightSource):
        def supports_passthrough(self) -> bool:
            return True

    ex_pt = ExecSpec(B=4, T=1, R=1, ctx=128, stack_e=False, tiles=tiles)
    rng = np.random.default_rng(43)
    edyn = jnp.asarray(rng.normal(0.0, 0.2, size=(L, 2, H, 128)), dtype=F32).astype(FP8)
    pt_map = {
        "edyn": edyn,
        "in_norm": jnp.ones((L, H), dtype=F32),
        "final_norm": jnp.ones((H,), dtype=F32),
    }
    w_pt = load_weights(dyn_model, ex_pt, _PassthroughSource(pt_map), g=g, tp_rank=0)
    assert isinstance(w_pt["edyn"], tuple) and len(w_pt["edyn"]) == L
    assert w_pt["edyn"][0].shape == (2, H, 128)
    np.testing.assert_array_equal(
        np.asarray(w_pt["edyn"][1]).view(np.uint8), np.asarray(edyn[1]).view(np.uint8)
    )

    # Passthrough with mismatched F32 input casts to declared BF16.
    dyn_bf16_model = _spec_model_def(
        "test_dyn_passthrough_bf16",
        (_DynMod(BF16),),
        pre_norm=Norm.bind(
            "input_layernorm", zero_centered=True, small_field="in_norm"
        ),
    )
    edyn_f32 = jnp.asarray(rng.normal(0.0, 0.2, size=(L, 2, H, 128)), dtype=F32)
    w_pt_bf16 = load_weights(
        dyn_bf16_model,
        ex_pt,
        _PassthroughSource({**pt_map, "edyn": edyn_f32}),
        g=g,
        tp_rank=0,
    )
    assert jnp.dtype(w_pt_bf16["edyn"][0].dtype) == jnp.dtype(BF16)
    np.testing.assert_array_equal(
        np.asarray(w_pt_bf16["edyn"][0]).view(np.uint16),
        np.asarray(edyn_f32[0].astype(BF16)).view(np.uint16),
    )


def test_load_weights_validation_errors():
    """Missing keys, wrong weight shapes, unknown small_field names, unpopulated
    smalls, small-field overflows, and invalid `ModelDef` raise clear errors."""
    L, H, R = 2, 256, 2
    g = _mini_geom(L=L, H=H)
    tiles = dataclasses.replace(TINY_TILES, bank=64 << 10, nbd=4)
    ex = ExecSpec(B=4, T=1, R=R, ctx=128, tiles=tiles, interpret=True)
    logical, _ = _build_mini_logical_and_full(L=L, H=H, R=R, seed=55)

    # 1. Non-ModelDef class rejected.
    with pytest.raises(TypeError, match="Expected a ModelDef subclass"):
        load_weights(object(), ex, MappingWeightSource(logical), g=g)

    # 2. Missing parameter key raises ValueError naming layer, param, and aliases.
    missing_gate = {k: v for k, v in logical.items() if k != "w_gate"}
    with pytest.raises(
        ValueError,
        match=(
            r"Layer 0 \(mini_linear\[0\]\): missing parameter 'w_gate';"
            r" tried aliases \['proj_w13'\]"
        ),
    ):
        load_weights(_MiniLinearModel, ex, MappingWeightSource(missing_gate), g=g)

    # 2b. `MappingWeightSource.has_layer_alias` does NOT treat a vLLM alias key
    #     (`proj_w13`) as a logical layer key: a mapping holding only `proj_w13`
    #     raises `missing parameter` instead of `KeyError: 'w13'`.
    alias_only = {
        **{k: v for k, v in logical.items() if k not in ("w_gate", "w_up")},
        "proj_w13": logical["w_gate"],
    }
    alias_src = MappingWeightSource(alias_only)
    assert alias_src.has_layer_param(0, 0, "w2") is True
    with pytest.raises(
        ValueError,
        match=(
            r"Layer 0 \(mini_linear\[0\]\): missing parameter 'w_gate';"
            r" tried aliases \['proj_w13'\]"
        ),
    ):
        load_weights(_MiniLinearModel, ex, alias_src, g=g)

    # 3. Missing `final_norm` key in mapping raises KeyError.
    missing_fn = {k: v for k, v in logical.items() if k != "final_norm"}
    with pytest.raises(KeyError, match="final_norm"):
        load_weights(_MiniLinearModel, ex, MappingWeightSource(missing_fn), g=g)

    # 4. Wrong static/dynamic weight shape raises ValueError with got vs expected.
    bad_shape = {**logical, "w2": jnp.zeros((R, L, H // R, H // 2), dtype=BF16)}
    with pytest.raises(
        ValueError,
        match=r"Layer 0 weight 'w2' has shape \(128, 128\), expected \(128, 256\)",
    ):
        load_weights(_MiniLinearModel, ex, MappingWeightSource(bad_shape), g=g)

    # 5. Small-field length exceeding declared width raises ValueError.
    bad_small = {**logical, "bias_pad": jnp.zeros((R, L, 64), dtype=F32)}
    with pytest.raises(ValueError, match=r"smalls field 'bias_pad': 64 > 32"):
        load_weights(_MiniLinearModel, ex, MappingWeightSource(bad_small), g=g)

    # 6. Unknown `small_field` name on `HFParamDecl` not in `plan.smalls_layout`.
    class _UnknownSmallFieldMod(_MiniLinearModule):
        name = "unknown_sf_mod"

        def hf_params(self, *, g: Any = None) -> list[HFParamDecl]:
            return [
                *super().hf_params(g=g),
                HFParamDecl(
                    name="bogus_vec",
                    hf_name="bogus_vec.weight",
                    shape=(32,),
                    dtype=F32,
                    transform=ParamTransform(small_field="unknown_field"),
                ),
            ]

    unknown_sf_model = _spec_model_def(
        "test_unknown_sf",
        (_UnknownSmallFieldMod(),),
        pre_norm=Norm.bind(
            "input_layernorm", zero_centered=True, small_field="in_norm"
        ),
    )

    with pytest.raises(
        ValueError,
        match=(
            r"declares small_field='unknown_field', "
            r"which is not in plan\.smalls_layout"
        ),
    ):
        load_weights(
            unknown_sf_model,
            ex,
            MappingWeightSource({**logical, "bogus_vec": jnp.zeros((L, 32), F32)}),
            g=g,
        )

    # 7. `smalls()` declares a field that no `HFParamDecl` populates.
    class _UnpopulatedSmallMod(_MiniLinearModule):
        name = "unpopulated_sf_mod"

        def smalls(self, g: Any, ex: ExecSpec) -> list[SmallField]:
            return [*super().smalls(g, ex), SmallField("orphan_sf", 32)]

    unpopulated_sf_model = _spec_model_def(
        "test_unpopulated_sf",
        (_UnpopulatedSmallMod(),),
        pre_norm=Norm.bind(
            "input_layernorm", zero_centered=True, small_field="in_norm"
        ),
    )

    with pytest.raises(
        ValueError,
        match=r"smalls\(\) declared 'orphan_sf', but no HFParamDecl populated it",
    ):
        load_weights(unpopulated_sf_model, ex, MappingWeightSource(logical), g=g)

    # 8. `ModelDef` without `final_norm` raises ValueError (not `assert`).
    no_final_norm_model = _spec_model_def(
        "test_no_final_norm",
        (_MiniLinearModule(),),
        pre_norm=Norm.bind(
            "input_layernorm", zero_centered=True, small_field="in_norm"
        ),
        final_norm=None,
    )

    with pytest.raises(ValueError, match="requires a final_norm module"):
        load_weights(no_final_norm_model, ex, MappingWeightSource(logical), g=g)


def test_load_weights_switch_slot_aliases_and_logical_edges(
    monkeypatch: pytest.MonkeyPatch,
):
    """Cover hybrid `SwitchSlot` dispatch (`ord_idx != lyr` and inactive-branch
    zero-fill in `smalls`), empty `smalls_layout`, explicit `smalls_layout`
    offsets, `resolve_alias` scale handling, flat expert aliases, and
    `logical.py` edge branches."""
    L, H, R = 2, 256, 2
    g = _mini_geom(L=L, H=H)
    tiles = dataclasses.replace(TINY_TILES, bank=64 << 10, nbd=4)
    ex = ExecSpec(B=4, T=1, R=R, ctx=128, tiles=tiles, interpret=True)
    logical, _ = _build_mini_logical_and_full(L=L, H=H, R=R, seed=71)

    # 1. `MappingWeightSource.resolve_alias` resolves present scale keys and
    #    skips optional scale keys absent from the mapping.
    opt_s_decl = HFParamDecl(
        name="opt_scale",
        hf_name="opt_scale",
        shape=(H,),
        dtype=F32,
        transform=ParamTransform(shard_axis=-1),
    )
    gate_s_decl = _MiniLinearModule().hf_params(g=g)[2]
    w2_decl = _MiniLinearModule().hf_params(g=g)[4]
    res_opt = MappingWeightSource(logical).resolve_alias(
        0,
        0,
        VLLMAlias(
            source="w2",
            targets=("w2",),
            scale_targets=("opt_scale", "w_gate_s"),
        ),
        [w2_decl],
        {"opt_scale": opt_s_decl, "w_gate_s": gate_s_decl},
        R=R,
        tp_rank=0,
    )
    assert "w2" in res_opt and "opt_scale" not in res_opt and "w_gate_s" in res_opt

    # 2. Hybrid `SwitchSlot` (`L=4`, `period=2`) checks `ord_idx != lyr` slicing
    #    for both branches and zero-padded inactive `smalls` fields.
    L_hyb = 4
    g_hyb = _mini_geom(L=L_hyb, H=H)

    class _AltBranchMod(Module):
        name = "alt_branch"
        reduction = "allreduce"
        input_norm = "in_norm"

        def weights(self, g: Any, ex: ExecSpec) -> list[WeightDecl]:
            return [
                WeightDecl(
                    "w_alt",
                    K=int(g.H),
                    N=256 // ex.R,
                    dtype=BF16,
                    stream_ring="static",
                )
            ]

        def smalls(self, g: Any, ex: ExecSpec) -> list[SmallField]:
            del ex
            return [SmallField("in_norm", int(g.H)), SmallField("alt_bias", 32)]

        def shared_widths(self, g: Any, ex: ExecSpec) -> dict[str, int]:
            del ex
            return {"acc": int(g.H)}

        def hf_params(self, *, g: Any = None) -> list[HFParamDecl]:
            return [
                HFParamDecl(
                    "w_alt",
                    "w_alt.weight",
                    (int(g.H), 256),
                    BF16,
                    transform=ParamTransform(shard_axis=-1),
                ),
                HFParamDecl(
                    "alt_bias",
                    "alt_bias.weight",
                    (64,),
                    F32,
                    transform=ParamTransform(shard_axis=-1, small_field="alt_bias"),
                ),
            ]

    sw_slot = SwitchSlot(
        "mixer", branches=(_MiniLinearModule(), _AltBranchMod()), branch_counts=(1, 1)
    )
    sw_model = _spec_model_def(
        "test_switch_active",
        (sw_slot,),
        pre_norm=NormModule("input_layernorm", zero_centered=True, small_field=None),
    )
    # Also verifies `logical._resolve_norm_mod` injects `default_small_field` onto
    # an instantiated `NormModule(small_field=None)` and returns `None` for non-norms.
    _, _, pre_n, _, _ = resolve_spec_and_norms(sw_model, ex, g=g_hyb)
    assert isinstance(pre_n, NormModule) and pre_n.small_field == "in_norm"
    assert _resolve_norm_mod("not_a_norm", g_hyb) is None

    # Branch 0 runs on layers (0, 2) -> n_l=2; branch 1 on layers (1, 3) -> n_l=2.
    # Indexing by `lyr` instead of `ord_idx` mismatches on branch 1's layer 1
    # (`ord_idx=0` vs `lyr=1`) and clamps on layers 2 and 3.
    hyb_b0, full_b0 = _build_mini_logical_and_full(L=2, H=H, R=R, seed=72)
    rng_sw = np.random.default_rng(73)
    full_in_norm_4 = rng_sw.normal(1.0, 0.05, size=(L_hyb, H)).astype(np.float32)
    full_w_alt = jnp.asarray(
        rng_sw.normal(0.0, 0.1, size=(2, H, 256)).astype(np.float32)
    ).astype(BF16)
    full_alt_bias = rng_sw.normal(0.5, 0.1, size=(2, 64)).astype(np.float32)
    sw_map = {
        **hyb_b0,
        "in_norm": jnp.asarray(full_in_norm_4),
        "w_alt": jnp.stack(jnp.split(full_w_alt, R, axis=-1), axis=0),
        "alt_bias": jnp.stack(
            jnp.split(jnp.asarray(full_alt_bias), R, axis=-1), axis=0
        ),
    }
    for r in range(R):
        w_sw = load_weights(
            sw_model, ex, MappingWeightSource(sw_map), g=g_hyb, tp_rank=r
        )
        p_sw = w_sw["plan"]
        assert w_sw["w2"].shape[0] == 2
        assert w_sw["w_alt"].shape[0] == 2
        hr = H // R
        np.testing.assert_array_equal(
            np.asarray(w_sw["w2"]).reshape(2, hr, H).view(np.uint16),
            np.asarray(full_b0["w2"][:, r * hr : (r + 1) * hr, :]).view(np.uint16),
        )
        np.testing.assert_array_equal(
            np.asarray(w_sw["w_alt"]).reshape(2, H, 128).view(np.uint16),
            np.asarray(full_w_alt[:, :, r * 128 : (r + 1) * 128]).view(np.uint16),
        )
        sm_sw = np.asarray(w_sw["smalls"], dtype=np.float32)
        assert sm_sw.shape == (L_hyb, 1, p_sw.smalls_width)
        in_o, in_w = p_sw.smalls_layout["in_norm"]
        bp_o, bp_w = p_sw.smalls_layout["bias_pad"]
        ab_o, ab_w = p_sw.smalls_layout["alt_bias"]
        np.testing.assert_array_equal(sm_sw[:, 0, in_o : in_o + in_w], full_in_norm_4)
        # Active branch-0 layers (0, 2) hold `bias_pad` and zero `alt_bias`.
        for ord_i, lyr_i in ((0, 0), (1, 2)):
            np.testing.assert_array_equal(
                sm_sw[lyr_i, 0, bp_o : bp_o + bp_w],
                np.asarray(full_b0["bias_pad"][ord_i, r * 32 : (r + 1) * 32], F32),
            )
            np.testing.assert_array_equal(sm_sw[lyr_i, 0, ab_o : ab_o + ab_w], 0.0)
        # Active branch-1 layers (1, 3) hold `alt_bias` and zero `bias_pad`.
        for ord_i, lyr_i in ((0, 1), (1, 3)):
            np.testing.assert_array_equal(
                sm_sw[lyr_i, 0, ab_o : ab_o + ab_w],
                full_alt_bias[ord_i, r * 32 : (r + 1) * 32],
            )
            np.testing.assert_array_equal(sm_sw[lyr_i, 0, bp_o : bp_o + bp_w], 0.0)

    # 2b. `ModelSpec` with empty `smalls_layout` produces zero `(L, 1, 128)` smalls.
    class _NoSmallsMod(Module):
        name = "no_smalls_mod"
        reduction = "allreduce"
        input_norm = None

        def weights(self, g: Any, ex: ExecSpec) -> list[WeightDecl]:
            del ex
            return [
                WeightDecl(
                    "w_plain", K=int(g.H), N=128, dtype=BF16, stream_ring="static"
                )
            ]

        def smalls(self, g: Any, ex: ExecSpec) -> list[SmallField]:
            del g, ex
            return []

        def shared_widths(self, g: Any, ex: ExecSpec) -> dict[str, int]:
            del ex
            return {"acc": int(g.H)}

        def hf_params(self, *, g: Any = None) -> list[HFParamDecl]:
            return [HFParamDecl("w_plain", "w_plain.weight", (int(g.H), 128), BF16)]

    no_smalls_model = _spec_model_def(
        "test_no_smalls", (_NoSmallsMod(),), pre_norm=None, post_norm=None
    )
    w_empty_sm = load_weights(
        no_smalls_model,
        ex,
        MappingWeightSource(
            {
                "w_plain": jnp.zeros((L, H, 128), dtype=BF16),
                "final_norm": jnp.ones((H,), dtype=F32),
            }
        ),
        g=g,
        tp_rank=0,
    )
    assert w_empty_sm["plan"].smalls_layout == {}
    assert w_empty_sm["plan"].smalls_width == 128
    assert w_empty_sm["smalls"].shape == (L, 1, 128)
    np.testing.assert_array_equal(np.asarray(w_empty_sm["smalls"]), 0.0)

    # 2c. `load_weights` places each smalls field at its exact `p.smalls_layout`
    #     offset (even when out of dict order with gaps) and zero-pads `n_el < width`.
    class _OffsetSmallsMod(Module):
        name = "offset_smalls_mod"
        reduction = "allreduce"
        input_norm = None

        def weights(self, g: Any, ex: ExecSpec) -> list[WeightDecl]:
            del ex
            return [
                WeightDecl(
                    "w_plain", K=int(g.H), N=128, dtype=BF16, stream_ring="static"
                )
            ]

        def smalls(self, g: Any, ex: ExecSpec) -> list[SmallField]:
            del g, ex
            return [SmallField("late_f", 32), SmallField("early_f", 32)]

        def shared_widths(self, g: Any, ex: ExecSpec) -> dict[str, int]:
            del ex
            return {"acc": int(g.H)}

        def hf_params(self, *, g: Any = None) -> list[HFParamDecl]:
            return [
                HFParamDecl("w_plain", "w_plain.weight", (int(g.H), 128), BF16),
                HFParamDecl(
                    "late_f",
                    "late_f",
                    (16,),
                    F32,
                    transform=ParamTransform(small_field="late_f"),
                ),
                HFParamDecl(
                    "early_f",
                    "early_f",
                    (32,),
                    F32,
                    transform=ParamTransform(small_field="early_f"),
                ),
            ]

    offset_model = _spec_model_def(
        "test_offset_smalls", (_OffsetSmallsMod(),), pre_norm=None, post_norm=None
    )
    orig_plan = planner.plan

    def _custom_offset_plan(ms_: Any, ex_: Any) -> Any:
        base_p = orig_plan(ms_, ex_)
        # Dict order puts `late_f` first, but its offset (256) is after `early_f` (128).
        return dataclasses.replace(
            base_p,
            smalls_layout={"late_f": (256, 32), "early_f": (128, 32)},
            smalls_width=384,
        )

    late_vals = np.arange(1, L * 16 + 1, dtype=np.float32).reshape(L, 16)
    early_vals = np.arange(101, 101 + L * 32, dtype=np.float32).reshape(L, 32)
    with monkeypatch.context() as mp:
        mp.setattr(planner, "plan", _custom_offset_plan)
        w_off = load_weights(
            offset_model,
            ex,
            MappingWeightSource(
                {
                    "w_plain": jnp.zeros((L, H, 128), dtype=BF16),
                    "late_f": jnp.asarray(late_vals),
                    "early_f": jnp.asarray(early_vals),
                    "final_norm": jnp.ones((H,), dtype=F32),
                }
            ),
            g=g,
            tp_rank=0,
        )
    sm_off = np.asarray(w_off["smalls"], dtype=np.float32)
    assert sm_off.shape == (L, 1, 384)
    np.testing.assert_array_equal(sm_off[:, 0, 0:128], 0.0)
    np.testing.assert_array_equal(sm_off[:, 0, 128:160], early_vals)
    np.testing.assert_array_equal(sm_off[:, 0, 160:256], 0.0)
    np.testing.assert_array_equal(sm_off[:, 0, 256:272], late_vals)
    np.testing.assert_array_equal(sm_off[:, 0, 272:384], 0.0)

    # 3. `small_field` whose source key is omitted by `source.resolve_alias`.
    class _DroppingSource(MappingWeightSource):
        def resolve_alias(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            out = super().resolve_alias(*args, **kwargs)
            out.pop("bias_pad", None)
            return out

    with pytest.raises(
        ValueError,
        match=r"small_field 'bias_pad' source 'bias_pad' was not resolved",
    ):
        load_weights(_MiniLinearModel, ex, _DroppingSource(logical), g=g)

    # 4. Expert `vllm_aliases[0].source`: dotless alias preserves default
    #    `experts_path="mlp.experts"`, while a dotted non-default alias extracts
    #    its prefix before the last `.`.
    seen_paths: list[str] = []

    class _ExpertAliasMod(Module):
        name = "expert_alias_mod"
        reduction = "allreduce"
        input_norm = "in_norm"

        def __init__(self, alias_source: str) -> None:
            super().__init__()
            self._alias_source = alias_source

        def weights(self, g: Any, ex: ExecSpec) -> list[WeightDecl]:
            del ex
            return [
                WeightDecl(
                    "w_exp",
                    K=int(g.H),
                    N=128,
                    dtype=FP8,
                    stream_ring="dynamic",
                    lead_dims=(2,),
                )
            ]

        def smalls(self, g: Any, ex: ExecSpec) -> list[SmallField]:
            del ex
            return [SmallField("in_norm", int(g.H)), SmallField("ecopy", 128)]

        def shared_widths(self, g: Any, ex: ExecSpec) -> dict[str, int]:
            del ex
            return {"acc": int(g.H)}

        def hf_params(self, *, g: Any = None) -> list[HFParamDecl]:
            return [
                HFParamDecl(
                    name="w_exp",
                    hf_name=self._alias_source,
                    shape=(2, int(g.H), 128),
                    dtype=FP8,
                    transform=ParamTransform(expert_axis=0),
                    vllm_aliases=(
                        VLLMAlias(source=self._alias_source, targets=("w_exp",)),
                    ),
                )
            ]

    class _SpyEcopySource(MappingWeightSource):
        def read_layer_ecopy(
            self,
            lyr: int,
            g: Any,
            ex: ExecSpec,
            *,
            expert_placement: Any = None,
            experts_path: str = "mlp.experts",
        ) -> Any | None:
            del lyr, g, ex, expert_placement
            seen_paths.append(experts_path)
            return None

    flat_map = {
        "w_exp": jnp.zeros((L, 2, H, 128), dtype=FP8),
        "in_norm": jnp.ones((L, H), dtype=F32),
        "final_norm": jnp.ones((H,), dtype=F32),
    }
    for alias_src_name, want_path in (
        ("flat_experts", "mlp.experts"),
        ("custom.moe.experts.w_exp", "custom.moe.experts"),
    ):
        seen_paths.clear()
        exp_model = _spec_model_def(
            "test_expert_alias_path",
            (_ExpertAliasMod(alias_src_name),),
            pre_norm=Norm.bind(
                "input_layernorm", zero_centered=True, small_field="in_norm"
            ),
        )
        load_weights(exp_model, ex, _SpyEcopySource(flat_map), g=g, tp_rank=0)
        assert seen_paths == [want_path, want_path]

    # 5. `logical.load_logical_weights` EPLB expert shape check (wrong layer count).
    E, inter, IS, EW = 128, 128, 256, 68
    g_eplb = _mini_geom(L=L, H=H, e_slots=EW)
    moe_only_model = _spec_model_def(
        "test_eplb_bad_shape",
        (MoEModule(geometry=g_eplb, moe_tp=False, e_slots=EW),),
        post_norm=Norm.bind(
            "post_attention_layernorm", zero_centered=True, small_field="post_norm"
        ),
    )
    hf_bad = {
        "post_norm": jnp.ones((L, H), dtype=F32),
        "final_norm": jnp.ones((H,), dtype=F32),
        "router": jnp.zeros((L, H, E), dtype=BF16),
        "sh_gate": jnp.zeros((L, H), dtype=F32),
        "sh_gate_proj": jnp.zeros((L, H, IS), dtype=FP8),
        "sh_gate_proj_s": jnp.ones((L, IS), dtype=F32),
        "sh_up_proj": jnp.zeros((L, H, IS), dtype=FP8),
        "sh_up_proj_s": jnp.ones((L, IS), dtype=F32),
        "sh2": jnp.zeros((L, IS, H), dtype=FP8),
        "sh2_s": jnp.ones((L, H), dtype=F32),
        # Leading layer dim is `L + 1` (3 != 2), trailing `d.shape` is valid.
        "e_gate_proj": jnp.zeros((L + 1, E, H, inter), dtype=FP8),
        "e_gate_proj_s": jnp.ones((L, E, inter), dtype=F32),
        "e_up_proj": jnp.zeros((L, E, H, inter), dtype=FP8),
        "e_up_proj_s": jnp.ones((L, E, inter), dtype=F32),
        "e2": jnp.zeros((L, E, inter, H), dtype=FP8),
        "e2_s": jnp.ones((L, E, H), dtype=F32),
    }
    with pytest.raises(
        ValueError,
        match=r"EPLB 'e_gate_proj' shape \(3, 128, 256, 128\) != \(2, 128, 256, 128\)",
    ):
        load_logical_weights(moe_only_model, ex, hf_bad, g=g_eplb)

    # 6. `load_logical_weights` rejects `e_cores` on non-EPLB geometries.
    hf_valid_moe = {
        **hf_bad,
        "e_gate_proj": jnp.zeros((L, E, H, inter), dtype=FP8),
    }
    dummy_cores = [[list(range(E // R)) for _ in range(R)] for _ in range(L)]
    g_no_eplb_ep = _mini_geom(L=L, H=H, e_slots=0)
    moe_ep_model = _spec_model_def(
        "test_non_eplb_ep",
        (MoEModule(geometry=g_no_eplb_ep, moe_tp=False, e_slots=0),),
        post_norm=Norm.bind(
            "post_attention_layernorm", zero_centered=True, small_field="post_norm"
        ),
    )
    with pytest.raises(ValueError, match="e_cores is only valid for EPLB geometries"):
        load_logical_weights(
            moe_ep_model, ex, hf_valid_moe, g=g_no_eplb_ep, e_cores=dummy_cores
        )
    g_no_eplb_tp = dataclasses.replace(g_no_eplb_ep, moe_tp=True, I=256)
    moe_tp_model = _spec_model_def(
        "test_non_eplb_tp",
        (MoEModule(geometry=g_no_eplb_tp, moe_tp=True, e_slots=0),),
        post_norm=Norm.bind(
            "post_attention_layernorm", zero_centered=True, small_field="post_norm"
        ),
    )
    hf_valid_tp = {
        **hf_valid_moe,
        "e_gate_proj": jnp.zeros((L, E, H, 256), dtype=FP8),
        "e_gate_proj_s": jnp.ones((L, E, 256), dtype=F32),
        "e_up_proj": jnp.zeros((L, E, H, 256), dtype=FP8),
        "e_up_proj_s": jnp.ones((L, E, 256), dtype=F32),
        "e2": jnp.zeros((L, E, 256, H), dtype=FP8),
    }
    with pytest.raises(ValueError, match="e_cores is only valid for EPLB geometries"):
        load_logical_weights(
            moe_tp_model, ex, hf_valid_tp, g=g_no_eplb_tp, e_cores=dummy_cores
        )

    # 7. `shard_eplb_hf_params` normalizes non-negative per-layer `fuse_axis`
    #    (e.g. `fuse_axis=2` on `(E, H, I)` -> axis 4 of `(R, L, EW, H, I)`).
    rng_pos = np.random.default_rng(91)
    g_pos = _mini_geom(L=L, H=H, e_slots=EW)
    pos_decls = [
        HFParamDecl(
            name="eg",
            hf_name="eg.weight",
            shape=(E, H, inter),
            dtype=FP8,
            transform=ParamTransform(
                fuse_into="e13", fuse_order=0, fuse_axis=2, expert_axis=0
            ),
        ),
        HFParamDecl(
            name="eu",
            hf_name="eu.weight",
            shape=(E, H, inter),
            dtype=FP8,
            transform=ParamTransform(
                fuse_into="e13", fuse_order=1, fuse_axis=2, expert_axis=0
            ),
        ),
        HFParamDecl(
            name="eg_s",
            hf_name="eg.scale",
            shape=(E, inter),
            dtype=F32,
            transform=ParamTransform(
                fuse_into="e13_s", fuse_order=0, fuse_axis=1, expert_axis=0
            ),
        ),
        HFParamDecl(
            name="eu_s",
            hf_name="eu.scale",
            shape=(E, inter),
            dtype=F32,
            transform=ParamTransform(
                fuse_into="e13_s", fuse_order=1, fuse_axis=1, expert_axis=0
            ),
        ),
    ]
    eg_np = rng_pos.normal(0.0, 0.25, size=(L, E, H, inter)).astype(np.float32)
    eu_np = rng_pos.normal(0.0, 0.25, size=(L, E, H, inter)).astype(np.float32)
    egs_np = rng_pos.uniform(0.01, 0.05, size=(L, E, inter)).astype(np.float32)
    eus_np = rng_pos.uniform(0.01, 0.05, size=(L, E, inter)).astype(np.float32)
    eg_j, eu_j = jnp.asarray(eg_np).astype(FP8), jnp.asarray(eu_np).astype(FP8)
    er_pos = E // R
    pos_cores = [
        [
            list(range(0, er_pos)) + [65, 71, 88, 120],
            list(range(er_pos, E)) + [2, 19, 44, 61],
        ],
        [
            list(range(0, er_pos)) + [68, 79, 95, 125],
            list(range(er_pos, E)) + [5, 23, 47, 63],
        ],
    ]
    sharded_pos = shard_eplb_hf_params(
        pos_decls,
        {
            "eg": eg_j,
            "eu": eu_j,
            "eg_s": jnp.asarray(egs_np),
            "eu_s": jnp.asarray(eus_np),
        },
        g_pos,
        R,
        e_cores=pos_cores,
    )
    assert sharded_pos["e13"].shape == (R, L, EW, H, 2 * inter)
    assert sharded_pos["e13_s"].shape == (R, L, EW, 2 * inter)
    idx_pos = np.asarray(pos_cores, dtype=np.int32)
    l_pos = np.arange(L, dtype=np.int32)[:, None, None]
    exp_pos_e13 = np.transpose(
        np.concatenate(
            [np.asarray(eg_j).view(np.uint8), np.asarray(eu_j).view(np.uint8)],
            axis=-1,
        )[l_pos, idx_pos],
        (1, 0, 2, 3, 4),
    )
    exp_pos_s = np.transpose(
        np.concatenate([egs_np, eus_np], axis=-1)[l_pos, idx_pos],
        (1, 0, 2, 3),
    )
    np.testing.assert_array_equal(
        np.asarray(sharded_pos["e13"]).view(np.uint8), exp_pos_e13
    )
    np.testing.assert_array_equal(
        np.asarray(sharded_pos["e13_s"], dtype=np.float32), exp_pos_s
    )
