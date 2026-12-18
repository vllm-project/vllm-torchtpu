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
"""Unit tests for declarative HF transforms, logical sharding, and weight loading."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import vllm_torchtpu.megakernel.core as mk
from vllm_torchtpu.megakernel.core import (
    Embedding,
    ExecSpec,
    GDNModule,
    GQAModule,
    MoEModule,
    Norm,
    ParamTransform,
    planner,
)
from vllm_torchtpu.megakernel.core.modules.transforms import apply_hf_transforms
from vllm_torchtpu.megakernel.core.ops import (
    BF16,
    F32,
    FP8,
)
from vllm_torchtpu.megakernel.core.spec import SwitchSlot, combined_hf_param_shapes
from vllm_torchtpu.megakernel.core.weights import JaxArrayOps, slice_alias_targets
from vllm_torchtpu.megakernel.core.weights.logical import (
    resolve_spec_and_norms,
    switch_branch_for_layer,
)
from vllm_torchtpu.megakernel.core.weights.spec_inputs import (
    draw_hf_param,
)

_SYNTH_DEFAULT_HF_CONFIG: dict[str, Any] = {
    "model_type": "synth_hybrid_moe",
    "architectures": ["SynthHybridForCausalLM"],
    "vocab_size": 248320,
    "hidden_size": 4096,
    "num_hidden_layers": 60,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10_000_000.0,
    "partial_rotary_factor": 0.25,
    "num_attention_heads": 32,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 64,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "num_experts": 512,
    "num_experts_per_tok": 10,
    "moe_intermediate_size": 1024,
    "shared_expert_intermediate_size": 1024,
    "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 15,
}


class _SynthModel(mk.ModelDef):
    """Synthetic hybrid `ModelDef` for model-free module API and weight tests."""

    name = "synth_module_api_model"
    default_hf_config = _SYNTH_DEFAULT_HF_CONFIG
    geometry = mk.FromHF(
        hidden="hidden_size",
        layers="num_hidden_layers",
        vocab="vocab_size",
        eps="rms_norm_eps",
        rope_theta="rope_theta",
        rope_partial=("partial_rotary_factor", 0.25),
    )
    attn = mk.GQA.bind(
        prefix="self_attn",
        heads="num_attention_heads",
        kv_heads="num_key_value_heads",
        head_dim="head_dim",
        qk_norm=True,
        output_gate=True,
    )
    linear = mk.GDN.bind(
        prefix="linear_attn",
        k_heads="linear_num_key_heads",
        v_heads="linear_num_value_heads",
        k_dim="linear_key_head_dim",
        v_dim="linear_value_head_dim",
        conv_kernel="linear_conv_kernel_dim",
    )
    moe = mk.MoE.bind(
        prefix="mlp",
        experts="num_experts",
        top_k="num_experts_per_tok",
        inter="moe_intermediate_size",
        shared_inter="shared_expert_intermediate_size",
        shared_gate=True,
    )
    schedule = mk.Schedule(
        mixer=mk.FromHFLayerTypes(
            "layer_types", {"full_attention": attn, "linear_attention": linear}
        ),
        ffn=moe,
        pre_norm=Norm.bind("input_layernorm", zero_centered=True),
        post_norm=Norm.bind("post_attention_layernorm", zero_centered=True),
    )
    embed = Embedding("model.embed_tokens")
    final_norm = Norm.bind("model.norm", zero_centered=True)
    lm_head = mk.LMHead("lm_head", tied_to=None)


_SYNTH_TINY = dataclasses.replace(
    _SynthModel.shrink(_SYNTH_DEFAULT_HF_CONFIG, periods=1), moe_tp=True
)


_SYNTH_COMPACT = dataclasses.replace(
    _SYNTH_TINY, H=256, NH=4, NKV=2, KH=2, VH=4, I=256, IS=256, moe_tp=True
)


_SYNTH_COMPACT_EP = dataclasses.replace(_SYNTH_COMPACT, moe_tp=False)


def _draw_synth_hf_weights(
    key: jax.Array, g: mk.ModelGeometry, model_def: Any = _SynthModel
) -> dict[str, jax.Array]:
    """Generate unsharded HF weights (`[L, *d.hf_shape]`) from `hf_params()`."""
    ms, geom, pre_n, post_n, final_n = resolve_spec_and_norms(model_def, None, g=g)
    L_ = int(geom.L)
    counts: dict[str, int] = {m.name: 0 for m in ms.all_modules()}
    for s in ms.layer_type.slots:
        if isinstance(s, SwitchSlot):
            for lyr in range(L_):
                b_mod, _ = switch_branch_for_layer(s, lyr)
                counts[b_mod.name] = counts.get(b_mod.name, 0) + 1
        else:
            counts[s.name] = counts.get(s.name, 0) + L_
    active_mods = [
        (m, counts[m.name]) for m in ms.all_modules() if counts.get(m.name, 0) > 0
    ]
    total_decls = 3 + sum(len(m.hf_params(g=geom)) for m, _ in active_mods)
    it = iter(jax.random.split(key, max(16, total_decls)))

    hf: dict[str, jax.Array] = {}
    for nm in (pre_n, post_n):
        if nm is not None:
            nd = nm.hf_params(g=geom)[0]
            hf[nd.name] = draw_hf_param(next(it), nd, (L_,))
    if final_n is not None:
        fd = final_n.hf_params(g=geom)[0]
        hf[fd.name] = draw_hf_param(next(it), fd, ())

    split_sources: dict[tuple[str, str], jax.Array] = {}
    for mod, n_l in active_mods:
        for d in mod.hf_params(g=geom):
            if d.name in hf:
                continue
            if d.transform.split_from is not None:
                src_key = (mod.name, d.transform.split_from)
                if src_key not in split_sources:
                    split_sources[src_key] = draw_hf_param(next(it), d, (n_l,))
                hf[d.name] = split_sources[src_key]
            else:
                hf[d.name] = draw_hf_param(next(it), d, (n_l,))
    return hf


def _make_mock_hf_config(g: mk.ModelGeometry) -> SimpleNamespace:
    text_cfg = SimpleNamespace(
        hidden_size=g.H,
        num_attention_heads=g.NH,
        num_key_value_heads=g.NKV,
        head_dim=g.HD,
        partial_rotary_factor=g.ROT / g.HD,
        rope_theta=g.theta,
        rms_norm_eps=g.eps,
        linear_num_key_heads=g.KH,
        linear_num_value_heads=g.VH,
        linear_key_head_dim=g.KD,
        linear_value_head_dim=g.VD,
        linear_conv_kernel_dim=4,
        num_experts=g.E,
        num_experts_per_tok=g.TOPK,
        moe_intermediate_size=g.I,
        shared_expert_intermediate_size=g.IS,
        vocab_size=248320,
    )
    return SimpleNamespace(text_config=text_cfg)


def test_hf_params_transforms_and_vllm_aliases():
    """`hf_params` transforms, `load_logical_weights`, `load_hf`, and `VLLMAlias`."""
    g_c = _SYNTH_COMPACT
    hf_cfg_tp = _make_mock_hf_config(g_c)
    in_norm_mod = Norm.bind("input_layernorm", zero_centered=True).resolve(hf_cfg_tp)
    post_norm_mod = Norm.bind("post_attention_layernorm", zero_centered=True).resolve(
        hf_cfg_tp
    )
    final_norm_mod = Norm.bind("model.norm", zero_centered=True).resolve(hf_cfg_tp)
    gqa_mod = GQAModule.bind("self_attn").resolve(hf_cfg_tp)
    gdn_mod = GDNModule.bind("linear_attn").resolve(hf_cfg_tp)
    moe_mod_tp = MoEModule.bind("mlp", moe_tp=True).resolve(hf_cfg_tp)
    moe_mod_ep = MoEModule.bind("mlp", moe_tp=False).resolve(hf_cfg_tp)

    # Check HF checkpoint names, shapes, hf_shapes, and derived pads.
    gqa_by_name = {d.name: d for d in gqa_mod.hf_params("self_attn")}
    assert gqa_by_name["qn"].shape == (g_c.NH, g_c.HD)
    assert gqa_by_name["qn"].hf_shape == (g_c.HD,)
    assert gqa_by_name["kn"].shape == (g_c.NKV, g_c.HD)
    assert gqa_by_name["kn"].hf_shape == (g_c.HD,)
    assert gqa_by_name["k_proj"].transform.transpose == (0, 2, 1)

    gdn_by_name = {d.name: d for d in gdn_mod.hf_params("linear_attn")}
    assert gdn_by_name["lin_q"].hf_name == "linear_attn.in_proj_qkv.weight"
    assert gdn_by_name["lin_k"].hf_name == "linear_attn.in_proj_qkv.weight"
    assert gdn_by_name["lin_v"].hf_name == "linear_attn.in_proj_qkv.weight"
    assert gdn_by_name["lin_z"].hf_name == "linear_attn.in_proj_z.weight"
    assert gdn_by_name["lin_z"].transform.split_from is None
    assert gdn_by_name["lin_b"].hf_name == "linear_attn.in_proj_b.weight"
    assert gdn_by_name["lin_a"].hf_name == "linear_attn.in_proj_a.weight"
    assert gdn_by_name["alog"].transform.pad is None
    assert gdn_by_name["dtb"].transform.pad is None
    assert gdn_by_name["conv"].transform.transpose is None

    # Every canonical parameter in every module is covered by at least one VLLMAlias.
    for mod, sub in (
        (in_norm_mod, "input_layernorm"),
        (gqa_mod, "self_attn"),
        (gdn_mod, "linear_attn"),
        (post_norm_mod, "post_attention_layernorm"),
        (moe_mod_tp, "mlp"),
        (moe_mod_ep, "mlp"),
        (final_norm_mod, "model.norm"),
    ):
        b_decls = mod.hf_params(sub)
        canon_names = {d.name for d in b_decls}
        covered: set[str] = set()
        for d in b_decls:
            for alias in d.vllm_aliases:
                assert alias.source.startswith(sub), (alias.source, sub)
                assert set(alias.targets) <= canon_names
                assert set(alias.scale_targets) <= canon_names
                covered.update(alias.targets)
                covered.update(alias.scale_targets)
        assert covered == canon_names, (sub, canon_names - covered)

    moe_fused = combined_hf_param_shapes(moe_mod_tp.hf_params("mlp"))
    assert set(moe_fused.keys()) == {"sh13", "sh13_s", "e13", "e13_s"}

    # Verify _draw_synth_hf_weights draws at d.hf_shape and emits only decl names.
    hf_decl_only = _draw_synth_hf_weights(jax.random.PRNGKey(0), g_c)
    expected_decl_names = {
        d.name
        for mod in (
            in_norm_mod,
            gqa_mod,
            gdn_mod,
            post_norm_mod,
            moe_mod_tp,
            final_norm_mod,
        )
        for d in mod.hf_params()
    }
    assert set(hf_decl_only) == expected_decl_names
    for d in gqa_mod.hf_params():
        assert hf_decl_only[d.name].shape == (g_c.NATT, *d.hf_shape)
    for d in gdn_mod.hf_params():
        assert hf_decl_only[d.name].shape == (g_c.NGDN, *d.hf_shape)
    for d in moe_mod_tp.hf_params():
        assert hf_decl_only[d.name].shape == (g_c.L, *d.hf_shape)
    del hf_decl_only

    # Verify `load_logical_weights` and `load_hf` against independent NumPy
    # references built directly from `hf` across TP, EP, and EPLB geometries.
    ex_base = ExecSpec(R=2, B=2, T=1, ctx=2048)
    R = ex_base.R
    g_eplb = dataclasses.replace(_SYNTH_COMPACT_EP, e_slots=72)
    er_eplb = g_eplb.ER(R)
    p0 = list(range(0, er_eplb))
    p1 = list(range(er_eplb, g_eplb.E))
    # Non-default per-layer placement distinct on every layer.
    e_cores_eplb = [
        [
            p0 + [er_eplb + ((7 * lyr + 3 * k + 5) % er_eplb) for k in range(8)],
            p1 + [(11 * lyr + 5 * k + 2) % er_eplb for k in range(8)],
        ]
        for lyr in range(g_eplb.L)
    ]
    assert e_cores_eplb != mk.default_eplb_cores(g_eplb, R)

    for g_case, e_cores in (
        (_SYNTH_COMPACT, None),
        (_SYNTH_COMPACT_EP, None),
        (g_eplb, e_cores_eplb),
    ):
        hf = _draw_synth_hf_weights(jax.random.PRNGKey(0), g_case)
        w_l = mk.load_logical_weights(
            _SynthModel, ex_base, hf, g=g_case, e_cores=e_cores
        )
        ms, _, _, _, _ = resolve_spec_and_norms(_SynthModel, ex_base, g=g_case)

        # Independent NumPy references for `in_norm`, `sh13`, `sh2`, `e13`, `e2`.
        exp_in_norm = np.asarray(hf["in_norm"], dtype=np.float32)
        np.testing.assert_array_equal(
            np.asarray(w_l["in_norm"], dtype=np.float32), exp_in_norm
        )

        isr = g_case.IS // R
        sh_gate_kn = np.transpose(
            np.asarray(hf["sh_gate_proj"]).view(np.uint8), (0, 2, 1)
        )
        sh_up_kn = np.transpose(np.asarray(hf["sh_up_proj"]).view(np.uint8), (0, 2, 1))
        exp_sh13 = np.stack(
            [
                np.concatenate(
                    [
                        sh_gate_kn[:, :, r * isr : (r + 1) * isr],
                        sh_up_kn[:, :, r * isr : (r + 1) * isr],
                    ],
                    axis=-1,
                )
                for r in range(R)
            ],
            axis=0,
        )
        sh2_kn = np.transpose(np.asarray(hf["sh2"]).view(np.uint8), (0, 2, 1))
        exp_sh2 = np.stack(
            [sh2_kn[:, r * isr : (r + 1) * isr, :] for r in range(R)], axis=0
        )
        np.testing.assert_array_equal(np.asarray(w_l["sh13"]).view(np.uint8), exp_sh13)
        np.testing.assert_array_equal(np.asarray(w_l["sh2"]).view(np.uint8), exp_sh2)

        e_gate_kn = np.transpose(
            np.asarray(hf["e_gate_proj"]).view(np.uint8), (0, 1, 3, 2)
        )
        e_up_kn = np.transpose(np.asarray(hf["e_up_proj"]).view(np.uint8), (0, 1, 3, 2))
        e2_kn = np.transpose(np.asarray(hf["e2"]).view(np.uint8), (0, 1, 3, 2))
        exp_ecopy: np.ndarray | None = None
        if g_case.moe_tp:
            ir = g_case.I // R
            exp_e13 = np.stack(
                [
                    np.concatenate(
                        [
                            e_gate_kn[:, :, :, r * ir : (r + 1) * ir],
                            e_up_kn[:, :, :, r * ir : (r + 1) * ir],
                        ],
                        axis=-1,
                    )
                    for r in range(R)
                ],
                axis=0,
            )
            exp_e2 = np.stack(
                [e2_kn[:, :, r * ir : (r + 1) * ir, :] for r in range(R)], axis=0
            )
        elif e_cores is None:
            er = g_case.ER(R)
            e13_full = np.concatenate([e_gate_kn, e_up_kn], axis=-1)
            exp_e13 = np.stack(
                [e13_full[:, r * er : (r + 1) * er] for r in range(R)], axis=0
            )
            exp_e2 = np.stack(
                [e2_kn[:, r * er : (r + 1) * er] for r in range(R)], axis=0
            )
        else:
            e13_full = np.concatenate([e_gate_kn, e_up_kn], axis=-1)
            e13_s_full = np.concatenate(
                [
                    np.asarray(hf["e_gate_proj_s"], dtype=np.float32),
                    np.asarray(hf["e_up_proj_s"], dtype=np.float32),
                ],
                axis=-1,
            )
            idx_np = np.asarray(e_cores, dtype=np.int32)
            l_idx = np.arange(g_case.L, dtype=np.int32)[:, None, None]
            exp_e13 = np.transpose(e13_full[l_idx, idx_np], (1, 0, 2, 3, 4))
            exp_e2 = np.transpose(e2_kn[l_idx, idx_np], (1, 0, 2, 3, 4))
            exp_e13_s = np.transpose(e13_s_full[l_idx, idx_np], (1, 0, 2, 3))
            np.testing.assert_array_equal(
                np.asarray(w_l["e13_s"], dtype=np.float32), exp_e13_s
            )
            assert w_l["e_cores"] == e_cores
            exp_ecopy = np.asarray(
                [
                    planner.encode_ecopy(
                        g_case.E, g_case.ER(R), g_case.EW(R), False, e_cores[lyr]
                    )
                    for lyr in range(g_case.L)
                ],
                dtype=np.float32,
            )
            np.testing.assert_array_equal(
                np.asarray(w_l["ecopy"], dtype=np.float32), exp_ecopy
            )
        np.testing.assert_array_equal(np.asarray(w_l["e13"]).view(np.uint8), exp_e13)
        np.testing.assert_array_equal(np.asarray(w_l["e2"]).view(np.uint8), exp_e2)

        # Verify `load_hf` packs those same reference bytes for `stack_e=False/True`.
        for stack_e in (False, True):
            ex_c = mk.fit_default_tiles(
                ms, dataclasses.replace(ex_base, stack_e=stack_e)
            )
            w_mk = mk.load_hf(_SynthModel, ex_c, hf, g=g_case, e_cores=e_cores)
            p = planner.plan(ms, ex_c)
            assert set(w_mk.keys()) == set(p.w_names)
            np.testing.assert_array_equal(
                np.asarray(w_mk["sh13"]).view(np.uint8).reshape(exp_sh13.shape),
                exp_sh13,
            )
            np.testing.assert_array_equal(
                np.asarray(w_mk["sh2"]).view(np.uint8).reshape(exp_sh2.shape),
                exp_sh2,
            )
            if stack_e:
                np.testing.assert_array_equal(
                    np.asarray(w_mk["e13"]).view(np.uint8).reshape(exp_e13.shape),
                    exp_e13,
                )
                np.testing.assert_array_equal(
                    np.asarray(w_mk["e2"]).view(np.uint8).reshape(exp_e2.shape),
                    exp_e2,
                )
            else:
                assert isinstance(w_mk["e13"], tuple) and len(w_mk["e13"]) == g_case.L
                for lyr in range(g_case.L):
                    np.testing.assert_array_equal(
                        np.asarray(w_mk["e13"][lyr])
                        .view(np.uint8)
                        .reshape(exp_e13[:, lyr].shape),
                        exp_e13[:, lyr],
                    )
            sm_np = np.asarray(w_mk["smalls"], dtype=np.float32)
            in_o, in_w = p.smalls_layout["in_norm"]
            for r in range(R):
                np.testing.assert_array_equal(
                    sm_np[r, :, 0, in_o : in_o + in_w], exp_in_norm
                )
                if exp_ecopy is not None:
                    ec_o, ec_w = p.smalls_layout["ecopy"]
                    np.testing.assert_array_equal(
                        sm_np[r, :, 0, ec_o : ec_o + ec_w], exp_ecopy
                    )
            del w_mk
        ex_mt = mk.fit_default_tiles(ms, dataclasses.replace(ex_base, stack_e=True))
        w_mk_mt = mk.load_hf(
            _SynthModel, ex_mt, hf, g=g_case, e_cores=e_cores, merged_tiles=True
        )
        assert w_mk_mt["sh13"].shape == exp_sh13.shape
        np.testing.assert_array_equal(
            np.asarray(w_mk_mt["sh13"]).view(np.uint8), exp_sh13
        )
        del hf, w_l, w_mk_mt

    # Verify apply_hf_transforms rejects wrong shapes and unsupported transform fields.
    q_decl = gqa_by_name["q_proj"]
    with pytest.raises(ValueError, match="trailing canonical shape"):
        apply_hf_transforms(
            [q_decl], {"q_proj": jnp.zeros(q_decl.hf_shape, dtype=q_decl.dtype)}, R=2
        )
    with pytest.raises(ValueError, match="does not support quantize='int4'"):
        apply_hf_transforms(
            [dataclasses.replace(q_decl, transform=ParamTransform(quantize="int4"))],
            {"q_proj": jnp.zeros(q_decl.shape, dtype=q_decl.dtype)},
            R=2,
        )
    with pytest.raises(ValueError, match="does not quantize on the fly"):
        apply_hf_transforms(
            [dataclasses.replace(q_decl, transform=ParamTransform(quantize="fp8"))],
            {"q_proj": jnp.zeros(q_decl.shape, dtype=BF16)},
            R=2,
        )
    with pytest.raises(ValueError, match="does not support head_reduce='sum'"):
        apply_hf_transforms(
            [
                dataclasses.replace(
                    q_decl, transform=ParamTransform(shard_axis=0, head_reduce="sum")
                )
            ],
            {"q_proj": jnp.zeros(q_decl.shape, dtype=q_decl.dtype)},
            R=2,
        )
    with pytest.raises(ValueError, match="both split_from and split_slice"):
        apply_hf_transforms(
            [dataclasses.replace(q_decl, transform=ParamTransform(split_from="raw"))],
            {"q_proj": jnp.zeros(q_decl.shape, dtype=q_decl.dtype)},
            R=2,
        )
    with pytest.raises(ValueError, match="conflicting declarations"):
        apply_hf_transforms(
            [
                q_decl,
                dataclasses.replace(q_decl, transform=ParamTransform(shard_axis=None)),
            ],
            {"q_proj": jnp.zeros(q_decl.shape, dtype=q_decl.dtype)},
            R=2,
        )


def test_slice_alias_targets_jax_array_ops_and_loader_validations():
    """Unit test `slice_alias_targets` (`JaxArrayOps`) and loader validations."""
    ops = JaxArrayOps()
    g = _SYNTH_COMPACT
    ex = ExecSpec(R=2, B=2, T=1, ctx=128)
    moe_decls = {d.name: d for d in MoEModule(geometry=g).hf_params("mlp")}
    gdn_decls = {d.name: d for d in GDNModule(geometry=g).hf_params("linear_attn")}

    # 1. Fused 3-target alias (_fused_gate_gu_fp8_weight): router dequantized to BF16,
    #    sh_gate_proj + sh_up_proj sliced per TP rank.
    fused_alias = moe_decls["router"].vllm_aliases[0]
    t_decls = [moe_decls[tn] for tn in fused_alias.targets]
    s_decls = {sn: moe_decls[sn] for sn in fused_alias.scale_targets}
    total_cols = g.E + 2 * g.IS
    w_fused = (
        jax.random.normal(jax.random.PRNGKey(1), (g.H, total_cols), dtype=F32) * 0.25
    ).astype(FP8)
    s_fused = jnp.linspace(0.01, 0.05, total_cols, dtype=F32)
    sliced_r1 = slice_alias_targets(
        ops, fused_alias, w_fused, s_fused, t_decls, s_decls, R=2, tp_rank=1
    )
    exp_router = (w_fused[:, : g.E].astype(F32) * s_fused[: g.E][None, :]).astype(BF16)
    np.testing.assert_array_equal(
        np.asarray(sliced_r1["router"]).view(np.uint8),
        np.asarray(exp_router).view(np.uint8),
    )
    isr = g.ISR(2)
    np.testing.assert_array_equal(
        np.asarray(sliced_r1["sh_gate_proj"]).view(np.uint8),
        np.asarray(w_fused[:, g.E + isr : g.E + 2 * isr]).view(np.uint8),
    )
    np.testing.assert_array_equal(
        np.asarray(sliced_r1["sh_gate_proj_s"]),
        np.asarray(s_fused[g.E + isr : g.E + 2 * isr]),
    )

    # 2. Fast path vs padded slow path: padded GDN lin_b/lin_a keeps scales
    ba_alias = gdn_decls["lin_b"].vllm_aliases[0]
    ba_t = [gdn_decls[tn] for tn in ba_alias.targets]
    ba_s = {sn: gdn_decls[sn] for sn in ba_alias.scale_targets}
    vh = g.vh(2)
    w_ba_bf16 = jax.random.normal(jax.random.PRNGKey(2), (g.H, 2 * vh), dtype=BF16)
    ba_out = slice_alias_targets(
        ops,
        ba_alias,
        w_ba_bf16,
        None,
        ba_t,
        ba_s,
        R=2,
        tp_rank=0,
        fuse_groups={"lin_in": ("lin_b", "lin_a"), "lin_in_s": ("lin_b_s", "lin_a_s")},
    )
    assert "lin_b" in ba_out and "lin_b_s" in ba_out
    assert "lin_a" in ba_out and "lin_a_s" in ba_out
    assert ba_out["lin_b"].shape == (g.H, 64)
    assert ba_out["lin_b_s"].shape == (64,)

    # Even if already_fp8=True on a padded group, fast path is skipped so scales stay
    ba_fp8_alias = dataclasses.replace(ba_alias, already_fp8=True)
    w_ba_fp8, s_ba_fp8 = ops.quantize_fp8(w_ba_bf16)
    ba_fp8_out = slice_alias_targets(
        ops,
        ba_fp8_alias,
        w_ba_fp8,
        s_ba_fp8,
        ba_t,
        ba_s,
        R=2,
        tp_rank=0,
        fuse_groups={"lin_in": ("lin_b", "lin_a"), "lin_in_s": ("lin_b_s", "lin_a_s")},
    )
    assert ba_fp8_out["lin_b_s"].shape == (64,)
    assert ba_fp8_out["lin_a_s"].shape == (64,)

    # 3. Error checks: already_fp8 mismatch, already_sharded width mismatch, scale width
    with pytest.raises(ValueError, match="declared already_fp8=True"):
        slice_alias_targets(
            ops,
            fused_alias,
            w_fused.astype(BF16),
            s_fused,
            t_decls,
            s_decls,
            R=2,
            tp_rank=0,
        )
    with pytest.raises(ValueError, match="already_sharded=False"):
        slice_alias_targets(
            ops,
            fused_alias,
            w_fused[:, : g.E + isr],
            s_fused,
            t_decls,
            s_decls,
            R=2,
            tp_rank=0,
        )
    with pytest.raises(ValueError, match="Scale for alias .* has trailing width"):
        slice_alias_targets(
            ops,
            fused_alias,
            w_fused,
            s_fused[:-1],
            t_decls,
            s_decls,
            R=2,
            tp_rank=0,
        )

    # 4. resolve_spec_and_norms requires a ModelDef subclass
    with pytest.raises(TypeError, match="Expected a ModelDef subclass"):
        resolve_spec_and_norms(_SynthModel.to_model_spec(g, R=ex.R), ex, g=g)

    # 5. _coerce_canonical_hf_entry transposes hf_shape and rejects invalid shapes
    hf_valid = _draw_synth_hf_weights(jax.random.PRNGKey(3), g)
    hf_bad = dict(hf_valid, sh2=jnp.zeros((g.L, g.H * g.IS, 1), dtype=FP8))
    with pytest.raises(ValueError, match="trailing shape"):
        mk.load_logical_weights(_SynthModel, ex, hf_bad, g=g)
    del hf_valid, hf_bad

    # Transposed 2D hf_shape (L, H, IS) on sh2 (shape=(IS, H), transpose=(1, 0)) works
    g_rect = dataclasses.replace(g, IS=512)
    hf_rect = _draw_synth_hf_weights(jax.random.PRNGKey(30), g_rect)
    assert hf_rect["sh2"].shape == (g_rect.L, g_rect.H, g_rect.IS)
    sh2_kn = jnp.transpose(hf_rect["sh2"], (0, 2, 1))
    assert sh2_kn.shape == (g_rect.L, g_rect.IS, g_rect.H)
    w_l_trans = mk.load_logical_weights(_SynthModel, ex, hf_rect, g=g_rect)
    w_l_canon = mk.load_logical_weights(
        _SynthModel, ex, dict(hf_rect, sh2=sh2_kn), g=g_rect
    )
    np.testing.assert_array_equal(
        np.asarray(w_l_trans["sh2"]).view(np.uint8),
        np.asarray(w_l_canon["sh2"]).view(np.uint8),
    )
    del hf_rect, sh2_kn, w_l_trans, w_l_canon

    # 6. EPLB branch validates expert dtype/shape
    g_eplb = dataclasses.replace(_SYNTH_COMPACT_EP, e_slots=72)
    hf_ep = _draw_synth_hf_weights(jax.random.PRNGKey(4), g_eplb)
    with pytest.raises(ValueError, match="dtype"):
        mk.load_logical_weights(
            _SynthModel, ex, dict(hf_ep, e2=hf_ep["e2"].astype(BF16)), g=g_eplb
        )
