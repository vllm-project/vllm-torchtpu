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
"""Regression and contract tests for generic module/kernel generalizations."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

import vllm_torchtpu.megakernel.core as mk
from tests.megakernel.conftest import reclaim_cpu_memory


@pytest.fixture(autouse=True)
def _use_cpu_default_device():
    with jax.default_device(jax.devices("cpu")[0]):
        yield
    reclaim_cpu_memory(clear_caches=True)


class _SynthBaseModel(mk.ModelDef):
    """Compact synthetic hybrid `ModelDef` supporting `R=2` and `R=8`."""

    name = "b8_synth_base"
    hf_architectures = ()
    hf_model_type = ()
    supported_tp_sizes = (2, 8)
    default_hf_config = {
        "n_vocab": 256,
        "n_layers": 2,
        "d_model": 256,
        "n_heads": 4,
        "n_kv_heads": 2,
        "d_head": 256,
        "rotary_frac": 0.25,
        "theta": 10000.0,
        "norm_eps": 1e-6,
        "ssm_k_heads": 2,
        "ssm_v_heads": 4,
        "ssm_k_dim": 128,
        "ssm_v_dim": 128,
        "ssm_conv_kernel": 4,
        "n_routed_experts": 128,
        "top_k_experts": 2,
        "d_ff_routed": 256,
        "d_ff_shared": 256,
    }
    geometry = mk.FromHF(
        hidden="d_model",
        layers="n_layers",
        vocab="n_vocab",
        eps="norm_eps",
        rope_theta="theta",
        rope_partial=("rotary_frac", 0.25),
    )
    attn = mk.GQA.bind(
        prefix="self_attn",
        heads="n_heads",
        kv_heads="n_kv_heads",
        head_dim="d_head",
        qk_norm=True,
        output_gate=True,
    )
    linear = mk.GDN.bind(
        prefix="linear_attn",
        k_heads="ssm_k_heads",
        v_heads="ssm_v_heads",
        k_dim="ssm_k_dim",
        v_dim="ssm_v_dim",
        conv_kernel="ssm_conv_kernel",
    )
    moe = mk.MoE.bind(
        prefix="mlp",
        experts="n_routed_experts",
        top_k="top_k_experts",
        inter="d_ff_routed",
        shared_inter="d_ff_shared",
        shared_gate=True,
    )
    schedule = mk.Schedule(
        mixer=mk.Every(n=2, last=attn, rest=linear),
        ffn=moe,
        pre_norm=mk.Norm.bind("input_layernorm", zero_centered=True),
        post_norm=mk.Norm.bind("post_attention_layernorm", zero_centered=True),
    )
    embed = mk.Embedding("model.embed_tokens")
    final_norm = mk.Norm.bind("model.norm", zero_centered=True)
    lm_head = mk.LMHead("lm_head")


class _SigmoidGDNModel(_SynthBaseModel):
    """Synthetic hybrid model binding GDN gated-norm activation to `sigmoid`."""

    name = "b8_sigmoid_gdn"
    linear = mk.GDN.bind(
        prefix="linear_attn",
        k_heads="ssm_k_heads",
        v_heads="ssm_v_heads",
        k_dim="ssm_k_dim",
        v_dim="ssm_v_dim",
        conv_kernel="ssm_conv_kernel",
        gate="sigmoid",
    )
    schedule = mk.Schedule(
        mixer=mk.Every(n=2, last=_SynthBaseModel.attn, rest=linear),
        ffn=_SynthBaseModel.moe,
        pre_norm=_SynthBaseModel.schedule.pre_norm,
        post_norm=_SynthBaseModel.schedule.post_norm,
    )


class _HFBoundGateGDNModel(_SynthBaseModel):
    """Synthetic hybrid model reading GDN gate activation from an HF config key."""

    name = "b8_hf_gate_gdn"
    linear = mk.GDN.bind(
        prefix="linear_attn",
        k_heads="ssm_k_heads",
        v_heads="ssm_v_heads",
        k_dim="ssm_k_dim",
        v_dim="ssm_v_dim",
        conv_kernel="ssm_conv_kernel",
        gate=("linear_gate_act", "silu"),
    )
    schedule = mk.Schedule(
        mixer=mk.Every(n=2, last=_SynthBaseModel.attn, rest=linear),
        ffn=_SynthBaseModel.moe,
        pre_norm=_SynthBaseModel.schedule.pre_norm,
        post_norm=_SynthBaseModel.schedule.post_norm,
    )


class _Bf16DenseModel(_SynthBaseModel):
    """Tiny synthetic model with `bf16` dense projections and `fp8` routed experts."""

    name = "b8_bf16_dense"
    attn = dataclasses.replace(
        _SynthBaseModel.attn,
        options={
            **_SynthBaseModel.attn.options,
            "weight_dtypes": {"att_in": "bf16", "att_out": "bf16"},
        },
    )
    linear = dataclasses.replace(
        _SynthBaseModel.linear,
        options={
            **_SynthBaseModel.linear.options,
            "weight_dtypes": {"lin_in": "bf16", "lin_out": "bf16"},
        },
    )
    moe = dataclasses.replace(
        _SynthBaseModel.moe,
        options={
            **_SynthBaseModel.moe.options,
            "weight_dtypes": {"sh13": "bf16", "sh2": "bf16", "e13": "fp8_channel"},
        },
    )
    schedule = mk.Schedule(
        mixer=mk.Every(n=2, last=attn, rest=linear),
        ffn=moe,
        pre_norm=_SynthBaseModel.schedule.pre_norm,
        post_norm=_SynthBaseModel.schedule.post_norm,
    )


class _GQAOnlyBf16Model(_SynthBaseModel):
    """Mixed policy: GQA `bf16` + GDN `fp8` + MoE `fp8` (shares `in_s`/`out_s`)."""

    name = "b8_gqa_only_bf16"
    attn = _Bf16DenseModel.attn
    schedule = mk.Schedule(
        mixer=mk.Every(n=2, last=attn, rest=_SynthBaseModel.linear),
        ffn=_SynthBaseModel.moe,
        pre_norm=_SynthBaseModel.schedule.pre_norm,
        post_norm=_SynthBaseModel.schedule.post_norm,
    )


class _GDNOnlyBf16Model(_SynthBaseModel):
    """Mixed policy: GQA `fp8` + GDN `bf16` + MoE `fp8` (shares `in_s`/`out_s`)."""

    name = "b8_gdn_only_bf16"
    linear = _Bf16DenseModel.linear
    schedule = mk.Schedule(
        mixer=mk.Every(n=2, last=_SynthBaseModel.attn, rest=linear),
        ffn=_SynthBaseModel.moe,
        pre_norm=_SynthBaseModel.schedule.pre_norm,
        post_norm=_SynthBaseModel.schedule.post_norm,
    )


class _Sh13OnlyBf16Model(_SynthBaseModel):
    """Mixed policy: MoE `sh13: bf16` + `sh2: fp8`."""

    name = "b8_sh13_only_bf16"
    moe = dataclasses.replace(
        _SynthBaseModel.moe,
        options={**_SynthBaseModel.moe.options, "weight_dtypes": {"sh13": "bf16"}},
    )
    schedule = dataclasses.replace(_SynthBaseModel.schedule, ffn=moe)


def test_gdn_gate_binding_and_validation() -> None:
    g_default = _SynthBaseModel.derive_geometry()
    assert g_default.gdn_gate == "silu"

    g_sig = _SigmoidGDNModel.derive_geometry()
    assert g_sig.gdn_gate == "sigmoid"
    # Static literal bind(gate="sigmoid") option takes precedence over hf_config
    # gdn_gate, while an unbound gate reads gdn_gate from hf_config.
    assert (
        _SigmoidGDNModel.linear.resolve(
            {
                "hidden_size": 256,
                **_SynthBaseModel.default_hf_config,
                "gdn_gate": "silu",
            }
        ).gate
        == "sigmoid"
    )
    assert (
        _SynthBaseModel.linear.resolve(
            {
                "hidden_size": 256,
                **_SynthBaseModel.default_hf_config,
                "gdn_gate": "sigmoid",
            }
        ).gate
        == "sigmoid"
    )
    # hf_config_for_geometry preserves non-default gdn_gate even when not in
    # explicit_fields
    from vllm_torchtpu.megakernel.core.derive import hf_config_for_geometry

    cfg_from_sig = hf_config_for_geometry(
        _SynthBaseModel, dataclasses.replace(g_default, gdn_gate="sigmoid")
    )
    assert cfg_from_sig["gdn_gate"] == "sigmoid"
    cfg_back_silu = hf_config_for_geometry(
        _SigmoidGDNModel, dataclasses.replace(g_sig, gdn_gate="silu")
    )
    assert cfg_back_silu["gdn_gate"] == "silu"

    g_hf_default = _HFBoundGateGDNModel.derive_geometry()
    assert g_hf_default.gdn_gate == "silu"

    cfg_sig = {**_SynthBaseModel.default_hf_config, "linear_gate_act": "sigmoid"}
    g_hf_sig = _HFBoundGateGDNModel.derive_geometry(cfg_sig)
    assert g_hf_sig.gdn_gate == "sigmoid"
    shrunk_cfg = _HFBoundGateGDNModel.shrink_hf_config(cfg_sig, periods=1, R=2)
    assert shrunk_cfg["linear_gate_act"] == "sigmoid"

    with pytest.raises(mk.MegakernelConfigError, match="gate"):
        mk.GDNModule(gate="relu")

    with pytest.raises(mk.MegakernelConfigError, match="gate"):
        _HFBoundGateGDNModel.derive_geometry(
            {**_SynthBaseModel.default_hf_config, "linear_gate_act": "relu"}
        )


def test_per_weight_dtype_policy() -> None:
    with pytest.raises(mk.MegakernelConfigError, match="unknown weight"):
        mk.GQAModule(weight_dtypes={"bad": "bf16"})
    with pytest.raises(mk.MegakernelConfigError, match="must be 'fp8' or 'bf16'"):
        mk.GDNModule(weight_dtypes={"lin_in": "int8"})
    with pytest.raises(mk.MegakernelConfigError, match="share the same weight dtype"):
        mk.MoEModule(weight_dtypes={"e13": "bf16", "e2": "fp8"})

    g = _Bf16DenseModel.shrink(periods=1, R=2)
    ex = mk.ExecSpec(
        R=2,
        B=4,
        T=1,
        ctx=256,
        tiles=mk.Tiles(
            bank=512 << 10, nbd=10, nbe=6, ebank=256 << 10, vmem_mib=32
        ).with_modules({"gqa": {"kv_blk": 256}}),
        interpret=True,
        cache=mk.CacheExec(paged_kv=True, num_pages=128, pool_gather=False),
    )
    spec = _Bf16DenseModel.to_model_spec(g, R=2)
    pl = mk.planner.plan(spec, ex)

    # Scale smalls are dropped when dense projections are bf16 passthrough
    for dropped in ("in_s", "out_s", "sh13_s", "sh2_s"):
        assert dropped not in pl.smalls_layout
    for retained in (
        "in_norm",
        "post_norm",
        "qn",
        "kn",
        "conv",
        "alog",
        "dtb",
        "gnorm",
        "sh_gate",
    ):
        assert retained in pl.smalls_layout
    for k_bf16 in ("att_in", "att_out", "lin_in", "lin_out", "sh13", "sh2"):
        assert jnp.dtype(pl.weight_decls[k_bf16].dtype) == jnp.dtype(jnp.bfloat16)
    for k_fp8 in ("e13", "e2"):
        assert jnp.dtype(pl.weight_decls[k_fp8].dtype) == jnp.dtype(jnp.float8_e4m3fn)

    # Mixed policies keep shared smalls names in smalls_layout while module params
    # track each module's own static scale policy independently
    pl_gqa_bf16 = mk.planner.plan(_GQAOnlyBf16Model.to_model_spec(g, R=2), ex)
    assert "in_s" in pl_gqa_bf16.smalls_layout and "out_s" in pl_gqa_bf16.smalls_layout
    assert not pl_gqa_bf16.module_params["gqa"].in_scaled
    assert not pl_gqa_bf16.module_params["gqa"].out_scaled
    assert pl_gqa_bf16.module_params["gdn"].in_scaled
    assert pl_gqa_bf16.module_params["gdn"].out_scaled

    pl_gdn_bf16 = mk.planner.plan(_GDNOnlyBf16Model.to_model_spec(g, R=2), ex)
    assert "in_s" in pl_gdn_bf16.smalls_layout and "out_s" in pl_gdn_bf16.smalls_layout
    assert pl_gdn_bf16.module_params["gqa"].in_scaled
    assert pl_gdn_bf16.module_params["gqa"].out_scaled
    assert not pl_gdn_bf16.module_params["gdn"].in_scaled
    assert not pl_gdn_bf16.module_params["gdn"].out_scaled

    pl_sh13_bf16 = mk.planner.plan(_Sh13OnlyBf16Model.to_model_spec(g, R=2), ex)
    assert "sh13_s" not in pl_sh13_bf16.smalls_layout
    assert "sh2_s" in pl_sh13_bf16.smalls_layout
    assert not pl_sh13_bf16.module_params["moe"].sh13_scaled
    assert pl_sh13_bf16.module_params["moe"].sh2_scaled

    # Loading an FP8 vLLM checkpoint into a bf16-policy model dequantizes via
    # slice_alias_targets
    g_fp8 = _SynthBaseModel.shrink(periods=1, R=2)
    w_hf_fp8 = mk.normalize_hf_for_vllm(
        _SynthBaseModel,
        ex,
        mk.random_hf_weights(jax.random.key(3), g_fp8, model_def=_SynthBaseModel),
        g=g_fp8,
    )
    src_fp8_vllm = mk.SyntheticVLLMWeightSource(_SynthBaseModel, ex, w_hf_fp8, g=g_fp8)
    loaded_from_fp8 = mk.load_weights(_Bf16DenseModel, ex, src_fp8_vllm, g=g, tp_rank=0)
    for k_bf16 in ("att_in", "att_out", "lin_in", "lin_out", "sh13", "sh2"):
        assert jnp.dtype(loaded_from_fp8[k_bf16].dtype) == jnp.dtype(jnp.bfloat16)
        max_abs = float(jnp.max(jnp.abs(loaded_from_fp8[k_bf16].astype(jnp.float32))))
        assert max_abs > 0.0
    del w_hf_fp8, src_fp8_vllm, loaded_from_fp8
    reclaim_cpu_memory(clear_caches=True)


def test_merged_tile_operand_layout() -> None:
    # Direct unit test of unpack_local_weight for rank-3, rank-4, and rank-5 shapes
    x3 = jnp.arange(2 * 128 * 64, dtype=jnp.bfloat16).reshape(2 * 128, 64)
    u3 = mk.kernel.unpack_local_weight(
        x3, (2, 128, 64), name="per_layer", allow_merged_tiles=True
    )
    assert u3.shape == (2, 128, 64)
    u3_b = mk.kernel.unpack_local_weight(
        x3[None], (2, 128, 64), name="per_layer", allow_merged_tiles=True
    )
    assert u3_b.shape == (2, 128, 64)

    x4 = jnp.arange(3 * 2 * 128 * 64, dtype=jnp.bfloat16).reshape(3, 2 * 128, 64)
    u4 = mk.kernel.unpack_local_weight(
        x4, (3, 2, 128, 64), name="stacked", allow_merged_tiles=True
    )
    assert u4.shape == (3, 2, 128, 64)

    x_es = jnp.arange(3 * 4 * 64, dtype=jnp.float32).reshape(3, 4, 64)
    u_es = mk.kernel.unpack_local_weight(
        x_es[None], (3, 4, 1, 64), name="es", allow_merged_tiles=True
    )
    assert u_es.shape == (3, 4, 1, 64)

    # End-to-end step parity: merged_tiles=True vs merged_tiles=False (default)
    R, ctx = 2, 128
    mesh = Mesh(np.array(jax.devices("cpu")[:R]), ("tp",))
    tp = NamedSharding(mesh, P("tp"))
    g = _SynthBaseModel.derive_geometry()
    spec = _SynthBaseModel.to_model_spec(g, R=R)
    ex = mk.ExecSpec(
        R=R,
        B=4,
        T=1,
        ctx=ctx,
        tiles=mk.Tiles(
            bank=512 << 10, nbd=10, nbe=6, ebank=256 << 10, vmem_mib=32
        ).with_modules({"gqa": {"kv_blk": 128}}),
        interpret=True,
        cache=mk.CacheExec(paged_kv=True, num_pages=64, pool_gather=False),
    )
    pl = mk.planner.plan(spec, ex)
    pos, hid_l, w_l, st_l = mk.random_logical_inputs(
        jax.random.key(19), g, ex, model_def=_SynthBaseModel
    )
    _, hid_mk, w_tiled, st_mk = mk.pack_inputs(
        pos, hid_l, w_l, st_l, g, ex, mesh=mesh, build_default_pool=True
    )
    w_merged_host = mk.pack_logical_weights(
        _SynthBaseModel, ex, w_l, g=g, merged_tiles=True
    )
    # Default pack_logical_weights keeps tiled layout; merged_tiles=True merges nt*tk
    for k in pl.static_kinds:
        nt_k, tk_k, n_k = pl.nt[k], pl.tk[k], pl.kinds[k][1]
        assert w_tiled[k].shape[-3:] == (nt_k, tk_k, n_k)
        assert w_merged_host[k].shape[-2:] == (nt_k * tk_k, n_k)
        assert w_merged_host[k].ndim == w_tiled[k].ndim - 1
        np.testing.assert_array_equal(
            np.asarray(w_merged_host[k]).view(np.uint8),
            np.asarray(w_tiled[k]).reshape(w_merged_host[k].shape).view(np.uint8),
        )
    assert w_tiled["es"].ndim == 5
    assert w_merged_host["es"].ndim == 4
    np.testing.assert_array_equal(
        np.asarray(w_merged_host["es"]),
        np.asarray(w_tiled["es"]).reshape(w_merged_host["es"].shape),
    )

    # load_weights with merged_tiles=True produces rank-3 stacked static operands
    # that match reshaped default operands bit-for-bit across all TP ranks
    src = mk.MappingWeightSource(w_l)
    lw_def_ranks = [
        mk.load_weights(_SynthBaseModel, ex, src, g=g, tp_rank=r) for r in range(R)
    ]
    lw_mrg_ranks = [
        mk.load_weights(_SynthBaseModel, ex, src, g=g, tp_rank=r, merged_tiles=True)
        for r in range(R)
    ]
    lw_default, lw_merged = lw_def_ranks[0], lw_mrg_ranks[0]
    for k in pl.static_kinds:
        assert lw_default[k].ndim == 4
        assert lw_merged[k].ndim == 3
        np.testing.assert_array_equal(
            np.asarray(lw_merged[k]).view(np.uint8),
            np.asarray(lw_default[k]).reshape(lw_merged[k].shape).view(np.uint8),
        )
    assert lw_default["es"].ndim == 4
    assert lw_merged["es"].ndim == 3
    np.testing.assert_array_equal(
        np.asarray(lw_merged["es"]),
        np.asarray(lw_default["es"]).reshape(lw_merged["es"].shape),
    )

    w_merged = {
        k: (
            tuple(jax.device_put(x, tp) for x in v)
            if isinstance(v, tuple)
            else jax.device_put(v, tp)
        )
        for k, v in w_merged_host.items()
    }
    w_lw_merged = {
        k: (
            tuple(
                jax.device_put(
                    jnp.stack([lw_mrg_ranks[r][k][i] for r in range(R)], axis=0), tp
                )
                for i in range(len(lw_merged[k]))
            )
            if isinstance(lw_merged[k], tuple)
            else jax.device_put(
                jnp.stack([lw_mrg_ranks[r][k] for r in range(R)], axis=0), tp
            )
        )
        for k in pl.w_names
    }

    del lw_def_ranks, lw_mrg_ranks, lw_default, lw_merged, src, w_merged_host

    # DirectHBM make_step bit-exact between tiled, pack_logical_weights, and
    # load_weights(merged_tiles=True) operands
    step_d, _ = mk.make_step(mesh, spec, ex, donate_states=False)
    out_d_tiled, _ = step_d(pos, hid_mk, w_tiled, st_mk)
    out_d_merged, _ = step_d(pos, hid_mk, w_merged, st_mk)
    out_d_lw_merged, _ = step_d(pos, hid_mk, w_lw_merged, st_mk)
    np.testing.assert_array_equal(np.asarray(out_d_merged), np.asarray(out_d_tiled))
    np.testing.assert_array_equal(np.asarray(out_d_lw_merged), np.asarray(out_d_tiled))
    del step_d, st_mk, w_lw_merged, out_d_tiled, out_d_merged, out_d_lw_merged
    reclaim_cpu_memory(clear_caches=True)


def test_comm_params_derives_pc_hpc_pr() -> None:
    ex = mk.ExecSpec(R=8, B=4, T=1, ctx=2048)
    tiles = mk.Tiles()

    cp_4096 = mk.collectives.comm_params(ex, tiles, 4096)
    assert (cp_4096.PC, cp_4096.HPC, cp_4096.PR) == (1024, 4, 16)

    cp_2560 = mk.collectives.comm_params(ex, tiles, 2560)
    assert (cp_2560.PC, cp_2560.HPC, cp_2560.PR) == (640, 4, 16)

    # Custom secondary ring width (e.g. HCSublayer with width=128)
    cp_hc = mk.collectives.comm_params(ex, tiles, 128)
    assert (cp_hc.PC, cp_hc.HPC, cp_hc.PR) == (128, 1, 16)
    scr = mk.collectives.ring_scratch(cp_hc)
    assert "send" in scr and "recv" in scr and "ar_ssem" in scr and "ar_rsem" in scr


def test_tile_rule_context_and_keyword_callable() -> None:
    def ctx_rule(tc: mk.TileContext) -> mk.Tiles:
        assert isinstance(tc, mk.TileContext)
        assert tc.NS == tc.B // tc.T
        base = mk.default_tiles(tc.B, moe_tp=tc.moe_tp, R=tc.R)
        return dataclasses.replace(base, nbd=8 if tc.T > 1 else 14)

    prof_ctx = mk.Profile(
        name="b8_ctx_tiles",
        numerics="exact",
        tiles=ctx_rule,
    )
    base_ex = mk.ExecSpec(R=8, B=4, T=1, ctx=4096)
    ex_t1 = prof_ctx.exec_for(base_ex, B=16, T=1)
    ex_t4 = prof_ctx.exec_for(base_ex, B=16, T=4)
    assert ex_t1.resolved_tiles.nbd == 14
    assert ex_t4.resolved_tiles.nbd == 8
    assert prof_ctx.tiles_for(mk.TileContext(B=16, T=4, R=8)).nbd == 8
    assert prof_ctx.tiles_for(16, R=8, T=4).nbd == 8

    # Approx knob enabled only at T=2 or ctx > 4096 is caught by
    # approx_features / _check_exact
    def verify_only_approx(tc: mk.TileContext) -> mk.Tiles:
        base = mk.default_tiles(tc.B, moe_tp=tc.moe_tp, R=tc.R)
        return dataclasses.replace(base, dense_acc_pair=(tc.T == 2))

    with pytest.raises(ValueError, match="tiles.dense_acc_pair"):
        mk.Profile(name="b8_bad_exact", numerics="exact", tiles=verify_only_approx)
    prof_approx = mk.Profile(
        name="b8_ok_approx", numerics="approx", tiles=verify_only_approx
    )
    assert "tiles.dense_acc_pair" in mk.profile.approx_features(prof_approx)

    def long_ctx_approx(tc: mk.TileContext) -> mk.Tiles:
        base = mk.default_tiles(tc.B, moe_tp=tc.moe_tp, R=tc.R)
        return dataclasses.replace(base, dense_acc_pair=(tc.ctx > 4096))

    with pytest.raises(ValueError, match="tiles.dense_acc_pair"):
        mk.Profile(name="b8_bad_ctx_exact", numerics="exact", tiles=long_ctx_approx)
