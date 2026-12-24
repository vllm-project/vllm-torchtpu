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
"""Model-free unit tests for `ModelDef`, `derive.py`, and `reference.py`."""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.megakernel.core.megakernel_fakes import TINY_TILES
from vllm_torchtpu.megakernel.core import (
    derive,
    geometry,
    model_def,
    module,
    pool,
    profile,
    reference,
    schedule,
    spec,
    validate,
)
from vllm_torchtpu.megakernel.core.decls import REQUIRED
from vllm_torchtpu.megakernel.core.errors import MegakernelConfigError
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.core.model_def import (
    Every,
    FromHF,
    FromHFLayerTypes,
    LMHead,
    ModelDef,
    Schedule,
    find_model,
    get_model,
    list_models,
    register_model,
)
from vllm_torchtpu.megakernel.core.modules import (
    GDN,
    GQA,
    Embedding,
    GDNModule,
    GQAModule,
    MoE,
    MoEModule,
    Norm,
)
from vllm_torchtpu.megakernel.core.ops import BF16, F32, I32, rmsnorm, round_bf16
from vllm_torchtpu.megakernel.core.pool import PoolBackend, with_cache
from vllm_torchtpu.megakernel.core.profile import DEFAULT_PROFILE, Profile
from vllm_torchtpu.megakernel.core.spec import ModelSpec, Module, SwitchSlot
from vllm_torchtpu.megakernel.core.weights.spec_inputs import random_spec_inputs


@pytest.fixture()
def isolated_model_registry(monkeypatch: pytest.MonkeyPatch):
    """Snapshot and restore model and profile registries around mutation tests."""
    monkeypatch.setattr(model_def, "_MODEL_REGISTRY", dict(model_def._MODEL_REGISTRY))
    monkeypatch.setattr(model_def, "_ARCH_REGISTRY", dict(model_def._ARCH_REGISTRY))
    monkeypatch.setattr(
        model_def, "_MODEL_TYPE_REGISTRY", dict(model_def._MODEL_TYPE_REGISTRY)
    )
    monkeypatch.setattr(profile, "_REGISTRY", dict(profile._REGISTRY))
    monkeypatch.setattr(profile, "_MODEL_DEFAULTS", dict(profile._MODEL_DEFAULTS))


def assert_modules_equal(ba: Module, bb: Module) -> None:
    """Assert structural equality of two `Module` instances including `prefix`."""
    assert type(ba) is type(bb)
    assert (
        ba.name,
        ba.reduction,
        ba.input_norm,
        ba.prefix,
        ba.options,
    ) == (
        bb.name,
        bb.reduction,
        bb.input_norm,
        bb.prefix,
        bb.options,
    )
    if isinstance(ba, GQAModule):
        assert isinstance(bb, GQAModule)
        assert (ba.pool_layout, ba.qk_norm, ba.output_gate) == (
            bb.pool_layout,
            bb.qk_norm,
            bb.output_gate,
        )
    elif isinstance(ba, GDNModule):
        assert isinstance(bb, GDNModule)
        assert (ba.pool_layout, ba.gate, ba._explicit_gate) == (
            bb.pool_layout,
            bb.gate,
            bb._explicit_gate,
        )
    elif isinstance(ba, MoEModule):
        assert isinstance(bb, MoEModule)
        assert (
            ba.shared_gate,
            ba._explicit_moe_tp,
            ba._explicit_e_slots,
            ba.moe_tp,
            ba.e_slots,
        ) == (
            bb.shared_gate,
            bb._explicit_moe_tp,
            bb._explicit_e_slots,
            bb.moe_tp,
            bb.e_slots,
        )
    elif isinstance(ba, Norm):
        assert isinstance(bb, Norm)
        assert (ba.zero_centered, ba.eps, ba.param_name) == (
            bb.zero_centered,
            bb.eps,
            bb.param_name,
        )
    elif isinstance(ba, Embedding):
        assert isinstance(bb, Embedding)
        assert (ba.param_name, ba.dtype) == (bb.param_name, bb.dtype)


def assert_pool_backends_equal(ba: PoolBackend | None, bb: PoolBackend | None) -> None:
    """Assert structural equality of two `PoolBackend` instances including callbacks."""
    if ba is None or bb is None:
        assert ba is bb
        return
    assert type(ba) is type(bb) is PoolBackend
    assert (
        ba.layout,
        ba.kernel_names,
        ba.page_table_state_name,
        ba.supports_fused_io,
        ba.supports_pool_gather,
    ) == (
        bb.layout,
        bb.kernel_names,
        bb.page_table_state_name,
        bb.supports_fused_io,
        bb.supports_pool_gather,
    )
    for attr in ("gather_states", "scatter_states", "can_pool_gather"):
        fn_a = getattr(ba, attr)
        fn_b = getattr(bb, attr)
        assert callable(fn_a) and callable(fn_b)
        assert fn_a.__code__ is fn_b.__code__
        assert fn_a.__qualname__ == fn_b.__qualname__
        nl_a = inspect.getclosurevars(fn_a).nonlocals
        nl_b = inspect.getclosurevars(fn_b).nonlocals
        assert set(nl_a) == set(nl_b)
        assert nl_a["layout"] == nl_b["layout"]
        if "has_rec" in nl_a:
            assert nl_a["has_rec"] == nl_b["has_rec"]
        if "rec_chunk" in nl_a:
            assert nl_a["rec_chunk"] == nl_b["rec_chunk"]
        if "check" in nl_a:
            chk_a, chk_b = nl_a["check"], nl_b["check"]
            assert (
                getattr(chk_a, "__func__", chk_a),
                getattr(chk_a, "__self__", None),
            ) == (
                getattr(chk_b, "__func__", chk_b),
                getattr(chk_b, "__self__", None),
            )
    for ex_probe in (
        with_cache(ExecSpec(R=8, B=8, T=1, ctx=256), paged_kv=True),
        with_cache(
            ExecSpec(R=8, B=24, T=4, ctx=256),
            paged_kv=True,
            pool_gather="eligible",
        ),
    ):
        assert ba.can_pool_gather(ex_probe) == bb.can_pool_gather(ex_probe)


def assert_specs_equal(spec_a: ModelSpec, spec_b: ModelSpec) -> None:
    """Assert structural equality of two `ModelSpec` instances."""
    assert type(spec_a) is type(spec_b) is ModelSpec
    assert spec_a.name == spec_b.name
    assert type(spec_a.config) is type(spec_b.config)
    assert spec_a.config == spec_b.config
    assert_pool_backends_equal(spec_a.cache_backend, spec_b.cache_backend)
    assert spec_a.layer_type.name == spec_b.layer_type.name
    assert len(spec_a.layer_type.slots) == len(spec_b.layer_type.slots)
    for sa, sb in zip(spec_a.layer_type.slots, spec_b.layer_type.slots, strict=True):
        if isinstance(sa, SwitchSlot):
            assert isinstance(sb, SwitchSlot)
            assert sa.name == sb.name
            assert sa.branch_counts == sb.branch_counts
            assert sa.period == sb.period
            for ba, bb in zip(sa.branches, sb.branches, strict=True):
                assert_modules_equal(ba, bb)
        else:
            assert isinstance(sa, Module) and isinstance(sb, Module)
            assert_modules_equal(sa, sb)
    for ba, bb in zip(spec_a.all_modules(), spec_b.all_modules(), strict=True):
        assert_modules_equal(ba, bb)


class _DenseMLPModule(Module):
    """Test-only dense-FFN override module (shared SwiGLU MLP, no routed experts)."""

    name = "dense_mlp"
    GEOMETRY_FIELDS = {"shared_inter": ("shared_expert_intermediate_size", REQUIRED)}
    OPTIONS = {"shared_gate": True}

    def reference(
        self,
        params: Mapping[str, Any],
        x: Any,
        state: Any = None,
        *,
        g: Any = None,
        ex: ExecSpec,
        layer_idx: int = 0,
        **_: Any,
    ) -> tuple[jax.Array, Any]:
        geom = self._require_geometry(g)
        R, B = ex.R, ex.B
        ISR = int(geom.IS) // R
        x_f32 = x[:B].astype(F32)
        xb = x_f32.astype(BF16).astype(F32)
        sh_gate_l = params["sh_gate"][:, layer_idx]
        sh13_l = params["sh13"][:, layer_idx]
        sh13_s_l = params["sh13_s"][:, layer_idx]
        sh2_l = params["sh2"][:, layer_idx]
        sh2_s_l = params["sh2_s"][:, layer_idx]
        partials = []
        for r in range(R):
            sg = jax.nn.sigmoid(
                jnp.sum(x_f32 * sh_gate_l[r][None, :], axis=-1, keepdims=True)
            )
            g13 = (xb @ sh13_l[r].astype(F32)) * sh13_s_l[r]
            mid = (
                round_bf16(
                    round_bf16(jax.nn.silu(round_bf16(g13[:, :ISR])))
                    * round_bf16(g13[:, ISR:])
                )
                .astype(BF16)
                .astype(F32)
            )
            part_r = (mid @ sh2_l[r].astype(F32)) * sh2_s_l[r] * sg
            partials.append(part_r.astype(BF16).astype(F32))
        return jnp.sum(jnp.stack(partials, axis=0), axis=0), state


def test_core_model_def_modules_have_no_qwen_literals():
    """Core `ModelDef`, `weights/`, `runtime/` have no Qwen names or suppressions."""
    pkg_dir = Path(derive.__file__).parent
    weight_files = sorted((pkg_dir / "weights").glob("*.py"))
    runtime_files = sorted((pkg_dir / "runtime").glob("*.py"))
    core_files = (
        [
            Path(mod.__file__)
            for mod in (
                module,
                spec,
                derive,
                geometry,
                schedule,
                reference,
                validate,
                model_def,
            )
        ]
        + weight_files
        + runtime_files
    )
    for path in core_files:
        text = path.read_text(encoding="utf-8")
        assert "fmt: skip" not in text, f"{path.name} contains fmt: skip"
        assert "noqa: E501" not in text, f"{path.name} contains noqa: E501"
        if path in weight_files or path in runtime_files:
            assert "noqa" not in text, f"{path.name} contains noqa"
        low = text.lower()
        assert "qwen" not in low, f"{path.name} must not mention Qwen"


def test_module_and_pool_backend_equality_helpers_and_geometry_check():
    """Equality helpers, `make_pool_backend`, and `ModelGeometry.check` contracts."""
    b1 = MoEModule(prefix="mlp")
    b2 = MoEModule(prefix="mlp")
    b3 = MoEModule(prefix="other")
    assert b1 != b2 and b1 != b3
    assert_modules_equal(b1, b2)
    with pytest.raises(AssertionError):
        assert_modules_equal(b1, b3)

    mg = geometry.ModelGeometry(
        L=8,
        att_every=4,
        H=1024,
        NH=8,
        NKV=2,
        HD=256,
        ROT=64,
        KH=8,
        VH=16,
        KD=128,
        VD=128,
        E=128,
        TOPK=4,
        I=1024,
        IS=1024,
    )
    kv_decl = GQAModule(geometry=mg).cache_decl(mg)
    rec_decl = GDNModule(geometry=mg).cache_decl(mg)
    assert kv_decl is not None and rec_decl is not None
    play = pool.derive_pool_layout(([rec_decl] * 3 + [kv_decl]) * 2, R=8)
    assert_modules_equal(
        GDNModule(pool_layout=play, gate="sigmoid"),
        GDNModule(pool_layout=play, gate="sigmoid"),
    )
    with pytest.raises(AssertionError):
        assert_modules_equal(GDNModule(pool_layout=play), GDNModule())
    with pytest.raises(AssertionError):
        assert_modules_equal(
            GDNModule(pool_layout=play, gate="silu"),
            GDNModule(pool_layout=play, gate="sigmoid"),
        )
    pb1 = pool.make_pool_backend(play, check=mg.check, rec_chunk=GDNModule.chunk_rows)
    pb2 = pool.make_pool_backend(play, check=mg.check, rec_chunk=GDNModule.chunk_rows)
    pb3 = pool.make_pool_backend(
        play,
        check=dataclasses.replace(mg, L=16).check,
        rec_chunk=GDNModule.chunk_rows,
    )
    assert pb1 != pb2 and pb1 != pb3
    assert_pool_backends_equal(pb1, pb2)
    with pytest.raises(AssertionError):
        assert_pool_backends_equal(pb1, pb3)

    with pytest.raises(MegakernelConfigError, match="divisible by att_every"):
        dataclasses.replace(mg, L=5).check(ExecSpec(R=2, B=2, T=1, ctx=128))
    with pytest.raises(MegakernelConfigError, match="Invalid B=3, T=2"):
        mg.check(ExecSpec(R=2, B=3, T=2, ctx=128))


def test_schedule_validation_errors_name_layer_index_and_value(isolated_model_registry):
    """Unknown layer types, bad mixer order, norm mismatches, and OOB overrides fail."""
    attn = GQA.bind("self_attn")
    gdn = GDN.bind("linear_attn")
    moe = MoE.bind("mlp")
    in_norm = Norm.bind("input_layernorm", zero_centered=True)
    post_norm = Norm.bind("post_attention_layernorm", zero_centered=True)
    final_norm_b = Norm.bind("model.norm", zero_centered=True)

    sched_hf = Schedule(
        mixer=FromHFLayerTypes(
            field="layer_types",
            mapping={"full_attention": attn, "linear_attention": gdn},
        ),
        ffn=moe,
        pre_norm=in_norm,
        post_norm=post_norm,
    )

    valid_hf_cfg = {
        "hidden_size": 1024,
        "num_hidden_layers": 2,
        "rms_norm_eps": 1e-6,
        "rope_theta": 500_000.0,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "k_heads": 8,
        "v_heads": 16,
        "k_dim": 128,
        "v_dim": 128,
        "conv_kernel": 4,
        "num_experts": 128,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 1024,
        "shared_expert_intermediate_size": 1024,
        "layer_types": ["linear_attention", "full_attention"],
    }
    with pytest.raises(MegakernelConfigError, match=r"layer index 3.*num_layers=2"):

        @register_model(name="bad_oob_model")
        class _BadOOBModel(ModelDef):
            default_hf_config = valid_hf_cfg
            geometry = FromHF(
                hidden=("hidden_size", 1024),
                layers=("num_hidden_layers", 4),
                eps=("rms_norm_eps", 1e-6),
            )
            schedule = Schedule(
                mixer=Every(n=2, last=attn, rest=gdn),
                ffn=moe,
                pre_norm=in_norm,
                post_norm=post_norm,
                overrides={3: {"ffn": moe}},
            )
            final_norm = final_norm_b

    with pytest.raises(MegakernelConfigError, match=r"mamba2.*layer 1"):

        @register_model(name="bad_lt_model")
        class _BadLTModel(ModelDef):
            default_hf_config = {
                **valid_hf_cfg,
                "layer_types": ["linear_attention", "mamba2"],
            }
            geometry = FromHF(
                hidden="hidden_size",
                layers="num_hidden_layers",
                eps="rms_norm_eps",
            )
            schedule = sched_hf
            final_norm = final_norm_b

    with pytest.raises(
        MegakernelConfigError, match=r"bad_missing_field_model.*num_attention_heads"
    ):

        @register_model(name="bad_missing_field_model")
        class _BadMissingFieldModel(ModelDef):
            default_hf_config = {
                "hidden_size": 1024,
                "num_hidden_layers": 2,
                "rms_norm_eps": 1e-6,
            }
            geometry = FromHF(
                hidden="hidden_size",
                layers="num_hidden_layers",
                eps="rms_norm_eps",
            )
            schedule = Schedule(
                mixer=Every(n=2, last=attn, rest=gdn),
                ffn=moe,
                pre_norm=in_norm,
                post_norm=post_norm,
            )
            final_norm = final_norm_b

    with pytest.raises(MegakernelConfigError, match=r"zero_centered=False"):

        @register_model(name="bad_norm_zc_model")
        class _BadNormZCModel(ModelDef):
            default_hf_config = valid_hf_cfg
            geometry = FromHF(
                hidden="hidden_size",
                layers="num_hidden_layers",
                eps="rms_norm_eps",
            )
            schedule = Schedule(
                mixer=Every(n=2, last=attn, rest=gdn),
                ffn=moe,
                pre_norm=Norm.bind("input_layernorm", zero_centered=True),
                post_norm=Norm.bind("post_attention_layernorm", zero_centered=False),
            )
            final_norm = final_norm_b

    with pytest.raises(MegakernelConfigError, match=r"layer 0 slot 'pre_norm' is None"):

        @register_model(name="bad_missing_pre_norm")
        class _BadMissingPreNorm(ModelDef):
            default_hf_config = valid_hf_cfg
            geometry = FromHF(
                hidden="hidden_size",
                layers="num_hidden_layers",
                eps="rms_norm_eps",
            )
            schedule = Schedule(
                mixer=Every(n=2, last=attn, rest=gdn),
                ffn=moe,
                pre_norm=None,
                post_norm=post_norm,
            )
            final_norm = final_norm_b

    with pytest.raises(
        MegakernelConfigError, match=r"layer 0 slot 'post_norm' is None"
    ):

        @register_model(name="bad_missing_post_norm")
        class _BadMissingPostNorm(ModelDef):
            default_hf_config = valid_hf_cfg
            geometry = FromHF(
                hidden="hidden_size",
                layers="num_hidden_layers",
                eps="rms_norm_eps",
            )
            schedule = Schedule(
                mixer=Every(n=2, last=attn, rest=gdn),
                ffn=moe,
                pre_norm=in_norm,
                post_norm=None,
            )
            final_norm = final_norm_b

    with pytest.raises(MegakernelConfigError, match=r"final_norm is None"):

        @register_model(name="bad_missing_final_norm")
        class _BadMissingFinalNorm(ModelDef):
            default_hf_config = valid_hf_cfg
            geometry = FromHF(
                hidden="hidden_size",
                layers="num_hidden_layers",
                eps="rms_norm_eps",
            )
            schedule = Schedule(
                mixer=Every(n=2, last=attn, rest=gdn),
                ffn=moe,
                pre_norm=in_norm,
                post_norm=post_norm,
            )
            final_norm = None

    @register_model(name="no_def_cfg_custom_eps")
    class _NoDefCfgCustomEps(ModelDef):
        geometry = FromHF(
            hidden="hidden_size",
            layers=("num_hidden_layers", 2),
            eps="rms_norm_eps",
        )
        schedule = Schedule(
            mixer=Every(n=2, last=attn, rest=gdn),
            ffn=moe,
            pre_norm=Norm.bind("input_layernorm", zero_centered=True, eps=1e-5),
            post_norm=Norm.bind(
                "post_attention_layernorm", zero_centered=True, eps=1e-5
            ),
        )
        final_norm = Norm.bind("model.norm", zero_centered=True, eps=1e-5)

    with pytest.raises(
        MegakernelConfigError, match=r"layer 1 slot 'post_norm' is None"
    ):

        @register_model(name="bad_override_post_norm_none")
        class _BadOverridePostNormNone(ModelDef):
            default_hf_config = valid_hf_cfg
            geometry = FromHF(
                hidden="hidden_size",
                layers="num_hidden_layers",
                eps="rms_norm_eps",
            )
            schedule = Schedule(
                mixer=Every(n=2, last=attn, rest=gdn),
                ffn=moe,
                pre_norm=in_norm,
                post_norm=post_norm,
                overrides={1: {"post_norm": None}},
            )
            final_norm = final_norm_b


def test_model_registry_lookups_duplicates_and_profile_integration(
    isolated_model_registry,
):
    """Test `register_model`, `get_model`, `find_model`, `replace`, and profiles."""
    attn = GQA.bind("self_attn")
    gdn = GDN.bind("linear_attn")
    moe = MoE.bind("mlp")
    in_norm = Norm.bind("input_layernorm", zero_centered=True)
    post_norm = Norm.bind("post_attention_layernorm", zero_centered=True)
    final_norm_b = Norm.bind("model.norm", zero_centered=True)
    synth_prof = Profile(
        name="synth-default",
        model="synth_reg_test",
        numerics="exact",
        model_default=True,
    )

    @register_model(
        name="synth_reg_test",
        hf_architectures=("SynthForCausalLM", "SynthForConditionalGeneration"),
        hf_model_type=("synth_moe", "synth"),
    )
    class SynthRegModel(ModelDef):
        geometry = FromHF(
            hidden="hidden_size",
            layers="num_hidden_layers",
            eps="rms_norm_eps",
        )
        schedule = Schedule(
            mixer=Every(n=2, last=attn, rest=gdn),
            ffn=moe,
            pre_norm=in_norm,
            post_norm=post_norm,
        )
        final_norm = final_norm_b
        profiles = {"default": synth_prof}

    assert (
        register_model(
            name="synth_reg_test",
            hf_architectures=("SynthForCausalLM", "SynthForConditionalGeneration"),
            hf_model_type=("synth_moe", "synth"),
        )(SynthRegModel)
        is SynthRegModel
    )

    assert "synth_reg_test" in list_models()
    assert get_model("synth_reg_test") is SynthRegModel
    assert get_model("SynthForCausalLM") is SynthRegModel
    assert get_model("synth_moe") is SynthRegModel
    assert (
        get_model({"architectures": ["SynthForConditionalGeneration"]}) is SynthRegModel
    )
    assert get_model({"text_config": {"model_type": "synth"}}) is SynthRegModel
    assert SynthRegModel.default_profile() is synth_prof
    assert SynthRegModel.get_profile("default") is synth_prof
    assert find_model("nonexistent_model") is None
    with pytest.raises(KeyError, match="Unknown megakernel model"):
        get_model("nonexistent_model")

    with pytest.raises(MegakernelConfigError, match="already registered"):

        @register_model(name="synth_reg_test")
        class _DuplicateModel(ModelDef):
            geometry = SynthRegModel.geometry._from_hf
            schedule = SynthRegModel.schedule
            final_norm = final_norm_b

    @register_model(
        name="synth_reg_test",
        hf_architectures=("SynthV2ForCausalLM",),
        hf_model_type="synth_v2",
        replace=True,
    )
    class SynthRegModelV2(ModelDef):
        geometry = SynthRegModel.geometry._from_hf
        schedule = SynthRegModel.schedule
        final_norm = final_norm_b

    assert get_model("synth_reg_test") is SynthRegModelV2
    assert get_model("SynthV2ForCausalLM") is SynthRegModelV2
    assert get_model("synth_v2") is SynthRegModelV2
    assert find_model("SynthForCausalLM") is None
    assert find_model("synth_moe") is None


def test_synthetic_model_def_every2_spec_reference_and_override_errors(
    isolated_model_registry,
):
    """Synthetic `ModelDef` (`Every(n=2)`) spec/pool derivation and `reference_step`."""
    synth_hf_cfg = {
        "model_type": "synth_hybrid",
        "architectures": ["SynthHybridForCausalLM"],
        "vocab_size": 64000,
        "hidden_size": 2048,
        "num_hidden_layers": 12,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500_000.0,
        "partial_rotary_factor": 0.25,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 8,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "num_experts": 256,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
    }

    @register_model(
        name="synth_hybrid",
        hf_architectures=("SynthHybridForCausalLM",),
        hf_model_type="synth_hybrid",
    )
    class SynthHybrid(ModelDef):
        default_hf_config = synth_hf_cfg
        geometry = FromHF(
            hidden="hidden_size",
            layers="num_hidden_layers",
            vocab="vocab_size",
            eps="rms_norm_eps",
            rope_theta="rope_theta",
            rope_partial=("partial_rotary_factor", 1.0),
        )
        attn = GQA.bind(
            prefix="self_attn",
            heads="num_attention_heads",
            kv_heads="num_key_value_heads",
            head_dim="head_dim",
            qk_norm=True,
            output_gate=True,
        )
        linear = GDN.bind(
            prefix="linear_attn",
            k_heads="linear_num_key_heads",
            v_heads="linear_num_value_heads",
            k_dim="linear_key_head_dim",
            v_dim="linear_value_head_dim",
            conv_kernel="linear_conv_kernel_dim",
        )
        moe = MoE.bind(
            prefix="mlp",
            experts="num_experts",
            top_k="num_experts_per_tok",
            inter="moe_intermediate_size",
            shared_inter="shared_expert_intermediate_size",
            shared_gate=True,
        )
        schedule = Schedule(
            mixer=Every(n=2, last=attn, rest=linear),
            ffn=moe,
            pre_norm=Norm.bind("attn_norm", zero_centered=True),
            post_norm=Norm.bind("ffn_norm", zero_centered=True),
        )
        embed = Embedding("model.embed_tokens")
        final_norm = Norm.bind("final_ln", zero_centered=True)
        lm_head = LMHead("lm_head", tied_to=None)

    assert SynthHybrid.default_profile() is DEFAULT_PROFILE
    assert ModelDef.geometry is None
    assert isinstance(SynthHybrid.geometry, model_def._BoundFromHF)
    raw_fhf = SynthHybrid.geometry._from_hf
    assert isinstance(raw_fhf, FromHF)
    assert not hasattr(FromHF, "__get__")

    class _NonModelDefOwner:
        geometry = raw_fhf

    assert _NonModelDefOwner.geometry is raw_fhf
    sub_named_base = type("ModelDef", (SynthHybrid,), {})
    bound_sub = sub_named_base.geometry
    assert isinstance(bound_sub, model_def._BoundFromHF)
    assert bound_sub._model_cls is sub_named_base
    assert bound_sub == raw_fhf and repr(bound_sub) == repr(raw_fhf)
    assert SynthHybrid.geometry.fields == raw_fhf.fields
    assert SynthHybrid.geometry.resolve(synth_hf_cfg) == raw_fhf.resolve(synth_hf_cfg)

    g_full = SynthHybrid.geometry()
    assert (g_full.L, g_full.att_every, g_full.H, g_full.NH, g_full.E, g_full.TOPK) == (
        12,
        2,
        2048,
        4,
        256,
        2,
    )
    assert (g_full.NGDN, g_full.NATT) == (6, 6)

    ex = ExecSpec(
        R=2,
        B=2,
        T=1,
        ctx=256,
        interpret=True,
        tiles=dataclasses.replace(TINY_TILES, bank=512 << 10, nbd=6),
    )
    g_tiny = SynthHybrid.shrink(R=ex.R)
    assert getattr(g_full.shrink(R=ex.R), "_model_def", None) is SynthHybrid
    assert (
        g_tiny.L,
        g_tiny.att_every,
        g_tiny.NH,
        g_tiny.KH,
        g_tiny.VH,
        g_tiny.TOPK,
        g_tiny.I,
        g_tiny.IS,
    ) == (4, 2, 4, 4, 8, 2, 512, 512)
    g_tiny.check(ex)
    assert not hasattr(geometry.ModelGeometry, "to_model_spec")
    assert not hasattr(g_tiny, "to_model_spec")
    assert_specs_equal(
        SynthHybrid.to_model_spec(g_tiny), SynthHybrid.to_model_spec(g_tiny, R=8)
    )

    g_unbound = dataclasses.replace(g_tiny)
    assert getattr(g_unbound, "_model_def", None) is None
    ms = SynthHybrid.to_model_spec(g_unbound, R=ex.R)
    assert getattr(g_unbound, "_model_def", None) is None
    assert ms.name == "synth_hybrid"
    mixer_slot, ffn_slot = ms.layer_type.slots
    assert isinstance(mixer_slot, SwitchSlot)
    assert mixer_slot.branch_counts == (1, 1) and mixer_slot.period == 2
    assert isinstance(ffn_slot, MoEModule)

    play = SynthHybrid.pool_layout(g_tiny, R=ex.R)
    assert play.num_pools == 2 and play.recurrent_slots_per_pool == 1

    # Use a compact geometry with the same `Every(n=2)` schedule for the numeric
    # reference checks so MoE weights stay a few MB instead of multi-GB.
    synth_num_hf_cfg = {
        **synth_hf_cfg,
        "hidden_size": 128,
        "num_hidden_layers": 4,
        "head_dim": 128,
        "num_experts": 128,
        "moe_intermediate_size": 256,
        "shared_expert_intermediate_size": 256,
    }
    g_num = SynthHybrid.geometry(synth_num_hf_cfg)
    g_num.check(ex)
    ms_num = SynthHybrid.to_model_spec(g_num, R=ex.R)

    pos = jnp.array([4, 8], dtype=I32)
    nh = g_num.NH // ex.R
    nai = (2 * nh + 2) * g_num.HD
    lay_gdn = GDNModule.lin_in_layout(g_num, ex)
    vh, qkv, n_lin = lay_gdn.vh, lay_gdn.QKV, lay_gdn.NLI
    ew = g_num.EW(ex.R)
    ir = g_num.I // ex.R if g_num.moe_tp else g_num.I
    isr = g_num.IS // ex.R
    w_specs: dict[str, tuple[tuple[int, ...], Any, float]] = {
        "attn_norm": ((g_num.L, g_num.H), F32, 0.0),
        "ffn_norm": ((g_num.L, g_num.H), F32, 0.0),
        "final_ln": ((g_num.H,), F32, 0.0),
        "att_in": ((ex.R, g_num.NATT, g_num.H, nai), BF16, 0.0),
        "att_out": ((ex.R, g_num.NATT, nh * g_num.HD, g_num.H), BF16, 0.0),
        "in_s": ((ex.R, g_num.NATT, nai), F32, 1.0),
        "out_s": ((ex.R, g_num.NATT, g_num.H), F32, 1.0),
        "qn": ((ex.R, g_num.NATT, g_num.HD), F32, 0.0),
        "kn": ((ex.R, g_num.NATT, g_num.HD), F32, 0.0),
        "lin_in": ((ex.R, g_num.NGDN, g_num.H, n_lin), BF16, 0.0),
        "lin_out": ((ex.R, g_num.NGDN, vh * g_num.VD, g_num.H), BF16, 0.0),
        "lin_in_s": ((ex.R, g_num.NGDN, n_lin), F32, 1.0),
        "lin_out_s": ((ex.R, g_num.NGDN, g_num.H), F32, 1.0),
        "conv": ((ex.R, g_num.NGDN, 4 * qkv), F32, 0.0),
        "alog": ((ex.R, g_num.NGDN, vh), F32, 0.0),
        "dtb": ((ex.R, g_num.NGDN, vh), F32, 0.0),
        "gnorm": ((ex.R, g_num.NGDN, g_num.VD), F32, 1.0),
        "router": ((ex.R, g_num.L, g_num.H, g_num.E), BF16, 0.0),
        "sh_gate": ((ex.R, g_num.L, g_num.H), F32, 0.0),
        "sh13": ((ex.R, g_num.L, g_num.H, 2 * isr), BF16, 0.0),
        "sh13_s": ((ex.R, g_num.L, 2 * isr), F32, 1.0),
        "sh2": ((ex.R, g_num.L, isr, g_num.H), BF16, 0.0),
        "sh2_s": ((ex.R, g_num.L, g_num.H), F32, 1.0),
        "e13": ((ex.R, g_num.L, ew, g_num.H, 2 * ir), BF16, 0.0),
        "e13_s": ((ex.R, g_num.L, ew, 2 * ir), F32, 1.0),
        "e2": ((ex.R, g_num.L, ew, ir, g_num.H), BF16, 0.0),
        "e2_s": ((ex.R, g_num.L, ew, g_num.H), F32, 1.0),
    }
    st_init: dict[str, Any] = {
        **GQAModule(geometry=g_num).init_logical_states(
            jax.random.PRNGKey(0), g_num, ex, g_num.NATT
        ),
        **GDNModule(geometry=g_num).init_logical_states(
            jax.random.PRNGKey(1), g_num, ex, g_num.NGDN
        ),
    }
    st_specs = {k: (v.shape, v.dtype) for k, v in st_init.items()}
    del st_init
    keys = jax.random.split(jax.random.PRNGKey(17), len(w_specs) + len(st_specs) + 1)
    hid_l = jax.random.normal(keys[0], (ex.B, g_num.H), dtype=BF16) * jnp.asarray(
        0.2, dtype=BF16
    )

    def _rand_weight(key: Any, shape: tuple[int, ...], dt: Any, base: float) -> Any:
        val = jax.random.normal(key, shape, dtype=dt) * jnp.asarray(0.05, dtype=dt)
        return val + jnp.asarray(base, dtype=dt) if base else val

    w_rand: dict[str, Any] = {
        k: _rand_weight(keys[1 + i], shape, dt, base)
        for i, (k, (shape, dt, base)) in enumerate(w_specs.items())
    }
    st_rand: dict[str, Any] = {
        k: jax.random.normal(keys[1 + len(w_specs) + i], shape, dtype=dt)
        * jnp.asarray(0.05, dtype=dt)
        for i, (k, (shape, dt)) in enumerate(st_specs.items())
    }
    w_spec = {
        **w_rand,
        "in_norm": w_rand["attn_norm"],
        "post_norm": w_rand["ffn_norm"],
        "final_norm": w_rand["final_ln"],
    }
    ref_out, ref_st = SynthHybrid.reference_step(g_num, ex, pos, hid_l, w_rand, st_rand)
    spec_out, spec_st = reference.spec_reference_step(
        ms_num, g_num, ex, pos, hid_l, w_spec, st_rand
    )
    assert ref_out.shape == (ex.B, g_num.H) and bool(jnp.all(jnp.isfinite(ref_out)))
    assert not bool(jnp.allclose(ref_out, 0.0))
    assert not bool(jnp.allclose(ref_out, hid_l))
    assert bool(jnp.array_equal(ref_out, spec_out))
    assert set(ref_st) == {"kc", "vc", "conv", "rec"} == set(spec_st)
    for k in spec_st:
        assert bool(jnp.array_equal(ref_st[k], spec_st[k])), k

    # Rank-replicated `(R, L, H)` layer norms and `(R, 1, H)` final norms match.
    w_rank_norms = {
        **w_rand,
        "attn_norm": jnp.broadcast_to(
            w_rand["attn_norm"][None], (ex.R, g_num.L, g_num.H)
        ),
        "ffn_norm": jnp.broadcast_to(
            w_rand["ffn_norm"][None], (ex.R, g_num.L, g_num.H)
        ),
        "final_ln": jnp.broadcast_to(
            w_rand["final_ln"][None, None], (ex.R, 1, g_num.H)
        ),
    }
    rank_out, rank_st = SynthHybrid.reference_step(
        g_num, ex, pos, hid_l, w_rank_norms, st_rand
    )
    assert bool(jnp.array_equal(rank_out, ref_out))
    for k in ref_st:
        assert bool(jnp.array_equal(rank_st[k], ref_st[k])), k

    dense_mlp = _DenseMLPModule.bind(
        prefix="mlp",
        shared_inter="shared_expert_intermediate_size",
        shared_gate=True,
    )
    alt_linear = GDN.bind(
        prefix="alt_linear_attn",
        k_heads="linear_num_key_heads",
        v_heads="linear_num_value_heads",
        k_dim="linear_key_head_dim",
        v_dim="linear_value_head_dim",
        conv_kernel="linear_conv_kernel_dim",
    )

    @register_model(name="synth_dense_ov")
    class SynthDenseOverride(SynthHybrid):
        schedule = Schedule(
            mixer=Every(n=2, last=SynthHybrid.attn, rest=SynthHybrid.linear),
            ffn=SynthHybrid.moe,
            pre_norm=Norm.bind("input_layernorm", zero_centered=True),
            post_norm=Norm.bind("post_attention_layernorm", zero_centered=True),
            overrides={0: {"ffn": dense_mlp}},
        )

    with pytest.raises(
        MegakernelConfigError, match=r"layer 0.*slot 'ffn'.*_DenseMLPModule"
    ):
        SynthDenseOverride.to_model_spec(g_tiny, R=ex.R)

    @register_model(name="synth_mixer_ov")
    class SynthMixerOverride(SynthHybrid):
        schedule = Schedule(
            mixer=Every(n=2, last=SynthHybrid.attn, rest=SynthHybrid.linear),
            ffn=SynthHybrid.moe,
            pre_norm=Norm.bind("input_layernorm", zero_centered=True),
            post_norm=Norm.bind("post_attention_layernorm", zero_centered=True),
            overrides={0: {"mixer": alt_linear}},
        )

    with pytest.raises(
        MegakernelConfigError, match=r"layer 0.*slot 'mixer'.*alt_linear_attn"
    ) as exc_info:
        SynthMixerOverride.to_model_spec(g_tiny, R=ex.R)
    assert "ModuleBinding(" not in str(exc_info.value)
    assert "FrozenDict(" not in str(exc_info.value)

    eplb_moe = MoE.bind(
        prefix="mlp",
        experts="num_experts",
        top_k="num_experts_per_tok",
        inter="moe_intermediate_size",
        shared_inter="shared_expert_intermediate_size",
        shared_gate=True,
        e_slots=32,
    )

    class _UnregisteredSynthOptOverride(SynthHybrid):
        schedule = Schedule(
            mixer=Every(n=2, last=SynthHybrid.attn, rest=SynthHybrid.linear),
            ffn=SynthHybrid.moe,
            pre_norm=Norm.bind("input_layernorm", zero_centered=True),
            post_norm=Norm.bind("post_attention_layernorm", zero_centered=True),
            overrides={1: {"ffn": eplb_moe}},
        )

    with pytest.raises(
        MegakernelConfigError,
        match=(
            r"_UnregisteredSynthOptOverride'.*layer 1"
            r".*e_slots=32 \(expected None\)"
        ),
    ) as opt_exc:
        _UnregisteredSynthOptOverride.to_model_spec(g_tiny, R=ex.R)
    assert "ModuleBinding(" not in str(opt_exc.value)
    assert "FrozenDict(" not in str(opt_exc.value)

    class _UnregisteredSynthMissingFinalNorm(SynthHybrid):
        final_norm = None

    for fn_call in (
        lambda: _UnregisteredSynthMissingFinalNorm.derive_geometry(synth_hf_cfg),
        lambda: _UnregisteredSynthMissingFinalNorm.to_model_spec(g_tiny, R=ex.R),
        lambda: _UnregisteredSynthMissingFinalNorm.reference_step(
            g_tiny, ex, pos, hid_l, {}, {}
        ),
    ):
        with pytest.raises(
            MegakernelConfigError,
            match=r"_UnregisteredSynthMissingFinalNorm.*final_norm is None",
        ) as fn_exc:
            fn_call()
        assert "layer " not in str(fn_exc.value)


def test_model_def_random_reference_step_matches_independent_loop_and_norm_renames(
    isolated_model_registry,
):
    """`reference_step` with random non-zero weights matches an independent loop
    across `T=1`, `T=2` verify, `pool_io=True`, and `Norm.bind(..., rename=...)`."""
    hf_cfg = {
        "hidden_size": 256,
        "num_hidden_layers": 4,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500_000.0,
        "partial_rotary_factor": 0.25,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "num_experts": 128,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 256,
        "shared_expert_intermediate_size": 256,
    }

    @register_model(name="synth_rand_ref")
    class SynthRandRef(ModelDef):
        default_hf_config = hf_cfg
        geometry = FromHF(
            hidden="hidden_size",
            layers="num_hidden_layers",
            eps="rms_norm_eps",
            rope_theta="rope_theta",
            rope_partial=("partial_rotary_factor", 1.0),
        )
        attn = GQA.bind(
            prefix="self_attn",
            heads="num_attention_heads",
            kv_heads="num_key_value_heads",
            head_dim="head_dim",
            qk_norm=True,
            output_gate=True,
        )
        linear = GDN.bind(
            prefix="linear_attn",
            k_heads="linear_num_key_heads",
            v_heads="linear_num_value_heads",
            k_dim="linear_key_head_dim",
            v_dim="linear_value_head_dim",
            conv_kernel="linear_conv_kernel_dim",
        )
        moe = MoE.bind(
            prefix="mlp",
            experts="num_experts",
            top_k="num_experts_per_tok",
            inter="moe_intermediate_size",
            shared_inter="shared_expert_intermediate_size",
            shared_gate=True,
        )
        schedule = Schedule(
            mixer=Every(n=2, last=attn, rest=linear),
            ffn=moe,
            pre_norm=Norm.bind(
                "input_layernorm",
                zero_centered=True,
                rename={"in_norm": "renamed_pre_ln"},
            ),
            post_norm=Norm.bind(
                "post_attention_layernorm",
                zero_centered=True,
                rename={"post_norm": "renamed_post_ln"},
            ),
        )
        final_norm = Norm.bind(
            "model.norm",
            zero_centered=True,
            rename={"final_norm": "renamed_final_ln"},
        )

    g = SynthRandRef.derive_geometry(hf_cfg)
    ms = SynthRandRef.to_model_spec(g, R=2)

    for t_val, pool_io in ((1, False), (2, True)):
        ex = ExecSpec(R=2, B=2 * t_val, T=t_val, ctx=128, interpret=True)
        pos, hid, w_spec, st_in = random_spec_inputs(
            jax.random.PRNGKey(30 + t_val), ms, ex
        )
        spec_out, spec_st = reference.spec_reference_step(
            ms, g, ex, pos, hid, w_spec, st_in, paged_kv=pool_io, pool_io=pool_io
        )
        # Move norm weights under their renamed keys and poison default keys so
        # dropping `rename` in `composed_reference_step` would produce wrong values.
        w_renamed = dict(w_spec)
        w_renamed["renamed_pre_ln"] = w_renamed.pop("in_norm")
        w_renamed["renamed_post_ln"] = w_renamed.pop("post_norm")
        w_renamed["renamed_final_ln"] = w_renamed.pop("final_norm")
        w_renamed["in_norm"] = jnp.full_like(w_renamed["renamed_pre_ln"], 99.0)
        w_renamed["post_norm"] = jnp.full_like(w_renamed["renamed_post_ln"], -77.0)
        w_renamed["final_norm"] = jnp.full_like(w_renamed["renamed_final_ln"], 55.0)

        got_out, got_st = SynthRandRef.reference_step(
            g, ex, pos, hid, w_renamed, st_in, paged_kv=pool_io, pool_io=pool_io
        )
        assert not jnp.allclose(got_out, 0.0)
        np.testing.assert_array_equal(np.asarray(got_out), np.asarray(spec_out))
        assert set(got_st) == set(spec_st)
        for k in spec_st:
            np.testing.assert_array_equal(np.asarray(got_st[k]), np.asarray(spec_st[k]))

        # Manual per-layer loop calling module `.reference()` directly (note:
        # `prepare_reference_step_state` and `finalize_reference_step_state`
        # are shared with `composed_reference_step`, so this checks per-layer
        # norm/module dispatch and residual rounding).
        gqa_ref = GQAModule(geometry=g, qk_norm=True, output_gate=True)
        gdn_ref = GDNModule(geometry=g)
        moe_ref = MoEModule(geometry=g, shared_gate=True)
        step_st, c_in, r_in, ngdn, vh, kd, vd = reference.prepare_reference_step_state(
            st_in, g, ex, pool_io=pool_io, include_gdn_defaults=True
        )
        res = hid[: ex.B].astype(F32)
        for lyr in range(g.L):
            x_m = rmsnorm(
                res, w_renamed["renamed_pre_ln"][lyr], g.eps, zero_centered=True
            )
            if (lyr + 1) % g.att_every == 0:
                m_d, step_st = gqa_ref.reference(
                    w_spec,
                    x_m,
                    step_st,
                    g=g,
                    ex=ex,
                    pos=pos,
                    att_idx=lyr // g.att_every,
                    layer_idx=lyr,
                    paged_kv=pool_io,
                )
            else:
                m_d, step_st = gdn_ref.reference(
                    w_spec,
                    x_m,
                    step_st,
                    g=g,
                    ex=ex,
                    gdn_idx=lyr - lyr // g.att_every,
                    layer_idx=lyr,
                    multi_layer=True,
                )
            res = round_bf16(res + m_d)
            x_f = rmsnorm(
                res, w_renamed["renamed_post_ln"][lyr], g.eps, zero_centered=True
            )
            f_d, step_st = moe_ref.reference(
                w_spec, x_f, step_st, g=g, ex=ex, layer_idx=lyr
            )
            res = round_bf16(res + f_d)
        manual_out = rmsnorm(
            res, w_renamed["renamed_final_ln"], g.eps, zero_centered=True
        ).astype(BF16)
        manual_st = reference.finalize_reference_step_state(
            step_st, c_in, r_in, ngdn, vh, kd, vd, ex, pool_io=pool_io
        )
        np.testing.assert_array_equal(np.asarray(got_out), np.asarray(manual_out))
        for k in manual_st:
            np.testing.assert_array_equal(
                np.asarray(got_st[k]), np.asarray(manual_st[k])
            )


def test_derive_regressions_sigmoid_moe_overrides_shrink_rope_and_experts(
    isolated_model_registry,
):
    """Cover sigmoid gate, MoE overrides, `text_config` shrink, RoPE, and `experts`."""
    base_cfg = {
        "vocab_size": 64000,
        "hidden_size": 1024,
        "num_hidden_layers": 8,
        "rms_norm_eps": 1e-6,
        "rope_theta": 500_000.0,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "k_heads": 8,
        "v_heads": 16,
        "k_dim": 128,
        "v_dim": 128,
        "conv_kernel": 4,
        "num_experts": 128,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "gdn_gate_act": "sigmoid",
        "layer_types": (["linear_attention", "full_attention"] * 4),
    }

    attn = GQA.bind("self_attn")
    gdn_hf_gate = GDN.bind("linear_attn")
    moe_def = MoE.bind("mlp", experts=("num_experts", 128))
    in_norm = Norm.bind("input_layernorm", zero_centered=True)
    post_norm = Norm.bind("post_attention_layernorm", zero_centered=True)
    final_norm_b = Norm.bind("model.norm", zero_centered=True)

    # 1) HF-config `sigmoid` gate without `opts["gate"]` works in `to_model_spec`.
    @register_model(name="sigmoid_hf_model")
    class SigmoidHFModel(ModelDef):
        default_hf_config = base_cfg
        geometry = FromHF(
            hidden="hidden_size",
            layers="num_hidden_layers",
            vocab="vocab_size",
            eps="rms_norm_eps",
            gdn_gate="gdn_gate_act",
        )
        schedule = Schedule(
            mixer=FromHFLayerTypes(
                "layer_types", {"full_attention": attn, "linear_attention": gdn_hf_gate}
            ),
            ffn=moe_def,
            pre_norm=in_norm,
            post_norm=post_norm,
        )
        final_norm = final_norm_b

    spec_sig = SigmoidHFModel.to_model_spec(base_cfg, moe_tp=False, e_slots=24, R=8)
    gdn_branch = next(m for m in spec_sig.all_modules() if isinstance(m, GDNModule))
    moe_slot = next(m for m in spec_sig.all_modules() if isinstance(m, MoEModule))
    assert gdn_branch.gate == "sigmoid"
    # 2) MoE module in ModelSpec matches geometry moe_tp / e_slots overrides.
    assert spec_sig.config.moe_tp is False and spec_sig.config.e_slots == 24
    assert moe_slot.moe_tp is False and moe_slot.e_slots == 24
    assert moe_slot.hf_params()  # works without passing g explicitly

    # Explicit MoE.bind(moe_tp=True) fails closed in to_model_spec when moe_tp=False.
    class _PinnedTPModel(SigmoidHFModel):
        schedule = Schedule(
            mixer=Every(n=2, last=attn, rest=gdn_hf_gate),
            ffn=MoE.bind("mlp", moe_tp=True),
            pre_norm=in_norm,
            post_norm=post_norm,
        )

    with pytest.raises(MegakernelConfigError, match="moe_tp"):
        _PinnedTPModel.to_model_spec(base_cfg, moe_tp=False, R=8)

    # An already-built `MoEModule` is rebuilt against a differing derived
    # geometry, keeping its `prefix`, `weight_dtypes`, and explicit
    # `moe_tp` / `e_slots` (an unchanged geometry returns the same module).
    g_tp = SigmoidHFModel.derive_geometry(base_cfg)
    g_ep = SigmoidHFModel.derive_geometry(base_cfg, moe_tp=False, e_slots=24)
    assert g_ep != g_tp
    dtypes = {"e13": "bf16", "e2": "bf16"}
    built = MoEModule(geometry=g_tp, prefix="block_sparse_moe", weight_dtypes=dtypes)
    assert derive.instantiate_spec_module(built, g=g_tp) is built
    rebuilt = derive.instantiate_spec_module(built, g=g_ep)
    assert type(rebuilt) is MoEModule and rebuilt is not built
    assert rebuilt.geometry is g_ep and rebuilt.prefix == "block_sparse_moe"
    for k, v in dtypes.items():
        assert rebuilt.options["weight_dtypes"][k] == v
    assert rebuilt.moe_tp is False and rebuilt.e_slots == 24
    pinned = MoEModule(prefix="block_sparse_moe", moe_tp=False, e_slots=24)
    re_pinned = derive.instantiate_spec_module(pinned, g=g_ep)
    assert re_pinned.prefix == "block_sparse_moe"
    assert re_pinned._explicit_moe_tp is False and re_pinned._explicit_e_slots == 24

    # 3) Layer-0 overrides do not hijack canonical geometry / hf_config_for_geometry.
    ov_attn = GQA.bind("self_attn", heads=32, kv_heads=8, head_dim=256)
    ov_moe = MoE.bind("mlp", experts=256, top_k=4, inter=2048, shared_inter=2048)

    class _Layer0OverriddenModel(SigmoidHFModel):
        schedule = Schedule(
            mixer=Every(n=2, last=attn, rest=gdn_hf_gate),
            ffn=moe_def,
            pre_norm=in_norm,
            post_norm=post_norm,
            overrides={0: {"ffn": ov_moe}, 1: {"mixer": ov_attn}},
        )

    g_ov = _Layer0OverriddenModel.derive_geometry(base_cfg)
    assert (g_ov.NH, g_ov.NKV, g_ov.E, g_ov.TOPK, g_ov.I) == (8, 2, 128, 2, 512)

    # 4) hf_config_for_geometry + shrink_hf_config on Every & FromHFLayerTypes,
    #    including Mapping and non-Mapping (SimpleNamespace) text_config.
    for model_cls in (SigmoidHFModel, _PinnedTPModel):
        shrunk_d = model_cls.shrink_hf_config(
            {"model_type": "m", "text_config": dict(base_cfg)}, periods=1, R=8
        )
        g_exp = model_cls.shrink(base_cfg, periods=1, R=8)
        assert model_cls.derive_geometry(shrunk_d) == g_exp
        ns_cfg = SimpleNamespace(
            model_type="m", text_config=SimpleNamespace(**base_cfg)
        )
        shrunk_ns = model_cls.shrink_hf_config(ns_cfg, periods=1, R=8)
        assert isinstance(shrunk_ns["text_config"], dict)
        assert model_cls.derive_geometry(shrunk_ns) == g_exp
        capped = derive.hf_config_for_geometry(model_cls, g_exp, ns_cfg, max_vocab=1024)
        assert capped["vocab_size"] == 1024
        assert capped["text_config"]["vocab_size"] == 1024

    # 5) Scaled RoPE inside `text_config` fails even with default top-level RoPE.
    nested_yarn = {
        **base_cfg,
        "rope_parameters": {"rope_type": "default", "rope_theta": 500_000.0},
        "text_config": {**base_cfg, "rope_parameters": {"rope_type": "yarn"}},
    }
    with pytest.raises(MegakernelConfigError, match="yarn"):
        SigmoidHFModel.derive_geometry(nested_yarn)

    # 6) Tuple default on `experts`, alias lookup, and bool rejection.
    cfg_no_exp = {k: v for k, v in base_cfg.items() if k != "num_experts"}
    assert SigmoidHFModel.derive_geometry(cfg_no_exp).E == 128

    class _AliasMoEModel(SigmoidHFModel):
        schedule = Schedule(
            mixer=Every(n=2, last=attn, rest=gdn_hf_gate),
            ffn=MoE.bind("mlp"),
            pre_norm=in_norm,
            post_norm=post_norm,
        )

    assert _AliasMoEModel.derive_geometry({**cfg_no_exp, "E": 96}).E == 96
    assert _AliasMoEModel.derive_geometry({**cfg_no_exp, "experts": 64}).E == 64
    with pytest.raises(MegakernelConfigError, match="supports MoE checkpoints only"):
        _AliasMoEModel.derive_geometry({**cfg_no_exp, "num_experts": True})

    # Bare string `hf_architectures` fails; class-body `name` keeps `layer_type_name`.
    with pytest.raises(MegakernelConfigError, match="hf_architectures"):
        register_model(name="bad_str_arch", hf_architectures="NotATuple")(  # type: ignore[arg-type]
            SigmoidHFModel
        )

    class _NamedInBodyModel(SigmoidHFModel):
        name = "named_in_body"

    assert (
        _NamedInBodyModel.to_model_spec(base_cfg, R=8).layer_type.name
        == "namedinbody_layer"
    )


def test_derive_and_registry_edge_cases(isolated_model_registry):
    """Cover gate mismatch, pool_layout forwarding, merge order, schedule, registry."""
    base_cfg: dict[str, Any] = {
        "hidden_size": 1024,
        "num_hidden_layers": 4,
        "rms_norm_eps": 1e-6,
        "rope_theta": 500_000.0,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "k_heads": 8,
        "v_heads": 16,
        "k_dim": 128,
        "v_dim": 128,
        "conv_kernel": 4,
        "num_experts": 128,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
    }
    attn = GQA.bind("self_attn")
    alt_attn = GQA.bind("alt_attn")
    gdn = GDN.bind("linear_attn")
    gdn_sig = GDN.bind("linear_attn", gate="sigmoid")
    moe = MoE.bind("mlp")
    in_norm = Norm.bind("input_layernorm", zero_centered=True)
    post_norm = Norm.bind("post_attention_layernorm", zero_centered=True)
    final_norm_b = Norm.bind("model.norm", zero_centered=True)
    base_geom = FromHF(
        hidden="hidden_size",
        layers="num_hidden_layers",
        eps="rms_norm_eps",
        gdn_gate=("custom_gate", "silu"),
        rope_partial=("custom_rot", 1.0),
    )

    class _PinnedGateModel(ModelDef):
        geometry = base_geom
        schedule = Schedule(
            mixer=Every(n=2, last=attn, rest=gdn_sig),
            ffn=moe,
            pre_norm=in_norm,
            post_norm=post_norm,
        )
        final_norm = final_norm_b

    g_sig = _PinnedGateModel.derive_geometry(base_cfg)
    assert g_sig.gdn_gate == "sigmoid"
    with pytest.raises(MegakernelConfigError, match="gdn_gate"):
        _PinnedGateModel.to_model_spec(dataclasses.replace(g_sig, gdn_gate="silu"), R=8)
    play = _PinnedGateModel.pool_layout(g_sig, R=8)
    gdn_inst = derive.instantiate_spec_module(gdn, pool_layout=play, g=g_sig)
    assert isinstance(gdn_inst, GDNModule) and gdn_inst.pool_layout is play
    # The default silu gate forwards the pool layout too.
    g_silu = dataclasses.replace(g_sig, gdn_gate="silu")
    gdn_silu = derive.instantiate_spec_module(gdn, pool_layout=play, g=g_silu)
    assert isinstance(gdn_silu, GDNModule) and gdn_silu.pool_layout is play

    # Top-level keys beat text_config; a top-level None does not hide a
    # text_config value; custom FromHF gdn_gate wins over default gdn_gate;
    # invalid rope_partial fails.
    class _CustomKeysModel(ModelDef):
        geometry = base_geom
        schedule = Schedule(
            mixer=Every(n=2, last=attn, rest=gdn),
            ffn=moe,
            pre_norm=in_norm,
            post_norm=post_norm,
        )
        final_norm = final_norm_b

    merged_in = {
        **base_cfg,
        "hidden_size": 2048,
        "gdn_gate": "silu",
        "custom_gate": "sigmoid",
        "text_config": {**base_cfg, "hidden_size": 1024, "num_attention_heads": None},
    }
    g_merged = _CustomKeysModel.derive_geometry(merged_in)
    assert (g_merged.H, g_merged.HD, g_merged.NH, g_merged.gdn_gate) == (
        2048,
        256,
        8,
        "sigmoid",
    )
    # A top-level None doesn't hide a text_config value in the merged config
    # that `hf_config_for_geometry` returns.
    none_top = {
        **base_cfg,
        "vocab_size": None,
        "text_config": {**base_cfg, "vocab_size": 64000},
    }
    g_none = _CustomKeysModel.derive_geometry(none_top)
    out_cfg = derive.hf_config_for_geometry(_CustomKeysModel, g_none, none_top)
    assert out_cfg["vocab_size"] == 64000
    with pytest.raises(MegakernelConfigError, match="ROT"):
        _CustomKeysModel.derive_geometry({**base_cfg, "custom_rot": 0.0})

    # to_model_spec keeps the real hf_config schedule for FromHFLayerTypes slots.
    class _MultiAttModel(ModelDef):
        geometry = base_geom
        schedule = Schedule(
            mixer=FromHFLayerTypes(
                "layer_types",
                {"lin": gdn, "att": attn, "att_alt": alt_attn},
            ),
            ffn=FromHFLayerTypes("ffn_types", {"moe": moe}),
            pre_norm=in_norm,
            post_norm=post_norm,
        )
        final_norm = final_norm_b

    hom_cfg = {
        **base_cfg,
        "layer_types": ["lin", "att", "lin", "att"],
        "ffn_types": ["moe"] * 4,
    }
    assert _MultiAttModel.to_model_spec(hom_cfg, R=8).config.L == 4
    assert _MultiAttModel.pool_layout(hom_cfg, R=8).num_pools == 2
    het_cfg = {**hom_cfg, "layer_types": ["lin", "att", "lin", "att_alt"]}
    with pytest.raises(MegakernelConfigError, match="layer 3.*alt_attn"):
        _MultiAttModel.to_model_spec(het_cfg, R=8)

    # Profile registration is order-independent and atomic; replace drops old name.
    p_def_plain = Profile(
        name="ord-def-plain",
        model="ord_model",
        numerics="exact",
        fused_pool_io=False,
        model_default=True,
    )
    p_exact_plain = Profile(
        name="ord-exact-plain",
        model="ord_model",
        numerics="exact",
        fused_pool_io=False,
    )
    p_def_fused = Profile(
        name="ord-def-fused",
        model="ord_model",
        numerics="exact",
        fused_pool_io=True,
        model_default=True,
    )

    @register_model(
        name="ord_model",
        hf_architectures=("OrdForCausalLM",),
        hf_model_type="ord_type",
    )
    class _OrdModel(_CustomKeysModel):
        profiles = {"default": p_def_fused}

    assert find_model({"model_type": "ord_model"}) is None
    with pytest.raises(MegakernelConfigError, match="already registered"):
        register_model(name="ord_model", hf_architectures=("OtherArch",))(_OrdModel)

    p_new = Profile(name="ord-partial", model="ord_model", numerics="approx")
    with pytest.raises(ValueError, match="numerics='exact'"):

        @register_model(
            name="ord_model",
            hf_architectures=("OrdV2Arch",),
            replace=True,
        )
        class _BrokenReplace(_CustomKeysModel):
            profiles = {"ok": p_new, "bad": p_exact_plain}

    assert get_model("ord_model") is _OrdModel
    assert get_model("OrdForCausalLM") is _OrdModel
    assert get_model("ord_type") is _OrdModel
    assert "ord-partial" not in profile._REGISTRY

    @register_model(name="ord_model", replace=True)
    class _OrdModelPlain(_CustomKeysModel):
        profiles = {"exact": p_exact_plain, "default": p_def_plain}

    assert get_model("ord_model") is _OrdModelPlain
    register_model(name="ord_orig")(_CustomKeysModel)
    register_model(name="ord_renamed", replace=True)(_CustomKeysModel)
    assert find_model("ord_orig") is None
    assert get_model("ord_renamed") is _CustomKeysModel
