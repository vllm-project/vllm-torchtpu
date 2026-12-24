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
"""The Nemotron-3-Nano model directory: registration, patch, model class, plans."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from vllm_torchtpu.models import nvidia_nemotron_3_nano_30b_a3b as package
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b import plans

_DIR = Path(package.__file__).parent


def test_register_points_nemotron_h_at_the_directory_model(monkeypatch):
    from vllm.model_executor.models import ModelRegistry

    from vllm_torchtpu import patch_registry

    monkeypatch.setattr(patch_registry, "PATCHES", patch_registry.PATCHES)
    registered = {}
    monkeypatch.setattr(
        ModelRegistry,
        "register_model",
        lambda arch, path: registered.__setitem__(arch, path),
    )
    package.register()

    assert registered == {
        "NemotronHForCausalLM": (
            "vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.model:"
            "NemotronHForCausalLM"
        )
    }


def test_register_adds_the_patch_once(monkeypatch):
    from vllm.model_executor.models import ModelRegistry

    from vllm_torchtpu import patch_registry

    monkeypatch.setattr(ModelRegistry, "register_model", lambda arch, path: None)
    monkeypatch.setattr(patch_registry, "PATCHES", patch_registry.PATCHES)
    package.register()
    package.register()

    entries = [p for p in patch_registry.PATCHES if p.target == package._PATCH_TARGET]
    assert len(entries) == 1
    assert entries[0].stages == ("platform_activation", "model_load")
    assert entries[0].model_config is True


def test_patch_installs_only_for_nemotron_h(monkeypatch):
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig

    from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as rpa
    from vllm_torchtpu.layers.adapter.quantization.unquantized import (
        VllmUnquantizedFusedMoEMethod as Method,
    )
    from vllm_torchtpu.layers.core import fused_moe_gmm
    from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b import patch
    from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.kernels import (
        ragged_gather_reduce_v2 as rgr_v2,
    )

    # Restore every patched object after the test.
    monkeypatch.setattr(FusedMoEConfig, "__post_init__", FusedMoEConfig.__post_init__)
    monkeypatch.setattr(FusedMoEConfig, "_tpu_non_gated_patch", False, raising=False)
    pwal = Method.process_weights_after_loading
    monkeypatch.setattr(Method, "process_weights_after_loading", pwal)
    gmm_wrapper = fused_moe_gmm.gmm_wrapper
    monkeypatch.setattr(fused_moe_gmm, "gmm_wrapper", gmm_wrapper)
    shared_v2 = fused_moe_gmm.ragged_gather_reduce_v2
    monkeypatch.setattr(fused_moe_gmm, "ragged_gather_reduce", shared_v2)
    block_sizes = rpa.get_default_block_sizes
    monkeypatch.setattr(rpa, "get_default_block_sizes", block_sizes)
    post_init = FusedMoEConfig.__post_init__

    other = SimpleNamespace(architecture="Qwen3MoeForCausalLM")
    assert patch.maybe_patch_nemotron_h(None) is False
    assert patch.maybe_patch_nemotron_h(other) is False
    assert FusedMoEConfig.__post_init__ is post_init
    assert Method.process_weights_after_loading is pwal
    assert fused_moe_gmm.gmm_wrapper is gmm_wrapper
    assert fused_moe_gmm.ragged_gather_reduce is shared_v2
    assert rpa.get_default_block_sizes is block_sizes

    nemotron = SimpleNamespace(architecture="NemotronHForCausalLM")
    assert patch.maybe_patch_nemotron_h(nemotron) is None
    patched = (
        FusedMoEConfig.__post_init__,
        Method.process_weights_after_loading,
        fused_moe_gmm.gmm_wrapper,
        rpa.get_default_block_sizes,
    )
    assert patch.maybe_patch_nemotron_h(nemotron) is None
    assert FusedMoEConfig.__post_init__ is not post_init
    assert Method.process_weights_after_loading.__wrapped__ is pwal
    assert fused_moe_gmm.gmm_wrapper.__wrapped__ is gmm_wrapper
    assert fused_moe_gmm.ragged_gather_reduce is rgr_v2.ragged_gather_reduce_v2
    assert rpa.get_default_block_sizes.__wrapped__ is block_sizes
    # A second call installs nothing more.
    assert patched == (
        FusedMoEConfig.__post_init__,
        Method.process_weights_after_loading,
        fused_moe_gmm.gmm_wrapper,
        rpa.get_default_block_sizes,
    )


def test_model_declares_the_float32_conv_state_of_the_tpu_mixer():
    from vllm.model_executor.models import nemotron_h

    from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.model import (
        NemotronHForCausalLM,
    )

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        cache_config=SimpleNamespace(
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="float32",
            use_replayssm=False,
        ),
    )
    upstream = nemotron_h.NemotronHForCausalLM.get_mamba_state_dtype_from_config(
        vllm_config
    )
    ours = NemotronHForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    assert upstream[0] == torch.bfloat16
    assert ours == (torch.float32, *upstream[1:])


def test_config_defaults_turn_on_vocab_parallel_sampling_unless_set():
    from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.config import (
        apply_defaults,
    )
    from vllm_torchtpu.runner import distributed_sampling

    default = SimpleNamespace(additional_config={})
    apply_defaults(default)
    user = SimpleNamespace(additional_config={"tpu_vocab_parallel_sampling": "off"})
    apply_defaults(user)

    assert (
        distributed_sampling.get_vocab_parallel_sampling_config(default)
        is distributed_sampling.VocabParallelSamplingConfig.ALL
    )
    assert (
        distributed_sampling.get_vocab_parallel_sampling_config(user)
        is distributed_sampling.VocabParallelSamplingConfig.OFF
    )


def test_every_plan_equals_its_snapshot():
    snapshots = {
        path.stem: json.loads(path.read_text())
        for path in (_DIR / "validation" / "plan_snapshots").glob("*.json")
    }

    assert set(snapshots) == set(plans.PLANS)
    for name, plan in plans.PLANS.items():
        assert snapshots[name] == {"plan": name, **plan}


def test_model_stores_rms_norm_weights_in_float32_for_the_tpu_provider(monkeypatch):
    from vllm.model_executor.layers.layernorm import RMSNorm

    from vllm_torchtpu.layers.adapter import ir_ops
    from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.model import (
        NemotronHForCausalLM,
    )

    def norm():  # an RMSNorm without the CustomOp dispatch setup
        module = RMSNorm.__new__(RMSNorm)
        torch.nn.Module.__init__(module)
        module.has_weight = True
        module.weight = torch.nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
        return module

    def model_with_norms():
        model = torch.nn.Module()
        model.norm = norm()
        model.norm_f = norm()
        return model

    model = model_with_norms()
    monkeypatch.setattr(ir_ops, "tpu_rms_norm_selected", lambda: True)
    NemotronHForCausalLM.process_weights_after_loading(model)
    assert {m.weight.dtype for m in (model.norm, model.norm_f)} == {torch.float32}

    # The native provider multiplies in the weight's dtype: leave it alone.
    model = model_with_norms()
    monkeypatch.setattr(ir_ops, "tpu_rms_norm_selected", lambda: False)
    NemotronHForCausalLM.process_weights_after_loading(model)
    assert {m.weight.dtype for m in (model.norm, model.norm_f)} == {torch.bfloat16}
