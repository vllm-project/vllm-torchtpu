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

"""models/qwen3_5's Qwen3.8-2.4T decode profile: ``additional_config
["model_plan"] = {"profile": "qwen3.8-2.4t-decode"}`` turns on the shared
features of `experimental/` and the TP4 all-reduce's model hooks for
Qwen3.8-2.4T only, its ``"off"`` list leaves named ones at their defaults, and
without a model plan the folder asks for nothing beyond the GDN kernel copy
(main's behaviour)."""

import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_torchtpu import model_features
from vllm_torchtpu.models import qwen3_5
from vllm_torchtpu.runner import model_adapters

_HF_CONFIGS = (
    Path(__file__).resolve().parents[2]
    / "megakernel"
    / "data"
    / "advisor"
    / "hf_configs"
)
MOE_ARCHITECTURES = ("Qwen3_5MoeForCausalLM", "Qwen3_5MoeForConditionalGeneration")
EXPERIMENTAL = "vllm_torchtpu.models.qwen3_5.experimental"
PROFILE = {"profile": qwen3_5.DECODE_PROFILE}


def _text_config(name: str) -> SimpleNamespace:
    """The text config of a checkpoint's config.json kept under tests/."""
    config = json.loads((_HF_CONFIGS / f"{name}.json").read_text())["config"]
    return SimpleNamespace(**config.get("text_config", config))


QWEN3_8_2_4T = _text_config("qwen3.8-2.4t")
QWEN3_5_397B = _text_config("qwen3.5-397b")


def _config(text_config, plan=None, *, tp=4, architecture=MOE_ARCHITECTURES[0]):
    additional = {} if plan is None else {qwen3_5.PLAN_KEY: plan}
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=[architecture],
            architecture=architecture,
            hf_text_config=text_config,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        additional_config=additional,
    )


def test_the_profile_key_is_qwen3_8_2_4t_checkpoint_config():
    assert {name: getattr(QWEN3_8_2_4T, name) for name in qwen3_5.QWEN3_8_2_4T} == (
        qwen3_5.QWEN3_8_2_4T
    )
    assert QWEN3_8_2_4T.architectures == ["Qwen3_5MoeForCausalLM"]


@pytest.mark.parametrize("architecture", MOE_ARCHITECTURES)
@pytest.mark.parametrize("tp", [1, 4, 8])
def test_the_profile_turns_on_every_folder_feature(architecture, tp):
    config = _config(QWEN3_8_2_4T, PROFILE, tp=tp, architecture=architecture)
    features = qwen3_5.shared_features(config)
    assert features == qwen3_5.DECODE_PROFILE_FEATURES
    assert set(features) == {
        "moe_exchange_module",
        "moe_gmm_module",
        "moe_router_topk_module",
        "gdn_kernel_module",
        "gdn_two_slot_ckpts",
        "batched_rpa_kernel_module",
        "batched_rpa_kv_page_runs",
    }
    assert qwen3_5.decode_profile(config) == {*features, qwen3_5.MODEL_ALL_REDUCE}
    modules = [v for v in features.values() if isinstance(v, str)]
    assert all(m.startswith(f"{EXPERIMENTAL}.") for m in modules)
    assert features["gdn_two_slot_ckpts"] is features["batched_rpa_kv_page_runs"]
    assert features["gdn_two_slot_ckpts"] is True


def test_the_profile_values_are_valid_shared_features():
    """Each name is a `SharedFeatures` field and each value has its type
    (`SharedFeatures.__post_init__`), and each differs from the default."""
    features = model_features.SharedFeatures(**qwen3_5.DECODE_PROFILE_FEATURES)
    default = model_features.SharedFeatures()
    for name in qwen3_5.DECODE_PROFILE_FEATURES:
        assert getattr(features, name) != getattr(default, name), name


@pytest.mark.parametrize(
    "module",
    sorted(v for v in qwen3_5.DECODE_PROFILE_FEATURES.values() if isinstance(v, str)),
)
def test_every_module_the_profile_names_exists(module):
    assert importlib.util.find_spec(module) is not None, module


@pytest.mark.parametrize(
    "off",
    [
        ["gdn_two_slot_ckpts"],
        ["moe_exchange_module", qwen3_5.MODEL_ALL_REDUCE],
        sorted(qwen3_5.DECODE_PROFILE_FEATURES),
        [qwen3_5.MODEL_ALL_REDUCE],
        [],
    ],
)
def test_the_off_list_leaves_named_features_at_their_defaults(off):
    config = _config(QWEN3_8_2_4T, {**PROFILE, "off": off})
    features = qwen3_5.shared_features(config)
    assert set(features) == set(qwen3_5.DECODE_PROFILE_FEATURES) - set(off)
    assert (qwen3_5.MODEL_ALL_REDUCE in qwen3_5.decode_profile(config)) == (
        qwen3_5.MODEL_ALL_REDUCE not in off
    )


@pytest.mark.parametrize(
    ("plan", "match"),
    [
        ("qwen3.8-2.4t-decode", "must look like"),
        ({**PROFILE, "variants": {}}, "must look like"),
        ({"off": []}, "Unknown Qwen3.5 MoE profile None"),
        ({"profile": "qwen3.8-2.4t"}, "Unknown Qwen3.5 MoE profile"),
        ({**PROFILE, "off": "gdn_two_slot_ckpts"}, "must be a list"),
        ({**PROFILE, "off": ["gdn_window_tile"]}, "unknown feature"),
        ({**PROFILE, "off": [3]}, "unknown feature"),
        # The TP4 all-reduce is no shared feature.
        ({**PROFILE, "off": ["model_all_reduce_module"]}, "unknown feature"),
        ({**PROFILE, "off": ["gdn_kernel_module"]}, "leaves gdn_two_slot_ckpts on"),
        (
            {**PROFILE, "off": ["batched_rpa_kernel_module"]},
            "leaves batched_rpa_kv_page_runs on",
        ),
    ],
)
def test_a_malformed_model_plan_is_refused(plan, match):
    with pytest.raises(ValueError, match=match):
        qwen3_5.shared_features(_config(QWEN3_8_2_4T, plan))


@pytest.mark.parametrize(
    "text_config",
    [
        QWEN3_5_397B,
        # One field off: a Qwen3.8-2.4T geometry with fewer layers.
        SimpleNamespace(**{**vars(QWEN3_8_2_4T), "num_hidden_layers": 23}),
        SimpleNamespace(),
    ],
    ids=["397b", "qwen3.8-23-layers", "no-fields"],
)
def test_the_profile_on_another_checkpoint_is_refused(text_config):
    with pytest.raises(ValueError, match="serves only Qwen3.8-2.4T"):
        qwen3_5.shared_features(_config(text_config, PROFILE, tp=8))


def test_without_a_model_plan_the_folder_keeps_main_behaviour():
    assert qwen3_5.shared_features(_config(QWEN3_8_2_4T)) == {}
    assert qwen3_5.shared_features(_config(QWEN3_5_397B, tp=8)) == {
        "gdn_kernel_module": qwen3_5.GDN_KERNEL_COPY
    }
    assert qwen3_5.decode_profile_features(SimpleNamespace()) == {}
    assert qwen3_5.decode_profile(SimpleNamespace()) == frozenset()


def test_another_architecture_with_the_profile_asks_for_nothing():
    """Another directory owns the model plan of its own architectures."""
    config = _config(QWEN3_8_2_4T, PROFILE, architecture="Qwen4ExpForCausalLM")
    assert qwen3_5.shared_features(config) == {}


def test_the_profile_gdn_kernel_wins_over_a_copy_entry(monkeypatch):
    key = tuple(getattr(QWEN3_8_2_4T, name) for name in qwen3_5._GATE_FIELDS)
    monkeypatch.setitem(qwen3_5.GDN_KERNEL_COPY_CONFIGS, key, frozenset({4}))
    assert qwen3_5.shared_features(_config(QWEN3_8_2_4T))["gdn_kernel_module"] == (
        qwen3_5.GDN_KERNEL_COPY
    )
    features = qwen3_5.shared_features(_config(QWEN3_8_2_4T, PROFILE))
    assert features["gdn_kernel_module"] == f"{EXPERIMENTAL}.kernels.gdn.wrapper"


@pytest.mark.parametrize("copy_on", [True, False])
def test_the_gdn_decode_paths_reach_the_copy_as_kernel_options(copy_on):
    """The ``gdn_*`` paths that ``tpu_decode_fast_paths`` turns on become the
    GDN copy's kernel options; with the copy off, the folder asks for none."""
    off = [] if copy_on else ["gdn_kernel_module", "gdn_two_slot_ckpts"]
    config = _config(QWEN3_8_2_4T, {**PROFILE, "off": off})
    config.additional_config["tpu_decode_fast_paths"] = {
        "enabled": True,
        "off": ["gdn_packed"],
    }
    features = qwen3_5.shared_features(config)
    options = {
        name: features[name]
        for name in ("gdn_kernel_options", "gdn_pooled_kernel_options")
        if name in features
    }
    expected = {
        "gdn_kernel_options": (("window_tile", True),),
        "gdn_pooled_kernel_options": (("paired_heads", True), ("single_launch", True)),
    }
    assert options == (expected if copy_on else {})


def test_the_process_features_follow_the_profile():
    """Through the real `model_features.configure` and the listed model
    directories (the conftest fixture resets the features after the test);
    every profile feature changes a graph, so all enter the compile key."""
    model_features.reset()
    model_features.configure(_config(QWEN3_8_2_4T, PROFILE))
    current = model_features.current()
    for name, value in qwen3_5.DECODE_PROFILE_FEATURES.items():
        assert getattr(current, name) == value
    assert model_features.compile_key_features() == qwen3_5.DECODE_PROFILE_FEATURES


# In a fresh interpreter, where no test module imported the folder yet, with
# the frameworks blocked as at plugin load: `shared_features()` under the
# profile for the Qwen3.8-2.4T config under tests/ imports no experimental code
# but the decode switch table, which imports no framework.
_PROFILE_IMPORTS = """
import json
import sys
import types
from pathlib import Path
for name in ("torch", "torch_tpu", "jax", "jaxlib", "vllm", "numpy"):
    sys.modules[name] = None
from vllm_torchtpu.models import qwen3_5
config = json.loads(Path({path!r}).read_text())["config"]
vllm_config = types.SimpleNamespace(
    model_config=types.SimpleNamespace(
        architectures=["Qwen3_5MoeForCausalLM"],
        architecture="Qwen3_5MoeForCausalLM",
        hf_text_config=types.SimpleNamespace(**config.get("text_config", config)),
    ),
    parallel_config=types.SimpleNamespace(tensor_parallel_size=4),
    additional_config={{qwen3_5.PLAN_KEY: {{"profile": qwen3_5.DECODE_PROFILE}}}},
)
features = qwen3_5.shared_features(vllm_config)
assert features == qwen3_5.DECODE_PROFILE_FEATURES, features
loaded = sorted(m for m in sys.modules if m.startswith({experimental!r}))
expected = [{experimental!r}, {experimental!r} + ".decode_switches"]
assert loaded == expected, f"shared_features() imported experimental code: {{loaded}}"
"""


def test_reading_the_profile_imports_only_the_decode_switch_table():
    src = Path(qwen3_5.__file__).resolve().parents[3]
    code = _PROFILE_IMPORTS.format(
        path=str(_HF_CONFIGS / "qwen3.8-2.4t.json"), experimental=EXPERIMENTAL
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(src)},
        timeout=120,
    )
    assert res.returncode == 0, res.stderr[-3000:]


# The runner setup.


@pytest.fixture
def adapter_registry(monkeypatch):
    monkeypatch.setattr(model_adapters, "_FACTORIES", {})
    monkeypatch.setattr(model_adapters, "_SETUPS", {})
    qwen3_5.register()


@pytest.mark.parametrize("architecture", MOE_ARCHITECTURES)
@pytest.mark.parametrize(
    "plan, hooks",
    [
        pytest.param(None, False, id="no_plan"),
        pytest.param(PROFILE, True, id="profile"),
        pytest.param(
            {**PROFILE, "off": [qwen3_5.MODEL_ALL_REDUCE]}, False, id="all_reduce_off"
        ),
        pytest.param(
            {**PROFILE, "off": sorted(qwen3_5.DECODE_PROFILE_FEATURES)},
            True,
            id="shared_features_off",
        ),
    ],
)
def test_register_adds_the_runner_setup_and_the_all_reduce_hooks(
    adapter_registry, architecture, plan, hooks
):
    """The runner setup always; the TP4 all-reduce's model hooks only under
    the profile with `MODEL_ALL_REDUCE` on, and never an adapter."""
    from vllm_torchtpu.models.qwen3_5.experimental.ops import tp4_all_reduce

    assert model_adapters._SETUPS[architecture] is qwen3_5._runner_setup
    runner = SimpleNamespace(
        model_config=SimpleNamespace(architecture=architecture),
        vllm_config=_config(QWEN3_8_2_4T, plan, architecture=architecture),
    )
    selected = model_adapters.select_model_adapter(runner)
    if hooks:
        assert type(selected) is tp4_all_reduce.Tp4AllReduceHooks
    else:
        assert selected is None
    assert not isinstance(selected, model_adapters.ModelAdapter)


def test_the_runner_setup_runs_the_folder_setup_only_under_the_profile(
    adapter_registry, monkeypatch
):
    from vllm_torchtpu.models.qwen3_5.experimental import hooks

    calls = []
    monkeypatch.setattr(hooks, "setup", calls.append)
    plain = _config(QWEN3_8_2_4T)
    model_adapters.run_model_setup(plain)
    assert calls == []
    on = _config(QWEN3_8_2_4T, PROFILE)
    model_adapters.run_model_setup(on)
    assert calls == [on]
    # Every feature listed off: no folder code runs.
    off = _config(
        QWEN3_8_2_4T,
        {
            **PROFILE,
            "off": [*qwen3_5.DECODE_PROFILE_FEATURES, qwen3_5.MODEL_ALL_REDUCE],
        },
    )
    model_adapters.run_model_setup(off)
    assert calls == [on]


def test_the_shared_features_field_set_includes_the_profile():
    fields = {f.name for f in dataclasses.fields(model_features.SharedFeatures)}
    assert set(qwen3_5.DECODE_PROFILE_FEATURES) <= fields
