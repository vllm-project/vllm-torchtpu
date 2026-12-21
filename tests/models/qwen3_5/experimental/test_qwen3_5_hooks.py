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
"""The decode profile's runner setup: it resolves the decode switches before
the model loads, and adds the folder and the ragged exchange's placed layers
to the compile cache key (the autouse `_reset_compile_cache_key_registry`
fixture in tests/conftest.py restores the registry after each test)."""

import json
from types import SimpleNamespace

import pytest

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.layers.adapter import expert_placement
from vllm_torchtpu.models import qwen3_5
from vllm_torchtpu.models.qwen3_5.experimental import decode_switches, hooks


def _config(section=None, plan=None):
    additional = {} if section is None else {decode_switches.SECTION: section}
    if plan is not None:
        additional[qwen3_5.PLAN_KEY] = plan
    return SimpleNamespace(
        additional_config=additional,
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(**qwen3_5.QWEN3_8_2_4T)
        ),
    )


@pytest.fixture
def new_process(monkeypatch):
    """A process that has not computed its compile hash yet."""
    monkeypatch.setattr(tpu_compiler, "_COMPILE_HASH_COMPUTED", False)


def test_setup_registers_the_folder_and_its_factors(new_process):
    hooks.setup(_config())
    owner = hooks.COMPILE_KEY_OWNER
    assert tpu_compiler._MODEL_CACHE_KEY_PATHS[owner] == hooks.COMPILE_KEY_PATHS
    assert tpu_compiler._MODEL_ENV_FACTORS[owner] is hooks.compile_key_factors
    # A second runner in the process registers the same entries: a no-op.
    hooks.setup(_config())


def test_the_registered_folder_enters_the_key(new_process):
    root = tpu_compiler._source_root()
    folder = "vllm_torchtpu/models/qwen3_5/experimental"
    files = {f"{folder}/decode_switches.py", f"{folder}/hooks.py"}

    def hashed():
        return {
            p.relative_to(root).as_posix()
            for p in tpu_compiler._iter_runtime_cache_key_files(root)
        }

    assert not files & hashed()
    hooks.setup(_config())
    assert files <= hashed()
    factors = tpu_compiler._model_env_factors(_config())
    assert factors[f"model:{hooks.COMPILE_KEY_OWNER}"] == hooks.compile_key_factors(
        _config()
    )


@pytest.mark.parametrize(
    "section,match",
    [
        ({"enabled": True, "of": ["a"]}, "unknown keys"),
        ({"enabled": 1}, "must be a bool"),
        ({"off": "a"}, "must be a list"),
        ({"enabled": True, "off": ["bogus"]}, "names unknown path"),
    ],
)
def test_a_malformed_section_is_refused_before_the_model_loads(
    new_process, section, match
):
    with pytest.raises(ValueError, match=match):
        hooks.setup(_config(section))
    assert hooks.COMPILE_KEY_OWNER not in tpu_compiler._MODEL_CACHE_KEY_PATHS


def test_a_path_without_the_path_it_needs_is_refused_before_the_model_loads(
    new_process, monkeypatch
):
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "1")
    with pytest.raises(ValueError, match="a2a_row_gather needs a2a_sorted_plan"):
        hooks.setup(_config({"off": ["a2a_sorted_plan"]}))


@pytest.mark.parametrize(
    "ragged,skip,off,refused",
    [
        ("1", None, [], True),
        # Empty reads as unset (envs.env_bool).
        ("1", "", [], True),
        ("1", "1", [], False),
        ("1", "0", [], False),
        ("1", None, ["moe_exchange_module"], False),
        ("0", None, [], False),
    ],
)
def test_the_exchange_needs_an_explicit_padded_tokens_setting(
    new_process, monkeypatch, ragged, skip, off, refused
):
    """Under the profile, TPU_MOE_RAGGED_A2A needs TPU_MOE_SKIP_PADDED_TOKENS
    set to either value; with the exchange off (the env or the profile's off
    list) it is not asked for."""
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", ragged)
    if skip is None:
        monkeypatch.delenv("TPU_MOE_SKIP_PADDED_TOKENS", raising=False)
    else:
        monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", skip)
    config = _config(plan={"profile": qwen3_5.DECODE_PROFILE, "off": off})
    if refused:
        with pytest.raises(ValueError, match="TPU_MOE_SKIP_PADDED_TOKENS set"):
            hooks.setup(config)
        assert hooks.COMPILE_KEY_OWNER not in tpu_compiler._MODEL_CACHE_KEY_PATHS
    else:
        hooks.setup(config)
        assert hooks.COMPILE_KEY_OWNER in tpu_compiler._MODEL_CACHE_KEY_PATHS


def test_the_key_follows_the_placed_layers_under_the_ragged_exchange(
    tmp_path, monkeypatch
):
    """The ragged exchange sizes a placed layer's capacity buffers apart, so
    with TPU_MOE_RAGGED_A2A under the profile the key follows which layers a
    placement places, not how it permutes their experts; without the
    exchange (the env or the profile's off list) the factors are empty."""

    def table(name, layers, ranks):
        path = tmp_path / name
        path.write_text(
            json.dumps(
                {
                    "experts": 4,
                    "shards": 2,
                    "layers": {str(layer): ranks for layer in layers},
                }
            )
        )
        return str(path)

    tables = [
        table("a.json", [3, 7], [[0, 1], [2, 3]]),
        table("b.json", [3, 7], [[3, 1], [2, 0]]),
        table("c.json", [3, 8], [[0, 1], [2, 3]]),
    ]

    def factors(placement, ragged="1", off=()):
        monkeypatch.setenv("TPU_MOE_RAGGED_A2A", ragged)
        monkeypatch.setenv("TPU_EXPERT_PLACEMENT", placement)
        plan = {"profile": qwen3_5.DECODE_PROFILE, "off": list(off)}
        return hooks.compile_key_factors(_config(plan=plan))

    try:
        unplaced, same_a, same_b, other = [factors(p) for p in ["", *tables]]
        without_exchange = [factors(p, ragged="0") for p in ["", *tables]]
        exchange_off = [factors(p, off=["moe_exchange_module"]) for p in ["", *tables]]
    finally:
        expert_placement.clear_cache()
    assert unplaced == {}
    assert same_a == same_b != other
    assert set(same_a) == set(other) == {"ragged_a2a_placed_layers"}
    assert without_exchange == [{}] * 4
    assert exchange_off == [{}] * 4
