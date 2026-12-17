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
"""The draft-path programs' typed section (``tpu_draft_path``), the Qwen3.5
serving defaults written into it, and the env keys that override it."""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.models.qwen3_5 import hooks
from vllm_torchtpu.spec_decode import draft_path_options, utils

pytestmark = pytest.mark.cpu_test

_DRAFT_PATH_KEYS = (
    "TPU_GREEDY_TOP_TOKENS",
    "VLLM_TPU_FAST_TOKEN_SUBSTITUTION",
    "VLLM_TPU_FUSED_DRAFT_LOOP",
)
_CALIBRATED_TEXT = SimpleNamespace(
    num_experts=512, hidden_size=4096, num_hidden_layers=60
)
_ALL_ON = {
    "fast_token_substitution": True,
    "fused_draft_loop": True,
    "greedy_top_tokens": True,
}


def _draft_path_keys(monkeypatch, **values):
    """Set the draft-path env keys as a process sees them: a key given here
    takes that string, every other one is unset. Drops a value an earlier
    test's monkeypatch.setattr(envs, ...) undo may have left in the module
    dict, which would shadow envs.__getattr__ (see test_mla_attention.py)."""
    from vllm_torchtpu import envs

    for key in _DRAFT_PATH_KEYS:
        if key in vars(envs):
            monkeypatch.delattr(envs, key)
        if key in values:
            monkeypatch.setenv(key, values[key])
        else:
            monkeypatch.delenv(key, raising=False)


def _engine(
    arch="Qwen3_5MoeForConditionalGeneration",
    method="mtp",
    text=_CALIBRATED_TEXT,
    section=None,
    max_num_seqs=28,
):
    additional = {} if section is None else {draft_path_options.SECTION: dict(section)}
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architecture=arch, architectures=[arch], hf_text_config=text
        ),
        speculative_config=None if method is None else SimpleNamespace(method=method),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        additional_config=additional,
    )


@pytest.fixture
def tpu7x(monkeypatch):
    monkeypatch.setattr(hooks.tpu_info, "get_tpu_type", lambda: "tpu7x-8")


def _resolved(config):
    return {
        "fast_token_substitution": utils.fast_token_substitution_enabled(config),
        "fused_draft_loop": utils.fused_draft_loop_enabled(
            config, draft_kv_shared=False, dp_lockstep=False
        ),
        "greedy_top_tokens": utils.greedy_top_tokens_enabled(config),
    }


@pytest.mark.parametrize(
    ("arch", "method", "text", "accelerator", "filled"),
    [
        (
            "Qwen3_5MoeForConditionalGeneration",
            "mtp",
            _CALIBRATED_TEXT,
            "tpu7x-8",
            True,
        ),
        (
            "Qwen3_5MoeForConditionalGeneration",
            "eagle3",
            _CALIBRATED_TEXT,
            "tpu7x-8",
            False,
        ),
        (
            "Qwen3_5MoeForConditionalGeneration",
            None,
            _CALIBRATED_TEXT,
            "tpu7x-8",
            False,
        ),
        ("Qwen3_5MoeForConditionalGeneration", "mtp", _CALIBRATED_TEXT, "v6e-8", False),
        ("Qwen3_5MoeForConditionalGeneration", "mtp", _CALIBRATED_TEXT, None, False),
        (
            "Qwen3_5MoeForConditionalGeneration",
            "mtp",
            SimpleNamespace(num_experts=256, hidden_size=4096, num_hidden_layers=60),
            "tpu7x-8",
            False,
        ),
        ("Qwen3NextForCausalLM", "mtp", _CALIBRATED_TEXT, "tpu7x-8", False),
    ],
)
def test_the_qwen3_5_defaults_fill_the_section_only_where_validated(
    monkeypatch, arch, method, text, accelerator, filled
):
    """The Qwen3.5 hook writes the three draft-path programs into the section
    only for an MTP draft of Qwen3.5-397B-A17B on TPU7x; every other engine
    keeps an absent section, and the programs stay off unless an env key turns
    them on."""
    monkeypatch.setattr(hooks.tpu_info, "get_tpu_type", lambda: accelerator)
    _draft_path_keys(monkeypatch)
    config = _engine(arch, method, text)
    hooks.apply_serving_defaults(config)
    if filled:
        assert config.additional_config == {draft_path_options.SECTION: _ALL_ON}
    else:
        assert config.additional_config == {}
    assert _resolved(config) == dict.fromkeys(_ALL_ON, filled)


def test_an_unreadable_chip_warns_once_and_keeps_the_defaults_off(monkeypatch):
    monkeypatch.setattr(hooks.tpu_info, "get_tpu_type", lambda: None)
    warned = []
    monkeypatch.setattr(hooks.logger, "warning_once", lambda *a, **k: warned.append(a))
    config = _engine()
    hooks.apply_serving_defaults(config)
    assert config.additional_config == {} and len(warned) == 1


def test_a_key_the_user_set_keeps_its_value(monkeypatch, tpu7x):
    """Only the keys left out of the user's section take the defaults."""
    _draft_path_keys(monkeypatch)
    config = _engine(section={"greedy_top_tokens": False})
    hooks.apply_serving_defaults(config)
    assert config.additional_config[draft_path_options.SECTION] == {
        "fast_token_substitution": True,
        "fused_draft_loop": True,
        "greedy_top_tokens": False,
    }
    assert _resolved(config) == {**_ALL_ON, "greedy_top_tokens": False}


@pytest.mark.parametrize(
    ("max_num_seqs", "section", "expected"),
    [
        (1, None, True),
        (2, None, None),
        (28, None, None),
        (1, {"decode_carry": False}, False),
    ],
    ids=["batch1", "batch2", "batch28", "batch1_user_off"],
)
def test_the_qwen3_5_defaults_turn_the_decode_carry_on_only_at_batch_1(
    monkeypatch, tpu7x, max_num_seqs, section, expected
):
    """The runner's decode carry is written only for a validated engine that
    runs one sequence at a time (the configuration it was measured on); an
    engine with more sequences gets no key, so its section, and so its compile
    key, is as before; a value the user set is kept."""
    _draft_path_keys(monkeypatch)
    config = _engine(section=section, max_num_seqs=max_num_seqs)
    hooks.apply_serving_defaults(config)
    written = config.additional_config[draft_path_options.SECTION]
    assert written.get("decode_carry") is expected
    assert {k: v for k, v in written.items() if k != "decode_carry"} == _ALL_ON
    assert draft_path_options.get(config).decode_carry is bool(expected)


def test_an_engine_outside_the_validated_shape_gets_no_decode_carry_at_batch_1(
    monkeypatch,
):
    monkeypatch.setattr(hooks.tpu_info, "get_tpu_type", lambda: "v6e-8")
    _draft_path_keys(monkeypatch)
    config = _engine(max_num_seqs=1)
    hooks.apply_serving_defaults(config)
    assert config.additional_config == {}
    assert draft_path_options.get(config).decode_carry is False


def test_the_config_hook_applies_the_defaults(monkeypatch, tpu7x):
    """The Qwen3.5 config hook, which vLLM runs when the engine config is
    built, writes the section, so the workers receive it in the config."""
    calls = []
    monkeypatch.setattr(hooks, "apply_serving_defaults", calls.append)
    monkeypatch.setattr(
        hooks.Qwen3_5ForConditionalGenerationConfig,
        "verify_and_update_config",
        staticmethod(lambda _config: None),
    )
    config = _engine()
    hooks.TPUQwen35MoeConfig.verify_and_update_config(config)
    assert calls == [config]


@pytest.mark.parametrize(
    ("value", "expected"), [(None, True), ("0", False), ("false", False), ("1", True)]
)
def test_a_set_env_key_overrides_its_field(monkeypatch, value, expected):
    """With every field on, a key set to 0 turns its program off and 1 keeps
    it on; only an unset key follows the section."""
    config = _engine(section=_ALL_ON)
    for key, name in zip(
        _DRAFT_PATH_KEYS,
        ("greedy_top_tokens", "fast_token_substitution", "fused_draft_loop"),
    ):
        _draft_path_keys(monkeypatch, **({} if value is None else {key: value}))
        assert _resolved(config)[name] is expected, key


def test_an_env_key_turns_a_program_on_without_the_section(monkeypatch):
    _draft_path_keys(monkeypatch, **dict.fromkeys(_DRAFT_PATH_KEYS, "1"))
    assert _resolved(_engine("Qwen3NextForCausalLM")) == _ALL_ON


def test_the_fused_loop_stays_off_under_lockstep_and_for_a_kv_sharing_draft(
    monkeypatch,
):
    _draft_path_keys(monkeypatch)
    config = _engine(section=_ALL_ON)
    on = utils.fused_draft_loop_enabled
    assert on(config, draft_kv_shared=True, dp_lockstep=False) is False
    assert on(config, draft_kv_shared=False, dp_lockstep=True) is False
    _draft_path_keys(monkeypatch, VLLM_TPU_FUSED_DRAFT_LOOP="1")
    assert on(config, draft_kv_shared=True, dp_lockstep=False) is True
    assert on(config, draft_kv_shared=False, dp_lockstep=True) is False


@pytest.mark.parametrize(
    "section",
    [{"greedy_top_tokens": 1}, {"greedy_top_token": True}, ["greedy_top_tokens"]],
    ids=["int", "typo", "list"],
)
def test_a_malformed_section_fails_at_the_platform_check(section):
    config = SimpleNamespace(additional_config={draft_path_options.SECTION: section})
    with pytest.raises(ValueError, match=draft_path_options.SECTION):
        draft_path_options.validate(config)


def test_the_section_is_part_of_the_compile_key():
    """The options change compiled programs, so the section is not one of the
    additional_config keys the compile-cache key ignores."""
    from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS

    assert draft_path_options.SECTION not in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS


def test_fill_unset_refuses_a_field_the_section_does_not_have():
    with pytest.raises(ValueError, match="no fields"):
        draft_path_options.fill_unset(_engine(), {"draft_loop": True})
