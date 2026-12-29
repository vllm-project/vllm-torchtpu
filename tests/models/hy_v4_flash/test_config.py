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
"""Hy4-Flash configs: the HF config registration and the vLLM config hook."""

from types import SimpleNamespace

import pytest
from transformers import AutoConfig

from vllm_torchtpu.models import hy_v4_flash
from vllm_torchtpu.models.hy_v4_flash import config, entry, settings
from vllm_torchtpu.worker import cpu_pinning


@pytest.mark.parametrize(
    ("nope", "rope"),
    [("sparsecore", "tensorcore"), ("tensorcore", "sparsecore"), (None, None)],
)
def test_rejects_a_cache_layout_the_kernels_cannot_read(monkeypatch, nope, rope):
    for name, value in (
        ("TPU_SPARSE_MLA_NOPE_LAYOUT", nope),
        ("TPU_SPARSE_MLA_ROPE_LAYOUT", rope),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="TPU_SPARSE_MLA_NOPE_LAYOUT=tensorcore"):
        entry._check_cache_layout()


def test_accepts_the_tensorcore_cache_layout(monkeypatch):
    monkeypatch.setenv("TPU_SPARSE_MLA_NOPE_LAYOUT", "tensorcore")
    monkeypatch.setenv("TPU_SPARSE_MLA_ROPE_LAYOUT", "tensorcore")
    entry._check_cache_layout()


@pytest.mark.parametrize(
    ("skip", "sparse_core", "named"),
    [
        (None, None, ["TPU_MOE_SKIP_PADDED_TOKENS=1", "USE_MOE_SPARSE_CORE=0"]),
        ("1", "1", ["USE_MOE_SPARSE_CORE=0"]),
        ("0", "0", ["TPU_MOE_SKIP_PADDED_TOKENS=1"]),
        ("1", "0", []),
    ],
)
def test_names_the_missing_moe_settings(monkeypatch, skip, sparse_core, named):
    for name, value in (
        ("TPU_MOE_SKIP_PADDED_TOKENS", skip),
        ("USE_MOE_SPARSE_CORE", sparse_core),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    warnings = []
    monkeypatch.setattr(
        entry.logger, "warning_once", lambda msg, *a: warnings.append(msg % a)
    )
    entry._warn_on_slower_moe_settings()
    assert len(warnings) == (1 if named else 0)
    for setting in named:
        assert setting in warnings[0]


def test_transformers_reads_the_checkpoint_model_type_with_the_tpu_config():
    config.register_hy_v4_flash_config()
    made = AutoConfig.for_model(
        "hy_v4_flash",
        text_config={"layer_types": ["sparse", "sliding_attention"]},
    )
    assert isinstance(made, config.HYV4FlashConfig)
    assert made.get_text_config().layer_types == [
        config.SPARSE_ATTENTION,
        config.SLIDING_ATTENTION,
    ]


@pytest.mark.parametrize("limit", [None, 10.0])
def test_text_config_keeps_the_swiglu_limit(limit):
    text = {} if limit is None else {"swiglu_limit": limit}
    assert config.HYV4FlashConfig(text_config=text).text_config.swiglu_limit == limit


def test_overrides_name_the_model_at_the_top_level():
    """A draft's (or `--hf-overrides`') architectures replace the model's;
    other keys the backbone has go to the backbone."""
    made = config.HYV4FlashConfig(text_config={})
    made.update({"architectures": ["Draft"], "swiglu_limit": 7.0, "extra": 1})
    assert made.architectures == ["Draft"]
    assert made.text_config.swiglu_limit == 7.0
    assert made.extra == 1


def _spec_config(custom_method):
    spec = None
    if custom_method is not False:
        spec = SimpleNamespace(custom_method=custom_method)
    return SimpleNamespace(speculative_config=spec)


@pytest.mark.parametrize("method", [None, "dflash"])
def test_speculates_only_with_the_dfly_drafter(method):
    with pytest.raises(ValueError, match="only with its DFly drafter"):
        entry._check_speculative_decoding(_spec_config(method))


@pytest.mark.parametrize("method", [False, "dfly"])
def test_takes_no_speculation_or_the_dfly_drafter(method):
    entry._check_speculative_decoding(_spec_config(method))


_SC_FLAG = "--xla_tpu_rerun_latency_hiding_scheduler_post_sc_assignment=true"


def _served_config(section, tp_size=8, num_speculative_tokens=None):
    """A config the hook accepts, with the user's `hy4_flash` section and,
    with `num_speculative_tokens`, the DFly drafter."""
    spec = None
    if num_speculative_tokens is not None:
        spec = SimpleNamespace(
            custom_method="dfly", num_speculative_tokens=num_speculative_tokens
        )
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            tensor_parallel_size=tp_size,
        ),
        speculative_config=spec,
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                num_attention_heads=32,
                swa_num_attention_heads=64,
                engram_max_ngram_size=3,
                engram_n_head_per_ngram=8,
                engram_layer_ids=[1],
            )
        ),
        additional_config={} if section is None else {settings.SECTION: section},
    )


@pytest.fixture
def hook_env(monkeypatch):
    monkeypatch.setenv("TPU_SPARSE_MLA_NOPE_LAYOUT", "tensorcore")
    monkeypatch.setenv("TPU_SPARSE_MLA_ROPE_LAYOUT", "tensorcore")
    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "1")
    monkeypatch.setenv("USE_MOE_SPARSE_CORE", "0")
    warnings = []
    monkeypatch.setattr(
        entry.logger, "warning_once", lambda msg, *a: warnings.append(msg % a)
    )
    return warnings


@pytest.mark.parametrize("section", [None, {"profile": "agent"}])
def test_the_hook_writes_the_resolved_settings_into_the_config(
    monkeypatch, hook_env, section
):
    monkeypatch.setenv("LIBTPU_INIT_ARGS", _SC_FLAG)
    vllm_config = _served_config(section)

    entry.TPUHYV4FlashConfig.verify_and_update_config(vllm_config)

    want = settings.build(section, tp_size=8, sparse_core_overlap=True)
    assert settings.from_config(vllm_config) == want
    assert want.dsa_kv_shards == (0 if section is None else 8)
    assert vllm_config.additional_config[cpu_pinning.KEY] is True
    assert hook_env == []


def test_the_hook_rejects_a_malformed_section(hook_env):
    with pytest.raises(ValueError, match="unknown keys"):
        entry.TPUHYV4FlashConfig.verify_and_update_config(
            _served_config({"profile": "chat", "dfly_tree": False})
        )


@pytest.mark.parametrize(
    ("section", "num_speculative_tokens"),
    [
        (None, 7),
        ({"profile": "chat"}, 7),
        ({"profile": "agent"}, 5),
        ({"profile": "chat", "dfly_memory": True}, 7),
        ({"profile": "chat", "dfly_memory": True}, 13),
        ({"profile": "agent", "dfly_memory": True}, 13),
    ],
)
def test_the_hook_takes_windows_past_7_drafts_with_the_token_memory(
    monkeypatch, hook_env, section, num_speculative_tokens
):
    monkeypatch.setenv("LIBTPU_INIT_ARGS", _SC_FLAG)
    vllm_config = _served_config(section, num_speculative_tokens=num_speculative_tokens)

    entry.TPUHYV4FlashConfig.verify_and_update_config(vllm_config)

    served = settings.from_config(vllm_config)
    assert served.dfly_memory is bool(section and section.get("dfly_memory"))
    assert settings.drafter_drafts(served, num_speculative_tokens) == min(
        num_speculative_tokens, 7
    )


@pytest.mark.parametrize("section", [None, {"profile": "chat"}, {"profile": "agent"}])
@pytest.mark.parametrize("num_speculative_tokens", [8, 13])
def test_the_hook_rejects_windows_past_7_drafts_without_the_token_memory(
    monkeypatch, hook_env, section, num_speculative_tokens
):
    monkeypatch.setenv("LIBTPU_INIT_ARGS", _SC_FLAG)
    vllm_config = _served_config(section, num_speculative_tokens=num_speculative_tokens)
    with pytest.raises(ValueError, match="set hy4_flash.dfly_memory to true"):
        entry.TPUHYV4FlashConfig.verify_and_update_config(vllm_config)


def test_the_hook_rejects_the_token_memory_without_a_profile(hook_env):
    with pytest.raises(NotImplementedError, match="dfly_memory routes drafts"):
        entry.TPUHYV4FlashConfig.verify_and_update_config(
            _served_config({"dfly_memory": True}, num_speculative_tokens=13)
        )


@pytest.mark.parametrize(
    ("debug", "lowered"),
    [
        ({}, ["indexpool_sc_share is 0 instead of 10", "dsa_sc_compact is 1"]),
        ({"dsa_sc_compact": 1}, ["indexpool_sc_share is 0 instead of 10"]),
    ],
)
def test_the_hook_names_the_paths_it_lowers_without_the_overlap_flag(
    monkeypatch, hook_env, debug, lowered
):
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "")
    vllm_config = _served_config({"profile": "chat", "debug": debug})

    entry.TPUHYV4FlashConfig.verify_and_update_config(vllm_config)

    served = settings.from_config(vllm_config)
    assert not served.sparse_core_overlap
    assert (served.indexpool_sc_share, served.dsa_sc_compact) == (0, 1)
    (warning,) = hook_env
    assert _SC_FLAG in warning and "Engram rows on the TensorCore" in warning
    for change in lowered:
        assert change in warning
    assert ("dsa_sc_compact" in warning) is (len(lowered) == 2)


@pytest.mark.parametrize(
    ("architectures", "asked"),
    [
        (
            ["HYV4FlashForConditionalGeneration"],
            {"sparse_mla_kv_arrays_multi_shape": True, "static_verify_windows": True},
        ),
        (
            ["HYV4FlashForCausalLM"],
            {"sparse_mla_kv_arrays_multi_shape": True, "static_verify_windows": True},
        ),
        (["DeepseekV4ForCausalLM"], {}),
    ],
)
def test_shared_features_declares_the_split_kv_arrays(architectures, asked):
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(architectures=architectures)
    )
    assert hy_v4_flash.shared_features(vllm_config) == asked
