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
"""Tests for sequence-parallel MoE platform compilation configuration."""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch


@pytest.fixture(scope="module")
def configure_sp_moe():
    """Stub optional dependencies and yield _configure_sequence_parallel_moe."""
    stubs = {
        mod: MagicMock()
        for mod in (
            "torch_tpu",
            "torch_tpu._internal",
            "torch_tpu._internal.compile",
            "torch_tpu._internal.utils",
            "portpicker",
        )
        if mod not in sys.modules
    }
    with patch.dict(sys.modules, stubs):
        from vllm_torchtpu.platforms.tpu_platform import (
            _configure_sequence_parallel_moe,
        )

        yield _configure_sequence_parallel_moe


@pytest.fixture(autouse=True)
def _restore_the_drafter_record(monkeypatch):
    """_configure_sequence_parallel_moe records whether a drafter runs; keep
    that record from leaking into later tests."""
    from vllm_torchtpu.layers.adapter import sequence_parallel

    monkeypatch.setattr(sequence_parallel, "_HAS_DRAFTER", False)


@pytest.fixture
def all_buckets_sequence_parallel(monkeypatch):
    """A threshold of 1 row: no bucket runs replicated, so every one must split."""
    from vllm_torchtpu.layers.adapter import sequence_parallel

    monkeypatch.setattr(sequence_parallel, "DEFAULT_MIN_ROWS", 1)


@pytest.mark.usefixtures("all_buckets_sequence_parallel")
@pytest.mark.parametrize(
    ("tp", "dp", "original", "expected"),
    [
        (8, 1, [8, 16, 24, 32, 48, 64, 128, 256], [16, 32, 64, 128, 256]),
        (4, 1, [4, 8, 16, 24, 32, 64], [8, 16, 32, 64]),
        (2, 1, [2, 4, 8, 16, 32], [4, 8, 16, 32]),
        # With every bucket split (all_buckets_sequence_parallel) the sizes
        # do not depend on data_parallel_size;
        # `dp` only labels the DP > 1 topologies retaining TP compile-size filtering.
        (4, 2, [4, 8, 16, 24, 32, 8192], [8, 16, 32, 8192]),
        (8, 2, [8, 16, 32, 48, 64, 8192], [16, 32, 64, 8192]),
        (4, 4, [4, 8, 16, 32, 8192], [8, 16, 32, 8192]),
    ],
)
def test_sequence_parallel_compile_sizes(configure_sp_moe, tp, dp, original, expected):
    parallel_config = SimpleNamespace(
        use_sequence_parallel_moe=True,
        tensor_parallel_size=tp,
        data_parallel_size=dp,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    model_config = SimpleNamespace(architectures=["Qwen3_5MoeForCausalLM"])
    compilation_config = SimpleNamespace(compile_sizes=list(original))
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        model_config=model_config,
        compilation_config=compilation_config,
        speculative_config=None,
    )
    configure_sp_moe(vllm_config)
    assert compilation_config.compile_sizes == expected


def test_default_threshold_keeps_only_tp_aligned_buckets(configure_sp_moe):
    """Until a model follows each step's form, no step runs replicated, so
    every compile size must split over TP as on main."""
    parallel_config = SimpleNamespace(
        use_sequence_parallel_moe=True,
        data_parallel_size=1,
        tensor_parallel_size=8,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    model_config = SimpleNamespace(architectures=["Qwen3_5MoeForCausalLM"])
    compilation_config = SimpleNamespace(
        compile_sizes=[4, 8, 16, 24, 32, 64, 96, 512, 1024]
    )
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        model_config=model_config,
        compilation_config=compilation_config,
        speculative_config=None,
    )
    configure_sp_moe(vllm_config)
    assert compilation_config.compile_sizes == [16, 32, 64, 512, 1024]


@pytest.mark.parametrize(
    "original,expected",
    [
        # Below a threshold of 512 rows a step runs replicated, so its bucket
        # need not split over TP.
        ([4, 8, 24, 48, 96, 512, 1024], [4, 8, 24, 48, 96, 512, 1024]),
        # From the threshold on it must: 520 // 8 = 65 rows per rank.
        ([24, 48, 520, 1024], [24, 48, 1024]),
    ],
)
def test_sequence_parallel_keeps_buckets_below_min_rows(
    configure_sp_moe, monkeypatch, original, expected
):
    from vllm_torchtpu.layers.adapter import sequence_parallel

    monkeypatch.setattr(sequence_parallel, "DEFAULT_MIN_ROWS", 512)
    parallel_config = SimpleNamespace(
        use_sequence_parallel_moe=True,
        data_parallel_size=1,
        tensor_parallel_size=8,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    model_config = SimpleNamespace(architectures=["Qwen3_5MoeForCausalLM"])
    compilation_config = SimpleNamespace(compile_sizes=list(original))
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        model_config=model_config,
        compilation_config=compilation_config,
        speculative_config=None,
    )
    configure_sp_moe(vllm_config)
    assert compilation_config.compile_sizes == expected


def test_sequence_parallel_buckets_follow_the_engines_layout(
    configure_sp_moe, monkeypatch
):
    """The threshold comes from the engine's own layout: the platform runs
    before any model-parallel group exists, so it must pass its config."""
    from vllm_torchtpu.layers.adapter import sequence_parallel

    monkeypatch.setattr(sequence_parallel, "_FOLLOWS_STEP_FORM", True)
    monkeypatch.setitem(sequence_parallel._MIN_ROWS_BY_LAYOUT, (4, 2), 64)
    parallel_config = SimpleNamespace(
        use_sequence_parallel_moe=True,
        data_parallel_size=4,
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    model_config = SimpleNamespace(architectures=["Qwen3_5MoeForCausalLM"])
    # 72 rows split as 36 per rank: unaligned, so dropped once 72 >= 64.
    compilation_config = SimpleNamespace(compile_sizes=[8, 24, 48, 72, 96, 1024])
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        model_config=model_config,
        compilation_config=compilation_config,
        speculative_config=None,
    )
    configure_sp_moe(vllm_config)
    assert compilation_config.compile_sizes == [8, 24, 48, 96, 1024]


@pytest.mark.usefixtures("all_buckets_sequence_parallel")
def test_sequence_parallel_rejects_empty_compile_sizes(configure_sp_moe):
    parallel_config = SimpleNamespace(
        use_sequence_parallel_moe=True,
        data_parallel_size=1,
        tensor_parallel_size=8,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    model_config = SimpleNamespace(architectures=["Qwen3_5MoeForCausalLM"])
    compilation_config = SimpleNamespace(compile_sizes=[8, 24, 48])
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        model_config=model_config,
        compilation_config=compilation_config,
        speculative_config=None,
    )
    with pytest.raises(ValueError, match="left no valid compile sizes"):
        configure_sp_moe(vllm_config)


@pytest.mark.usefixtures("all_buckets_sequence_parallel")
def test_sequence_parallel_rejects_largest_size_dropped(configure_sp_moe):
    parallel_config = SimpleNamespace(
        use_sequence_parallel_moe=True,
        data_parallel_size=1,
        tensor_parallel_size=8,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    model_config = SimpleNamespace(architectures=["Qwen3_5MoeForCausalLM"])
    # 48 is dropped (48 // 8 = 6, not power-of-two 2, 4 or multiple of 8)
    compilation_config = SimpleNamespace(compile_sizes=[16, 32, 48])
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        model_config=model_config,
        compilation_config=compilation_config,
        speculative_config=None,
    )
    with pytest.raises(ValueError, match="dropped largest compile size 48"):
        configure_sp_moe(vllm_config)


@pytest.mark.parametrize("arch", ["DeepseekV3ForCausalLM", "Qwen3NextForCausalLM"])
def test_sequence_parallel_rejects_unvalidated_arch(configure_sp_moe, arch):
    parallel_config = SimpleNamespace(
        use_sequence_parallel_moe=True,
        data_parallel_size=1,
        tensor_parallel_size=8,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    model_config = SimpleNamespace(architectures=[arch])
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        model_config=model_config,
        compilation_config=SimpleNamespace(compile_sizes=[16, 32, 64]),
        speculative_config=None,
    )
    with pytest.raises(
        ValueError,
        match="validated only for Qwen3.5 MoE",
    ):
        configure_sp_moe(vllm_config)


def test_sequence_parallel_admits_mtp(configure_sp_moe):
    parallel_config = SimpleNamespace(
        use_sequence_parallel_moe=True,
        data_parallel_size=1,
        tensor_parallel_size=8,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    model_config = SimpleNamespace(architectures=["Qwen3_5MoeForCausalLM"])
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        model_config=model_config,
        compilation_config=SimpleNamespace(compile_sizes=[16, 32, 64]),
        speculative_config=SimpleNamespace(method="mtp"),
    )
    configure_sp_moe(vllm_config)
    assert vllm_config.compilation_config.compile_sizes == [16, 32, 64]


def test_with_an_mtp_drafter_buckets_keep_mains_rule_until_the_draft_form_is_recorded(
    configure_sp_moe, monkeypatch
):
    """With an MTP drafter and no record of each draft forward's form, every
    bucket must split as on main (threshold 0); with the record the layout's
    threshold keeps the small replicated buckets."""
    from vllm_torchtpu.layers.adapter import sequence_parallel

    monkeypatch.setattr(sequence_parallel, "_FOLLOWS_STEP_FORM", True)
    monkeypatch.setitem(sequence_parallel._MIN_ROWS_BY_LAYOUT, (4, 2), 64)

    def configure(records):
        monkeypatch.setattr(sequence_parallel, "DRAFT_RECORDS_STEP_FORM", records)
        vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                use_sequence_parallel_moe=True,
                data_parallel_size=4,
                tensor_parallel_size=2,
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
            ),
            model_config=SimpleNamespace(architectures=["Qwen3_5MoeForCausalLM"]),
            compilation_config=SimpleNamespace(compile_sizes=[8, 24, 48, 72, 96, 1024]),
            speculative_config=SimpleNamespace(method="mtp"),
        )
        configure_sp_moe(vllm_config)
        return vllm_config.compilation_config.compile_sizes

    assert configure(records=False) == [8, 48, 96, 1024]
    assert configure(records=True) == [8, 24, 48, 96, 1024]


@pytest.mark.parametrize("method", ["eagle", "ngram"])
def test_sequence_parallel_rejects_non_mtp_speculative(configure_sp_moe, method):
    parallel_config = SimpleNamespace(
        use_sequence_parallel_moe=True,
        data_parallel_size=1,
        tensor_parallel_size=8,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    model_config = SimpleNamespace(architectures=["Qwen3_5MoeForCausalLM"])
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        model_config=model_config,
        compilation_config=SimpleNamespace(compile_sizes=[16, 32, 64]),
        speculative_config=SimpleNamespace(method=method),
    )
    with pytest.raises(ValueError, match="covers only the MTP drafter"):
        configure_sp_moe(vllm_config)


def test_sequence_parallel_rejects_pipeline_parallel(configure_sp_moe):
    parallel_config = SimpleNamespace(
        use_sequence_parallel_moe=True,
        data_parallel_size=1,
        tensor_parallel_size=8,
        pipeline_parallel_size=2,
    )
    model_config = SimpleNamespace(architectures=["Qwen3_5MoeForCausalLM"])
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        model_config=model_config,
        compilation_config=SimpleNamespace(compile_sizes=[16, 32, 64]),
        speculative_config=None,
    )
    with pytest.raises(
        ValueError,
        match="does not support pipeline parallelism",
    ):
        configure_sp_moe(vllm_config)


def test_sequence_parallel_rejects_prefill_context_parallel(configure_sp_moe):
    parallel_config = SimpleNamespace(
        use_sequence_parallel_moe=True,
        tensor_parallel_size=8,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=2,
    )
    model_config = SimpleNamespace(architectures=["Qwen3_5MoeForCausalLM"])
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        model_config=model_config,
        compilation_config=SimpleNamespace(compile_sizes=[16, 32, 64]),
        speculative_config=None,
    )
    with pytest.raises(
        ValueError,
        match="does not support prefill context parallelism",
    ):
        configure_sp_moe(vllm_config)


@pytest.fixture(scope="module")
def validate_dense_sp(configure_sp_moe):
    """Yields `_validate_dense_sequence_parallel` with platform stubs active."""
    del configure_sp_moe
    from vllm_torchtpu.platforms.tpu_platform import _validate_dense_sequence_parallel

    return _validate_dense_sequence_parallel


def _gemma4_vllm_config(
    *, enabled: bool = True, **overrides: object
) -> SimpleNamespace:
    parallel = SimpleNamespace(
        tensor_parallel_size=8,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
    )
    model = SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type="gemma4_text"),
    )
    cfg = SimpleNamespace(
        additional_config={"tpu_dense_sequence_parallel": enabled} if enabled else {},
        parallel_config=parallel,
        model_config=model,
        lora_config=None,
        speculative_config=None,
    )
    for key, val in overrides.items():
        if hasattr(parallel, key):
            setattr(parallel, key, val)
        elif key == "model_type":
            model.hf_text_config.model_type = val
        else:
            setattr(cfg, key, val)
    return cfg


def test_dense_sp_platform_validation_admits_valid_and_ngram(validate_dense_sp) -> None:
    # Flag off: skips validation even at TP=1.
    validate_dense_sp(_gemma4_vllm_config(enabled=False, tensor_parallel_size=1))

    # Flag on with model_config=None (model-less VllmConfig()): returns cleanly.
    validate_dense_sp(_gemma4_vllm_config(model_config=None))

    validate_dense_sp(_gemma4_vllm_config())
    validate_dense_sp(
        _gemma4_vllm_config(speculative_config=SimpleNamespace(method="ngram"))
    )


def test_dense_sp_platform_warns_once_on_non_gemma4(
    monkeypatch: pytest.MonkeyPatch, validate_dense_sp
) -> None:
    from vllm_torchtpu.platforms import tpu_platform

    warn = MagicMock()
    monkeypatch.setattr(tpu_platform.logger, "warning_once", warn)
    validate_dense_sp(
        _gemma4_vllm_config(model_type="qwen3_5_text", tensor_parallel_size=1)
    )
    warn.assert_called_once()


@pytest.mark.parametrize(
    ("overrides", "exc_type", "match"),
    [
        ({"tensor_parallel_size": 1}, ValueError, "tensor_parallel_size > 1"),
        (
            {"pipeline_parallel_size": 2},
            NotImplementedError,
            "pipeline_parallel_size=2",
        ),
        (
            {"prefill_context_parallel_size": 2},
            NotImplementedError,
            "prefill_context_parallel_size=2",
        ),
        (
            {"decode_context_parallel_size": 2},
            NotImplementedError,
            "decode_context_parallel_size=2",
        ),
        ({"lora_config": SimpleNamespace(max_loras=1)}, NotImplementedError, "LoRA"),
        (
            {"speculative_config": SimpleNamespace(method="mtp")},
            NotImplementedError,
            "'mtp'",
        ),
        (
            {"speculative_config": SimpleNamespace(method="eagle3")},
            NotImplementedError,
            "'eagle3'",
        ),
    ],
)
def test_dense_sp_platform_rejects_unsupported_configs(
    validate_dense_sp,
    overrides: dict[str, object],
    exc_type: type[Exception],
    match: str,
) -> None:
    with pytest.raises(exc_type, match=match):
        validate_dense_sp(_gemma4_vllm_config(**overrides))


_TP_SHARDED = (NotImplementedError, "TP-sharded vision tower")


@pytest.mark.parametrize(
    ("feature", "overrides", "exc_type", "match"),
    [
        ("prefill", {}, None, None),
        (
            "prefill",
            {"architecture": "Qwen3VLMoeForConditionalGeneration"},
            NotImplementedError,
            "Qwen3VLMoeForConditionalGeneration",
        ),
        # 1016 tokens: 127 rows per rank, below the 128 an SP bucket needs.
        (
            "prefill",
            {"compile_sizes": [16, 512, 1016]},
            ValueError,
            "got \\[16, 512, 1016\\]",
        ),
        # A TP bucket above an SP one would leave the TP trace live.
        ("prefill", {"compile_sizes": [16, 1024, 1032, 1036]}, ValueError, "1036"),
        (
            "prefill",
            {"tensor_parallel_size": 1},
            ValueError,
            "tensor_parallel_size > 1",
        ),
        ("prefill", {"weight_transfer_config": object()}, NotImplementedError, "stale"),
        ("prefill", {"quantization": "fp8"}, NotImplementedError, "'fp8'"),
        (
            "prefill",
            {"quantize_on_load_prefixes": ["mlp"]},
            NotImplementedError,
            "\\['mlp'\\]",
        ),
        ("vision", {"architecture": "Qwen3VLMoeForConditionalGeneration"}, None, None),
        (
            "vision",
            {"architecture": "Gemma4ForConditionalGeneration"},
            NotImplementedError,
            "Gemma4ForConditionalGeneration",
        ),
        ("vision", {"tensor_parallel_size": 1}, *_TP_SHARDED),
        ("vision", {"pipeline_parallel_size": 2}, *_TP_SHARDED),
        ("vision", {"mm_encoder_tp_mode": "data"}, *_TP_SHARDED),
        (
            "vision",
            {"multimodal": {"language_model_only": True}},
            ValueError,
            "unbuilt",
        ),
        (
            "vision",
            {"multimodal": {"limit_per_prompt": {"image": 0, "video": 0}}},
            ValueError,
            "unbuilt",
        ),
        # Video alone still builds the tower.
        ("vision", {"multimodal": {"limit_per_prompt": {"image": 0}}}, None, None),
        ("vision", {"weight_transfer_config": object()}, NotImplementedError, "stale"),
    ],
)
def test_sp_qwen3_vl_platform_validation(
    configure_sp_moe,
    monkeypatch: pytest.MonkeyPatch,
    feature: str,
    overrides: dict[str, object],
    exc_type: type[Exception] | None,
    match: str | None,
) -> None:
    del configure_sp_moe
    from vllm.config import MultiModalConfig

    from vllm_torchtpu import additional_config_flags, envs
    from vllm_torchtpu.models.qwen3_vl.config import TPUQwen3VLConfig
    from vllm_torchtpu.platforms import tpu_platform

    overrides = {
        "architecture": "Qwen3VLForConditionalGeneration",
        "compile_sizes": [16, 512, 1024, 2048],
        "mm_encoder_tp_mode": "weights",
        "multimodal": {},
        "weight_transfer_config": None,
        "quantization": None,
        "quantize_on_load_prefixes": [],
        **overrides,
    }
    architecture = overrides.pop("architecture")
    quantization = overrides.pop("quantization")
    monkeypatch.setattr(
        envs, "QUANTIZE_ON_LOAD_PREFIXES", overrides.pop("quantize_on_load_prefixes")
    )
    multimodal = MultiModalConfig(
        mm_encoder_tp_mode=overrides.pop("mm_encoder_tp_mode"),
        **overrides.pop("multimodal"),
    )
    cfg = _gemma4_vllm_config(
        enabled=False,
        additional_config={f"tpu_sequence_parallel_{feature}": True},
        compilation_config=SimpleNamespace(
            compile_sizes=overrides.pop("compile_sizes")
        ),
        **overrides,
    )
    cfg.model_config.architecture = architecture
    cfg.model_config.quantization = quantization
    cfg.model_config.multimodal_config = multimodal

    def validate() -> None:
        # As vLLM runs them: the config hook of a registered architecture,
        # then the platform.
        registered = additional_config_flags.SEQUENCE_PARALLEL_VISION_ARCHITECTURES
        if architecture in registered:
            TPUQwen3VLConfig.verify_and_update_config(cfg)
        getattr(tpu_platform, f"_validate_sequence_parallel_{feature}")(cfg)

    if exc_type is None:
        validate()
        return
    with pytest.raises(exc_type, match=match):
        validate()


# Per feature: the upstream class whose forward it swaps, and its forward.
_SP_PATCHES = {
    "prefill": ("Qwen3LLMModel", "_backbone_forward"),
    "vision": ("Qwen3_VisionTransformer", "_tower_forward"),
}


@pytest.mark.parametrize("feature", _SP_PATCHES)
@pytest.mark.parametrize(
    ("on", "architecture", "patched"),
    [
        (False, "Qwen3VLForConditionalGeneration", False),
        (True, "Gemma4ForConditionalGeneration", False),
        (True, "Qwen3VLForConditionalGeneration", True),
    ],
)
def test_sp_qwen3_vl_patch_swaps_the_forward_once(
    configure_sp_moe, monkeypatch, feature, on, architecture, patched
) -> None:
    del configure_sp_moe
    from vllm.model_executor.models import qwen3_vl

    module = importlib.import_module(
        f"vllm_torchtpu.models.qwen3_vl.sequence_parallel_{feature}"
    )
    cls_name, forward_name = _SP_PATCHES[feature]
    cls = getattr(qwen3_vl, cls_name)
    upstream = cls.forward
    monkeypatch.setattr(cls, "forward", upstream)
    monkeypatch.setattr(module, "_UPSTREAM_FORWARD", None)
    callback = getattr(module, f"maybe_patch_qwen3_vl_sequence_parallel_{feature}")
    config = SimpleNamespace(additional_config={f"tpu_sequence_parallel_{feature}": on})
    for _ in range(2):  # Both of its stages run it; the second finds it applied.
        got = callback(SimpleNamespace(architecture=architecture), config)
        assert got is (None if patched else False)
    assert cls.forward is (getattr(module, forward_name) if patched else upstream)
    assert module._UPSTREAM_FORWARD is (upstream if patched else None)


_NOT_QWEN3_VL = "Gemma4ForConditionalGeneration"


# The features on, and the installs `on_load` runs (None: no hooks, so the
# model stays eligible for the megakernel).
@pytest.mark.parametrize(
    ("architecture", "features", "installs"),
    [
        ("Qwen3VLForConditionalGeneration", (), None),
        ("Qwen3VLForConditionalGeneration", ("prefill",), ("prefill",)),
        ("Cosmos3ForConditionalGeneration", ("prefill",), ("prefill",)),
        ("Qwen3VLForConditionalGeneration", ("vision",), ("vision",)),
        (
            "Qwen3VLForConditionalGeneration",
            ("prefill", "vision"),
            ("prefill", "vision"),
        ),
        # Vision serves Qwen3-VL-MoE, prefill does not.
        ("Qwen3VLMoeForConditionalGeneration", ("vision",), ("vision",)),
        (_NOT_QWEN3_VL, ("prefill",), None),
    ],
)
def test_sp_qwen3_vl_hooks_install_the_enabled_features(
    monkeypatch, architecture, features, installs
) -> None:
    from vllm.model_executor.models import config as models_config

    from vllm_torchtpu.models import qwen3_vl
    from vllm_torchtpu.models.qwen3_vl.config import TPUQwen3VLConfig
    from vllm_torchtpu.runner import model_adapters

    installed = []
    for feature in _SP_PATCHES:
        module = importlib.import_module(
            f"vllm_torchtpu.models.qwen3_vl.sequence_parallel_{feature}"
        )
        monkeypatch.setattr(
            module, "install", lambda model, f=feature: installed.append((f, model))
        )
    # As the plugin loads, on tables without its earlier registrations.
    config_map = {
        arch: cls
        for arch, cls in models_config.MODELS_CONFIG_MAP.items()
        if cls is not TPUQwen3VLConfig
    }
    monkeypatch.setattr(models_config, "MODELS_CONFIG_MAP", config_map)
    monkeypatch.setattr(model_adapters, "_FACTORIES", {})
    qwen3_vl.register()
    # The family's architectures get its config hook.
    family = architecture != _NOT_QWEN3_VL
    assert (config_map.get(architecture) is TPUQwen3VLConfig) is family
    config = SimpleNamespace(
        additional_config={f"tpu_sequence_parallel_{f}": True for f in features}
    )
    runner = SimpleNamespace(
        model_config=SimpleNamespace(architecture=architecture),
        vllm_config=config,
        model=object(),
    )
    hooks = model_adapters.select_model_adapter(runner)
    if installs is None:
        assert hooks is None
        return
    assert hooks is not None
    hooks.on_load(runner)
    assert installed == [(f, runner.model) for f in installs]


def test_sp_vision_tower_falls_through_unless_installed(
    configure_sp_moe, monkeypatch
) -> None:
    del configure_sp_moe
    from vllm_torchtpu.models.qwen3_vl import sequence_parallel_vision as spv

    calls = []
    upstream = lambda *a, **kw: calls.append((a, kw))  # noqa: E731
    monkeypatch.setattr(spv, "_UPSTREAM_FORWARD", upstream)
    tower, x, metadata = SimpleNamespace(), torch.zeros(4, 8), {}
    spv._tower_forward(tower, x, [[1, 2, 2]], encoder_metadata=metadata)
    assert calls == [((tower, x, [[1, 2, 2]]), {"encoder_metadata": metadata})]
    # E.g. every modality limited to 0 per prompt: the model has no tower.
    with pytest.raises(ValueError, match="one vision tower"):
        spv.install(torch.nn.Linear(2, 2))


@pytest.fixture(scope="module")
def validate_moe_remote_scatter(configure_sp_moe):
    """Yields `_validate_moe_remote_scatter` with platform stubs active."""
    del configure_sp_moe
    from vllm_torchtpu.platforms.tpu_platform import _validate_moe_remote_scatter

    return _validate_moe_remote_scatter


@pytest.mark.parametrize(
    ("enabled", "model_type", "warns"),
    [
        (True, "qwen4_exp_text", False),
        (True, "qwen4_moe_text", False),
        (True, "qwen3_5_text", True),
        (False, "qwen3_5_text", False),
    ],
)
def test_moe_remote_scatter_warns_once_on_models_that_ignore_it(
    monkeypatch: pytest.MonkeyPatch,
    validate_moe_remote_scatter,
    enabled: bool,
    model_type: str,
    warns: bool,
) -> None:
    from vllm_torchtpu.platforms import tpu_platform

    warn = MagicMock()
    monkeypatch.setattr(tpu_platform.logger, "warning_once", warn)
    validate_moe_remote_scatter(
        SimpleNamespace(
            additional_config={"tpu_moe_remote_scatter": True} if enabled else {},
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type=model_type)
            ),
        )
    )
    assert warn.called is warns


def test_moe_remote_scatter_does_not_warn_under_routing_moe(
    monkeypatch: pytest.MonkeyPatch, validate_moe_remote_scatter
) -> None:
    """Routing MoE layers read the flag for any model."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.platforms import tpu_platform

    warn = MagicMock()
    monkeypatch.setattr(tpu_platform.logger, "warning_once", warn)
    monkeypatch.setattr(envs, "TPU_USE_ROUTING_MOE", True)
    validate_moe_remote_scatter(
        SimpleNamespace(
            additional_config={"tpu_moe_remote_scatter": True},
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type="qwen3_5_text")
            ),
        )
    )
    assert not warn.called


def test_moe_remote_scatter_validation_skips_model_less_config(
    validate_moe_remote_scatter,
) -> None:
    validate_moe_remote_scatter(
        SimpleNamespace(
            additional_config={"tpu_moe_remote_scatter": True}, model_config=None
        )
    )


@pytest.fixture(scope="module")
def validate_attn_batched_rpa(configure_sp_moe):
    """Yields `_validate_attn_batched_rpa` with platform stubs active."""
    del configure_sp_moe
    from vllm_torchtpu.platforms.tpu_platform import _validate_attn_batched_rpa

    return _validate_attn_batched_rpa


@pytest.mark.parametrize(
    ("enabled", "model_type", "warns"),
    [
        (True, "qwen4_exp_text", False),
        (True, "qwen4_moe_text", False),
        (True, "qwen3_5_text", True),
        (False, "qwen3_5_text", False),
    ],
)
def test_attn_batched_rpa_warns_once_on_models_that_ignore_it(
    monkeypatch: pytest.MonkeyPatch,
    validate_attn_batched_rpa,
    enabled: bool,
    model_type: str,
    warns: bool,
) -> None:
    from vllm_torchtpu.platforms import tpu_platform

    warn = MagicMock()
    monkeypatch.setattr(tpu_platform.logger, "warning_once", warn)
    validate_attn_batched_rpa(
        SimpleNamespace(
            additional_config={"tpu_attn_batched_rpa": True} if enabled else {},
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type=model_type)
            ),
        )
    )
    assert warn.called is warns


def test_attn_batched_rpa_validation_skips_model_less_config(
    validate_attn_batched_rpa,
) -> None:
    validate_attn_batched_rpa(
        SimpleNamespace(
            additional_config={"tpu_attn_batched_rpa": True}, model_config=None
        )
    )


def test_hier_rs_platform_validation(validate_dense_sp) -> None:
    for mode in ("bf16", "fp8"):
        cfg = _gemma4_vllm_config(enabled=False)
        cfg.additional_config = {"tpu_dense_sp_hier_rs": mode}
        with pytest.raises(ValueError, match="tpu_dense_sequence_parallel"):
            validate_dense_sp(cfg)

    cfg_bad = _gemma4_vllm_config(enabled=True)
    cfg_bad.additional_config["tpu_dense_sp_hier_rs"] = "int4"
    with pytest.raises(ValueError, match="tpu_dense_sp_hier_rs"):
        validate_dense_sp(cfg_bad)

    for mode in ("off", "bf16", "fp8"):
        cfg_ok = _gemma4_vllm_config(enabled=True)
        cfg_ok.additional_config["tpu_dense_sp_hier_rs"] = mode
        validate_dense_sp(cfg_ok)
