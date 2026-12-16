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

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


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
    "tp,original,expected",
    [
        (8, [8, 16, 24, 32, 48, 64, 128, 256], [16, 32, 64, 128, 256]),
        (4, [4, 8, 16, 24, 32, 64], [8, 16, 32, 64]),
        (2, [2, 4, 8, 16, 32], [4, 8, 16, 32]),
    ],
)
def test_sequence_parallel_compile_sizes(configure_sp_moe, tp, original, expected):
    parallel_config = SimpleNamespace(
        use_sequence_parallel_moe=True,
        data_parallel_size=1,
        tensor_parallel_size=tp,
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


# Every method but mtp fails the platform's MTP-only check, eagle and eagle3
# too, though their Eagle3Proposer also records each draft forward's row form
# (sequence_parallel.gates_rows).
@pytest.mark.parametrize("method", ["eagle", "eagle3", "ngram", "dflash", "dspark"])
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


@pytest.fixture(scope="module")
def validate_moe_remote_scatter(configure_sp_moe):
    """Yields `_validate_moe_remote_scatter` with platform stubs active."""
    del configure_sp_moe
    from vllm_torchtpu.platforms.tpu_platform import _validate_moe_remote_scatter

    return _validate_moe_remote_scatter


@pytest.mark.parametrize(
    ("enabled", "model_type", "warns"),
    [
        (True, "qwen4_exp_text", True),
        (True, "qwen4_moe_text", True),
        (True, "qwen3_5_text", True),
        (False, "qwen3_5_text", False),
    ],
)
def test_moe_remote_scatter_warns_once_without_routing_moe(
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
