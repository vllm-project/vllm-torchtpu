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
"""Unit tests for src/vllm_torchtpu/omni/worker/tpu_ar_model_runner.py."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFieldElem,
    MultiModalKwargsItem,
)
from vllm.sequence import IntermediateTensors
from vllm_omni.config import OmniModelConfig
from vllm_omni.model_executor.models.output_templates import OmniOutput

from vllm_torchtpu.omni.worker.tpu_ar_model_runner import (
    TPUARModelRunner,
    _build_mm_dummy_batch,
    _expand_mm_dummy_batches,
)
from vllm_torchtpu.omni.worker.tpu_model_runner import OmniTPUModelRunner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

pytestmark = pytest.mark.omni


def _stage_config(**fields: Any) -> OmniModelConfig:
    defaults = dict(
        model_arch_config=SimpleNamespace(
            architectures=["Qwen3OmniMoeForConditionalGeneration"]
        ),
        model_stage="thinker",
        stage_id=0,
        requires_full_payload_input=False,
        custom_process_next_stage_input_func=None,
        stage_connector_config=None,
    )
    config = OmniModelConfig.__new__(OmniModelConfig)
    for name, value in {**defaults, **fields}.items():
        object.__setattr__(config, name, value)
    return config


@pytest.fixture(autouse=True)
def _stub_tpu_model_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_init(self: Any, vllm_config: Any, *args: Any, **kwargs: Any) -> None:
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.speculative_config = vllm_config.speculative_config
        self.enforce_eager = bool(getattr(self.model_config, "enforce_eager", False))

    monkeypatch.setattr(TPUModelRunner, "__init__", _fake_init)
    monkeypatch.setattr(
        "vllm_torchtpu.omni.worker.tpu_ar_model_runner.maybe_patch_qwen3_omni_thinker",
        lambda *_, **__: False,
    )


@pytest.fixture
def tpu_ar_model_runner(request: pytest.FixtureRequest) -> TPUARModelRunner:
    model_config = getattr(request, "param", None)
    if model_config is None:
        model_config = _stage_config()
    vllm_config = SimpleNamespace(
        model_config=model_config,
        speculative_config=None,
    )
    return TPUARModelRunner(
        vllm_config,
        torch.device("tpu"),
        profiler_rank=0,
        profiler_world_size=1,
    )


class _StageModel:
    def __init__(
        self,
        result: Any,
        *,
        has_preprocess: bool = False,
        has_postprocess: bool = False,
    ):
        self.result = result
        self.has_preprocess = has_preprocess
        self.has_postprocess = has_postprocess
        self.wrapped: list[Any] = []
        self.kwargs: dict[str, Any] = {}

    def __call__(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.result

    def make_omni_output(self, model_outputs: Any, **kwargs: Any) -> OmniOutput:
        self.wrapped.append(model_outputs)
        hidden = model_outputs[0] if isinstance(model_outputs, tuple) else model_outputs
        return OmniOutput(text_hidden_states=hidden, multimodal_outputs={"embed": {}})


@pytest.mark.parametrize(
    ("tpu_ar_model_runner", "expected"),
    [
        (_stage_config(model_stage="thinker", stage_id=0), ("thinker", 0)),
        (SimpleNamespace(architectures=[]), (None, None)),
    ],
    indirect=["tpu_ar_model_runner"],
    ids=["omni_stage_config", "plain_vllm_config"],
)
def test_tpu_ar_model_runner_stage_metadata(
    tpu_ar_model_runner: TPUARModelRunner,
    expected: tuple[str | None, int | None],
) -> None:
    assert (tpu_ar_model_runner.model_stage, tpu_ar_model_runner.stage_id) == expected


@pytest.mark.parametrize(
    ("model_config", "speculative_config", "match"),
    [
        (
            _stage_config(
                custom_process_next_stage_input_func="pkg.mod.thinker2talker"
            ),
            None,
            "connectors",
        ),
        (
            _stage_config(),
            SimpleNamespace(method="eagle3"),
            "speculative_config",
        ),
    ],
    ids=["connectors", "speculative_config"],
)
def test_tpu_ar_model_runner_init_rejects_unsupported_config(
    model_config: Any,
    speculative_config: Any,
    match: str,
) -> None:
    vllm_config = SimpleNamespace(
        model_config=model_config,
        speculative_config=speculative_config,
    )
    with pytest.raises(NotImplementedError, match=match):
        TPUARModelRunner(
            vllm_config,
            torch.device("tpu"),
            profiler_rank=0,
            profiler_world_size=1,
        )


@pytest.mark.parametrize(
    ("has_preprocess", "has_postprocess", "error_match"),
    [
        (False, False, None),
        (True, False, "has_preprocess"),
        (False, True, "has_postprocess"),
        (True, True, "has_preprocess, has_postprocess"),
    ],
    ids=["thinker", "preprocess_only", "postprocess_only", "talker_both"],
)
def test_load_model_checks_per_step_hook_capabilities(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
    has_preprocess: bool,
    has_postprocess: bool,
    error_match: str | None,
) -> None:
    model = _StageModel(
        torch.zeros(1, 4),
        has_preprocess=has_preprocess,
        has_postprocess=has_postprocess,
    )
    monkeypatch.setattr(
        TPUModelRunner,
        "load_model",
        lambda self: setattr(self, "model", model),
    )
    if error_match is None:
        tpu_ar_model_runner.load_model()
        assert tpu_ar_model_runner.get_model() is model
    else:
        with pytest.raises(NotImplementedError, match=error_match):
            tpu_ar_model_runner.load_model()


@pytest.mark.parametrize("enforce_eager", [False, True])
def test_load_model_forwards_enforce_eager_to_thinker_patch(
    monkeypatch: pytest.MonkeyPatch,
    enforce_eager: bool,
) -> None:
    seen: list[tuple[Any, bool]] = []

    def _record_patch(archs: Any, *, enforce_eager: bool = False) -> bool:
        seen.append((archs, enforce_eager))
        return False

    monkeypatch.setattr(
        "vllm_torchtpu.omni.worker.tpu_ar_model_runner.maybe_patch_qwen3_omni_thinker",
        _record_patch,
    )
    model = _StageModel(torch.zeros(1, 4))
    monkeypatch.setattr(
        TPUModelRunner,
        "load_model",
        lambda self: setattr(self, "model", model),
    )
    vllm_config = SimpleNamespace(
        model_config=_stage_config(enforce_eager=enforce_eager),
        speculative_config=None,
    )
    runner = TPUARModelRunner(
        vllm_config,
        torch.device("tpu"),
        profiler_rank=0,
        profiler_world_size=1,
    )
    runner.load_model()
    assert seen == [(["Qwen3OmniMoeForConditionalGeneration"], enforce_eager)]


_HIDDEN = torch.arange(8.0).reshape(2, 4)
_AUX = torch.ones(2, 4)
_STAGED = (_HIDDEN, {"layer_0": torch.zeros(2, 4)})
_INTERMEDIATE = IntermediateTensors({"hidden_states": _HIDDEN})


class _PlainVllmModel:
    def __init__(self, result: Any) -> None:
        self.result = result

    def __call__(self, **kwargs: Any) -> Any:
        return self.result


@pytest.mark.parametrize(
    ("raw_output", "intermediate_tensors", "expected_out", "expected_wrapped"),
    [
        (_HIDDEN, None, _HIDDEN, [_HIDDEN]),
        ([_HIDDEN], None, _HIDDEN, [_HIDDEN]),
        (_STAGED, None, _HIDDEN, [_STAGED]),
        (OmniOutput(text_hidden_states=_HIDDEN), None, _HIDDEN, []),
        (_INTERMEDIATE, _INTERMEDIATE, _INTERMEDIATE, []),
    ],
    ids=[
        "tensor",
        "single_elem_list",
        "staged_tuple",
        "omni_output",
        "intermediate_tensors",
    ],
)
def test_forward_model_normalizes_stage_outputs(
    tpu_ar_model_runner: TPUARModelRunner,
    raw_output: Any,
    intermediate_tensors: IntermediateTensors | None,
    expected_out: Any,
    expected_wrapped: list[Any],
) -> None:
    ids, pos = torch.tensor([1, 2]), torch.tensor([0, 1])
    model = _StageModel(raw_output)
    tpu_ar_model_runner.model = model

    out, aux = tpu_ar_model_runner.forward_model(
        ids, pos, intermediate_tensors=intermediate_tensors
    )
    assert out is expected_out
    assert aux is None
    assert model.wrapped == expected_wrapped
    if intermediate_tensors is None:
        assert "intermediate_tensors" not in model.kwargs
    else:
        assert model.kwargs["intermediate_tensors"] is intermediate_tensors


@pytest.mark.parametrize(
    ("raw_output", "expected_out", "expected_aux"),
    [
        (_HIDDEN, _HIDDEN, None),
        ([_HIDDEN], _HIDDEN, None),
        ((_HIDDEN, _AUX), _HIDDEN, _AUX),
        (_INTERMEDIATE, _INTERMEDIATE, None),
    ],
    ids=["tensor", "single_elem_list", "draft_aux_tuple", "intermediate_tensors"],
)
def test_forward_model_supports_plain_vllm_models(
    tpu_ar_model_runner: TPUARModelRunner,
    raw_output: Any,
    expected_out: Any,
    expected_aux: Any,
) -> None:
    ids, pos = torch.tensor([1, 2]), torch.tensor([0, 1])
    tpu_ar_model_runner.model = _PlainVllmModel(raw_output)

    out, aux = tpu_ar_model_runner.forward_model(ids, pos)
    assert out is expected_out
    assert aux is expected_aux


def _dummy_mm_profile_inputs(
    modality: str, max_items_per_batch: int
) -> list[tuple[str, MultiModalKwargsItem]]:
    del max_items_per_batch
    if modality == "missing":
        return []
    tag = {"audio": 1, "image": 2, "empty": 3}[modality]
    item = MultiModalKwargsItem(
        {
            "modality_tag": MultiModalFieldElem(
                torch.tensor(tag, dtype=torch.int64), MultiModalBatchedField()
            )
        }
    )
    return [(modality, item)]


def test_tpu_ar_model_runner_capture_model_precompiles_mm_buckets(
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    runner = tpu_ar_model_runner
    runner.device = torch.device("cpu")
    runner.enforce_eager = False
    runner.supports_mm_inputs = True
    runner._pp_is_first = True
    runner.num_tokens_paddings = [16, 64]
    runner._update_num_xla_graphs = MagicMock()

    events: list[str] = []
    seen_modalities: list[str] = []
    seen_merges: list[tuple[int, tuple[tuple[int, ...], str] | None]] = []
    reset_cache = MagicMock()
    runner.mm_budget = SimpleNamespace(
        mm_max_toks_per_item={"video": 65536, "audio": 390, "image": 4096},
        get_dummy_encoder_profile_inputs=_dummy_mm_profile_inputs,
        reset_cache=reset_cache,
    )
    # Prove _precompile_mm_inputs does not call _get_mm_dummy_batch
    # (removed when vllm-torchtpu#3631 vendored gpu_model_runner.py).
    runner._get_mm_dummy_batch = MagicMock(
        side_effect=AssertionError("_get_mm_dummy_batch must not be called")
    )

    tag_to_modality = {1: "audio", 2: "image", 3: "empty"}
    return_empty = False

    def _embed_multimodal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
        modality = tag_to_modality[int(kwargs["modality_tag"].item())]
        events.append(f"embed:{modality}")
        seen_modalities.append(modality)
        if return_empty:
            return ()
        return (torch.ones(4, 8),)

    def _embed_input_ids(
        input_ids: torch.Tensor,
        multimodal_embeddings: Any = None,
        *,
        is_multimodal: Any = None,
    ) -> torch.Tensor:
        mm_info = (
            None
            if multimodal_embeddings is None
            else (
                tuple(multimodal_embeddings[0].shape),
                multimodal_embeddings[0].modality,
            )
        )
        seen_merges.append((int(input_ids.shape[0]), mm_info))
        return torch.zeros(input_ids.shape[0], 8)

    runner.model = SimpleNamespace(
        embed_multimodal=_embed_multimodal,
        embed_input_ids=_embed_input_ids,
    )

    with (
        patch.object(
            OmniTPUModelRunner,
            "capture_model",
            side_effect=lambda: events.append("super_capture"),
        ) as mock_super_capture,
        patch(
            "vllm_torchtpu.omni.worker.tpu_ar_model_runner."
            "set_torch_threads_for_runtime",
            side_effect=lambda: events.append("set_threads"),
        ) as mock_set_threads,
    ):
        runner.capture_model()
        mock_super_capture.assert_called_once_with()
        mock_set_threads.assert_called_once_with()
        # Only audio has static buckets here; image and video are skipped.
        assert events == ["super_capture", "set_threads", "embed:audio"]
        assert seen_modalities == ["audio"]
        reset_cache.assert_called_once_with()
        assert seen_merges == [
            (16, ((1, 8), "audio")),
            (64, ((1, 8), "audio")),
        ]

        # Empty embed_multimodal logs warning_once and skips merge warmup
        seen_modalities.clear()
        seen_merges.clear()
        return_empty = True
        with patch(
            "vllm_torchtpu.omni.worker.tpu_ar_model_runner.logger.warning_once"
        ) as mock_warn:
            runner.capture_model()
            mock_warn.assert_called_once()
        assert seen_modalities == ["audio"]
        assert seen_merges == []
        return_empty = False

        # Vision-only budget skips warmup until vision bucketing lands
        seen_modalities.clear()
        seen_merges.clear()
        runner.mm_budget.mm_max_toks_per_item = {"image": 4096, "video": 65536}
        runner.capture_model()
        assert seen_modalities == []
        assert seen_merges == []

        # Non-MM, enforce_eager, or non-first PP stage skips MM precompilation
        # and does not touch thread count.
        runner.mm_budget.mm_max_toks_per_item = {"audio": 390}
        for attr in ("supports_mm_inputs", "_pp_is_first"):
            seen_modalities.clear()
            seen_merges.clear()
            mock_set_threads.reset_mock()
            setattr(runner, attr, False)
            runner.capture_model()
            assert seen_modalities == []
            assert seen_merges == []
            mock_set_threads.assert_not_called()
            setattr(runner, attr, True)

        seen_modalities.clear()
        seen_merges.clear()
        mock_set_threads.reset_mock()
        runner.enforce_eager = True
        runner.capture_model()
        assert seen_modalities == []
        assert seen_merges == []
        mock_set_threads.assert_not_called()

    runner._get_mm_dummy_batch.assert_not_called()


def test_build_mm_dummy_batch_returns_none_when_empty() -> None:
    mm_budget = SimpleNamespace(
        get_dummy_encoder_profile_inputs=lambda modality, count: []
    )
    assert _build_mm_dummy_batch(mm_budget, "audio", torch.device("cpu")) is None


@pytest.mark.parametrize(
    ("audio_key", "with_mask"),
    [
        ("input_audio_features", True),
        ("input_audio_features", False),
        ("input_features", False),
    ],
)
def test_expand_mm_dummy_batches_audio(audio_key: str, with_mask: bool) -> None:
    dummy_batch: dict[str, Any] = {
        audio_key: torch.zeros(128, 3000),
        "audio_feature_lengths": torch.tensor([3000], dtype=torch.long),
    }
    if with_mask:
        dummy_batch["feature_attention_mask"] = torch.ones(1, 3000, dtype=torch.long)

    audio_batches = _expand_mm_dummy_batches("audio", dummy_batch)
    expected_frames = [800, 1600, 3200, 6400, 12800]
    assert [int(b[audio_key].shape[-1]) for b in audio_batches] == expected_frames
    assert [b["audio_feature_lengths"].tolist() for b in audio_batches] == [
        [n] for n in expected_frames
    ]
    if with_mask:
        assert [tuple(b["feature_attention_mask"].shape) for b in audio_batches] == [
            (1, n) for n in expected_frames
        ]
        assert all(bool(b["feature_attention_mask"].all()) for b in audio_batches)
    else:
        assert all("feature_attention_mask" not in b for b in audio_batches)


def test_expand_mm_dummy_batches_passthrough() -> None:
    unmatched = {"unknown_tensor": torch.zeros(2, 2)}
    assert _expand_mm_dummy_batches("audio", unmatched) == [unmatched]
    image_batch = {"pixel_values": torch.zeros(16, 16)}
    assert _expand_mm_dummy_batches("image", image_batch) == [image_batch]
