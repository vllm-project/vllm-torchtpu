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
"""Tests for runner/mm_prefix.py, adapter eligibility, and platform warnings."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.multimodal.inputs import PlaceholderRange
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.selector import AttentionSelectorConfig

import vllm_torchtpu.platforms.tpu_platform as tpu_platform
from vllm_torchtpu.layers.adapter import attention
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.runner import mm_prefix

_MAX_REQS = 4
_MAX_RANGES = 3


def _feature(offset: int, length: int, modality: str = "image"):
    return SimpleNamespace(
        modality=modality, mm_position=PlaceholderRange(offset=offset, length=length)
    )


def _stager(
    *,
    sliding_window: int | None = None,
    clamp: bool = False,
    span_pad: int = 0,
    sliding_layers_only: bool = False,
) -> mm_prefix.MmPrefixRangeStager:
    cfg = mm_prefix.MmPrefixConfig(
        max_ranges=_MAX_RANGES,
        sliding_window=sliding_window,
        clamp_sliding_window=clamp,
        span_pad=span_pad,
        sliding_layers_only=sliding_layers_only,
    )
    return mm_prefix.MmPrefixRangeStager(_MAX_REQS, cfg, device="cpu")


def _stage(
    stager: mm_prefix.MmPrefixRangeStager,
    features_per_req,
    num_computed,
    num_scheduled,
    *,
    num_prompt_tokens=None,
    start_index: int = 0,
    target_num_reqs: int = _MAX_REQS,
):
    num_reqs = len(num_scheduled)
    computed = np.array(num_computed, dtype=np.int32)
    scheduled = np.array(num_scheduled, dtype=np.int32)
    if num_prompt_tokens is None:
        prompt_lens = computed.copy()
        prompt_lens[start_index : start_index + num_reqs] += scheduled
    else:
        prompt_lens = np.array(num_prompt_tokens, dtype=np.int32)
    seq_lens = np.zeros(_MAX_REQS, dtype=np.int32)
    seq_lens[:num_reqs] = computed[start_index : start_index + num_reqs] + scheduled
    uploads: list[tuple[str, torch.Tensor]] = []

    def upload(slot: str, host: torch.Tensor) -> torch.Tensor:
        uploads.append((slot, host.clone()))
        return host.clone()

    out = stager.stage(
        start_index=start_index,
        num_scheduled_tokens_per_req=scheduled,
        target_num_reqs=target_num_reqs,
        req_ids=[f"req{i}" for i in range(len(features_per_req))],
        requests={
            f"req{i}": SimpleNamespace(mm_features=feats)
            for i, feats in enumerate(features_per_req)
        },
        num_computed_tokens_cpu=computed,
        num_prompt_tokens=prompt_lens,
        seq_lens_np=seq_lens,
        upload=upload,
    )
    return out, uploads


def test_spans_of_this_step_are_staged_sorted_per_request():
    stager = _stager()
    out, uploads = _stage(
        stager,
        [
            # Out of order, with an audio item that is never bidirectional.
            [_feature(40, 10), _feature(4, 16), _feature(60, 5, modality="audio")],
            [],
            [_feature(0, 8)],
        ],
        num_computed=[0, 0, 0],
        num_scheduled=[100, 50, 8],
    )
    assert len(uploads) == 1
    assert out.tolist() == [
        [[4, 19], [40, 49], [-1, -1]],
        [[-1, -1]] * 3,
        [[0, 7], [-1, -1], [-1, -1]],
        [[-1, -1]] * 3,
    ]


def test_spans_outside_this_step_are_dropped():
    stager = _stager()
    out, _ = _stage(
        stager,
        [[_feature(10, 20), _feature(55, 10), _feature(90, 10)]],
        num_computed=[50],
        num_scheduled=[30],
    )
    assert out[0].tolist() == [[55, 64], [-1, -1], [-1, -1]]


def test_chunked_span_is_clamped_and_warns(monkeypatch):
    warnings: list[str] = []
    monkeypatch.setattr(
        mm_prefix.logger, "warning_once", lambda msg, *a: warnings.append(msg % a)
    )
    stager = _stager()
    out, _ = _stage(stager, [[_feature(70, 30)]], num_computed=[50], num_scheduled=[30])
    assert out[0].tolist() == [[70, 79], [-1, -1], [-1, -1]]
    assert any("--disable-chunked-mm-input" in w for w in warnings)


def test_prefix_cache_hit_ending_mid_span_does_not_warn_chunked(monkeypatch):
    warnings: list[str] = []
    monkeypatch.setattr(
        mm_prefix.logger, "warning_once", lambda msg, *a: warnings.append(msg % a)
    )
    stager = _stager()
    # Span [40, 70) began in prefix-cached history (< 50) and completes in this step.
    out, _ = _stage(stager, [[_feature(40, 30)]], num_computed=[50], num_scheduled=[30])
    assert out[0].tolist() == [[40, 69], [-1, -1], [-1, -1]]
    assert not warnings


def test_decode_verify_and_text_only_steps_reuse_empty_ranges_without_upload():
    stager = _stager()
    empty = stager.empty_ranges(_MAX_REQS)

    # 1-token decode steps.
    out, uploads = _stage(
        stager, [[_feature(4, 16)]], num_computed=[30], num_scheduled=[1]
    )
    assert out is empty and not uploads

    # Speculative-decode verify step (>1 scheduled token, but already past prompt).
    out, uploads = _stage(
        stager,
        [[_feature(4, 16)]],
        num_computed=[30],
        num_scheduled=[4],
        num_prompt_tokens=[30],
    )
    assert out is empty and not uploads

    # Text-only prefill step (no mm features).
    out, uploads = _stage(stager, [[]], num_computed=[0], num_scheduled=[64])
    assert out is empty and not uploads


def test_rows_follow_the_chunk_start_index():
    stager = _stager()
    out, _ = _stage(
        stager,
        [[_feature(4, 16)], [_feature(8, 8)]],
        num_computed=[0, 0],
        num_scheduled=[40],
        start_index=1,
    )
    assert out[0].tolist() == [[8, 15], [-1, -1], [-1, -1]]


def test_spans_past_the_capacity_warn_and_stay_causal(monkeypatch):
    warnings: list[str] = []
    monkeypatch.setattr(
        mm_prefix.logger, "warning_once", lambda msg, *a: warnings.append(msg % a)
    )
    stager = _stager()
    features = [_feature(10 * i, 5) for i in range(_MAX_RANGES + 2)]
    out, _ = _stage(stager, [features], num_computed=[0], num_scheduled=[100])
    assert out[0].tolist() == [[0, 4], [10, 14], [20, 24]]
    assert any("VLLM_TPU_MM_PREFIX_MAX_RANGES" in w for w in warnings)


@pytest.mark.parametrize(("clamp", "kept"), [(False, [-1, -1]), (True, [0, 39])])
def test_span_longer_than_the_sliding_window(clamp, kept):
    stager = _stager(sliding_window=32, clamp=clamp)
    out, _ = _stage(stager, [[_feature(0, 40)]], num_computed=[0], num_scheduled=[64])
    assert out[0, 0].tolist() == kept


def test_empty_ranges_are_cached_per_bucket():
    stager = _stager()
    first = stager.empty_ranges(8)
    assert first.shape == (8, _MAX_RANGES, 2) and first.dtype == torch.int32
    assert (first == -1).all()
    assert stager.empty_ranges(8) is first
    assert stager.empty_ranges(16).shape[0] == 16


def test_resolve_config_distinguishes_vision_only_from_clamping(monkeypatch):
    monkeypatch.setattr(mm_prefix.envs, "VLLM_TPU_MM_PREFIX_MAX_RANGES", 16)
    gemma4_cfg = SimpleNamespace(
        is_mm_prefix_lm=True,
        get_sliding_window=lambda: 1024,
        hf_text_config=SimpleNamespace(use_bidirectional_attention="vision"),
    )
    gemma4_model = SimpleNamespace(mm_prefix_clamp_sliding_window=True)
    resolved = mm_prefix.resolve_config(gemma4_model, gemma4_cfg)
    assert resolved == mm_prefix.MmPrefixConfig(
        max_ranges=16,
        sliding_window=1024,
        clamp_sliding_window=True,
        span_pad=0,
        sliding_layers_only=True,
    )

    # A clamping model without use_bidirectional_attention="vision" keeps full layers.
    clamp_all_cfg = SimpleNamespace(
        is_mm_prefix_lm=True,
        get_sliding_window=lambda: 1024,
        hf_text_config=SimpleNamespace(use_bidirectional_attention="all"),
    )
    resolved_all = mm_prefix.resolve_config(gemma4_model, clamp_all_cfg)
    assert resolved_all is not None and resolved_all.clamp_sliding_window
    assert not resolved_all.sliding_layers_only

    # Disabled when env var is 0.
    monkeypatch.setattr(mm_prefix.envs, "VLLM_TPU_MM_PREFIX_MAX_RANGES", 0)
    assert mm_prefix.resolve_config(gemma4_model, gemma4_cfg) is None


def _impl(
    cls,
    *,
    head_size: int = 128,
    use_causal_mask: bool = True,
    kernel_entry=None,
    kv_replicated_over_dcp: bool = False,
):
    impl = cls.__new__(cls)
    impl.head_size = head_size
    impl.use_causal_mask = use_causal_mask
    impl.kv_replicated_over_dcp = kv_replicated_over_dcp
    if kernel_entry is not None:
        impl._kernel_entry = kernel_entry
    return impl


def _vllm_config(pcp: int = 1, dcp: int = 1):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp
        )
    )


def test_batched_rpa_layer_can_read_mm_prefix_ranges():
    impl = _impl(attention.PallasBatchedRPAAttentionBackendImpl)
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=_vllm_config()):
        assert impl.mm_prefix_unsupported_reason() is None
    # A layer whose KV is replicated over DCP still runs batched RPA.
    replicated = _impl(
        attention.PallasBatchedRPAAttentionBackendImpl, kv_replicated_over_dcp=True
    )
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=_vllm_config(dcp=2)):
        assert replicated.mm_prefix_unsupported_reason() is None
    assert attention.PallasBatchedRPAAttentionBackend.supports_mm_prefix()


@pytest.mark.parametrize(
    ("impl", "vllm_config"),
    [
        (_impl(attention.PallasAttentionBackendImpl), _vllm_config()),
        (
            _impl(attention.PallasBatchedRPAAttentionBackendImpl, head_size=64),
            _vllm_config(),
        ),
        (
            _impl(
                attention.PallasBatchedRPAAttentionBackendImpl, use_causal_mask=False
            ),
            _vllm_config(),
        ),
        (
            _impl(
                attention.PallasBatchedRPAAttentionBackendImpl,
                kernel_entry=attention._pallas_rpa_kernel_local,
            ),
            _vllm_config(),
        ),
        (_impl(attention.PallasBatchedRPAAttentionBackendImpl), _vllm_config(pcp=2)),
        (_impl(attention.PallasBatchedRPAAttentionBackendImpl), _vllm_config(dcp=2)),
    ],
    ids=["rpa_v3", "hd64", "non_causal", "local_draft", "pcp", "dcp"],
)
def test_other_layers_cannot_read_mm_prefix_ranges(impl, vllm_config):
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=vllm_config):
        assert impl.mm_prefix_unsupported_reason() is not None
        impl.use_mm_prefix = True
        with pytest.raises(NotImplementedError, match="mm_prefix"):
            impl.initialize_kernel(SimpleNamespace())
    assert not attention.PallasAttentionBackend.supports_mm_prefix()


@pytest.mark.parametrize(
    ("backend", "use_mm_prefix", "warns"),
    [
        ("FLASH_ATTN", True, True),
        ("FLASH_ATTN", False, False),
        ("CUSTOM", True, False),
    ],
)
def test_backend_without_mm_prefix_support_warns(
    monkeypatch, backend, use_mm_prefix, warns
):
    warnings: list[str] = []
    monkeypatch.setattr(
        tpu_platform.logger,
        "warning_once",
        lambda msg, *args: warnings.append(msg % args),
    )
    selector = AttentionSelectorConfig(
        head_size=128,
        dtype=torch.bfloat16,
        kv_cache_dtype=None,
        block_size=None,
        use_mm_prefix=use_mm_prefix,
    )
    tpu_platform.TpuPlatform.get_attn_backend_cls(
        AttentionBackendEnum[backend], selector
    )
    assert any("mm_prefix" in warning for warning in warnings) == warns
