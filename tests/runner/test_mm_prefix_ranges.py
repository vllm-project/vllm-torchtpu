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
"""mm_prefix: which image/video spans the runner stages for a prefill step,
which attention layers can read them, and the warning when the backend cannot."""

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
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

_MAX_REQS = 4
_MAX_RANGES = 3


def _feature(offset, length, modality="image"):
    return SimpleNamespace(
        modality=modality, mm_position=PlaceholderRange(offset=offset, length=length)
    )


def _runner(features_per_req, num_computed, *, clamp=False, sliding_window=None):
    """A stand-in holding only what `_fill_mm_prefix_ranges` reads."""
    num_reqs = len(features_per_req)
    runner = SimpleNamespace(
        _mm_prefix_ranges_cpu=torch.zeros(
            (_MAX_REQS, _MAX_RANGES, 2), dtype=torch.int32
        ),
        _mm_prefix_empty_ranges={},
        device="cpu",
        input_batch=SimpleNamespace(
            req_ids=[f"req{i}" for i in range(num_reqs)],
            num_computed_tokens_cpu=np.array(num_computed, dtype=np.int32),
        ),
        requests={
            f"req{i}": SimpleNamespace(mm_features=features)
            for i, features in enumerate(features_per_req)
        },
        seq_lens_np=np.zeros(_MAX_REQS, dtype=np.int32),
        model=SimpleNamespace(),
        model_config=SimpleNamespace(
            get_sliding_window=lambda: sliding_window,
            hf_text_config=SimpleNamespace(),
        ),
        _mm_prefix_clamps_sliding_window=lambda: clamp,
    )
    return runner


def _fill(runner, num_scheduled, start_index=0):
    num_scheduled = np.array(num_scheduled, dtype=np.int32)
    num_reqs = len(num_scheduled)
    runner.seq_lens_np[:num_reqs] = (
        runner.input_batch.num_computed_tokens_cpu[start_index : start_index + num_reqs]
        + num_scheduled
    )
    TPUModelRunner._fill_mm_prefix_ranges(runner, start_index, num_scheduled)
    return runner._mm_prefix_ranges_cpu.tolist()


def test_spans_of_this_step_are_staged_sorted_per_request():
    runner = _runner(
        [
            # Out of order, with an audio item that is never bidirectional.
            [_feature(40, 10), _feature(4, 16), _feature(60, 5, modality="audio")],
            [],
            [_feature(0, 8)],
        ],
        num_computed=[0, 0, 0],
    )
    assert _fill(runner, [100, 50, 8]) == [
        [[4, 19], [40, 49], [-1, -1]],
        [[-1, -1]] * 3,
        [[0, 7], [-1, -1], [-1, -1]],
        [[-1, -1]] * 3,
    ]


def test_spans_outside_this_step_are_dropped():
    # Tokens [50, 80) are prefilled: the first span is already in the cache and
    # the last is not reached yet, so neither changes what this step attends to.
    runner = _runner([[_feature(10, 20), _feature(55, 10), _feature(90, 10)]], [50])
    assert _fill(runner, [30])[0] == [[55, 64], [-1, -1], [-1, -1]]


def test_span_is_clamped_to_the_tokens_in_the_cache():
    # A span that runs past this step's last token (79) ends there.
    runner = _runner([[_feature(70, 30)]], [50])
    assert _fill(runner, [30])[0] == [[70, 79], [-1, -1], [-1, -1]]


def test_single_token_steps_stage_nothing():
    # Decode, or a one-token prefill: there is no later key to attend to.
    runner = _runner([[_feature(4, 16)], [_feature(4, 16)]], [30, 4])
    assert _fill(runner, [1, 1]) == [[[-1, -1]] * 3] * _MAX_REQS


def test_earlier_step_is_cleared():
    runner = _runner([[_feature(4, 16)]], [0])
    assert _fill(runner, [30])[0][0] == [4, 19]
    runner.input_batch.num_computed_tokens_cpu[0] = 30
    assert _fill(runner, [1]) == [[[-1, -1]] * 3] * _MAX_REQS


def test_rows_follow_the_chunk_start_index():
    runner = _runner([[_feature(4, 16)], [_feature(8, 8)]], [0, 0])
    assert _fill(runner, [40], start_index=1)[0] == [[8, 15], [-1, -1], [-1, -1]]


def test_spans_past_the_capacity_stay_causal():
    features = [_feature(10 * i, 5) for i in range(_MAX_RANGES + 2)]
    runner = _runner([features], [0])
    assert _fill(runner, [100])[0] == [[0, 4], [10, 14], [20, 24]]


@pytest.mark.parametrize(("clamp", "kept"), [(False, [-1, -1]), (True, [0, 39])])
def test_span_longer_than_the_sliding_window(clamp, kept):
    # A model that does not clamp drops the span; one that does (Gemma 4)
    # keeps it and lets the kernel's sliding window bound it.
    runner = _runner([[_feature(0, 40)]], [0], clamp=clamp, sliding_window=32)
    assert _fill(runner, [64])[0][0] == kept


def test_empty_ranges_are_uploaded_once_per_bucket():
    runner = _runner([[]], [0])
    first = TPUModelRunner._empty_mm_prefix_ranges(runner, 8)
    assert first.shape == (8, _MAX_RANGES, 2) and first.dtype == torch.int32
    assert (first == -1).all()
    assert TPUModelRunner._empty_mm_prefix_ranges(runner, 8) is first
    runner._mm_prefix_ranges_cpu = None
    assert TPUModelRunner._empty_mm_prefix_ranges(runner, 16) is None


def _impl(cls, *, head_size=128, use_causal_mask=True, kernel_entry=None):
    impl = cls.__new__(cls)
    impl.head_size = head_size
    impl.use_causal_mask = use_causal_mask
    if kernel_entry is not None:
        impl._kernel_entry = kernel_entry
    return impl


def _vllm_config(pcp=1, dcp=1):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp
        )
    )


def test_batched_rpa_layer_can_read_mm_prefix_ranges():
    impl = _impl(attention.PallasBatchedRPAAttentionBackendImpl)
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=_vllm_config()):
        assert impl.mm_prefix_unsupported_reason() is None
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
            # A replicated draft that the runner rebinds to the local kernel.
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
        impl.mm_prefix_max_ranges = 4
        with pytest.raises(NotImplementedError, match="mm_prefix"):
            impl.initialize_kernel(SimpleNamespace())
    assert not attention.PallasAttentionBackend.supports_mm_prefix()


def test_mm_prefix_ranges_become_the_last_kernel_operand():
    seen = {}

    def kernel(*args, **kwargs):
        seen["args"], seen["kwargs"] = args, kwargs
        return "kv_cache", "out"

    wrapped = attention._with_mm_prefix_ranges(kernel)
    assert wrapped(*range(9), "ranges") == ("kv_cache", "out")
    assert seen == {
        "args": tuple(range(9)),
        "kwargs": {"mm_prefix_ranges": "ranges"},
    }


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
    warnings = []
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
