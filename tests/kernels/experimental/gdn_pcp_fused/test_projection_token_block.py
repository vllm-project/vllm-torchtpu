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
"""CPU checks for the fused PCP projection's token block (TPU_GDN_PCP_PROJ_TB)."""

import pytest

from vllm_torchtpu.kernels.experimental.gdn_pcp_fused import pcp_wrapper

block = pcp_wrapper._projection_token_block_size


@pytest.fixture(autouse=True)
def _fresh_log_cache():
    pcp_wrapper._log_projection_token_block.cache_clear()
    yield


@pytest.mark.parametrize("requested", [0, 256])
def test_unset_or_default_keeps_two_chunks(requested):
    assert block(3072, 128, requested) == 256


@pytest.mark.parametrize(
    ("local_tokens", "chunk", "requested"),
    [(3072, 128, 512), (3072, 128, 1024), (6144, 128, 512), (512, 64, 512)],
)
def test_valid_request_is_used(local_tokens, chunk, requested):
    assert block(local_tokens, chunk, requested) == requested


@pytest.mark.parametrize(
    ("local_tokens", "chunk", "requested"),
    [
        (384, 128, 512),  # does not divide the local tokens
        (2560, 128, 1024),  # does not divide the local tokens
        (3072, 128, 192),  # not a multiple of the communication chunk
    ],
)
def test_invalid_request_falls_back_to_default(local_tokens, chunk, requested):
    assert block(local_tokens, chunk, requested) == 2 * chunk


class _RecordingLogger:
    def __init__(self):
        self.calls = []

    def info(self, *args):
        self.calls.append("info")

    def warning(self, *args):
        self.calls.append("warning")


def test_fallback_and_use_are_logged_once_per_shape(monkeypatch):
    rec = _RecordingLogger()
    monkeypatch.setattr(pcp_wrapper, "logger", rec)
    block(384, 128, 512)
    block(384, 128, 512)
    block(3072, 128, 512)
    block(3072, 128, 0)
    assert rec.calls == ["warning", "info"]
