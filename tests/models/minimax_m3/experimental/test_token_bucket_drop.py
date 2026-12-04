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
"""TPU_TOKEN_BUCKET_DROP: the MiniMax config hook drops token buckets from
the platform's default compile sizes, keeping the largest."""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.models.minimax_m3.experimental import hooks
from vllm_torchtpu.platforms import tpu_platform

DEFAULT = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]


def _config(compile_sizes=None):
    return SimpleNamespace(
        compilation_config=SimpleNamespace(compile_sizes=compile_sizes)
    )


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    monkeypatch.setattr(tpu_platform, "default_compile_sizes", lambda c: DEFAULT)


@pytest.mark.parametrize(
    "env,want",
    [
        ("1024:2048", [16, 32, 64, 128, 256, 512, 4096, 8192]),
        ("1024,8192", [16, 32, 64, 128, 256, 512, 2048, 4096, 8192]),
        ("", None),
    ],
)
def test_drop(monkeypatch, env, want):
    monkeypatch.setenv("TPU_TOKEN_BUCKET_DROP", env)
    config = _config()
    hooks._drop_token_buckets(config)
    assert config.compilation_config.compile_sizes == want


def test_explicit_compile_sizes_untouched(monkeypatch):
    monkeypatch.setenv("TPU_TOKEN_BUCKET_DROP", "1024")
    config = _config([16, 1024])
    hooks._drop_token_buckets(config)
    assert config.compilation_config.compile_sizes == [16, 1024]
