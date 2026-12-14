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
"""Unit tests for prefill-only token bucket selection (`prefill_only_buckets`)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_torchtpu.platforms import prefill_only_buckets as pob


def _cfg(role: str | None, additional: dict | None):
    transfer = None if role is None else SimpleNamespace(kv_role=role)
    return SimpleNamespace(kv_transfer_config=transfer, additional_config=additional)


def test_parse_variants_and_errors():
    assert pob.parse(None) is None
    assert pob.parse(False) is None
    assert pob.parse(0) is None
    assert pob.parse(True) == (pob.DEFAULT_MIN_TOKENS, frozenset())
    assert pob.parse(256) == (256, frozenset())
    assert pob.parse({"min_tokens": 256, "drop": [512, 1024]}) == (
        256,
        frozenset({512, 1024}),
    )
    with pytest.raises(ValueError, match="unknown keys"):
        pob.parse({"min_tokens": 256, "extra": 1})
    with pytest.raises(ValueError, match="min_tokens"):
        pob.parse({"min_tokens": 0})
    with pytest.raises(ValueError):
        pob.parse("bad")


def test_config_applies_only_to_kv_producer():
    assert pob.config(_cfg("kv_producer", {pob.KEY: 256})) == (256, frozenset())
    assert pob.enabled(_cfg("kv_producer", {pob.KEY: 256})) is True
    assert pob.config(_cfg("kv_consumer", {pob.KEY: 256})) is None
    assert pob.config(_cfg("kv_both", {pob.KEY: 256})) is None
    assert pob.config(_cfg(None, {pob.KEY: 256})) is None
    assert pob.config(_cfg("kv_producer", {})) is None


def test_select_keeps_largest_and_drops_small_and_explicit():
    buckets = [1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    kept, dropped = pob.select(buckets, 256)
    assert kept == [256, 512, 1024, 2048, 4096, 8192]
    assert dropped == [1, 8, 16, 32, 64, 128]

    # Explicit drop cannot remove the largest bucket.
    kept2, dropped2 = pob.select(buckets, 256, frozenset({512, 8192}))
    assert kept2 == [256, 1024, 2048, 4096, 8192]
    assert dropped2 == [1, 8, 16, 32, 64, 128, 512]
