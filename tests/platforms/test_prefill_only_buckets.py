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
"""additional_config prefill_only_buckets: the token buckets of a kv_producer."""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.platforms import prefill_only_buckets as pob
from vllm_torchtpu.platforms import tpu_platform
from vllm_torchtpu.runner.tpu_runner import _get_padded_token_len

# The MiniMax AgentX ladder: 16..8192 plus TPU_TOKEN_BUCKET_EXTRA
# 4,8,24,48,96,384,3072.
LADDER = [
    4,
    8,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    256,
    384,
    512,
    1024,
    2048,
    3072,
    4096,
    8192,
]


def _config(value, kv_role="kv_producer", sizes=LADDER, has_key=True):
    additional = {pob.KEY: value} if has_key else {}
    return SimpleNamespace(
        additional_config=additional,
        kv_transfer_config=None
        if kv_role is None
        else SimpleNamespace(kv_role=kv_role),
        compilation_config=SimpleNamespace(compile_sizes=list(sizes)),
    )


class TestSelect:
    def test_default_drops_below_128(self):
        kept, dropped = pob.select(LADDER, pob.DEFAULT_MIN_TOKENS)
        assert dropped == [4, 8, 16, 24, 32, 48, 64, 96]
        assert kept == [128, 256, 384, 512, 1024, 2048, 3072, 4096, 8192]

    def test_floor_is_the_smallest_bucket_at_or_above_min(self):
        kept, dropped = pob.select([16, 32, 64, 256, 1024], 100)
        assert kept == [256, 1024]
        assert dropped == [16, 32, 64]

    def test_largest_bucket_always_stays(self):
        kept, _ = pob.select([16, 32, 64], 4096, frozenset({64}))
        assert kept == [64]

    def test_extra_drops(self):
        kept, dropped = pob.select(LADDER, 128, frozenset({384, 3072, 8192}))
        assert 384 not in kept and 3072 not in kept
        assert kept[-1] == 8192
        assert dropped == [4, 8, 16, 24, 32, 48, 64, 96, 384, 3072]

    def test_every_step_still_fits(self):
        kept, _ = pob.select(LADDER, 128)
        for n in range(1, 8193):
            assert _get_padded_token_len(kept, n) >= n


class TestParse:
    @pytest.mark.parametrize("value", [None, False, 0])
    def test_off(self, value):
        assert pob.parse(value) is None

    def test_forms(self):
        assert pob.parse(True) == (128, frozenset())
        assert pob.parse(256) == (256, frozenset())
        assert pob.parse({"min_tokens": 64, "drop": [3072]}) == (64, frozenset({3072}))

    @pytest.mark.parametrize("value", ["yes", {"min": 1}, {"min_tokens": 0}])
    def test_rejects(self, value):
        with pytest.raises(ValueError):
            pob.parse(value)


class TestApply:
    def test_default_off_leaves_compile_sizes(self):
        cfg = _config(None, has_key=False)
        tpu_platform._apply_prefill_only_buckets(cfg)
        assert cfg.compilation_config.compile_sizes == LADDER
        cfg = _config(False)
        tpu_platform._apply_prefill_only_buckets(cfg)
        assert cfg.compilation_config.compile_sizes == LADDER

    @pytest.mark.parametrize("role", [None, "kv_consumer", "kv_both"])
    def test_only_a_kv_producer(self, role):
        cfg = _config(True, kv_role=role)
        tpu_platform._apply_prefill_only_buckets(cfg)
        assert cfg.compilation_config.compile_sizes == LADDER
        assert not pob.enabled(cfg)

    def test_kv_producer(self):
        cfg = _config(True)
        tpu_platform._apply_prefill_only_buckets(cfg)
        assert cfg.compilation_config.compile_sizes == [
            128,
            256,
            384,
            512,
            1024,
            2048,
            3072,
            4096,
            8192,
        ]
        assert pob.enabled(cfg)

    def test_non_dict_additional_config(self):
        cfg = _config(True)
        cfg.additional_config = None
        tpu_platform._apply_prefill_only_buckets(cfg)
        assert cfg.compilation_config.compile_sizes == LADDER


class TestVerifyRowsFits:
    """A DSpark PD producer with the key on compiles no coarse-pad verify
    fits; everything else is unchanged."""

    def _runner(self, producer, key):
        from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

        runner = TPUModelRunner.__new__(TPUModelRunner)
        runner._spec_verify_coarse_pad = True
        runner._is_dspark_pd_producer = producer
        runner.vllm_config = _config(True if key else None, has_key=key)
        return runner

    def test_producer_with_key_skips(self):
        assert self._runner(True, True)._verify_rows_fits() == []

    def test_without_key_reaches_the_fits(self):
        runner = self._runner(True, False)
        runner.speculative_config = None
        # Past the new guard: the old path asserts a speculative config.
        with pytest.raises(AssertionError):
            runner._verify_rows_fits()


# Tests carried from the decode tree.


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
