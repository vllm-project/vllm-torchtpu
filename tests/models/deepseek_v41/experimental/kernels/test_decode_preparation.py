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
"""CPU guards and interpret-mode parity tests for decode preparation."""

from unittest.mock import Mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.deepseek_v41.experimental.kernels import (
    decode_preparation as prep,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.csa2 import (
    cache,
    paged_swa,
)


@pytest.fixture
def policy_logger(monkeypatch):
    logger = Mock(spec=["warning_once"])
    monkeypatch.setattr(prep, "logger", logger)
    return logger


@pytest.fixture
def tpu(monkeypatch):
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(prep, "get_tpu_version", lambda: 7)


BUCKETS = frozenset({96, 288})


def test_admit_auto_warns_on_decode_miss(tpu, policy_logger):
    assert prep.admit("r", tokens=288, buckets=BUCKETS)
    policy_logger.warning_once.assert_not_called()
    assert not prep.admit("r", tokens=128, buckets=BUCKETS)
    policy_logger.warning_once.assert_called_once()
    assert policy_logger.warning_once.call_args.args[1:] == (
        "r",
        "128 is not a measured bucket [96, 288]",
    )


@pytest.mark.parametrize("mode", ["auto", "require"])
@pytest.mark.parametrize("problem", [None, "page size 32"])
def test_admit_prefill_sized_is_silent(tpu, policy_logger, mode, problem):
    assert not prep.admit("r", problem, tokens=4096, buckets=BUCKETS, mode=mode)
    assert not prep.admit(
        "r", problem, tokens=(4096, 16), buckets=prep.MAIN_RECORD_BATCHES, mode=mode
    )
    policy_logger.warning_once.assert_not_called()


def test_main_records_require_rejects_unmeasured_tpu(tpu, monkeypatch):
    monkeypatch.setattr(prep, "get_tpu_version", lambda: 6)
    with (
        jax.disable_jit(),
        pytest.raises(NotImplementedError, match="main_records.*v6"),
    ):
        cache.prepare_main_records(
            jnp.zeros((96, 512), jnp.int32),
            jnp.zeros((16, 1), jnp.int32),
            jnp.arange(17, dtype=jnp.int32) * 6,
            page_size=128,
            fusion_mode="require",
        )


def test_admit_require_raises_with_reason(tpu):
    with pytest.raises(NotImplementedError, match="'r'.*page size 32"):
        prep.admit("r", "page size 32", tokens=288, buckets=BUCKETS, mode="require")
    with pytest.raises(NotImplementedError, match="128 is not a measured bucket"):
        prep.admit("r", tokens=128, buckets=BUCKETS, mode="require")


def test_admit_report_false_never_raises(tpu):
    assert not prep.admit(
        "r", tokens=128, buckets=BUCKETS, report=False, mode="require"
    )


def test_admit_off_and_cpu_take_native(tpu, monkeypatch):
    assert not prep.admit("r", tokens=288, buckets=BUCKETS, mode="off")
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    assert not prep.admit("r", tokens=128, buckets=BUCKETS, mode="require")


def test_admit_tuple_buckets(tpu, policy_logger):
    buckets = prep.MAIN_RECORD_BATCHES
    assert prep.admit("swa", tokens=(288, 48), buckets=buckets)
    assert not prep.admit("swa", tokens=(288, 16), buckets=buckets)
    assert not prep.admit("swa", tokens=(1024, 48), buckets=buckets)


def test_tpu_version_problem(tpu, monkeypatch):
    assert prep.tpu_version_problem() is None
    monkeypatch.setattr(prep, "get_tpu_version", lambda: 6)
    assert "v6" in prep.tpu_version_problem()


@pytest.mark.parametrize(
    "starts,tokens,expected",
    [
        ([0, 0, 5, 11, 12], 15, [1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3]),
        ([0, 0, 0], 4, [1, 1, 1, 1]),
        ([0, 3], 5, [0, 0, 0, 0, 0]),
        ([2, 4, 7], 6, [0, 0, 1, 1, 1, 1]),
    ],
)
def test_token_request_ids_matches_reference(starts, tokens, expected):
    got = prep.token_request_ids(jnp.array(starts, jnp.int32), tokens)
    np.testing.assert_array_equal(np.asarray(got), np.array(expected, np.int32))


@pytest.mark.parametrize("tokens", sorted(prep.SWA_PACK_TOKENS))
@pytest.mark.parametrize("case", ["unique", "pairs", "invalid", "shuffled"])
def test_swa_word_pool_pack_matches_native(tokens, case):
    capacity, padded = 4096, -(-tokens // 256) * 256
    rng = np.random.default_rng(tokens)
    records = np.arange(64, 64 + 2 * tokens, 2, dtype=np.int32)
    if case == "pairs":
        records = 64 + np.arange(tokens, dtype=np.int32)
    elif case == "invalid":
        records[::5] = -1
        records[1::7] = 3  # null page
        records[2::11] = capacity
    elif case == "shuffled":
        records = 64 + rng.permutation(tokens).astype(np.int32)
    bits = rng.integers(0, 1 << 16, (tokens, 512), dtype=np.uint16)
    values = jnp.asarray(bits.view(jnp.bfloat16))
    records = jnp.asarray(records)

    fused = prep.swa_word_pool_pack(
        records, values, capacity=capacity, padded=padded, interpret=True
    )
    assert fused[2].shape == (padded, 128)
    fused = (fused[0], fused[1], jnp.tile(fused[2], (4, 1)))
    fused = tuple(
        np.asarray(x).reshape(4, padded, -1).swapaxes(0, 1).reshape(4 * padded, -1)
        for x in fused
    )
    ids, words, masks = paged_swa._pack_native(records, values, capacity, 64)
    pad = 4 * padded - ids.size
    native = (
        jnp.pad(ids, (0, pad), constant_values=-1),
        jnp.pad(words, ((0, pad), (0, 0))),
        jnp.pad(masks, ((0, pad), (0, 0))),
    )
    keep = np.asarray(native[0]) >= 0
    np.testing.assert_array_equal(fused[0].reshape(-1), np.asarray(native[0]))
    for got, want in zip(fused[1:], native[1:]):
        np.testing.assert_array_equal(got[keep], np.asarray(want)[keep])
