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
"""Decode-only token buckets: which bucket, and how mixed steps skip it."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from vllm_torchtpu.layers.core.sequence_layout import AllSequenceLayoutPlanner
from vllm_torchtpu.runner.decode_only_buckets import KEY, decode_only_token_bucket


def _config(
    *,
    enabled=True,
    compile_sizes=(16, 32, 64, 8192),
    max_num_seqs=32,
    dp=1,
    pp=1,
    pcp=1,
    speculative_config=None,
):
    return SimpleNamespace(
        additional_config={KEY: enabled},
        parallel_config=SimpleNamespace(
            data_parallel_size=dp,
            pipeline_parallel_size=pp,
            prefill_context_parallel_size=pcp,
        ),
        speculative_config=speculative_config,
        compilation_config=SimpleNamespace(compile_sizes=list(compile_sizes)),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
    )


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, 32),
        ({"max_num_seqs": 33}, 64),
        ({"max_num_seqs": 4}, 16),  # the runner holds at least 8 request rows
        ({"enabled": False}, None),
        ({"dp": 2}, None),
        ({"pp": 2}, None),
        ({"pcp": 2}, None),
        ({"speculative_config": object()}, None),
        ({"compile_sizes": (16, 32)}, None),  # no bucket to pad mixed steps to
        ({"max_num_seqs": 9000}, None),
    ],
)
def test_decode_only_token_bucket(overrides, expected):
    assert decode_only_token_bucket(_config(**overrides)) == expected


def test_decode_only_token_bucket_is_off_by_default():
    config = _config()
    config.additional_config = {}
    assert decode_only_token_bucket(config) is None


def test_decode_only_token_bucket_rejects_a_non_bool():
    with pytest.raises(ValueError, match=KEY):
        decode_only_token_bucket(_config(enabled="yes"))


@pytest.mark.parametrize(
    ("decode_only_bucket", "scheduled", "expected"),
    [
        (32, [1] * 32, 32),  # a full decode batch keeps the decode bucket
        (32, [1] * 5, 16),
        (32, [1] * 4 + [3], 64),  # mixed: past the decode-only bucket
        (32, [7], 64),
        (32, [1] * 31 + [100], 256),
        (None, [1] * 4 + [3], 16),
    ],
)
def test_mixed_steps_are_padded_past_the_decode_only_bucket(
    decode_only_bucket, scheduled, expected
):
    runner = SimpleNamespace(
        num_tokens_paddings=[16, 32, 64, 128, 256],
        _decode_only_token_bucket=decode_only_bucket,
        _dp_target_bucket=None,
    )
    per_req = np.asarray(scheduled, dtype=np.int32)
    planner = AllSequenceLayoutPlanner()
    plan = planner.prepare_real(
        runner=runner,
        scheduler_output=None,
        start_index=0,
        num_reqs=len(scheduled),
        num_scheduled_tokens_per_req=per_req,
        total_num_scheduled_tokens=int(per_req.sum()),
        use_max_model_len=False,
        target_num_reqs=32,
        padded_num_reqs=32,
    )
    assert plan.local_padded_num_tokens == expected
    assert plan.local_num_tokens == int(per_req.sum())
    assert (
        planner.padded_num_tokens(
            runner=runner,
            scheduler_output=None,
            start_index=0,
            num_scheduled_tokens_per_req=per_req,
        )
        == expected
    )
