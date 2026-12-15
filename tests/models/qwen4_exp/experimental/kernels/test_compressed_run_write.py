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
"""Run-based compressed-key writer (interpret mode): the same pool as
write_compressed's tiled / per-pair kernels."""

import jax
import numpy as np
import pytest

from tests.models.qwen4_exp.experimental.ci_params import ci_cases
from tests.models.qwen4_exp.experimental.kernels.qsa_step_harness import (  # noqa: F401 (fixture)
    LAYOUTS,
    interpret,
    make_step,
    raw,
    run,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels import (
    compressed_write,
    pooled_qsa,
)

CASES = {
    # MTP verify and plain decode steps (the per-pair path without the flag).
    "verify": ([4, 4, 4, 0, 4, 4, 0, 4], [37, 0, 509, 0, 1022, 6, 0, 2]),
    "decode": ([1] * 8, [0, 1, 2, 3, 4, 7, 511, 1023]),
    "ragged": ([2, 4, 1, 3], [510, 3, 8, 126]),
    # Prefill-sized mixed chunks (the tiled path without the flag): requests
    # misaligned against their contexts, crossing pages, plus decode rows.
    "prefill_mixed": ([250, 4, 4, 126], [3, 509, 0, 1001]),
    "prefill_aligned": ([256, 128], [0, 512]),
}


def written(monkeypatch, run_write, args, options):
    monkeypatch.setitem(
        pooled_qsa._OPTIONS, "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE", run_write
    )
    monkeypatch.setattr(pooled_qsa, "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE_MIN_TOKENS", 0)
    jax.clear_caches()
    pool, _, _ = run(args, **options)
    return raw(pool)


@pytest.mark.parametrize(
    "layout",
    ci_cases(["fp8_paired_slot1_packed_k", "fp8_whole_rows", "bf16_whole_rows"]),
)
# One per-pair (verify) and one tiled (prefill) step in the PR CPU step.
@pytest.mark.parametrize("case", ci_cases(sorted(CASES), "verify", "prefill_aligned"))
def test_run_writer_matches_write_compressed(
    interpret,  # noqa: F811
    monkeypatch,
    case,
    layout,
):
    dtype, options = LAYOUTS[layout]
    query_lens, contexts = CASES[case]
    args = make_step(np.random.default_rng(5), query_lens, contexts, dtype)
    options = {**options, "max_query_len": max(query_lens)}
    expected = written(monkeypatch, False, args, options)
    got = written(monkeypatch, True, args, options)
    np.testing.assert_array_equal(got, expected)


def test_capacity_bounds_the_writers():
    # Every request of n tokens touches at most n // (2 * ratio) + 2 pairs.
    for tokens, requests in ((8192, 33), (32, 8), (8, 8)):
        cap = compressed_write.writer_capacity(tokens, requests, 4)
        assert cap >= tokens // 8 + 2 * requests and cap % 8 == 0
