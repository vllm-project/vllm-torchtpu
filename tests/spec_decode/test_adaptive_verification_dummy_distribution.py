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
"""Unit tests for decode-shaped adaptive-verification _dummy_run request_distribution."""

import ast
from pathlib import Path
from typing import Sequence

import pytest

_TPU_RUNNER_PATH = (
    Path(__file__).resolve().parents[2]
    / "src/vllm_torchtpu/runner/tpu_runner.py"
)


def _load_profile_decode_request_distribution():
    """Extract and exec _profile_decode_request_distribution without heavy torch/vllm deps."""
    src = _TPU_RUNNER_PATH.read_text()
    tree = ast.parse(src)
    fn_node = next(
        (
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and n.name == "_profile_decode_request_distribution"
        ),
        None,
    )
    assert fn_node is not None, "_profile_decode_request_distribution missing in tpu_runner.py"
    ns = {"Sequence": Sequence}
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(_TPU_RUNNER_PATH), "exec"), ns)
    return ns["_profile_decode_request_distribution"], src


def test_batched_rpa_decode_windows_route_to_rpad():
    """Ergo batched_rpa (reorder_batch_threshold=9, static_verify_q_len=0) puts q=1..9 in RPAd."""
    fn, _ = _load_profile_decode_request_distribution()
    # Full K=8 verify step (q=9) and trimmed steps (q=2..8) all route to RPAd segment 0
    for q_lens in (
        [1] * 16,
        [2, 2, 1, 1],
        [5, 5, 4, 4],
        [9] * 64,
        [9, 8, 7, 6, 5, 4, 3, 2, 1],
    ):
        n = len(q_lens)
        assert fn(q_lens, n, reorder_batch_threshold=9, static_verify_q_len=0) == [
            n,
            n,
            n,
        ]


def test_batched_rpa_mixed_query_lens_splits_decode_and_mixed():
    """Queries above reorder_batch_threshold remain in the mixed (RPAm) segment."""
    fn, _ = _load_profile_decode_request_distribution()
    q_lens = [1, 5, 9, 10, 128]
    assert fn(q_lens, len(q_lens), reorder_batch_threshold=9, static_verify_q_len=0) == [
        3,
        3,
        5,
    ]


@pytest.mark.parametrize("threshold", [None, 0, 1])
def test_non_batched_rpa_preserves_legacy_static_verify_behavior(threshold):
    """When reorder_batch_threshold is None or <= 1, keep exact (single, single+static, total)."""
    fn, _ = _load_profile_decode_request_distribution()
    q_lens = [1, 1, 5, 5, 3]
    # static_verify_q_len=5 (e.g. deepseek_v4): 2 single, 2 static, 1 partial
    assert fn(
        q_lens, len(q_lens), reorder_batch_threshold=threshold, static_verify_q_len=5
    ) == [2, 4, 5]
    # static_verify_q_len=0: 2 single, 0 static, 3 partial
    assert fn(
        q_lens, len(q_lens), reorder_batch_threshold=threshold, static_verify_q_len=0
    ) == [2, 2, 5]


def test_tpu_runner_dummy_run_wires_helper_and_sorts_decode_first():
    """Confirm _dummy_run calls _profile_decode_request_distribution and orders q<=threshold first."""
    _, src = _load_profile_decode_request_distribution()
    assert "distribution = _profile_decode_request_distribution(" in src
    assert "profile_query_lens.sort(" in src
    assert "self.reorder_batch_threshold is not None" in src


def test_spec_warmup_sampling_params_wiring():
    """Confirm SPEC_WARMUP uses _spec_warmup_sampling_params (TPU_SPEC_WARMUP_TOP_P)."""
    _, src = _load_profile_decode_request_distribution()
    assert "def _spec_warmup_sampling_params(" in src
    assert "TPU_SPEC_WARMUP_TOP_P" in src
    assert src.count("_spec_warmup_sampling_params(greedy)") == 2


def test_sample_tokens_has_torch_no_grad_decorator():
    """Confirm sample_tokens is decorated with @torch.no_grad() to match _precompile_timed."""
    _, src = _load_profile_decode_request_distribution()
    assert "    @torch.no_grad()\n    def sample_tokens(" in src

