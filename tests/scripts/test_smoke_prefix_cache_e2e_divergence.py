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
"""Unit tests for scripts/vllm/integration/smoke_prefix_cache_e2e_divergence.py."""

import contextlib
import importlib.util
import io
import json
import os
import pathlib
import unittest
from unittest import mock

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "scripts"
    / "vllm"
    / "integration"
    / "smoke_prefix_cache_e2e_divergence.py"
)
_spec = importlib.util.spec_from_file_location(
    "smoke_prefix_cache_e2e_divergence", _SCRIPT
)
assert _spec is not None and _spec.loader is not None
smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smoke)


def _chat_result(
    *,
    text: str = "3549",
    token_ids: list[int] | None = None,
    cached_tokens: int = 0,
    logprob: float = -0.01,
    include_logprobs: bool = True,
) -> dict:
    if token_ids is None:
        token_ids = [18, 20, 19, 24]
    logprobs = (
        [{"token": "3", "logprob": logprob}, {"token": "5", "logprob": -0.001}]
        if include_logprobs
        else []
    )
    return {
        "status": 200,
        "elapsed_s": 0.1,
        "finish": "stop",
        "text": text,
        "prompt_tokens": 3678,
        "completion_tokens": len(token_ids),
        "cached_tokens": cached_tokens,
        "token_ids": token_ids,
        "logprobs": logprobs,
    }


def _pairs_from_diffs(
    diffs: list[float],
    *,
    cached_tokens: list[int] | None = None,
    base_logprob: float = -0.02,
) -> list[dict]:
    responses: list[dict] = []
    for index, diff in enumerate(diffs):
        warm_cached = 3200 if cached_tokens is None else cached_tokens[index]
        responses.append(_chat_result(cached_tokens=0, logprob=base_logprob))
        responses.append(
            _chat_result(cached_tokens=warm_cached, logprob=base_logprob + diff)
        )
    return responses


def _extract_summary(stdout: str) -> dict | None:
    prefix = "PREFIX_E2E_DIVERGENCE_SUMMARY "
    for line in stdout.splitlines():
        if line.startswith(prefix):
            return json.loads(line[len(prefix) :])
    return None


class TestSmokePrefixCacheE2EDivergence(unittest.TestCase):
    """Per-attempt and median logprob gating in smoke_prefix_cache_e2e_divergence."""

    def _run_main(self, argv: list[str], responses: list[dict]) -> tuple[int, str, int]:
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("PREFIX_E2E_DIVERGENCE_")
        }
        buf = io.StringIO()
        with (
            mock.patch.dict(os.environ, clean_env, clear=True),
            mock.patch.object(smoke, "chat", side_effect=responses) as chat_mock,
            contextlib.redirect_stdout(buf),
        ):
            rc = smoke.main(argv)
        return rc, buf.getvalue(), chat_mock.call_count

    def test_default_without_median_atol_keeps_per_attempt_gate(self) -> None:
        responses = _pairs_from_diffs([0.0002, 0.0005, 0.0015, 0.0001])
        rc, out, calls = self._run_main(
            ["--attempts", "4", "--run-id", "default-fail"], responses
        )
        self.assertEqual(rc, 1)
        self.assertEqual(calls, 6)
        self.assertIn("PREFIX_E2E_DIVERGENCE_BUG_CONFIRMED 1", out)
        self.assertIsNone(_extract_summary(out))

        ok_responses = _pairs_from_diffs([0.0002, 0.0005, 0.0009, 0.0001])
        rc, out, calls = self._run_main(
            ["--attempts", "4", "--run-id", "default-ok"], ok_responses
        )
        self.assertEqual(rc, 0)
        self.assertEqual(calls, 8)
        summary = _extract_summary(out)
        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertIsNone(summary["logprob_median_atol"])
        self.assertTrue(summary["logprob_median_equal"])
        self.assertIn("PREFIX_E2E_DIVERGENCE_OK 1", out)

    def test_isolated_tail_outlier_passes_when_median_within_limit(self) -> None:
        diffs = [0.01365, 0.0019, 0.0021, 0.0014, 0.0031, 0.0025, 0.0009, 0.0017]
        rc, out, calls = self._run_main(
            [
                "--attempts",
                "8",
                "--logprob-atol",
                "3e-2",
                "--logprob-median-atol",
                "1e-2",
                "--run-id",
                "tail-outlier",
            ],
            _pairs_from_diffs(diffs),
        )
        self.assertEqual(rc, 0)
        self.assertEqual(calls, 16)
        summary = _extract_summary(out)
        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertEqual(summary["hit_attempts"], 8)
        self.assertAlmostEqual(summary["median_logprob_absdiff"], 0.0020, places=6)
        self.assertAlmostEqual(summary["max_logprob_absdiff"], 0.01365, places=6)
        self.assertTrue(summary["logprob_median_equal"])
        self.assertIn("PREFIX_E2E_DIVERGENCE_OK 1", out)

    def test_systematic_drift_fails_median_gate_below_per_attempt_cap(self) -> None:
        diffs = [0.015] * 8
        rc, out, calls = self._run_main(
            [
                "--attempts",
                "8",
                "--logprob-atol",
                "3e-2",
                "--logprob-median-atol",
                "1e-2",
                "--run-id",
                "systematic-drift",
            ],
            _pairs_from_diffs(diffs),
        )
        self.assertEqual(rc, 1)
        self.assertEqual(calls, 16)
        summary = _extract_summary(out)
        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertAlmostEqual(summary["median_logprob_absdiff"], 0.015, places=6)
        self.assertFalse(summary["logprob_median_equal"])
        self.assertIn("PREFIX_E2E_DIVERGENCE_BUG_CONFIRMED 1", out)
        self.assertNotIn("PREFIX_E2E_DIVERGENCE_OK 1", out)

    def test_half_attempts_drifting_fails_even_attempt_median(self) -> None:
        diffs = [0.002, 0.020, 0.002, 0.020, 0.002, 0.020, 0.002, 0.020]
        rc, out, _ = self._run_main(
            [
                "--attempts",
                "8",
                "--logprob-atol",
                "3e-2",
                "--logprob-median-atol",
                "1e-2",
                "--run-id",
                "half-drift",
            ],
            _pairs_from_diffs(diffs),
        )
        self.assertEqual(rc, 1)
        summary = _extract_summary(out)
        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertAlmostEqual(summary["median_logprob_absdiff"], 0.011, places=6)
        self.assertFalse(summary["logprob_median_equal"])

    def test_single_attempt_above_per_attempt_cap_fails_immediately(self) -> None:
        diffs = [0.001, 0.035, 0.001, 0.001]
        rc, out, calls = self._run_main(
            [
                "--attempts",
                "4",
                "--logprob-atol",
                "3e-2",
                "--logprob-median-atol",
                "1e-2",
                "--run-id",
                "cap-breach",
            ],
            _pairs_from_diffs(diffs),
        )
        self.assertEqual(rc, 1)
        self.assertEqual(calls, 4)
        self.assertIn("PREFIX_E2E_DIVERGENCE_BUG_CONFIRMED 1", out)
        self.assertIsNone(_extract_summary(out))

    def test_exact_token_mismatch_fails_immediately(self) -> None:
        responses = [
            _chat_result(text="3549", token_ids=[18, 20, 19, 24], cached_tokens=0),
            _chat_result(text="3548", token_ids=[18, 20, 19, 23], cached_tokens=3200),
        ]
        rc, out, calls = self._run_main(
            [
                "--attempts",
                "4",
                "--logprob-atol",
                "3e-2",
                "--logprob-median-atol",
                "1e-2",
                "--run-id",
                "token-mismatch",
            ],
            responses,
        )
        self.assertEqual(rc, 1)
        self.assertEqual(calls, 2)
        self.assertIn("PREFIX_E2E_DIVERGENCE_BUG_CONFIRMED 1", out)

    def test_cache_miss_attempts_excluded_from_median(self) -> None:
        responses = _pairs_from_diffs(
            [0.5, 0.002, 0.004], cached_tokens=[0, 3200, 3200]
        )
        rc, out, _ = self._run_main(
            [
                "--attempts",
                "3",
                "--logprob-atol",
                "3e-2",
                "--logprob-median-atol",
                "1e-2",
                "--run-id",
                "miss-excluded",
            ],
            responses,
        )
        self.assertEqual(rc, 0)
        summary = _extract_summary(out)
        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertEqual(summary["hit_attempts"], 2)
        self.assertAlmostEqual(summary["median_logprob_absdiff"], 0.003, places=6)

    def test_no_local_hit_attempts_fails_with_median_atol(self) -> None:
        responses = _pairs_from_diffs([0.001, 0.001], cached_tokens=[0, 0])
        rc, out, _ = self._run_main(
            [
                "--attempts",
                "2",
                "--logprob-atol",
                "3e-2",
                "--logprob-median-atol",
                "1e-2",
                "--run-id",
                "no-hits",
            ],
            responses,
        )
        self.assertEqual(rc, 1)
        self.assertIn("PREFIX_E2E_DIVERGENCE_NO_LOCAL_HIT_ATTEMPTS", out)
        self.assertIsNone(_extract_summary(out))

    def test_no_logprobs_ignores_median_atol(self) -> None:
        responses = [
            _chat_result(cached_tokens=0, include_logprobs=False),
            _chat_result(cached_tokens=3200, include_logprobs=False),
        ]
        rc, out, _ = self._run_main(
            [
                "--attempts",
                "1",
                "--no-logprobs",
                "--logprob-median-atol",
                "1e-2",
                "--run-id",
                "no-logprobs",
            ],
            responses,
        )
        self.assertEqual(rc, 0)
        self.assertIsNone(_extract_summary(out))
        self.assertIn("PREFIX_E2E_DIVERGENCE_OK 1", out)

    def test_env_var_configures_median_atol(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"PREFIX_E2E_DIVERGENCE_LOGPROB_MEDIAN_ATOL": "0.01"},
            clear=True,
        ):
            args = smoke.parse_args([])
            self.assertEqual(args.logprob_median_atol, 0.01)

        with mock.patch.dict(os.environ, {}, clear=True):
            args = smoke.parse_args([])
            self.assertIsNone(args.logprob_median_atol)

        with (
            mock.patch.dict(
                os.environ,
                {"PREFIX_E2E_DIVERGENCE_LOGPROB_MEDIAN_ATOL": "not-a-float"},
                clear=True,
            ),
            self.assertRaises(SystemExit),
        ):
            smoke.parse_args([])

    def test_invalid_tolerance_arguments_rejected(self) -> None:
        invalid_cases = [
            ["--logprob-atol", "-0.01"],
            ["--logprob-atol", "nan"],
            ["--logprob-atol", "inf"],
            ["--logprob-atol", "0.03", "--logprob-median-atol", "-0.01"],
            ["--logprob-atol", "0.03", "--logprob-median-atol", "nan"],
            ["--logprob-atol", "0.03", "--logprob-median-atol", "inf"],
            ["--logprob-atol", "0.01", "--logprob-median-atol", "0.02"],
        ]
        for argv in invalid_cases:
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                self._run_main(argv, [])


if __name__ == "__main__":
    unittest.main()
