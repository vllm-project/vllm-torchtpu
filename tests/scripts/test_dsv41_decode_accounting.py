# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for natural serving counter/window alignment."""

import datetime
import sys
import unittest
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts/dsv41_bench/server_steps"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
pytestmark = pytest.mark.cpu_test

from bench_cached_extend import assert_no_compilation  # noqa: E402
from bench_decode import summarize  # noqa: E402
from server_step_worker import SCENARIOS, classify_rows, token_counts  # noqa: E402
from sweep.cases import DECODE, case_scenario  # noqa: E402


@pytest.mark.parametrize("color", ["", "\x1b[90m"])
def test_compilation_audit_with_server_log_colors(color):
    start = int(datetime.datetime(2026, 10, 15, 7, 8).timestamp() * 1e9)
    intervals = [[start, start + 10_000_000_000]]

    def line(stamp):
        return (
            f"(Worker_DP0_EP0 pid=761) INFO {color}{stamp}\x1b[0m "
            "[monitor.py:40] [v41_encoder] Starting torch.compile"
        )

    assert_no_compilation(line("10-15 06:44:06"), intervals)
    assert_no_compilation(line("10-15 07:10:00"), intervals)
    with pytest.raises(ValueError, match="Compilation in formal serving window"):
        assert_no_compilation(line("10-15 07:08:05"), intervals)
    with pytest.raises(ValueError, match="Cannot timestamp compiler log event"):
        assert_no_compilation(line("missing timestamp"), intervals)


def records(count: int = 20, case=None) -> list:
    scenario = case_scenario(SCENARIOS["decode_dp16" if case else "decode"], case)
    lengths = [n for _, n in DECODE[case]] if case else [98304] * 48
    width = len(lengths)
    padded = {16: 96, 30: 192, 48: 288}[width] if case else 384
    ranks = []
    for rank in range(scenario.dp_size):
        steps = []
        for i in range(count):
            stage = {
                "forward_id": i + 1,
                "stage": "encoder",
                "phase": "prefill" if i == 0 else "decode",
                "requests": width,
                "rows": width * 6,
                "padded_rows": padded,
                "starts": [n + i * 3 for n in lengths],
                "ends": [n + 6 + i * 3 for n in lengths],
                "prompts": lengths,
                "request_ids": [f"r{rank}-{j}" for j in range(width)],
            }
            steps.append(
                {
                    "start_ns": i * 200_000_000,
                    "observed_ns": i * 200_000_000 + 100_000_000 + rank * 1_000_000,
                    "observation": "native_output_consumption",
                    "stages": [
                        stage,
                        {**stage, "stage": "decoder"},
                        {
                            "stage": "draft_inputs",
                            "requests": width,
                            "rows": width * 5,
                            "padded_rows": padded,
                        },
                    ],
                    "scheduled_draft_lengths": {
                        f"r{rank}-{j}": 5 for j in range(width)
                    },
                    "accepted_output_tokens": width * (1 + i % 3),
                    "output_requests": width,
                    "output_request_ids": [f"r{rank}-{j}" for j in range(width)],
                    "accepted_output_counts": [1 + i % 3] * width,
                }
            )
        ranks.append(
            {
                "rank": rank,
                "hostname": f"host-{rank // 8}" if case else "node",
                "scenario": scenario.to_dict(),
                "steps": steps,
            }
        )
    return ranks


class AccountingTest(unittest.TestCase):
    def test_counts_align_with_observation_intervals(self):
        result = summarize(records(), "decode")["categories"]["decode"]
        expected = sum(384 * (1 + i % 3) for i in range(2, 18)) + 48
        self.assertEqual(result["steps"], 17)
        self.assertEqual(result["effective_tokens"], expected)
        self.assertAlmostEqual(result["global_tokens_s"], expected / (17 * 0.2 - 0.007))
        self.assertAlmostEqual(
            result["per_physical_chip_tokens_s"], expected / ((17 * 0.2 - 0.007) * 4)
        )

    def test_counter_includes_bonus(self):
        data = records()
        for rank in data:
            for step in rank["steps"]:
                step["accepted_output_counts"] = [6] * 48
                step["accepted_output_tokens"] = 288
        report = summarize(data, "decode")
        result = report["categories"]["decode"]
        self.assertEqual(result["mean_tokens_per_request_step"], 6)
        throughput = report["decode_throughput"]
        self.assertEqual(
            throughput["basis"], "fixed_accepted_tokens_median_step_estimate"
        )
        self.assertEqual(throughput["accepted_tokens_per_request_step"], 3.47)
        self.assertAlmostEqual(throughput["global_tokens_s"], 384 * 3.47 / 0.2)
        self.assertAlmostEqual(throughput["per_device_tokens_s"], 48 * 3.47 / 0.2)
        self.assertAlmostEqual(
            throughput["per_physical_chip_tokens_s"], 96 * 3.47 / 0.2
        )

    def test_primary_throughput_is_independent_of_actual_acceptance(self):
        data = records()
        baseline = summarize(data, "decode")
        for rank in data:
            for step in rank["steps"]:
                step["accepted_output_counts"] = [3] * 48
                step["accepted_output_tokens"] = 144
        changed = summarize(data, "decode")
        self.assertEqual(changed["decode_throughput"], baseline["decode_throughput"])
        self.assertNotEqual(
            changed["categories"]["decode"]["mean_tokens_per_request_step"],
            baseline["categories"]["decode"]["mean_tokens_per_request_step"],
        )
        self.assertGreater(
            changed["categories"]["decode"]["global_tokens_s"],
            baseline["categories"]["decode"]["global_tokens_s"],
        )

    def test_median_throughput_retains_slow_interval_in_window_rate(self):
        data = records()
        for rank in data:
            for step in rank["steps"]:
                step["accepted_output_counts"] = [2] * 48
                step["accepted_output_tokens"] = 96
        baseline = summarize(data, "decode")
        for rank in data:
            for step in rank["steps"][10:]:
                step["start_ns"] += 1_000_000_000
                step["observed_ns"] += 1_000_000_000
        delayed = summarize(data, "decode")
        self.assertEqual(delayed["decode_throughput"], baseline["decode_throughput"])
        self.assertAlmostEqual(
            delayed["decode_throughput"]["global_tokens_s"], 384 * 3.47 / 0.2
        )
        self.assertEqual(
            delayed["categories"]["decode"]["throughput_basis"], "observed_window"
        )
        self.assertLess(
            delayed["categories"]["decode"]["global_tokens_s"],
            baseline["categories"]["decode"]["global_tokens_s"],
        )

    def test_gap_is_not_joined(self):
        data = records(22)
        data[0]["steps"][11]["stages"][0]["requests"] = 15
        result = summarize(data, "decode")
        self.assertEqual(len(result["windows"]), 2)
        self.assertFalse(
            any(
                s["forward_id"] in (12, 13)
                for s in result["categories"]["decode"]["samples"]
            )
        )

    def test_length_cap_neighborhood_excluded(self):
        data = records(100)
        for rank in data:
            for step in rank["steps"]:
                step["accepted_output_counts"] = [6] * 48
                step["accepted_output_tokens"] = 288
        result = summarize(data, "decode")["categories"]["decode"]
        self.assertTrue(
            all(
                max(s["contexts_from_accepted_outputs"][0]) + 6 < 98304 + 512
                for s in result["samples"]
            )
        )
        self.assertLess(result["samples"][-1]["forward_id"], 85)

    def test_missing_or_duplicate_rank_rejected(self):
        for data in (records()[:-1], records() + records()[:1]):
            with self.assertRaisesRegex(ValueError, "every DP rank"):
                summarize(data, "decode")

    def test_legacy_data_rejected(self):
        data = records()
        del data[0]["steps"][0]["observation"]
        with self.assertRaisesRegex(ValueError, "legacy"):
            summarize(data, "decode")

    def test_partial_c_rejected(self):
        data = records()
        for step in data[0]["steps"]:
            step["stages"][0]["requests"] = 15
        with self.assertRaisesRegex(ValueError, "full-DP"):
            summarize(data, "decode")

    def test_invalid_counter_rejected(self):
        data = records()
        data[0]["steps"][4]["accepted_output_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "per-request"):
            summarize(data, "decode")

    def test_observation_before_dispatch_rejected(self):
        data = records()
        data[0]["steps"][5]["observed_ns"] = 0
        with self.assertRaisesRegex(ValueError, "precedes dispatch"):
            summarize(data, "decode")

    def test_immediate_empty_step_can_overtake_async_output(self):
        data = records()
        data[0]["steps"].insert(
            1,
            {
                "start_ns": 50_000_000,
                "observed_ns": 60_000_000,
                "observation": "native_output_consumption",
                "stages": [],
                "output_request_ids": [],
                "output_requests": 0,
                "accepted_output_counts": [],
                "accepted_output_tokens": 0,
            },
        )
        report = summarize(data, "decode")
        self.assertEqual(report["categories"]["decode"]["steps"], 17)

    def test_cross_node_rejected(self):
        data = records()
        data[0]["hostname"] = "other"
        with self.assertRaisesRegex(ValueError, "single node"):
            summarize(data, "decode")

    def test_missing_decoder_does_not_qualify(self):
        data = records()
        for step in data[0]["steps"]:
            step["stages"].pop(1)
        with self.assertRaisesRegex(ValueError, "full-DP"):
            summarize(data, "decode")

    def test_wrong_verify_shape_rejected(self):
        data = records()
        for step in data[0]["steps"]:
            step["stages"][0]["rows"] = 16
        with self.assertRaisesRegex(ValueError, "full-DP"):
            summarize(data, "decode")

    def test_wrong_draft_shape_rejected(self):
        data = records()
        for step in data[0]["steps"]:
            step["stages"][2]["rows"] = 16
        with self.assertRaisesRegex(ValueError, "full-DP"):
            summarize(data, "decode")

    def test_phase_and_replay_accounting(self):
        self.assertEqual(classify_rows([98303], [98308], [98304]), "mixed")
        self.assertEqual(token_counts([65408], [67452], 65536)["new_tokens"], 1916)


if __name__ == "__main__":
    unittest.main()


def multihost_records(offset_ns=0):
    import copy

    data = records() + copy.deepcopy(records())
    for index, rank in enumerate(data):
        rank["rank"] = index
        rank["hostname"] = f"host-{index // 8}"
        rank["scenario"] = SCENARIOS["decode_dp16"].to_dict()
        if index >= 8:
            for step in rank["steps"]:
                step["start_ns"] += offset_ns
                step["observed_ns"] += offset_ns
    return data


def test_dp16_cadence_is_independent_of_host_clock_origin():
    baseline = summarize(multihost_records(), "decode_dp16")
    shifted = summarize(multihost_records(10**15), "decode_dp16")
    assert baseline["decode_throughput"] == shifted["decode_throughput"]
    assert shifted["categories"]["decode"]["median_step_ms"] == pytest.approx(200)
    assert shifted["decode_throughput"]["global_tokens_s"] == pytest.approx(
        768 * 3.47 / 0.2
    )
    assert (
        shifted["categories"]["decode"]["global_tokens_s"]
        == baseline["categories"]["decode"]["global_tokens_s"]
    )


def test_dp16_partial_rank_does_not_qualify():
    data = multihost_records(10**15)
    for step in data[15]["steps"]:
        step["stages"][0]["requests"] = 47
    with pytest.raises(ValueError, match="full-DP"):
        summarize(data, "decode_dp16")


@pytest.mark.parametrize("case", ["d96-n30", "mix-47plus1-600k"])
def test_sweep_rejects_wrong_verify_bucket_or_long_slot(case):
    data = records(case=case)
    assert summarize(data, "decode_dp16", case)["categories"]["decode"]["steps"] > 0
    for step in data[0]["steps"]:
        stage = step["stages"][0]
        if case == "d96-n30":
            stage["padded_rows"] = 288
        else:
            stage["prompts"] = list(reversed(stage["prompts"]))
    with pytest.raises(ValueError, match="consecutive full-DP"):
        summarize(data, "decode_dp16", case)


def test_per_request_prefix_accounting():
    assert token_counts([8, 18], [14, 24], [10, 19]) == {
        "computed_tokens": 12,
        "new_tokens": 9,
        "replay_tokens": 3,
    }
