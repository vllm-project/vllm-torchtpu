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
"""Run comparison, regression gates, and CLI entry point.

Metric definitions and computations live in `tools.rl_parity.analysis.metrics`.
"""

import argparse
import dataclasses
import json
import operator
import pathlib
import re
import sys

import numpy as np

from tools.rl_parity.analysis.metrics import (
    ROUTER_ABSENT,
    Band,
    diagnostic_buckets,
    distribution_variants,
    hidden_metrics,
    router_metrics,
    sequence_metrics,
    token_metrics,
    topk_renormalize,
)
from tools.rl_parity.core.schema import (
    Dataset,
    HiddenFile,
    ScoreFile,
    hidden_file_name,
    load_dataset,
    score_file_name,
)

__all__ = [
    "Band",
    "ROUTER_ABSENT",
    "SAMPLER_MODES",
    "TRAINER_MODE",
    "compare",
    "distribution_variants",
    "evaluate_gates",
    "hidden_metrics",
    "load_hidden",
    "load_scores",
    "topk_renormalize",
]

SAMPLER_MODES = ("prefill", "decode", "replay")
TRAINER_MODE = "teacher_forced"


def compare(
    dataset: Dataset,
    samplers: dict[str, ScoreFile],
    trainer: ScoreFile,
    band: Band,
    top_k: int | None = None,
) -> dict:
    """Computes all parity metrics for one run (all available sampler modes)."""
    for score in (*samplers.values(), trainer):
        if score.dataset_sha256 != dataset.sha256:
            raise ValueError(
                f"{score.backend}/{score.mode} was scored on dataset "
                f"{score.dataset_sha256[:12]}, not {dataset.sha256[:12]}; "
                "rescore it on this dataset."
            )
        if not np.array_equal(score.offsets, dataset.offsets):
            raise ValueError(
                f"{score.backend}/{score.mode} offsets differ from the "
                "dataset's: the scorer dropped or truncated trajectories."
            )
    out_mask = dataset.loss_mask.astype(bool)
    first = np.zeros(out_mask.shape, dtype=bool)
    first[dataset.offsets[:-1]] = True
    prompt_mask = ~out_mask & ~first
    modes = {}
    variants = distribution_variants(dataset, samplers, trainer, top_k)
    for mode, (s_score, t_score) in variants.items():
        with np.errstate(invalid="ignore"):  # -inf - -inf outside both top-ks
            modes[mode] = {
                "output": token_metrics(s_score, t_score, out_mask, band),
                "prompt": token_metrics(s_score, t_score, prompt_mask, band),
                "sequence": sequence_metrics(dataset, s_score, t_score, band),
                "buckets": diagnostic_buckets(dataset, s_score, t_score),
                "router": router_metrics(s_score, t_score),
            }
    return {
        "dataset_sha256": dataset.sha256,
        "band": dataclasses.asdict(band),
        "top_k": top_k,
        "modes": modes,
    }


def load_hidden(run_dir: pathlib.Path) -> tuple[HiddenFile, HiddenFile] | None:
    paths = [run_dir / hidden_file_name(side) for side in ("sampler", "trainer")]
    if not all(p.exists() for p in paths):
        return None
    return HiddenFile.load(paths[0]), HiddenFile.load(paths[1])


_GATE = re.compile(r"^(\w+)\.(\w+)\.(\w+)\s*(<=|>=)\s*([0-9.eE+-]+)(x?)$")
_OPS = {"<=": operator.le, ">=": operator.ge}


def _lookup(metrics: dict, mode: str, section: str, metric: str) -> float:
    return float(metrics["modes"][mode][section][metric])


def evaluate_gates(metrics: dict, gates: list[str], control: dict | None) -> list[dict]:
    """Evaluates `mode.section.metric<=value[x]`; `x` scales the control's value.

    Example: `prefill.output.abs_p999<=2x` passes when this run's p99.9 |delta|
    is at most twice the control run's.
    """
    results = []
    for gate in gates:
        m = _GATE.match(gate.replace(" ", ""))
        if not m:
            raise ValueError(
                f"gate {gate!r}: expected mode.section.metric<=value or "
                "<=valuex, e.g. prefill.output.abs_p999<=2x."
            )
        mode, section, metric, op, value, relative = m.groups()
        actual = _lookup(metrics, mode, section, metric)
        threshold = float(value)
        if relative:
            if control is None:
                raise ValueError(f"gate {gate!r} is relative; pass --control.")
            threshold *= _lookup(control, mode, section, metric)
        results.append(
            {
                "gate": gate,
                "actual": actual,
                "threshold": threshold,
                "passed": bool(_OPS[op](actual, threshold)),
            }
        )
    return results


def load_scores(
    run_dir: pathlib.Path,
) -> tuple[dict[str, ScoreFile], ScoreFile]:
    samplers = {
        mode: ScoreFile.load(run_dir / score_file_name("sampler", mode))
        for mode in SAMPLER_MODES
        if (run_dir / score_file_name("sampler", mode)).exists()
    }
    if not samplers:
        raise FileNotFoundError(
            f"{run_dir}: no sampler_<mode>.npz; run the sampler stage first."
        )
    trainer = ScoreFile.load(run_dir / score_file_name("trainer", TRAINER_MODE))
    return samplers, trainer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=pathlib.Path, required=True)
    parser.add_argument("--run-dir", type=pathlib.Path, required=True)
    parser.add_argument(
        "--control",
        type=pathlib.Path,
        help="Run dir of the control (bf16 sampler) run, for relative gates.",
    )
    parser.add_argument("--gate", action="append", default=[])
    parser.add_argument("--ratio-min", type=float, default=Band.ratio_min)
    parser.add_argument("--ratio-max", type=float, default=Band.ratio_max)
    parser.add_argument(
        "--top-k",
        type=int,
        help="Rollouts sample with top-k: also compare the top-k renormalized "
        "distributions (modes named <mode>_top<k>).",
    )
    args = parser.parse_args(argv)

    dataset = load_dataset(args.dataset)
    samplers, trainer = load_scores(args.run_dir)
    metrics = compare(
        dataset, samplers, trainer, Band(args.ratio_min, args.ratio_max), args.top_k
    )
    control = (
        json.loads((args.control / "metrics.json").read_text())
        if args.control
        else None
    )
    if control is not None and control["dataset_sha256"] != dataset.sha256:
        raise ValueError(
            f"control {args.control} was run on another dataset; controls "
            "must share the dataset to be comparable."
        )
    hidden = load_hidden(args.run_dir)
    if hidden is not None:
        metrics["hidden_states"] = hidden_metrics(dataset, *hidden)
    metrics["control_run"] = str(args.control) if args.control else None
    metrics["gates"] = evaluate_gates(metrics, args.gate, control)
    (args.run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    failed = [g for g in metrics["gates"] if not g["passed"]]
    for g in metrics["gates"]:
        status = "PASS" if g["passed"] else "FAIL"
        print(f"{status} {g['gate']}: {g['actual']:.4g} vs {g['threshold']:.4g}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
