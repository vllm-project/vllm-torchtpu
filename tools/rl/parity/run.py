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
"""One command: score a dataset with a sampler and a trainer recipe, compare,
and write the report.

    python -m tools.rl.parity.run \
        --sampler tools/rl/parity/recipes/sampler/qwen3_5_35b_fp8_moe.yaml \
        --trainer tools/rl/parity/recipes/trainer/qwen3_5_35b_torchtitan_bf16.yaml \
        --dataset ds.jsonl --out runs/fp8_moe [--control runs/bf16] \
        [--gate prefill.output.abs_p999<=2x] [--set sampler.env.FOO=1]

Each scoring stage runs in its own process (vLLM and the trainer cannot
share the TPU in one process), with the recipe's `env` exported. Stages hand
off through files in `--out`, so any stage can be rerun alone with --stages.
"""

import argparse
import contextlib
import json
import os
import pathlib
import select
import shlex
import signal
import subprocess
import sys

from tools.rl.parity.analysis import compare
from tools.rl.parity.core.config import (
    SIDES,
    apply_overrides,
    load_recipe,
    write_manifest,
)
from tools.rl.parity.core.schema import (
    hidden_file_name,
    load_dataset,
    score_file_name,
)
from tools.rl.parity.datasets.registry import resolve_dataset
from tools.rl.parity.ui import build as report

STAGES = ("sampler", "trainer", "compare", "report")
REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def _command(side: str, recipe: dict, python: str) -> list[str]:
    backend = recipe["backend"]
    if backend == "vllm_torchtpu":
        return [python, "-m", "tools.rl.parity.sampler.score"]
    if backend == "torchtitan":
        nproc = str(recipe.get("nproc_per_node", 8))
        return [
            python,
            "-m",
            "torch.distributed.run",
            f"--nproc_per_node={nproc}",
            "-m",
            "tools.rl.parity.trainers.torchtitan.score",
        ]
    if backend == "maxtext":
        return [python, "-m", "tools.rl.parity.trainers.maxtext.score"]
    raise NotImplementedError(f"{side} backend {backend!r} is not implemented yet.")


def _run_backend(
    side: str, recipe: dict, python: str, dataset: pathlib.Path, out: pathlib.Path
) -> None:
    recipe_path = out / "recipes" / f"{side}.json"
    recipe_path.parent.mkdir(parents=True, exist_ok=True)
    recipe_path.write_text(json.dumps(recipe, indent=2))
    cmd = _command(side, recipe, python) + [
        "--recipe",
        str(recipe_path),
        "--dataset",
        str(dataset),
        "--out-dir",
        str(out),
    ]
    env = {**os.environ, **{k: str(v) for k, v in recipe.get("env", {}).items()}}
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(REPO_ROOT), env.get("PYTHONPATH")])
    )
    print(f"[{side}] {shlex.join(cmd)}", flush=True)
    with (out / f"{side}.log").open("w") as log:
        proc = subprocess.Popen(
            cmd,
            env=env,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        os.set_blocking(fd, False)
        buf = ""
        try:
            while True:
                ready, _, _ = select.select([fd], [], [], 0.25)
                if ready:
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        break
                    buf += chunk.decode("utf-8", errors="replace")
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        log.write(line + "\n")
                        sys.stdout.write(f"[{side}] {line}\n")
                    sys.stdout.flush()
                elif proc.poll() is not None:
                    # Parent exited (possibly via os._exit while worker children
                    # still hold the pipe open); stop reading and reap the group.
                    break
            if buf:
                log.write(buf + "\n")
                sys.stdout.write(f"[{side}] {buf}\n")
                sys.stdout.flush()
            proc.wait()
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
    if proc.returncode:
        raise SystemExit(
            f"[{side}] failed with exit code {proc.returncode}; "
            f"see {out / f'{side}.log'}."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sampler", type=pathlib.Path)
    parser.add_argument("--trainer", type=pathlib.Path)
    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset JSONL path, gs:// URI, or registered name.",
    )
    parser.add_argument("--registry", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--control", type=pathlib.Path)
    parser.add_argument(
        "--reference",
        type=pathlib.Path,
        help="Run dir whose trainer scores to reuse: score the trainer once, then "
        "compare any number of sampler recipes against it.",
    )
    parser.add_argument("--gate", action="append", default=[])
    parser.add_argument(
        "--top-k",
        type=int,
        help="Top-k of the rollout sampler; adds top-k renormalized comparisons.",
    )
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    parser.add_argument("--stages", default=",".join(STAGES))
    parser.add_argument("--sampler-python", default=sys.executable)
    parser.add_argument("--trainer-python", default=sys.executable)
    parser.add_argument(
        "--tokenizer", help="HF tokenizer for the report; defaults to the dataset's."
    )
    args = parser.parse_args(argv)

    stages = args.stages.split(",")
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise ValueError(f"--stages {sorted(unknown)}: choose from {STAGES}.")
    recipes = {}
    for side, path in (("sampler", args.sampler), ("trainer", args.trainer)):
        if path is not None:
            recipes[side] = load_recipe(path, side)
        elif side in stages:
            raise ValueError(f"the {side} stage needs --{side}.")
    if args.reference and "trainer" not in recipes:
        manifest = json.loads((args.reference / "manifest.json").read_text())
        recipes["trainer"] = manifest["recipes"]["trainer"]
    recipes = apply_overrides(recipes, args.overrides)
    args.dataset = resolve_dataset(args.dataset, registry_path=args.registry)
    dataset = load_dataset(args.dataset)
    write_manifest(args.out, recipes, str(args.dataset), dataset.sha256, sys.argv)
    pythons = {"sampler": args.sampler_python, "trainer": args.trainer_python}
    for side in SIDES:
        if side in stages:
            _run_backend(
                side,
                recipes[side],
                pythons[side],
                args.dataset.resolve(),
                args.out.resolve(),
            )
    status = 0
    if args.reference:
        name = score_file_name("trainer", compare.TRAINER_MODE)
        source = (args.reference / name).resolve()
        if not source.exists():
            raise FileNotFoundError(f"--reference {args.reference}: no {name}.")
        target = args.out / name
        target.unlink(missing_ok=True)
        target.symlink_to(source)
        hidden = args.reference / hidden_file_name("trainer")
        if hidden.exists():
            target = args.out / hidden.name
            target.unlink(missing_ok=True)
            target.symlink_to(hidden.resolve())
    if "compare" in stages:
        compare_args = ["--dataset", str(args.dataset), "--run-dir", str(args.out)]
        compare_args += ["--control", str(args.control)] if args.control else []
        compare_args += ["--top-k", str(args.top_k)] if args.top_k else []
        for gate in args.gate:
            compare_args += ["--gate", gate]
        status = compare.main(compare_args)
    if "report" in stages:
        runs = [args.out] + ([args.control] if args.control else [])
        report_args = [
            "--dataset",
            str(args.dataset),
            "--out",
            str(args.out / "report.html"),
        ]
        for run in runs:
            report_args += ["--run", str(run)]
        report_args += ["--tokenizer", args.tokenizer] if args.tokenizer else []
        report.main(report_args)
    return status


if __name__ == "__main__":
    sys.exit(main())
