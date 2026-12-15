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
"""Unified CLI for the RL logprob parity harness.

python -m tools.rl_parity list [--store ...] [--dataset ...]
python -m tools.rl_parity dataset --prompts aime_hmmt_3turn_v1 --recipe ... --out ...
python -m tools.rl_parity atif --store ... --out ...
python -m tools.rl_parity run --sampler ... --trainer ... --dataset ... --out ...
python -m tools.rl_parity compare --dataset ... --run-dir ...
python -m tools.rl_parity report --dataset ... --run ... --out report.html
"""

import argparse
import os
import pathlib
import sys

from tools.rl_parity import run as run_mod
from tools.rl_parity.analysis import compare as compare_mod
from tools.rl_parity.core.store import ENV_VAR as STORE_ENV
from tools.rl_parity.core.store import RunStore
from tools.rl_parity.datasets import atif as atif_mod
from tools.rl_parity.datasets import builder as builder_mod
from tools.rl_parity.datasets.registry import load_registry
from tools.rl_parity.ui import build as report_mod


def _cmd_list(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="rl_parity list",
        description="List registered prompt suites, datasets, and stored runs.",
    )
    parser.add_argument("--registry", type=pathlib.Path)
    parser.add_argument(
        "--store", help=f"Run store dir or gs:// URI (default: ${STORE_ENV})."
    )
    parser.add_argument("--dataset-sha256", help="Filter store runs by dataset sha256.")
    args = parser.parse_args(argv)

    reg = load_registry(args.registry)
    print("Prompt suites:")
    for name, entry in sorted(reg["suites"].items()):
        print(f"  {name:24s} {entry.get('description', '')}")
    if reg["datasets"]:
        print("\nRegistered frozen datasets:")
        for name, entry in sorted(reg["datasets"].items()):
            sha = (entry.get("sha256") or "")[:12]
            print(f"  {name:28s} [{sha}] {entry.get('uri', '')}")

    store_uri = args.store or os.environ.get(STORE_ENV)
    if store_uri:
        store = RunStore(store_uri)
        refs = store.list_references(args.dataset_sha256)
        runs = store.list_runs(args.dataset_sha256)
        print(f"\nStore ({store.uri}): {len(refs)} references, {len(runs)} runs")
        for r in refs:
            print(f"  ref  {r['dataset_sha256'][:12]}  {r['ref_id']}")
        for r in runs:
            print(f"  run  {r['dataset_sha256'][:12]}  {r['run_id']}")
    return 0


COMMANDS = {
    "run": run_mod.main,
    "dataset": builder_mod.main,
    "atif": atif_mod.main,
    "compare": compare_mod.main,
    "report": report_mod.main,
    "list": _cmd_list,
}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(__doc__.strip())
        print("\nSubcommands:", ", ".join(COMMANDS))
        return 0
    cmd, rest = args[0], args[1:]
    if cmd not in COMMANDS:
        sys.stderr.write(
            f"unknown subcommand {cmd!r}; choose from {', '.join(COMMANDS)}.\n"
        )
        return 2
    return COMMANDS[cmd](rest)


if __name__ == "__main__":
    sys.exit(main())
