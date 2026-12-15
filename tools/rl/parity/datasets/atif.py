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
"""Builds a dataset from recorded multi-turn agent rollouts (ATIF stores).

An ATIF trajectory directory holds `metadata.json` and one `step_*.json` per
turn. Agent steps carry the sampled `assistant_tokens` and their
`assistant_masks`; user and system steps carry the environment's
`env_tokens` (the chat-template framing around tool outputs included).
Concatenating them in step order reproduces the exact token stream the
sampler saw, so no detokenize/retokenize round trip is involved.

    python -m tools.rl.parity.atif_dataset --store /data/store \
        --num 32 --max-tokens 61440 --max-policy-version 0 \
        --tokenizer Qwen/Qwen3.5-35B-A3B --out dataset.jsonl

`--max-policy-version` keeps rollouts whose every turn was sampled by a weight
version at most that (0 = the initial checkpoint), so the tokens are on-policy,
or nearly, for the checkpoint scored.
"""

import argparse
import json
import pathlib
import sys

from tools.rl.parity.core.schema import Trajectory, save_dataset

EXT = "_tunix_extensions"


def load_trajectory(path: pathlib.Path) -> tuple[Trajectory, set[int]]:
    """Returns the trajectory and the policy versions of its agent steps."""
    ids: list[int] = []
    mask: list[int] = []
    turns: list[list[int]] = []
    versions: set[int] = set()
    for step_file in sorted(path.glob("step_*.json")):
        step = json.loads(step_file.read_text())
        ext = step.get("extra", {}).get(EXT, {})
        if step["source"] == "agent":
            tokens = ext["assistant_tokens"]
            step_mask = ext.get("assistant_masks") or [1] * len(tokens)
            versions.add(int(ext["policy_version"]))
            turns.append([len(ids), len(ids) + len(tokens)])
        else:
            tokens = ext.get("env_tokens") or []
            step_mask = [0] * len(tokens)
        if len(step_mask) != len(tokens):
            raise ValueError(
                f"{step_file}: {len(tokens)} tokens but {len(step_mask)} mask entries."
            )
        ids += tokens
        mask += [int(bool(m)) for m in step_mask]
    if mask:
        mask[0] = 0
    meta = json.loads((path / "metadata.json").read_text())
    trajectory = Trajectory(
        id=path.name,
        token_ids=ids,
        loss_mask=mask,
        source=meta.get("agent", {}).get("name", "atif"),
        turn_spans=turns,
        meta={"instance_id": meta.get("extra", {}).get("instance_id")},
    )
    return trajectory, versions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--store",
        type=pathlib.Path,
        required=True,
        help="Directory of ATIF trajectory directories.",
    )
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--num", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=61440)
    parser.add_argument("--min-turns", type=int, default=2)
    parser.add_argument("--max-policy-version", type=int)
    args = parser.parse_args(argv)

    candidates = []
    for path in sorted(
        p for p in args.store.iterdir() if (p / "metadata.json").exists()
    ):
        trajectory, versions = load_trajectory(path)
        if (
            args.max_policy_version is not None
            and max(versions) > args.max_policy_version
        ):
            continue
        n = len(trajectory.token_ids)
        if n > args.max_tokens or len(trajectory.turn_spans) < args.min_turns:
            continue
        candidates.append(trajectory)
    candidates.sort(key=lambda t: -len(t.token_ids))
    chosen = candidates[: args.num]
    if len(chosen) < args.num:
        raise ValueError(
            f"only {len(chosen)} of {args.num} trajectories pass the filters; "
            "add trajectories to --store or relax --max-tokens/--min-turns."
        )
    dataset = save_dataset(args.out, chosen, args.tokenizer)
    lengths = [len(t.token_ids) for t in chosen]
    print(
        f"wrote {args.out}: {len(chosen)} trajectories, tokens "
        f"min {min(lengths)} max {max(lengths)} total {sum(lengths)}, "
        f"sha256 {dataset.sha256}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
