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
"""Recipe loading and `--set` overrides.

A recipe is a YAML mapping with a `backend` key; every other key belongs to
that backend, which hands it to its framework's own config mechanism (vLLM
engine args, TorchTitan's ConfigManager, MaxText's pyconfig).

`--set sampler.env.FOO=1` edits the loaded recipe before it reaches the
backend. The value is parsed as YAML, so `--set trainer.scoring.top_k=5`
yields an int and `--set sampler.engine_args.kv_cache_dtype=fp8` a string.
"""

import copy
import json
import os
import pathlib
import platform
import subprocess
import sys
from typing import Any

import yaml

SIDES = ("sampler", "trainer")
SAMPLER_BACKENDS = ("vllm_torchtpu",)
TRAINER_BACKENDS = ("torchtitan", "maxtext")


def load_recipe(path: pathlib.Path, side: str) -> dict[str, Any]:
    recipe = yaml.safe_load(path.read_text())
    if not isinstance(recipe, dict) or "backend" not in recipe:
        raise ValueError(f"{path}: a recipe is a mapping with a `backend` key.")
    allowed = SAMPLER_BACKENDS if side == "sampler" else TRAINER_BACKENDS
    if recipe["backend"] not in allowed:
        raise ValueError(
            f"{path}: backend {recipe['backend']!r} is not a {side} backend; "
            f"use one of {allowed}."
        )
    recipe.setdefault("name", path.stem)
    return recipe


def apply_overrides(
    recipes: dict[str, dict[str, Any]], overrides: list[str]
) -> dict[str, dict[str, Any]]:
    """Returns a copy of `recipes` with each `side.dotted.key=value` applied."""
    out = copy.deepcopy(recipes)
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"--set {item!r}: expected side.dotted.key=value.")
        side, *path = key.split(".")
        if side not in out or not path:
            raise ValueError(
                f"--set {item!r}: the key must start with one of "
                f"{tuple(out)} and name a field, e.g. sampler.env.FOO=1."
            )
        node = out[side]
        for part in path[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"--set {item!r}: {part!r} is not a mapping.")
        node[path[-1]] = yaml.safe_load(raw)
    return out


def _git_sha(path: pathlib.Path) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() or None


def write_manifest(
    out_dir: pathlib.Path,
    recipes: dict[str, dict[str, Any]],
    dataset_path: str,
    dataset_sha256: str,
    argv: list[str],
) -> pathlib.Path:
    """Records everything needed to reproduce the run next to its results."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "argv": argv,
        "recipes": recipes,
        "dataset": {"path": dataset_path, "sha256": dataset_sha256},
        "harness_git_sha": _git_sha(pathlib.Path(__file__).parent),
        "host": platform.node(),
        "python": sys.version,
        "env": {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("VLLM_", "TPU_", "LIBTPU", "XLA_", "JAX_", "PJRT_"))
        },
    }
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return path
