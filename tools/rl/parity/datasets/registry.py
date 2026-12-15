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
"""Canonical prompt-suite and frozen-dataset registry with SHA-256 verification.

Users can pass either a local file path or a registered name (for example
`aime_hmmt_3turn_v1`) to `--prompts` or `--dataset`. Team-specific frozen
datasets can be overlaid via `RL_PARITY_REGISTRY=/path/to/registry.yaml` or
`--registry`, keeping internal URIs out of git.
"""

import hashlib
import os
import pathlib
import shutil
import subprocess
import urllib.request
from typing import Any

import yaml

DATASETS_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_REGISTRY = DATASETS_DIR / "registry.yaml"
DEFAULT_CACHE_DIR = pathlib.Path.home() / ".cache" / "rl_parity" / "datasets"


def file_sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_registry(
    extra_path: pathlib.Path | str | None = None,
) -> dict[str, dict[str, Any]]:
    """Loads the built-in registry merged with any env/CLI overlay."""
    merged: dict[str, dict[str, Any]] = {"suites": {}, "datasets": {}}
    paths: list[pathlib.Path] = [DEFAULT_REGISTRY]
    env_reg = os.environ.get("RL_PARITY_REGISTRY")
    if env_reg:
        paths.append(pathlib.Path(env_reg))
    if extra_path:
        paths.append(pathlib.Path(extra_path))
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"registry file not found: {p}")
        data = yaml.safe_load(p.read_text()) or {}
        base = p.resolve().parent
        for kind in ("suites", "datasets"):
            for name, entry in (data.get(kind) or {}).items():
                rec = dict(entry)
                rec["_base_dir"] = str(base)
                merged[kind][name] = rec
    return merged


def _verify_sha256(path: pathlib.Path, expected: str | None, label: str) -> None:
    if expected is None:
        return
    exp = str(expected)
    actual = file_sha256(path)
    if actual != exp:
        raise ValueError(
            f"{label}: sha256 mismatch for {path} "
            f"(got {actual[:12]}, expected {exp[:12]})."
        )


def resolve_suite(
    name_or_path: str | pathlib.Path,
    registry_path: pathlib.Path | str | None = None,
) -> tuple[pathlib.Path, dict[str, Any]]:
    """Resolves a suite name or local prompts JSONL path.

    Returns `(path, defaults)` where `defaults` carries suite-level sampling
    defaults (such as `followup_template`, `followup_on_length`, `temperature`).
    """
    p = pathlib.Path(name_or_path)
    if p.exists():
        return p, {}
    reg = load_registry(registry_path)["suites"]
    key = str(name_or_path)
    if key not in reg:
        available = ", ".join(sorted(reg)) or "(none)"
        raise FileNotFoundError(
            f"prompt suite {key!r} not found as file or registry entry "
            f"(available suites: {available})."
        )
    entry = reg[key]
    resolved = pathlib.Path(entry["_base_dir"]) / entry["path"]
    if not resolved.exists():
        raise FileNotFoundError(f"suite {key!r} points to missing file {resolved}.")
    _verify_sha256(resolved, entry.get("sha256"), f"suite {key!r}")
    return resolved, dict(entry.get("defaults") or {})


def _fetch_uri(uri: str, dst: pathlib.Path) -> pathlib.Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if uri.startswith("gs://"):
        tool = shutil.which("gcloud")
        if tool:
            subprocess.run([tool, "storage", "cp", uri, str(dst)], check=True)
        else:
            gsutil = shutil.which("gsutil")
            if not gsutil:
                raise RuntimeError(
                    f"cannot fetch {uri}: neither `gcloud` nor `gsutil` is on PATH."
                )
            subprocess.run([gsutil, "cp", uri, str(dst)], check=True)
        return dst
    if uri.startswith(("http://", "https://")):
        urllib.request.urlretrieve(uri, dst)
        return dst
    src = pathlib.Path(uri).expanduser()
    if not src.exists():
        raise FileNotFoundError(f"dataset URI not found: {src}")
    return src


def resolve_dataset(
    name_or_path: str | pathlib.Path,
    *,
    registry_path: pathlib.Path | str | None = None,
    cache_dir: pathlib.Path | None = None,
    store: str | None = None,
) -> pathlib.Path:
    """Resolves a local dataset path, `gs://` URI, or registered dataset name."""
    raw = str(name_or_path)
    p = pathlib.Path(raw).expanduser()
    if p.exists():
        return p
    cache = cache_dir or DEFAULT_CACHE_DIR
    if raw.startswith(("gs://", "http://", "https://")):
        tag = hashlib.sha256(raw.encode()).hexdigest()[:16]
        dst = cache / f"{tag}.jsonl"
        if not dst.exists():
            _fetch_uri(raw, dst)
        return dst
    reg = load_registry(registry_path)["datasets"]
    if raw not in reg:
        available = ", ".join(sorted(reg)) or "(none)"
        raise FileNotFoundError(
            f"dataset {raw!r} not found as file or registry entry "
            f"(available datasets: {available})."
        )
    entry = reg[raw]
    uri = entry["uri"]
    store_val = store or os.environ.get("RL_PARITY_STORE", "")
    if "${RL_PARITY_STORE}" in uri:
        if not store_val:
            raise ValueError(
                f"dataset {raw!r} uses ${{RL_PARITY_STORE}} in {uri!r}; "
                "set RL_PARITY_STORE or pass --store."
            )
        uri = uri.replace("${RL_PARITY_STORE}", store_val.rstrip("/"))
    sha = entry.get("sha256")
    dst = cache / f"{raw}_{(sha or 'unpinned')[:12]}.jsonl"
    if dst.exists():
        _verify_sha256(dst, sha, f"dataset {raw!r}")
        return dst
    fetched = _fetch_uri(uri, dst)
    _verify_sha256(fetched, sha, f"dataset {raw!r}")
    return fetched
