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
"""Run and reference store backed by a local directory or GCS bucket.

Layout (identical on local filesystems and `gs://` buckets):

    <store>/
      datasets/<dataset_sha256>/dataset.jsonl
      references/<dataset_sha256>/<ref_id>/
        manifest.json
        trainer_teacher_forced.npz
        [trainer_hidden.npz]
      runs/<dataset_sha256>/<run_id>/
        manifest.json
        metrics.json
        sampler_<mode>.npz
        [sampler_hidden.npz]

Keeping datasets, trainer references, and sampler runs keyed by
`dataset_sha256` ensures runs can never be compared across mismatched
datasets, and allows any number of sampler runs to share one trainer
reference without manual symlinks or checking large artifacts into git.
"""

import json
import os
import pathlib
import shutil
import subprocess
from typing import Any

from tools.rl.parity.core.schema import (
    hidden_file_name,
    load_dataset,
    score_file_name,
)

ENV_VAR = "RL_PARITY_STORE"
DEFAULT_CACHE_ROOT = pathlib.Path.home() / ".cache" / "rl_parity" / "store"


def _gcs_cmd(*args: str) -> list[str]:
    tool = shutil.which("gcloud")
    if tool:
        return [tool, "storage", *args]
    raise RuntimeError("`gcloud` is required on PATH for gs:// stores.")


def _run_gcs(*args: str) -> str:
    res = subprocess.run(_gcs_cmd(*args), check=True, capture_output=True, text=True)
    return res.stdout


class RunStore:
    """Stores and retrieves datasets, trainer references, and sampler runs."""

    def __init__(
        self,
        root: str | pathlib.Path | None = None,
        cache_dir: pathlib.Path | None = None,
    ):
        raw = str(root) if root is not None else os.environ.get(ENV_VAR, "")
        if not raw:
            raise ValueError(f"no store configured; pass --store or set {ENV_VAR}.")
        self.uri = raw.rstrip("/")
        self.is_gcs = self.uri.startswith("gs://")
        self.local_root = (
            (cache_dir or DEFAULT_CACHE_ROOT) / self.uri.removeprefix("gs://")
            if self.is_gcs
            else pathlib.Path(self.uri).expanduser().resolve()
        )

    def _remote(self, rel: str) -> str:
        return f"{self.uri}/{rel.lstrip('/')}"

    def _local(self, rel: str) -> pathlib.Path:
        return self.local_root / rel.lstrip("/")

    def _sync_up(self, local_path: pathlib.Path, rel: str) -> None:
        if not self.is_gcs:
            return
        if local_path.is_dir():
            _run_gcs("cp", "-r", f"{local_path}/*", self._remote(rel) + "/")
        else:
            _run_gcs("cp", str(local_path), self._remote(rel))

    def _sync_down(self, rel: str, *, is_dir: bool = False) -> pathlib.Path:
        dst = self._local(rel)
        if not self.is_gcs:
            if not dst.exists():
                raise FileNotFoundError(f"not found in store: {dst}")
            return dst
        if is_dir:
            dst.mkdir(parents=True, exist_ok=True)
            _run_gcs("cp", "-r", self._remote(rel) + "/*", str(dst) + "/")
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                _run_gcs("cp", self._remote(rel), str(dst))
        return dst

    # --- Datasets ---

    def register_dataset(self, dataset_path: pathlib.Path) -> str:
        """Copies `dataset_path` into the store under its content sha256."""
        ds = load_dataset(dataset_path)
        rel = f"datasets/{ds.sha256}/dataset.jsonl"
        dst = self._local(rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dataset_path.resolve() != dst.resolve():
            shutil.copy2(dataset_path, dst)
        self._sync_up(dst, rel)
        return ds.sha256

    def get_dataset(self, dataset_sha256: str) -> pathlib.Path:
        return self._sync_down(f"datasets/{dataset_sha256}/dataset.jsonl")

    # --- Trainer references ---

    def reference_path(self, dataset_sha256: str, ref_id: str) -> pathlib.Path:
        p = self._local(f"references/{dataset_sha256}/{ref_id}")
        p.mkdir(parents=True, exist_ok=True)
        return p

    def put_reference(
        self, dataset_sha256: str, ref_id: str, src_dir: pathlib.Path
    ) -> pathlib.Path:
        rel = f"references/{dataset_sha256}/{ref_id}"
        dst = self._local(rel)
        dst.mkdir(parents=True, exist_ok=True)
        if src_dir.resolve() != dst.resolve():
            for name in (
                score_file_name("trainer", "teacher_forced"),
                hidden_file_name("trainer"),
                "manifest.json",
            ):
                p = src_dir / name
                if p.exists():
                    shutil.copy2(p, dst / name)
        self._sync_up(dst, rel)
        return dst

    def get_reference(self, dataset_sha256: str, ref_id: str) -> pathlib.Path:
        return self._sync_down(f"references/{dataset_sha256}/{ref_id}", is_dir=True)

    # --- Sampler runs ---

    def run_path(self, dataset_sha256: str, run_id: str) -> pathlib.Path:
        p = self._local(f"runs/{dataset_sha256}/{run_id}")
        p.mkdir(parents=True, exist_ok=True)
        return p

    def put_run(
        self, dataset_sha256: str, run_id: str, src_dir: pathlib.Path
    ) -> pathlib.Path:
        rel = f"runs/{dataset_sha256}/{run_id}"
        dst = self._local(rel)
        dst.mkdir(parents=True, exist_ok=True)
        if src_dir.resolve() != dst.resolve():
            for p in src_dir.iterdir():
                if p.is_file():
                    shutil.copy2(p, dst / p.name)
                elif p.is_dir() and p.name == "recipes":
                    shutil.copytree(p, dst / p.name, dirs_exist_ok=True)
        self._sync_up(dst, rel)
        return dst

    def get_run(self, dataset_sha256: str, run_id: str) -> pathlib.Path:
        return self._sync_down(f"runs/{dataset_sha256}/{run_id}", is_dir=True)

    def link_reference(self, run_dir: pathlib.Path, ref_dir: pathlib.Path) -> None:
        """Links trainer score (and hidden) files from `ref_dir` into `run_dir`."""
        for name in (
            score_file_name("trainer", "teacher_forced"),
            hidden_file_name("trainer"),
        ):
            src = ref_dir / name
            dst = run_dir / name
            if src.exists() and not dst.exists():
                dst.symlink_to(src.resolve())

    # --- Discovery ---

    def list_runs(self, dataset_sha256: str | None = None) -> list[dict[str, Any]]:
        """Lists stored runs with lightweight metadata (manifest + summary)."""
        if self.is_gcs:
            prefix = f"runs/{dataset_sha256}/" if dataset_sha256 else "runs/"
            out = _run_gcs("ls", self._remote(prefix))
            rows = []
            for line in out.splitlines():
                line = line.strip().rstrip("/")
                if not line:
                    continue
                parts = line.split("/")
                if len(parts) >= 2:
                    rows.append(
                        {"dataset_sha256": parts[-2], "run_id": parts[-1], "uri": line}
                    )
            return rows
        root = self._local("runs")
        if not root.exists():
            return []
        ds_dirs = (
            [root / dataset_sha256]
            if dataset_sha256
            else sorted(p for p in root.iterdir() if p.is_dir())
        )
        rows: list[dict[str, Any]] = []
        for ds_dir in ds_dirs:
            if not ds_dir.exists():
                continue
            for rdir in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
                manifest = (
                    json.loads((rdir / "manifest.json").read_text())
                    if (rdir / "manifest.json").exists()
                    else {}
                )
                rows.append(
                    {
                        "dataset_sha256": ds_dir.name,
                        "run_id": rdir.name,
                        "path": str(rdir),
                        "has_metrics": (rdir / "metrics.json").exists(),
                        "has_hidden": (rdir / hidden_file_name("sampler")).exists(),
                        "timestamp": manifest.get("timestamp"),
                    }
                )
        return rows

    def list_references(
        self, dataset_sha256: str | None = None
    ) -> list[dict[str, Any]]:
        """Lists stored trainer references."""
        root = self._local("references")
        if self.is_gcs:
            prefix = (
                f"references/{dataset_sha256}/" if dataset_sha256 else "references/"
            )
            out = _run_gcs("ls", self._remote(prefix))
            rows = []
            for line in out.splitlines():
                line = line.strip().rstrip("/")
                if not line:
                    continue
                parts = line.split("/")
                if len(parts) >= 2:
                    rows.append(
                        {"dataset_sha256": parts[-2], "ref_id": parts[-1], "uri": line}
                    )
            return rows
        if not root.exists():
            return []
        ds_dirs = (
            [root / dataset_sha256]
            if dataset_sha256
            else sorted(p for p in root.iterdir() if p.is_dir())
        )
        rows = []
        for ds_dir in ds_dirs:
            if not ds_dir.exists():
                continue
            for rdir in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
                rows.append(
                    {
                        "dataset_sha256": ds_dir.name,
                        "ref_id": rdir.name,
                        "path": str(rdir),
                        "has_hidden": (rdir / hidden_file_name("trainer")).exists(),
                    }
                )
        return rows
