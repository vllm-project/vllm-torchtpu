# SPDX-License-Identifier: Apache-2.0
"""The object-storage config pull is serialized across processes."""

from __future__ import annotations

import json
import multiprocessing
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from vllm_torchtpu.platforms import runai_pull_lock

URL = "gs://bucket/models/glm"
CONFIG = {"architectures": ["GlmMoeDsaForCausalLM"], "pad": "x" * 200_000}


def _slow_pull(model_path, dst, allow_pattern=None, ignore_pattern=None):
    """Stand-in for runai's pull_files: rewrites config.json in 10 timed chunks."""
    with open(os.path.join(dst, "pulls.log"), "a") as log:
        log.write(f"{os.getpid()} {allow_pattern} {ignore_pattern}\n")
    text = json.dumps(CONFIG)
    step = len(text) // 10 + 1
    with open(os.path.join(dst, "config.json"), "w") as f:
        for i in range(0, len(text), step):
            f.write(text[i : i + step])
            f.flush()
            time.sleep(0.05)


def _api_server(cache: str, start: float, out: str) -> None:
    os.environ["VLLM_ASSETS_CACHE"] = cache
    runai_pull_lock.install()
    from vllm.transformers_utils import runai_utils

    runai_utils.runai_pull_files = _slow_pull
    model = runai_utils.ObjectStorageModel(url=URL)
    while time.time() < start:
        time.sleep(0.005)
    model.pull_files(URL, allow_pattern=["*.model", "*.py", "*.json"])
    with open(os.path.join(model.dir, "config.json")) as f:
        ok = json.load(f) == CONFIG
    with open(out, "w") as f:
        f.write("ok" if ok else "bad")


def test_concurrent_pulls_run_once_and_read_whole_files(tmp_path):
    cache = str(tmp_path / "cache")
    ctx = multiprocessing.get_context("spawn")
    start = time.time() + 3.0
    outs = [str(tmp_path / f"out{i}") for i in range(4)]
    # Staggered starts: without the lock, an early process reads config.json
    # while a later one has truncated it and written only half.
    procs = [
        ctx.Process(target=_api_server, args=(cache, start + 0.15 * i, o))
        for i, o in enumerate(outs)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    assert [Path(o).read_text() for o in outs] == ["ok"] * 4
    (model_dir,) = [
        d for d in (tmp_path / "cache" / "model_streamer").iterdir() if d.is_dir()
    ]
    pulls = (model_dir / "pulls.log").read_text().splitlines()
    assert len(pulls) == 1


def test_marker_is_per_pattern_set(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_ASSETS_CACHE", str(tmp_path))
    runai_pull_lock.install()
    from vllm.transformers_utils import runai_utils

    monkeypatch.setattr(runai_utils, "runai_pull_files", _slow_pull)
    model = runai_utils.ObjectStorageModel(url=URL)
    model.pull_files(URL, allow_pattern=["*.json"])
    model.pull_files(URL, allow_pattern=["*.json"])
    model.pull_files(URL, ignore_pattern=["*.safetensors"])
    pulls = (tmp_path / "model_streamer").glob("*/pulls.log")
    assert len(next(pulls).read_text().splitlines()) == 2


def test_failed_pull_leaves_no_marker(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_ASSETS_CACHE", str(tmp_path))
    runai_pull_lock.install()
    from vllm.transformers_utils import runai_utils

    def broken(*args, **kwargs):
        raise OSError("object storage unreachable")

    monkeypatch.setattr(runai_utils, "runai_pull_files", broken)
    model = runai_utils.ObjectStorageModel(url=URL)
    with pytest.raises(OSError):
        model.pull_files(URL, allow_pattern=["*.json"])
    monkeypatch.setattr(runai_utils, "runai_pull_files", _slow_pull)
    model.pull_files(URL, allow_pattern=["*.json"])
    assert os.path.exists(os.path.join(model.dir, "config.json"))


def test_install_is_idempotent():
    runai_pull_lock.install()
    from vllm.transformers_utils import runai_utils

    wrapped = runai_utils.ObjectStorageModel.pull_files
    runai_pull_lock.install()
    assert runai_utils.ObjectStorageModel.pull_files is wrapped
    assert getattr(wrapped, runai_pull_lock._WRAPPED_FLAG, False)


def test_install_before_import_patches_on_import():
    code = textwrap.dedent(
        """
        import sys
        from vllm_torchtpu.platforms import runai_pull_lock
        sys.modules.pop("vllm.transformers_utils.runai_utils", None)
        runai_pull_lock.install()
        from vllm.transformers_utils import runai_utils
        print(getattr(runai_utils.ObjectStorageModel.pull_files,
                      runai_pull_lock._WRAPPED_FLAG, False))
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "True"
