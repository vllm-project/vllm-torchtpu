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
"""Tests for serializing ObjectStorageModel.pull_files across API servers."""

import contextlib
import json
import logging
import multiprocessing
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from vllm.transformers_utils import runai_utils

from vllm_torchtpu import model_loader_patches as mlp


def _install_fresh_patch(monkeypatch, fake_runai_pull) -> None:
    monkeypatch.setattr(runai_utils, "runai_pull_files", fake_runai_pull)
    orig_cls_pull = runai_utils.ObjectStorageModel.pull_files
    monkeypatch.setattr(
        runai_utils.ObjectStorageModel,
        "pull_files",
        orig_cls_pull.__wrapped__
        if getattr(orig_cls_pull, "_tpu_pull_locked", False)
        else orig_cls_pull,
    )
    mlp.patch_runai_object_storage_pull_lock()
    # Idempotent re-apply.
    mlp.patch_runai_object_storage_pull_lock()


def _mp_pull_worker(
    mirror_dir: str,
    active_dir: str,
    calls_dir: str,
    barrier,
    allow_pattern: list[str] | None,
    ignore_pattern: list[str] | None,
) -> None:
    os.makedirs(active_dir, exist_ok=True)
    os.makedirs(calls_dir, exist_ok=True)

    def fake_runai_pull(model_path, target_dir, allow_pat, ignore_pat):
        active_file = os.path.join(active_dir, str(os.getpid()))
        with open(active_file, "w", encoding="utf-8") as fh:
            fh.write(str(os.getpid()))
        try:
            seen_active = len(os.listdir(active_dir))
            time.sleep(0.15)
            seen_active = max(seen_active, len(os.listdir(active_dir)))
            tok_path = os.path.join(target_dir, "tokenizer.json")
            with open(tok_path, "w", encoding="utf-8") as fh:
                json.dump({"pid": os.getpid()}, fh)
            call_path = os.path.join(
                calls_dir, f"{os.getpid()}_{uuid.uuid4().hex}.json"
            )
            with open(call_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "pid": os.getpid(),
                        "model_path": model_path,
                        "allow_pattern": allow_pat,
                        "ignore_pattern": ignore_pat,
                        "max_seen_active": seen_active,
                    },
                    fh,
                )
        finally:
            if os.path.exists(active_file):
                os.remove(active_file)

    runai_utils.runai_pull_files = fake_runai_pull
    mlp.patch_runai_object_storage_pull_lock()

    obj = runai_utils.ObjectStorageModel.__new__(runai_utils.ObjectStorageModel)
    obj.dir = mirror_dir
    barrier.wait(timeout=60)
    obj.pull_files(
        model_path="gs://b/m",
        allow_pattern=allow_pattern,
        ignore_pattern=ignore_pattern,
    )


def _run_spawned_workers(ctx, targets_args: list[tuple]) -> None:
    procs = [ctx.Process(target=_mp_pull_worker, args=args) for args in targets_args]
    for proc in procs:
        proc.start()
    deadline = time.monotonic() + 120
    try:
        for proc in procs:
            proc.join(timeout=max(0.0, deadline - time.monotonic()))
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.kill()
                proc.join()
    assert [proc.exitcode for proc in procs] == [0] * len(procs)


def test_runai_pull_lock_serializes_and_deduplicates(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_TPU_RUNAI_PULL_LAUNCH_ID", "sentinel")
    monkeypatch.delenv("VLLM_TPU_RUNAI_PULL_LAUNCH_ID", raising=False)
    calls: list[tuple[str, tuple | None, tuple | None]] = []
    active = 0
    max_active = 0
    state_lock = threading.Lock()
    fail_once = {"flag": True}

    def fake_runai_pull(model_path, target_dir, allow_pattern, ignore_pattern):
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
            calls.append(
                (
                    model_path,
                    tuple(allow_pattern) if allow_pattern is not None else None,
                    tuple(ignore_pattern) if ignore_pattern is not None else None,
                )
            )
            should_fail = fail_once["flag"] and ignore_pattern is not None
            if should_fail:
                fail_once["flag"] = False
        try:
            time.sleep(0.05)
            tok_path = os.path.join(target_dir, "tokenizer.json")
            with open(tok_path, "w", encoding="utf-8") as fh:
                json.dump({"ok": True}, fh)
            if should_fail:
                raise RuntimeError("simulated interrupted pull")
        finally:
            with state_lock:
                active -= 1

    _install_fresh_patch(monkeypatch, fake_runai_pull)

    obj = runai_utils.ObjectStorageModel.__new__(runai_utils.ObjectStorageModel)
    obj.dir = str(tmp_path / "model_streamer_hash")

    # 4 concurrent callers with allow_pattern: strictly serialized, only 1 pull
    # runs, and any exception in a worker propagates via fut.result().
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(
                obj.pull_files,
                model_path="gs://b/m",
                allow_pattern=["*.json"],
            )
            for _ in range(4)
        ]
        for fut in futs:
            fut.result()

    assert max_active == 1
    assert len(calls) == 1
    with open(tmp_path / "model_streamer_hash" / "tokenizer.json") as fh:
        assert json.load(fh) == {"ok": True}

    # Different pattern (ignore_pattern) still runs; failed pull writes no
    # sentinel so the retry succeeds and then deduplicates.
    with contextlib.suppress(RuntimeError):
        obj.pull_files(model_path="gs://b/m", ignore_pattern=["*.safetensors"])
    assert len(calls) == 2
    obj.pull_files(model_path="gs://b/m", ignore_pattern=["*.safetensors"])
    obj.pull_files(model_path="gs://b/m/", ignore_pattern=["*.safetensors"])
    assert len(calls) == 3
    assert max_active == 1
    assert not any(
        name.startswith("tmp") or ".tmp." in name for name in os.listdir(obj.dir)
    )


def test_runai_pull_lock_refreshes_on_new_launch(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("VLLM_TPU_RUNAI_PULL_LAUNCH_ID", "sentinel")
    monkeypatch.delenv("VLLM_TPU_RUNAI_PULL_LAUNCH_ID", raising=False)
    version = {"tag": "v1"}
    calls: list[str] = []

    def fake_runai_pull(model_path, target_dir, allow_pattern, ignore_pattern):
        calls.append(version["tag"])
        tok_path = os.path.join(target_dir, "tokenizer.json")
        with open(tok_path, "w", encoding="utf-8") as fh:
            json.dump({"version": version["tag"]}, fh)

    _install_fresh_patch(monkeypatch, fake_runai_pull)
    launch_1 = os.environ["VLLM_TPU_RUNAI_PULL_LAUNCH_ID"]
    assert launch_1

    obj = runai_utils.ObjectStorageModel.__new__(runai_utils.ObjectStorageModel)
    obj.dir = str(tmp_path / "model_streamer_hash")

    with caplog.at_level(logging.INFO, logger=mlp.logger.name):
        obj.pull_files(model_path="gs://b/m", allow_pattern=["*.json"])
        obj.pull_files(model_path="gs://b/m", allow_pattern=["*.json"])
    assert calls == ["v1"]
    assert any("Skipping duplicate Run:AI pull" in r.message for r in caplog.records)
    with open(tmp_path / "model_streamer_hash" / "tokenizer.json") as fh:
        assert json.load(fh) == {"version": "v1"}

    # Simulate a server restart with updated upstream files and a fresh env.
    monkeypatch.delenv("VLLM_TPU_RUNAI_PULL_LAUNCH_ID", raising=False)
    version["tag"] = "v2"
    obj.pull_files(model_path="gs://b/m", allow_pattern=["*.json"])
    assert os.environ["VLLM_TPU_RUNAI_PULL_LAUNCH_ID"] != launch_1
    assert calls == ["v1", "v2"]
    with open(tmp_path / "model_streamer_hash" / "tokenizer.json") as fh:
        assert json.load(fh) == {"version": "v2"}

    # A sibling process in launch 2 deduplicates again.
    obj.pull_files(model_path="gs://b/m", allow_pattern=["*.json"])
    assert calls == ["v1", "v2"]

    # Corrupt sentinel is ignored and repaired rather than trusted.
    sentinel_files = [f for f in os.listdir(obj.dir) if f.endswith(".complete")]
    assert len(sentinel_files) == 1
    with open(os.path.join(obj.dir, sentinel_files[0]), "w", encoding="utf-8") as fh:
        fh.write("{corrupt")
    version["tag"] = "v3"
    obj.pull_files(model_path="gs://b/m", allow_pattern=["*.json"])
    assert calls == ["v1", "v2", "v3"]


def test_runai_pull_lock_serializes_across_processes(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_TPU_RUNAI_PULL_LAUNCH_ID", uuid.uuid4().hex)

    ctx = multiprocessing.get_context("spawn")

    # 1) Same launch ID + same pattern across 3 processes: strictly serialized,
    #    only 1 pull runs, and the other 2 deduplicate.
    mirror_dedup = tmp_path / "mirror_dedup"
    active_dedup = tmp_path / "active_dedup"
    calls_dedup = tmp_path / "calls_dedup"
    barrier_dedup = ctx.Barrier(3)
    _run_spawned_workers(
        ctx,
        [
            (
                str(mirror_dedup),
                str(active_dedup),
                str(calls_dedup),
                barrier_dedup,
                ["*.json"],
                None,
            )
            for _ in range(3)
        ],
    )
    dedup_records = [
        json.loads((calls_dedup / name).read_text()) for name in os.listdir(calls_dedup)
    ]
    assert len(dedup_records) == 1
    assert dedup_records[0]["max_seen_active"] == 1
    with open(mirror_dedup / "tokenizer.json", encoding="utf-8") as fh:
        assert "pid" in json.load(fh)

    # 2) Different patterns across 2 concurrent processes: both must pull, and
    #    filelock must keep them mutually exclusive (max_seen_active == 1).
    mirror_mutex = tmp_path / "mirror_mutex"
    active_mutex = tmp_path / "active_mutex"
    calls_mutex = tmp_path / "calls_mutex"
    barrier_mutex = ctx.Barrier(2)
    _run_spawned_workers(
        ctx,
        [
            (
                str(mirror_mutex),
                str(active_mutex),
                str(calls_mutex),
                barrier_mutex,
                ["*.json"],
                None,
            ),
            (
                str(mirror_mutex),
                str(active_mutex),
                str(calls_mutex),
                barrier_mutex,
                None,
                ["*.safetensors"],
            ),
        ],
    )
    mutex_records = [
        json.loads((calls_mutex / name).read_text()) for name in os.listdir(calls_mutex)
    ]
    assert len(mutex_records) == 2
    assert max(r["max_seen_active"] for r in mutex_records) == 1
