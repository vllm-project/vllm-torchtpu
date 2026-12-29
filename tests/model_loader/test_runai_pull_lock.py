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
import os
import threading
import time

from vllm.transformers_utils import runai_utils

from vllm_torchtpu import model_loader_patches as mlp


def test_runai_pull_lock_serializes_and_deduplicates(tmp_path, monkeypatch):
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

    monkeypatch.setattr(runai_utils, "runai_pull_files", fake_runai_pull)
    # Force a fresh wrap against the monkeypatched function.
    orig_cls_pull = runai_utils.ObjectStorageModel.pull_files
    monkeypatch.setattr(
        runai_utils.ObjectStorageModel,
        "pull_files",
        runai_utils.ObjectStorageModel.pull_files.__wrapped__
        if getattr(orig_cls_pull, "_tpu_pull_locked", False)
        else orig_cls_pull,
    )
    mlp.patch_runai_object_storage_pull_lock()
    # Idempotent re-apply.
    mlp.patch_runai_object_storage_pull_lock()

    obj = runai_utils.ObjectStorageModel.__new__(runai_utils.ObjectStorageModel)
    obj.dir = str(tmp_path / "model_streamer_hash")

    # 4 concurrent ApiServer callers with allow_pattern: strictly serialized,
    # only 1 actual pull runs.
    threads = [
        threading.Thread(
            target=obj.pull_files,
            kwargs={"model_path": "gs://b/m", "allow_pattern": ["*.json"]},
        )
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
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
    assert not any(name.endswith(f".tmp.{os.getpid()}") for name in os.listdir(obj.dir))
