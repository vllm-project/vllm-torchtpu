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
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from model_features_test_utils import turn_on
from vllm.model_executor.model_loader import weight_utils

from vllm_torchtpu import model_features
from vllm_torchtpu.worker import kv_budget_pin as pin

GIB = 1 << 30


@pytest.mark.parametrize(
    ("measured", "recorded", "tol", "expected"),
    [
        (100 * GIB, None, 0.01, 100 * GIB),  # nothing recorded yet
        (100 * GIB, 99.5 * GIB, 0.01, 99.5 * GIB),  # fits, within tolerance
        (100 * GIB, 100 * GIB, 0.01, 100 * GIB),  # identical
        (100 * GIB, 100.2 * GIB, 0.01, 100 * GIB),  # does not fit: measured
        (100 * GIB, 98 * GIB, 0.01, 100 * GIB),  # too far below: measured
        (100 * GIB, 99.5 * GIB, 0.0, 100 * GIB),  # disabled
    ],
)
def test_choose_budget(measured, recorded, tol, expected):
    rec = None if recorded is None else int(recorded)
    assert pin.choose_budget(int(measured), rec, tol) == int(expected)


@pytest.fixture
def record(tmp_path, monkeypatch):
    """Point the record path at a temp file; returns that file."""
    path = tmp_path / "rank_0_0.json"
    monkeypatch.setattr(pin, "record_path", lambda cfg: str(path))
    return path


def _on(monkeypatch, tol=0.01):
    turn_on(monkeypatch, kv_budget_pin_tolerance=tol)


def test_pin_roundtrip_stabilizes_budget(record, monkeypatch):
    _on(monkeypatch)
    cfg = SimpleNamespace()
    first = pin.pin_kv_budget(cfg, 100 * GIB)
    assert first == 100 * GIB
    assert json.loads(record.read_text()) == {"bytes": first}
    # Next start measures a bit more: the recorded budget is reused.
    assert pin.pin_kv_budget(cfg, 100 * GIB + 170 * (1 << 20)) == first
    # Less HBM than recorded: the measured value wins and is recorded.
    lower = 100 * GIB - 1
    assert pin.pin_kv_budget(cfg, lower) == lower
    assert pin.pin_kv_budget(cfg, 100 * GIB) == lower


def test_pin_disabled(record, monkeypatch):
    monkeypatch.setattr(model_features, "_current", model_features.SharedFeatures())
    assert pin.pin_kv_budget(SimpleNamespace(), 5 * GIB) == 5 * GIB
    assert not record.exists()


@pytest.mark.parametrize("tol", [math.nan, math.inf, -0.1, 1.0, 1.5])
def test_bad_tolerance_is_rejected(record, monkeypatch, tol):
    _on(monkeypatch, tol)
    record.write_text(json.dumps({"bytes": 1}))
    with pytest.raises(ValueError, match="kv_budget_pin_tolerance"):
        pin.pin_kv_budget(SimpleNamespace(), 5 * GIB)


def test_tolerance_stays_out_of_the_compile_cache_key(monkeypatch):
    # The KV block count it leads to is hashed on its own; the tolerance must
    # not move the backbone, AOT or pin keys.
    _on(monkeypatch)
    assert model_features.non_default() == {"kv_budget_pin_tolerance": 0.01}
    assert model_features.compile_key_features() == {}


def _real_config(tensor_parallel_size, rank=0, dp_index=0, gpu_memory_utilization=None):
    from vllm.config import CacheConfig, DeviceConfig, ParallelConfig, VllmConfig

    cfg = VllmConfig(
        cache_config=CacheConfig(gpu_memory_utilization=gpu_memory_utilization),
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(tensor_parallel_size=tensor_parallel_size),
    )
    cfg.parallel_config.rank = rank
    cfg.parallel_config.data_parallel_index = dp_index
    return cfg


@pytest.fixture
def cache_root(tmp_path, monkeypatch):
    from vllm_torchtpu.compilation import tpu_compiler

    # A TP size above 1 looks up the TPU topology at config time.
    monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "2x1")
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    # The TPU-only factors need a model; they are the same for both configs.
    monkeypatch.setattr(
        tpu_compiler,
        "compute_tpu_compilation_hash",
        lambda cfg, include_kv=True: "tpu-hash",
    )
    return tmp_path


def test_record_path_differs_by_tensor_parallel_size(cache_root, monkeypatch):
    _on(monkeypatch)
    tp1, tp2 = _real_config(1), _real_config(2)
    p1, p2 = pin.record_path(tp1), pin.record_path(tp2)
    assert p1 != p2
    for p in (p1, p2):
        assert p.startswith(str(cache_root / "kv_budget_pin") + "/")
        assert p.endswith("/rank_0_0.json")
    # One config's record does not pin the other.
    assert pin.pin_kv_budget(tp1, 100 * GIB) == 100 * GIB
    assert pin.pin_kv_budget(tp2, 100 * GIB + 1) == 100 * GIB + 1
    assert json.loads(Path(p1).read_text()) == {"bytes": 100 * GIB}


def test_record_path_differs_by_gpu_memory_utilization(cache_root, monkeypatch):
    _on(monkeypatch)
    a = _real_config(1, gpu_memory_utilization=0.9)
    b = _real_config(1, gpu_memory_utilization=0.8)
    pa, pb = pin.record_path(a), pin.record_path(b)
    assert pa != pb
    assert pa.endswith("/gpu_memory_utilization_0.9/rank_0_0.json")
    assert pin.pin_kv_budget(a, 100 * GIB) == 100 * GIB
    # The other config measures less; it records its own budget.
    assert pin.pin_kv_budget(b, 88 * GIB) == 88 * GIB
    # The first config's record is still there and pins its next start.
    assert json.loads(Path(pa).read_text()) == {"bytes": 100 * GIB}
    assert pin.pin_kv_budget(a, 100 * GIB + 1) == 100 * GIB


def test_every_rank_keeps_its_own_record(cache_root, monkeypatch):
    _on(monkeypatch)
    r0, r1 = _real_config(2, rank=0), _real_config(2, rank=1)
    assert pin.record_path(r1).endswith("/rank_1_0.json")
    assert pin.record_path(_real_config(2, dp_index=1)).endswith("/rank_0_1.json")
    assert pin.pin_kv_budget(r0, 100 * GIB) == 100 * GIB
    # Rank 1 measures less: it records its own budget, not rank 0's.
    assert pin.pin_kv_budget(r1, 99 * GIB) == 99 * GIB
    # Next start: each rank gets its own record back.
    assert pin.pin_kv_budget(r0, 100 * GIB + 1) == 100 * GIB
    assert pin.pin_kv_budget(r1, 99 * GIB + 1) == 99 * GIB


@pytest.mark.parametrize(
    "content", ["{not json", "[]", '"5"', "{}", '{"bytes": "x"}', '{"bytes": null}']
)
def test_corrupt_record_keeps_the_measured_budget_and_heals(
    record, monkeypatch, content
):
    _on(monkeypatch)
    record.write_text(content)
    # The rank replaces it, so the next start pins again.
    assert pin.pin_kv_budget(SimpleNamespace(), 5 * GIB) == 5 * GIB
    assert json.loads(record.read_text()) == {"bytes": 5 * GIB}
    assert pin.pin_kv_budget(SimpleNamespace(), 5 * GIB + 1) == 5 * GIB


def test_failed_write_keeps_the_budget_and_leaves_no_temp(record, monkeypatch):
    _on(monkeypatch)
    tmp_path = record.parent
    seen_before_replace = []

    def failing_replace(src, dst):
        # The temp file holds the record by now; only the rename fails.
        seen_before_replace.append(sorted(p.name for p in tmp_path.iterdir()))
        raise OSError("disk full")

    monkeypatch.setattr(weight_utils.os, "replace", failing_replace)
    assert pin.pin_kv_budget(SimpleNamespace(), 5 * GIB) == 5 * GIB
    (names,) = seen_before_replace
    assert len(names) == 1 and names[0] != record.name
    assert list(tmp_path.iterdir()) == []
