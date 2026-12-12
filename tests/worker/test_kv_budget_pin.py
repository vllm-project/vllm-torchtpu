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


def test_pin_roundtrip_stabilizes_budget(tmp_path, monkeypatch):
    turn_on(monkeypatch, kv_budget_pin_tolerance=0.01)
    monkeypatch.setattr(pin, "_pin_dir", lambda: tmp_path)
    monkeypatch.setattr(pin, "pin_key", lambda cfg: "k1")
    cfg = SimpleNamespace(additional_config={})
    first = pin.pin_kv_budget(cfg, 100 * GIB, write=True)
    assert first == 100 * GIB
    # Next start measures a bit more: the recorded budget is reused.
    assert pin.pin_kv_budget(cfg, 100 * GIB + 170 * (1 << 20), write=True) == first
    # A rank that does not write still reads the same pin.
    assert pin.pin_kv_budget(cfg, 100 * GIB + 1, write=False) == first
    # Less HBM than recorded: the measured value wins and is recorded.
    lower = 100 * GIB - 1
    assert pin.pin_kv_budget(cfg, lower, write=True) == lower
    assert pin.pin_kv_budget(cfg, 100 * GIB, write=False) == lower


def test_pin_disabled(tmp_path, monkeypatch):
    monkeypatch.setattr(pin, "_pin_dir", lambda: tmp_path)
    monkeypatch.setattr(pin, "pin_key", lambda cfg: "k1")
    monkeypatch.setattr(model_features, "_current", model_features.SharedFeatures())
    cfg = SimpleNamespace(additional_config={})
    assert pin.pin_kv_budget(cfg, 5 * GIB, write=True) == 5 * GIB
    assert not list(tmp_path.iterdir())


def test_tolerance_is_the_model_feature(monkeypatch):
    cfg = SimpleNamespace(additional_config={})
    monkeypatch.setattr(model_features, "_current", model_features.SharedFeatures())
    assert pin.tolerance(cfg) == 0.0
    turn_on(monkeypatch, kv_budget_pin_tolerance=0.01)
    assert pin.tolerance(cfg) == 0.01


def test_tolerance_stays_out_of_the_compile_cache_key(monkeypatch):
    # The KV block count it leads to is hashed on its own; the tolerance must
    # not move the backbone, AOT or pin keys.
    turn_on(monkeypatch, kv_budget_pin_tolerance=0.01)
    assert model_features.non_default() == {"kv_budget_pin_tolerance": 0.01}
    assert model_features.compile_key_features() == {}


def _on(monkeypatch):
    turn_on(monkeypatch, kv_budget_pin_tolerance=0.01)


def test_pin_dir_is_under_the_vllm_cache_root(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    assert pin._pin_dir() == tmp_path / "kv_budget_pin"


def test_pin_key_follows_the_compile_hash_and_the_model(monkeypatch):
    from vllm_torchtpu.compilation import tpu_compiler

    def cfg(model, compile_hash):
        return SimpleNamespace(
            model_config=SimpleNamespace(model=model), h=compile_hash
        )

    monkeypatch.setattr(tpu_compiler, "compute_tpu_compilation_hash", lambda c: c.h)
    keys = {
        pin.pin_key(cfg(model, h)) for model in ("m/a", "m/b") for h in ("h1", "h2")
    }
    assert len(keys) == 4
    assert pin.pin_key(cfg("m/a", "h1")) == pin.pin_key(cfg("m/a", "h1"))
    assert pin.pin_key(cfg("m/a", "h1")).startswith("h1-")


@pytest.mark.parametrize(
    "record", ["{not json", "[]", '"5"', "{}", '{"bytes": "x"}', '{"bytes": null}']
)
def test_corrupt_record_keeps_the_measured_budget_and_heals(
    tmp_path, monkeypatch, record
):
    _on(monkeypatch)
    monkeypatch.setattr(pin, "_pin_dir", lambda: tmp_path)
    monkeypatch.setattr(pin, "pin_key", lambda cfg: "k1")
    path = tmp_path / "k1.json"
    path.write_text(record)
    # A rank that does not write leaves the record alone.
    assert pin.pin_kv_budget(SimpleNamespace(), 5 * GIB, write=False) == 5 * GIB
    assert path.read_text() == record
    # The writing rank replaces it, so the next start pins again.
    assert pin.pin_kv_budget(SimpleNamespace(), 5 * GIB, write=True) == 5 * GIB
    assert json.loads(path.read_text()) == {"bytes": 5 * GIB}
    assert pin.pin_kv_budget(SimpleNamespace(), 5 * GIB + 1, write=True) == 5 * GIB


def test_failed_write_keeps_the_budget_and_leaves_no_temp(tmp_path, monkeypatch):
    _on(monkeypatch)
    monkeypatch.setattr(pin, "_pin_dir", lambda: tmp_path)
    monkeypatch.setattr(pin, "pin_key", lambda cfg: "k1")
    seen_before_replace = []

    def failing_replace(src, dst):
        # The temp file holds the record by now; only the rename fails.
        seen_before_replace.append(sorted(p.name for p in tmp_path.iterdir()))
        raise OSError("disk full")

    monkeypatch.setattr(weight_utils.os, "replace", failing_replace)
    assert pin.pin_kv_budget(SimpleNamespace(), 5 * GIB, write=True) == 5 * GIB
    (names,) = seen_before_replace
    assert len(names) == 1 and names[0] != "k1.json"
    assert list(tmp_path.iterdir()) == []
