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
"""model_features: model directories turn shared features on per config."""

import dataclasses
import sys
import types
from types import SimpleNamespace

import pytest

from vllm_torchtpu import model_features, models


@dataclasses.dataclass(frozen=True)
class _Features(model_features.SharedFeatures):
    a: bool = False
    b: int = 0
    t: float = 0.0


@pytest.fixture(autouse=True)
def _features(monkeypatch):
    monkeypatch.setattr(model_features, "SharedFeatures", _Features)
    model_features.reset()
    yield
    monkeypatch.undo()
    model_features.reset()


def _config():
    return SimpleNamespace(model_config=SimpleNamespace())


def _directories(monkeypatch, **providers):
    for name, provider in providers.items():
        package = types.ModuleType(f"vllm_torchtpu.models.{name}")
        package.register = lambda: None
        if provider is not None:
            package.shared_features = provider
        monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setattr(models, "MODEL_DIRECTORIES", tuple(providers))


def test_listed_directories_ask_nothing_for_another_model(monkeypatch):
    monkeypatch.undo()
    model_features.reset()
    model_features.configure(
        SimpleNamespace(model_config=SimpleNamespace(architecture="Other"))
    )
    assert model_features.current() == model_features.SharedFeatures()


def test_no_directory_keeps_every_feature_at_its_default(monkeypatch):
    _directories(monkeypatch)
    model_features.configure(_config())
    assert model_features.current() == _Features()


def test_directories_merge_in_list_order(monkeypatch):
    seen = []

    def first(cfg):
        seen.append(cfg)
        return {"a": True, "b": 1}

    _directories(
        monkeypatch,
        fake_first=first,
        fake_plain=None,  # no shared_features
        fake_other=lambda cfg: {"b": 2, "t": 1},
        fake_none=lambda cfg: {},
    )
    cfg = _config()
    model_features.configure(cfg)
    assert seen == [cfg]
    assert model_features.current() == _Features(a=True, b=2, t=1)


def test_first_configure_wins(monkeypatch):
    calls = iter([{"a": True}, {"a": False}])
    _directories(monkeypatch, fake_dir=lambda cfg: next(calls))
    model_features.configure(None)  # no config yet: does not count
    assert model_features.current().a is False
    model_features.configure(_config())
    model_features.configure(_config())
    assert model_features.current().a is True
    model_features.reset()
    assert model_features.current().a is False
    model_features.configure(_config())
    assert model_features.current().a is False


@pytest.mark.parametrize(
    "asked, error",
    [
        ({"typo": True}, ValueError),
        ({"a": 1}, TypeError),
        ({"b": True}, TypeError),
        ({"b": 1.5}, TypeError),
        ({"t": "1"}, TypeError),
    ],
)
def test_unknown_names_and_wrong_types_raise(monkeypatch, asked, error):
    _directories(monkeypatch, fake_dir=lambda cfg: asked)
    with pytest.raises(error):
        model_features.configure(_config())
    assert model_features.current() == model_features.SharedFeatures()


def test_config_without_a_model_does_not_count(monkeypatch):
    _directories(monkeypatch, fake_dir=lambda cfg: {"a": cfg.model_config.a})
    model_features.configure(SimpleNamespace(model_config=None))  # VllmConfig()
    assert model_features.current().a is False
    model_features.configure(SimpleNamespace(model_config=SimpleNamespace(a=True)))
    assert model_features.current().a is True


def test_non_callable_shared_features_raises(monkeypatch):
    _directories(monkeypatch, fake_dir={"a": True})
    with pytest.raises(TypeError, match="fake_dir"):
        model_features.configure(_config())
    assert model_features.current() == model_features.SharedFeatures()


class _Stop(Exception):
    pass


def _spy_entry(monkeypatch):
    """Record configure / patch_registry.apply calls; stop at the first apply."""
    from vllm_torchtpu import patch_registry

    calls = []
    monkeypatch.setattr(
        model_features, "configure", lambda cfg: calls.append(("configure", cfg))
    )

    def apply(stage, **kwargs):
        calls.append(("apply", stage))
        raise _Stop

    monkeypatch.setattr(patch_registry, "apply", apply)
    return calls


def test_engine_core_configures_before_its_patches(monkeypatch):
    import vllm_torchtpu

    calls = _spy_entry(monkeypatch)
    cfg = _config()
    with pytest.raises(_Stop):
        vllm_torchtpu._run_engine_core_with_tpu_patches(vllm_config=cfg)
    assert calls == [("configure", cfg), ("apply", "engine_core")]


def test_worker_configures_before_its_patches(monkeypatch):
    from vllm_torchtpu.worker.tpu_worker import TPUWorker

    calls = _spy_entry(monkeypatch)
    cfg = _config()
    with pytest.raises(_Stop):
        TPUWorker(cfg, local_rank=0, rank=0, distributed_init_method="")
    assert calls == [("configure", cfg), ("apply", "worker_init")]
