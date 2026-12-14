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
import inspect
import sys
import types
from types import SimpleNamespace

import pytest

from vllm_torchtpu import model_features, models

_REAL_FEATURES = model_features.SharedFeatures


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
    # A model no directory registers.
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=["UnrelatedForCausalLM"],
            architecture="UnrelatedForCausalLM",
        ),
        additional_config={},
    )


def _directories(monkeypatch, **providers):
    for name, provider in providers.items():
        package = types.ModuleType(f"vllm_torchtpu.models.{name}")
        package.register = lambda: None
        if provider is not None:
            package.shared_features = provider
        monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setattr(models, "MODEL_DIRECTORIES", tuple(providers))


def test_listed_directories_keep_defaults_for_an_unrelated_model(monkeypatch):
    monkeypatch.undo()
    model_features.reset()
    model_features.configure(_config())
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


@pytest.mark.parametrize("returned", [None, {"a"}, ["ab", "cd"], True])
def test_shared_features_must_return_a_mapping(monkeypatch, returned):
    # A list of two-character strings would otherwise unpack into pairs.
    _directories(monkeypatch, fake_dir=lambda cfg: returned)
    with pytest.raises(TypeError, match="fake_dir"):
        model_features.configure(_config())
    assert model_features.current() == model_features.SharedFeatures()


def _fields_missing_why_off(cls) -> list[str]:
    """Fields of `cls` whose comment block (fields may share one) lacks an
    "Off by default" reason or a TODO(<owner>) naming the condition."""
    lines = inspect.getsource(cls).splitlines()
    missing = []
    for field in dataclasses.fields(cls):
        (i,) = [
            n for n, line in enumerate(lines) if line.startswith(f"    {field.name}:")
        ]
        block = []
        while i > 0 and lines[i - 1].strip():
            i -= 1
            block.append(lines[i].strip())
        comment = " ".join(line for line in block if line.startswith("#"))
        if "Off by default" not in comment or "TODO(" not in comment:
            missing.append(field.name)
    return missing


@dataclasses.dataclass(frozen=True)
class _CommentedFeatures:
    # Off by default: changes a graph. TODO(owner): default once measured.
    shared_a: bool = False
    shared_b: bool = False

    # Off by default: costs HBM.
    no_todo: bool = False

    # TODO(owner): default once measured.
    no_reason: bool = False


def test_every_field_says_why_it_is_off_and_what_makes_it_the_default():
    assert _fields_missing_why_off(_REAL_FEATURES) == []


def test_field_comment_check_catches_a_missing_reason_or_todo():
    assert _fields_missing_why_off(_CommentedFeatures) == ["no_todo", "no_reason"]


def test_non_default_lists_only_the_features_turned_on(monkeypatch):
    assert model_features.non_default() == {}
    _directories(monkeypatch, fake_dir=lambda cfg: {"a": True, "b": 0, "t": 2})
    model_features.configure(_config())
    assert model_features.non_default() == {"a": True, "t": 2}


def test_compile_key_features_leave_out_graph_neutral_fields(monkeypatch):
    @dataclasses.dataclass(frozen=True)
    class Features(model_features.SharedFeatures):
        graph: bool = False
        neutral: float = dataclasses.field(
            default=0.0, metadata=model_features.GRAPH_NEUTRAL
        )

    monkeypatch.setattr(model_features, "SharedFeatures", Features)
    # Real fields may be graph-neutral too; check only the two declared here.
    neutral = model_features.graph_neutral_fields()
    assert "neutral" in neutral and "graph" not in neutral
    monkeypatch.setattr(model_features, "_current", Features(neutral=0.5))
    assert model_features.non_default() == {"neutral": 0.5}
    assert model_features.compile_key_features() == {}
    monkeypatch.setattr(model_features, "_current", Features(graph=True, neutral=0.5))
    assert model_features.compile_key_features() == {"graph": True}


def test_graph_neutral_marker_is_read_only():
    # Field metadata keeps a view of the marker: a write would unmark (or
    # mark) every field at once.
    with pytest.raises(TypeError):
        model_features.GRAPH_NEUTRAL["compile_key"] = True
    assert model_features.GRAPH_NEUTRAL == {"compile_key": False}


def test_gil_switch_interval_us_stays_out_of_the_compile_cache_key(monkeypatch):
    # The real field is declared GRAPH_NEUTRAL, so turning it on keeps the
    # TPU compile cache key.
    monkeypatch.setattr(model_features, "SharedFeatures", _REAL_FEATURES)
    monkeypatch.setattr(
        model_features, "_current", _REAL_FEATURES(gil_switch_interval_us=200)
    )
    assert model_features.non_default() == {"gil_switch_interval_us": 200}
    assert model_features.compile_key_features() == {}


def test_turn_on_goes_through_a_listed_directory(monkeypatch):
    from model_features_test_utils import TEST_ARCHITECTURE, turn_on

    features = turn_on(monkeypatch, a=True, b=3)
    assert features == model_features.current() == _Features(a=True, b=3)
    assert models.MODEL_DIRECTORIES[-1] == "_shared_features_test_directory"
    # Only a config of the test architecture gets them.
    model_features.reset()
    model_features.configure(_config())
    assert model_features.current() == _Features()
    model_features.reset()
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=[TEST_ARCHITECTURE], architecture=TEST_ARCHITECTURE
        )
    )
    assert turn_on(monkeypatch, config, b=1) == _Features(b=1)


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


@pytest.mark.parametrize("interval_us", [None, 0, 200])
def test_gil_switch_interval(monkeypatch, interval_us):
    monkeypatch.undo()  # the real SharedFeatures
    model_features.reset()
    calls = []
    monkeypatch.setattr(sys, "setswitchinterval", calls.append)
    asked = {} if interval_us is None else {"gil_switch_interval_us": interval_us}
    _directories(monkeypatch, fake_dir=lambda cfg: asked)
    model_features.configure(_config())
    assert calls == ([200e-6] if interval_us == 200 else [])


def test_gil_switch_interval_rejects_negative():
    with pytest.raises(ValueError):
        model_features.SharedFeatures(gil_switch_interval_us=-1)


def test_reset_restores_the_switch_interval(monkeypatch):
    # configure() really changes the interval here (no setswitchinterval stub).
    monkeypatch.undo()  # the real SharedFeatures
    model_features.reset()
    before = sys.getswitchinterval()
    _directories(monkeypatch, fake_dir=lambda cfg: {"gil_switch_interval_us": 200})
    model_features.configure(_config())
    assert sys.getswitchinterval() == pytest.approx(200e-6)
    assert sys.getswitchinterval() != pytest.approx(before)
    model_features.reset()
    assert sys.getswitchinterval() == pytest.approx(before)
