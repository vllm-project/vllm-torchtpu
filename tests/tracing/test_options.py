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
import pytest

from vllm_torchtpu.tracing.options import (
    extract_torch_profiler_kwargs,
    parse_profile_options,
    resolve_profile_dir_and_opts,
)


def test_resolve_profile_dir_only():
    profile_dir, standard, advanced = resolve_profile_dir_and_opts(
        "/tmp/base", "my_run_123"
    )
    assert profile_dir == "/tmp/base/my_run_123"
    assert standard == {
        "host_tracer_level": 2,
        "device_tracer_level": 1,
        "python_tracer_level": 1,
    }
    assert advanced == {
        "tpu_trace_mode": "TRACE_COMPUTE",
        "tpu_num_sparse_cores_to_trace": 1,
        "tpu_num_sparse_core_tiles_to_trace": 1,
    }


def test_resolve_with_options():
    profile_dir, standard, advanced = resolve_profile_dir_and_opts(
        "/tmp/base", "host_tracer_level:3;e2e_true:true;random_str:hello;"
    )
    assert profile_dir == "/tmp/base"
    assert standard == {
        "host_tracer_level": 3,
        "device_tracer_level": 1,
        "python_tracer_level": 1,
    }
    assert advanced == {
        "e2e_true": True,
        "random_str": "hello",
        "tpu_trace_mode": "TRACE_COMPUTE",
        "tpu_num_sparse_cores_to_trace": 1,
        "tpu_num_sparse_core_tiles_to_trace": 1,
    }


def test_parse_profile_options_invalid():
    with pytest.raises(ValueError, match="Invalid profile option format"):
        parse_profile_options("host_tracer_level-3;")


def test_parse_profile_options_invalid_chars():
    with pytest.raises(ValueError, match="Invalid characters in option value"):
        parse_profile_options("host_tracer_level:3$%#;")


def test_parse_profile_options_none_or_empty():
    s, a = parse_profile_options(None)
    assert s == {}
    assert a == {}

    s, a = parse_profile_options("   ")
    assert s == {}
    assert a == {}


def test_resolve_with_profiler_kwargs():
    profile_dir, standard, advanced = resolve_profile_dir_and_opts(
        "/tmp/base",
        None,
        profiler_kwargs={
            "host_tracer_level": 3,
            "e2e_enable_fw_throttle": True,
            "tpu_trace_mode": "TRACE_COMPUTE_AND_SYNC",
        },
    )
    assert profile_dir == "/tmp/base"
    assert standard == {
        "host_tracer_level": 3,
        "device_tracer_level": 1,
        "python_tracer_level": 1,
    }
    assert advanced == {
        "e2e_enable_fw_throttle": True,
        "tpu_trace_mode": "TRACE_COMPUTE_AND_SYNC",
        "tpu_num_sparse_cores_to_trace": 1,
        "tpu_num_sparse_core_tiles_to_trace": 1,
    }


def test_resolve_with_profile_prefix_and_profiler_kwargs():
    profile_dir, standard, advanced = resolve_profile_dir_and_opts(
        "/tmp/base",
        "custom_run",
        profiler_kwargs={"host_tracer_level": 3, "e2e_true": "true"},
    )
    assert profile_dir == "/tmp/base/custom_run"
    assert standard["host_tracer_level"] == 3
    assert advanced["e2e_true"] is True


def test_resolve_with_env_vars(monkeypatch):
    monkeypatch.setenv("PYTHON_TRACER_LEVEL", "0")
    monkeypatch.setenv("HOST_TRACER_LEVEL", "1")
    monkeypatch.setenv("DEVICE_TRACER_LEVEL", "2")
    monkeypatch.setenv("TPU_TRACE_MODE", "TRACE_COMPUTE_AND_SYNC")
    profile_dir, standard, advanced = resolve_profile_dir_and_opts("/tmp/base")
    assert standard["python_tracer_level"] == 0
    assert standard["host_tracer_level"] == 1
    assert standard["device_tracer_level"] == 2
    assert advanced["tpu_trace_mode"] == "TRACE_COMPUTE_AND_SYNC"


def test_resolve_with_nested_experimental_options():
    profile_dir, standard, advanced = resolve_profile_dir_and_opts(
        "/tmp/base",
        "nested_run",
        profiler_kwargs={
            "host_tracer_level": 3,
            "experimental_options": {
                "tpu_trace_mode": "TRACE_COMPUTE_AND_SYNC",
                "tpu_num_sparse_cores_to_trace": 2,
                "e2e_enable_fw_throttle_event": True,
            },
        },
    )
    assert profile_dir == "/tmp/base/nested_run"
    assert standard["host_tracer_level"] == 3
    assert advanced == {
        "tpu_trace_mode": "TRACE_COMPUTE_AND_SYNC",
        "tpu_num_sparse_cores_to_trace": 2,
        "tpu_num_sparse_core_tiles_to_trace": 1,
        "e2e_enable_fw_throttle_event": True,
    }


def test_flat_options_override_nested_without_mutating_the_request():
    nested = {"tpu_num_sparse_cores_to_trace": 1}
    options = {"tpu_num_sparse_cores_to_trace": 2, "experimental_options": nested}
    _, _, advanced = resolve_profile_dir_and_opts("/tmp/base", profiler_kwargs=options)
    assert advanced["tpu_num_sparse_cores_to_trace"] == 2
    assert nested == {"tpu_num_sparse_cores_to_trace": 1}


@pytest.mark.parametrize(
    "invalid", [42, {"record_shapes": True}, {"host_tracer_level": 2}]
)
def test_invalid_experimental_options(invalid):
    with pytest.raises(ValueError, match="experimental_options"):
        resolve_profile_dir_and_opts(
            "/tmp/base", profiler_kwargs={"experimental_options": invalid}
        )


@pytest.mark.parametrize(
    "key",
    ["record_shapes", "profile_memory", "with_stack", "with_flops", "with_modules"],
)
def test_torch_flags_are_not_tpu_options(key):
    options = {key: False, "host_tracer_level": 3}
    _, _, advanced = resolve_profile_dir_and_opts("/tmp/base", profiler_kwargs=options)
    assert key not in advanced
    assert extract_torch_profiler_kwargs(options) == {key: False}
    with pytest.raises(ValueError, match=key):
        extract_torch_profiler_kwargs({key: "false"})


def test_nested_directory_prefix_uses_upstream_validation():
    with pytest.raises(ValueError, match="profile_prefix"):
        resolve_profile_dir_and_opts(
            "/tmp/base", profiler_kwargs={"profile_prefix": "bad name"}
        )
