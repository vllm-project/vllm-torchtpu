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
"""CPU unit tests for VLLM_TPU_COMPILE_ONLY config validation."""

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_torchtpu import envs


def _load_validate_fn(monkeypatch: pytest.MonkeyPatch):
    """Load _validate_compile_only_config from tpu_platform.py without torch_tpu."""
    vllm_mod = types.ModuleType("vllm")
    vllm_envs_mod = types.ModuleType("vllm.envs")
    vllm_envs_mod.VLLM_DISABLE_COMPILE_CACHE = False  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", vllm_mod)
    monkeypatch.setitem(sys.modules, "vllm.envs", vllm_envs_mod)

    tpu_platform_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "vllm_torchtpu"
        / "platforms"
        / "tpu_platform.py"
    )
    source = tpu_platform_path.read_text()
    start = source.index("def _validate_compile_only_config(")
    end = source.index("\n\ndef _validate_artifact_store_config(")
    ns: dict = {"envs": envs, "vllm_envs": vllm_envs_mod}
    exec(compile(source[start:end], str(tpu_platform_path), "exec"), ns)
    return ns["_validate_compile_only_config"], vllm_envs_mod


def _make_vllm_config(
    *,
    kv_cache_memory_bytes: int | None = None,
    num_gpu_blocks_override: int | None = None,
):
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            kv_cache_memory_bytes=kv_cache_memory_bytes,
            num_gpu_blocks_override=num_gpu_blocks_override,
        )
    )


def test_compile_only_env_default_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_TPU_COMPILE_ONLY", raising=False)
    assert envs.VLLM_TPU_COMPILE_ONLY is False
    monkeypatch.setenv("VLLM_TPU_COMPILE_ONLY", "1")
    assert envs.VLLM_TPU_COMPILE_ONLY is True


def test_validate_compile_only_noop_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VLLM_TPU_COMPILE_ONLY", raising=False)
    validate, _ = _load_validate_fn(monkeypatch)
    validate(_make_vllm_config())


def test_validate_compile_only_rejects_disabled_compile_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_TPU_COMPILE_ONLY", "1")
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "v6e-8")
    validate, vllm_envs_mod = _load_validate_fn(monkeypatch)
    vllm_envs_mod.VLLM_DISABLE_COMPILE_CACHE = True
    with pytest.raises(ValueError, match="VLLM_DISABLE_COMPILE_CACHE"):
        validate(_make_vllm_config(num_gpu_blocks_override=128))


def test_validate_compile_only_requires_kv_sizing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_TPU_COMPILE_ONLY", "1")
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "v6e-8")
    validate, _ = _load_validate_fn(monkeypatch)
    with pytest.raises(ValueError, match="explicit KV cache sizing"):
        validate(_make_vllm_config())


def test_validate_compile_only_requires_accelerator_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_TPU_COMPILE_ONLY", "1")
    monkeypatch.delenv("TPU_ACCELERATOR_TYPE", raising=False)
    validate, _ = _load_validate_fn(monkeypatch)
    with pytest.raises(ValueError, match="TPU_ACCELERATOR_TYPE"):
        validate(_make_vllm_config(num_gpu_blocks_override=128))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_gpu_blocks_override": 128},
        {"kv_cache_memory_bytes": 1 << 30},
    ],
)
def test_validate_compile_only_passes_with_valid_config(
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict,
) -> None:
    monkeypatch.setenv("VLLM_TPU_COMPILE_ONLY", "1")
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "tpu7x-8")
    validate, _ = _load_validate_fn(monkeypatch)
    validate(_make_vllm_config(**kwargs))
