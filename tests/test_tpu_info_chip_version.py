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
"""The TPU chip an accelerator type names, and which dtypes its MXU multiplies."""

import logging
import re
from types import SimpleNamespace

import jax.numpy as jnp
import pytest
from jax._src import xla_bridge
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import tpu_info


@pytest.fixture(autouse=True)
def _uncached_chip_version():
    # get_chip_version caches by argument, and a cached answer logs nothing.
    tpu_info.get_chip_version.cache_clear()
    yield
    tpu_info.get_chip_version.cache_clear()


@pytest.mark.parametrize(
    ("accelerator_type", "chip"),
    [
        ("tpu7x", pltpu.ChipVersion.TPU_7X),
        ("tpu7x-8", pltpu.ChipVersion.TPU_7X),
        ("v7x-16", pltpu.ChipVersion.TPU_7X),
        (" TPU7X-8\n", pltpu.ChipVersion.TPU_7X),
        ("v6e", pltpu.ChipVersion.TPU_V6E),
        ("v6e-8", pltpu.ChipVersion.TPU_V6E),
        ("v5litepod-8", pltpu.ChipVersion.TPU_V5E),
    ],
)
def test_an_accelerator_type_names_its_chip(accelerator_type, chip):
    assert tpu_info.parse_chip_version(accelerator_type) is chip
    assert tpu_info.get_chip_version(accelerator_type) is chip


@pytest.mark.parametrize("accelerator_type", ["tpu6e", "v6ee", "tpu7xx", "foo-8"])
def test_a_type_that_names_no_chip(accelerator_type, caplog):
    # The strict lookup raises. get_chip_version takes the type for TPU7x and
    # says so.
    with pytest.raises(ValueError, match=re.escape(repr(accelerator_type))):
        tpu_info.parse_chip_version(accelerator_type)
    with caplog.at_level(logging.WARNING):
        assert tpu_info.get_chip_version(accelerator_type) is pltpu.ChipVersion.TPU_7X
    assert f"{accelerator_type!r}; defaulting to TPU7x" in caplog.text


def test_no_accelerator_type(monkeypatch, caplog):
    # Neither TPU_ACCELERATOR_TYPE nor the GCE metadata names one.
    monkeypatch.setattr(tpu_info, "get_tpu_type", lambda: None)
    with pytest.raises(ValueError, match="''"):
        tpu_info.parse_chip_version("")
    with caplog.at_level(logging.WARNING):
        assert tpu_info.get_chip_version() is pltpu.ChipVersion.TPU_7X
    assert "defaulting to TPU7x" in caplog.text


def test_get_num_cores_per_chip_does_not_cache_the_import_time_chip(monkeypatch):
    # A Ray worker logs its TPU info during `import vllm` and receives the
    # driver's TPU_ACCELERATOR_TYPE only later, in initialize_worker.
    monkeypatch.setattr(tpu_info, "get_tpu_type", lambda: None)
    with pytest.raises(ValueError, match="Unrecognized TPU accelerator type ''"):
        tpu_info.get_num_cores_per_chip()

    monkeypatch.setattr(tpu_info, "get_tpu_type", lambda: "v6e-8")
    assert tpu_info.get_chip_version() is pltpu.ChipVersion.TPU_V6E


FP8 = "float8_e4m3fn"


@pytest.mark.parametrize("fp8", [FP8, jnp.float8_e4m3fn])
@pytest.mark.parametrize(
    "tpu_type",
    ["tpu7-4", "tpu7x-8", "v7x-16", "tpu8i-4", "tpu8i", "tpu8t-4", "tpu8t"],
)
def test_a_chip_with_native_fp8_matmul(tpu_type, fp8):
    assert tpu_info.is_matmul_supported(tpu_type, fp8, fp8) is True


@pytest.mark.parametrize("fp8", [FP8, jnp.float8_e4m3fn])
@pytest.mark.parametrize(
    "tpu_type",
    ["v4-8", "v5p-8", "v5litepod-8", "v6e-8", "tpu99-4", "tpu7xx-8", "", None],
)
def test_a_type_without_native_fp8_matmul(tpu_type, fp8):
    # Older chips, and types that name no chip, answer False instead of raising.
    assert tpu_info.is_matmul_supported(tpu_type, fp8, fp8) is False


@pytest.mark.parametrize(
    ("tpu_type", "lhs", "rhs", "supported"),
    [
        ("v4-8", "bfloat16", "bfloat16", True),
        ("v6e-8", "bfloat16", "bfloat16", True),
        ("tpu7x-8", "bfloat16", FP8, True),
        ("v6e-8", "bfloat16", FP8, False),
        ("tpu8i-4", FP8, "int4", True),
        ("tpu7x-8", FP8, "int4", False),
    ],
)
def test_matmul_support_depends_on_both_dtypes(tpu_type, lhs, rhs, supported):
    assert tpu_info.is_matmul_supported(tpu_type, lhs, rhs) is supported


def test_an_invalid_dtype_raises():
    # Only the accelerator type falls back to False; a bad dtype is a bug.
    with pytest.raises(TypeError, match="not understood"):
        tpu_info.is_matmul_supported("tpu7x-8", "float8", FP8)


def test_is_matmul_supported_never_opens_the_tpu(monkeypatch):
    # Host-side callers run before any TPU client exists: no backend or device
    # query, only JAX's static per-chip table.
    def fail(*_args: object, **_kwargs: object) -> None:
        msg = "the TPU must not be opened"
        raise AssertionError(msg)

    monkeypatch.setattr(pltpu, "get_tpu_info", fail)
    monkeypatch.setattr(xla_bridge, "backends", fail)
    monkeypatch.setattr(xla_bridge, "get_backend", fail)
    native_fp8 = set()
    for chip in pltpu.ChipVersion:
        info = pltpu.get_tpu_info_for_chip(chip, 1)
        native = info.is_matmul_supported(jnp.float8_e4m3fn, jnp.float8_e4m3fn)
        answer = tpu_info.is_matmul_supported(chip.value, FP8, FP8)
        # Checks the wrapper's plumbing; the patched lookups above are the
        # no-TPU-client guard.
        assert answer is bool(native), chip
        if answer:
            native_fp8.add(chip)
    # The chips JAX 0.12.0 reports with native float8_e4m3fn matmul.
    assert native_fp8 == {
        pltpu.ChipVersion.TPU_7,
        pltpu.ChipVersion.TPU_7X,
        pltpu.ChipVersion.TPU_8I,
        pltpu.ChipVersion.TPU_8T,
    }


_MXU_COLS_128 = 128
_MXU_COLS_256 = 256
_CUSTOM_MXU_FLOOR = 64


def test_get_mxu_column_size_all_branches(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify initialized JAX TPU, CPU, uninitialized, VFIO, and warning branches."""

    def _forbid_get_tpu_info() -> object:
        """Fail if ``pltpu.get_tpu_info()`` is called when no TPU backend is active."""
        pytest.fail("pltpu.get_tpu_info() must not be called")

    def _forbid_get_backend() -> object:
        """Fail if ``xla_bridge.get_backend()`` is called before JAX init."""
        pytest.fail("xla_bridge.get_backend() must not be called")

    # (a) Initialized JAX TPU backend overrides stale TPU_ACCELERATOR_TYPE.
    for chip, expected in (
        (pltpu.ChipVersion.TPU_V6E, _MXU_COLS_256),
        (pltpu.ChipVersion.TPU_7X, _MXU_COLS_256),
        (pltpu.ChipVersion.TPU_V5E, _MXU_COLS_128),
    ):
        chip_info = pltpu.get_tpu_info_for_chip(chip, 1)
        with monkeypatch.context() as live_mp:
            live_mp.setenv("TPU_ACCELERATOR_TYPE", "stale-unknown-chip")
            live_mp.setattr(
                tpu_info.xla_bridge, "backends_are_initialized", lambda: True
            )
            live_mp.setattr(
                tpu_info.xla_bridge,
                "get_backend",
                lambda: SimpleNamespace(platform="tpu"),
            )
            live_mp.setattr(
                tpu_info.pltpu,
                "get_tpu_info",
                lambda info=chip_info: info,
            )
            assert tpu_info.get_mxu_column_size() == expected
            assert tpu_info.get_mxu_column_size(default=_MXU_COLS_256) == _MXU_COLS_256

    # (b) Initialized JAX CPU backend never calls pltpu.get_tpu_info() and
    # falls back cleanly to TPU_ACCELERATOR_TYPE / detect_vfio_tpu_type().
    with monkeypatch.context() as cpu_mp:
        cpu_mp.setattr(tpu_info.xla_bridge, "backends_are_initialized", lambda: True)
        cpu_mp.setattr(
            tpu_info.xla_bridge,
            "get_backend",
            lambda: SimpleNamespace(platform="cpu"),
        )
        cpu_mp.setattr(tpu_info.pltpu, "get_tpu_info", _forbid_get_tpu_info)
        cpu_mp.setenv("TPU_ACCELERATOR_TYPE", "v6e-8")
        cpu_mp.setattr(tpu_info, "detect_vfio_tpu_type", lambda: "v5litepod")
        assert tpu_info.get_mxu_column_size() == _MXU_COLS_256
        cpu_mp.delenv("TPU_ACCELERATOR_TYPE", raising=False)
        cpu_mp.setattr(tpu_info, "detect_vfio_tpu_type", lambda: "tpu7x")
        assert tpu_info.get_mxu_column_size() == _MXU_COLS_256
        cpu_mp.setattr(tpu_info, "detect_vfio_tpu_type", lambda: None)
        assert tpu_info.get_mxu_column_size() == _MXU_COLS_128

    # (c) Uninitialized JAX never queries get_backend() or pltpu.get_tpu_info(),
    # falling back to TPU_ACCELERATOR_TYPE, then detect_vfio_tpu_type(), then default.
    monkeypatch.setattr(tpu_info.xla_bridge, "backends_are_initialized", lambda: False)
    monkeypatch.setattr(tpu_info.xla_bridge, "get_backend", _forbid_get_backend)
    monkeypatch.setattr(tpu_info.pltpu, "get_tpu_info", _forbid_get_tpu_info)
    monkeypatch.setattr(tpu_info, "detect_vfio_tpu_type", lambda: None)
    for accel_type, expected in (
        ("v6e-8", _MXU_COLS_256),
        ("v5litepod-8", _MXU_COLS_128),
        ("7x-16", _MXU_COLS_256),
    ):
        monkeypatch.setenv("TPU_ACCELERATOR_TYPE", accel_type)
        assert tpu_info.get_mxu_column_size() == expected
    monkeypatch.delenv("TPU_ACCELERATOR_TYPE", raising=False)
    assert tpu_info.get_mxu_column_size() == _MXU_COLS_128
    assert tpu_info.get_mxu_column_size(default=_CUSTOM_MXU_FLOOR) == _CUSTOM_MXU_FLOOR
    for vfio_type, expected in (
        ("tpu7x", _MXU_COLS_256),
        ("v6e", _MXU_COLS_256),
        ("v5litepod", _MXU_COLS_128),
    ):
        monkeypatch.setattr(tpu_info, "detect_vfio_tpu_type", lambda t=vfio_type: t)
        assert tpu_info.get_mxu_column_size() == expected

    # (d) Unrecognized TPU_ACCELERATOR_TYPE warns and returns default without
    # falling through to detect_vfio_tpu_type().
    monkeypatch.setattr(tpu_info, "detect_vfio_tpu_type", lambda: "tpu7x")
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "bogus-chip-8")
    with caplog.at_level(logging.WARNING):
        assert tpu_info.get_mxu_column_size() == _MXU_COLS_128
        assert (
            tpu_info.get_mxu_column_size(default=_CUSTOM_MXU_FLOOR) == _CUSTOM_MXU_FLOOR
        )
    assert "Unrecognized TPU_ACCELERATOR_TYPE='bogus-chip-8'" in caplog.text
