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
"""The TPU chip an accelerator type names."""

import logging
import re

import pytest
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


# find_chip_version: the strict lookup of this host's chip, None for unknown.
CV = pltpu.ChipVersion
KNOWN = [
    ("tpu7x-8", CV.TPU_7X),
    ("TPU7X-16", CV.TPU_7X),
    ("v7x-8", CV.TPU_7X),
    ("v6e-8", CV.TPU_V6E),
    ("v5litepod-4", CV.TPU_V5E),
    ("v5p-8", CV.TPU_V5P),
]
UNKNOWN = ["tpu-unknown-8", "v9z-4", ""]


@pytest.mark.parametrize("value, chip", KNOWN)
def test_known_types_resolve_alike(accelerator_type, value, chip):
    accelerator_type(value)
    assert tpu_info.find_chip_version() == chip
    assert tpu_info.get_chip_version() == chip
    assert tpu_info.get_chip_version(value) == chip


@pytest.mark.parametrize("value", UNKNOWN + [None])
def test_find_chip_version_does_not_default_an_unknown_type(accelerator_type, value):
    accelerator_type(value)
    assert tpu_info.find_chip_version() is None


@pytest.mark.parametrize("value", UNKNOWN)
def test_get_chip_version_still_defaults_to_tpu7x(accelerator_type, value, caplog):
    accelerator_type(value)
    with caplog.at_level("WARNING"):
        assert tpu_info.get_chip_version() == CV.TPU_7X
    assert "defaulting to TPU7x" in caplog.text
