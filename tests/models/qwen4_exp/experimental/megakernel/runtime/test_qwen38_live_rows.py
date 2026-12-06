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
"""CPU tests for the X-K-LIVE runtime switches (`qwen38_live_rows.py`)."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs as mk_envs
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
    qwen38_live_rows as xkl,
)

KEYS = ("VLLM_TPU_MK_LIVE_ROWS", "VLLM_TPU_MK_LIVE_GDN_COMPUTE")


@pytest.fixture(autouse=True)
def _clear(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in KEYS:
        monkeypatch.delenv(key, raising=False)


def test_keys_default_off_and_hashed() -> None:
    assert xkl.live_rows_mode() == 0
    assert xkl.bucket_mode(16) == 0
    assert xkl.live_rows_construct_line("whole", (8, 16)) == ""
    factors = mk_envs.compile_key_factors()["mk_env"]
    for key in KEYS:
        assert factors[key] is False


def test_modes_and_construct_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_TPU_MK_LIVE_ROWS", "1")
    assert xkl.live_rows_mode() == 1
    assert xkl.live_rows_construct_line("whole", (8, 16)) == (
        "q38 X-K-LIVE whole-step (whole) built: VLLM_TPU_MK_LIVE_ROWS=1 modes "
        "b8:1,b16:1 (kernel input live_rows; the compiled whole step is keyed by "
        "the flag)"
    )
    # Mode 2 builds mode 1 at 16 rows and below and is refused above.
    monkeypatch.setenv("VLLM_TPU_MK_LIVE_GDN_COMPUTE", "1")
    assert xkl.live_rows_mode() == 2
    assert [xkl.bucket_mode(b) for b in (8, 16)] == [1, 1]
    assert "modes b8:1,b16:1" in xkl.live_rows_construct_line("whole", (8, 16))
    with pytest.raises(ValueError, match="VLLM_TPU_MK_LIVE_GDN_COMPUTE=1 at bucket 32"):
        xkl.live_rows_construct_line("whole", (8, 16, 32))
    monkeypatch.setenv("VLLM_TPU_MK_LIVE_ROWS", "bogus")
    with pytest.raises(ValueError, match="VLLM_TPU_MK_LIVE_ROWS"):
        xkl.live_rows_mode()


def test_engagement_line_and_kernel_input(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(xkl, "_LOGGED", False)
    monkeypatch.setenv("VLLM_TPU_MK_LIVE_ROWS", "1")
    with caplog.at_level(logging.INFO, logger=xkl.logger.name):
        assert xkl.live_rows_for_bucket(16) == 1
        assert xkl.live_rows_for_bucket(8) == 1
    lines = [r.getMessage() for r in caplog.records if "X-K-LIVE" in r.getMessage()]
    assert lines == [
        (
            "q38 X-K-LIVE whole step: VLLM_TPU_MK_LIVE_ROWS=1 "
            "VLLM_TPU_MK_LIVE_GDN_COMPUTE=0 (kernel input live_rows; GDN pad requests: "
            "gather DMAs skipped)"
        )
    ]
    qsl = jnp.array([0, 4, 8, 8, 8], jnp.int32)
    assert xkl.live_rows_inputs(SimpleNamespace(live_rows=0), qsl, 4, 4) == {}
    xs = xkl.live_rows_inputs(SimpleNamespace(live_rows=1), qsl, 4, 4)
    np.testing.assert_array_equal(np.asarray(xs["live_rows"]), [1] * 8 + [0] * 8)
