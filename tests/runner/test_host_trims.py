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
"""The process-wide ``tpu_runner`` settings (``runner.host_trims``):
``switch_interval_us`` and ``gc_gen0_threshold``, their strict parsing and
their bounds. CPU only.
"""

from __future__ import annotations

import gc
import sys
import types

import pytest

from vllm_torchtpu.runner import host_trims, runner_options


def _config(runner=None):
    """What the process settings read of an engine config."""
    additional = {} if runner is None else {"tpu_runner": runner}
    return types.SimpleNamespace(additional_config=additional)


@pytest.fixture
def restore_process_settings():
    """Put back the switch interval and the GC thresholds after the test."""
    interval, threshold = sys.getswitchinterval(), gc.get_threshold()
    yield
    sys.setswitchinterval(interval)
    gc.set_threshold(*threshold)


def test_process_settings_default_to_pythons(restore_process_settings):
    interval, threshold = sys.getswitchinterval(), gc.get_threshold()
    host_trims.apply_process_settings(_config())
    assert sys.getswitchinterval() == interval
    assert gc.get_threshold() == threshold


def test_process_settings_come_from_the_tpu_runner_section(
    restore_process_settings,
):
    gen1, gen2 = gc.get_threshold()[1:]
    host_trims.apply_process_settings(
        _config(runner={"switch_interval_us": 200, "gc_gen0_threshold": 12345})
    )
    assert abs(sys.getswitchinterval() - 200e-6) < 1e-9
    # Only generation 0's threshold changes.
    assert gc.get_threshold() == (12345, gen1, gen2)


def test_after_warm_up_applies_the_process_settings(restore_process_settings):
    host_trims.after_warm_up(_config(runner={"gc_gen0_threshold": 23456}))
    assert gc.get_threshold()[0] == 23456


def test_the_largest_gc_threshold_is_the_one_python_takes(restore_process_settings):
    # The startup check's bound is gc.set_threshold's own: the largest value
    # it allows applies, and one more raises in gc and changes nothing.
    largest = runner_options.GC_THRESHOLD_MAX
    gen1, gen2 = gc.get_threshold()[1:]
    host_trims.apply_process_settings(_config(runner={"gc_gen0_threshold": largest}))
    assert gc.get_threshold() == (largest, gen1, gen2)
    with pytest.raises(OverflowError):
        gc.set_threshold(largest + 1, gen1, gen2)
    assert gc.get_threshold() == (largest, gen1, gen2)


def test_the_largest_switch_interval_is_the_one_python_takes(
    restore_process_settings,
):
    # The startup check's bound is sys.setswitchinterval's own. It stores
    # (unsigned long)(1e6 * seconds), and getswitchinterval() reads back 1e-6
    # times that count. The GIL's timed wait takes the count as a signed
    # 64-bit number of microseconds, so a count of 2**63 or more makes the
    # wait end at once (a zero interval). The largest value is stored below
    # 2**63, and one more microsecond is stored as 2**63.
    largest = runner_options.SWITCH_INTERVAL_US_MAX
    host_trims.apply_process_settings(_config(runner={"switch_interval_us": largest}))
    for us, below in ((largest, True), (largest + 1, False)):
        sys.setswitchinterval(us / 1e6)
        stored = int(1e6 * (us / 1e6))
        assert sys.getswitchinterval() == 1e-6 * stored
        assert (stored < 2**63) is below


@pytest.mark.parametrize(
    "raw, match",
    [
        ({"switch_interval_us": 200.0}, "must be a int"),
        ({"switch_interval_us": True}, "must be a int"),
        ({"switch_interval_us": -1}, ">= 0"),
        ({"gc_gen0_threshold": True}, "must be a int"),
        ({"gc_gen0_threshold": 1.0}, "must be a int"),
        ({"gc_gen0_threshold": -1}, ">= 0"),
        ({"gc_gen0_threshold": 2**31}, "must be <= 2147483647"),
        ({"switch_interval_us": 2**63}, "must be <= 9223372036854774272"),
        ({"gc_freeze": True}, "unknown keys"),
    ],
)
def test_process_settings_parse_strictly(raw, match):
    with pytest.raises(ValueError, match=match):
        runner_options.parse(raw)
    # The engine reads the section through get(), which must refuse it too.
    with pytest.raises(ValueError, match=match):
        runner_options.get(types.SimpleNamespace(additional_config={"tpu_runner": raw}))
