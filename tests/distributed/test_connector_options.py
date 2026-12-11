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
"""The connector options reader: names, defaults, types, misplaced options."""

import dataclasses

import pytest

from vllm_torchtpu.distributed.kv_transfer import connector_options
from vllm_torchtpu.distributed.kv_transfer.connector_options import (
    CONNECTOR_OPTIONS,
    MultiConnectorOptions,
    RaidenOffloadingOptions,
    RaidenTransferOptions,
    option_names,
    read_options,
)


@pytest.mark.parametrize("options_cls", list(CONNECTOR_OPTIONS.values()))
@pytest.mark.parametrize("extra_config", [None, {}, {"cpu_bytes_to_use": 8}])
def test_unset_options_are_the_defaults(options_cls, extra_config):
    assert read_options(options_cls, extra_config) == options_cls()


def test_set_options_are_read():
    assert read_options(
        RaidenTransferOptions,
        {"async_complete": True, "async_register": True, "late_poll": True},
    ) == RaidenTransferOptions(async_complete=True, async_register=True, late_poll=True)
    assert read_options(
        RaidenOffloadingOptions,
        {"host_tier_recency": True, "max_async_loads": 16, "cpu_bytes_to_use": 1},
    ) == RaidenOffloadingOptions(host_tier_recency=True, max_async_loads=16)
    # 0 is a valid non-negative integer (no cap), not a refused value.
    assert read_options(
        RaidenOffloadingOptions, {"max_async_loads": 0}
    ) == RaidenOffloadingOptions(max_async_loads=0)
    assert read_options(
        MultiConnectorOptions, {"producer_divergent_hits": True, "connectors": []}
    ) == MultiConnectorOptions(producer_divergent_hits=True)


@pytest.mark.parametrize("option", ["async_complete", "async_register", "late_poll"])
@pytest.mark.parametrize("value", ["1", 1, "true", None, 0])
def test_a_bool_option_must_be_true_or_false(option, value):
    with pytest.raises(ValueError, match=rf"'{option}'\] must be true or false"):
        read_options(RaidenTransferOptions, {option: value})


@pytest.mark.parametrize("value", ["16", True, -1, 1.5, None])
def test_an_int_option_must_be_a_non_negative_integer(value):
    with pytest.raises(ValueError, match="must be a non-negative integer"):
        read_options(RaidenOffloadingOptions, {"max_async_loads": value})


@pytest.mark.parametrize(
    ("options_cls", "key", "owner"),
    [
        (RaidenOffloadingOptions, "late_poll", "TPURaidenConnector"),
        (RaidenTransferOptions, "host_tier_recency", "TPURaidenOffloadingConnector"),
        (RaidenTransferOptions, "producer_divergent_hits", "TPUMultiConnector"),
        (MultiConnectorOptions, "max_async_loads", "TPURaidenOffloadingConnector"),
    ],
)
def test_another_connectors_option_is_refused(options_cls, key, owner):
    with pytest.raises(ValueError, match=f"options of {owner}"):
        read_options(options_cls, {key: True})


def test_no_option_name_belongs_to_two_connectors():
    names = [name for cls in CONNECTOR_OPTIONS.values() for name in option_names(cls)]
    assert len(names) == len(set(names))


@pytest.fixture
def stand_in_connector(monkeypatch):
    """A second connector with an integer and a boolean option, registered for
    one test, so the checks that need another connector or an integer option
    run in every part of the stack, before such a connector exists."""

    @dataclasses.dataclass(frozen=True)
    class StandInOptions:
        stand_in_count: int = 0
        stand_in_flag: bool = False

    monkeypatch.setitem(
        connector_options.CONNECTOR_OPTIONS, "StandInConnector", StandInOptions
    )
    return StandInOptions


def test_a_stand_in_connectors_option_is_refused(stand_in_connector):
    with pytest.raises(
        ValueError, match=r"sets \['stand_in_flag'\]: options of StandInConnector"
    ):
        read_options(RaidenTransferOptions, {"stand_in_flag": True})
    with pytest.raises(ValueError, match="options of TPURaidenConnector"):
        read_options(stand_in_connector, {"async_register": True})


@pytest.mark.parametrize("value", ["2", True, -1, 1.5, None])
def test_a_stand_in_integer_option_must_be_a_non_negative_integer(
    stand_in_connector, value
):
    with pytest.raises(
        ValueError, match=r"'stand_in_count'\] must be a non-negative integer"
    ):
        read_options(stand_in_connector, {"stand_in_count": value})


def test_zero_and_positive_integers_are_read(stand_in_connector):
    assert read_options(stand_in_connector, {"stand_in_count": 0}).stand_in_count == 0
    assert read_options(stand_in_connector, {"stand_in_count": 7}).stand_in_count == 7


@pytest.mark.parametrize("value", [True, False])
def test_a_connector_refuses_every_option_but_its_own(stand_in_connector, value):
    """refuse_other_options, which the platform's start-up check runs on every
    connector of the config: a connector refuses another connector's option,
    whatever its value, and one that reads no option (None) refuses them all.
    Settings that are no connector's option belong to their own readers."""
    refuse = connector_options.refuse_other_options
    with pytest.raises(
        ValueError,
        match=r"^TPUConnector's kv_connector_extra_config sets \['async_register'\]: "
        "options of TPURaidenConnector, which TPUConnector does not read$",
    ):
        refuse("TPUConnector", None, {"async_register": value, "cpu_bytes_to_use": 8})
    with pytest.raises(ValueError, match="options of StandInConnector"):
        refuse("TPUConnector", None, {"stand_in_flag": value})
    with pytest.raises(ValueError, match="options of TPURaidenConnector"):
        refuse("StandInConnector", stand_in_connector, {"async_complete": value})
    refuse("StandInConnector", stand_in_connector, {"stand_in_flag": value})
    refuse("TPURaidenConnector", RaidenTransferOptions, {"async_complete": value})
    refuse("TPUConnector", None, None)
    refuse("TPUConnector", None, {"cpu_bytes_to_use": 8, "use_raiden_connector": True})
