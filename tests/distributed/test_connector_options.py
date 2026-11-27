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

import pytest

from vllm_torchtpu.distributed.kv_transfer.connector_options import (
    CONNECTOR_OPTIONS,
    RaidenTransferOptions,
    read_options,
)


@pytest.mark.parametrize("options_cls", list(CONNECTOR_OPTIONS.values()))
@pytest.mark.parametrize("extra_config", [None, {}, {"cpu_bytes_to_use": 8}])
def test_unset_options_are_the_defaults(options_cls, extra_config):
    assert read_options(options_cls, extra_config) == options_cls()


def test_set_options_are_read():
    assert read_options(
        RaidenTransferOptions, {"async_complete": True, "async_register": True}
    ) == RaidenTransferOptions(async_complete=True, async_register=True)


@pytest.mark.parametrize("value", ["1", 1, "true", None, 0])
def test_a_bool_option_must_be_true_or_false(value):
    with pytest.raises(ValueError, match=r"'async_complete'\] must be true or false"):
        read_options(RaidenTransferOptions, {"async_complete": value})
