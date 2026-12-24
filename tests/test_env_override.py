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
"""`env_override.libtpu_flag_value`: the value libtpu reads for a flag."""

import pytest

from vllm_torchtpu.env_override import libtpu_flag_value

FLAG = "--xla_tpu_enable_sparse_core_offload_queuing_in_lhs"


@pytest.mark.parametrize(
    "args, value",
    [
        ("", None),
        ("--xla_other=1", None),
        (f"{FLAG}=false", "false"),
        (f"--xla_other=1 {FLAG}=0 --xla_more", "0"),
        (f"{FLAG}=false {FLAG}=true", "true"),
        (FLAG, "true"),
        ("--noxla_tpu_enable_sparse_core_offload_queuing_in_lhs", "false"),
        (f"{FLAG}_more=false", None),
    ],
)
def test_libtpu_flag_value_is_the_last_setting(monkeypatch, args, value):
    monkeypatch.setenv("LIBTPU_INIT_ARGS", args)
    assert libtpu_flag_value(FLAG) == value
