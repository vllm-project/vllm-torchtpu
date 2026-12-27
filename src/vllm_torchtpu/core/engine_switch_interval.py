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
"""VLLM_TPU_ENGINE_SWITCH_INTERVAL_US: the engine core's GIL switch interval.

The input thread prepares each arriving request (msgpack decode, block
hashing) while the busy loop runs. When the loop blocks briefly (a socket
send, a wait on the workers) the input thread takes the GIL, and the loop
then waits up to the switch interval (5 ms by default) to get it back, each
time. For a long prompt that adds several ms to the steps it overlaps, with
the device idle. Set at engine-core startup, so processes the engine core
forks (workers under the fork start method) inherit it. Off (0): nothing is
changed.
"""

import sys

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def set_engine_switch_interval() -> bool:
    interval_us = envs.VLLM_TPU_ENGINE_SWITCH_INTERVAL_US
    if not interval_us:
        return False
    sys.setswitchinterval(interval_us / 1e6)
    logger.info(
        "VLLM_TPU_ENGINE_SWITCH_INTERVAL_US: GIL switch interval %d us.", interval_us
    )
    return True
