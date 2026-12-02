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
from types import SimpleNamespace

from vllm_torchtpu.distributed.mesh_utils import device_chip_coords


def test_lists_id_coords_and_core():
    devices = [
        SimpleNamespace(id=0, coords=[0, 0, 0], core_on_chip=0),
        SimpleNamespace(id=1, coords=[0, 0, 0], core_on_chip=1),
    ]
    assert device_chip_coords(devices) == [(0, (0, 0, 0), 0), (1, (0, 0, 0), 1)]


def test_missing_attributes_are_marked_not_raised():
    devices = [SimpleNamespace(id=3)]
    assert device_chip_coords(devices) == [
        (3, "coords unavailable", "core unavailable")
    ]
