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

import pytest

from tests.tpu_generation import tpu_generation


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        ({"TPU_GENERATION": "v6e"}, "v6e"),
        ({"TPU_GENERATION": "v7x", "TPU_ACCELERATOR_TYPE": "v6e"}, "v7x"),
        ({"TPU_GENERATION": " V6E "}, "v6e"),
        ({"TPU_ACCELERATOR_TYPE": "tpu7x-8"}, "v7x"),
        ({"TPU_ACCELERATOR_TYPE": "v7x-16"}, "v7x"),
        ({"TPU_ACCELERATOR_TYPE": "v6e-8"}, "v6e"),
        ({"TPU_ACCELERATOR_TYPE": "v5litepod-8"}, "v5e"),
        ({"TPU_ACCELERATOR_TYPE": "foo-8"}, None),
        ({}, None),
    ],
)
def test_tpu_generation(environ, expected):
    assert tpu_generation(environ) == expected
