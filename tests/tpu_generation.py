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
"""The TPU generation a test run is on.

tests/conftest.py skips by it: a test marked
`@pytest.mark.tpu_unsupported("v6e", reason=...)` is one the generation cannot
run by design.

The generation is read from the environment, never from the device: asking JAX
would claim the chips during collection (see pytest_collection_finish in
conftest.py).
"""

import os
from collections.abc import Mapping

# The chips whose pltpu.ChipVersion value is not the generation name CI uses
# (.buildkite/scripts/tpu_generations.py).
_GENERATION_BY_CHIP = {"7x": "v7x"}


def tpu_generation(environ: Mapping[str, str] = os.environ) -> str | None:
    """The generation the run is on ("v6e", "v7x"), or None when unknown.

    CI sets TPU_GENERATION on the tests lane. TPU_ACCELERATOR_TYPE is the
    fallback for a run by hand, read as vllm_torchtpu.tpu_info reads it; a type
    that names no chip is unknown rather than taken for TPU7x.
    """
    name = environ.get("TPU_GENERATION", "").strip().lower()
    if name:
        return name
    accelerator_type = environ.get("TPU_ACCELERATOR_TYPE", "")
    if not accelerator_type:
        return None
    # Imported here so the CI path, which sets TPU_GENERATION, needs nothing
    # beyond the environment.
    from vllm_torchtpu.tpu_info import parse_chip_version

    try:
        chip = str(parse_chip_version(accelerator_type).value)
    except ValueError:
        return None
    return _GENERATION_BY_CHIP.get(chip, chip)
