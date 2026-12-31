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
"""The experimental tier's `patch_registry` callbacks."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def maybe_patch_block_table_version(
    vllm_config: "VllmConfig | None" = None,
) -> bool | None:
    """Count `BlockTable` mutations (`runner.metadata._install_block_table_version`)
    for a config the tier serves: its metadata walk skips re-packing tables
    whose version did not change. False (try again at the next stage) for
    any other config, so a later engine in the process that the tier serves
    still gets the patch."""
    from . import serves

    if vllm_config is None or not serves(vllm_config):
        return False
    from .runner.metadata import _install_block_table_version

    _install_block_table_version()
    return None
