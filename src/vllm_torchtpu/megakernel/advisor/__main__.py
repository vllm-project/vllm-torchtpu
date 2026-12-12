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
"""Executable package entry point for `python -m vllm_torchtpu.megakernel.advisor`."""

from __future__ import annotations

import sys

from vllm_torchtpu.megakernel.core import errors

from .cli import main
from .constants import INVALID_CONFIG_EXIT_CODE


def _run_cli_entrypoint() -> int:
    """Run CLI `main()`, reporting config errors cleanly to stderr."""
    try:
        return main()
    except errors.MegakernelConfigError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return INVALID_CONFIG_EXIT_CODE


if __name__ == "__main__":
    raise SystemExit(_run_cli_entrypoint())
