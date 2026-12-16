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
"""Stdlib-only host-stage Perfetto span emitter.

Kept free of torch/torch_tpu/vllm imports so both TPU workers and non-TPU
vLLM core processes (Frontend/AsyncLLM, EngineCore) share one formatter
without triggering TorchTPU initialization.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from typing import Any


def _format_stage_name(stage: str) -> str:
    """Format a token for single-line key=value Perfetto log lines."""
    if stage and not any(
        ch.isspace() or ch in ('"', "\\") or ord(ch) < 0x20 for ch in stage
    ):
        return stage
    return json.dumps(stage)


def emit_host_stage_span(
    stage: str,
    ts_us: int,
    dur_us: int,
    rank: str | int,
    *,
    pid: str | None = None,
    tid: str | None = None,
    sink: Callable[[str], Any] | None = None,
) -> None:
    """Emit a single wall-clock host-stage span for Perfetto log parsing."""
    parts = [
        f"host-stage: name={_format_stage_name(stage)}",
        f"ts={ts_us}",
        f"dur={dur_us}",
        f"rank={rank}",
    ]
    if pid is not None:
        parts.append(f"pid={_format_stage_name(pid)}")
    if tid is not None:
        parts.append(f"tid={_format_stage_name(tid)}")
    out = sys.stderr.write if sink is None else sink
    out(" ".join(parts) + "\n")
