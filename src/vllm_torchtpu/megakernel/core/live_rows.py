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
"""Live-row mask of a padded bucket (`ExecSpec.live_rows`).

A served bucket pads its rows (e.g. 2 live requests of 4 at 16 rows). With
`ExecSpec.live_rows` the planner adds one kernel input, `live_rows` (SMEM int32
`[B]`, replicated: 1 = live row, 0 = pad row), and modules may skip pad rows'
work. Pad rows' outputs are discarded and their state writes go to the null
block, so live rows' outputs stay bit-identical.

`ExecSpec.live_rows` is the mode: 0 off, 1 enables the SMEM mask input and
core helpers (`live_on`, `row_live`, `req_live`, `log_moe_live`) consumed by
module-level optimizations (e.g. MoE pad-row dedup skipping in follow-up PRs).

Modules gate on `ctx.ex.live_rows` and read the mask through `row_live` /
`req_live`; they never declare the input themselves. The mask is constant over
each request's `T` rows; consumers must use the mask, not a count.
"""

from __future__ import annotations

import logging
from typing import Any

import jax.numpy as jnp

from .ops import I32
from .spec import ExtraInput

LIVE_ROWS = "live_rows"

logger = logging.getLogger("vllm." + __name__)
_MOE_LOGGED: set[tuple[int, int]] = set()


def live_rows_input(ex: Any) -> ExtraInput:
    """The kernel input: SMEM int32 `[B]`, replicated."""
    return ExtraInput(LIVE_ROWS, "smem", (ex.B,), I32)


def live_rows_from_qsl(qsl: Any, NS: int, T: int) -> Any:
    """int32 `[NS * T]`: 1 for the rows of requests with a query, else 0.

    `qsl` is the step's query start locations (any length; its first `NS + 1`
    entries are used, zero-padded; padded entries repeat the last location, so
    pad requests have a zero query length).
    """
    q = qsl[: NS + 1]
    if q.shape[0] < NS + 1:
        q = jnp.pad(q, (0, NS + 1 - q.shape[0]))
    live = (q[1:] - q[:-1]) > 0
    return jnp.repeat(live.astype(I32), T)


def live_on(ctx: Any) -> bool:
    """Whether this kernel takes the live-row mask."""
    return bool(getattr(ctx.ex, "live_rows", 0)) and LIVE_ROWS in ctx.extra


def row_live(ctx: Any, b: Any) -> Any:
    """Traced bool: row `b` (static or traced) is live."""
    return ctx.extra[LIVE_ROWS][b] != 0


def req_live(ctx: Any, s: Any) -> Any:
    """Traced bool: request `s` (rows `s * T .. s * T + T - 1`) is live."""
    return ctx.extra[LIVE_ROWS][s * ctx.ex.T] != 0


def log_moe_live(ex: Any) -> None:
    """Engagement line of the MoE half, once per process and bucket (trace time)."""
    key = (int(ex.B), int(ex.R))
    if key in _MOE_LOGGED:
        return
    _MOE_LOGGED.add(key)
    logger.info(
        "megakernel live-row mask MoE traced: bucket B=%d R=%d, pad rows add no "
        "routed experts (dedup_local live_rows)",
        ex.B,
        ex.R,
    )
