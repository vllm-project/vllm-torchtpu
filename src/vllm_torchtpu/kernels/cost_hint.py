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
"""Opt-in cost estimates for decode Pallas calls (TPU_PALLAS_COST_HINT).

XLA times a Pallas custom call by the `flops` of its cost estimate alone
(a deviceless tpu7x compile left the schedule unchanged for bytes_accessed
and remote_bytes_transferred, see `tp_all_reduce_hier._cost_estimate`).
A call without an estimate looks free, so memory-space assignment does not
start weight prefetches that would overlap it. In the c16 decode step the
fp8 o_proj [1024, 6144] and shared-expert down [384, 6144] weights are read
from HBM on the critical path while the attention calls in front of them
(fused DCP attention, block scores, candidates, KV write) run with no
estimate.

TPU_PALLAS_COST_HINT is a comma list of call sites, or `all`; each entry may
carry its own duration in us (`fused:9`). A site states its fitted duration
(`fixed + per_row x rows`, from served c16 decode captures) as flops at the
MXU rate, for calls of at most TPU_PALLAS_COST_HINT_MAX_ROWS rows (512). Only
the schedule changes: kernel bodies and results are the same either way.
Unset (the default) passes no estimate, as before.
"""

import functools
import os

from jax.experimental import pallas as pl

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Same rate as tp_all_reduce_hier: flops per us XLA's TPU cost model credits.
_PEAK_FLOPS_PER_US = 1.155e9

# site -> (fixed us, us per row): served c16 decode, per call.
SITES: dict[str, tuple[float, float]] = {
    "fused": (7.5, 0.2),  # minimax_m3_msa_dcp_fused_decode, 9.15 us at 8 rows
    "fused4": (7.5, 0.2),  # minimax_m3_msa_dcp4_fused_decode
    "scores": (5.3, 0.37),  # minimax_m3_msa_block_scores, 8.3 / 14.2 us at 8 / 24 rows
    "cands": (1.6, 0.04),  # minimax_m3_msa_dcp_candidates, 1.9 us at 8 rows
    "write_runs": (1.5, 0.03),  # minimax_m3_msa_write_runs, 1.75 us at 8 rows
    "moves": (1.25, 0.0),  # moe_replica_moves
    "router": (1.0, 0.01),  # router_topk_values / router_topk
}


@functools.cache
def _parse(spec: str) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        name, _, us = item.partition(":")
        names = list(SITES) if name == "all" else [name]
        for n in names:
            if n not in SITES:
                raise ValueError(f"TPU_PALLAS_COST_HINT: unknown site {n!r} (known: {sorted(SITES)})")
            out[n] = float(us) if us else None
    return out


def _max_rows() -> int:
    return int(os.environ.get("TPU_PALLAS_COST_HINT_MAX_ROWS", "512"))


def enabled(site: str) -> bool:
    return site in _parse(os.environ.get("TPU_PALLAS_COST_HINT", ""))


def site_us(site: str, rows: int) -> float:
    fixed = _parse(os.environ.get("TPU_PALLAS_COST_HINT", "")).get(site)
    if fixed is not None:
        return fixed
    a, b = SITES[site]
    return a + b * rows


@functools.cache
def _log_once(site: str, rows: int, us: float) -> None:
    logger.info(
        "Pallas cost hint: %s states %.2f us at %d rows (TPU_PALLAS_COST_HINT)", site, us, rows
    )


def estimate(site: str, rows: int) -> pl.CostEstimate | None:
    """The call's cost estimate, or None (no estimate) when `site` is off or
    the call has more than TPU_PALLAS_COST_HINT_MAX_ROWS rows."""
    if not enabled(site) or rows > _max_rows():
        return None
    us = site_us(site, rows)
    _log_once(site, int(rows), us)
    return pl.CostEstimate(flops=int(us * _PEAK_FLOPS_PER_US), transcendentals=0, bytes_accessed=0)
