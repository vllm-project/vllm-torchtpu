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
"""Opt-in measured cost estimates for decode Pallas calls (TPU_PALLAS_COST_HINT).

XLA times a Pallas custom call by the `flops` of its cost estimate alone (see
`tp_all_reduce.cost_estimate`), so a call without one looks free and
memory-space assignment and the scheduler place the weight prefetches and
other async copies around it as if it took no time; a call whose estimate is
far off misleads them the same way.

TPU_PALLAS_COST_HINT is a list of sites (`SITES`) joined by `+` (or `,`; `+`
passes through comma-separated env lists such as a recipe's), or `all`. An armed
site states its served per-call duration, interpolated in the call's row
count between the knots below and clamped to the end knots, as flops at the
MXU rate. The knots are MiniMax-M3.1 decode measurements: arm sites only for
that deployment. Sites that already state an estimate (`fold`, `rh_ar`)
replace its flops and keep its bytes. Only the schedule changes:
kernel bodies and results are the same either way. Unset (the default)
leaves every call as it was. TPU_PALLAS_COST_HINT_ROWS (`LO-HI`) arms the
sites only for calls of LO to HI rows (each decode bucket is its own
program, so this picks buckets); unset: every row count.
"""

import bisect
import functools

from jax.experimental import pallas as pl

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.collectives import tp_all_reduce
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# site -> ((rows, us per call), ...): median duration of the kernel in the
# MiniMax-M3.1 decode step at each decode bucket (TP8 x DCP8 x EP8 on a tpu7x
# 2x2x1, leg microbenchmark xprof capture of TensorCore 0).
SITES: dict[str, tuple[tuple[int, float], ...]] = {
    # minimax_m3_msa_sparse_attention_lse
    "attend": (
        (16, 5.4),
        (32, 7.7),
        (48, 8.3),
        (64, 17.2),
        (96, 21.6),
        (128, 20.8),
        (160, 24.3),
        (192, 28.3),
        (224, 33.1),
        (256, 37.4),
        (512, 70.1),
    ),
    # minimax_m3_msa_block_scores
    "scores": (
        (16, 3.9),
        (32, 6.1),
        (48, 7.8),
        (64, 9.1),
        (96, 11.7),
        (128, 14.2),
        (160, 20.1),
        (192, 19.4),
        (224, 22.0),
        (256, 27.6),
        (512, 49.5),
    ),
    # minimax_m3_msa_dcp_exchange_selection
    "exchange": (
        (128, 11.2),
        (160, 9.0),
        (192, 12.6),
        (224, 13.9),
        (256, 10.9),
        (512, 14.6),
    ),
    # minimax_m3_msa_dcp_candidates
    "cands": (
        (16, 1.3),
        (32, 1.2),
        (48, 2.1),
        (64, 2.0),
        (96, 2.8),
        (128, 3.3),
        (160, 4.7),
        (192, 4.9),
        (224, 6.2),
        (256, 6.2),
        (512, 12.0),
    ),
    # minimax_m3_msa_dcp_send_words
    "send_words": ((128, 2.9), (160, 3.2), (224, 3.6), (256, 3.6), (512, 5.2)),
    # minimax_m3_qk_norm_rope
    "qk_rope": ((16, 0.9), (64, 1.4), (128, 1.7), (256, 2.1), (512, 3.6)),
    # minimax_m3_split_e4m3_dot_streamed
    "split_dot": ((64, 5.1), (96, 5.7)),
    # dense_expert_moe_fp4
    "dense_moe": ((16, 50.9),),
    # gmm_decode_stream_fold (replaces its own estimate)
    "fold": (
        (32, 75.0),
        (48, 75.4),
        (64, 94.6),
        (96, 110.9),
        (128, 123.6),
        (160, 129.0),
        (192, 134.7),
        (224, 139.8),
        (256, 138.7),
        (512, 175.6),
    ),
    # tp_all_reduce_rh, bf16 (replaces tp_all_reduce.cost_estimate)
    "rh_ar": (
        (96, 22.2),
        (128, 23.3),
        (160, 25.3),
        (192, 28.3),
        (224, 32.3),
        (256, 34.7),
        (512, 59.8),
    ),
}


@functools.cache
def _parse(spec: str) -> frozenset[str]:
    names = set()
    for item in filter(None, (s.strip() for s in spec.replace("+", ",").split(","))):
        for n in SITES if item == "all" else (item,):
            if n not in SITES:
                raise ValueError(
                    f"TPU_PALLAS_COST_HINT: unknown site {n!r} (known: {sorted(SITES)})"
                )
            names.add(n)
    return frozenset(names)


# Model opt-in (`set_spec`): the site list and row range; "" leaves
# TPU_PALLAS_COST_HINT / TPU_PALLAS_COST_HINT_ROWS as the fallback.
_SPEC = ""
_ROWS_SPEC = ""


def set_spec(sites: str, rows: str = "") -> None:
    """Model opt-in (call before any program traces): the armed sites (as
    TPU_PALLAS_COST_HINT) and row range (as TPU_PALLAS_COST_HINT_ROWS); an
    empty value leaves that env var in effect."""
    global _SPEC, _ROWS_SPEC
    _parse(sites)
    _row_range(rows.strip())
    _SPEC, _ROWS_SPEC = sites, rows.strip()


def _sites_spec() -> str:
    return _SPEC or envs.TPU_PALLAS_COST_HINT


def enabled(site: str) -> bool:
    return site in _parse(_sites_spec())


@functools.cache
def _row_range(spec: str) -> tuple[int, int]:
    if not spec:
        return 0, 1 << 62
    lo, sep, hi = spec.partition("-")
    if not (
        sep and lo.strip().isdigit() and hi.strip().isdigit() and int(lo) <= int(hi)
    ):
        raise ValueError(
            f"TPU_PALLAS_COST_HINT_ROWS: want LO-HI, LO <= HI, got {spec!r}"
        )
    return int(lo), int(hi)


def rows_armed(rows: int) -> bool:
    lo, hi = _row_range(_ROWS_SPEC or envs.TPU_PALLAS_COST_HINT_ROWS.strip())
    return lo <= rows <= hi


def site_us(site: str, rows: int) -> float:
    """The site's duration at ``rows``: linear between knots, the end knot's
    outside them."""
    knots = SITES[site]
    xs = [r for r, _ in knots]
    i = bisect.bisect_left(xs, rows)
    if i == 0:
        return knots[0][1]
    if i == len(knots):
        return knots[-1][1]
    (r0, u0), (r1, u1) = knots[i - 1], knots[i]
    return u0 + (u1 - u0) * (rows - r0) / (r1 - r0)


@functools.cache
def _log_once(site: str, rows: int, us: float) -> None:
    logger.info(
        "Pallas cost hint: %s states %.2f us at %d rows (TPU_PALLAS_COST_HINT)",
        site,
        us,
        rows,
    )


def estimate(
    site: str, rows: int, default: pl.CostEstimate | None = None
) -> pl.CostEstimate | None:
    """The call's cost estimate when `site` is armed (``default``'s bytes and
    transcendentals, when given), else ``default``."""
    if not enabled(site) or not rows_armed(int(rows)):
        return default
    us = site_us(site, int(rows))
    _log_once(site, int(rows), us)
    flops = int(us * tp_all_reduce.PEAK_FLOPS_PER_US)
    if default is None:
        return pl.CostEstimate(flops=flops, transcendentals=0, bytes_accessed=0)
    return pl.CostEstimate(
        flops=flops,
        transcendentals=default.transcendentals,
        bytes_accessed=default.bytes_accessed,
    )
