# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cost estimates for latency-bound decode kernels, first DeepSeek-V4.1's.

The fused-MoE v2 decode combine declares its time here too.

XLA's memory-space assignment hides HBM -> VMEM weight prefetches behind the
ops it expects to run longest, and it reads a Pallas call's length from the
flops of its cost estimate: bytes do not count, and a call without an
estimate counts as free. Left alone, it then hides the prefetches behind the
HBM-bound chip-pair projections, whose own weight streams they slow down. A
kernel whose time is set by latency rather than by flops or bytes declares
its measured time here, as the flops a TensorCore would retire in it, so the
prefetches land on it instead.
"""

from jax.experimental import pallas as pl

# One v7 TensorCore's bf16 peak: the rate that turns a declared time into
# the flops XLA divides back by it.
_PEAK_FLOPS_PER_US = 1.155e9


def latency_cost_estimate(us: float) -> pl.CostEstimate:
    """A cost estimate whose only term is ``us`` microseconds of compute."""
    return pl.CostEstimate(
        flops=int(us * _PEAK_FLOPS_PER_US), transcendentals=0, bytes_accessed=0
    )
