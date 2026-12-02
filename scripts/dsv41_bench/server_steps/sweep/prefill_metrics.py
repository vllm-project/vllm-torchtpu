# SPDX-License-Identifier: Apache-2.0
"""Host timing for the DSv4.1 prefill sweep."""

import math
import statistics


def middle_chunk_estimate(reports: list[dict]) -> tuple[float, float]:
    """Estimate global new-token throughput from the median full-chunk cadence."""
    middle = [r["categories"]["encoder_middle"] for r in reports]
    step_ms = statistics.median(m["median_step_ms"] for m in middle)
    if not math.isfinite(step_ms) or step_ms <= 0:
        raise ValueError("Invalid middle chunk cadence")
    # summarize_extend validates identical full, replay-free rows on every rank.
    if any(m["steps"] < 1 or m["effective_tokens"] <= 0 for m in middle):
        raise ValueError("Missing effective middle chunk tokens")
    sizes = {m["effective_tokens"] // m["steps"] for m in middle}
    if len(sizes) != 1 or any(m["effective_tokens"] % m["steps"] for m in middle):
        raise ValueError("Inconsistent effective tokens per middle chunk")
    return step_ms, sizes.pop() * 1000 / step_ms
