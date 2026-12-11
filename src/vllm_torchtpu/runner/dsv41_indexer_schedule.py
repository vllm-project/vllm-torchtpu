# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host request schedules for DeepSeek V4.1 speculative decode."""

from collections.abc import Iterator, Sequence


def long_first_swaps(lengths: Sequence[int]) -> Iterator[tuple[int, int]]:
    """Move long requests into the first slots with one swap per misplaced pair."""
    if not lengths:
        return
    # Keep nearby decode lengths in place as individual requests accept tokens.
    # Only group requests when the longest context is at least twice the shortest.
    longest = max(lengths)
    if longest < 2 * min(lengths):
        return
    long_requests = [2 * length > longest for length in lengths]
    count = sum(long_requests)
    destinations = (i for i in range(count) if not long_requests[i])
    sources = (i for i in range(count, len(lengths)) if long_requests[i])
    yield from zip(destinations, sources, strict=True)
