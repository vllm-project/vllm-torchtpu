# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
