# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram n-gram hashes of an all-prompt step, computed on the host.

One compiled pass per row instead of NumPy's [rows, layers, n-gram, heads]
int64 temporaries, split across the Engram copy threads (GIL released).
"""

import numpy as np
from numba import njit

from .host_gather import run_on_copy_threads


@njit(nogil=True, cache=True)
def _hash_rows(
    token_map: np.ndarray,
    multipliers: np.ndarray,
    primes: np.ndarray,
    offsets: np.ndarray,
    pad_id: int,
    dead_id: int,
    lookback_depth: int,
    ids: np.ndarray,
    positions: np.ndarray,
    query_start_loc: np.ndarray,
    dead: np.ndarray,
    lookback: np.ndarray,
    lookback_dead: np.ndarray,
    begin: int,
    end: int,
    out: np.ndarray,
) -> None:
    count = ids.shape[0]
    layers, ngram = multipliers.shape
    heads = primes.shape[2]
    num_requests = query_start_loc.shape[0] - 1
    source = np.empty(ngram, np.int64)
    for row in range(begin, end):
        # searchsorted(query_start_loc[1:], row, side="right")
        lo, hi = 0, num_requests
        while lo < hi:
            mid = (lo + hi) >> 1
            if query_start_loc[1 + mid] <= row:
                lo = mid + 1
            else:
                hi = mid
        request = min(lo, lookback.shape[0] - 1)
        chunk_position = positions[min(query_start_loc[request], count - 1)]
        blocked = False
        for shift in range(ngram):
            past = positions[row] - shift
            if past >= chunk_position:
                prior = max(row - shift, 0)
                value = dead_id if dead[prior] else token_map[ids[prior]]
            else:
                col = chunk_position - 1 - past
                col_clamped = min(max(col, 0), lookback_depth - 1)
                token = lookback[request, col_clamped]
                if 0 <= col < lookback_depth and token >= 0:
                    value = (
                        dead_id
                        if lookback_dead[request, col_clamped]
                        else token_map[token]
                    )
                else:
                    value = pad_id
            # A dead or pre-prompt source blocks every longer n-gram.
            blocked = blocked or past < 0 or value == dead_id
            source[shift] = pad_id if blocked else value
        for layer in range(layers):
            rolled = source[0] * multipliers[layer, 0]
            for order in range(1, ngram):
                rolled ^= source[order] * multipliers[layer, order]
                for head in range(heads):
                    col = (order - 1) * heads + head
                    out[row, layer, col] = (
                        rolled % primes[layer, order - 1, head] + offsets[layer, col]
                    )


def hash_prompt_rows(
    tables: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    pad_id: int,
    dead_id: int,
    lookback_depth: int,
    ids: np.ndarray,
    positions: np.ndarray,
    query_start_loc: np.ndarray,
    dead: np.ndarray,
    lookback: np.ndarray,
    lookback_dead: np.ndarray,
) -> np.ndarray:
    """int32 hashes [rows, layers, (ngram - 1) * heads] of the host hash inputs.

    ``tables`` are the int64 token map, multipliers [L, N], primes [L, N-1, H]
    and offsets [L, (N-1) * H]. Same integers as ``NgramHashState._hash``:
    int64 products wrap, remainders take the divisor's sign.
    """
    token_map, multipliers, primes, offsets = tables
    count = ids.shape[0]
    vocab = token_map.shape[0]
    # The compiled pass does not bounds-check its reads. Callers pass the
    # runner's whole lookback buffer, so one narrower than lookback_depth is refused.
    if (
        positions.shape != ids.shape
        or dead.shape != ids.shape
        or query_start_loc.ndim != 1
        or query_start_loc.shape[0] == 0
        or lookback.ndim != 2
        or lookback.shape[0] == 0
        or lookback.shape[1] < lookback_depth
        or lookback_dead.shape != lookback.shape
    ):
        raise IndexError("Engram host hash inputs do not match the step's rows")
    if count and not (-vocab <= ids.min() and ids.max() < vocab):
        raise IndexError("Engram token id is outside the token map")
    if lookback.size and lookback.max() >= vocab:
        raise IndexError("Engram lookback id is outside the token map")
    layers, ngram = multipliers.shape
    out = np.empty((count, layers, (ngram - 1) * primes.shape[2]), np.int32)

    def hash_rows(begin: int, end: int) -> None:
        _hash_rows(
            token_map,
            multipliers,
            primes,
            offsets,
            pad_id,
            dead_id,
            lookback_depth,
            ids,
            positions,
            query_start_loc,
            dead,
            lookback,
            lookback_dead,
            begin,
            end,
            out,
        )

    run_on_copy_threads(hash_rows, count)
    return out
