# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which chunks of a long request other ranks score in a DeepSeek V4.1 prefill step.

The exchange kernels (`index_selection/shared.py`) are handshakes: ranks holding
different plans hang. So every rank computes all ranks' words with one integer
function (`plan`) of one input: every rank's `facts`, which ride the step's shape
agreement (`dp_step.StepAgreement`).

Costs count key-rows, one key scored for one query row: 8.8 ps.
"""

from collections.abc import Sequence

import numpy as np
import torch
from vllm.forward_context import get_forward_context

from vllm_torchtpu.kernels.deepseek_v41.index_selection import shared
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.cache import PAGE_RECORDS

RANKS = 8


def _key_rows(us: float) -> int:
    return round(us / 8.8e-6)


# Measured on v7x-8: a guest chunk on its helper and a moved chunk on its donor
# (selection and ids), a layer in which anything moves, and the least gain worth it.
_HELPER, _DONOR, _LAYER, _GAIN = map(_key_rows, (50, 45, 130, 100))
# A page of keys, 2,891 in 540 us: a donor's lanes all go at the pace of a link.
_PAGE = _key_rows(0.187)

# A rank's facts: 1 if no rank may move anything; the chunks it can give, from
# _BEGIN to _END, of the request in row _ROW of its batch, whose keys up to there
# fill _KEY_PAGES pages; the key-rows of each of its chunks.
_VETO, _BEGIN, _END, _ROW, _KEY_PAGES, _COSTS = range(6)
FACTS = _COSTS + shared.CHUNKS


def heaviest(requests: Sequence[tuple[int, int]]) -> int | None:
    """The request, of (computed, scheduled) tokens in batch order, with the most
    scoring work among those whose keys fit a helper; None if giving one of its
    chunks cannot pay."""
    fits = [
        (scheduled * (computed + scheduled), i)
        for i, (computed, scheduled) in enumerate(requests)
        if computed + scheduled <= shared.PAGES * PAGE_RECORDS * shared.KEY_TOKENS
    ]
    if not fits:
        return None
    _, best = max(fits)
    computed, scheduled = requests[best]
    chunk = min(scheduled, shared.CHUNK) * (computed + scheduled) // shared.KEY_TOKENS
    return best if chunk >= _DONOR + _GAIN else None


def facts(requests: Sequence[tuple[int, int]], enabled: bool) -> list[int]:
    """One rank's facts from its batch: the tokens `_prepare_inputs` gives positions."""
    out = [0] * FACTS
    rows = sum(scheduled for _, scheduled in requests)
    # Without padding a batch of short contexts scores one key tile a chunk.
    if not enabled or rows >= shared.ROWS:
        out[_VETO] = 1
        return out
    best, end = heaviest(requests), 0
    keys = np.zeros(shared.ROWS, np.int64)
    for i, (computed, scheduled) in enumerate(requests):
        start, end = end, end + scheduled
        keys[start:end] = (
            np.arange(computed + 1, computed + scheduled + 1) // shared.KEY_TOKENS
        )
        if i != best:
            continue
        # Only whole chunks move; padding may fill up to half of the last one.
        first = -(-start // shared.CHUNK)
        last = (end + (shared.CHUNK // 2 if end == rows else 0)) // shared.CHUNK
        if first < last:
            most = int(keys[min(last * shared.CHUNK, end) - 1])
            pages = -(-most // PAGE_RECORDS)
            out[_BEGIN:_COSTS] = first, last, i, pages
    out[_COSTS:] = keys.reshape(shared.CHUNKS, shared.CHUNK).sum(1).tolist()
    return out


def _order(costs: Sequence[int]) -> list[int]:
    """The order a rank scores its own chunks in, chunk c among the first c + 3: its
    consumer takes it then. The two heaviest hide the exchange of the keys. The ids
    return behind the third, where a busy donor kept its helpers waiting 690 us: the
    lightest that may be there. The rest in row order."""
    order = sorted(range(shared.CHUNKS), key=lambda chunk: -costs[chunk])
    rest = sorted(order[2:])
    # Chunk rest[i] is on time one place later only if it is not i.
    late = next((i for i, chunk in enumerate(rest) if chunk == i), len(rest) - 1)
    third = min(rest[: late + 1], key=lambda chunk: costs[chunk])
    rest.remove(third)
    return [*order[:2], third, *rest]


def plan(every: Sequence[Sequence[int]], masks: tuple[int, int, int]) -> np.ndarray:
    """All ranks' words [RANKS, WORDS] from all ranks' facts. From the busiest rank
    down, each gives chunks to the least loaded free rank one of ``masks`` away
    while the slower of the two gains."""
    words = np.zeros((RANKS, shared.WORDS), np.int32)
    if any(own[_VETO] for own in every):
        return words
    costs = [list(own[_COSTS:]) for own in every]
    now = [sum(own) for own in costs]
    slowest = max(now)
    busy, moves = set(), []
    for donor in sorted(range(RANKS), key=lambda rank: -now[rank])[: RANKS // 2]:
        begin, end, _, pages = every[donor][_BEGIN:_COSTS]
        lanes = [i for i in range(shared.LANES) if donor ^ masks[i] not in busy]
        given = [0] * shared.LANES
        while donor not in busy and begin < end and lanes:
            lane = min(lanes, key=lambda i: now[donor ^ masks[i]])
            helper, cost = donor ^ masks[lane], costs[donor][end - 1]
            left, taken = now[donor] + _DONOR - cost, now[helper] + _HELPER + cost
            if not given[lane]:  # the keys travel under its two heaviest own chunks
                hidden = sum(sorted(costs[helper])[-2:])
                taken += max(0, pages * _PAGE - hidden)
            if given[lane] == shared.GUESTS or max(left, taken) >= now[donor]:
                lanes.remove(lane)
                continue
            now[donor], now[helper] = left, taken
            given[lane] += 1
            end -= 1
        if any(given):
            moves.append((donor, end, given))
            busy |= {donor, *(donor ^ masks[i] for i, n in enumerate(given) if n)}
    if not moves or max(now) + _LAYER > slowest - _GAIN:
        return words
    words[:, shared.MOVES] = 1
    words[:, shared.BACK : shared.BACK + shared.CHUNKS] = -1
    for donor, first, given in moves:
        own = words[donor]
        own[shared.ROW], own[shared.KEY_PAGES] = every[donor][_ROW : _KEY_PAGES + 1]
        for lane, count in enumerate(given):
            if not count:
                continue
            own[shared.GIVE + lane], own[shared.FIRST + lane] = count, first
            for guest in range(count):
                own[shared.BACK + first + guest] = lane * shared.GUESTS + guest
                costs[donor][first + guest] = 0
            first += count
            helper = donor ^ masks[lane]
            words[helper, shared.TAKE + lane] = count
            words[helper, shared.KEY_PAGES] = own[shared.KEY_PAGES]
    for rank, own in enumerate(costs):
        words[rank, shared.ORDER : shared.ORDER + shared.CHUNKS] = _order(own)
    return words


class SharedScoring:
    """The rank at EP mesh index `rank`: its facts go into a step's agreement, its
    words come out and reach every forward of the step. `masks` is None where
    TPU_DEEPSEEK_V41_SHARED_INDEX_SCORING is off: such a rank keeps all from moving.
    """

    def __init__(self, rank: int, masks: tuple[int, int, int] | None) -> None:
        self.rank, self.masks = rank, masks
        self.reset()

    def reset(self) -> None:
        self.words = np.zeros(shared.WORDS, np.int32)

    def extra(self, requests: Sequence[tuple[int, int]], chunks: int) -> list[int]:
        """`StepAgreement.begin`'s words: all ranks' facts, the others' zero."""
        every = [0] * (RANKS * FACTS)
        own = facts(requests, self.masks is not None and chunks <= 1)
        every[self.rank * FACTS : (self.rank + 1) * FACTS] = own
        return every

    def agree(self, every: Sequence[int]) -> None:
        ranks = np.reshape(every, (RANKS, FACTS)).tolist()
        self.words = plan(ranks, self.masks)[self.rank]

    def publish(self, device: torch.device) -> None:
        if self.masks is not None:
            words = torch.tensor(self.words, device=device)
            get_forward_context().additional_kwargs[shared.PLAN] = words
