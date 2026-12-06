"""The order in which the index's share ranks take a decode step's requests.

Where an export splits the index's requests over the ranks that hold the same keys (``decode_mla.share_ranks``), share
rank p takes the live requests p x ireq onward, ireq of them at most (``decode_mla.icfg_of``, ``decode_mla.share_pos``;
vllm-torchtpu runner/mk_program.py ``fill``). Requests reach the shares in batch order, so on a step of mixed contexts
the longest ones can land on one share. ``share_order`` gives the order that balances the shares' index scan tiles
(``scan_tiles``): a caller places request ``order[k]`` at slot k (share k // ireq) and puts the outputs back after the
step.

The composed decode's "balanced" order of its requests takes it where an MLA index splits them over share ranks
(``decode_mla.share_balanced``). The engine adapter keeps a copy (vllm-torchtpu runner/mk_tables.py ``share_order``)
that its tests hold to this one.

Two rules, by the name an export's sidecar records (``RULES``). "scan_tiles" (``share_order``): share p holds the live
requests p x ireq onward, balanced by scan tiles. "group_extent" (``share_deal``): the shares take the live requests
in any counts up to ireq, share p from slot ``bounds[p]``, dealt by the index's own work, each 8-row group of two
requests walking its longer request's owned keys (``group_work``), the busiest share the least the deal allows.
"""
from __future__ import annotations

from collections.abc import Sequence

# The rules' names as an export's sidecar records them (``mk_serve.CutServe.share_rule``), so an engine adapter that
# orders by another rule refuses the export. ``RULE`` is the live-prefix rule.
RULE = "scan_tiles"
RULE_GROUPS = "group_extent"
RULES = (RULE, RULE_GROUPS)
# Requests an 8-row group of the index's rows holds (``QSAIndex`` dsa_gmajor: 4 rows a request).
GROUP_REQS = 2


def owned_keys(keys: int, world: int, il: int) -> int:
    """Of the ``keys`` positions a request's index scan streams, the most any member of a DCP group of ``world`` owns
    at ``il`` positions a turn (member 0's)."""
    keys, il = int(keys), int(il)
    cyc = max(1, int(world)) * il
    return keys // cyc * il + min(keys % cyc, il)


def scan_tiles(keys: int, kg: int, world: int, il: int) -> int:
    """A request's index scan tiles, the indexer's table rule (ceil(owned / kg) a request, ``qsa_step``'s and the
    engine fill's R_NITILES): of the ``keys`` positions its scan streams, the most any member of a DCP group of
    ``world`` owns at ``il`` positions a turn (member 0's), in tiles of ``kg``. ``keys`` is the request's cached length
    where the index is written at the cuts (``decode_mla.index_staged``: the step's own keys come from staged records),
    else its sequence with the step's rows. A share's sum is the tiles its busiest member scans, and every rank of the
    group gives the same count."""
    return -(-owned_keys(keys, world, il) // int(kg))


def share_caps(live: int, ireq: int) -> list[int]:
    """Each share's slots in the live prefix: share p holds live requests p x ireq onward, at most ireq of them."""
    if ireq <= 0:
        raise ValueError(f"ireq {ireq}: a share takes at least one request")
    return [min(int(ireq), int(live) - p * int(ireq)) for p in range(-(-int(live) // int(ireq)))]


def share_order(tiles: Sequence[int], ireq: int) -> list[int]:
    """The live requests in the order the shares take them: ``order[k]`` is the batch index of the request at slot k.
    ``tiles``: each live request's index scan tiles (``scan_tiles``), in batch order; ``ireq``: the requests a share
    takes.

    The requests are taken by tiles, most first and stable, each into the share with the fewest tiles so far that
    still has a slot in the live prefix (the lowest such share on a tie). Requests of equal tiles then take the slots
    given to their tile count in batch order, so a step whose requests all scan equal tiles keeps its batch order."""
    n, ireq = len(tiles), int(ireq)
    tl = [int(x) for x in tiles]
    caps = share_caps(n, ireq)
    shares = range(len(caps))
    work, used = [0] * len(caps), [0] * len(caps)
    slot_tiles = [0] * n
    for i in sorted(range(n), key=lambda i: (-tl[i], i)):
        best = -1
        for p in shares:
            if used[p] < caps[p] and (best < 0 or work[p] < work[best]):
                best = p
        slot_tiles[best * ireq + used[best]] = tl[i]
        used[best] += 1
        work[best] += tl[i]
    by_tiles: dict[int, list[int]] = {}
    for i in range(n):
        by_tiles.setdefault(tl[i], []).append(i)
    taken = dict.fromkeys(by_tiles, 0)
    order = []
    for v in slot_tiles:
        order.append(by_tiles[v][taken[v]])
        taken[v] += 1
    return order


def share_work(tiles: Sequence[int], ireq: int, order: Sequence[int] | None = None) -> list[int]:
    """Each share's scan tiles with the requests at their slots in ``order`` (batch order where None)."""
    n = len(tiles)
    order = range(n) if order is None else order
    work = [0] * len(share_caps(n, ireq))
    for k, i in enumerate(order):
        work[k // int(ireq)] += int(tiles[i])
    return work


def share_bounds(caps: Sequence[int], shares: int) -> list[int]:
    """Each share's first slot and the live count after the last (``shares`` + 1 words) for shares of ``caps``
    requests in slot order, the shares past ``caps`` empty."""
    out = [0]
    for p in range(int(shares)):
        out.append(out[-1] + (int(caps[p]) if p < len(caps) else 0))
    return out


def group_work(keys: Sequence[int]) -> int:
    """A share's index work: each 8-row group of its slots (``GROUP_REQS`` requests in slot order) walks its longer
    request's owned keys, so the share's work is their sum (``QSAIndex._lane_fill`` and ``lane_extent`` take each
    group to its longer request's extent, which charges it to the partner's rows)."""
    k = [int(x) for x in keys]
    return sum(max(k[g:g + GROUP_REQS]) for g in range(0, len(k), GROUP_REQS))


def _groups(ks: Sequence[int], g: int) -> list[list[int]]:
    """``g`` groups of the requests ``ks`` (owned keys, longest first): consecutive pairs from the longest, then single
    requests, which gives each group's longer request the least the count of groups allows."""
    pairs = len(ks) - g
    return [[2 * a, 2 * a + 1] for a in range(pairs)] + [[a] for a in range(2 * pairs, len(ks))]


def _pack(ks: Sequence[int], groups: list[list[int]], bound: int, ireq: int, shares: int) -> list[list[int]] | None:
    """The groups (longest first) dealt into at most ``shares`` shares of at most ``ireq`` requests, each share's
    leaders summing to at most ``bound``: share by share, the longest group left, then the longest group left that
    fits; None where some group is left over."""
    left = list(range(len(groups)))
    out = []
    while left:
        if len(out) == shares:
            return None
        a = left.pop(0)
        sh, w = list(groups[a]), ks[groups[a][0]]
        if w > bound or len(sh) > ireq:
            return None
        b = 0
        while b < len(left):
            gb = groups[left[b]]
            if len(sh) + len(gb) <= ireq and w + ks[gb[0]] <= bound:
                sh += gb
                w += ks[gb[0]]
                left.pop(b)
            else:
                b += 1
        out.append(sorted(sh))
    return out


def share_deal(owned: Sequence[int], ireq: int, shares: int) -> tuple[list[int], list[int]]:
    """The live requests dealt over ``shares`` share ranks by ``group_work``: (order, bounds), ``order[k]`` the batch
    index of the request at slot k, share p holding slots bounds[p] .. bounds[p + 1] - 1, at most ``ireq`` of them.
    ``owned``: each live request's owned keys on the busiest member (``owned_keys``), in batch order.

    A share's requests take its slots longest first (equal keys in batch order), which pairs them into groups. The
    busiest share's work is the least the deal gives: the requests, longest first, form groups of consecutive pairs
    and then single requests (each group's longer request the least for its count of groups), and the groups go into
    the shares longest first, each share taking the longest group left and then the longest that keeps its work
    within the bound, at the least bound and count of groups for which every group finds a share. (At most two
    groups a share, ``ireq`` 4 or less with an even ``ireq``, no deal of whole requests gives a busiest share less
    work: each share's longer leader pairs with the shortest it can.) At that work, requests then move or swap between
    two shares, keeping every share's work within it, while that lowers the larger one's keys (the share that scans the
    most keys first, then the move whose larger share is least, then the lowest requests and share). Shares are
    numbered by their longest request, empty shares last; requests of equal keys sit in batch order within a share."""
    n, ireq, S = len(owned), int(ireq), int(shares)
    if ireq <= 0 or S <= 0:
        raise ValueError(f"ireq {ireq}, shares {S}: a share takes at least one request")
    if n > ireq * S:
        raise ValueError(f"{n} live requests over {S} shares of {ireq}")
    if n == 0:
        return [], [0] * (S + 1)
    seq = sorted(range(n), key=lambda i: (-int(owned[i]), i))
    ks = [int(owned[i]) for i in seq]
    G = GROUP_REQS
    best = None
    for g in range(-(-n // G), min(n, S * -(-ireq // G)) + 1):
        groups = _groups(ks, g)
        lo, hi = ks[0], sum(ks[gr[0]] for gr in groups)
        if _pack(ks, groups, hi, ireq, S) is None:
            continue
        while lo < hi:
            mid = (lo + hi) // 2
            if _pack(ks, groups, mid, ireq, S) is None:
                lo = mid + 1
            else:
                hi = mid
        if best is None or lo < best[0]:
            best = (lo, _pack(ks, groups, lo, ireq, S))
    bound, deal_ = best
    deal_ += [[] for _ in range(S - len(deal_))]

    def work(sh):
        return group_work([ks[a] for a in sorted(sh)])

    def keys(sh):
        return sum(ks[a] for a in sh)

    while True:
        kv = [keys(sh) for sh in deal_]
        move = None
        for P in sorted(range(S), key=lambda p: (-kv[p], p)):
            for Q in range(S):
                if Q == P or kv[Q] > kv[P] or (kv[Q] == kv[P] and Q < P):
                    continue
                for x in deal_[P]:
                    for y in [None] + deal_[Q]:
                        if y is None:
                            if len(deal_[Q]) >= ireq:
                                continue
                            dy = 0
                        elif ks[y] >= ks[x]:
                            continue
                        else:
                            dy = ks[y]
                        big = max(kv[P] - ks[x] + dy, kv[Q] + ks[x] - dy)
                        cand = (big, x, -1 if y is None else y, Q)
                        if big >= kv[P] or (move is not None and cand >= move[0]):
                            continue
                        p2 = sorted([a for a in deal_[P] if a != x] + ([] if y is None else [y]))
                        q2 = sorted([a for a in deal_[Q] if a != y] + [x])
                        if work(p2) <= bound and work(q2) <= bound:
                            move = (cand, P, Q, p2, q2)
            if move is not None:
                break
        if move is None:
            break
        _, P, Q, p2, q2 = move
        deal_[P], deal_[Q] = p2, q2
    got = sorted((sh for sh in deal_ if sh), key=lambda sh: sh[0])
    order = [seq[a] for sh in got for a in sh]
    return order, share_bounds([len(sh) for sh in got], S)


def deal(rule: str, keys: Sequence[int], *, kg: int, world: int, il: int, ireq: int,
         shares: int) -> tuple[list[int], list[int]]:
    """The step's order and share bounds under ``rule`` (``RULES``): ``keys`` each live request's scanned positions
    (``scan_tiles``' keys), in batch order. "scan_tiles": ``share_order`` with share p from slot p x ireq of the live
    prefix; "group_extent": ``share_deal`` over the busiest member's owned keys."""
    if rule == RULE:
        tiles = [scan_tiles(x, kg, world, il) for x in keys]
        return share_order(tiles, ireq), share_bounds(share_caps(len(keys), ireq), shares)
    if rule == RULE_GROUPS:
        return share_deal([owned_keys(x, world, il) for x in keys], ireq, shares)
    raise ValueError(f"share rule {rule!r}: one of {list(RULES)}")


def deal_works(owned: Sequence[int], order: Sequence[int], bounds: Sequence[int]) -> list[tuple[int, int, int]]:
    """Each share's (requests, ``group_work``, owned keys) with the requests at their slots in ``order``."""
    out = []
    for p in range(len(bounds) - 1):
        ks = [int(owned[order[q]]) for q in range(bounds[p], bounds[p + 1])]
        out.append((len(ks), group_work(ks), sum(ks)))
    return out
