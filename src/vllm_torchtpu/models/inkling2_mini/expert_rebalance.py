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
"""Dynamic choice of the experts each EP group replicates on the next one.

Under ring replication (``kernels/moe_ring_placement.py``) each EP group holds
its own experts in physical slots and the next group holds a copy of its last
``replicas`` slots; every step's placement moves routes of those slots between
the two groups. Which experts sit in the replicated slots decides how far a
step can level the groups: a group whose hot experts sit in its other slots
cannot hand them on.

This module counts, inside the compiled sequence-parallel forward, the routes
per slot of each layer's token shard (``count``), and every
``REFRESH_FORWARDS`` forwards
(up to ``MAX_BACKOFF`` times that once the swaps settle) the host swaps up
to ``MAX_SWAPS`` of each group's hottest experts into its replicated slots
(``plan_swaps``): an expert's router row, score bias and weights move
together, so every step computes what it did before up to the order of the
expert sum. One collective per layer (``move_rows``) swaps the
rows on every rank and sends the next group the experts that became
replicated, updating the expert tensors in place (donated). Every rank sums
the ranks' counts and so plans the same swaps; the swaps are rank-uniform
parameter updates between steps. The counts add a compare and a sum over the
shard's routes to every sequence-parallel MoE layer's program; the swaps
change no program.

With a partner replica (``GroupLayout.partner``), a group's last slot also
has a copy on the group half the ring away: a refresh then also moves the
group's hottest replicated expert into that slot (``plan_swaps``) and resends
the slot to the partner.
"""

import hashlib
import itertools
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.model_adapters import ModelHooks

logger = init_logger(__name__)

COUNTS_BUFFER = "_route_counts"
# Forwards between reads of the counts (a read waits for the device).
REFRESH_FORWARDS = 1024
# A refresh that makes fewer swaps than SETTLED_SWAPS doubles the forwards to
# the next, up to MAX_BACKOFF x REFRESH_FORWARDS: a settled layout drifts
# slowly (replayed served routing: refreshing every 256 instead of 16 full
# steps once settled leaves the busiest group's excess unchanged).
SETTLED_SWAPS = 64
MAX_BACKOFF = 16
# Routes a refresh needs since the last one: sixteen full 8192-token steps.
MIN_NEW_ROUTES = 16 * 8192 * 8
# Swaps per group, layer and refresh: bounds a refresh's copies; the first
# refreshes converge in a few rounds, later ones rarely reach it.
MAX_SWAPS = 4
# An expert enters the replicated slots only when it has this much more work
# than the one it displaces (scores are routes, halved at every refresh).
SWAP_RATIO = 2
SWAP_MARGIN = 256
# The hottest replicated expert takes the last slot (the partner's copy) when
# it has 5/4 of the work of the one there, plus SWAP_MARGIN.
LAST_SLOT_RATIO = (5, 4)
# Own rows a group's refresh rewrites (MAX_SWAPS swaps into the replicated
# slots and one within them) and replicated rows it resends.
MOVED_ROWS = 2 * MAX_SWAPS + 2
SENT_ROWS = MAX_SWAPS + 2


def declare(module: torch.nn.Module, num_experts: int, device) -> None:
    """Give ``module`` (a model's MoE block) its route counts, int32 [experts]."""
    module.register_buffer(
        COUNTS_BUFFER,
        torch.zeros(num_experts, dtype=torch.int32, device=device),
        persistent=False,
    )


def count(module: torch.nn.Module, topk_ids: torch.Tensor) -> None:
    """Inside the compiled forward: add this rank's routes ``topk_ids`` (its
    token shard's, before they are gathered: 1 / TP of the compares) per
    expert slot to ``module``'s counts (a no-op for a module without them).
    A compare and a sum, not a scatter-add."""
    counts = getattr(module, COUNTS_BUFFER, None)
    if counts is None:
        return
    experts = torch.arange(counts.shape[0], device=counts.device, dtype=torch.int32)
    hits = topk_ids.to(torch.int32)[..., None] == experts
    counts.add_(hits.sum(dim=(0, 1), dtype=torch.int32))


def plan_swaps(
    scores: np.ndarray, groups: int, per_group: int, replicas: int, partner: int = 0
) -> list[tuple[int, int, int]]:
    """``(group, slot, slot)`` pairs to swap, in order, so each group's
    replicated slots (its last ``replicas``) hold its hottest experts by
    ``scores`` [groups * per_group]: up to MAX_SWAPS times (leaving one
    replicated slot unswapped), the hottest
    unreplicated expert displaces the coldest replicated one while it beats it
    by SWAP_RATIO and SWAP_MARGIN. With ``partner``, the hottest replicated
    expert then takes the last slot if it beats the one there by
    LAST_SLOT_RATIO and SWAP_MARGIN. Integer scores, so every rank plans the
    same."""
    swaps = []
    first = per_group - replicas
    last = per_group - 1
    for g in range(groups):
        own = list(scores[g * per_group : (g + 1) * per_group])
        inside = sorted(range(first, per_group), key=lambda s: (own[s], s))
        outside = sorted(range(first), key=lambda s: (-own[s], s))
        # At most replicas - 1: a refresh never replaces every replicated
        # expert.
        for s_in, s_out in list(zip(outside, inside))[: min(MAX_SWAPS, replicas - 1)]:
            if own[s_in] < own[s_out] * SWAP_RATIO + SWAP_MARGIN:
                break
            swaps.append((g, s_in, s_out))
            own[s_in], own[s_out] = own[s_out], own[s_in]
        if partner:
            hottest = max(range(first, per_group), key=lambda s: (own[s], -s))
            num, den = LAST_SLOT_RATIO
            if (
                own[hottest] * den >= (own[last] + SWAP_MARGIN) * num
                and hottest != last
            ):
                swaps.append((g, hottest, last))
    return swaps


def swap_permutation(
    swaps: Sequence[tuple[int, int, int]], groups: int, per_group: int
) -> np.ndarray:
    """The global slot permutation of ``swaps``: new[i] = old[perm[i]]."""
    perm = np.arange(groups * per_group)
    for g, a, b in swaps:
        i, j = g * per_group + a, g * per_group + b
        perm[i], perm[j] = perm[j], perm[i]
    return perm


@dataclass(frozen=True)
class GroupLayout:
    """This rank's place among the EP groups. Its expert tensors hold its
    group's ``per_group`` slots, then a copy of the previous group's last
    ``replicas``, then (``partner`` 1) a copy of the last slot of the group
    ``groups / 2`` along."""

    groups: int
    per_group: int
    replicas: int
    group: int
    partner: int = 0


def _group_rows(
    swaps: Sequence[tuple[int, int]], layout: GroupLayout
) -> tuple[list[int], list[int], list[int]]:
    """One group's ``(dst, src, sent)`` rows of ``move_rows`` for its swaps
    (applied in order): the slots whose expert changes, where it comes from,
    and the replicated ones among them; padded to MOVED_ROWS / SENT_ROWS by
    repeating a row (the same write, the same send)."""
    per_group, first = layout.per_group, layout.per_group - layout.replicas
    perm = list(range(per_group))
    for a, b in swaps:
        perm[a], perm[b] = perm[b], perm[a]
    dst = [i for i in range(per_group) if perm[i] != i] or [0]
    sent = [i for i in dst if i >= first] or [first]
    pad = MOVED_ROWS - len(dst)
    return (
        dst + dst[:1] * pad,
        [perm[i] for i in dst] + [perm[dst[0]]] * pad,
        sent + sent[:1] * (SENT_ROWS - len(sent)),
    )


def move_indices(
    swaps: Sequence[tuple[int, int, int]], layout: GroupLayout
) -> tuple[np.ndarray, ...]:
    """This rank's int32 ``(swap_dst, swap_src, send_rows, recv_rows,
    partner_send, partner_recv)`` of ``move_rows`` for one layer's
    ``plan_swaps``: its group swaps rows ``dst <- src`` and sends rows
    ``send``; it writes what the previous group sends into the replica rows
    that copy those slots. Its last slot goes to the partner, whose last slot
    lands in the partner row (used only with ``layout.partner``)."""
    by_group: list[list[tuple[int, int]]] = [[] for _ in range(layout.groups)]
    for g, a, b in swaps:
        by_group[g].append((a, b))
    dst, src, send = _group_rows(by_group[layout.group], layout)
    _, _, prev_send = _group_rows(by_group[(layout.group - 1) % layout.groups], layout)
    first = layout.per_group - layout.replicas
    recv = [layout.per_group + s - first for s in prev_send]
    partner = ([layout.per_group - 1], [layout.per_group + layout.replicas])
    return tuple(np.asarray(x, np.int32) for x in (dst, src, send, recv, *partner))


def move_rows(
    params,
    swap_dst,
    swap_src,
    send_rows,
    recv_rows,
    partner_send,
    partner_recv,
    *,
    axis,
    pairs,
    partner_pairs=None,
):
    """Per rank, under ``shard_map`` over ``axis``: in every expert-major
    array of ``params``, rows ``swap_dst`` take rows ``swap_src``, then rows
    ``send_rows`` go to the rank ``pairs`` names and the rows received land at
    ``recv_rows``; with ``partner_pairs``, likewise ``partner_send`` to
    ``partner_recv``. The row sets are disjoint (own, replica and partner
    slots)."""
    import jax

    out = []
    for p in params:
        p = p.at[swap_dst].set(p[swap_src])
        received = jax.lax.ppermute(p[send_rows], axis, pairs)
        p = p.at[recv_rows].set(received)
        if partner_pairs is not None:
            received = jax.lax.ppermute(p[partner_send], axis, partner_pairs)
            p = p.at[partner_recv].set(received)
        out.append(p)
    return tuple(out)


# Expert weight parameters of the MXFP8 method, expert-major.
EXPERT_PARAMS = (
    "w13_weight",
    "w2_weight",
    "w13_weight_scale_inv",
    "w2_weight_scale_inv",
)

# ``mover(params, router, index)``, in place: each ``router`` tensor's expert
# dim takes the permutation and the expert tensors ``params`` take
# ``move_rows`` of this rank's rows (``split_index``), collective over the EP
# group.
Mover = Callable[[list[torch.Tensor], list[torch.Tensor], torch.Tensor], None]


def pack_index(perm, *rows) -> np.ndarray:
    """A ``Mover``'s int32 ``index``: one host-to-device copy per layer, of
    the permutation and ``move_indices``'s rows."""
    return np.concatenate([np.asarray(x, np.int32) for x in (perm, *rows)])


def split_index(index: torch.Tensor, experts: int) -> tuple[torch.Tensor, ...]:
    """``pack_index``'s parts: ``(perm, swap_dst, swap_src, send_rows,
    recv_rows, partner_send, partner_recv)`` of a layer of ``experts``
    slots."""
    # Python ints: traced under torch.compile, numpy would be a tensor.
    sizes = [experts, MOVED_ROWS, MOVED_ROWS, SENT_ROWS, SENT_ROWS, 1, 1]
    ends = list(itertools.accumulate(sizes))
    assert index.shape[0] == ends[-1], (index.shape, ends)
    return tuple(index[a:b] for a, b in zip([0, *ends[:-1]], ends))


class ReplicaRebalancer:
    """Counts and swaps for ``layers``: (MoE block, its gate, its routed
    experts) of every ring-replicated MoE layer, in order."""

    def __init__(
        self,
        layers: Sequence[tuple[torch.nn.Module, torch.nn.Module, torch.nn.Module]],
        layout: GroupLayout,
        mover: Mover,
        agree: Callable[[str], None] = lambda plan: None,
        total: Callable[[np.ndarray], np.ndarray] = lambda counts: counts,
    ) -> None:
        self.layers = list(layers)
        self.layout = layout
        self.mover = mover
        self.agree = agree
        # Sums the ranks' counts (each counts its token shard's routes).
        self.total = total
        self.forwards = 0
        self.interval = REFRESH_FORWARDS
        experts = layout.groups * layout.per_group
        self.last = np.zeros((len(self.layers), experts), np.int64)
        self.scores = np.zeros_like(self.last)

    def reset(self) -> None:
        """Forget what was counted so far (warm-up's dummy routes)."""
        for block, _, _ in self.layers:
            getattr(block, COUNTS_BUFFER).zero_()
        self.last[:] = 0
        self.scores[:] = 0

    def read_counts(self) -> np.ndarray:
        """Every rank's counts summed, mod 2**32 (one device read)."""
        counts = torch.stack([getattr(b, COUNTS_BUFFER) for b, _, _ in self.layers])
        # Differences mod 2**32 stay exact across the int32 wrap.
        mine = counts.cpu().numpy().view(np.uint32).astype(np.int64)
        return self.total(mine) % (1 << 32)

    def step(self) -> int:
        """Called before every forward; every ``interval`` forwards, swap.
        Returns the number of swaps made."""
        self.forwards += 1
        if self.forwards < self.interval:
            return 0
        self.forwards = 0
        counts = self.read_counts()
        new = (counts - self.last) % (1 << 32)
        if new.sum(axis=1).max() < MIN_NEW_ROUTES:
            return 0
        self.last = counts
        self.scores = self.scores // 2 + new
        made = self.refresh()
        settled = made < SETTLED_SWAPS
        limit = MAX_BACKOFF * REFRESH_FORWARDS
        self.interval = min(2 * self.interval, limit) if settled else REFRESH_FORWARDS
        return made

    def refresh(self) -> int:
        lay = self.layout
        start = time.perf_counter()
        plans = [
            plan_swaps(
                self.scores[i], lay.groups, lay.per_group, lay.replicas, lay.partner
            )
            for i in range(len(self.layers))
        ]
        # Every rank must move the same rows: one collective per layer.
        self.agree(hashlib.sha256(repr(plans).encode()).hexdigest())
        made = 0
        for i, (_, gate, experts) in enumerate(self.layers):
            swaps = plans[i]
            if not swaps:
                continue
            perm = swap_permutation(swaps, lay.groups, lay.per_group)
            self.apply(gate, experts, swaps, perm)
            self.scores[i] = self.scores[i][perm]
            made += len(swaps)
        if made:
            logger.info(
                "Ring replicas: swapped %d experts into replicated slots in %d "
                "layers (%.1f ms)",
                made,
                sum(map(bool, plans)),
                (time.perf_counter() - start) * 1e3,
            )
        return made

    def apply(self, gate, experts, swaps, perm: np.ndarray) -> None:
        """Move one layer's slots by ``swaps`` (global permutation ``perm``:
        new[i] = old[perm[i]]): the router rows and score bias on every rank,
        this rank's own expert rows, its replicas of the previous group's
        new replicated slots, and its copy of the partner's last slot. Each
        expert keeps its router row, bias and weights, so a step computes the
        same experts' sum; the order of the sum (combine rows, cross-rank
        partial sums) and top-k's tie-break by slot follow the slots."""
        index = pack_index(perm, *move_indices(swaps, self.layout))
        device = gate.e_score_correction_bias.device
        with torch.no_grad():
            self.mover(
                [getattr(experts, name).data for name in EXPERT_PARAMS],
                router_tensors(gate, experts),
                torch.as_tensor(index).to(device),
            )


def router_tensors(gate, experts) -> list[torch.Tensor]:
    """The router's fp32 rows, its bf16 tiers (expert dim second to last) and
    the score bias, which the experts share: what moves with an expert on
    every rank."""
    tensors = {
        id(t): t.data
        for t in (
            gate.weight,
            gate._bf16x3_weight,
            gate._bf16_weight,
            gate.e_score_correction_bias,
            experts.e_score_correction_bias,
        )
        if t is not None
    }
    return list(tensors.values())


def permute_router(router: Sequence[torch.Tensor], perm: torch.Tensor) -> None:
    """``Mover``'s router part: every tensor's expert dim takes ``perm``."""
    for t in router:
        t.copy_(t.index_select(max(t.dim() - 2, 0), perm))


def ring_pairs(
    order: Sequence[int], groups: int, tp_size: int
) -> list[tuple[int, int]]:
    """``move_rows`` pairs over a mesh whose index i holds EP rank
    ``order[i]`` (EP rank = group * tp_size + expert-TP rank): each rank sends
    to the next group's rank of its expert shard."""
    index = {rank: i for i, rank in enumerate(order)}
    pairs = []
    for rank in range(groups * tp_size):
        g, t = divmod(rank, tp_size)
        pairs.append((index[rank], index[((g + 1) % groups) * tp_size + t]))
    return pairs


def partner_pairs(
    order: Sequence[int], groups: int, tp_size: int
) -> list[tuple[int, int]]:
    """``move_rows`` partner pairs over the mesh of ``ring_pairs``: each rank
    sends to its expert shard's rank in the group ``groups / 2`` along."""
    index = {rank: i for i, rank in enumerate(order)}
    pairs = []
    for rank in range(groups * tp_size):
        g, t = divmod(rank, tp_size)
        pairs.append((index[rank], index[((g + groups // 2) % groups) * tp_size + t]))
    return pairs


def _mesh_mover(
    mesh,
    pairs: list[tuple[int, int]],
    experts: int,
    partner: list[tuple[int, int]] | None = None,
) -> Mover:
    """``Mover`` as one compiled program per layer: the router permutation
    and one jax op over the EP mesh (XLA collective permutes) whose expert
    tensors are donated, so only the moved rows are written."""
    import functools

    import jax
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P
    from torch.tpu import pallas

    axis = mesh.axis_names[0]
    spec = P(axis)
    body = functools.partial(move_rows, axis=axis, pairs=pairs, partner_pairs=partner)

    def sharded(params, *rows):
        return jax.shard_map(
            lambda *a: body(a[:4], *a[4:]),
            mesh=mesh,
            in_specs=(spec,) * 10,
            out_specs=(spec,) * 4,
            check_vma=False,
        )(*params, *rows)

    # torch_tpu reads the operand types from these annotations.
    def fn(
        w13: jax.Array,
        w2: jax.Array,
        s13: jax.Array,
        s2: jax.Array,
        swap_dst: jax.Array,
        swap_src: jax.Array,
        send_rows: jax.Array,
        recv_rows: jax.Array,
        partner_send: jax.Array,
        partner_recv: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        args = [
            jax.device_put(a, NamedSharding(mesh, spec))
            for a in (
                w13,
                w2,
                s13,
                s2,
                swap_dst,
                swap_src,
                send_rows,
                recv_rows,
                partner_send,
                partner_recv,
            )
        ]
        return sharded(args[:4], *args[4:])

    op = pallas.jax_op(
        "pallas::inkling2_replica_move",
        fn,
        donate_argnums=(0, 1, 2, 3),
        mesh=mesh,
        input_partition_specs=(spec,) * 10,
        output_partition_specs=(spec,) * 4,
    )
    op.register_fake(
        lambda w13, w2, s13, s2, *_: tuple(map(torch.empty_like, (w13, w2, s13, s2)))
    )

    return compiled_mover(op, experts)


def compiled_mover(op, experts: int, backend: str = "tpu") -> Mover:
    """``Mover`` of ``op(*params, *move_indices rows)`` -> new params
    (``move_rows`` over the EP group, params donated): one compiled program
    with the router permutation. Compiled, the copy_ back
    into the donated tensors folds into the donation (an alias); eager, each
    would copy a whole expert tensor (``partial_kv_update.pallas_index_copy_``)."""

    @torch.compile(backend=backend, fullgraph=True, dynamic=False)
    def mover(params, router, index):
        perm, *rows = split_index(index, experts)
        permute_router(router, perm)
        moved = op(*params, *rows)
        for p, new in zip(params, moved):
            p.copy_(new)

    return mover


def check_ring(rebalancer: ReplicaRebalancer) -> bool:
    """Collective check of ``rebalancer``'s mover on the first layer, which
    also compiles its program before serving. (1) Sending each group's first
    SENT_ROWS replicated slots on to the next group (and its last slot to its
    partner), without swaps or a router change, writes into the replica rows
    (and the partner row) what they already hold: they copy those slots.
    (2) A refresh swapping every group's slot 0 with its first replicated
    slot moves those rows and the router rows, and the same refresh again
    restores every row it touched, bit for bit."""
    lay = rebalancer.layout
    _, gate, experts = rebalancer.layers[0]
    params = [getattr(experts, name).data for name in EXPERT_PARAMS]
    router = router_tensors(gate, experts)
    first = lay.per_group - lay.replicas
    # The first replicated slots (repeated when there are fewer than
    # SENT_ROWS), the replica rows that copy them, and the partner row.
    sent = [first + i % lay.replicas for i in range(SENT_ROWS)]
    replica_rows = (
        list(range(lay.per_group, lay.per_group + min(SENT_ROWS, lay.replicas)))
        + [lay.per_group + lay.replicas] * lay.partner
    )
    rows = (0, first)

    def snapshot():
        def host(t):  # a copy also when the tensors are on the host
            return t.to("cpu", copy=True)

        return (
            [host(p[replica_rows]) for p in params],
            [host(p[r]) for p in params for r in rows],
            [host(t) for t in router],
        )

    def same(xs, ys):
        return all(_same_bits(x, y) for x, y in zip(xs, ys))

    replicas, own, router_before = snapshot()
    index = pack_index(
        np.arange(lay.groups * lay.per_group),
        [0] * MOVED_ROWS,
        [0] * MOVED_ROWS,
        sent,
        [lay.per_group + s - first for s in sent],
        [lay.per_group - 1],
        [lay.per_group + lay.replicas],
    )
    with torch.no_grad():
        rebalancer.mover(params, router, torch.as_tensor(index).to(params[0].device))
    if not same([p[replica_rows] for p in params], replicas):
        return False
    swaps = [(g, *rows) for g in range(lay.groups)]
    perm = swap_permutation(swaps, lay.groups, lay.per_group)
    rebalancer.apply(gate, experts, swaps, perm)
    swapped = [p[r] for p in params for r in reversed(rows)]
    permuted = [
        t.index_select(max(t.dim() - 2, 0), torch.as_tensor(perm))
        for t in router_before
    ]
    if not (same(swapped, own) and same(router, permuted)):
        return False
    rebalancer.apply(gate, experts, swaps, perm)
    replicas_after, own_after, router_after = snapshot()
    return (
        same(replicas_after, replicas)
        and same(own_after, own)
        and same(router_after, router_before)
    )


_BITS = {1: torch.uint8, 2: torch.int16, 4: torch.int32}


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise equality (a NaN scale compares equal to itself)."""
    bits = _BITS[a.element_size()]
    return torch.equal(a.cpu().view(bits), b.cpu().view(bits))


def _agree_over(cpu_group):
    """``ReplicaRebalancer.agree``: raise unless every rank of ``cpu_group``
    planned the same swaps (diverged layouts would compute wrong experts)."""
    import torch.distributed as dist

    def agree(digest: str) -> None:
        digests = [None] * dist.get_world_size(cpu_group)
        dist.all_gather_object(digests, digest, group=cpu_group)
        if len(set(digests)) != 1:
            raise RuntimeError(f"Ring-replica plans differ across ranks: {digests}")

    return agree


def _total_over(cpu_group):
    """``ReplicaRebalancer.total``: the sum of every rank's counts over
    ``cpu_group``."""
    import torch.distributed as dist

    def total(counts: np.ndarray) -> np.ndarray:
        summed = torch.from_numpy(counts)
        dist.all_reduce(summed, group=cpu_group)
        return summed.numpy()

    return total


def _moe_layers(model: torch.nn.Module):
    """(block, gate, routed experts) of every ring-replicated MoE block."""
    from .model import Inkling2MoE
    from .quant import Inkling2Mxfp8MoEMethod

    layers = []
    for module in model.modules():
        if not isinstance(module, Inkling2MoE):
            continue
        experts = module.experts.routed_experts
        method = experts.quant_method
        if isinstance(method, Inkling2Mxfp8MoEMethod) and method.ring_replicas:
            layers.append((module, module.gate, experts))
    return layers


class RebalanceHooks(ModelHooks):
    """Runner hooks of ``ReplicaRebalancer``: counts from the end of loading,
    a check of the mover and a reset after warm-up, a step before every
    serving forward."""

    def __init__(self) -> None:
        self.rebalancer: ReplicaRebalancer | None = None
        self.layers: list = []
        self.dummy_weights = False
        self.serving = False

    def on_load(self, runner) -> None:
        from vllm.distributed.parallel_state import get_ep_group, get_tp_group

        layers = _moe_layers(runner.model)
        if not layers:
            return
        # Routed-experts capture reports the router's ids, which are slots.
        if runner.vllm_config.aux_output_config.enabled:
            logger.info("Ring replicas stay by expert id: routed experts are captured")
            return
        # Every rank must plan from the same counts: each counts its token
        # shard of the TP group, whose sum is then every route of the step
        # only when the TP group is the EP group.
        if get_ep_group().ranks != get_tp_group().ranks:
            logger.info(
                "Ring replicas stay by expert id: the EP group is not the TP group"
            )
            return
        _, _, experts = layers[0]
        for block, _, e in layers:
            declare(block, e.global_num_experts, experts.w13_weight.device)
        self.layers = layers
        # Dummy weights draw every rank's replica rows on their own: they are
        # no copies of the previous group's slots, which a swap keeps. They
        # still count (the served program) but never check or move.
        self.dummy_weights = runner.vllm_config.load_config.load_format == "dummy"

    def after_warmup(self, runner) -> None:
        if not self.layers:
            return
        if self.dummy_weights:
            logger.info("Ring replicas stay by expert id: dummy weights")
            return
        from vllm.distributed.parallel_state import get_ep_group, get_tp_group

        from vllm_torchtpu.distributed.ep_mesh import (
            EP_AXIS_NAME,
            build_ep_mesh,
            ep_rank_order,
        )

        _, _, experts = self.layers[0]
        moe = experts.moe_config
        groups, replicas, partner = experts.quant_method.ring_replicas
        tp_size = moe.moe_parallel_config.tp_size
        rank = moe.ep_rank * tp_size + moe.moe_parallel_config.tp_rank
        if rank != get_ep_group().rank_in_group:
            raise RuntimeError(
                f"EP group rank {get_ep_group().rank_in_group} is not expert group "
                f"{moe.ep_rank} x {tp_size} + expert-TP rank "
                f"{moe.moe_parallel_config.tp_rank}"
            )
        mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        order = ep_rank_order()
        assert mesh is not None and order is not None
        layout = GroupLayout(
            groups, moe.num_local_experts, replicas, moe.ep_rank, partner
        )
        cpu_group = get_tp_group().cpu_group
        agree = _agree_over(cpu_group)
        self.rebalancer = ReplicaRebalancer(
            self.layers,
            layout,
            _mesh_mover(
                mesh,
                ring_pairs(order, groups, tp_size),
                experts.global_num_experts,
                partner_pairs(order, groups, tp_size) if partner else None,
            ),
            agree,
            _total_over(cpu_group),
        )
        ok = check_ring(self.rebalancer)
        agree(f"ring check {ok}")
        if not ok:
            raise RuntimeError("Ring replicas: the replica move check failed")
        # A refresh that moves nothing for each distinct router signature (a
        # gate keeps a bf16 or a bf16x3 copy): the check compiled the mover
        # for the first; any recompile shows here, not in a serving step.
        signatures = set()
        for _, gate, experts in self.layers:
            router = router_tensors(gate, experts)
            signature = tuple((t.dtype, tuple(t.shape)) for t in router)
            if signature not in signatures:
                signatures.add(signature)
                identity = np.arange(groups * layout.per_group)
                self.rebalancer.apply(gate, experts, [], identity)
        self.rebalancer.reset()
        self.serving = True
        logger.info(
            "Ring replicas rebalanced from routing counts: %d MoE layers, group %d "
            "of %d, %d replicated slots, %d partner replica",
            len(self.layers),
            layout.group,
            groups,
            replicas,
            partner,
        )

    def try_forward(self, runner, inputs):
        # A tick before every forward; the stock forward still runs (None).
        if self.serving and self.rebalancer is not None:
            self.rebalancer.step()
        return None
