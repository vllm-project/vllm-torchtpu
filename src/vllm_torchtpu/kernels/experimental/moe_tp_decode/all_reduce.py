# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""In-kernel all-reduce of a bf16 [m, h] partial over the n ranks of a 1-D mesh.

A fused kernel calls `prologue` at entry and `epilogue` in place of its final
store, and adds `scratch_shapes` / `vmem_bytes` to its pallas_call (or stages
its rounded partial in out_ref itself and calls `epilogue_staged`, planning
with `staged_vmem_bytes`); `standalone` wraps the pair for the start-up
self-test.

A rank is a device's index in the mesh. Protocol: reduce-scatter of n column
chunks [m, h / n] (rank r owns chunk r), an f32 sum of the n bf16 slots in
rank (mesh) order rounded to bf16, then an all-gather into out_ref. Each
receive slot has its own semaphore, indexed by sender; the own chunk moves by
a local copy; out_ref is both the reduce-scatter source and the all-gather
target, except on the fold path, which exchanges its folded matrix; rank r's
i-th copy goes to rank (r + i) % n, so no two ranks' i-th copies share a
target. Rows >= n_valid come out +0, and n_valid picks the path, which sets
how many rows travel (fold exists only when spec.fold, trim only when
tile_rows < m):

  zero  n_valid == 0: barrier wait, zeros.
  fold  1 <= n_valid <= fold_rows: the valid rows are folded into one
        [tile_rows, h / k] matrix, q[j * fold_rows + r, x] = p[r, j * h / k + x]
        (k = lane groups per chunk), and that is all-reduced instead.
  third / half  with spec.small_fold, above the fold range, n_valid <=
        tile_rows / 3 (or / 2): rows [0, tile_rows / k) folded in place in
        out_ref into [tile_rows, h / k], k = 3 (2), and that is all-reduced
        flat instead (_fold_k_inplace; third only with a multiple of 3 lane
        groups, each only where it covers more rows than the path below).
  trim  above the fold range, n_valid <= tile_rows: rows [0, tile_rows) only.
  full  otherwise: all m rows.

Chip pairs (spec.pair_rows): a trim or full path that exchanges at least
pair_rows rows all-gathers by chip pairs (_exchange_pairs). Mesh indices 2i
and 2i + 1 must be the two cores of one chip (check_chip_pairs). Rank r sends
its sum to the n / 2 - 1 ranks of its parity, one per other chip, and to its
chip-mate r ^ 1, and forwards each chunk from its parity to its chip-mate once
it lands, so a chunk crosses ICI once per chip instead of once per rank. The
reduce-scatter and the sum are unchanged and the all-gather copies the same
bytes to the same places, so the output bits are the same. The fold path
stays flat.

Pieces (spec.piece_rows): the trim and full paths that exchange at least
piece_rows rows exchange each column chunk as lane_groups pieces of one lane
group each (3 at h = 6144, n = 16), so the reduce-scatter and the all-gather
overlap (_exchange_pieces, _exchange_pairs_pieces). Piece c from every sender
counts its bytes on one semaphore, rs_recv.at[c]; once all n - 1 senders'
piece c has landed, the rank sums piece c over the n slots in rank order (the
same f32 sum, rounded once to bf16) and starts piece c's all-gather while the
later pieces still arrive. The reduce-scatter keeps two pieces in flight:
piece c + 2 starts as soon as my piece c sends are done (rs_send.at[c] counts
them), before piece c is summed, so the copy engines serve the pieces in
order, piece 0 lands first and the links never wait for a sum. With chip
pairs each landed piece is forwarded to the chip-mate on its own (ag_recv
indexed by owner and piece), after every piece is summed and sent, so no
piece's sum waits for an earlier piece's all-gather. Every element gets the
same sum and lands in the same place, so the output bits are the same. The
fold path (one lane group per chunk) stays serial.

Chip-paired reduce-scatter (spec.rs_pair_rows): a trim or full path that
exchanges at least rs_pair_rows rows reduce-scatters in two stages
(_exchange_rs_pairs). Stage 1: each rank sends its chip-mate the chunks the
mate's parity owns on every chip, and adds the mate's copy of each chunk it
owns or forwards to its own, in f32, rounded to bf16 (the chip's sum). Stage
2: it sends each chip sum to the rank of its parity on that chip, which adds
its own chip's sum (kept in f32 after the same rounding) and the n / 2 - 1
received ones in chip-slot order. So the reduce-scatter's inter-chip copies drop
from n - 2 to n / 2 - 1 per rank, at half the bytes; the all-gather runs by
chip pairs as above. The chip sums are rounded to bf16 once more than the flat
sum, so the output bits differ from the flat all-reduce's (exact on integer
inputs such as the self-test's). Needs mesh indices 2i and 2i + 1 on one chip.

Chip-pair pieces (spec.fp_pieces, 2 or 3): the chip-paired exchange encodes,
sends, sums and all-gathers each chunk in that many column pieces
(_exchange_rs_pairs_pieces), so piece 0's chip sums cross chips while the
later pieces are encoded, and piece 0's all-gather starts before the later
pieces are summed. With a caller that stages by piece (epilogue_staged's
stage_piece), piece 0's Stage-1 copies leave before the rest of the chunks
are staged. Every element gets the same sums in the same order as without
pieces.

Peer order (spec.flat_opt, spec.hop_xor): flat_opt sums the own chunk where
it lies (no local copy) and the received slots in the order they arrive
(_exchange_in_place). hop_xor, on 8 ranks over 4 chips in a 2x2 torus
(detect_2x2_diag_xor), orders the flat_opt and chip-paired copies by
distance: sends to the diagonal chip (two hops) first, waits and sums for the
neighbour chips (one hop) first. Both change the f32 summation order, so the
output bits differ from the flat all-reduce's (exact on integer inputs).

n_valid must be the same on every rank (one replicated value). The barrier
semaphore gets one signal from every rank at entry and is waited for n
signals before each path's first remote copy, so every peer's buffers are
live. Every send is waited before exit, so every semaphore ends at 0.
"""

import dataclasses
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

BF16, F32 = jnp.bfloat16, jnp.float32
COLLECTIVE_ID = 0
VMEM_FRACTION = 0.75
_MESH = pl.DeviceIdType.MESH
# `standalone` asks for this multiple of its planned bytes.
_STANDALONE_HEADROOM = 2.0


def tiled_bytes(shape, dtype, info) -> int:
    """VMEM bytes of a buffer padded to Mosaic tiles: the last dim to the lane
    count, the second-last to the sublane tiling of the dtype."""
    itemsize = jnp.dtype(dtype).itemsize
    sublanes = info.num_sublanes * max(1, 4 // itemsize)
    *lead, rows, cols = (1, *shape) if len(shape) == 1 else shape
    rows = pl.cdiv(rows, sublanes) * sublanes
    cols = pl.cdiv(cols, info.num_lanes) * info.num_lanes
    return math.prod(lead) * rows * cols * itemsize


def supported(n: int, m: int, h: int, info) -> bool:
    """Whether an [m, h] partial over n ranks splits into lane-aligned column
    chunks and whole bf16 row tiles."""
    tile_rows = info.get_sublane_tiling(BF16)
    return (
        n >= 2
        and h % n == 0
        and (h // n) % info.num_lanes == 0
        and m >= tile_rows
        and m % tile_rows == 0
    )


@dataclasses.dataclass(frozen=True)
class AllReduceSpec:
    """Static geometry of one all-reduce (hashable; a jit key)."""

    n: int
    m: int
    h: int
    tile_rows: int  # bf16 sublane tiling
    lanes: int
    pair_rows: int = 0  # 0, tile_rows or m: fewest rows gathered by chip pairs
    piece_rows: int = 0  # 0 or fewest rows exchanged by lane-group piece
    rs_pair_rows: int = 0  # 0, tile_rows or m: fewest rows RS'd by chip pairs
    flat_opt: bool = False  # flat exchange: own chunk in place, arrival order
    hop_xor: int = 0  # 0, or the diagonal chip's index XOR (8 ranks, 2x2 chips)
    small_fold: bool = False  # the third and half in-place fold paths
    fp_pieces: int = 1  # 1, 2 or 3 column pieces per chunk on chip-paired paths

    @property
    def chunk(self) -> int:
        return self.h // self.n

    @property
    def lane_groups(self) -> int:
        return self.chunk // self.lanes

    @property
    def fold_rows(self) -> int:
        return self.tile_rows // self.lane_groups

    @property
    def fold(self) -> bool:
        return self.lane_groups >= 2 and self.fold_rows >= 1

    @property
    def third_fold_rows(self) -> int:
        """Rows of the third fold path, 0 when it does not exist."""
        rows = self.tile_rows // 3
        lg = self.lane_groups
        ok = self.small_fold and lg >= 6 and lg % 3 == 0 and rows > self.fold_rows
        return rows if ok else 0

    @property
    def half_fold_rows(self) -> int:
        """Rows of the half fold path, 0 when it does not exist."""
        rows = self.tile_rows // 2
        below = self.third_fold_rows or self.fold_rows
        lg = self.lane_groups
        ok = self.small_fold and lg >= 2 and lg % 2 == 0 and rows > below
        return rows if ok else 0

    def pairs(self, rows: int) -> bool:
        """Whether a trim or full path exchanging `rows` rows gathers by chip
        pairs."""
        return 0 < self.pair_rows <= rows

    def rs_pairs(self, rows: int) -> bool:
        """Whether a trim or full path exchanging `rows` rows reduce-scatters
        by chip pairs."""
        return 0 < self.rs_pair_rows <= rows

    def pieced(self, rows: int) -> bool:
        """Whether a trim or full path exchanging `rows` rows exchanges by
        lane-group piece."""
        return 0 < self.piece_rows <= rows


def make_spec(
    n: int,
    m: int,
    h: int,
    pair_rows: int = 0,
    piece_rows: int = 0,
    rs_pair_rows: int = 0,
    flat_opt: bool = False,
    hop_xor: int = 0,
    small_fold: bool = False,
    fp_pieces: int = 1,
) -> AllReduceSpec:
    """pair_rows: the trim and full paths that exchange at least this many
    rows all-gather by chip pairs (0: none). piece_rows: the trim and full
    paths that exchange at least this many rows exchange by lane-group piece
    (0: none; none when a chunk is one lane group). rs_pair_rows: the trim
    and full paths that exchange at least this many rows reduce-scatter and
    all-gather by chip pairs (_exchange_rs_pairs; 0: none). flat_opt: the flat
    exchange reads the own chunk in place and sums in arrival order
    (_exchange_in_place). hop_xor: detect_2x2_diag_xor's result, which orders
    the flat_opt and chip-paired copies by distance (only on 8 ranks).
    small_fold: the third and half in-place fold paths. fp_pieces (2 or 3,
    a divisor of the lane groups per chunk): the chip-paired paths' pieces
    per chunk (_exchange_rs_pairs_pieces; else 1)."""
    info = pltpu.get_tpu_info()
    if not supported(n, m, h, info):
        raise ValueError(
            f"all-reduce of [{m}, {h}] over {n} ranks needs n >= 2, h / n a "
            f"multiple of {info.num_lanes} lanes and m a multiple of "
            f"{info.get_sublane_tiling(BF16)} rows"
        )
    tile_rows = info.get_sublane_tiling(BF16)
    if not 0 < pair_rows <= m:
        pair_rows = 0
    elif n % 2:
        raise ValueError(f"the chip-pair all-gather needs an even n, not {n}")
    else:
        pair_rows = tile_rows if pair_rows <= tile_rows else m
    if not 0 < rs_pair_rows <= m:
        rs_pair_rows = 0
    elif n % 2:
        raise ValueError(f"the chip-pair reduce-scatter needs an even n, not {n}")
    else:
        rs_pair_rows = tile_rows if rs_pair_rows <= tile_rows else m
    lane_groups = h // n // info.num_lanes
    if not 0 < piece_rows <= m or lane_groups < 2:
        piece_rows = 0
    else:
        piece_rows = tile_rows if piece_rows <= tile_rows else m
    if piece_rows and lane_groups > n:
        raise ValueError(
            f"the piece exchange needs at most {n} lane groups per chunk, not "
            f"{lane_groups}"
        )
    if not (rs_pair_rows or flat_opt) or n != 8 or hop_xor not in (1, 2, 3):
        hop_xor = 0
    if not rs_pair_rows or fp_pieces not in (2, 3) or lane_groups % fp_pieces:
        fp_pieces = 1
    return AllReduceSpec(
        n,
        m,
        h,
        tile_rows,
        info.num_lanes,
        pair_rows,
        piece_rows,
        rs_pair_rows,
        bool(flat_opt),
        hop_xor,
        bool(small_fold),
        fp_pieces,
    )


def kernel_name(spec: AllReduceSpec) -> str:
    name = f"moe_tp_decode_all_reduce-m_{spec.m}-h_{spec.h}-n_{spec.n}"
    if spec.pair_rows:
        name += f"-pairs_{spec.pair_rows}"
    if spec.piece_rows:
        name += f"-pieces_{spec.piece_rows}"
    if spec.rs_pair_rows:
        name += f"-rspairs_{spec.rs_pair_rows}"
    if spec.flat_opt:
        name += "-flo"
    if spec.hop_xor:
        name += f"-hop{spec.hop_xor}"
    if spec.small_fold:
        name += "-sfold"
    if spec.fp_pieces > 1:
        name += f"-p{spec.fp_pieces}"
    return name


def check_chip_pairs(places) -> None:
    """Raise unless places, (chip coords, core on chip) per mesh index, put
    indices 2i and 2i + 1 on the two cores of one chip and every chip holds
    one such pair, so the pairs cover every core once: the pairing
    _exchange_pairs assumes."""
    n = len(places)
    chips = [tuple(coords or ()) for coords, _ in places]
    cores = [core for _, core in places]
    if (
        n % 2
        or not all(chips)
        or None in cores
        or any(chips[i] != chips[i ^ 1] or cores[i] == cores[i ^ 1] for i in range(n))
        or len(set(chips)) != n // 2
    ):
        raise ValueError(
            "chip pairs: mesh indices 2i and 2i + 1 must be the two "
            f"cores of one chip, one pair per chip; mesh coords {chips}, "
            f"cores {cores}"
        )


def _flat_paths(spec: AllReduceSpec) -> tuple[bool, bool]:
    """(whether a fold, third or half path, whether a trim or full path) runs
    the flat reduce-scatter, which receives in `recv`."""
    trim_flat = spec.tile_rows < spec.m and not spec.rs_pairs(spec.tile_rows)
    folds = spec.fold or bool(spec.third_fold_rows or spec.half_fold_rows)
    return folds, not spec.rs_pair_rows or trim_flat


def _recv_shape(spec: AllReduceSpec) -> tuple[int, int, int] | None:
    """The flat reduce-scatter's receive slots: [n, m, chunk], or with chip
    pairs only as many rows and columns as the flat paths left exchange (the
    trim path's tile_rows rows, the half / third paths' chunk / 2 / 3, or the
    fold path's one lane group)."""
    folds, trim_full = _flat_paths(spec)
    if not spec.rs_pair_rows:
        return (spec.n, spec.m, spec.chunk)
    if not (folds or trim_full):
        return None
    if trim_full:
        width = spec.chunk
    elif spec.half_fold_rows:
        width = spec.chunk // 2
    elif spec.third_fold_rows:
        width = spec.chunk // 3
    else:
        width = spec.lanes
    return (spec.n, spec.tile_rows, width)


def detect_2x2_diag_xor(places) -> int:
    """The XOR of chip indices (1, 2 or 3) that reaches the diagonal chip of
    an 8-rank, 4-chip mesh whose chips form a 2x2 torus (two hops away, the
    other two chips one hop), with places as for check_chip_pairs; 0 for any
    other topology."""
    if not places or len(places) != 8:
        return 0
    try:
        check_chip_pairs(places)
    except ValueError:
        return 0
    chips = [tuple(int(v) for v in places[2 * c][0]) for c in range(4)]

    def hops(a, b):
        return sum(abs(x - y) for x, y in zip(a, b, strict=True))

    if len(chips[0]) < 2 or any(len(c) != len(chips[0]) for c in chips):
        return 0
    for diag in (3, 2, 1):
        near = [d for d in (1, 2, 3) if d != diag]
        if all(
            hops(chips[c], chips[c ^ diag]) == 2
            and all(hops(chips[c], chips[c ^ d]) == 1 for d in near)
            for c in range(4)
        ):
            return diag
    return 0


def _flat_order(spec, me):
    """(send peers, receive peers) of the flat_opt exchange: with hop_xor the
    diagonal chip's cores first and the chip-mate last for sends, the reverse
    for receives; else rank order from me."""
    n = spec.n
    if not spec.hop_xor:
        return (
            [lax.rem(me + step, n) for step in range(1, n)],
            [lax.rem(me + (n - step), n) for step in range(1, n)],
        )
    diag = spec.hop_xor
    near = [d for d in (1, 2, 3) if d != diag]
    masks = [mask for d in (diag, *near) for mask in (2 * d ^ 1, 2 * d)] + [1]
    return (
        [lax.bitwise_xor(me, mask) for mask in masks],
        [lax.bitwise_xor(me, mask) for mask in reversed(masks)],
    )


def _scratch_names(spec: AllReduceSpec) -> tuple[str, ...]:
    recv = ("recv",) if _recv_shape(spec) else ()
    fold = ("q",) if spec.fold else ()
    rs_pairs = (
        ("mates", "chip_sums", "slices", "mate_send", "mate_recv")
        if spec.rs_pair_rows
        else ()
    )
    return (
        *recv,
        "red",
        *fold,
        *rs_pairs,
        "rs_send",
        "rs_recv",
        "ag_send",
        "ag_recv",
        "loc",
    )


def scratch_shapes(spec: AllReduceSpec) -> list:
    """The epilogue's scratch, in the order `epilogue` takes it. rs_send,
    ag_send: n semaphores each; rs_recv: n, or with fp_pieces one per (piece,
    chip slot) when that is more (with exchange pieces, its first lane_groups
    count the pieces); ag_recv: n, or with pieces one per (owner, piece) for
    the chip-pair forwards, the first n per sender for the flat all-gather.
    Chip pairs (rs_pair_rows): the mate's chunks (one slot per chip, the last
    for my own chip), the chip sums I send and the ones I receive (one slot
    per other chip), and their semaphores (mate_recv: one per chip, plus one
    per remote chip for the later pieces with fp_pieces)."""
    n, m, w = spec.n, spec.m, spec.chunk
    pieced_flat = spec.piece_rows and _flat_paths(spec)[1]
    ag_recv = max(n * spec.lane_groups if pieced_flat else n, n * spec.fp_pieces)
    # Pieces: one reduce-scatter semaphore per (piece, chip slot).
    rs_recv = max(n, spec.fp_pieces * (n // 2 - 1))
    recv = _recv_shape(spec)
    fold = (
        [pltpu.VMEM((spec.tile_rows, spec.h // spec.lane_groups), BF16)]
        if spec.fold
        else []
    )
    rs_pairs = []
    if spec.rs_pair_rows:
        chips = n // 2
        # Pieces: the rest of each remote chunk lands on its own semaphore.
        mate_recv = chips + chips - 1 if spec.fp_pieces > 1 else chips
        rs_pairs = [
            pltpu.VMEM((chips, m, w), BF16),
            pltpu.VMEM((chips - 1, m, w), BF16),
            pltpu.VMEM((chips - 1, m, w), BF16),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((mate_recv,)),
        ]
    return [
        *([pltpu.VMEM(recv, BF16)] if recv else []),
        pltpu.VMEM((m, w), BF16),
        *fold,
        *rs_pairs,
        pltpu.SemaphoreType.DMA((n,)),
        pltpu.SemaphoreType.DMA((rs_recv,)),
        pltpu.SemaphoreType.DMA((n,)),
        pltpu.SemaphoreType.DMA((ag_recv,)),
        pltpu.SemaphoreType.DMA((2,)),
    ]


def vmem_bytes(spec: AllReduceSpec, info) -> int:
    """Tiled bytes of the scratch plus an upper bound of the epilogue's f32
    temporaries (two [m, h] matrices, k + 1 fold blocks): an estimate."""
    t = functools.partial(tiled_bytes, info=info)
    n, m, h, w = spec.n, spec.m, spec.h, spec.chunk
    total = t((m, w), BF16) + 2 * t((m, h), F32)
    recv = _recv_shape(spec)
    if recv:
        total += t(recv, BF16)
    if spec.rs_pair_rows:
        chips = n // 2
        total += t((chips, m, w), BF16) + 2 * t((chips - 1, m, w), BF16)
    if spec.fold:
        block = (spec.tile_rows, h // spec.lane_groups)
        total += t(block, BF16) + (spec.lane_groups + 1) * t(block, F32)
    return total


def staged_vmem_bytes(spec: AllReduceSpec, info) -> int:
    """vmem_bytes for `epilogue_staged`: the caller stages its partial in
    out_ref itself, so no [m, h] f32 temporary of the epilogue is live; the
    scratch and the fold blocks remain."""
    return vmem_bytes(spec, info) - 2 * tiled_bytes((spec.m, spec.h), F32, info)


def _cols(ref, t, size):
    """Column block t (traced) of width `size` of a 2-D ref view."""
    return ref.at[:, pl.ds(pl.multiple_of(t * size, size), size)]


def _send_all(spec, me, src_of, dst_of, send_sem, recv_sem):
    """Start my src_of(t) -> rank t's dst_of(me) for every other rank t, the
    k-th to t = (me + k) % n; rank t's recv_sem.at[me] counts the bytes."""
    sends = []
    for step in range(1, spec.n):
        t = lax.rem(me + step, spec.n)
        copy = pltpu.make_async_remote_copy(
            src_of(t),
            dst_of(me),
            send_sem.at[step],
            recv_sem.at[me],
            device_id=(t,),
            device_id_type=_MESH,
        )
        copy.start()
        sends.append(copy)
    return sends


def _recv_all(spec, me, dst_of, recv_sem):
    """Wait for every other rank t's copy into my dst_of(t) (byte exact: a
    local descriptor of the received view)."""
    peers = [lax.rem(me + (spec.n - step), spec.n) for step in range(1, spec.n)]
    for t in peers:
        pltpu.make_async_copy(dst_of(t), dst_of(t), recv_sem.at[t]).wait_recv()


def _sum_slots(load, count):
    """f32 sum of count bf16 slots in slot (rank) order."""
    acc = load(0).astype(F32)
    for s in range(1, count):
        acc = acc + load(s).astype(F32)
    return acc


def _masked(partial, nv, rows, dtype):
    """partial[:rows] rounded to bf16, then in `dtype`, with rows >= nv set
    to +0 (nv None: no mask). The select runs in f32 (the int32 row mask has
    the 32-bit layout), so the values stay exact."""
    p = partial if rows == partial.shape[0] else partial[:rows]
    p = p.astype(BF16)
    if nv is None:
        return p.astype(dtype)
    row = lax.broadcasted_iota(jnp.int32, p.shape, 0)
    return jnp.where(row < nv, p.astype(F32), 0.0).astype(dtype)


def _stage_rows(out_ref, partial, nv):
    """out_ref = partial (bf16) with rows >= nv zeroed; a full bucket skips
    the mask."""
    m = out_ref.shape[0]

    @pl.when(nv == m)
    def _all_valid():
        out_ref[...] = _masked(partial, None, m, out_ref.dtype)

    @pl.when(nv < m)
    def _some_padding():
        out_ref[...] = _masked(partial, nv, m, out_ref.dtype)


def _fold(spec, p32):
    """[tile_rows, h] f32 (rows >= n_valid zero) -> [tile_rows, h / k] f32."""
    tr, k, r = spec.tile_rows, spec.lane_groups, spec.fold_rows
    hk = spec.h // k
    row = lax.broadcasted_iota(jnp.int32, (tr, hk), 0)
    q = jnp.zeros((tr, hk), F32)
    for j in range(k):
        blk = p32[:, j * hk : (j + 1) * hk]
        if j:
            blk = pltpu.roll(blk, j * r, 0)
        q = jnp.where((row >= j * r) & (row < (j + 1) * r), blk, q)
    return q


def _unfold(spec, q32, nv, out_ref):
    """Inverse of _fold into out_ref; rows >= nv are +0."""
    tr, k, r, m = spec.tile_rows, spec.lane_groups, spec.fold_rows, spec.m
    hk = spec.h // k
    row = lax.broadcasted_iota(jnp.int32, (tr, hk), 0)
    for j in range(k):
        blk = q32 if j == 0 else pltpu.roll(q32, tr - j * r, 0)
        out_ref[pl.ds(0, tr), pl.ds(j * hk, hk)] = jnp.where(row < nv, blk, 0.0).astype(
            out_ref.dtype
        )
    if m > tr:
        out_ref[pl.ds(tr, m - tr), :] = jnp.zeros((m - tr, spec.h), out_ref.dtype)


def _fold_k_inplace(spec, k, nv, partial, out_ref):
    """Fold rows [0, tile_rows / k) of `partial` (or of the staged out_ref
    when partial is None), rows >= nv zero, into out_ref[0:tile_rows,
    0:h / k] in place: q[j * r + i, x] = p[i, j * h / k + x], r = tile_rows / k,
    in column blocks of at most 1024."""
    tr, h = spec.tile_rows, spec.h
    r, hk = tr // k, h // k
    step = 1024 if hk % 1024 == 0 else (512 if hk % 512 == 0 else hk)
    for c0 in range(0, hk, step):
        row = lax.broadcasted_iota(jnp.int32, (tr, step), 0)
        q = jnp.zeros((tr, step), F32)
        for j in range(k):
            col0 = j * hk + c0
            if partial is None:
                blk = out_ref[pl.ds(0, tr), pl.ds(col0, step)].astype(F32)
            else:
                blk = partial[:tr, col0 : col0 + step].astype(BF16).astype(F32)
            blk = jnp.where(row < nv, blk, 0.0)
            if j:
                blk = pltpu.roll(blk, j * r, 0)
            q = jnp.where((row >= j * r) & (row < (j + 1) * r), blk, q)
        out_ref[pl.ds(0, tr), pl.ds(c0, step)] = q.astype(out_ref.dtype)


def _unfold_k_inplace(spec, k, nv, out_ref):
    """Inverse of _fold_k_inplace on out_ref; rows >= nv are +0."""
    tr, h, m = spec.tile_rows, spec.h, spec.m
    r, hk = tr // k, h // k
    step = 1024 if hk % 1024 == 0 else (512 if hk % 512 == 0 else hk)
    for c0 in range(0, hk, step):
        q32 = out_ref[pl.ds(0, tr), pl.ds(c0, step)].astype(F32)
        row = lax.broadcasted_iota(jnp.int32, (tr, step), 0)
        # Block 0 last: it overwrites the folded matrix the others read.
        for j in range(k - 1, -1, -1):
            blk = q32 if j == 0 else pltpu.roll(q32, tr - j * r, 0)
            out_ref[pl.ds(0, tr), pl.ds(j * hk + c0, step)] = jnp.where(
                row < nv, blk, 0.0
            ).astype(out_ref.dtype)
    if m > tr:
        out_ref[pl.ds(tr, m - tr), :] = jnp.zeros((m - tr, h), out_ref.dtype)


def _exchange(spec, me, buf, rows, cols, s):
    """All-reduce of buf ([rows, cols], in place): reduce-scatter, f32 sum,
    all-gather."""
    n, cw = spec.n, cols // spec.n

    def slot(q):
        return s["recv"].at[q, pl.ds(0, rows), pl.ds(0, cw)]

    def chunk(t):
        return _cols(buf, t, cw)

    red = s["red"].at[pl.ds(0, rows), pl.ds(0, cw)]
    own = pltpu.make_async_copy(chunk(me), slot(me), s["loc"].at[0])
    own.start()
    rs = _send_all(spec, me, chunk, slot, s["rs_send"], s["rs_recv"])
    own.wait()
    _recv_all(spec, me, slot, s["rs_recv"])
    red[...] = _sum_slots(
        lambda q: s["recv"][q, pl.ds(0, rows), pl.ds(0, cw)], n
    ).astype(red.dtype)
    own_ag = pltpu.make_async_copy(red, chunk(me), s["loc"].at[1])
    own_ag.start()
    ag = _send_all(spec, me, lambda t: red, chunk, s["ag_send"], s["ag_recv"])
    own_ag.wait()
    _recv_all(spec, me, chunk, s["ag_recv"])
    for copy in (*rs, *ag):
        copy.wait_send()


def _exchange_in_place(spec, me, buf, rows, cols, s):
    """_exchange (spec.flat_opt) with my own chunk summed where it lies (no
    local copy), the received slots added in receive order, and the sum
    written back into it, the all-gather's source."""
    cw = cols // spec.n
    send_peers, recv_peers = _flat_order(spec, me)

    def slot(q):
        return s["recv"].at[q, pl.ds(0, rows), pl.ds(0, cw)]

    def chunk(t):
        return _cols(buf, t, cw)

    def put(src, dst, t, k, send_sem, recv_sem):
        copy = pltpu.make_async_remote_copy(
            src,
            dst,
            send_sem.at[k],
            recv_sem.at[me],
            device_id=(t,),
            device_id_type=_MESH,
        )
        copy.start()
        return copy

    rs = [
        put(chunk(t), slot(me), t, k, s["rs_send"], s["rs_recv"])
        for k, t in enumerate(send_peers, 1)
    ]
    acc = chunk(me)[...].astype(F32)
    for t in recv_peers:
        landed = slot(t)
        pltpu.make_async_copy(landed, landed, s["rs_recv"].at[t]).wait_recv()
        acc = acc + landed[...].astype(F32)
    chunk(me)[...] = acc.astype(buf.dtype)
    ag = [
        put(chunk(me), chunk(me), t, k, s["ag_send"], s["ag_recv"])
        for k, t in enumerate(send_peers, 1)
    ]
    for t in recv_peers:
        pltpu.make_async_copy(chunk(t), chunk(t), s["ag_recv"].at[t]).wait_recv()
    for copy in (*rs, *ag):
        copy.wait_send()


def _exchange_pairs(spec, me, buf, rows, cols, s):
    """_exchange with the all-gather by chip pairs: my sum to the ranks of my
    parity (k-th to (me + 2k) % n) and to my mate, then each chunk of my
    parity forwarded to my mate as it lands, in the order its owners send.
    ag_send: 1..n/2-1 parity, n/2 mate, n/2+1.. forwards; ag_recv is indexed
    by the chunk's owner, so every slot still takes one copy."""
    n, cw = spec.n, cols // spec.n
    half, mate = n // 2, lax.bitwise_xor(me, 1)

    def slot(q):
        return s["recv"].at[q, pl.ds(0, rows), pl.ds(0, cw)]

    def chunk(t):
        return _cols(buf, t, cw)

    def put(src, t, owner, k):
        copy = pltpu.make_async_remote_copy(
            src,
            chunk(owner),
            s["ag_send"].at[k],
            s["ag_recv"].at[owner],
            device_id=(t,),
            device_id_type=_MESH,
        )
        copy.start()
        return copy

    def land(q):
        pltpu.make_async_copy(chunk(q), chunk(q), s["ag_recv"].at[q]).wait_recv()

    red = s["red"].at[pl.ds(0, rows), pl.ds(0, cw)]
    own = pltpu.make_async_copy(chunk(me), slot(me), s["loc"].at[0])
    own.start()
    rs = _send_all(spec, me, chunk, slot, s["rs_send"], s["rs_recv"])
    own.wait()
    _recv_all(spec, me, slot, s["rs_recv"])
    red[...] = _sum_slots(
        lambda q: s["recv"][q, pl.ds(0, rows), pl.ds(0, cw)], n
    ).astype(red.dtype)
    own_ag = pltpu.make_async_copy(red, chunk(me), s["loc"].at[1])
    own_ag.start()
    ag = [put(red, lax.rem(me + 2 * k, n), me, k) for k in range(1, half)]
    ag.append(put(red, mate, me, half))
    own_ag.wait()
    for k in range(1, half):
        q = lax.rem(me + (n - 2 * k), n)
        land(q)
        ag.append(put(chunk(q), mate, q, half + k))
    for k in range(half):
        land(lax.rem(mate + (n - 2 * k), n))
    for copy in (*rs, *ag):
        copy.wait_send()


def _chip_order(spec, chip):
    """(remote chips in send order, remote chips in all-gather landing order)
    of the chip-paired exchange: chip + 1, chip + 2, ... and the reverse, or
    with spec.hop_xor the diagonal chip first and last."""
    chips = spec.n // 2
    hop = spec.hop_xor
    if hop:
        near = [d for d in (1, 2, 3) if d != hop]
        return (
            [lax.bitwise_xor(chip, d) for d in (hop, *near)],
            [lax.bitwise_xor(chip, d) for d in (*near, hop)],
        )
    return (
        [lax.rem(chip + step, chips) for step in range(1, chips)],
        [lax.rem(chip + (chips - k), chips) for k in range(1, chips)],
    )


def _exchange_rs_pairs(
    spec, me, buf, rows, cols, s, stage_chunk=None, stage_piece=None
):
    """All-reduce of buf ([rows, cols], in place) by chip pairs: 2-stage
    reduce-scatter, then the chip-paired all-gather. stage_chunk(t), when
    given, stages chunk t of buf right before its first read or send, so the
    caller's staging overlaps the copies.

    1. Stage-1 copies to my mate: the chunks its parity owns on the other
       chips (remote chips first), then its own chunk.
    2. As each lands, my chunk of that chip plus the mate's copy, in f32,
       rounded to bf16, goes to the rank of my parity on that chip.
    3. My own chunk: my copy plus the mate's in f32, rounded through bf16,
       plus the n / 2 - 1 received chip sums in chip-slot order, rounded to
       bf16 into buf.
    4. The all-gather by chip pairs, each chunk of my parity forwarded to my
       mate as it lands.
    mates.at[slot] holds the mate's copy of my chunk on remote chip
    (chip + slot + 1) % chips, its last slot the mate's copy of my own;
    slices.at[slot] the chip sum from chip (chip - slot - 1) % chips. With
    spec.hop_xor the remote chips are chip ^ d for d = (diagonal, then the
    two neighbours), each chip sum has its own semaphore, the sums are added
    neighbours first, and the mate's sends are waited at the end (they
    landed before any chunk they read is gathered over). With
    spec.fp_pieces > 1, _exchange_rs_pairs_pieces."""
    if spec.fp_pieces > 1:
        _exchange_rs_pairs_pieces(
            spec, me, buf, rows, cols, s, stage_chunk, stage_piece
        )
        return
    n, cw = spec.n, cols // spec.n
    chips = n // 2
    parity = lax.rem(me, 2)
    chip = lax.div(me, 2)
    mate = lax.bitwise_xor(me, 1)
    rr = pl.ds(0, rows)
    hop = spec.hop_xor
    remote_chips, gather_chips = _chip_order(spec, chip)
    sum_slots = (1, 2, 0)  # with hop: the neighbours' slots first

    def chunk(t):
        return _cols(buf, t, cw)

    def stage(t):
        if stage_chunk is not None:
            stage_chunk(t)

    def mate_view(slot):
        return s["mates"].at[slot, rr, pl.ds(0, cw)]

    def slice_view(slot):
        return s["slices"].at[slot, rr, pl.ds(0, cw)]

    def put(src, dst, t, send_sem, recv_sem):
        copy = pltpu.make_async_remote_copy(
            src, dst, send_sem, recv_sem, device_id=(t,), device_id_type=_MESH
        )
        copy.start()
        return copy

    mate_sends = []
    for slot, to in enumerate(remote_chips):
        col = 2 * to + (1 - parity)
        stage(col)
        mate_sends.append(
            put(
                chunk(col),
                mate_view(slot),
                mate,
                s["mate_send"].at[0],
                s["mate_recv"].at[slot],
            )
        )
    stage(mate)
    mate_sends.append(
        put(
            chunk(mate),
            mate_view(chips - 1),
            mate,
            s["mate_send"].at[0],
            s["mate_recv"].at[chips - 1],
        )
    )

    rs = []
    for slot, to in enumerate(remote_chips):
        col = 2 * to + parity
        stage(col)
        landed = mate_view(slot)
        pltpu.make_async_copy(landed, landed, s["mate_recv"].at[slot]).wait_recv()
        chip_sum = s["chip_sums"].at[slot, rr, pl.ds(0, cw)]
        chip_sum[...] = (chunk(col)[...].astype(F32) + landed[...].astype(F32)).astype(
            BF16
        )
        rs.append(
            put(
                chip_sum,
                slice_view(slot),
                col,
                s["rs_send"].at[0],
                s["rs_recv"].at[slot if hop else 0],
            )
        )

    stage(me)
    own_mate = mate_view(chips - 1)
    pltpu.make_async_copy(own_mate, own_mate, s["mate_recv"].at[chips - 1]).wait_recv()
    acc = chunk(me)[...].astype(F32) + own_mate[...].astype(F32)
    acc = acc.astype(BF16).astype(F32)
    if not hop:
        # The mate's sends read chunks of buf, which the all-gather overwrites.
        for copy in mate_sends:
            copy.wait_send()
    if hop:
        for slot in sum_slots:
            landed = slice_view(slot)
            pltpu.make_async_copy(landed, landed, s["rs_recv"].at[slot]).wait_recv()
            acc = acc + landed[...].astype(F32)
    elif chips > 1:
        # One wait for every chip sum: they share rs_recv.at[0], and their
        # bytes add up to the [chips - 1, rows, cw] view.
        landed = s["slices"].at[:, rr, pl.ds(0, cw)]
        pltpu.make_async_copy(landed, landed, s["rs_recv"].at[0]).wait_recv()
        acc = acc + _sum_slots(lambda q: s["slices"][q, rr, pl.ds(0, cw)], chips - 1)
    chunk(me)[...] = acc.astype(BF16)
    if hop:
        ag_src = chunk(me)
    else:
        ag_src = s["red"].at[rr, pl.ds(0, cw)]
        ag_src[...] = chunk(me)[...]

    def put_ag(src, t, owner):
        return put(src, chunk(owner), t, s["ag_send"].at[0], s["ag_recv"].at[owner])

    def land(q):
        pltpu.make_async_copy(chunk(q), chunk(q), s["ag_recv"].at[q]).wait_recv()

    ag = [put_ag(ag_src, 2 * to + parity, me) for to in remote_chips]
    ag.append(put_ag(ag_src, mate, me))
    for c in gather_chips:
        q = 2 * c + parity
        land(q)
        ag.append(put_ag(chunk(q), mate, q))
    land(mate)
    for c in gather_chips:
        land(2 * c + 1 - parity)
    for copy in (*rs, *ag, *(mate_sends if hop else ())):
        copy.wait_send()


def _exchange_rs_pairs_pieces(
    spec, me, buf, rows, cols, s, stage_chunk=None, stage_piece=None
):
    """_exchange_rs_pairs in spec.fp_pieces column pieces per chunk: each
    remote chip's piece p chip sum leaves as soon as it is encoded (pieces
    0 of every chip first); my chunk's pieces are summed and all-gathered one
    at a time; landed pieces are forwarded to my mate piece by piece. Every
    element gets the same sums in the same order as _exchange_rs_pairs.

    stage_piece(t, offset, width), when given, stages columns [offset,
    offset + width) of chunk t; then piece 0 of each remote chunk goes to my
    mate (and its chip sum out) before the rest of the chunks are staged and
    sent. Else stage_chunk(t), when given, stages whole chunks. rs_recv.at[p]
    (with hop_xor rs_recv.at[p * (chips - 1) + slot]) counts piece p's chip
    sums; mate_recv.at[chips + slot] the rest of remote chunk slot when
    staging by piece; ag_recv.at[owner * pieces + p] piece p of a chunk."""
    n, cw = spec.n, cols // spec.n
    chips = n // 2
    pieces = spec.fp_pieces
    pw = cw // pieces
    parity = lax.rem(me, 2)
    chip = lax.div(me, 2)
    mate = lax.bitwise_xor(me, 1)
    rr = pl.ds(0, rows)
    hop = spec.hop_xor
    remote_chips, gather_chips = _chip_order(spec, chip)
    split = stage_piece is not None
    first_w = pw if split else cw

    def view(t, off, width):
        return buf.at[:, pl.ds(pl.multiple_of(t * cw + off, pw), width)]

    def stage(t, off, width):
        if split:
            stage_piece(t, off, width)
        elif stage_chunk is not None and off == 0:
            stage_chunk(t)

    def mate_view(slot, off, width):
        return s["mates"].at[slot, rr, pl.ds(off, width)]

    def wait(ref, sem):
        pltpu.make_async_copy(ref, ref, sem).wait_recv()

    def put(src, dst, t, send_sem, recv_sem):
        copy = pltpu.make_async_remote_copy(
            src, dst, send_sem, recv_sem, device_id=(t,), device_id_type=_MESH
        )
        copy.start()
        return copy

    def rs_sem(slot, p):
        return s["rs_recv"].at[p * (chips - 1) + slot if hop else p]

    rs = []

    def send_chip_sum(slot, to, p):
        col = 2 * to + parity
        cs = s["chip_sums"].at[slot, rr, pl.ds(p * pw, pw)]
        mine = view(col, p * pw, pw)[...].astype(F32)
        cs[...] = (mine + mate_view(slot, p * pw, pw)[...].astype(F32)).astype(BF16)
        dst = s["slices"].at[slot, rr, pl.ds(p * pw, pw)]
        rs.append(put(cs, dst, col, s["rs_send"].at[0], rs_sem(slot, p)))

    def send_to_mate(t, slot, off, width, sem):
        return put(
            view(t, off, width),
            mate_view(slot, off, width),
            mate,
            s["mate_send"].at[0],
            s["mate_recv"].at[sem],
        )

    mate_sends = []
    for slot, to in enumerate(remote_chips):
        col = 2 * to + (1 - parity)
        stage(col, 0, first_w)
        mate_sends.append(send_to_mate(col, slot, 0, first_w, slot))
    if not split:
        stage(mate, 0, cw)
        mate_sends.append(send_to_mate(mate, chips - 1, 0, cw, chips - 1))
    for slot, to in enumerate(remote_chips):
        stage(2 * to + parity, 0, first_w)
        wait(mate_view(slot, 0, first_w), s["mate_recv"].at[slot])
        send_chip_sum(slot, to, 0)
    if split:
        rest = cw - pw
        for slot, to in enumerate(remote_chips):
            col = 2 * to + (1 - parity)
            stage(col, pw, rest)
            mate_sends.append(send_to_mate(col, slot, pw, rest, chips + slot))
        stage(mate, 0, cw)
        mate_sends.append(send_to_mate(mate, chips - 1, 0, cw, chips - 1))
    for p in range(1, pieces):
        for slot, to in enumerate(remote_chips):
            if split and p == 1:
                stage(2 * to + parity, pw, cw - pw)
                wait(mate_view(slot, pw, cw - pw), s["mate_recv"].at[chips + slot])
            send_chip_sum(slot, to, p)

    stage(me, 0, cw)
    own_mate = mate_view(chips - 1, 0, cw)
    wait(own_mate, s["mate_recv"].at[chips - 1])

    def put_ag(src, t, owner, p):
        dst = view(owner, p * pw, pw)
        return put(src, dst, t, s["ag_send"].at[0], s["ag_recv"].at[owner * pieces + p])

    ag = []
    for p in range(pieces):
        cols_p = pl.ds(p * pw, pw)
        acc = view(me, p * pw, pw)[...].astype(F32) + own_mate[:, cols_p].astype(F32)
        acc = acc.astype(BF16).astype(F32)
        slices = [s["slices"].at[slot, rr, cols_p] for slot in range(chips - 1)]
        if hop:
            for slot in (1, 2, 0):
                wait(slices[slot], rs_sem(slot, p))
                acc = acc + slices[slot][...].astype(F32)
        elif chips > 1:
            for slot in range(chips - 1):
                wait(slices[slot], rs_sem(slot, p))
            acc = acc + _sum_slots(lambda q, sl=slices: sl[q][...], chips - 1)
        mine = view(me, p * pw, pw)
        mine[...] = acc.astype(BF16)
        ag.extend(put_ag(mine, 2 * to + parity, me, p) for to in remote_chips)
        ag.append(put_ag(mine, mate, me, p))

    def land(q, p):
        wait(view(q, p * pw, pw), s["ag_recv"].at[q * pieces + p])

    for p in range(pieces):
        for c in gather_chips:
            q = 2 * c + parity
            land(q, p)
            ag.append(put_ag(view(q, p * pw, pw), mate, q, p))
    for p in range(pieces):
        land(mate, p)
        for c in gather_chips:
            land(2 * c + 1 - parity, p)
    for copy in (*mate_sends, *rs, *ag):
        copy.wait_send()


def _piece_views(spec, me, buf, rows, cols, s):
    """Views of one exchange in lane-group pieces: chunk and slot, each whole
    and by piece c (columns c * lanes .. c * lanes + lanes - 1 of the chunk),
    and red by piece. Returns (pieces, slot, slot_piece, chunk, chunk_piece,
    red_piece)."""
    cw, lw = cols // spec.n, spec.lanes

    def slot(q):
        return s["recv"].at[q, pl.ds(0, rows), pl.ds(0, cw)]

    def slot_piece(q, c):
        return s["recv"].at[q, pl.ds(0, rows), pl.ds(c * lw, lw)]

    def chunk(t):
        return _cols(buf, t, cw)

    def chunk_piece(t, c):
        return buf.at[:, pl.ds(pl.multiple_of(t * cw + c * lw, lw), lw)]

    def red_piece(c):
        return s["red"].at[pl.ds(0, rows), pl.ds(c * lw, lw)]

    return cw // lw, slot, slot_piece, chunk, chunk_piece, red_piece


def _rs_piece(spec, me, s, slot_piece, chunk_piece, c):
    """Start piece c's n - 1 remote copies; rank t's rs_recv.at[c] counts
    piece c's bytes from every sender, my rs_send.at[c] my sends of it."""
    sends = []
    for step in range(1, spec.n):
        t = lax.rem(me + step, spec.n)
        copy = pltpu.make_async_remote_copy(
            chunk_piece(t, c),
            slot_piece(me, c),
            s["rs_send"].at[c],
            s["rs_recv"].at[c],
            device_id=(t,),
            device_id_type=_MESH,
        )
        copy.start()
        sends.append(copy)
    return sends


def _sum_piece(spec, me, s, rows, slot_piece, red_piece, c):
    """Wait for piece c from all n - 1 senders (n - 1 piece-sized waits on its
    one byte-counted semaphore), then red piece c = the f32 sum of the n slots'
    piece c in slot (rank) order, rounded once. Returns the red piece."""
    lw = spec.lanes
    for step in range(1, spec.n):
        t = lax.rem(me + (spec.n - step), spec.n)
        view = slot_piece(t, c)
        pltpu.make_async_copy(view, view, s["rs_recv"].at[c]).wait_recv()
    red = red_piece(c)
    red[...] = _sum_slots(
        lambda q: s["recv"][q, pl.ds(0, rows), pl.ds(c * lw, lw)], spec.n
    ).astype(red.dtype)
    return red


def _rs_sum_pieces(spec, me, s, rows, views, gather):
    """Reduce-scatter by piece, two pieces in flight, and gather(c, red) once
    piece c is summed: start the own chunk's local copy and pieces 0 and 1;
    once my piece c sends are done, start piece c + 2, then wait for piece c
    to land, sum it and gather it. Returns the sends not yet waited."""
    pieces, slot, slot_piece, chunk, chunk_piece, red_piece = views
    own = pltpu.make_async_copy(chunk(me), slot(me), s["loc"].at[0])
    own.start()
    rs = [
        _rs_piece(spec, me, s, slot_piece, chunk_piece, c)
        for c in range(min(2, pieces))
    ]
    own.wait()
    for c in range(pieces):
        if c + 2 < pieces:
            for copy in rs[c]:
                copy.wait_send()
            rs.append(_rs_piece(spec, me, s, slot_piece, chunk_piece, c + 2))
        gather(c, _sum_piece(spec, me, s, rows, slot_piece, red_piece, c))
    return [copy for c in range(max(0, pieces - 2), pieces) for copy in rs[c]]


def _exchange_pieces(spec, me, buf, rows, cols, s):
    """_exchange pipelined by lane-group piece: piece c's all-gather starts
    once piece c of the reduce-scatter has landed from every sender and is
    summed. Every piece of a sender's chunk counts on its ag_recv slot, so the
    all-gather ends with one wait of the whole chunk per sender."""
    views = _piece_views(spec, me, buf, rows, cols, s)
    _, _, _, chunk, chunk_piece, _ = views
    ag, own_ag = [], []

    def gather(c, red):
        local = pltpu.make_async_copy(red, chunk_piece(me, c), s["loc"].at[1])
        local.start()
        own_ag.append(local)
        for step in range(1, spec.n):
            t = lax.rem(me + step, spec.n)
            copy = pltpu.make_async_remote_copy(
                red,
                chunk_piece(me, c),
                s["ag_send"].at[step],
                s["ag_recv"].at[me],
                device_id=(t,),
                device_id_type=_MESH,
            )
            copy.start()
            ag.append(copy)

    rs = _rs_sum_pieces(spec, me, s, rows, views, gather)
    for local in own_ag:
        local.wait()
    _recv_all(spec, me, chunk, s["ag_recv"])
    for copy in (*rs, *ag):
        copy.wait_send()


def _exchange_pairs_pieces(spec, me, buf, rows, cols, s):
    """_exchange_pairs pipelined by lane-group piece: once piece c is summed,
    my piece c goes to the ranks of my parity (k-th to (me + 2k) % n) and to
    my mate; once every piece is summed and sent, each piece of my parity's
    chunks is forwarded to my mate as it lands, piece-major. ag_send:
    1..n/2-1 parity, n/2 mate, n/2+1.. forwards (one semaphore per position,
    shared by the pieces); ag_recv.at[owner * pieces + c] counts piece c of
    the owner's chunk, so every (owner, piece) slot takes one copy."""
    n = spec.n
    half, mate = n // 2, lax.bitwise_xor(me, 1)
    views = _piece_views(spec, me, buf, rows, cols, s)
    pieces, _, _, _, chunk_piece, _ = views

    def put(src, t, owner, c, k):
        copy = pltpu.make_async_remote_copy(
            src,
            chunk_piece(owner, c),
            s["ag_send"].at[k],
            s["ag_recv"].at[owner * pieces + c],
            device_id=(t,),
            device_id_type=_MESH,
        )
        copy.start()
        return copy

    def land(q, c):
        view = chunk_piece(q, c)
        pltpu.make_async_copy(view, view, s["ag_recv"].at[q * pieces + c]).wait_recv()

    ag, own_ag = [], []

    def gather(c, red):
        local = pltpu.make_async_copy(red, chunk_piece(me, c), s["loc"].at[1])
        local.start()
        own_ag.append(local)
        ag.extend(put(red, lax.rem(me + 2 * k, n), me, c, k) for k in range(1, half))
        ag.append(put(red, mate, me, c, half))

    rs = _rs_sum_pieces(spec, me, s, rows, views, gather)
    for c in range(pieces):
        for k in range(1, half):
            q = lax.rem(me + (n - 2 * k), n)
            land(q, c)
            ag.append(put(chunk_piece(q, c), mate, q, c, half + k))
    for local in own_ag:
        local.wait()
    for c in range(pieces):
        for k in range(half):
            land(lax.rem(mate + (n - 2 * k), n), c)
    for copy in (*rs, *ag):
        copy.wait_send()


def _run_path(
    spec,
    kind,
    me,
    nv,
    partial,
    out_ref,
    s,
    barrier,
    stage_all=None,
    stage_chunk=None,
    stage_piece=None,
):
    """One row path (fold / third / half / trim / full): stage, barrier wait,
    exchange.
    partial None: out_ref already holds the staged partial (epilogue_staged),
    or stage_all() stages it lazily, or, on a chip-paired path,
    stage_chunk(t, rows, nv) one column chunk at a time."""
    m, h, tr = spec.m, spec.h, spec.tile_rows
    paired = kind in ("trim", "full") and spec.rs_pairs(m if kind == "full" else tr)
    by_chunk = paired and partial is None and (stage_chunk or stage_piece) is not None
    if partial is None and stage_all is not None and not by_chunk:
        stage_all()
    if kind == "fold":
        # Staged rows < nv hold bf16(partial), the others +0: what _masked gives.
        first = (
            out_ref[pl.ds(0, tr), :].astype(F32)
            if partial is None
            else _masked(partial, nv, tr, F32)
        )
        q = _fold(spec, first)
        s["q"][...] = q.astype(s["q"].dtype)
        buf, rows, cols = s["q"], tr, h // spec.lane_groups
    elif kind in ("third", "half"):
        k = 3 if kind == "third" else 2
        _fold_k_inplace(spec, k, nv, partial, out_ref)
        buf, rows, cols = out_ref.at[pl.ds(0, tr), pl.ds(0, h // k)], tr, h // k
    else:
        rows, cols = (m if kind == "full" else tr), h
        if partial is not None:
            _stage_rows(out_ref, partial, nv)
        buf = out_ref if rows == m else out_ref.at[pl.ds(0, rows)]
    pl.semaphore_wait(barrier, spec.n)
    if paired:
        if by_chunk and rows < m:
            out_ref[pl.ds(rows, m - rows), :] = jnp.zeros((m - rows, h), out_ref.dtype)
        _exchange_rs_pairs(
            spec,
            me,
            buf,
            rows,
            cols,
            s,
            stage_chunk=(
                (lambda t: stage_chunk(t, rows, nv))
                if by_chunk and stage_chunk is not None
                else None
            ),
            stage_piece=(
                (lambda t, off, width: stage_piece(t, off, width, rows, nv))
                if by_chunk and stage_piece is not None
                else None
            ),
        )
        return
    flat = kind not in ("trim", "full")
    if not flat and spec.pairs(rows):
        exchange = _exchange_pairs_pieces if spec.pieced(rows) else _exchange_pairs
    elif not flat and spec.pieced(rows):
        exchange = _exchange_pieces
    else:
        exchange = _exchange_in_place if spec.flat_opt else _exchange
    exchange(spec, me, buf, rows, cols, s)
    if kind == "fold":
        _unfold(spec, s["q"][...].astype(F32), nv, out_ref)
    elif flat:
        _unfold_k_inplace(spec, 3 if kind == "third" else 2, nv, out_ref)


def prologue(spec: AllReduceSpec) -> None:
    """Kernel entry: signal the barrier semaphore +1 on every rank, self
    included, so the work before the epilogue hides the barrier."""
    barrier = pltpu.get_barrier_semaphore()
    for d in range(spec.n):
        pl.semaphore_signal(
            barrier,
            inc=1,
            device_id=(d,),
            device_id_type=_MESH,
        )


def epilogue(spec: AllReduceSpec, rank, n_valid, partial, out_ref, scr) -> None:
    """All-reduce `partial` ([m, h], rounded to bf16) over the n ranks into
    out_ref, in place of the kernel's final store. `prologue` must have run
    at entry; scr: the refs of scratch_shapes(spec).

    rank (traced int32) must be this device's index in the 1-D mesh and
    n_valid (traced int32) the same on every rank; a violation hangs the
    kernel, which the start-up self-test exists to catch.
    """
    if partial.shape != (spec.m, spec.h) or tuple(out_ref.shape) != (spec.m, spec.h):
        raise ValueError(
            f"{kernel_name(spec)}: partial {partial.shape} / out {out_ref.shape} "
            f"!= ({spec.m}, {spec.h})"
        )
    _epilogue_paths(spec, rank, n_valid, partial, out_ref, scr)


def epilogue_staged(
    spec: AllReduceSpec,
    rank,
    n_valid,
    out_ref,
    scr,
    *,
    stage_all=None,
    stage_chunk=None,
    stage_piece=None,
) -> None:
    """epilogue for a caller that stages its partial in out_ref itself:
    out_ref[r] = bf16(partial[r]) for r < clamp(n_valid, 0, m) and +0 for
    the other rows, the store epilogue makes first (e.g. one column block at
    a time, so no [m, h] value is live). Without callbacks out_ref holds it
    already; else the path stages it, stage_all() at once or, on a
    chip-paired path, stage_chunk(t, rows, nv) column chunk t of rows
    [0, rows) right before its first read, so staging overlaps the copies
    (with spec.fp_pieces > 1, stage_piece(t, offset, width, rows, nv) by
    piece when given, see _exchange_rs_pairs_pieces).
    Plan VMEM with staged_vmem_bytes."""
    if tuple(out_ref.shape) != (spec.m, spec.h):
        raise ValueError(
            f"{kernel_name(spec)}: out {out_ref.shape} != ({spec.m}, {spec.h})"
        )
    _epilogue_paths(
        spec,
        rank,
        n_valid,
        None,
        out_ref,
        scr,
        stage_all=stage_all,
        stage_chunk=stage_chunk,
        stage_piece=stage_piece,
    )


def _epilogue_paths(
    spec,
    rank,
    n_valid,
    partial,
    out_ref,
    scr,
    stage_all=None,
    stage_chunk=None,
    stage_piece=None,
) -> None:
    """The zero / fold / third / half / trim / full dispatch of epilogue
    (partial None: epilogue_staged)."""
    s = dict(zip(_scratch_names(spec), scr, strict=True))
    barrier = pltpu.get_barrier_semaphore()
    m, tr = spec.m, spec.tile_rows
    nv = jnp.minimum(jnp.maximum(n_valid, 0), m)

    @pl.when(nv == 0)
    def _zero():
        if partial is not None or stage_all is not None:
            out_ref[...] = jnp.zeros(out_ref.shape, out_ref.dtype)
        pl.semaphore_wait(barrier, spec.n)

    lo = 0
    if spec.fold:

        @pl.when((nv > 0) & (nv <= spec.fold_rows))
        def _fold_path():
            _run_path(spec, "fold", rank, nv, partial, out_ref, s, barrier, stage_all)

        lo = spec.fold_rows
    for kind, hi in (("third", spec.third_fold_rows), ("half", spec.half_fold_rows)):
        if not hi:
            continue

        @pl.when((nv > lo) & (nv <= hi))
        def _small_fold_path(kind=kind):
            _run_path(spec, kind, rank, nv, partial, out_ref, s, barrier, stage_all)

        lo = hi
    if tr < m:

        @pl.when((nv > lo) & (nv <= tr))
        def _trim_path():
            _run_path(
                spec,
                "trim",
                rank,
                nv,
                partial,
                out_ref,
                s,
                barrier,
                stage_all=stage_all,
                stage_chunk=stage_chunk,
                stage_piece=stage_piece,
            )

        lo = tr

    @pl.when(nv > lo)
    def _full_path():
        _run_path(
            spec,
            "full",
            rank,
            nv,
            partial,
            out_ref,
            s,
            barrier,
            stage_all=stage_all,
            stage_chunk=stage_chunk,
            stage_piece=stage_piece,
        )


# ---------------------------------------------------------------------------
# Start-up self-test: the epilogue alone, on partials whose sums are exact.
# ---------------------------------------------------------------------------
def standalone(spec: AllReduceSpec):
    """pallas_call(meta, partial) -> out running prologue and epilogue only.

    meta: int32 [2] = (n_valid, rank) by scalar prefetch; partial and out:
    bf16 [m, h]. Call under shard_map over the 1-D mesh of n ranks.
    """

    def kernel(meta_ref, x_ref, out_ref, *scr):
        rank = meta_ref[1]
        prologue(spec)
        epilogue(spec, rank, meta_ref[0], x_ref[...], out_ref, scr)

    info = pltpu.get_tpu_info()
    need = 2 * tiled_bytes((spec.m, spec.h), BF16, info) + vmem_bytes(spec, info)
    limit = int(need * _STANDALONE_HEADROOM)
    if limit > int(info.vmem_capacity_bytes * VMEM_FRACTION):
        raise ValueError(f"{kernel_name(spec)} needs a VMEM limit of {limit} B")
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((spec.m, spec.h), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[vmem],
            out_specs=vmem,
            scratch_shapes=scratch_shapes(spec),
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=limit, collective_id=COLLECTIVE_ID
        ),
        name=kernel_name(spec),
    )


def selftest_inputs(spec: AllReduceSpec) -> np.ndarray:
    """[n, m, h] f32 partials whose partial and full sums are integers exact
    in bf16 and differ between column blocks: rank 0 holds its lane-block
    index modulo 256 - 6 (n - 1), rank d >= 1 holds
    ((d + 1) 3 + 5 row + 7 block) % 11 - 5. A chunk landing in the wrong
    column block (a wrong rank) changes the sum."""
    n, m, h = spec.n, spec.m, spec.h
    big = 2 ** (jnp.finfo(BF16).nmant + 1) - 6 * (n - 1)
    if big < 2:
        raise ValueError(f"the self-test sums are not exact in bf16 at n = {n}")
    d = np.arange(n)[:, None, None]
    r = np.arange(m)[None, :, None]
    c = np.arange(h)[None, None, :] // spec.lanes
    x = (((d + 1) * 3 + r * 5 + c * 7) % 11 - 5).astype(np.float32)
    x[0] = np.broadcast_to((c[0] % big).astype(np.float32), (m, h))
    return x


def selftest_row_counts(spec: AllReduceSpec) -> list[int]:
    """One n_valid per row path: full, fold, third, half, trim (where they
    exist), zero."""
    counts = [spec.m]
    if spec.fold:
        counts.append(spec.fold_rows)
    counts += [rows for rows in (spec.third_fold_rows, spec.half_fold_rows) if rows]
    if spec.tile_rows < spec.m:
        counts.append(spec.tile_rows)
    return [*counts, 0]


def selftest_ok(spec: AllReduceSpec, x: np.ndarray, out, n_valid: int) -> bool:
    """One rank's check of an all-reduce of selftest_inputs: rows < n_valid
    equal the exact sum, the other rows are +0."""
    want = np.asarray(x, np.float32).sum(0)
    got = np.asarray(out, np.float32).reshape(spec.m, spec.h)
    valid = min(max(int(n_valid), 0), spec.m)
    pad = got[valid:]
    return bool(
        np.array_equal(got[:valid], want[:valid])
        and np.all((pad == 0) & ~np.signbit(pad))
    )
