# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""In-kernel all-reduce of a bf16 [m, h] partial over the n ranks of a 1-D mesh.

A fused kernel calls `prologue` at entry and `epilogue` in place of its final
store, and adds `scratch_shapes` / `vmem_bytes` to its pallas_call;
`standalone` wraps the pair for the start-up self-test.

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

Fast chip pairs (spec.fast_pairs, spec.rs_pair_rows): a trim or full path that
exchanges at least rs_pair_rows rows runs a pipelined 2-stage chip-paired
reduce-scatter + chip-paired all-gather (_exchange_fast_pairs). Stage 1 sends
intra-chip mate chunks remote-chip-first; as each mate chunk lands, its chip
pair sum is rounded to bf16 and immediately launched over ICI, while the
own-chip pair sum is also rounded to bf16 before Stage-2 f32 accumulation. With
spec.fast_pairs_halves (even lane_groups >= 2), Stage-2 RS and AG split each
chunk into two lane-aligned halves so Half-0 AG overlaps Half-1 RS (0-ULP
bit-identical to single-chunk fast_pairs).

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

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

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
    rs_pair_rows: int = 0  # 0, tile_rows or m: fewest rows for fast chip-pair RS
    fast_pairs: bool = False  # pipelined 2-stage chip-paired RS + AG
    fast_pairs_halves: bool = False  # 2-half pipelined RS/AG overlap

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

    def pairs(self, rows: int) -> bool:
        """Whether a trim or full path exchanging `rows` rows gathers by chip
        pairs."""
        return 0 < self.pair_rows <= rows

    def rs_pairs(self, rows: int) -> bool:
        """Whether a trim or full path exchanging `rows` rows runs pipelined
        2-stage chip-paired reduce-scatter + chip-paired all-gather."""
        return self.fast_pairs and 0 < self.rs_pair_rows <= rows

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
    fast_pairs: bool = False,
    fast_pairs_halves: bool = False,
) -> AllReduceSpec:
    """Build a static all-reduce spec.

    pair_rows: the trim and full paths that exchange at least this many rows
    all-gather by chip pairs (0: none). piece_rows: the trim and full paths
    that exchange at least this many rows exchange by lane-group piece (0:
    none; none when a chunk is one lane group). rs_pair_rows / fast_pairs: the
    trim and full paths exchanging at least rs_pair_rows rows run pipelined
    2-stage chip-paired bf16 RS + AG; fast_pairs_halves splits each chunk into
    two lane-aligned halves when lane_groups is even and >= 2.
    """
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
    if rs_pair_rows > 0 and not fast_pairs:
        raise ValueError("rs_pair_rows > 0 requires fast_pairs=True")
    if not (fast_pairs and 0 < rs_pair_rows <= m):
        rs_pair_rows = 0
    elif n % 2:
        raise ValueError(f"the chip-pair reduce-scatter needs an even n, not {n}")
    else:
        rs_pair_rows = tile_rows if rs_pair_rows <= tile_rows else m
    use_fast_pairs = bool(fast_pairs) and rs_pair_rows > 0
    lane_groups = h // n // info.num_lanes
    use_fast_pairs_halves = (
        use_fast_pairs
        and bool(fast_pairs_halves)
        and lane_groups >= 2
        and lane_groups % 2 == 0
    )
    if use_fast_pairs and bool(fast_pairs_halves) and not use_fast_pairs_halves:
        logger.warning_once(
            "moe_tp_decode all_reduce: fast_pairs_halves disabled for h=%d, "
            "n=%d (lane_groups=%d; requires even lane_groups >= 2); falling "
            "back to single-chunk fast_pairs.",
            h,
            n,
            lane_groups,
        )
    if not 0 < piece_rows <= m or lane_groups < 2:
        piece_rows = 0
    else:
        piece_rows = tile_rows if piece_rows <= tile_rows else m
    if piece_rows and lane_groups > n:
        raise ValueError(
            f"the piece exchange needs at most {n} lane groups per chunk, not "
            f"{lane_groups}"
        )
    return AllReduceSpec(
        n,
        m,
        h,
        tile_rows,
        info.num_lanes,
        pair_rows,
        piece_rows,
        rs_pair_rows,
        use_fast_pairs,
        use_fast_pairs_halves,
    )


def rs_pairs_tag(
    rs_pair_rows: int,
    fast_pairs: bool,
    fast_pairs_halves: bool,
) -> str:
    """Kernel-name suffix for chip-paired reduce-scatter options."""
    if not rs_pair_rows:
        return ""
    tag = f"-rspairs_{rs_pair_rows}"
    if fast_pairs:
        tag += "_fp_h2" if fast_pairs_halves else "_fp"
    return tag


def kernel_name(spec: AllReduceSpec) -> str:
    name = f"moe_tp_decode_all_reduce-m_{spec.m}-h_{spec.h}-n_{spec.n}"
    name += rs_pairs_tag(spec.rs_pair_rows, spec.fast_pairs, spec.fast_pairs_halves)
    if spec.pair_rows:
        name += f"-pairs_{spec.pair_rows}"
    if spec.piece_rows:
        name += f"-pieces_{spec.piece_rows}"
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
            "chip-pair all-gather: mesh indices 2i and 2i + 1 must be the two "
            f"cores of one chip, one pair per chip; mesh coords {chips}, "
            f"cores {cores}"
        )


def _needs_flat_recv(spec: AllReduceSpec) -> bool:
    """Whether any row path still uses the 1-stage `recv` scratch."""
    return (
        not spec.rs_pair_rows
        or spec.fold
        or (spec.tile_rows < spec.m and spec.rs_pair_rows > spec.tile_rows)
    )


def _flat_recv_shape(spec: AllReduceSpec) -> tuple[int, int, int]:
    if not spec.rs_pair_rows:
        return (spec.n, spec.m, spec.chunk)
    recv_w = spec.chunk if spec.rs_pair_rows > spec.tile_rows else spec.lanes
    return (spec.n, spec.tile_rows, recv_w)


def _scratch_names(spec: AllReduceSpec) -> tuple[str, ...]:
    recv = ("recv",) if _needs_flat_recv(spec) else ()
    fold = ("q",) if spec.fold else ()
    rs_pair = (
        ("mates", "chip_sums", "slices", "mate_send", "mate_recv")
        if spec.rs_pair_rows
        else ()
    )
    return (
        *recv,
        "red",
        *fold,
        *rs_pair,
        "rs_send",
        "rs_recv",
        "ag_send",
        "ag_recv",
        "loc",
    )


def _needs_pieced_ag_recv(spec: AllReduceSpec) -> bool:
    if not spec.piece_rows:
        return False
    if not spec.fast_pairs:
        return True
    return spec.tile_rows < spec.m and spec.rs_pair_rows > spec.tile_rows


def scratch_shapes(spec: AllReduceSpec) -> list:
    """The epilogue's scratch, in the order `epilogue` takes it.

    With `rs_pair_rows`, allocates `mates`, `chip_sums`, `slices`, `mate_send`
    (1 semaphore) and `mate_recv` (`chips` semaphores) for Stage-1/Stage-2 chip
    pairs. `rs_send`, `rs_recv`, `ag_send`: n semaphores each (with pieces,
    `rs_recv`'s first `lane_groups` count the pieces); `ag_recv`: n, or with
    pieces `n * lane_groups` for chip-pair forwards, and at least `2 * n` when
    `fast_pairs_halves` is active.
    """
    n, m, w = spec.n, spec.m, spec.chunk
    ag_recv = n * spec.lane_groups if _needs_pieced_ag_recv(spec) else n
    if spec.fast_pairs_halves:
        ag_recv = max(ag_recv, 2 * n)
    recv = [pltpu.VMEM(_flat_recv_shape(spec), BF16)] if _needs_flat_recv(spec) else []
    fold = (
        [pltpu.VMEM((spec.tile_rows, spec.h // spec.lane_groups), BF16)]
        if spec.fold
        else []
    )
    rs_pair: list = []
    if spec.rs_pair_rows:
        chips = n // 2
        cs_shape = (max(chips - 1, 1), m, w)
        rs_pair = [
            pltpu.VMEM((chips, m, w), BF16),
            pltpu.VMEM(cs_shape, BF16),
            pltpu.VMEM(cs_shape, BF16),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((chips,)),
        ]
    return [
        *recv,
        pltpu.VMEM((m, w), BF16),
        *fold,
        *rs_pair,
        *[pltpu.SemaphoreType.DMA((n,)) for _ in range(3)],
        pltpu.SemaphoreType.DMA((ag_recv,)),
        pltpu.SemaphoreType.DMA((2,)),
    ]


def vmem_bytes(spec: AllReduceSpec, info) -> int:
    """Tiled bytes of the scratch plus an upper bound of the epilogue's f32
    temporaries (two [m, h] matrices, k + 1 fold blocks): an estimate."""
    t = functools.partial(tiled_bytes, info=info)
    n, m, h, w = spec.n, spec.m, spec.h, spec.chunk
    total = t((m, w), BF16) + 2 * t((m, h), F32)
    if _needs_flat_recv(spec):
        total += t(_flat_recv_shape(spec), BF16)
    if spec.rs_pair_rows:
        chips = n // 2
        cs_shape = (max(chips - 1, 1), m, w)
        total += t((chips, m, w), BF16) + 2 * t(cs_shape, BF16)
    if spec.fold:
        block = (spec.tile_rows, h // spec.lane_groups)
        total += t(block, BF16) + (spec.lane_groups + 1) * t(block, F32)
    return total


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


def _exchange_fast_pairs(spec, me, buf, rows, cols, s):
    """Pipelined 2-stage chip-paired bf16 RS + chip-paired AG.

    When ``spec.fast_pairs_halves`` is True (``n_parts == 2``), splits each
    rank's ``cw``-column chunk into two lane-aligned halves across Stage-2 RS
    and AllGather so Half-0 AG overlaps Half-1 Stage-2 RS on ICI. Output is
    0-ULP bit-identical between ``n_parts == 1`` and ``n_parts == 2``.
    """
    n, cw = spec.n, cols // spec.n
    n_parts = 2 if spec.fast_pairs_halves else 1
    cw_p = cw // n_parts
    chips = n // 2
    parity = lax.rem(me, 2)
    chip = lax.div(me, 2)
    mate = lax.bitwise_xor(me, 1)

    def chunk(t):
        return _cols(buf, t, cw)

    def chunk_p(t, p_idx):
        return buf.at[:, pl.ds(pl.multiple_of(t * cw + p_idx * cw_p, spec.lanes), cw_p)]

    def rcopy(src, dst, send_sem, recv_sem, dev):
        c = pltpu.make_async_remote_copy(
            src, dst, send_sem, recv_sem, device_id=(dev,), device_id_type=_MESH
        )
        c.start()
        return c

    def put_ag(src, t, owner, p_idx):
        return rcopy(
            src,
            chunk_p(owner, p_idx),
            s["ag_send"].at[p_idx],
            s["ag_recv"].at[p_idx * n + owner],
            t,
        )

    def land_ag(q, p_idx):
        c = chunk_p(q, p_idx)
        pltpu.make_async_copy(c, c, s["ag_recv"].at[p_idx * n + q]).wait_recv()

    # 1. Stage-1 intra-chip mate sends (remote chips first, own chip last).
    mate_sends = [
        rcopy(
            chunk(2 * lax.rem(chip + step, chips) + (1 - parity)),
            s["mates"].at[step - 1, pl.ds(0, rows), pl.ds(0, cw)],
            s["mate_send"].at[0],
            s["mate_recv"].at[step - 1],
            mate,
        )
        for step in range(1, chips)
    ]
    mate_sends.append(
        rcopy(
            chunk(mate),
            s["mates"].at[chips - 1, pl.ds(0, rows), pl.ds(0, cw)],
            s["mate_send"].at[0],
            s["mate_recv"].at[chips - 1],
            mate,
        )
    )

    # 2. Pipeline mate recv -> bf16 chip sum -> Stage-2 RS (part-0 first, then part-1).
    rs_sends, part1_meta = [], []
    for step in range(1, chips):
        to = lax.rem(chip + step, chips)
        my_col = 2 * to + parity
        mv = s["mates"].at[step - 1, pl.ds(0, rows), pl.ds(0, cw)]
        pltpu.make_async_copy(mv, mv, s["mate_recv"].at[step - 1]).wait_recv()
        cs = s["chip_sums"].at[step - 1]
        cs[pl.ds(0, rows), pl.ds(0, cw)] = (
            chunk(my_col)[...].astype(F32) + mv[...].astype(F32)
        ).astype(BF16)
        target = 2 * to + parity
        rs_sends.append(
            rcopy(
                cs.at[pl.ds(0, rows), pl.ds(0, cw_p)],
                s["slices"].at[step - 1, pl.ds(0, rows), pl.ds(0, cw_p)],
                s["rs_send"].at[0],
                s["rs_recv"].at[0],
                target,
            )
        )
        if n_parts == 2:
            part1_meta.append((step - 1, target))

    for slot_idx, target in part1_meta:
        cs = s["chip_sums"].at[slot_idx]
        rs_sends.append(
            rcopy(
                cs.at[pl.ds(0, rows), pl.ds(cw_p, cw_p)],
                s["slices"].at[slot_idx, pl.ds(0, rows), pl.ds(cw_p, cw_p)],
                s["rs_send"].at[1],
                s["rs_recv"].at[1],
                target,
            )
        )

    # 3. Own chip pair sum rounded to bf16 while Stage-2 RS flies over ICI.
    mv_own = s["mates"].at[chips - 1, pl.ds(0, rows), pl.ds(0, cw)]
    pltpu.make_async_copy(mv_own, mv_own, s["mate_recv"].at[chips - 1]).wait_recv()
    acc = (
        (chunk(me)[...].astype(F32) + mv_own[...].astype(F32)).astype(BF16).astype(F32)
    )
    acc_parts = (acc[:, :cw_p], acc[:, cw_p:]) if n_parts == 2 else (acc,)

    # 4. Drain Stage-1 mate sends before AG writes into buf.
    for copy in mate_sends:
        copy.wait_send()

    # 5. Per-part Stage-2 RS wait -> reduce -> launch AG immediately.
    ag = []
    for p_idx in range(n_parts):
        col_off = p_idx * cw_p
        ap = acc_parts[p_idx]
        if chips > 1:
            sp = s["slices"].at[:, pl.ds(0, rows), pl.ds(col_off, cw_p)]
            pltpu.make_async_copy(sp, sp, s["rs_recv"].at[p_idx]).wait_recv()
            ap = ap + _sum_slots(
                lambda c_idx, _off=col_off: s["slices"][
                    c_idx, pl.ds(0, rows), pl.ds(_off, cw_p)
                ],
                chips - 1,
            )
        red_val = ap.astype(BF16)
        red_p = s["red"].at[pl.ds(0, rows), pl.ds(col_off, cw_p)]
        red_p[...] = red_val
        chunk_p(me, p_idx)[...] = red_val
        for k in range(1, chips):
            ag.append(put_ag(red_p, lax.rem(me + 2 * k, n), me, p_idx))
        ag.append(put_ag(red_p, mate, me, p_idx))

    # 6. Eager mate forwarding and send drain.
    for p_idx in range(n_parts):
        for k in range(1, chips):
            q = lax.rem(me + (n - 2 * k), n)
            land_ag(q, p_idx)
            ag.append(put_ag(chunk_p(q, p_idx), mate, q, p_idx))
    for p_idx in range(n_parts):
        for k in range(chips):
            land_ag(lax.rem(mate + (n - 2 * k), n), p_idx)
    for copy in (*rs_sends, *ag):
        copy.wait_send()


def _run_path(spec, kind, me, nv, partial, out_ref, s, barrier):
    """One row path (fold / trim / full): stage, barrier wait, exchange."""
    m, h, tr = spec.m, spec.h, spec.tile_rows
    if kind == "fold":
        q = _fold(spec, _masked(partial, nv, tr, F32))
        s["q"][...] = q.astype(s["q"].dtype)
        buf, rows, cols = s["q"], tr, h // spec.lane_groups
    else:
        rows, cols = (m if kind == "full" else tr), h
        _stage_rows(out_ref, partial, nv)
        buf = out_ref if rows == m else out_ref.at[pl.ds(0, rows)]
    pl.semaphore_wait(barrier, spec.n)
    if kind != "fold" and spec.rs_pairs(rows):
        exchange = _exchange_fast_pairs
    elif kind != "fold" and spec.pairs(rows):
        exchange = _exchange_pairs_pieces if spec.pieced(rows) else _exchange_pairs
    elif kind != "fold" and spec.pieced(rows):
        exchange = _exchange_pieces
    else:
        exchange = _exchange
    exchange(spec, me, buf, rows, cols, s)
    if kind == "fold":
        _unfold(spec, s["q"][...].astype(F32), nv, out_ref)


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
    s = dict(zip(_scratch_names(spec), scr, strict=True))
    barrier = pltpu.get_barrier_semaphore()
    m, tr = spec.m, spec.tile_rows
    nv = jnp.minimum(jnp.maximum(n_valid, 0), m)

    @pl.when(nv == 0)
    def _zero():
        out_ref[...] = jnp.zeros(out_ref.shape, out_ref.dtype)
        pl.semaphore_wait(barrier, spec.n)

    lo = 0
    if spec.fold:

        @pl.when((nv > 0) & (nv <= spec.fold_rows))
        def _fold_path():
            _run_path(spec, "fold", rank, nv, partial, out_ref, s, barrier)

        lo = spec.fold_rows
    if tr < m:

        @pl.when((nv > lo) & (nv <= tr))
        def _trim_path():
            _run_path(spec, "trim", rank, nv, partial, out_ref, s, barrier)

        lo = tr

    @pl.when(nv > lo)
    def _full_path():
        _run_path(spec, "full", rank, nv, partial, out_ref, s, barrier)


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
    """One n_valid per row path: full, fold, trim (where they exist), zero."""
    counts = [spec.m]
    if spec.fold:
        counts.append(spec.fold_rows)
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
