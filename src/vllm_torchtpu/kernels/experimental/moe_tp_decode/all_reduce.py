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
WIRES = ("bf16", "int16", "int8")
Q16_HEADER_ROWS = 16
Q8_HEADER_ROWS = 32
COLLECTIVE_ID = 0
VMEM_FRACTION = 0.75
_MESH = pl.DeviceIdType.MESH
# `standalone` asks for this multiple of its planned bytes.
_STANDALONE_HEADROOM = 2.0


def _norm_wire(wire: str) -> str:
    w = (wire or "bf16").strip().lower()
    if w not in WIRES:
        raise ValueError(f"wire must be one of {WIRES}, got {wire!r}")
    return w


def _wire_rows(wire: str, rows: int) -> tuple:
    """(wire dtype, scale-header rows, padded payload rows) for a chip-sum slice."""
    if wire == "bf16":
        return BF16, 0, rows
    if wire == "int16":
        return (
            jnp.int16,
            Q16_HEADER_ROWS,
            pl.cdiv(rows, Q16_HEADER_ROWS) * Q16_HEADER_ROWS,
        )
    return jnp.int8, Q8_HEADER_ROWS, pl.cdiv(rows, Q8_HEADER_ROWS) * Q8_HEADER_ROWS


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
    chunks and sublane-aligned rows (>= one bf16 row tile)."""
    tile_rows = info.get_sublane_tiling(BF16)
    return (
        n >= 2
        and h % n == 0
        and (h // n) % info.num_lanes == 0
        and m >= tile_rows
        and m % info.num_sublanes == 0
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
    wire: str = "bf16"  # Stage-2 inter-chip RS wire ("bf16", "int16", "int8")
    fast_pairs: bool = False  # pipelined whole-chunk chip-paired RS+AG
    fp_opt: bool = False  # single-write chunk(me) + deferred mate wait
    hop_xor: int = 0  # 1, 2, or 3: diagonal chip XOR on 4-chip 2x2 torus
    small_fold: str = ""  # "", "flat", or "fp": half/third in-place fold
    fp_pieces: int = 1  # 1, 2, or 3: pipelined RS+AG pieces in fast_pairs
    flat_opt: bool = False  # zero-DMA own-chunk + hop-ordered flat _exchange
    s1_pieces: bool = False  # Piece-0 Stage-1 mate + Stage-2 RS fast launch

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
    def has_third_fold(self) -> bool:
        return (
            bool(self.small_fold)
            and self.lane_groups >= 6
            and self.lane_groups % 3 == 0
            and (self.tile_rows // 3) > self.fold_rows
        )

    @property
    def third_fold_rows(self) -> int:
        return self.tile_rows // 3

    @property
    def has_half_fold(self) -> bool:
        lo = self.third_fold_rows if self.has_third_fold else self.fold_rows
        return (
            bool(self.small_fold)
            and self.lane_groups >= 2
            and self.lane_groups % 2 == 0
            and (self.tile_rows // 2) > lo
        )

    @property
    def half_fold_rows(self) -> int:
        return self.tile_rows // 2

    def pairs(self, rows: int) -> bool:
        """Whether a trim or full path exchanging `rows` rows gathers by chip
        pairs."""
        return 0 < self.pair_rows <= rows

    def rs_pairs(self, rows: int) -> bool:
        """Whether a trim or full path exchanging `rows` rows reduce-scatters by
        chip pairs."""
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
    wire: str = "bf16",
    fast_pairs: bool = False,
    fp_opt: bool = False,
    hop_xor: int = 0,
    small_fold: str = "",
    fp_pieces: int = 1,
    flat_opt: bool = False,
    s1_pieces: bool = False,
) -> AllReduceSpec:
    """pair_rows: the trim and full paths that exchange at least this many
    rows all-gather by chip pairs (0: none). piece_rows: the trim and full
    paths that exchange at least this many rows exchange by lane-group piece
    (0: none; none when a chunk is one lane group). rs_pair_rows / wire: the
    trim and full paths that exchange at least rs_pair_rows rows run a 2-stage
    chip-paired reduce-scatter over `wire` ("bf16", "int16", or "int8").
    fast_pairs: when rs_pair_rows is active, pipeline Stage-1 mate recv ->
    Stage-2 inter-chip RS per chip, keep own-chip pair sum in f32 without
    local quant/DMA/dequant, and run whole-chunk chip-paired AG with batched
    single-semaphore RS receive."""
    w_norm = _norm_wire(wire)
    info = pltpu.get_tpu_info()
    if not supported(n, m, h, info):
        raise ValueError(
            f"all-reduce of [{m}, {h}] over {n} ranks needs n >= 2, h / n a "
            f"multiple of {info.num_lanes} lanes, m >= "
            f"{info.get_sublane_tiling(BF16)} and m a multiple of "
            f"{info.num_sublanes} rows"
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
        w_norm = "bf16"
    elif n % 2:
        raise ValueError(f"the chip-pair reduce-scatter needs an even n, not {n}")
    else:
        rs_pair_rows = tile_rows if rs_pair_rows <= tile_rows else m
    use_fast_pairs = bool(fast_pairs) and rs_pair_rows > 0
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
    use_flat_opt = bool(flat_opt)
    use_hop_xor = (
        int(hop_xor)
        if ((use_fast_pairs or use_flat_opt) and n == 8 and hop_xor in (1, 2, 3))
        else 0
    )
    req_pieces = int(fp_pieces)
    use_fp_pieces = (
        req_pieces
        if (use_fast_pairs and req_pieces in (2, 3) and lane_groups % req_pieces == 0)
        else 1
    )
    use_s1_pieces = bool(s1_pieces) and use_fp_pieces > 1
    sf = (small_fold or "").strip().lower()
    if sf not in ("", "flat", "fp"):
        raise ValueError(f"small_fold must be '', 'flat', or 'fp', got {small_fold!r}")
    return AllReduceSpec(
        n,
        m,
        h,
        tile_rows,
        info.num_lanes,
        pair_rows,
        piece_rows,
        rs_pair_rows,
        w_norm,
        use_fast_pairs,
        bool(fp_opt) and use_fast_pairs,
        use_hop_xor,
        sf,
        use_fp_pieces,
        use_flat_opt,
        use_s1_pieces,
    )


def kernel_name(spec: AllReduceSpec) -> str:
    name = f"moe_tp_decode_all_reduce-m_{spec.m}-h_{spec.h}-n_{spec.n}"
    if spec.rs_pair_rows:
        tag = (
            f"-rspairs_{spec.rs_pair_rows}"
            if spec.wire == "bf16"
            else f"-rspairs_{spec.rs_pair_rows}_{spec.wire}"
        )
        if spec.fast_pairs:
            tag += "_fp"
            if spec.fp_opt:
                tag += "o"
            if spec.hop_xor:
                tag += f"h{spec.hop_xor}"
            if spec.fp_pieces > 1:
                tag += f"p{spec.fp_pieces}"
                if spec.s1_pieces:
                    tag += "s"
        name += tag
    elif spec.flat_opt:
        name += f"-fo{spec.hop_xor}" if spec.hop_xor else "-fo"
    if spec.small_fold:
        name += f"-sf_{spec.small_fold}"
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


def detect_2x2_diag_xor(places) -> int:
    """Return the diagonal chip-index XOR (1, 2, or 3) for an 8-rank 2x2
    4-chip chip-paired mesh so ICI sends prioritize the 2-hop diagonal peer
    and waits prioritize 1-hop neighbors. Returns 0 for any other topology."""
    if not places or len(places) != 8:
        return 0
    try:
        check_chip_pairs(places)
    except ValueError:
        return 0
    chip_coords = [tuple(int(v) for v in places[2 * c][0]) for c in range(4)]
    ndim = len(chip_coords[0])
    if ndim < 2 or any(len(cc) != ndim for cc in chip_coords):
        return 0

    def dist(a, b):
        return sum(abs(x - y) for x, y in zip(a, b))

    for d_diag in (3, 2, 1):
        others = tuple(d for d in (1, 2, 3) if d != d_diag)
        if all(
            dist(chip_coords[c], chip_coords[c ^ d_diag]) == 2
            and all(dist(chip_coords[c], chip_coords[c ^ d]) == 1 for d in others)
            for c in range(4)
        ):
            return d_diag
    return 0


def _small_fold_uses_fp(spec: AllReduceSpec) -> bool:
    return (
        spec.small_fold == "fp"
        and spec.fast_pairs
        and spec.rs_pairs(spec.tile_rows)
        and spec.wire == "bf16"
    )


def _needs_flat_recv(spec: AllReduceSpec) -> bool:
    """Whether any row path still uses the 1-stage `recv` scratch."""
    return (
        not spec.rs_pair_rows
        or spec.fold
        or (spec.tile_rows < spec.m and spec.rs_pair_rows > spec.tile_rows)
        or (
            (spec.has_half_fold or spec.has_third_fold)
            and not _small_fold_uses_fp(spec)
        )
    )


def _flat_recv_shape(spec: AllReduceSpec) -> tuple[int, int, int]:
    if not spec.rs_pair_rows:
        return (spec.n, spec.m, spec.chunk)
    recv_w = spec.chunk if spec.rs_pair_rows > spec.tile_rows else spec.lanes
    if (spec.has_half_fold or spec.has_third_fold) and not _small_fold_uses_fp(spec):
        if spec.has_half_fold:
            recv_w = max(recv_w, spec.chunk // 2)
        elif spec.has_third_fold:
            recv_w = max(recv_w, spec.chunk // 3)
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
    """Whether any non-fold path still runs a piece-pipelined exchange."""
    if not spec.piece_rows:
        return False
    if not spec.fast_pairs:
        return True
    return spec.tile_rows < spec.m and spec.rs_pair_rows > spec.tile_rows


def scratch_shapes(spec: AllReduceSpec) -> list:
    """The epilogue's scratch, in the order `epilogue` takes it. rs_send,
    rs_recv, ag_send: n semaphores each (with pieces, rs_recv's first
    lane_groups count the pieces); ag_recv: n, or with pieces one per (owner,
    piece) for the chip-pair forwards, the first n per sender for the flat
    all-gather."""
    n, m, w = spec.n, spec.m, spec.chunk
    ag_recv = (
        n * spec.lane_groups
        if _needs_pieced_ag_recv(spec)
        else (spec.fp_pieces * n if spec.fp_pieces > 1 else n)
    )
    rs_recv = max(n, spec.fp_pieces * max(1, n // 2 - 1)) if spec.fp_pieces > 1 else n
    recv = [pltpu.VMEM(_flat_recv_shape(spec), BF16)] if _needs_flat_recv(spec) else []
    fold = (
        [pltpu.VMEM((spec.tile_rows, spec.h // spec.lane_groups), BF16)]
        if spec.fold
        else []
    )
    rs_pair: list = []
    if spec.rs_pair_rows:
        chips = n // 2
        cs_dtype, hdr_rows, m_pad = _wire_rows(spec.wire, m)
        cs_slots = chips - 1 if spec.fast_pairs and chips > 1 else chips
        cs_shape = (cs_slots, hdr_rows + m_pad, w)
        mate_recv_cnt = (
            chips + max(1, chips - 1)
            if (spec.s1_pieces and spec.fp_pieces > 1)
            else chips
        )
        rs_pair = [
            pltpu.VMEM((chips, m, w), BF16),
            pltpu.VMEM(cs_shape, cs_dtype),
            pltpu.VMEM(cs_shape, cs_dtype),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((mate_recv_cnt,)),
        ]
    return [
        *recv,
        pltpu.VMEM((m, w), BF16),
        *fold,
        *rs_pair,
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
    if _needs_flat_recv(spec):
        total += t(_flat_recv_shape(spec), BF16)
    if spec.rs_pair_rows:
        chips = n // 2
        cs_dtype, hdr_rows, m_pad = _wire_rows(spec.wire, m)
        cs_slots = chips - 1 if spec.fast_pairs and chips > 1 else chips
        cs_shape = (cs_slots, hdr_rows + m_pad, w)
        total += t((chips, m, w), BF16) + 2 * t(cs_shape, cs_dtype)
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


def _rslice(rows: int, ref_rows: int):
    """Row slice `[0, rows)` of a ref whose row axis has length `ref_rows`:
    uses `slice(None)` when `rows == ref_rows` so sublane-aligned `m` (e.g.
    `m = 24`) avoids sublane-tile checks on whole-axis BF16 views."""
    return slice(None) if rows == ref_rows else pl.ds(0, rows)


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
    r_recv = _rslice(rows, s["recv"].shape[1])
    r_red = _rslice(rows, s["red"].shape[0])

    def slot(q):
        return s["recv"].at[q, r_recv, pl.ds(0, cw)]

    def chunk(t):
        return _cols(buf, t, cw)

    red = s["red"].at[r_red, pl.ds(0, cw)]
    if spec.flat_opt:
        if n == 8 and spec.hop_xor in (1, 2, 3):
            d_diag = spec.hop_xor
            dx, dy = tuple(d for d in (1, 2, 3) if d != d_diag)
            masks = (
                2 * d_diag ^ 1,
                2 * d_diag,
                2 * dx ^ 1,
                2 * dx,
                2 * dy ^ 1,
                2 * dy,
                1,
            )
            send_peers = [lax.bitwise_xor(me, mk) for mk in masks]
            recv_peers = [lax.bitwise_xor(me, mk) for mk in reversed(masks)]
        else:
            send_peers = [lax.rem(me + step, n) for step in range(1, n)]
            recv_peers = [lax.rem(me + (n - step), n) for step in range(1, n)]
        rs = []
        for idx, t in enumerate(send_peers, 1):
            copy = pltpu.make_async_remote_copy(
                chunk(t),
                slot(me),
                s["rs_send"].at[idx],
                s["rs_recv"].at[me],
                device_id=(t,),
                device_id_type=_MESH,
            )
            copy.start()
            rs.append(copy)
        acc = chunk(me)[...].astype(F32)
        for t in recv_peers:
            sv = slot(t)
            pltpu.make_async_copy(sv, sv, s["rs_recv"].at[t]).wait_recv()
            acc = acc + sv[...].astype(F32)
        red_val = acc.astype(red.dtype)
        me_chunk = chunk(me)
        me_chunk[...] = red_val
        ag = []
        for idx, t in enumerate(send_peers, 1):
            copy = pltpu.make_async_remote_copy(
                me_chunk,
                chunk(me),
                s["ag_send"].at[idx],
                s["ag_recv"].at[me],
                device_id=(t,),
                device_id_type=_MESH,
            )
            copy.start()
            ag.append(copy)
        for t in recv_peers:
            cv = chunk(t)
            pltpu.make_async_copy(cv, cv, s["ag_recv"].at[t]).wait_recv()
        for copy in (*rs, *ag):
            copy.wait_send()
        return
    own = pltpu.make_async_copy(chunk(me), slot(me), s["loc"].at[0])
    own.start()
    rs = _send_all(spec, me, chunk, slot, s["rs_send"], s["rs_recv"])
    own.wait()
    _recv_all(spec, me, slot, s["rs_recv"])
    red[...] = _sum_slots(lambda q: s["recv"][q, r_recv, pl.ds(0, cw)], n).astype(
        red.dtype
    )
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
    r_recv = _rslice(rows, s["recv"].shape[1])
    r_red = _rslice(rows, s["red"].shape[0])

    def slot(q):
        return s["recv"].at[q, r_recv, pl.ds(0, cw)]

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

    red = s["red"].at[r_red, pl.ds(0, cw)]
    own = pltpu.make_async_copy(chunk(me), slot(me), s["loc"].at[0])
    own.start()
    rs = _send_all(spec, me, chunk, slot, s["rs_send"], s["rs_recv"])
    own.wait()
    _recv_all(spec, me, slot, s["rs_recv"])
    red[...] = _sum_slots(lambda q: s["recv"][q, r_recv, pl.ds(0, cw)], n).astype(
        red.dtype
    )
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
    r_recv = _rslice(rows, s["recv"].shape[1])
    r_red = _rslice(rows, s["red"].shape[0])

    def slot(q):
        return s["recv"].at[q, r_recv, pl.ds(0, cw)]

    def slot_piece(q, c):
        return s["recv"].at[q, r_recv, pl.ds(c * lw, lw)]

    def chunk(t):
        return _cols(buf, t, cw)

    def chunk_piece(t, c):
        return buf.at[:, pl.ds(pl.multiple_of(t * cw + c * lw, lw), lw)]

    def red_piece(c):
        return s["red"].at[r_red, pl.ds(c * lw, lw)]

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
    r_recv = _rslice(rows, s["recv"].shape[1])
    for step in range(1, spec.n):
        t = lax.rem(me + (spec.n - step), spec.n)
        view = slot_piece(t, c)
        pltpu.make_async_copy(view, view, s["rs_recv"].at[c]).wait_recv()
    red = red_piece(c)
    red[...] = _sum_slots(
        lambda q: s["recv"][q, r_recv, pl.ds(c * lw, lw)], spec.n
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


def _encode_chip_sum_piece(spec, rows, c0, pw, own_piece, mate_chunk, cs_slot):
    """Column-slice `[c0, c0 + pw)` version of `_encode_chip_sum` (bit-exact).
    `own_piece` is already sliced to `[rows, pw]` to avoid nested dynamic views."""
    csl = pl.ds(c0, pw)
    pair_f32 = own_piece[...].astype(F32) + mate_chunk[:, csl].astype(F32)
    if spec.wire == "bf16":
        cs_slot[_rslice(rows, cs_slot.shape[0]), csl] = pair_f32.astype(BF16)
        return
    cs_dtype, hdr_rows, m_pad = _wire_rows(spec.wire, rows)
    q_max = F32(32767.0 if spec.wire == "int16" else 127.0)
    amax = jnp.max(jnp.abs(pair_f32), axis=0, keepdims=True)
    s_c = jnp.where(amax == 0, F32(1.0), amax * (F32(1.0) / q_max))
    q_c = jnp.clip(jnp.rint(pair_f32 * (F32(1.0) / s_c)), -q_max, q_max).astype(
        cs_dtype
    )
    if m_pad > rows:
        q_c = jnp.pad(q_c, ((0, m_pad - rows), (0, 0)))
    cs_slot[pl.ds(0, hdr_rows), csl] = pltpu.bitcast(
        jnp.broadcast_to(s_c, (8, pw)), cs_dtype
    )
    cs_slot[pl.ds(hdr_rows, m_pad), csl] = q_c


def _encode_chip_sum(spec, rows, cw, own_chunk, mate_chunk, cs_slot):
    """Stage-1 chip-pair sum of `own_chunk` and `mate_chunk` ([rows, cw] bf16)
    in f32, stored in `cs_slot` as bf16 or per-column scaled int16 / int8."""
    pair_f32 = own_chunk[...].astype(F32) + mate_chunk[...].astype(F32)
    if spec.wire == "bf16":
        cs_slot[_rslice(rows, cs_slot.shape[0]), pl.ds(0, cw)] = pair_f32.astype(BF16)
        return
    cs_dtype, hdr_rows, m_pad = _wire_rows(spec.wire, rows)
    q_max = F32(32767.0 if spec.wire == "int16" else 127.0)
    amax = jnp.max(jnp.abs(pair_f32), axis=0, keepdims=True)
    s_c = jnp.where(amax == 0, F32(1.0), amax * (F32(1.0) / q_max))
    q_c = jnp.clip(jnp.rint(pair_f32 * (F32(1.0) / s_c)), -q_max, q_max).astype(
        cs_dtype
    )
    if m_pad > rows:
        q_c = jnp.pad(q_c, ((0, m_pad - rows), (0, 0)))
    cs_slot[pl.ds(0, hdr_rows), pl.ds(0, cw)] = pltpu.bitcast(
        jnp.broadcast_to(s_c, (8, cw)), cs_dtype
    )
    cs_slot[pl.ds(hdr_rows, m_pad), pl.ds(0, cw)] = q_c


def _dequant_chip_slice(spec, c_idx, rows, col_start, col_width, slices_ref):
    """Dequantize (or upcast bf16) one chip slice `c_idx` to f32."""
    if spec.wire == "bf16":
        return slices_ref[
            c_idx, _rslice(rows, slices_ref.shape[1]), pl.ds(col_start, col_width)
        ].astype(F32)
    _, hdr_rows, m_pad = _wire_rows(spec.wire, rows)
    hdr = slices_ref[c_idx, pl.ds(0, hdr_rows), pl.ds(col_start, col_width)]
    s_c = pltpu.bitcast(hdr, F32)[0:1, :]
    q_f32 = slices_ref[
        c_idx, pl.ds(hdr_rows, m_pad), pl.ds(col_start, col_width)
    ].astype(F32)
    if m_pad > rows:
        q_f32 = q_f32[:rows, :]
    return q_f32 * s_c


def _sum_chip_slices(spec, chips, rows, col_start, col_width, slices_ref):
    """Stage-2 f32 sum across `chips` slots in chip order (0 .. chips - 1)."""
    if spec.wire == "bf16":
        r_sl = _rslice(rows, slices_ref.shape[1])
        return _sum_slots(
            lambda c_idx: slices_ref[c_idx, r_sl, pl.ds(col_start, col_width)],
            chips,
        )
    acc = _dequant_chip_slice(spec, 0, rows, col_start, col_width, slices_ref)
    for c_idx in range(1, chips):
        acc = acc + _dequant_chip_slice(
            spec, c_idx, rows, col_start, col_width, slices_ref
        )
    return acc


def _start_mate_exchange(spec, me, buf, rows, cw, s):
    """Issue Stage-1 intra-chip mate copies in remote-chip-first order and
    encode the remote `chip_sums` slots as they land; returns `mate_sends`."""
    chips = spec.n // 2
    parity = lax.rem(me, 2)
    chip = lax.div(me, 2)
    mate = lax.bitwise_xor(me, 1)
    r_mate = _rslice(rows, s["mates"].shape[1])
    mate_sends = []
    for step in range(1, chips + 1):
        i = lax.rem(chip + step, chips)
        opp_col = 2 * i + (1 - parity)
        dst = s["mates"].at[i, r_mate, pl.ds(0, cw)]
        copy = pltpu.make_async_remote_copy(
            _cols(buf, opp_col, cw),
            dst,
            s["mate_send"].at[0],
            s["mate_recv"].at[i],
            device_id=(mate,),
            device_id_type=_MESH,
        )
        copy.start()
        mate_sends.append(copy)
    for step in range(1, chips):
        i = lax.rem(chip + step, chips)
        mv = s["mates"].at[i, r_mate, pl.ds(0, cw)]
        pltpu.make_async_copy(mv, mv, s["mate_recv"].at[i]).wait_recv()
        _encode_chip_sum(
            spec, rows, cw, _cols(buf, 2 * i + parity, cw), mv, s["chip_sums"].at[i]
        )
    return mate_sends


def _finish_own_chip_sum(spec, me, buf, rows, cw, cs_total_rows, s):
    """Wait and encode my own chip's Stage-1 sum and copy it into `slices[chip]`."""
    parity = lax.rem(me, 2)
    chip = lax.div(me, 2)
    r_mate = _rslice(rows, s["mates"].shape[1])
    r_cs = _rslice(cs_total_rows, s["chip_sums"].shape[1])
    mv = s["mates"].at[chip, r_mate, pl.ds(0, cw)]
    pltpu.make_async_copy(mv, mv, s["mate_recv"].at[chip]).wait_recv()
    _encode_chip_sum(
        spec, rows, cw, _cols(buf, 2 * chip + parity, cw), mv, s["chip_sums"].at[chip]
    )
    own_rs = pltpu.make_async_copy(
        s["chip_sums"].at[chip, r_cs, pl.ds(0, cw)],
        s["slices"].at[chip, r_cs, pl.ds(0, cw)],
        s["loc"].at[0],
    )
    own_rs.start()
    own_rs.wait()


def _exchange_rs_pairs(spec, me, buf, rows, cols, s):
    """2-stage chip-paired reduce-scatter (intra-chip mate exchange + inter-chip
    same-parity ring over `spec.wire`) followed by chip-paired or flat all-gather."""
    n, cw = spec.n, cols // spec.n
    chips = n // 2
    parity = lax.rem(me, 2)
    chip = lax.div(me, 2)
    mate = lax.bitwise_xor(me, 1)
    _, hdr_rows, m_pad = _wire_rows(spec.wire, rows)
    cs_total_rows = hdr_rows + m_pad
    r_cs = _rslice(cs_total_rows, s["chip_sums"].shape[1])
    r_red = _rslice(rows, s["red"].shape[0])

    def chunk(t):
        return _cols(buf, t, cw)

    mate_sends = _start_mate_exchange(spec, me, buf, rows, cw, s)
    rs = []
    for step in range(1, chips):
        to = lax.rem(chip + step, chips)
        copy = pltpu.make_async_remote_copy(
            s["chip_sums"].at[to, r_cs, pl.ds(0, cw)],
            s["slices"].at[chip, r_cs, pl.ds(0, cw)],
            s["rs_send"].at[step],
            s["rs_recv"].at[chip],
            device_id=(2 * to + parity,),
            device_id_type=_MESH,
        )
        copy.start()
        rs.append(copy)
    _finish_own_chip_sum(spec, me, buf, rows, cw, cs_total_rows, s)
    for step in range(1, chips):
        fc = lax.rem(chip + (chips - step), chips)
        sv = s["slices"].at[fc, r_cs, pl.ds(0, cw)]
        pltpu.make_async_copy(sv, sv, s["rs_recv"].at[fc]).wait_recv()

    red = s["red"].at[r_red, pl.ds(0, cw)]
    red[...] = _sum_chip_slices(spec, chips, rows, 0, cw, s["slices"]).astype(red.dtype)

    own_ag = pltpu.make_async_copy(red, chunk(me), s["loc"].at[1])
    own_ag.start()
    if spec.pairs(rows):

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

        ag = [put(red, lax.rem(me + 2 * k, n), me, k) for k in range(1, chips)]
        ag.append(put(red, mate, me, chips))
        own_ag.wait()
        for k in range(1, chips):
            q = lax.rem(me + (n - 2 * k), n)
            land(q)
            ag.append(put(chunk(q), mate, q, chips + k))
        for k in range(chips):
            land(lax.rem(mate + (n - 2 * k), n))
    else:
        ag = _send_all(spec, me, lambda t: red, chunk, s["ag_send"], s["ag_recv"])
        own_ag.wait()
        _recv_all(spec, me, chunk, s["ag_recv"])
    for copy in (*mate_sends, *rs, *ag):
        copy.wait_send()


def _exchange_rs_pairs_pieces(spec, me, buf, rows, cols, s):
    """`_exchange_rs_pairs` pipelined by lane-group piece across Stage-2 RS and
    all-gather: 2 Stage-2 RS pieces stay in flight across the `chips - 1`
    same-parity peers while my own chip sum finishes on-chip, and each piece's
    all-gather starts as soon as that piece lands and is dequantized/summed."""
    n, cw, lw = spec.n, cols // spec.n, spec.lanes
    chips = n // 2
    pieces = cw // lw
    parity = lax.rem(me, 2)
    chip = lax.div(me, 2)
    mate = lax.bitwise_xor(me, 1)
    _, hdr_rows, m_pad = _wire_rows(spec.wire, rows)
    cs_total_rows = hdr_rows + m_pad
    r_cs = _rslice(cs_total_rows, s["chip_sums"].shape[1])
    r_red = _rslice(rows, s["red"].shape[0])
    ag_by_pairs = spec.pairs(rows)

    def chunk(t):
        return _cols(buf, t, cw)

    def chunk_piece(t, c):
        return buf.at[:, pl.ds(pl.multiple_of(t * cw + c * lw, lw), lw)]

    def red_piece(c):
        return s["red"].at[r_red, pl.ds(c * lw, lw)]

    def rs_pair_piece(c):
        sends = []
        for step in range(1, chips):
            to = lax.rem(chip + step, chips)
            copy = pltpu.make_async_remote_copy(
                s["chip_sums"].at[to, r_cs, pl.ds(c * lw, lw)],
                s["slices"].at[chip, r_cs, pl.ds(c * lw, lw)],
                s["rs_send"].at[c],
                s["rs_recv"].at[c],
                device_id=(2 * to + parity,),
                device_id_type=_MESH,
            )
            copy.start()
            sends.append(copy)
        return sends

    def put_pair(src, t, owner, c, k):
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

    def land_pair(q, c):
        view = chunk_piece(q, c)
        pltpu.make_async_copy(view, view, s["ag_recv"].at[q * pieces + c]).wait_recv()

    ag, own_ag = [], []

    def gather(c, rp):
        local = pltpu.make_async_copy(rp, chunk_piece(me, c), s["loc"].at[1])
        local.start()
        own_ag.append(local)
        if ag_by_pairs:
            ag.extend(
                put_pair(rp, lax.rem(me + 2 * k, n), me, c, k) for k in range(1, chips)
            )
            ag.append(put_pair(rp, mate, me, c, chips))
        else:
            for step in range(1, n):
                t = lax.rem(me + step, n)
                copy = pltpu.make_async_remote_copy(
                    rp,
                    chunk_piece(me, c),
                    s["ag_send"].at[step],
                    s["ag_recv"].at[me],
                    device_id=(t,),
                    device_id_type=_MESH,
                )
                copy.start()
                ag.append(copy)

    mate_sends = _start_mate_exchange(spec, me, buf, rows, cw, s)
    rs = [rs_pair_piece(c) for c in range(min(2, pieces))]
    _finish_own_chip_sum(spec, me, buf, rows, cw, cs_total_rows, s)
    for c in range(pieces):
        if c + 2 < pieces:
            for copy in rs[c]:
                copy.wait_send()
            rs.append(rs_pair_piece(c + 2))
        for step in range(1, chips):
            fc = lax.rem(chip + (chips - step), chips)
            sv = s["slices"].at[fc, r_cs, pl.ds(c * lw, lw)]
            pltpu.make_async_copy(sv, sv, s["rs_recv"].at[c]).wait_recv()
        rp = red_piece(c)
        rp[...] = _sum_chip_slices(spec, chips, rows, c * lw, lw, s["slices"]).astype(
            rp.dtype
        )
        gather(c, rp)

    if ag_by_pairs:
        for c in range(pieces):
            for k in range(1, chips):
                q = lax.rem(me + (n - 2 * k), n)
                land_pair(q, c)
                ag.append(put_pair(chunk_piece(q, c), mate, q, c, chips + k))
        for local in own_ag:
            local.wait()
        for c in range(pieces):
            for k in range(chips):
                land_pair(lax.rem(mate + (n - 2 * k), n), c)
    else:
        for local in own_ag:
            local.wait()
        _recv_all(spec, me, chunk, s["ag_recv"])

    rem_rs = [copy for c in range(max(0, pieces - 2), pieces) for copy in rs[c]]
    for copy in (*mate_sends, *rem_rs, *ag):
        copy.wait_send()


def _fold_k_inplace(spec, k, nv, partial, out_ref):
    """Fold rows [0, r_f) of `partial` (or `out_ref` when partial is None) by
    factor `k` (2 or 3) into `out_ref[0:tr, 0:h // k]` in place, zero VMEM."""
    tr, h = spec.tile_rows, spec.h
    r_f, h_f = tr // k, h // k
    step = 1024 if h_f % 1024 == 0 else (512 if h_f % 512 == 0 else h_f)
    for c0 in range(0, h_f, step):
        width = min(step, h_f - c0)
        row = lax.broadcasted_iota(jnp.int32, (tr, width), 0)
        q = jnp.zeros((tr, width), F32)
        for j in range(k):
            col0 = j * h_f + c0
            if partial is None:
                blk = out_ref[pl.ds(0, tr), pl.ds(col0, width)].astype(F32)
            else:
                blk = partial[:tr, col0 : col0 + width].astype(BF16).astype(F32)
            blk = jnp.where(row < nv, blk, 0.0)
            if j:
                blk = pltpu.roll(blk, j * r_f, 0)
            q = jnp.where((row >= j * r_f) & (row < (j + 1) * r_f), blk, q)
        out_ref[pl.ds(0, tr), pl.ds(c0, width)] = q.astype(out_ref.dtype)


def _unfold_k_inplace(spec, k, nv, out_ref):
    """Inverse of `_fold_k_inplace` on `out_ref[0:tr, 0:h // k]` -> `out_ref`."""
    tr, h, m = spec.tile_rows, spec.h, spec.m
    r_f, h_f = tr // k, h // k
    step = 1024 if h_f % 1024 == 0 else (512 if h_f % 512 == 0 else h_f)
    for c0 in range(0, h_f, step):
        width = min(step, h_f - c0)
        q32 = out_ref[pl.ds(0, tr), pl.ds(c0, width)].astype(F32)
        row = lax.broadcasted_iota(jnp.int32, (tr, width), 0)
        for j in range(k - 1, -1, -1):
            blk = q32 if j == 0 else pltpu.roll(q32, tr - j * r_f, 0)
            out_ref[pl.ds(0, tr), pl.ds(j * h_f + c0, width)] = jnp.where(
                row < nv, blk, 0.0
            ).astype(out_ref.dtype)
    if m > tr:
        out_ref[pl.ds(tr, m - tr), :] = jnp.zeros((m - tr, h), out_ref.dtype)


def _exchange_fast_pairs(
    spec, me, buf, rows, cols, s, stage_chunk=None, stage_piece=None
):
    """Pipelined whole-chunk chip-paired RS + chip-paired AG:
    1. Start Stage-1 intra-chip mate copies in remote-chip-first order (own
       chip last); when `stage_chunk` is given, stage each chunk right before
       its first send/read so combine overlaps mate and inter-chip DMAs.
    2. As each remote mate chunk lands, immediately encode its chip sum and
       launch the Stage-2 inter-chip RS copy into the target rank's `slices`.
    3. Keep own-chip pair sum in f32 (no local quant/DMA/dequant), drain
       Stage-1 mate sends, wait on Stage-2 `rs_recv`, sum the `chips - 1`
       remote slices, write own chunk directly in VMEM.
    4. Run chip-paired AG with eager mate forwarding."""
    n, cw = spec.n, cols // spec.n
    chips = n // 2
    parity = lax.rem(me, 2)
    chip = lax.div(me, 2)
    mate = lax.bitwise_xor(me, 1)
    _, hdr_rows, m_pad = _wire_rows(spec.wire, rows)
    cs_total_rows = hdr_rows + m_pad
    r_mate = _rslice(rows, s["mates"].shape[1])
    r_cs = _rslice(cs_total_rows, s["chip_sums"].shape[1])
    r_red = _rslice(rows, s["red"].shape[0])
    use_hop = bool(spec.hop_xor) and chips == 4
    n_pieces = (
        spec.fp_pieces
        if (
            spec.fp_pieces > 1
            and cols == spec.h
            and (cw % (spec.fp_pieces * spec.lanes) == 0)
        )
        else 1
    )
    use_opt = bool(spec.fp_opt) or use_hop or n_pieces > 1

    if use_hop:
        d_diag = spec.hop_xor
        one_hops = tuple(d for d in (1, 2, 3) if d != d_diag)
        send_ds = (d_diag, *one_hops)
        # remote peer chips in send order (2-hop diagonal first)
        remote_send_chips = [lax.bitwise_xor(chip, d) for d in send_ds]
        # remote peer ranks in AG wait/forward order (1-hop first)
        remote_recv_same = [
            2 * lax.bitwise_xor(chip, d) + parity for d in (*one_hops, d_diag)
        ]
        remote_recv_opp = [
            2 * lax.bitwise_xor(chip, d) + (1 - parity) for d in (*one_hops, d_diag)
        ]
    else:
        remote_send_chips = [lax.rem(chip + step, chips) for step in range(1, chips)]
        remote_recv_same = [lax.rem(me + (n - 2 * k), n) for k in range(1, chips)]
        remote_recv_opp = [lax.rem(mate + (n - 2 * k), n) for k in range(1, chips)]

    def chunk(t):
        return _cols(buf, t, cw)

    if n_pieces > 1 and spec.s1_pieces:
        pw = cw // n_pieces
        rest_w = cw - pw
        rem_chips = max(1, chips - 1)

        def chunk_p(t, pi):
            return buf.at[:, pl.ds(pl.multiple_of(t * cw + pi * pw, pw), pw)]

        def stage_col_piece(col_idx, c_off: int, c_w: int):
            if stage_piece is not None:
                stage_piece(col_idx, c_off, c_w)
            elif stage_chunk is not None and c_off == 0:
                stage_chunk(col_idx)

        def put_ag_p(src, t, owner, pi):
            copy = pltpu.make_async_remote_copy(
                src,
                chunk_p(owner, pi),
                s["ag_send"].at[0],
                s["ag_recv"].at[owner * n_pieces + pi],
                device_id=(t,),
                device_id_type=_MESH,
            )
            copy.start()
            return copy

        def land_ag_p(q, pi):
            v = chunk_p(q, pi)
            pltpu.make_async_copy(v, v, s["ag_recv"].at[q * n_pieces + pi]).wait_recv()

        # 1a. Stage & launch Piece-0 [0, pw) Stage-1 mate copies for remote chips
        #     first (2-hop diagonal first) so Stage-2 inter-chip RS hits ICI ASAP.
        mate_sends = []
        for slot_idx, to in enumerate(remote_send_chips):
            opp_col = 2 * to + (1 - parity)
            stage_col_piece(opp_col, 0, pw)
            src0 = buf.at[:, pl.ds(pl.multiple_of(opp_col * cw, pw), pw)]
            dst0 = s["mates"].at[slot_idx, r_mate, pl.ds(0, pw)]
            c0_copy = pltpu.make_async_remote_copy(
                src0,
                dst0,
                s["mate_send"].at[0],
                s["mate_recv"].at[slot_idx],
                device_id=(mate,),
                device_id_type=_MESH,
            )
            c0_copy.start()
            mate_sends.append(c0_copy)

        # 1b. Overlap my_col Piece-0 staging with intra-chip mate DMA, then
        #     immediately encode & launch Piece-0 inter-chip RS!
        rs_sends = []
        for slot_idx, to in enumerate(remote_send_chips):
            my_col = 2 * to + parity
            stage_col_piece(my_col, 0, pw)
            mv0 = s["mates"].at[slot_idx, r_mate, pl.ds(0, pw)]
            pltpu.make_async_copy(mv0, mv0, s["mate_recv"].at[slot_idx]).wait_recv()
            mv_full = s["mates"].at[slot_idx, r_mate, pl.ds(0, cw)]
            cs = s["chip_sums"].at[slot_idx]
            _encode_chip_sum_piece(spec, rows, 0, pw, chunk_p(my_col, 0), mv_full, cs)
            rsem0 = s["rs_recv"].at[slot_idx] if use_hop else s["rs_recv"].at[0]
            rs0 = pltpu.make_async_remote_copy(
                cs.at[r_cs, pl.ds(0, pw)],
                s["slices"].at[slot_idx, r_cs, pl.ds(0, pw)],
                s["rs_send"].at[0],
                rsem0,
                device_id=(2 * to + parity,),
                device_id_type=_MESH,
            )
            rs0.start()
            rs_sends.append(rs0)

        # 2a. While Piece-0 inter-chip RS flies across 2x2 ICI, stage & send
        #     the remaining [pw, cw) mate columns + own_mate chunk.
        for slot_idx, to in enumerate(remote_send_chips):
            opp_col = 2 * to + (1 - parity)
            stage_col_piece(opp_col, pw, rest_w)
            src_r = buf.at[:, pl.ds(pl.multiple_of(opp_col * cw + pw, pw), rest_w)]
            dst_r = s["mates"].at[slot_idx, r_mate, pl.ds(pw, rest_w)]
            cr_copy = pltpu.make_async_remote_copy(
                src_r,
                dst_r,
                s["mate_send"].at[0],
                s["mate_recv"].at[chips + slot_idx],
                device_id=(mate,),
                device_id_type=_MESH,
            )
            cr_copy.start()
            mate_sends.append(cr_copy)
        stage_col_piece(mate, 0, cw)
        own_mate_dst = s["mates"].at[chips - 1, r_mate, pl.ds(0, cw)]
        own_mate_copy = pltpu.make_async_remote_copy(
            chunk(mate),
            own_mate_dst,
            s["mate_send"].at[0],
            s["mate_recv"].at[chips - 1],
            device_id=(mate,),
            device_id_type=_MESH,
        )
        own_mate_copy.start()
        mate_sends.append(own_mate_copy)

        # 2b. Stage my_col [pw, cw), wait mate Rest once per remote chip, and
        #     encode + launch Pieces 1..P-1 inter-chip RS.
        for pi in range(1, n_pieces):
            c0 = pi * pw
            for slot_idx, to in enumerate(remote_send_chips):
                my_col = 2 * to + parity
                if pi == 1:
                    stage_col_piece(my_col, pw, rest_w)
                    mvr = s["mates"].at[slot_idx, r_mate, pl.ds(pw, rest_w)]
                    pltpu.make_async_copy(
                        mvr, mvr, s["mate_recv"].at[chips + slot_idx]
                    ).wait_recv()
                mv_full = s["mates"].at[slot_idx, r_mate, pl.ds(0, cw)]
                cs = s["chip_sums"].at[slot_idx]
                _encode_chip_sum_piece(
                    spec, rows, c0, pw, chunk_p(my_col, pi), mv_full, cs
                )
                rsem = (
                    s["rs_recv"].at[pi * rem_chips + slot_idx]
                    if use_hop
                    else s["rs_recv"].at[pi]
                )
                rsp = pltpu.make_async_remote_copy(
                    cs.at[r_cs, pl.ds(c0, pw)],
                    s["slices"].at[slot_idx, r_cs, pl.ds(c0, pw)],
                    s["rs_send"].at[0],
                    rsem,
                    device_id=(2 * to + parity,),
                    device_id_type=_MESH,
                )
                rsp.start()
                rs_sends.append(rsp)

        # 3. Stream own-chip sum -> RS recv -> AG send piece-by-piece.
        stage_col_piece(me, 0, cw)
        mv_own = s["mates"].at[chips - 1, r_mate, pl.ds(0, cw)]
        pltpu.make_async_copy(mv_own, mv_own, s["mate_recv"].at[chips - 1]).wait_recv()

        ag = []
        for pi in range(n_pieces):
            c0 = pi * pw
            a = chunk_p(me, pi)[...].astype(F32) + mv_own[:, pl.ds(c0, pw)].astype(F32)
            if spec.wire == "bf16":
                a = a.astype(BF16).astype(F32)
            if chips > 1:
                if use_hop:
                    for slot_idx in (1, 2, 0):
                        sv = s["slices"].at[slot_idx, r_cs, pl.ds(c0, pw)]
                        pltpu.make_async_copy(
                            sv, sv, s["rs_recv"].at[pi * rem_chips + slot_idx]
                        ).wait_recv()
                        a = a + _dequant_chip_slice(
                            spec, slot_idx, rows, c0, pw, s["slices"]
                        )
                else:
                    for slot_idx in range(chips - 1):
                        sv = s["slices"].at[slot_idx, r_cs, pl.ds(c0, pw)]
                        pltpu.make_async_copy(sv, sv, s["rs_recv"].at[pi]).wait_recv()
                    a = a + _sum_chip_slices(spec, chips - 1, rows, c0, pw, s["slices"])
            me_p = chunk_p(me, pi)
            me_p[...] = a.astype(BF16)
            for to in remote_send_chips:
                ag.append(put_ag_p(me_p, 2 * to + parity, me, pi))
            ag.append(put_ag_p(me_p, mate, me, pi))

        for pi in range(n_pieces):
            for q in remote_recv_same:
                land_ag_p(q, pi)
                ag.append(put_ag_p(chunk_p(q, pi), mate, q, pi))
        for pi in range(n_pieces):
            land_ag_p(mate, pi)
            for q in remote_recv_opp:
                land_ag_p(q, pi)
        for copy in (*mate_sends, *rs_sends, *ag):
            copy.wait_send()
        return

    # 1. Stage-1 intra-chip mate sends (remote chips first, own chip last).
    mate_sends = []
    for slot_idx, to in enumerate(remote_send_chips):
        opp_col = 2 * to + (1 - parity)
        if stage_chunk is not None:
            stage_chunk(opp_col)
        dst = s["mates"].at[slot_idx, r_mate, pl.ds(0, cw)]
        copy = pltpu.make_async_remote_copy(
            chunk(opp_col),
            dst,
            s["mate_send"].at[0],
            s["mate_recv"].at[slot_idx],
            device_id=(mate,),
            device_id_type=_MESH,
        )
        copy.start()
        mate_sends.append(copy)
    if stage_chunk is not None:
        stage_chunk(mate)
    own_mate_dst = s["mates"].at[chips - 1, r_mate, pl.ds(0, cw)]
    own_mate_copy = pltpu.make_async_remote_copy(
        chunk(mate),
        own_mate_dst,
        s["mate_send"].at[0],
        s["mate_recv"].at[chips - 1],
        device_id=(mate,),
        device_id_type=_MESH,
    )
    own_mate_copy.start()
    mate_sends.append(own_mate_copy)

    if n_pieces > 1:
        pw = cw // n_pieces
        rem_chips = max(1, chips - 1)

        def chunk_p(t, pi):
            return buf.at[:, pl.ds(pl.multiple_of(t * cw + pi * pw, pw), pw)]

        def put_ag_p(src, t, owner, pi):
            copy = pltpu.make_async_remote_copy(
                src,
                chunk_p(owner, pi),
                s["ag_send"].at[0],
                s["ag_recv"].at[owner * n_pieces + pi],
                device_id=(t,),
                device_id_type=_MESH,
            )
            copy.start()
            return copy

        def land_ag_p(q, pi):
            v = chunk_p(q, pi)
            pltpu.make_async_copy(v, v, s["ag_recv"].at[q * n_pieces + pi]).wait_recv()

        # 2. Encode Piece-0 and launch Piece-0 RS immediately for all remote
        #    chips, then encode+launch Pieces 1..P-1 so Piece-0 hits ICI 3x sooner.
        rs_sends = []
        for slot_idx, to in enumerate(remote_send_chips):
            my_col = 2 * to + parity
            if stage_chunk is not None:
                stage_chunk(my_col)
            mv = s["mates"].at[slot_idx, r_mate, pl.ds(0, cw)]
            pltpu.make_async_copy(mv, mv, s["mate_recv"].at[slot_idx]).wait_recv()
            cs = s["chip_sums"].at[slot_idx]
            _encode_chip_sum_piece(spec, rows, 0, pw, chunk_p(my_col, 0), mv, cs)
            rsem0 = s["rs_recv"].at[slot_idx] if use_hop else s["rs_recv"].at[0]
            rs0 = pltpu.make_async_remote_copy(
                cs.at[r_cs, pl.ds(0, pw)],
                s["slices"].at[slot_idx, r_cs, pl.ds(0, pw)],
                s["rs_send"].at[0],
                rsem0,
                device_id=(2 * to + parity,),
                device_id_type=_MESH,
            )
            rs0.start()
            rs_sends.append(rs0)
        for pi in range(1, n_pieces):
            c0 = pi * pw
            for slot_idx, to in enumerate(remote_send_chips):
                my_col = 2 * to + parity
                mv = s["mates"].at[slot_idx, r_mate, pl.ds(0, cw)]
                cs = s["chip_sums"].at[slot_idx]
                _encode_chip_sum_piece(spec, rows, c0, pw, chunk_p(my_col, pi), mv, cs)
                rsem = (
                    s["rs_recv"].at[pi * rem_chips + slot_idx]
                    if use_hop
                    else s["rs_recv"].at[pi]
                )
                rsp = pltpu.make_async_remote_copy(
                    cs.at[r_cs, pl.ds(c0, pw)],
                    s["slices"].at[slot_idx, r_cs, pl.ds(c0, pw)],
                    s["rs_send"].at[0],
                    rsem,
                    device_id=(2 * to + parity,),
                    device_id_type=_MESH,
                )
                rsp.start()
                rs_sends.append(rsp)

        # 3. Stream own-chip sum -> RS recv -> AG send piece-by-piece so
        #    Piece-0 AG launches before Piece-1..P-1 sums run (lower VREGs too).
        if stage_chunk is not None:
            stage_chunk(me)
        mv_own = s["mates"].at[chips - 1, r_mate, pl.ds(0, cw)]
        pltpu.make_async_copy(mv_own, mv_own, s["mate_recv"].at[chips - 1]).wait_recv()

        ag = []
        for pi in range(n_pieces):
            c0 = pi * pw
            a = chunk_p(me, pi)[...].astype(F32) + mv_own[:, pl.ds(c0, pw)].astype(F32)
            if spec.wire == "bf16":
                a = a.astype(BF16).astype(F32)
            if chips > 1:
                if use_hop:
                    for slot_idx in (1, 2, 0):
                        sv = s["slices"].at[slot_idx, r_cs, pl.ds(c0, pw)]
                        pltpu.make_async_copy(
                            sv, sv, s["rs_recv"].at[pi * rem_chips + slot_idx]
                        ).wait_recv()
                        a = a + _dequant_chip_slice(
                            spec, slot_idx, rows, c0, pw, s["slices"]
                        )
                else:
                    for slot_idx in range(chips - 1):
                        sv = s["slices"].at[slot_idx, r_cs, pl.ds(c0, pw)]
                        pltpu.make_async_copy(sv, sv, s["rs_recv"].at[pi]).wait_recv()
                    a = a + _sum_chip_slices(spec, chips - 1, rows, c0, pw, s["slices"])
            me_p = chunk_p(me, pi)
            me_p[...] = a.astype(BF16)
            for to in remote_send_chips:
                ag.append(put_ag_p(me_p, 2 * to + parity, me, pi))
            ag.append(put_ag_p(me_p, mate, me, pi))

        for pi in range(n_pieces):
            for q in remote_recv_same:
                land_ag_p(q, pi)
                ag.append(put_ag_p(chunk_p(q, pi), mate, q, pi))
        for pi in range(n_pieces):
            land_ag_p(mate, pi)
            for q in remote_recv_opp:
                land_ag_p(q, pi)
        for copy in (*mate_sends, *rs_sends, *ag):
            copy.wait_send()
        return

    def put_ag(src, t, owner):
        copy = pltpu.make_async_remote_copy(
            src,
            chunk(owner),
            s["ag_send"].at[0],
            s["ag_recv"].at[owner],
            device_id=(t,),
            device_id_type=_MESH,
        )
        copy.start()
        return copy

    def land_ag(q):
        pltpu.make_async_copy(chunk(q), chunk(q), s["ag_recv"].at[q]).wait_recv()

    # 2. Pipeline mate recv -> encode -> immediate Stage-2 inter-chip RS send.
    rs_sends = []
    for slot_idx, to in enumerate(remote_send_chips):
        my_col = 2 * to + parity
        if stage_chunk is not None:
            stage_chunk(my_col)
        mv = s["mates"].at[slot_idx, r_mate, pl.ds(0, cw)]
        pltpu.make_async_copy(mv, mv, s["mate_recv"].at[slot_idx]).wait_recv()
        cs = s["chip_sums"].at[slot_idx]
        _encode_chip_sum(spec, rows, cw, chunk(my_col), mv, cs)
        rsem = s["rs_recv"].at[slot_idx] if use_hop else s["rs_recv"].at[0]
        rs_copy = pltpu.make_async_remote_copy(
            cs.at[r_cs, pl.ds(0, cw)],
            s["slices"].at[slot_idx, r_cs, pl.ds(0, cw)],
            s["rs_send"].at[0],
            rsem,
            device_id=(2 * to + parity,),
            device_id_type=_MESH,
        )
        rs_copy.start()
        rs_sends.append(rs_copy)

    # 3. Own chip pair sum stays in f32 while Stage-2 RS DMAs fly across ICI.
    if stage_chunk is not None:
        stage_chunk(me)
    mv_own = s["mates"].at[chips - 1, r_mate, pl.ds(0, cw)]
    pltpu.make_async_copy(mv_own, mv_own, s["mate_recv"].at[chips - 1]).wait_recv()
    acc = chunk(me)[...].astype(F32) + mv_own[...].astype(F32)
    if spec.wire == "bf16":
        acc = acc.astype(BF16).astype(F32)

    # 4. Drain Stage-1 mate sends before AG writes into buf (deferred when use_opt).
    if not use_opt:
        for copy in mate_sends:
            copy.wait_send()

    # 5. Wait for chips - 1 remote Stage-2 RS slices.
    if chips > 1:
        if use_hop:
            for slot_idx in (1, 2, 0):
                sv = s["slices"].at[slot_idx, r_cs, pl.ds(0, cw)]
                pltpu.make_async_copy(sv, sv, s["rs_recv"].at[slot_idx]).wait_recv()
                acc = acc + _dequant_chip_slice(
                    spec, slot_idx, rows, 0, cw, s["slices"]
                )
        elif cols == spec.h:
            all_slices = s["slices"].at[:, r_cs, pl.ds(0, cw)]
            pltpu.make_async_copy(
                all_slices, all_slices, s["rs_recv"].at[0]
            ).wait_recv()
            acc = acc + _sum_chip_slices(spec, chips - 1, rows, 0, cw, s["slices"])
        else:
            for slot_idx in range(chips - 1):
                sv = s["slices"].at[slot_idx, r_cs, pl.ds(0, cw)]
                pltpu.make_async_copy(sv, sv, s["rs_recv"].at[0]).wait_recv()
            acc = acc + _sum_chip_slices(spec, chips - 1, rows, 0, cw, s["slices"])

    red_val = acc.astype(BF16)
    me_chunk = chunk(me)
    me_chunk[...] = red_val
    if use_opt:
        ag_src = me_chunk
    else:
        red = s["red"].at[r_red, pl.ds(0, cw)]
        red[...] = red_val
        ag_src = red

    # 6. Whole-chunk chip-paired all-gather with eager mate forwarding.
    ag = [put_ag(ag_src, 2 * to + parity, me) for to in remote_send_chips]
    ag.append(put_ag(ag_src, mate, me))
    for q in remote_recv_same:
        land_ag(q)
        ag.append(put_ag(chunk(q), mate, q))
    land_ag(mate)
    for q in remote_recv_opp:
        land_ag(q)
    drain = (*mate_sends, *rs_sends, *ag) if use_opt else (*rs_sends, *ag)
    for copy in drain:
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
    """One row path (fold / third_fold / half_fold / trim / full): stage,
    barrier wait, exchange. partial None: out_ref already holds the staged
    partial (epilogue_staged), or `stage_all` / `stage_chunk` stages it lazily."""
    m, h, tr = spec.m, spec.h, spec.tile_rows
    if kind == "fold":
        if partial is None:
            if stage_all is not None:
                stage_all()
            # Staged rows < nv hold bf16(partial), the others +0: the values
            # _masked gives.
            first = out_ref[pl.ds(0, tr), :].astype(F32)
        else:
            first = _masked(partial, nv, tr, F32)
        q = _fold(spec, first)
        s["q"][...] = q.astype(s["q"].dtype)
        buf, rows, cols = s["q"], tr, h // spec.lane_groups
        pl.semaphore_wait(barrier, spec.n)
        _exchange(spec, me, buf, rows, cols, s)
        _unfold(spec, s["q"][...].astype(F32), nv, out_ref)
        return

    if kind in ("third_fold", "half_fold"):
        k = 3 if kind == "third_fold" else 2
        if partial is None and stage_all is not None:
            stage_all()
        _fold_k_inplace(spec, k, nv, partial, out_ref)
        h_f = h // k
        buf = out_ref.at[pl.ds(0, tr), pl.ds(0, h_f)]
        pl.semaphore_wait(barrier, spec.n)
        if _small_fold_uses_fp(spec):
            _exchange_fast_pairs(spec, me, buf, tr, h_f, s)
        else:
            _exchange(spec, me, buf, tr, h_f, s)
        _unfold_k_inplace(spec, k, nv, out_ref)
        return

    rows, cols = (m if kind == "full" else tr), h
    buf = out_ref if rows == m else out_ref.at[pl.ds(0, rows)]
    if spec.fast_pairs and spec.rs_pairs(rows):
        if partial is not None:
            _stage_rows(out_ref, partial, nv)
            pl.semaphore_wait(barrier, spec.n)
            _exchange_fast_pairs(spec, me, buf, rows, cols, s)
        elif stage_chunk is not None or stage_piece is not None:
            pl.semaphore_wait(barrier, spec.n)
            if rows < m:
                out_ref[pl.ds(rows, m - rows), :] = jnp.zeros(
                    (m - rows, h), out_ref.dtype
                )
            _exchange_fast_pairs(
                spec,
                me,
                buf,
                rows,
                cols,
                s,
                stage_chunk=(
                    None
                    if stage_chunk is None
                    else (lambda col_idx: stage_chunk(col_idx, rows, nv))
                ),
                stage_piece=(
                    None
                    if stage_piece is None
                    else (
                        lambda col_idx, c_off, c_w: stage_piece(
                            col_idx, c_off, c_w, rows, nv
                        )
                    )
                ),
            )
        else:
            if stage_all is not None:
                stage_all()
            pl.semaphore_wait(barrier, spec.n)
            _exchange_fast_pairs(spec, me, buf, rows, cols, s)
        return

    if partial is not None:
        _stage_rows(out_ref, partial, nv)
    elif stage_all is not None:
        stage_all()
    pl.semaphore_wait(barrier, spec.n)
    if spec.rs_pairs(rows):
        exchange = (
            _exchange_rs_pairs_pieces if spec.pieced(rows) else _exchange_rs_pairs
        )
    elif spec.pairs(rows):
        exchange = _exchange_pairs_pieces if spec.pieced(rows) else _exchange_pairs
    elif spec.pieced(rows):
        exchange = _exchange_pieces
    else:
        exchange = _exchange
    exchange(spec, me, buf, rows, cols, s)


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
    """The zero / fold / third_fold / half_fold / trim / full dispatch of
    epilogue (partial None: epilogue_staged)."""
    s = dict(zip(_scratch_names(spec), scr, strict=True))
    barrier = pltpu.get_barrier_semaphore()
    m, tr = spec.m, spec.tile_rows
    nv = jnp.minimum(jnp.maximum(n_valid, 0), m)

    @pl.when(nv == 0)
    def _zero():
        if (
            partial is not None
            or stage_all is not None
            or stage_chunk is not None
            or stage_piece is not None
        ):
            out_ref[...] = jnp.zeros(out_ref.shape, out_ref.dtype)
        pl.semaphore_wait(barrier, spec.n)

    lo = 0
    if spec.fold:

        @pl.when((nv > 0) & (nv <= spec.fold_rows))
        def _fold_path():
            _run_path(
                spec,
                "fold",
                rank,
                nv,
                partial,
                out_ref,
                s,
                barrier,
                stage_all=stage_all,
            )

        lo = spec.fold_rows
    if spec.has_third_fold:
        hi = spec.third_fold_rows

        @pl.when((nv > lo) & (nv <= hi))
        def _third_fold_path():
            _run_path(
                spec,
                "third_fold",
                rank,
                nv,
                partial,
                out_ref,
                s,
                barrier,
                stage_all=stage_all,
            )

        lo = hi
    if spec.has_half_fold:
        hi = spec.half_fold_rows

        @pl.when((nv > lo) & (nv <= hi))
        def _half_fold_path():
            _run_path(
                spec,
                "half_fold",
                rank,
                nv,
                partial,
                out_ref,
                s,
                barrier,
                stage_all=stage_all,
            )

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
    """epilogue for a caller that has already staged its partial in out_ref:
    out_ref[r] = bf16(partial[r]) for r < clamp(n_valid, 0, m) and +0 for
    the other rows, the store epilogue makes first (e.g. one column block at
    a time, so no [m, h] value is live). Optionally takes lazy `stage_all()`
    and `stage_chunk(col_idx, rows, nv)` / `stage_piece(col_idx, c_off, c_w, rows, nv)`
    callbacks so fast-pairs overlaps combine staging with Stage-1 mate and Stage-2
    RS DMAs. Plan VMEM with staged_vmem_bytes."""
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
    """One n_valid per row path: full, fold, third/half_fold, trim, zero."""
    counts = [spec.m]
    if spec.fold:
        counts.append(spec.fold_rows)
    if spec.has_third_fold:
        counts.append(spec.third_fold_rows)
    if spec.has_half_fold:
        counts.append(spec.half_fold_rows)
    if spec.tile_rows < spec.m:
        counts.append(spec.tile_rows)
    return [*counts, 0]


def _quantized_pair_oracle(
    x: np.ndarray, valid: int, ex_rows: int, wire: str
) -> np.ndarray:
    """Exact numpy oracle of Stage-1 per-column quantized (`int16` / `int8`)
    chip-pair sums accumulated in f32 across `n // 2` chips and rounded to bf16."""
    n, _, h = x.shape
    chips = n // 2
    q_max = np.float32(32767.0 if wire == "int16" else 127.0)
    q_dtype = np.int16 if wire == "int16" else np.int8
    xm = np.zeros((n, ex_rows, h), dtype=np.float32)
    xm[:, :valid, :] = np.asarray(
        jnp.asarray(x[:, :valid, :], dtype=BF16), dtype=np.float32
    )
    acc = np.zeros((ex_rows, h), dtype=np.float32)
    for c in range(chips):
        pair_f32 = xm[2 * c] + xm[2 * c + 1]
        amax = np.max(np.abs(pair_f32), axis=0, keepdims=True)
        s_c = np.where(amax == 0, np.float32(1.0), amax * (np.float32(1.0) / q_max))
        q_c = np.clip(
            np.rint(pair_f32 * (np.float32(1.0) / s_c)), -q_max, q_max
        ).astype(q_dtype)
        acc = acc + q_c.astype(np.float32) * s_c
    return np.asarray(jnp.asarray(acc[:valid], dtype=BF16), dtype=np.float32)


def selftest_ok(spec: AllReduceSpec, x: np.ndarray, out, n_valid: int) -> bool:
    """One rank's check of an all-reduce of selftest_inputs: rows < n_valid
    equal the exact sum (or quantized chip-pair oracle within tie tolerance),
    the other rows are +0."""
    want = np.asarray(x, np.float32).sum(0)
    got = np.asarray(out, np.float32).reshape(spec.m, spec.h)
    valid = min(max(int(n_valid), 0), spec.m)
    pad = got[valid:]
    pad_ok = bool(np.all((pad == 0) & ~np.signbit(pad)))
    if valid == 0:
        return pad_ok
    is_fold = (
        (spec.fold and valid <= spec.fold_rows)
        or (spec.has_third_fold and valid <= spec.third_fold_rows)
        or (spec.has_half_fold and valid <= spec.half_fold_rows)
    )
    ex_rows = spec.tile_rows if valid <= spec.tile_rows else spec.m
    if not is_fold and spec.rs_pairs(ex_rows) and spec.wire != "bf16":
        want_q = _quantized_pair_oracle(x, valid, ex_rows, spec.wire)
        q_max = 32767.0 if spec.wire == "int16" else 127.0
        col_max = np.max(np.abs(want[:valid]), axis=0, keepdims=True) + 1e-4
        tol = np.maximum(np.abs(want_q) * (2.0**-6), col_max * (4.0 / q_max))
        max_step = 0.05 if spec.wire == "int16" else 2.5
        return bool(
            pad_ok
            and np.all(np.abs(got[:valid] - want_q) <= tol)
            and np.all(np.abs(got[:valid] - want[:valid]) <= max_step)
        )
    return bool(np.array_equal(got[:valid], want[:valid]) and pad_ok)
