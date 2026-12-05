# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Indexer phase of the index-source layers: queries, scores and top-512.

Layers 2, 8, 14 (ratio 2) and 20 score every visible index key; layer 20
also publishes, per row, the 2048 best blocks of 8 keys (by block maximum,
the newest visible block forced in); layers 24, 28, 32, 36 score only inside
layer 20's blocks. The other compressed layers reuse their source's ids.

Numerics, as the stock FP8 indexer (``v2/indexer_fp8.py``):

* ``q = wq_b(qr)`` (stock per-channel FP8, ``divide`` row quantization,
  BF16 out), RoPE on each head's last 64 dims at the row position, rounded
  to BF16, then per head ``scale = 2**ceil(log2(max(amax, 1e-4) / 448))``
  and E4M3 values (the stock ``rope_quant(power_of_two=True)``);
* ``w = bf16(x @ weights_proj)``, times ``128**-0.5``, ``32**-0.5`` and the
  query scale in FP32, rounded to BF16 (both stock head-sum forms take BF16
  weights);
* ``score[t, j] = sum_h w[t, h] * relu(bf16(q8[t, h] . k8[j])) * kscale[j]``
  for ``j < (p_t + 1) // ratio``. The per-head logits are FP32 MXU
  accumulations rounded to BF16; the head sum multiplies exact BF16 products
  and accumulates in FP32 on the MXU. This is the stock kernel's MXU-fragment
  form; its other fragments (3 of 4) multiply and add in packed BF16, so the
  stock scores there carry BF16-level rounding (the recorded deviation).

Selection: the 512 best finite scores among the visible ids per row, ties to
the lowest id, ascending ids, ``-1`` suffix (``topk.topk_group``). When the
batch's longest visible length is at most 512, every row selects all its
visible ids (the stock batch-wide short-context rule).

Layout: rows form groups of 8 sublanes holding ``8 // R`` requests of ``R``
consecutive rows each (``R = 1`` plain decode, ``R = 6`` DSpark verify). A
group's scores live in VMEM as the top-k layout ``[n / 128 * 8, 128]``
(column block ``v`` = vreg ``v``, rows on sublanes). Index-K pages stream
from HBM through a ring of page slots, pipelined across the group's
requests; keys emitted in this step (the compressor's output, not yet in the
pages) are patched into the page tiles in VMEM before scoring.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from . import collectives, layered, topk
from .common import dot_f32, round_up
from .compressor import (
    FP8_MAX,
    KEY_FIELDS,
    MIN_AMAX,
    lane_gather,
    rope_coefficients,
    rotate_tail,
)
from .dense import DenseSpec, DenseStream

BF16, F32, FP8, I32 = jnp.bfloat16, jnp.float32, jnp.float8_e4m3fn, jnp.int32
LANES = 128
SUB = 8
HEADS = 32
HEAD_DIM = 128
PAGE_RECORDS = 128  # records per page part (one lane tile)
TOPK = 512
CAND_BLOCKS = 2048
CAND_BLOCK = 8
KINDS = ("dense", "publish", "consume")
MODES = ("replicated", "dp", "rows", "dcp")
# Merge buffer of the dcp all-gathered candidates: 8 ranks x 512 ids, or
# 8 x 2048 blocks, padded to the top-k's 16384-column granule.
MERGE_COLUMNS = 16384
VMEM_LIMIT = 60 << 20
NEG_INF_BITS = int(np.float32(-np.inf).view(np.int32))
POS_INF_BITS = int(np.float32(np.inf).view(np.int32))


def _when(flag, fn) -> None:
    """``fn()`` under ``flag`` (its result dropped): a Python bool decides at
    trace time."""
    if isinstance(flag, (bool, np.bool_)):
        if flag:
            fn()
    else:
        pl.when(flag)(lambda: None if fn() is None else None)


@dataclasses.dataclass(frozen=True)
class IndexerSpec:
    """One index-source layer kind for ``rows`` step rows.

    ``max_records``: score columns per row (the longest visible length the
    call supports), a multiple of 16384. ``page_size``: records per index-K
    page (128 or 256; a page holds ``page_size / 128`` parts).
    """

    rows: int
    rows_per_request: int
    ratio: int
    kind: str
    max_records: int
    page_size: int = 128
    # Page DMAs in flight: a page DMA's cost is its issue, whatever its size,
    # and the issue rate needs many in flight.
    page_slots: int = 128
    # Head sum of the BF16 x BF16 products in FP32: "vpu" (sublane sums) or
    # "mxu" (a second product with the weights in a BF16 selector).
    head_sum: str = "vpu"
    # Page DMAs alternate between the two DMA priorities (issue threads).
    alternate_priority: bool = False
    # Layer 20 also writes its candidate block ids (the stock publication);
    # the kernel's consumers need only the mask.
    emit_candidates: bool = False
    # How the ranks share the work (a static recipe field):
    #   replicated  every rank scores every row and key;
    #   dp          a rank scores its own requests' rows (b % ranks == rank,
    #               attention DP) and keeps their ids;
    #   rows        dp, then one all-gather gives every rank all rows' ids
    #               (row split under TP8 attention);
    #   dcp         every rank scores 1/ranks of each request's pages (a
    #               contiguous page range), keeps its local top-512 and one
    #               all-gather of (score, id) pairs merges them exactly;
    #               with ``dcp_span`` < ranks, teams of ``dcp_span`` ranks
    #               share the requests (team q, ranks q * span .. q * span +
    #               span - 1, scores groups q, q + teams, ..; a rank scores
    #               1/span of each), so fewer groups and lists per rank.
    # Under dp / rows the row-indexed inputs keep all ``step_rows`` rows and
    # ``rows`` is the busiest rank's owned rows padded to 8.
    mode: str = "replicated"
    # dp: ``qr``, ``x``, ``rope`` and ``new_keys`` hold only this rank's owned
    # rows (local row order, full DP); the SMEM positions and requests keep
    # every step row.
    owned_inputs: bool = False
    # dcp under attention DP (one request per 8-row group): group g's merge
    # runs on its owner rank g % ranks (each rank's local lists reach it by
    # one all-to-all), which writes ``ids`` for its own requests' rows in
    # owner order (rows (g // ranks) * rows_per_request ..); layer 20's
    # owners share each row's threshold key and tie cut by one all-gather.
    owner_ids: bool = False
    ranks: int = 8
    dcp_span: int = 0  # dcp: ranks per request (0: all)
    # Inbox slots of layer 20's candidate merge: two alternate between
    # calls of a loop that repeats the layer; a kernel that runs it once
    # needs one (a peer's next send follows all-reduces this rank joins
    # after reading its inbox).
    candidate_slots: int = 2
    # Keys scored per loop step (0: the default per rows_per_request).
    chunk_keys: int = 0
    # Score columns per piece of a rank's span (a multiple of 16384; 0: the
    # whole span in one piece). With more than one piece the span is scored
    # piece by piece through piece-sized buffers, each led by the running
    # top-512 (layer 20: and top-2048 block maxima, staged in HBM) of the
    # pieces before it: one top-k per piece keeps the running list exact, so
    # VMEM does not grow with the table and no merge follows.
    piece_records: int = 0
    # Requests of the step (0: rows // rows_per_request): groups past the
    # last live request hold only padding rows and are not scored.
    live_requests: int = 0
    # The page tables hold every group and outlive the call ("pt_": the stack
    # keeps them for the step; the first index layer of each ratio fills them,
    # :attr:`Indexer.fill_tables`), for ``groups`` times the SMEM. Else every
    # call fills one group's tables at a time.
    step_tables: bool = False
    step_rows: int | None = None
    hidden: int = 5120
    q_rank: int = 1280

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if self.kind != "dense" and self.ratio != 1:
            raise ValueError("candidate publication and use are ratio-1 layers")
        if self.rows_per_request not in (1, 2, 4, 6, 8):
            raise ValueError("rows_per_request must divide into 8-row groups")
        if self.rows % 8:
            raise ValueError(
                "rows must be a multiple of 8 (padding rows have request -1)"
            )
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.mode in ("dp", "rows"):
            if self.step_rows is None or self.step_rows % 8:
                raise ValueError("dp / rows need step_rows (a multiple of 8)")
            owned = -(-self.step_requests // self.ranks) * self.rows_per_request
            if self.rows < owned:
                raise ValueError(f"rows {self.rows} < the busiest rank's {owned}")
        if self.owned_inputs and self.mode != "dp":
            raise ValueError("owned_inputs is a dp option")
        if self.owner_ids and (
            self.mode != "dcp" or self.requests_per_group != 1 or self.emit_candidates
        ):
            raise ValueError(
                "owner_ids: dcp with one request per group, without candidates"
            )
        if (
            self.span < 1
            or self.ranks % self.span
            or self.mode != "dcp"
            and (self.span != self.ranks)
        ):
            raise ValueError("dcp_span: a dcp option dividing ranks")
        if self.span < self.ranks and self.emit_candidates:
            raise ValueError("dcp_span: candidates are written by every rank")
        if self.max_records % topk.N_ALIGN or self.page_size not in (128, 256):
            raise ValueError("max_records a multiple of 16384; pages of 128 or 256")
        if self.page_slots % self.chunk_pages:
            raise ValueError("page_slots must be whole chunks")
        if self.head_sum not in ("vpu", "mxu"):
            raise ValueError("head_sum is vpu or mxu")
        if self.piece_records % topk.N_ALIGN or self.piece_records % (
            self.chunk_pages * self.page_size
        ):
            raise ValueError("piece_records: whole top-k granules and loop steps")

    @property
    def requests(self) -> int:
        return self.rows // self.rows_per_request

    @property
    def span(self) -> int:
        """dcp: ranks sharing a request's pages."""
        return self.dcp_span or self.ranks

    @property
    def teams(self) -> int:
        return self.ranks // self.span

    @property
    def team_groups(self) -> int:
        """Groups one dcp team scores (at most)."""
        return -(-self.groups // self.teams)

    @property
    def owned(self) -> bool:
        return self.mode in ("dp", "rows")

    @property
    def input_rows(self) -> int:
        """Rows of the row-indexed inputs (all step rows under dp / rows)."""
        if self.owned and self.step_rows is not None:
            return self.step_rows
        return self.rows

    @property
    def step_requests(self) -> int:
        return self.input_rows // self.rows_per_request

    @property
    def output_rows(self) -> int:
        if self.owner_ids:
            return round_up(self.owned_groups * self.rows_per_request, SUB)
        return self.input_rows if self.mode == "rows" else self.rows

    @property
    def owned_groups(self) -> int:
        """owner_ids: groups merged on the busiest rank."""
        return -(-self.groups // self.ranks)

    @property
    def local_records(self) -> int:
        """Score columns per row on one rank (dcp: one rank's page range)."""
        if self.mode != "dcp":
            return self.max_records
        pages = -(-self.max_pages // self.span)
        return round_up(pages * self.page_size, topk.N_ALIGN)

    def id_gather_spec(self) -> collectives.AllGatherSpec:
        """rows: every rank's ids; dcp: every rank's (score, id) pairs."""
        if self.mode == "rows":
            return collectives.AllGatherSpec(self.rows, TOPK, I32, self.ranks)
        return collectives.AllGatherSpec(self.groups * SUB, 2 * TOPK, I32, self.ranks)

    def candidate_gather_spec(self) -> collectives.AllGatherSpec:
        return collectives.AllGatherSpec(
            self.groups * SUB, 2 * CAND_BLOCKS, I32, self.ranks, self.candidate_slots
        )

    def owner_inbox(self, lanes: int, slots: int = 2) -> dict[str, Any]:
        """owner_ids: every rank's lists of the groups this rank merges."""
        return {
            "inbox": pltpu.VMEM(
                (slots, self.ranks, self.owned_groups * SUB, lanes), I32
            ),
            "send_sem": pltpu.SemaphoreType.DMA((slots,)),
            "recv_sem": pltpu.SemaphoreType.DMA((slots,)),
        }

    def cut_gather_spec(self) -> collectives.AllGatherSpec:
        """owner_ids, layer 20: the owners' threshold keys and tie cuts."""
        return collectives.AllGatherSpec(
            self.owned_groups * SUB, LANES, I32, self.ranks
        )

    @staticmethod
    def owner_rows(step_requests, rows_per_request, rank, ranks=8) -> tuple[int, ...]:
        """Step rows of the requests ``b`` with ``b % ranks == rank``."""
        return tuple(
            b * rows_per_request + i
            for b in range(rank, step_requests, ranks)
            for i in range(rows_per_request)
        )

    @property
    def requests_per_group(self) -> int:
        return SUB // self.rows_per_request

    @property
    def groups(self) -> int:
        n = self.requests
        if self.live_requests and not self.owned:
            n = min(n, self.live_requests)
        return -(-n // self.requests_per_group)

    @property
    def group_rows(self) -> int:
        """Rows of a group that can hold a request (verify: 6 of 8)."""
        return self.requests_per_group * self.rows_per_request

    @property
    def parts(self) -> int:
        return self.page_size // PAGE_RECORDS

    @property
    def page_rows(self) -> int:
        return KEY_FIELDS * self.parts

    @property
    def max_pages(self) -> int:
        return self.max_records // self.page_size

    @property
    def lhs_rows(self) -> int:
        return self.rows_per_request * HEADS

    @property
    def virtual_pages(self) -> int:
        """Flat page slots of one group: each request padded to whole chunks
        (pieces: in every piece)."""
        chunk = self.chunk_pages
        if self.pieces > 1:
            per = self.pieces * (-(-self.piece_pages // chunk) * chunk)
        else:
            per = -(-self.max_pages // chunk) * chunk
        return self.requests_per_group * per

    @property
    def virtual_chunks(self) -> int:
        return self.virtual_pages // self.chunk_pages

    @property
    def chunk_pages(self) -> int:
        """Pages scored per loop step. Each step exposes one MXU round trip of
        its logit product, so a step takes 4096 keys for every row shape."""
        keys = self.chunk_keys or 4096
        return max(1, keys // self.page_size)

    @property
    def prefix_columns(self) -> int:
        """Pieces: columns ahead of each piece's scores holding the running
        list of the pieces before it (ratio-1 kinds share layer 20's layout,
        whose running list is the top-2048 of block maxima)."""
        if not self.piece_records or self.piece_records >= self.local_records:
            return 0
        return TOPK if self.kind == "dense" else CAND_BLOCKS

    @property
    def pieces(self) -> int:
        """Pieces of a rank's span (1: the whole span at once)."""
        if not self.prefix_columns:
            return 1
        return -(-self.local_records // self.piece_span)

    @property
    def piece_columns(self) -> int:
        """Columns of the score, block-maximum and mask buffers (VMEM)."""
        return self.local_records if self.pieces == 1 else self.piece_records

    @property
    def piece_span(self) -> int:
        """Records of the span scored per piece (after the prefix)."""
        return self.piece_records - self.prefix_columns

    @property
    def piece_pages(self) -> int:
        return (
            self.piece_columns // self.page_size
            if self.pieces == 1
            else self.piece_span // self.page_size
        )

    @property
    def block_columns(self) -> int:
        """Columns of layer 20's block-maximum buffer: the score layout, with
        block b's maximum at column 8b + 7 (other columns -inf), so neither
        the maxima nor the candidate mask need a lane compaction (in HBM:
        whole pieces)."""
        return self.pieces * self.piece_columns

    @property
    def mask_rows(self) -> int:
        """Rows of a group's mask in HBM (the whole span)."""
        return self.block_columns // LANES * SUB

    @property
    def piece_rows(self) -> int:
        """Rows of the piece-sized score / block / mask buffers."""
        return self.piece_columns // LANES * SUB

    @property
    def topk_columns(self) -> int:
        return max(self.piece_columns, MERGE_COLUMNS)

    def wq_b_spec(self) -> DenseSpec:
        return DenseSpec(
            rows=round_up(self.rows, 8),
            k=self.q_rank,
            n=HEADS * HEAD_DIM,
            quant="divide",
            chunk_columns=1024,
            depth=4,
        )

    @property
    def table_prefix(self) -> str:
        return "pt_" if self.step_tables else ""

    def page_tables(self) -> dict[str, Any]:
        """The flat page tables (:meth:`Indexer._tables`), of one group or
        (``step_tables``) of every group."""
        n = self.groups if self.step_tables else 1
        pages, chunks = n * self.virtual_pages, n * self.virtual_chunks
        sizes = {
            "addr": pages,
            "chunk_owner": chunks,
            "chunk_first": chunks,
            "chunk_live": chunks,
        }
        return {
            self.table_prefix + k: pltpu.SMEM((size,), I32) for k, size in sizes.items()
        }

    def scratch(self) -> dict[str, Any]:
        rows = round_up(self.rows, 8)
        refs = {
            "q": pltpu.VMEM((rows, HEADS * HEAD_DIM), F32),
            "q_stage": pltpu.VMEM((rows * HEADS, HEAD_DIM), F32),
            "q8": pltpu.VMEM((rows * HEADS, HEAD_DIM), FP8),
            "weights": pltpu.VMEM((rows, LANES), F32),
            "wp": pltpu.VMEM((self.hidden, LANES), BF16),
            "wp_sem": pltpu.SemaphoreType.DMA((1,)),
            "scores": pltpu.VMEM((self.piece_rows, LANES), I32),
            "pages": pltpu.VMEM((self.page_slots, self.page_rows, LANES), I32),
            "page_sem": pltpu.SemaphoreType.DMA((self.page_slots // self.chunk_pages,)),
            "table": pltpu.SMEM((self.requests_per_group, self.max_pages), I32),
            "sel": pltpu.VMEM((self.requests_per_group, SUB, self.lhs_rows), BF16),
            "wcol": pltpu.VMEM((self.requests_per_group, self.lhs_rows, LANES), F32),
            **self.page_tables(),
            "table_sem": pltpu.SemaphoreType.DMA((1,)),
            "ids": pltpu.VMEM((SUB, TOPK), I32),
            "row_sem": pltpu.SemaphoreType.DMA((1,)),
            "row_map": pltpu.SMEM((rows,), I32),
            "topk": topk.scratch_shapes(
                self.topk_columns, values=self.mode == "dcp" or self.pieces > 1
            ),
        }
        refs.update({f"wq_b_{k}": v for k, v in self.wq_b_spec().scratch().items()})
        if self.owned and not self.owned_inputs:
            refs["qr_local"] = pltpu.VMEM((rows, self.q_rank), BF16)
            refs["x_local"] = pltpu.VMEM((rows, self.hidden), BF16)
            refs["rope_local"] = pltpu.VMEM((rows, 64), F32)
        if self.mode == "rows":
            refs["ids_local"] = pltpu.VMEM((rows, TOPK), I32)
        if self.owner_ids:
            refs.update({f"ag_{k}": v for k, v in self.owner_inbox(2 * TOPK).items()})
        elif self.mode in ("rows", "dcp"):
            refs.update(
                {f"ag_{k}": v for k, v in self.id_gather_spec().scratch().items()}
            )
        if self.mode == "dcp":
            refs["scores_copy"] = pltpu.VMEM((self.piece_rows, LANES), I32)
            refs["payload"] = pltpu.VMEM((self.groups * SUB, 2 * TOPK), I32)
            refs["vals"] = pltpu.VMEM(
                (SUB, CAND_BLOCKS if self.kind == "publish" else TOPK), I32
            )
            refs["merged"] = pltpu.VMEM((MERGE_COLUMNS // LANES * SUB, LANES), I32)
            if self.kind == "publish":
                refs["blocks_copy"] = pltpu.VMEM((self.piece_rows, LANES), I32)
                refs["payload2"] = pltpu.VMEM((self.groups * SUB, 2 * CAND_BLOCKS), I32)
                refs["merged_mask"] = pltpu.VMEM(
                    (MERGE_COLUMNS // LANES * SUB, LANES), I32
                )
                refs["cand_base"] = pltpu.VMEM((self.groups * SUB, LANES), I32)
                refs["cand_end"] = pltpu.SMEM((self.groups,), I32)
                if self.owner_ids:
                    inbox = self.owner_inbox(2 * CAND_BLOCKS, self.candidate_slots)
                    refs.update({f"cg_{k}": v for k, v in inbox.items()})
                    cuts = self.cut_gather_spec().scratch()
                    refs.update({f"cg_t_{k}": v for k, v in cuts.items()})
                    refs["cuts"] = pltpu.VMEM((self.owned_groups * SUB, LANES), I32)
                else:
                    refs.update(
                        {
                            f"cg_{k}": v
                            for k, v in self.candidate_gather_spec().scratch().items()
                        }
                    )
        if self.pieces > 1:
            if self.mode != "dcp":
                refs["scores_copy"] = pltpu.VMEM((self.piece_rows, LANES), I32)
                refs["vals"] = pltpu.VMEM(
                    (SUB, CAND_BLOCKS if self.kind == "publish" else TOPK), I32
                )
            # The running lists of the pieces scored so far: score bits [8, k]
            # and span ids, vreg-major (column block v at rows 8v .. 8v + 7).
            lists = [("m", TOPK)] + (
                [("m2", CAND_BLOCKS)] if self.kind == "publish" else []
            )
            for name, k in lists:
                refs[f"{name}_keys"] = pltpu.VMEM((SUB, k), I32)
                refs[f"{name}_ids"] = pltpu.VMEM((k // LANES * SUB, LANES), I32)
            n = self.groups if self.step_tables else 1
            refs[self.table_prefix + "piece_start"] = pltpu.SMEM(
                (n * (self.pieces + 1),), I32
            )
        if self.kind == "publish":
            refs["blocks"] = pltpu.VMEM((self.piece_rows, LANES), I32)
            refs["cand"] = pltpu.VMEM((SUB, CAND_BLOCKS), I32)
        if self.kind in ("publish", "consume"):
            if not self.shares_buffers:
                refs["mask"] = pltpu.VMEM((self.piece_rows, LANES), I32)
            refs["mask_sem"] = pltpu.SemaphoreType.DMA((1,))
        return refs

    @property
    def shares_buffers(self) -> bool:
        """Layer 20 in pieces: the block maxima's copy takes the score copy's
        buffer (its top-512 is done by then) and the mask pass, after the last
        piece (dcp: after the candidate merge's threshold), the scores'."""
        return self.kind == "publish" and self.pieces > 1

    def vmem_bytes(self) -> int:
        total = 0
        for name, ref in self.scratch().items():
            for item in ref if isinstance(ref, list) else [ref]:
                if name.endswith("_sem") or not hasattr(item, "shape"):
                    continue
                if type(item).__name__.startswith("Semaphore"):
                    continue
                if getattr(item, "memory_space", None) == pltpu.SMEM:
                    continue
                try:
                    total += math.prod(item.shape) * jnp.dtype(item.dtype).itemsize
                except TypeError:
                    continue
        return total

    def key_bytes(self, visible: int) -> int:
        """HBM bytes of the index-K pages one request's scoring reads."""
        return -(-visible // self.page_size) * self.page_rows * 512


def output_shapes(
    spec: IndexerSpec, debug: bool = False
) -> dict[str, jax.ShapeDtypeStruct]:
    shapes = {"ids": jax.ShapeDtypeStruct((spec.output_rows, TOPK), I32)}
    if debug:
        shapes["q8"] = jax.ShapeDtypeStruct((spec.rows * HEADS, HEAD_DIM), F32)
        shapes["weights"] = jax.ShapeDtypeStruct((spec.rows, LANES), F32)
        columns = spec.max_records if spec.pieces == 1 else spec.block_columns
        shapes["scores"] = jax.ShapeDtypeStruct(
            (spec.groups, columns // LANES * SUB, LANES), I32
        )
    if spec.kind == "publish":
        if spec.emit_candidates:
            shapes["candidates"] = jax.ShapeDtypeStruct((spec.rows, CAND_BLOCKS), I32)
        shapes["mask"] = jax.ShapeDtypeStruct((spec.groups, spec.mask_rows, LANES), I32)
    return shapes


@dataclasses.dataclass
class IndexerRefs:
    """Operands of one indexer call.

    VMEM: ``qr`` BF16 [rows, 1280] (the normalized Q-A output), ``x`` BF16
    [rows, 5120] (the attention input), ``rope`` FP32 [rows, 64] cos|sin at
    each row's position, ``new_keys`` int32 [40, key_lanes] (the compressor's
    key fields of this step, one row per lane). SMEM: ``positions_s``
    [rows], ``requests_s`` [rows] (-1 padding). HBM: ``wq_b`` / ``wq_b_scales``
    (:class:`dense.DenseSpec` layouts), ``weights_proj`` BF16 [layers, 5120,
    128] (32 used columns), ``pool`` int32 [pool rows, 128] index-K pages,
    ``page_table`` int32 [requests, max_pages] (page ids), ``mask_in``
    [groups, mask_rows, 128] (consume: layer 20's ``mask`` output). ``pool``
    may be a ``layered.Banked`` pool of rows (vLLM's banks): page ``k`` of
    the table starts at row ``page_offset + k * page_stride``.
    Outputs: ``ids`` [rows, 512]; publish: ``candidates`` [rows, 2048] and
    ``mask`` [groups, mask_rows, 128] (HBM or VMEM).
    """

    qr: Any
    x: Any
    rope: Any
    new_keys: Any
    positions_s: Any
    requests_s: Any
    wq_b: Any
    wq_b_scales: Any
    weights_proj: Any
    pool: Any
    page_table: Any
    ids: Any
    page_stride: int | None = None  # pool rows between pages (default: one page)
    page_offset: int | jax.Array = 0
    candidates: Any = None
    mask: Any = None
    mask_in: Any = None
    scores_out: Any = None  # debug: each group's score buffer (HBM)
    rank: Any = 0  # this rank (dynamic: lax.axis_index under shard_map)


class Indexer:
    """The indexer phase, callable inside a larger kernel."""

    def __init__(self, spec: IndexerSpec, refs: IndexerRefs, scratch: dict):
        if spec.shares_buffers:
            scratch = scratch | {
                "blocks_copy": scratch["scores_copy"],
                "mask": scratch["scores"],
            }
        self.spec, self.refs, self.scratch = spec, refs, scratch
        dense_refs = {k[5:]: v for k, v in scratch.items() if k.startswith("wq_b_")}
        self.rank = refs.rank
        # dcp: this rank's team and place in it (``IndexerSpec.dcp_span``).
        self.team = self.rank // spec.span
        self.member = self.rank % spec.span
        # Fill the page tables (pt_*) in this call; False reuses the tables an
        # earlier call of the step filled (same positions, same page tables).
        self.fill_tables: bool | jax.Array = True
        self.wq_b = DenseStream(
            spec.wq_b_spec(), refs.wq_b, refs.wq_b_scales, dense_refs
        )

    # -- query ----------------------------------------------------------------

    def _wp_copy(self, layer):
        s = self.scratch
        return pltpu.make_async_copy(
            self.refs.weights_proj.at[layer], s["wp"], s["wp_sem"].at[0]
        )

    def start(self, layer, base=0):
        """Issue ``layer``'s first ``wq_b`` chunks and its ``weights_proj``."""
        self.wq_b.start(layer, base)
        self._wp_copy(layer).start()

    def wait_started(self, layer, base=0):
        self.wq_b.wait_started(layer, base)
        self._wp_copy(layer).wait()

    def query(self, layer, *, base=0, next_layer=None, next_base=None):
        """FP8 queries (``q8`` rows ``t * 32 + h``) and BF16-rounded folded
        weights (``weights`` [rows, 32 used lanes])."""
        spec, refs, s = self.spec, self.refs, self.scratch
        rows = round_up(spec.rows, 8)
        qr, x, rope = refs.qr, refs.x, refs.rope
        if spec.owned:
            # Owned rows: local request j is step request j * ranks + rank. The
            # SMEM map local -> step row (-1 for padding), BF16 inputs gathered
            # by an exact one-hot product, RoPE rows by dynamic row loads.
            rpr = spec.rows_per_request
            column = lax.broadcasted_iota(I32, (rows, spec.input_rows), 1)
            sublane = lax.broadcasted_iota(I32, (rows, 1), 0)
            picked = jnp.full((rows, 1), -1, I32)
            for i in range(rows):
                b = (i // rpr) * spec.ranks + self.rank
                g = jnp.where(
                    (i < spec.rows // rpr * rpr) & (b < spec.step_requests),
                    b * rpr + i % rpr,
                    -1,
                )
                s["row_map"][i] = g
                if spec.owned_inputs:
                    continue
                picked = jnp.where(sublane == i, g, picked)
                s["rope_local"][i : i + 1] = refs.rope[pl.ds(jnp.maximum(g, 0), 1), :]
            if not spec.owned_inputs:
                onehot = (column == picked).astype(BF16)
                s["qr_local"][...] = dot_f32(onehot, refs.qr[...]).astype(BF16)
                s["x_local"][...] = dot_f32(onehot, refs.x[...]).astype(BF16)
                qr, x, rope = s["qr_local"], s["x_local"], s["rope_local"]
        self.wq_b(
            qr,
            layer,
            s["q"],
            base=base,
            next_layer=next_layer,
            next_base=next_base,
        )
        cos, sin = rope_coefficients(rope[...])
        scales = []
        for h in range(HEADS):
            head = s["q"][:, h * HEAD_DIM : (h + 1) * HEAD_DIM].astype(BF16)
            y = rotate_tail(head.astype(F32), cos, sin).astype(BF16).astype(F32)
            amax = jnp.maximum(jnp.max(jnp.abs(y), axis=-1, keepdims=True), MIN_AMAX)
            scale = jnp.exp2(jnp.ceil(jnp.log2(amax / FP8_MAX)))
            s["q_stage"][pl.ds(h, rows, stride=HEADS), :] = (
                (y / scale).astype(FP8).astype(F32)
            )
            scales.append(scale)
        s["q8"][...] = s["q_stage"][...].astype(FP8)
        self._wp_copy(layer).wait()
        # The LHS is padded to whole 16-row tiles: an 8-row MXU pass
        # accumulates differently, and every mode must give the same bits.
        lhs = x[...]
        pad = round_up(rows, 16) - rows
        if pad:
            lhs = jnp.concatenate((lhs, jnp.zeros((pad, lhs.shape[1]), lhs.dtype)))
        w = dot_f32(lhs, s["wp"][...])[:rows].astype(BF16).astype(F32)
        w = w * jnp.float32(HEAD_DIM**-0.5) * jnp.float32(HEADS**-0.5)
        q_scale = jnp.concatenate(
            scales + [jnp.ones((rows, LANES - HEADS), F32)], axis=1
        )
        s["weights"][...] = (w * q_scale).astype(BF16).astype(F32)

    # -- scoring --------------------------------------------------------------

    def _step_row(self, t):
        """Step row of the phase's row ``t`` (-1 for a padding row)."""
        if not self.spec.owned:
            return t
        return self.scratch["row_map"][t]

    def _row_info(self, t, step=False):
        """(visible, emits, record) of row ``t`` (a step row with ``step``)."""
        spec, refs = self.spec, self.refs
        g = t if step else self._step_row(t)
        safe = jnp.maximum(g, 0)
        position = refs.positions_s[safe]
        live = (refs.requests_s[safe] >= 0) & (g >= 0)
        visible = jnp.where(live, (position + 1) // spec.ratio, 0)
        emits = live & ((position + 1) % spec.ratio == 0)
        return visible, emits, position // spec.ratio

    def _score_group(self, g, short):
        """Scores of group ``g``'s rows into ``scores`` (and the block maxima).

        Pages stream through the slot ring in a flat order over the group's
        requests, each request padded to whole chunks of ``chunk_pages``
        (padding pages issue no DMA and write no scores). One loop step
        scores one chunk: one FP8 logit product and one head-sum product
        over ``chunk_pages * parts * 128`` keys.
        """
        spec, refs, s = self.spec, self.refs, self.scratch
        rpg, rpr, parts = spec.requests_per_group, spec.rows_per_request, spec.parts
        chunk = spec.chunk_pages
        first_request = g * rpg
        # Page tables of the group's requests into SMEM (issued together).
        copies = [
            pltpu.make_async_copy(
                refs.page_table.at[
                    jnp.maximum(
                        refs.requests_s[
                            jnp.maximum(
                                self._step_row(
                                    jnp.minimum(
                                        (first_request + local) * rpr, spec.rows - 1
                                    )
                                ),
                                0,
                            )
                        ],
                        0,
                    )
                ],
                s["table"].at[local],
                s["table_sem"].at[0],
            )
            for local in range(rpg)
        ]
        fill_tables = self.fill_tables

        def table_copies():
            for copy in copies:
                copy.start()
            for copy in copies:
                copy.wait()

        _when(fill_tables, table_copies)

        pages, bases, visible_rows, row_bases, last_local = [], [], [], [], []
        global_visible = []
        for local in range(rpg):
            b = first_request + local
            longest = jnp.int32(0)
            visible_b = []
            for r in range(rpr):
                t = jnp.minimum(b * rpr + r, spec.rows - 1)
                visible, _, _ = self._row_info(t)
                visible = jnp.where(b < spec.requests, visible, 0)
                visible_b.append(visible)
                longest = jnp.maximum(longest, visible)
            total_pages = (longest + spec.page_size - 1) // spec.page_size
            base, count = jnp.int32(0), total_pages
            if spec.mode == "dcp":
                # This rank's contiguous share of the request's pages.
                span = (total_pages + spec.span - 1) // spec.span
                base = self.member * span
                count = jnp.clip(total_pages - base, 0, span)
            first = base * spec.page_size
            for visible in visible_b:
                local_visible = jnp.clip(visible - first, 0, count * spec.page_size)
                visible_rows.append(local_visible)
                row_bases.append(first)
                global_visible.append(visible)
                # dcp: this rank holds the row's last visible record.
                last_local.append(
                    (local_visible > 0) & (local_visible + first == visible)
                )
            pages.append(jnp.where(short, 0, count))
            bases.append(base)
        # Flat SMEM tables: the pool row of every virtual page (chunk padding
        # re-reads the request's page 0, so every chunk is exactly ``chunk``
        # DMAs on one semaphore) and the request, first page and live page
        # count of every chunk.
        addr, owners, firsts, lives = self._tables(g)
        stride = refs.page_stride or spec.page_rows
        used = 1  # pieces with chunks
        if spec.pieces > 1:
            total, used = self._fill_pieces(g, pages, bases)
        else:
            prefix = [jnp.int32(0)]
            for n in pages:
                prefix.append(prefix[-1] + (n + chunk - 1) // chunk)
            total = prefix[-1]  # chunks
            for local in range(rpg):
                first_chunk = prefix[local]
                chunks = prefix[local + 1] - first_chunk

                def fill(i, carry, local=local, first_chunk=first_chunk):
                    page = jnp.where(
                        i < pages[local],
                        jnp.minimum(bases[local] + i, spec.max_pages - 1),
                        bases[local],
                    )
                    addr[first_chunk * chunk + i] = self._page_row(
                        s["table"][local, page] * stride, fill=True
                    )

                    @pl.when(i % chunk == 0)
                    def _():
                        owners[first_chunk + i // chunk] = local
                        firsts[first_chunk + i // chunk] = i
                        lives[first_chunk + i // chunk] = jnp.minimum(
                            pages[local] - i, chunk
                        )

                    return carry

                _when(
                    fill_tables,
                    functools.partial(lax.fori_loop, 0, chunks * chunk, fill, 0),
                )
        groups = spec.page_slots // chunk

        def issue_now(c):
            """Start chunk ``c``'s page DMAs into its slot group."""
            group = lax.rem(c, groups)

            def start(pool, row, j, priority):
                layered.rows(
                    pool,
                    row,
                    spec.page_rows,
                    s["pages"].at[group * chunk + j],
                    s["page_sem"].at[group],
                ).start(priority=priority)

            def page(j):
                return self._page_row(addr[c * chunk + j])

            def one_bank(pools, rows):
                for j, row in enumerate(rows):
                    start(pools[0], row, j, j % 2 if spec.alternate_priority else 0)

            def mixed():
                if not spec.alternate_priority:
                    pl.loop(0, chunk)(lambda j: start(refs.pool, page(j), j, 0))
                    return
                for j in range(chunk):
                    start(refs.pool, page(j), j, j % 2)

            rows = [page(j) for j in range(chunk)]
            layered.by_bank((refs.pool,), rows, one_bank, mixed)

        def issue(c):
            pl.when(c < total)(lambda: issue_now(jnp.minimum(c, total - 1)))

        def wait(c):
            group = lax.rem(c, groups)
            view = s["pages"].at[pl.ds(pl.multiple_of(group * chunk, chunk), chunk)]
            pltpu.make_async_copy(view, view, s["page_sem"].at[group]).wait()

        for c in range(groups):
            issue(jnp.int32(c))

        sublane = lax.broadcasted_iota(I32, (SUB, LANES), 0)
        lane = lax.broadcasted_iota(I32, (SUB, LANES), 1)
        # Selectors: group sublane of row r holds its weights at columns
        # r * 32 .. r * 32 + 31 (BF16, [8, R * 32] per request).
        for local in range(rpg):
            b = first_request + local
            t0 = jnp.minimum(b * rpr, spec.rows - rpr)
            tiles = []
            for tile in range(-(-spec.lhs_rows // LANES)):
                acc = jnp.zeros((SUB, LANES), F32)
                for r in range(tile * 4, min(rpr, tile * 4 + 4)):
                    w = jnp.broadcast_to(
                        s["weights"][pl.ds(t0 + r, 1), :], (SUB, LANES)
                    )
                    w = pltpu.roll(w, (r % 4) * HEADS, 1) if r % 4 else w
                    mine = (lane // HEADS == r % 4) & (sublane == local * rpr + r)
                    acc = jnp.where(mine, w, acc)
                tiles.append(acc)
            wide = jnp.concatenate(tiles, axis=1) if len(tiles) > 1 else tiles[0]
            s["sel"][local] = wide[:, : spec.lhs_rows].astype(BF16)
            if spec.head_sum == "vpu":
                # Row r * 32 + h holds w[t0 + r, h] on every lane (BF16 value).
                for r in range(rpr):
                    w = s["weights"][pl.ds(t0 + r, 1), :]
                    w = w.astype(BF16).astype(F32)
                    for h in range(HEADS):
                        s["wcol"][local, r * HEADS + h : r * HEADS + h + 1, :] = (
                            jnp.broadcast_to(w[:, h : h + 1], (1, LANES))
                        )

        def patch(local, first_page, base):
            """Write this step's keys of request ``local`` that land in the
            chunk's pages into their staged tiles (``first_page`` is the
            chunk's page in this rank's range)."""
            b = first_request + local
            start_page = bases[0]
            for i in range(1, rpg):
                start_page = jnp.where(local == i, bases[i], start_page)
            first_page = start_page + first_page  # in request pages
            for r in range(rpr):
                t = jnp.minimum(b * rpr + r, spec.rows - 1)
                _, emits, record = self._row_info(t)
                page = record // spec.page_size
                hit = (
                    emits
                    & (b < spec.requests)
                    & (page >= first_page)
                    & (page < first_page + chunk)
                )

                @pl.when(hit)
                def _(t=t, record=record, page=page, first_page=first_page):
                    slot = base + page - first_page
                    # This step's key column: the step row's, or the local
                    # row's when the inputs are the owned rows.
                    g = t if spec.owned_inputs else jnp.maximum(self._step_row(t), 0)
                    start = pl.multiple_of(g // LANES * LANES, LANES)
                    tile = refs.new_keys[:, pl.ds(start, LANES)]
                    column = lane_gather(tile, jnp.full((LANES,), g % LANES, I32))
                    part = (record % spec.page_size) // PAGE_RECORDS
                    hit_lane = (
                        lax.broadcasted_iota(I32, (KEY_FIELDS, LANES), 1)
                        == record % LANES
                    )
                    for p_ in range(parts):

                        @pl.when(part == p_)
                        def _(p_=p_):
                            fields = pl.ds(p_, KEY_FIELDS, stride=parts)
                            s["pages"][slot, fields, :] = jnp.where(
                                hit_lane,
                                column[:KEY_FIELDS],
                                s["pages"][slot, fields, :],
                            )

        block_end = lane % CAND_BLOCK == CAND_BLOCK - 1
        scale_row = (KEY_FIELDS - 1) * parts

        def body(c, carry, steady=False, piece=None):
            local, first_page, count = owners[c], firsts[c], lives[c]
            group = lax.rem(c, groups)
            slots = [group * chunk + j for j in range(chunk)]
            live = [count > j for j in range(chunk)]
            wait(c)
            patch(local, first_page, group * chunk)
            b = first_request + local
            lhs = s["q8"][
                pl.ds(pl.multiple_of(b * spec.lhs_rows, 32), spec.lhs_rows), :
            ]
            tiles = [(j, part) for j in range(chunk) for part in range(parts)]
            words = jnp.concatenate(
                [
                    s["pages"][slots[j], pl.ds(part, KEY_FIELDS - 1, stride=parts), :]
                    for j, part in tiles
                ],
                axis=1,
            )
            logits = dot_f32(lhs, pltpu.bitcast(words, FP8))
            relu = jnp.maximum(logits.astype(BF16), jnp.bfloat16(0))
            if spec.head_sum == "mxu":
                summed = dot_f32(s["sel"][local], relu)
            else:
                wcol = s["wcol"][local]
                pieces = []
                for i in range(len(tiles)):
                    prod = relu[:, i * LANES : (i + 1) * LANES].astype(F32) * wcol
                    rows = []
                    for r in range(rpr):
                        p_ = prod[r * HEADS : (r + 1) * HEADS]
                        slab = (p_[0:8] + p_[8:16]) + (p_[16:24] + p_[24:32])
                        rows.append(jnp.sum(slab, axis=0, keepdims=True))
                    if rpr == 1:
                        pieces.append(jnp.broadcast_to(rows[0], (SUB, LANES)))
                    else:
                        block = jnp.zeros((SUB, LANES), F32)
                        for r, row in enumerate(rows):
                            block = jnp.where(sublane == local * rpr + r, row, block)
                        pieces.append(block)
                summed = (
                    jnp.concatenate(pieces, axis=1) if len(pieces) > 1 else pieces[0]
                )
            key_scales = jnp.concatenate(
                [
                    lax.bitcast_convert_type(
                        s["pages"][slots[j], pl.ds(scale_row + part, 1), :], F32
                    )
                    for j, part in tiles
                ],
                axis=1,
            )
            scores = summed * key_scales
            rows_mask = (sublane >= local * rpr) & (sublane < (local + 1) * rpr)
            # One basic block for all parts (no per-part branch), so their
            # lane-roll chains overlap: dead pages clamp to the last window and
            # write back what they read.
            last_window = spec.piece_columns // LANES - 1
            prefix = spec.prefix_columns // LANES  # windows ahead of the span
            in_piece = first_page
            if piece is not None:
                in_piece = first_page - piece * spec.piece_pages
            for i, (j, part) in enumerate(tiles):
                piece_ = scores[:, i * LANES : (i + 1) * LANES]
                v = jnp.minimum(prefix + (in_piece + j) * parts + part, last_window)
                write = rows_mask & live[j]
                window_rows = pl.ds(pl.multiple_of(v * SUB, SUB), SUB)
                if spec.kind == "consume":
                    # Layer 20's mask marks block b at column 8b + 7: spread
                    # it over the block's 8 columns (lanes i .. i + 7).
                    m = s["mask"][window_rows, :]
                    for shift in (1, 2, 4):
                        m = m | pltpu.roll(m, LANES - shift, 1)
                    keep = (m != 0) | jnp.logical_not(self.use_mask)
                    piece_ = jnp.where(keep, piece_, -jnp.inf)
                bits = lax.bitcast_convert_type(piece_, I32)
                window = s["scores"].at[window_rows, :]
                window[...] = jnp.where(write, bits, window[...])
                if spec.kind == "publish":
                    # Block maxima at the block's last column.
                    peak = piece_
                    for shift in (1, 2, 4):
                        peak = jnp.maximum(peak, pltpu.roll(peak, shift, 1))
                    peak = jnp.where(block_end, peak, -jnp.inf)
                    target = s["blocks"].at[window_rows, :]
                    target[...] = jnp.where(
                        write, lax.bitcast_convert_type(peak, I32), target[...]
                    )

            (issue_now if steady else issue)(c + groups)
            return carry

        # Steady loop: the next chunk always exists, so its DMAs issue without
        # a branch (they can share bundles with the vector work); the last
        # ``groups`` chunks issue nothing.
        zeros = jnp.zeros((SUB, LANES), I32)
        if spec.pieces == 1:
            steady = jnp.maximum(total - groups, 0)
            carry = lax.fori_loop(
                0, steady, functools.partial(body, steady=True), zeros
            )
            carry = lax.fori_loop(steady, total, body, carry)
        else:
            # Piece by piece (the page ring runs on across pieces); each piece's
            # selection runs after its last chunk, its next mask streams in
            # behind it (consumers).
            self.row_bases = row_bases
            self.last_local = last_local
            self.global_visible = global_visible
            self.visible_rows = visible_rows
            starts = self._starts(g)
            consume = spec.kind == "consume"
            if consume:
                pl.when(self.prefetch & (used > 0))(
                    lambda: self._piece_mask(g, 0).start()
                )

            self._list_reset()

            def piece_loop(p, carry):
                start, end = starts[p], starts[p + 1]
                if consume:
                    pl.when(self.prefetch)(lambda: self._piece_mask(g, p).wait())
                split = jnp.clip(total - groups, start, end)
                carry = lax.fori_loop(
                    start, split, functools.partial(body, steady=True, piece=p), carry
                )
                carry = lax.fori_loop(
                    split, end, functools.partial(body, piece=p), carry
                )
                if consume:
                    pl.when(self.prefetch & (p + 1 < used))(
                        lambda: self._piece_mask(g, p + 1).start()
                    )
                self._piece_done(g, p)
                return carry

            carry = lax.fori_loop(0, used, piece_loop, zeros)
        self.row_bases = row_bases
        self.last_local = last_local
        self.global_visible = global_visible
        return visible_rows

    # -- pieces (spans scored piece by piece) -------------------------------

    def _tables(self, g):
        """Group ``g``'s flat page tables: (pool row of every virtual page,
        chunk owner, first page, live pages)."""
        spec, s = self.spec, self.scratch
        names = ("addr", "chunk_owner", "chunk_first", "chunk_live")
        refs = [s[spec.table_prefix + n] for n in names]
        if not spec.step_tables:
            return refs
        vp, vc = spec.virtual_pages, spec.virtual_chunks
        return [ref.at[pl.ds(g * n, n)] for ref, n in zip(refs, (vp, vc, vc, vc))]

    def _starts(self, g):
        starts = self.scratch[self.spec.table_prefix + "piece_start"]
        if not self.spec.step_tables:
            return starts
        n = self.spec.pieces + 1
        return starts.at[pl.ds(g * n, n)]

    def _page_row(self, row, fill: bool = False):
        """A page's pool row with the layer's page offset, which tables that
        serve several layers (``step_tables``) leave out."""
        if fill == self.spec.step_tables:
            return row
        return self.refs.page_offset + row

    def _fill_pieces(self, g, pages, bases):
        """The flat tables piece-major: piece ``p`` lists every request's
        pages of that piece, each padded to whole chunks; ``piece_start[p]``
        is its first chunk. Returns (chunks, pieces with chunks)."""
        spec, refs, s = self.spec, self.refs, self.scratch
        rpg, chunk, span = spec.requests_per_group, spec.chunk_pages, spec.piece_pages
        addr, owners, firsts, lives = self._tables(g)
        starts = self._starts(g)
        stride = refs.page_stride or spec.page_rows

        def piece(p, carry):
            first, used = carry
            starts[p] = first
            next_chunk = first
            for local in range(rpg):
                count = jnp.clip(pages[local] - p * span, 0, span)

                def fill(i, c, local=local, first_chunk=next_chunk, count=count):
                    k = p * span + i  # the page in this rank's range
                    page = jnp.where(
                        k < pages[local],
                        jnp.minimum(bases[local] + k, spec.max_pages - 1),
                        bases[local],
                    )
                    addr[first_chunk * chunk + i] = self._page_row(
                        s["table"][local, page] * stride, fill=True
                    )

                    @pl.when(i % chunk == 0)
                    def _():
                        owners[first_chunk + i // chunk] = local
                        firsts[first_chunk + i // chunk] = k
                        # Pages of this piece only (a piece need not be
                        # whole chunks).
                        lives[first_chunk + i // chunk] = jnp.minimum(count - i, chunk)

                    return c

                chunks = (count + chunk - 1) // chunk
                _when(
                    self.fill_tables,
                    functools.partial(lax.fori_loop, 0, chunks * chunk, fill, 0),
                )
                next_chunk = next_chunk + chunks
            return next_chunk, jnp.where(next_chunk > first, p + 1, used)

        total, used = lax.fori_loop(0, spec.pieces, piece, (jnp.int32(0), jnp.int32(0)))
        starts[spec.pieces] = total
        return total, used

    def _piece_rows_of(self, p):
        rows = self.spec.piece_rows
        return pl.ds(pl.multiple_of(p * rows, SUB), rows)

    def _piece_mask(self, g, p):
        """Consumers: piece ``p`` of layer 20's mask of group ``g``."""
        s = self.scratch
        return pltpu.make_async_copy(
            self.refs.mask_in.at[g, self._piece_rows_of(p)],
            s["mask"],
            s["mask_sem"].at[0],
        )

    def _piece_lens(self, values, p):
        """Each row's columns of piece ``p``'s buffer (the prefix, then the
        row's records in the piece; lane-broadcast) and the longest."""
        spec = self.spec
        span, prefix = spec.piece_span, spec.prefix_columns
        clipped = [prefix + jnp.clip(v - p * span, 0, span) for v in values]
        longest = clipped[0]
        for v in clipped[1:]:
            longest = jnp.maximum(longest, v)
        return self._lens_vector(clipped), longest

    def _piece_done(self, g, p):
        """After piece ``p``'s last chunk: the top-512 of the running list
        and the piece (layer 20: also the top-2048 of the block maxima) becomes
        the running list."""
        spec, refs, s = self.spec, self.refs, self.scratch
        if refs.scores_out is not None:
            copy = pltpu.make_async_copy(
                s["scores"],
                refs.scores_out.at[g, self._piece_rows_of(p)],
                s["row_sem"].at[0],
            )
            copy.start()
            copy.wait()
        lens, longest = self._piece_lens(self.visible_rows, p)
        self._prefix_store("m", s["scores"], TOPK)
        s["scores_copy"][...] = s["scores"][...]
        topk_group(
            s["scores"],
            lens,
            (longest + topk.SCAN_ALIGN - 1) >> 13,
            s["ids"],
            s["topk"],
            k=TOPK,
            values=(s["scores_copy"], s["vals"]),
            live_rows=self.spec.group_rows,
        )
        self._list_update("m", p, s["ids"][...], s["vals"][:, :TOPK], TOPK)
        if spec.kind == "publish":
            pl.when(self.needed)(lambda: self._piece_blocks(g, p))

    def _piece_blocks(self, g, p):
        """Layer 20's piece ``p``: the newest block forced, the block maxima
        staged in the group's HBM mask slot (the mask pass reads them back),
        the top-2048 of the running list and the maxima the new running list."""
        spec, refs, s = self.spec, self.refs, self.scratch
        cols, span, prefix = spec.piece_columns, spec.piece_span, spec.prefix_columns
        sublane = lax.broadcasted_iota(I32, (SUB, LANES), 0)
        lane = lax.broadcasted_iota(I32, (SUB, LANES), 1)
        dcp = spec.mode == "dcp"
        lengths = [(v + CAND_BLOCK - 1) // CAND_BLOCK for v in self.visible_rows]
        for i, length in enumerate(lengths):
            # The newest block's last column in this piece's buffer.
            column = prefix + length * CAND_BLOCK - 1 - p * span
            owns = (
                self.last_local[i]
                if dcp and i < len(self.last_local)
                else jnp.bool_(not dcp)
            )

            @pl.when((length > 0) & owns & (column >= prefix) & (column < cols))
            def _(i=i, column=column):
                start = pl.multiple_of(column // LANES * SUB, SUB)
                window = s["blocks"].at[pl.ds(start, SUB), :]
                hit = (sublane == i) & (lane == column % LANES)
                window[...] = jnp.where(hit, POS_INF_BITS, window[...])

        ends, longest = self._piece_lens([length * CAND_BLOCK for length in lengths], p)
        s["blocks_copy"][...] = s["blocks"][...]
        stage = pltpu.make_async_copy(
            s["blocks_copy"],
            refs.mask.at[g, self._piece_rows_of(p)],
            s["mask_sem"].at[0],
        )
        stage.start()
        self._prefix_store("m2", s["blocks"], CAND_BLOCKS)
        # The values' source holds the same prefix (after the staging copy
        # left, whose prefix windows the mask pass never reads).
        stage.wait()
        self._prefix_store("m2", s["blocks_copy"], CAND_BLOCKS)
        topk_group(
            s["blocks"],
            ends,
            (longest + topk.SCAN_ALIGN - 1) >> 13,
            s["cand"],
            s["topk"],
            k=CAND_BLOCKS,
            values=(s["blocks_copy"], s["vals"]),
            live_rows=self.spec.group_rows,
        )
        self._list_update("m2", p, s["cand"][...], s["vals"][...], CAND_BLOCKS)

    def _list_reset(self):
        """Empty running lists (ids -1, keys -inf) before a group's pieces."""
        s = self.scratch
        names = ["m"] + (["m2"] if self.spec.kind == "publish" else [])
        for name in names:
            s[f"{name}_keys"][...] = jnp.full(
                s[f"{name}_keys"].shape, NEG_INF_BITS, I32
            )
            s[f"{name}_ids"][...] = jnp.full(s[f"{name}_ids"].shape, -1, I32)

    def _prefix_store(self, name, buf, k):
        """The running list's score bits into the prefix columns of a piece
        buffer (columns 0 .. k-1 in list order; the rest of the prefix -inf)."""
        prefix = self.spec.prefix_columns
        keys = self.scratch[f"{name}_keys"][...]
        for w in range(prefix // LANES):
            rows = slice(w * SUB, (w + 1) * SUB)
            if w * LANES < k:
                buf[rows, :] = keys[:, w * LANES : (w + 1) * LANES]
            else:
                buf[rows, :] = jnp.full((SUB, LANES), NEG_INF_BITS, I32)

    def _list_update(self, name, p, cols, keys, k):
        """A piece's top-k (buffer columns ``cols`` [8, k] ascending with a
        -1 suffix, their bits ``keys``) as the new running list: prefix
        columns are earlier list entries (their ids), the rest span ids. The
        prefix ids are below the piece's and ascending, so the top-k's
        lowest-column tie rule is the lowest-id rule: the running list is
        exactly the top-k of every record scored so far."""
        spec, s = self.spec, self.scratch
        prefix = spec.prefix_columns
        idents = s[f"{name}_ids"]
        earlier = self._lookup(
            lambda v: self._vreg(idents, v),
            k // LANES,
            jnp.where(cols < k, cols, -1),
            bounded=True,
        )
        ids = jnp.where(
            cols < 0,
            -1,
            jnp.where(cols < prefix, earlier, cols - prefix + p * spec.piece_span),
        )
        s[f"{name}_keys"][...] = jnp.where(cols < 0, NEG_INF_BITS, keys)
        for w in range(k // LANES):
            idents[w * SUB : (w + 1) * SUB, :] = ids[:, w * LANES : (w + 1) * LANES]

    def _list(self, name, k):
        """The running list: (span ids [8, k] ascending, -1 suffix; bits)."""
        s = self.scratch
        idents = s[f"{name}_ids"]
        ids = jnp.concatenate(
            [idents[w * SUB : (w + 1) * SUB, :] for w in range(k // LANES)], axis=1
        )
        return ids, s[f"{name}_keys"][...]

    def _mask_pass(self, g, sel, ends, longest, *, whole_scans):
        """Layer 20's mask of group ``g`` from its maxima staged in HBM, piece
        by piece: ``sel(keys, column)`` picks the members; block ends below
        each row's ``ends`` only. ``whole_scans`` writes whole 8192-column
        scans (as the top-k's mask), else whole 128-column windows."""
        spec, refs, s = self.spec, self.refs, self.scratch
        span, prefix = spec.piece_span, spec.prefix_columns // LANES
        lane = lax.broadcasted_iota(I32, (SUB, LANES), 1)
        block_end = lane % CAND_BLOCK == CAND_BLOCK - 1
        # Whole scans as the top-k writes them, inside the piece's windows.
        grain = topk.SCAN_ALIGN if whole_scans else LANES
        last = spec.piece_columns // LANES - prefix

        def piece(p, carry):
            rows = self._piece_rows_of(p)
            stage = pltpu.make_async_copy(
                refs.mask.at[g, rows], s["blocks_copy"], s["mask_sem"].at[0]
            )
            stage.start()
            stage.wait()
            rel = jnp.clip(longest - p * span, 0, span)

            def member(v, c):
                w = prefix + v
                key = topk.monotone_key(self._vreg(s["blocks_copy"], w))
                col = p * span + v * LANES + lane
                window = s["mask"].at[pl.ds(pl.multiple_of(w * SUB, SUB), SUB), :]
                window[...] = (block_end & (col < ends) & sel(key, col)).astype(I32)
                return c

            windows = (rel + grain - 1) // grain * (grain // LANES)
            lax.fori_loop(0, jnp.minimum(windows, last), member, 0)
            copy = pltpu.make_async_copy(
                s["mask"], refs.mask.at[g, rows], s["mask_sem"].at[0]
            )
            copy.start()
            copy.wait()
            return carry

        lax.fori_loop(0, (longest + span - 1) // span, piece, 0)

    def _threshold(self, cols, keys):
        """(key T, tie cut) of a selection [8, K] (columns -1 suffix, score
        bits): its smallest key and the largest column holding it; members
        are keys above T and keys equal to T at columns up to the cut."""
        valid = cols >= 0
        key = topk.monotone_key(keys)
        int_max = jnp.int32(np.iinfo(np.int32).max)
        t = jnp.min(jnp.where(valid, key, int_max), axis=1, keepdims=True)
        cut = jnp.max(jnp.where(valid & (key == t), cols, -1), axis=1, keepdims=True)
        return t, cut

    def _publish_pieces(self, g, visible, short, bases):
        """Layer 20 after the pieces: the merged top-2048; replicated / dp /
        rows: the mask from its threshold; dcp: the local list for the
        candidate gather (as :meth:`_publish`)."""
        spec, refs, s = self.spec, self.refs, self.scratch
        dcp = spec.mode == "dcp"
        block_lens = [(v + CAND_BLOCK - 1) // CAND_BLOCK for v in visible]
        lane = lax.broadcasted_iota(I32, (SUB, LANES), 1)
        needed = self.needed
        ends = [length * CAND_BLOCK for length in block_lens]
        longest = ends[0]
        for end in ends[1:]:
            longest = jnp.maximum(longest, end)

        @pl.when(needed)
        def _():
            cols, keys = self._list("m2", CAND_BLOCKS)
            if dcp:
                self._local_payload(g, cols, keys, bases, s["payload2"], shift=3)
                rows = pl.ds(pl.multiple_of(g * SUB, SUB), SUB)
                s["cand_base"][rows, :] = jnp.where(
                    lane == 0, self._lens_vector(bases), self._lens_vector(ends)
                )
                s["cand_end"][g] = longest
                return
            t, cut = self._threshold(cols, keys)
            self._mask_pass(
                g,
                lambda key, col: (key > t) | ((key == t) & (col <= cut)),
                self._lens_vector(ends),
                longest,
                whole_scans=True,
            )
            if spec.emit_candidates:
                # Selected columns are 8b + 7 (ascending); -1 stays -1.
                s["cand"][...] = jnp.where(cols < 0, -1, cols >> 3)

        if spec.emit_candidates:
            cand_lane = lax.broadcasted_iota(I32, (SUB, CAND_BLOCKS), 1)
            counts = self._lens_vector(
                [(v + CAND_BLOCK - 1) // CAND_BLOCK for v in self.global_visible]
                if dcp
                else block_lens
            )[:, :1]

            @pl.when(jnp.logical_not(needed))
            def _():
                s["cand"][...] = jnp.where(
                    (cand_lane < counts) & jnp.logical_not(short), cand_lane, -1
                )
                if dcp:
                    self._copy_rows(g, s["cand"], refs.candidates)

            if not dcp:
                self._copy_rows(g, s["cand"], refs.candidates)

    def _lens_vector(self, values):
        sublane = lax.broadcasted_iota(I32, (SUB, LANES), 0)
        out = jnp.zeros((SUB, LANES), I32)
        for i, v in enumerate(values):
            out = jnp.where(sublane == i, v, out)
        return out

    def _copy_rows(self, g, src, dst):
        """Group rows of ``src`` [8, w] -> their step rows of ``dst``."""
        spec, s = self.spec, self.scratch
        rpg, rpr = spec.requests_per_group, spec.rows_per_request
        if spec.owner_ids:  # the owner's rows of request g, in owner order
            g = jnp.asarray(g, I32)
            mine = (g % spec.ranks == self.rank) & (g < spec.requests)
            first = (g // spec.ranks) * rpr
            copies = [
                pltpu.make_async_copy(
                    src.at[pl.ds(r, 1)],
                    dst.at[pl.ds(first + r, 1)],
                    s["row_sem"].at[0],
                )
                for r in range(rpr)
            ]
            for copy in copies:
                pl.when(mine)(copy.start)
            for copy in copies:
                pl.when(mine)(copy.wait)
            return
        if rpg * rpr == SUB:  # groups are aligned blocks of 8 step rows
            dst[pl.ds(pl.multiple_of(g * SUB, SUB), SUB), :] = src[...]
            return
        copies = []
        for local in range(rpg):
            for r in range(rpr):
                t = (g * rpg + local) * rpr + r
                row = local * rpr + r
                copies.append(
                    (
                        t,
                        pltpu.make_async_copy(
                            src.at[pl.ds(row, 1)],
                            dst.at[pl.ds(jnp.minimum(t, spec.rows - 1), 1)],
                            s["row_sem"].at[0],
                        ),
                    )
                )
        for t, copy in copies:
            pl.when(t < spec.requests * rpr)(copy.start)
        for t, copy in copies:
            pl.when(t < spec.requests * rpr)(copy.wait)

    def _in_team(self, g):
        """dcp: whether this rank's team scores group ``g``."""
        return self.team == jnp.asarray(g, I32) % self.spec.teams

    def _team_rank(self, g, m):
        """dcp: rank ``m`` of group ``g``'s team."""
        return jnp.asarray(g, I32) % self.spec.teams * self.spec.span + m

    def _each_group(self, fn) -> None:
        """``fn(g)`` for every group this rank scores (dcp teams: its team's)."""
        spec = self.spec
        if spec.teams == 1:
            pl.loop(0, spec.groups)(fn)
            return

        @pl.loop(0, spec.team_groups)
        def _(i):
            g = self.team + i * spec.teams
            pl.when(g < spec.groups)(lambda: fn(g))

    def _to_owners(self, prefix, payload, slot):
        """owner_ids: group g's payload rows [8g, 8g + 8) to its owner rank
        g % ranks, at rows 8 (g // ranks) of the owner's inbox block of this
        rank (dcp teams: from the ranks of g's team only); waits for the lists
        of this rank's groups and for its sends. Returns the inbox [ranks,
        owned_groups * 8, lanes] (rank-major)."""
        spec, s, rank = self.spec, self.scratch, self.rank
        inbox = s[prefix + "inbox"]

        def remote(g):
            return pltpu.make_async_remote_copy(
                src_ref=payload.at[pl.ds(g * SUB, SUB)],
                dst_ref=inbox.at[slot, rank, pl.ds(g // spec.ranks * SUB, SUB)],
                send_sem=s[prefix + "send_sem"].at[slot],
                recv_sem=s[prefix + "recv_sem"].at[slot],
                device_id=(g % spec.ranks,),
                device_id_type=pl.DeviceIdType.MESH,
            )

        def mine(g):
            return jnp.asarray(g % spec.ranks, I32) == rank

        def sends(g):
            return jnp.logical_not(mine(g)) & self._in_team(g)

        for g in range(spec.groups):
            local = g // spec.ranks

            @pl.when(mine(g) & self._in_team(g))
            def _(g=g, local=local):
                own = inbox.at[slot, rank]
                own[local * SUB : (local + 1) * SUB, :] = payload[
                    g * SUB : (g + 1) * SUB, :
                ]

            pl.when(sends(g))(remote(g).start)
        for local in range(spec.owned_groups):
            g = rank + local * spec.ranks
            for m in range(spec.span):
                pl.when((g < spec.groups) & (self._team_rank(g, m) != rank))(
                    remote(0).wait_recv
                )

        for g in range(spec.groups):
            pl.when(sends(g))(remote(g).wait_send)
        return inbox.at[slot]

    def _gather(self, prefix, spec_):
        refs = {
            k[len(prefix) :]: v for k, v in self.scratch.items() if k.startswith(prefix)
        }
        return collectives.AllGather(spec_, refs, self.rank)

    def _lookup(self, src, nsrc, cols, bounded=False):
        """``src`` columns at ``cols`` per row: ``src(v)`` is the [8, 128]
        int32 vreg of columns 128v .. 128v + 127; ``cols`` [8, K] ascending
        per row with a -1 suffix (-1 -> 0). ``bounded``: each 128-output tile
        loops over only the source vregs its columns span (one vector-to-SMEM
        copy of the ranges; the top-k's table scratch, free after it)."""
        tiles = cols.shape[1] // LANES
        tab_v, tab_s, sem = self.scratch["topk"][6:9]
        if bounded:
            lane = lax.broadcasted_iota(I32, (SUB, LANES), 1)
            tab = jnp.zeros((SUB, LANES), I32)
            for o in range(tiles):
                c = cols[:, o * LANES : (o + 1) * LANES]
                v = jnp.where(c >= 0, c >> 7, np.iinfo(np.int32).max)
                first = jnp.min(
                    jnp.min(v, axis=1, keepdims=True), axis=0, keepdims=True
                )
                last = jnp.max(
                    jnp.max(c >> 7, axis=1, keepdims=True), axis=0, keepdims=True
                )
                tab = jnp.where(lane == 2 * o, first, tab)
                tab = jnp.where(lane == 2 * o + 1, last + 1, tab)
            tab_v[...] = tab
            copy = pltpu.make_async_copy(tab_v, tab_s, sem)
            copy.start()
            copy.wait()
        out = []
        for o in range(tiles):
            c = jnp.maximum(cols[:, o * LANES : (o + 1) * LANES], 0)
            hi, lo = c >> 7, c & (LANES - 1)

            def body(v, acc, hi=hi, lo=lo):
                vals = jnp.take_along_axis(src(v), lo, axis=1, mode="promise_in_bounds")
                return jnp.where(hi == v, vals, acc)

            start, stop = jnp.int32(0), nsrc
            if bounded:
                stop = jnp.minimum(tab_s[0, 2 * o + 1], nsrc)
                start = jnp.minimum(tab_s[0, 2 * o], stop)
            out.append(lax.fori_loop(start, stop, body, jnp.zeros((SUB, LANES), I32)))
        return jnp.concatenate(out, axis=1) if len(out) > 1 else out[0]

    def _vreg(self, ref, v):
        return ref[pl.ds(pl.multiple_of(v * SUB, SUB), SUB), :]

    def select(self, slot=0):
        """Score and select for every group; write ``ids`` (and publication).
        ``slot`` alternates the all-gather buffers between calls."""
        spec, refs, s = self.spec, self.refs, self.scratch
        # The short-context rule is batch-wide: every step row counts.
        longest = jnp.int32(0)
        for t in range(spec.input_rows):
            visible, _, _ = self._row_info(t, step=True)
            longest = jnp.maximum(longest, visible)
        short = longest <= TOPK
        # Candidates restrict only rows with more than 2048 visible blocks;
        # below that every visible block is a candidate (no mask needed).
        self.use_mask = longest > CAND_BLOCKS * CAND_BLOCK
        ids_lane = lax.broadcasted_iota(I32, (SUB, TOPK), 1)
        dcp = spec.mode == "dcp"
        ids_out = s["ids_local"] if spec.mode == "rows" else refs.ids
        # Padding rows (past the last whole request) select nothing.
        if (
            spec.mode == "rows"
            or spec.owner_ids
            or spec.requests * spec.rows_per_request < spec.rows
            or spec.groups * spec.requests_per_group < spec.requests
        ):
            refs.ids[...] = jnp.full(refs.ids.shape, -1, I32)
            if spec.kind == "publish" and spec.emit_candidates:
                refs.candidates[...] = jnp.full(refs.candidates.shape, -1, I32)

        # Consumers: group g + 1's layer-20 mask streams in behind group g's
        # selection (only the scoring reads it).
        prefetch = self.use_mask & jnp.logical_not(short)
        self.prefetch = self.needed = prefetch
        pieces = spec.pieces > 1  # piece masks stream inside the scoring

        def mask_in(g):
            return pltpu.make_async_copy(
                refs.mask_in.at[g], s["mask"], s["mask_sem"].at[0]
            )

        # dcp teams: this rank scores groups team, team + teams, ..
        first = self.team if spec.teams > 1 else 0
        if spec.kind == "consume" and not pieces:
            pl.when(prefetch & (first < spec.groups))(lambda: mask_in(first).start())

        def group(g, carry):
            if spec.kind == "consume" and not pieces:
                pl.when(prefetch)(lambda: mask_in(g).wait())

            visible = self._score_group(g, short)
            if spec.kind == "consume" and not pieces:
                nxt = g + spec.teams
                pl.when(prefetch & (nxt < spec.groups))(lambda: mask_in(nxt).start())
            if refs.scores_out is not None and not pieces:
                copy = pltpu.make_async_copy(
                    s["scores"], refs.scores_out.at[g], s["row_sem"].at[0]
                )
                copy.start()
                copy.wait()
            visible = visible + [jnp.int32(0)] * (SUB - len(visible))
            bases = self.row_bases + [jnp.int32(0)] * (SUB - len(self.row_bases))
            lens = self._lens_vector(visible)
            longest_group = visible[0]
            for v in visible[1:]:
                longest_group = jnp.maximum(longest_group, v)
            # Global visible lengths for the short rule.
            full = self._lens_vector(self.global_visible) if dcp else lens

            @pl.when(short)
            def _():
                s["ids"][...] = jnp.where(ids_lane < full[:, :1], ids_lane, -1)
                if dcp:
                    self._copy_rows(g, s["ids"], refs.ids)

            if pieces:

                @pl.when(jnp.logical_not(short))
                def _():
                    cols, keys = self._list("m", TOPK)
                    if dcp:
                        self._local_payload(g, cols, keys, bases, s["payload"], 0)
                    else:
                        s["ids"][...] = cols

            if not pieces:

                @pl.when(jnp.logical_not(short))
                def _():
                    if dcp:
                        n = s["scores"].shape[0]
                        s["scores_copy"][...] = s["scores"][pl.ds(0, n), :]
                    nblk = (longest_group + topk.SCAN_ALIGN - 1) >> 13
                    topk_group(
                        s["scores"],
                        lens,
                        nblk,
                        s["ids"],
                        s["topk"],
                        k=TOPK,
                        values=(s["scores_copy"], s["vals"]) if dcp else None,
                        live_rows=self.spec.group_rows,
                    )
                    if dcp:
                        self._local_payload(
                            g,
                            s["ids"][...],
                            s["vals"][:, :TOPK],
                            bases,
                            s["payload"],
                            shift=0,
                        )

            if not dcp:
                self._copy_rows(g, s["ids"], ids_out)
            if spec.kind == "publish":
                if pieces:
                    self._publish_pieces(g, visible, short, bases)
                else:
                    self._publish(g, visible, short, bases)
            return carry

        def short_ids(g):
            """dcp teams, short batch: every group's ids (all visible)."""
            rpg, rpr = spec.requests_per_group, spec.rows_per_request
            visible = []
            for local in range(rpg):
                b = g * rpg + local
                for r in range(rpr):
                    v, _, _ = self._row_info(jnp.minimum(b * rpr + r, spec.rows - 1))
                    visible.append(jnp.where(b < spec.requests, v, 0))
            visible += [jnp.int32(0)] * (SUB - len(visible))
            full = self._lens_vector(visible)
            s["ids"][...] = jnp.where(ids_lane < full[:, :1], ids_lane, -1)
            self._copy_rows(g, s["ids"], refs.ids)

        if spec.teams > 1:
            # A short batch needs no scores (nor candidates): every rank
            # writes every group's ids; else each rank scores its team's.
            pl.when(short)(lambda: pl.loop(0, spec.groups)(short_ids))

            def scored(g):
                group(g, 0)

            pl.when(jnp.logical_not(short))(lambda: self._each_group(scored))

        else:
            lax.fori_loop(0, spec.groups, group, 0)
        if spec.kind == "publish" and not dcp and not pieces:
            # The last group's mask write (each group waits for the previous).
            pl.when(prefetch)(lambda: self._mask_out(0).wait())
        if dcp:

            @pl.when(jnp.logical_not(short))
            def _():
                self._merge_ids(slot)
                if spec.kind == "publish":

                    @pl.when(self.use_mask)
                    def _():
                        self._merge_candidates(slot)

        if spec.mode == "rows":
            self._scatter_rows(slot)

    def _local_payload(self, g, cols, keys, bases, payload, shift):
        """This rank's selected (key bits, global id) pairs of group ``g``:
        local columns ``cols`` [8, K] and their key bits ``keys`` (from the
        top-k) into ``payload`` rows 8g .. 8g + 7 (keys in lanes 0..K-1, ids in
        K..2K-1; -1 / -inf where none). Global id = (column + row base) >> shift."""
        k = cols.shape[1]
        base = self._lens_vector(bases)[:, :1]
        none = cols < 0
        rows = pl.ds(pl.multiple_of(g * SUB, SUB), SUB)
        payload[rows, pl.ds(0, k)] = jnp.where(none, NEG_INF_BITS, keys)
        payload[rows, pl.ds(k, k)] = jnp.where(none, -1, (cols + base) >> shift)

    def _merged(self, gathered, block, per_rank, dsts, g):
        """Copy group ``g``'s lists (rows block ``block`` of ``gathered``
        [ranks, rows, lanes], from the ranks of g's team in rank order: keys,
        then ids) into the vreg-major buffers ``dsts`` (``None`` skips that
        list). The lane offsets into ``gathered`` are static: a dynamic lane
        offset is far slower to load than the dynamic sublane offsets the
        lookups use."""
        tiles = per_rank // LANES
        rows = pl.ds(pl.multiple_of(block * SUB, SUB), SUB)
        for v in range(self.spec.span * tiles):
            m, lane0 = v // tiles, (v % tiles) * LANES
            source = gathered.at[self._team_rank(g, m)]
            for half, dst in enumerate(dsts):
                if dst is not None:
                    dst[v * SUB : (v + 1) * SUB] = source[
                        rows, pl.ds(lane0 + half * per_rank, LANES)
                    ]

    def _merge_ids(self, slot):
        """dcp: gather every rank's local top-512 and take the exact global
        top-512. The rank-major concatenation of the ascending local lists is
        ascending in global id (a team's ranks own contiguous ranges), so the
        top-k's lowest-column tie rule is the stock lowest-id rule."""
        spec, refs, s = self.spec, self.refs, self.scratch
        if spec.owner_ids:
            gathered = self._to_owners("ag_", s["payload"], slot)
        else:
            gathered = self._gather("ag_", spec.id_gather_spec())(
                s["payload"][...], slot
            )
        columns = spec.span * TOPK
        nsrc = columns // LANES
        lens = jnp.full((SUB, LANES), columns, I32)

        def merge(block, g):
            """Group g's lists at row block ``block`` of ``gathered``."""
            self._merged(gathered, block, TOPK, (s["merged"], s["scores_copy"]), g)
            topk_group(
                s["merged"],
                lens,
                (columns + topk.SCAN_ALIGN - 1) >> 13,
                s["ids"],
                s["topk"],
                k=TOPK,
                live_rows=self.spec.group_rows,
            )
            cols = s["ids"][...]
            ids = self._lookup(
                lambda v: self._vreg(s["scores_copy"], v), nsrc, cols, bounded=True
            )
            s["ids"][...] = jnp.where(cols < 0, -1, ids)
            self._copy_rows(g, s["ids"], refs.ids)

        if spec.owner_ids:
            for local in range(spec.owned_groups):
                g = self.rank + local * spec.ranks
                pl.when(g < spec.groups)(functools.partial(merge, local, g))
            return

        def group(g, carry):
            merge(g, g)
            return carry

        lax.fori_loop(0, spec.groups, group, 0)

    def _merge_candidates(self, slot):
        """dcp layer 20: the exact global top-2048 blocks from every rank's
        local top-2048, then this rank's membership mask by the global
        threshold key T and tie cut (the largest selected id at T)."""
        spec, refs, s = self.spec, self.refs, self.scratch
        if spec.candidate_slots == 1:
            slot = 0
        if spec.owner_ids:
            gathered = self._to_owners("cg_", s["payload2"], slot)
        else:
            cspec = spec.candidate_gather_spec()
            gathered = self._gather("cg_", cspec)(s["payload2"][...], slot)
        columns = spec.span * CAND_BLOCKS
        nsrc = columns // LANES
        lens = jnp.full((SUB, LANES), columns, I32)
        lane = lax.broadcasted_iota(I32, (SUB, LANES), 1)
        block_end = lane % CAND_BLOCK == CAND_BLOCK - 1
        int_max = jnp.int32(np.iinfo(np.int32).max)

        # Keys (consumed by the top-k, so twice) and ids, vreg-major.
        keys, idents = s["scores"], s["scores_copy"]

        def key(v):
            return self._vreg(keys, v)

        def ident(v):
            return self._vreg(idents, v)

        def cut_of(block, g):
            """(T, cut) [8, 1] of group g's lists at row block ``block``."""
            self._merged(gathered, block, CAND_BLOCKS, (keys, idents), g)
            s["merged"][pl.ds(0, nsrc * SUB), :] = keys[pl.ds(0, nsrc * SUB), :]
            topk_group(
                s["merged"],
                lens,
                (columns + topk.SCAN_ALIGN - 1) >> 13,
                s["cand"],
                s["topk"],
                k=CAND_BLOCKS,
                mask=s["merged_mask"],
                mask_only=not spec.emit_candidates,
                live_rows=self.spec.group_rows,
            )

            def low(v, acc):
                k_ = topk.monotone_key(key(v))
                m = self._vreg(s["merged_mask"], v) != 0
                return jnp.minimum(acc, jnp.where(m, k_, int_max))

            t = jnp.min(
                lax.fori_loop(0, nsrc, low, jnp.full((SUB, LANES), int_max, I32)),
                axis=1,
                keepdims=True,
            )

            def tie(v, acc):
                k_ = topk.monotone_key(key(v))
                m = (self._vreg(s["merged_mask"], v) != 0) & (k_ == t)
                return jnp.maximum(acc, jnp.where(m, ident(v), -1))

            cut = jnp.max(
                lax.fori_loop(0, nsrc, tie, jnp.full((SUB, LANES), -1, I32)),
                axis=1,
                keepdims=True,
            )
            return t, cut

        def mask(g, t, cut):
            """This rank's span of group g's mask: blocks above T, and at T
            those up to the cut."""
            base = s["cand_base"][pl.ds(pl.multiple_of(g * SUB, SUB), SUB), :][:, :1]
            end = s["cand_base"][pl.ds(pl.multiple_of(g * SUB, SUB), SUB), :][:, 1:2]
            n_local = s["cand_end"][g]
            if spec.pieces > 1:
                self._mask_pass(
                    g,
                    lambda key, col: (key > t)
                    | ((key == t) & ((col + base) >> 3 <= cut)),
                    end,
                    n_local,
                    whole_scans=False,
                )
            else:
                staged = pltpu.make_async_copy(
                    refs.mask.at[g], s["blocks_copy"], s["mask_sem"].at[0]
                )
                staged.start()
                staged.wait()

                def member(v, carry_):
                    bits = self._vreg(s["blocks_copy"], v)
                    k_ = topk.monotone_key(bits)
                    col = v * LANES + lane
                    gid = (col + base) >> 3
                    sel = (k_ > t) | ((k_ == t) & (gid <= cut))
                    window = s["mask"].at[pl.ds(pl.multiple_of(v * SUB, SUB), SUB), :]
                    window[...] = (block_end & (col < end) & sel).astype(I32)
                    return carry_

                lax.fori_loop(0, (n_local + LANES - 1) // LANES, member, 0)
                copy = pltpu.make_async_copy(
                    s["mask"], refs.mask.at[g], s["mask_sem"].at[0]
                )
                copy.start()
                copy.wait()

        if spec.owner_ids:
            for local in range(spec.owned_groups):
                g = self.rank + local * spec.ranks

                @pl.when(g < spec.groups)
                def _(local=local, g=g):
                    t, cut = cut_of(local, g)
                    rows = slice(local * SUB, (local + 1) * SUB)
                    s["cuts"][rows, :] = jnp.where(lane == 0, t, cut)

            cuts = self._gather("cg_t_", spec.cut_gather_spec())(s["cuts"][...], slot)

            def owned(g):
                rows = pl.ds(pl.multiple_of(g // spec.ranks * SUB, SUB), SUB)
                pair = cuts.at[g % spec.ranks][rows, :]
                mask(g, pair[:, :1], pair[:, 1:2])

            self._each_group(owned)
            return

        if spec.teams > 1:  # no candidates (``dcp_span``): this rank's masks

            def team_group(g):
                t, cut = cut_of(g, g)
                mask(g, t, cut)

            self._each_group(team_group)
            return

        def group(g, carry):
            t, cut = cut_of(g, g)
            mask(g, t, cut)
            if spec.emit_candidates:
                cols = s["cand"][...]
                ids = self._lookup(ident, nsrc, cols, bounded=True)
                s["cand"][...] = jnp.where(cols < 0, -1, ids)
                self._copy_rows(g, s["cand"], refs.candidates)
            return carry

        lax.fori_loop(0, spec.groups, group, 0)

    def _scatter_rows(self, slot):
        """rows: every rank's owned ids -> all step rows (static placement:
        rank r's local row i is step request (i // R) * ranks + r)."""
        spec, refs, s = self.spec, self.refs, self.scratch
        gathered = self._gather("ag_", spec.id_gather_spec())(s["ids_local"][...], slot)
        rpr = spec.rows_per_request
        for r in range(spec.ranks):
            for i in range(spec.rows // rpr * rpr):
                b = (i // rpr) * spec.ranks + r
                if b < spec.step_requests:
                    t = b * rpr + i % rpr
                    refs.ids[t : t + 1] = gathered[r, i : i + 1]

    def _mask_out(self, g):
        s = self.scratch
        return pltpu.make_async_copy(
            s["mask"], self.refs.mask.at[g], s["mask_sem"].at[0]
        )

    def _publish(self, g, visible, short, bases):
        """Layer 20's candidates: the 2048 best block maxima (newest forced).
        dcp: this rank's local top-2048 into the gather payload; the merge
        writes the mask."""
        spec, refs, s = self.spec, self.refs, self.scratch
        dcp = spec.mode == "dcp"
        block_lens = [(v + CAND_BLOCK - 1) // CAND_BLOCK for v in visible]
        sublane = lax.broadcasted_iota(I32, (SUB, LANES), 0)
        lane = lax.broadcasted_iota(I32, (SUB, LANES), 1)
        needed = self.use_mask & jnp.logical_not(short)

        @pl.when(needed)
        def _():
            for i, length in enumerate(block_lens):
                column = length * CAND_BLOCK - 1  # the newest block's last column
                # dcp: only the rank holding the row's last visible record.
                owns = (
                    self.last_local[i]
                    if dcp and i < len(self.last_local)
                    else jnp.bool_(not dcp)
                )

                @pl.when((length > 0) & owns)
                def _(i=i, column=column):
                    start = pl.multiple_of(jnp.maximum(column, 0) // LANES * SUB, SUB)
                    window = s["blocks"].at[pl.ds(start, SUB), :]
                    hit = (sublane == i) & (lane == column % LANES)
                    window[...] = jnp.where(hit, POS_INF_BITS, window[...])

            ends = [length * CAND_BLOCK for length in block_lens]
            longest = ends[0]
            for end in ends[1:]:
                longest = jnp.maximum(longest, end)
            nblk = (longest + topk.SCAN_ALIGN - 1) >> 13
            if dcp:
                n = s["blocks"].shape[0]
                s["blocks_copy"][...] = s["blocks"][pl.ds(0, n), :]
                # Stage this group's block maxima in its mask slot (HBM); the
                # merge reads them back and overwrites the slot with the mask.
                stage = pltpu.make_async_copy(
                    s["blocks_copy"], refs.mask.at[g], s["mask_sem"].at[0]
                )
                stage.start()
                stage.wait()
                rows = pl.ds(pl.multiple_of(g * SUB, SUB), SUB)
                s["cand_base"][rows, :] = jnp.where(
                    lane == 0, self._lens_vector(bases), self._lens_vector(ends)
                )
                s["cand_end"][g] = longest
            if not dcp:
                # The previous group's mask write still reads the buffer.
                pl.when(g > 0)(lambda: self._mask_out(g - 1).wait())
            # The mask is written for the scanned blocks, which cover every
            # row's visible columns (the only ones a consumer reads).
            topk_group(
                s["blocks"],
                self._lens_vector(ends),
                nblk,
                s["cand"],
                s["topk"],
                k=CAND_BLOCKS,
                mask=None if dcp else s["mask"],
                mask_only=not (spec.emit_candidates or dcp),
                values=(s["blocks_copy"], s["vals"]) if dcp else None,
                live_rows=self.spec.group_rows,
            )
            if dcp:
                self._local_payload(
                    g, s["cand"][...], s["vals"][...], bases, s["payload2"], shift=3
                )
            elif spec.emit_candidates:
                # Selected columns are 8b + 7 (ascending); -1 stays -1.
                s["cand"][...] = s["cand"][...] >> 3
            if not dcp:
                self._mask_out(g).start()

        if spec.emit_candidates:
            cand_lane = lax.broadcasted_iota(I32, (SUB, CAND_BLOCKS), 1)
            counts = self._lens_vector(
                [(v + CAND_BLOCK - 1) // CAND_BLOCK for v in self.global_visible]
                if dcp
                else block_lens
            )[:, :1]

            @pl.when(jnp.logical_not(needed))
            def _():
                # Every visible block is a candidate (none when short).
                s["cand"][...] = jnp.where(
                    (cand_lane < counts) & jnp.logical_not(short), cand_lane, -1
                )
                if dcp:
                    self._copy_rows(g, s["cand"], refs.candidates)

            if not dcp:
                self._copy_rows(g, s["cand"], refs.candidates)


def topk_group(
    buf,
    lens,
    nblk,
    out,
    scratch,
    *,
    k,
    mask=None,
    mask_only=False,
    values=None,
    live_rows=SUB,
):
    """``values`` (src, vals): also ``src``'s bits at the selected columns;
    ``live_rows``: the group rows that can hold a request."""
    topk.topk_group(
        buf,
        lens,
        nblk,
        out,
        *scratch[:9],
        k=k,
        mask=mask,
        mask_only=mask_only,
        values=None if values is None else (*values, scratch[9]),
        live_rows=live_rows,
    )


# -- kernel layout (host side) ------------------------------------------------


def pack_weights_proj(weight: np.ndarray, hidden: int = 5120) -> np.ndarray:
    """``indexer.weights_proj.weight`` (torch ``[32, hidden]``) -> [hidden, 128]."""
    if weight.shape != (HEADS, hidden):
        raise ValueError(f"weights_proj {weight.shape} is not ({HEADS}, {hidden})")
    out = np.zeros((hidden, LANES), dtype=jnp.dtype(BF16))
    out[:, :HEADS] = np.asarray(weight, dtype=jnp.dtype(BF16)).T
    return out


# -- standalone wrapper -------------------------------------------------------


def indexer_call(
    spec: IndexerSpec,
    layers: int,
    *,
    debug: bool = False,
    interpret=None,
    rank: int = 0,
    mesh=None,
    fill_once: bool = False,
):
    """``f(iterations, positions_s, requests_s, qr, x, rope, new_keys, wq_b,
    wq_b_scales, weights_proj, pool, page_table[, mask_in])`` -> outputs.

    Iteration ``i`` uses layer
    ``i % layers`` of the weights. One device runs as ``rank``; with
    ``mesh`` (needed by the rows / dcp all-gathers) every device of the mesh
    runs its rank on replicated inputs and outputs stack per rank (a
    consumer's ``mask_in`` is per rank: [ranks, groups, rows, 128]).
    ``fill_once``: only the first iteration fills the page tables
    (``spec.step_tables``).
    """
    names = list(spec.scratch())
    shapes = output_shapes(spec, debug)
    out_names = list(shapes)
    dense_spec = spec.wq_b_spec()

    def kernel(
        count_ref,
        pos_s,
        req_s,
        qr,
        x,
        rope,
        new_keys,
        wq_b,
        wq_s,
        wp,
        pool,
        table,
        *rest,
    ):
        if spec.kind == "consume":
            mask_in, rest = rest[0], rest[1:]
        else:
            mask_in = None
        outs = dict(zip(out_names, rest[: len(out_names)]))
        flat = rest[len(out_names) :]
        scratch, i = {}, 0
        for name in names:
            entry = spec.scratch()[name]
            if isinstance(entry, list):
                scratch[name] = list(flat[i : i + len(entry)])
                i += len(entry)
            else:
                scratch[name] = flat[i]
                i += 1
        if mesh is not None:
            this_rank = lax.axis_index(mesh.axis_names[0])
            collectives.barrier(this_rank, spec.ranks)
        else:
            this_rank = jnp.int32(rank)
        refs = IndexerRefs(
            rank=this_rank,
            qr=qr,
            x=x,
            rope=rope,
            new_keys=new_keys,
            positions_s=pos_s,
            requests_s=req_s,
            wq_b=wq_b,
            wq_b_scales=wq_s,
            weights_proj=wp,
            pool=pool,
            page_table=table,
            ids=outs["ids"],
            candidates=outs.get("candidates"),
            mask=outs.get("mask"),
            mask_in=mask_in,
            scores_out=outs.get("scores"),
        )
        phase = Indexer(spec, refs, scratch)
        count = count_ref[0]

        def position(i):
            return lax.rem(i * dense_spec.chunks, dense_spec.slots)

        phase.start(0, 0)

        @pl.loop(0, count)
        def _(i):
            layer = lax.rem(i, layers)
            if fill_once:
                phase.fill_tables = i == 0
            phase.query(
                layer,
                base=position(i),
                next_layer=lax.rem(i + 1, layers),
                next_base=position(i + 1),
            )

            @pl.when(i + 1 < count)
            def _():
                phase._wp_copy(lax.rem(i + 1, layers)).start()

            phase.select(slot=lax.rem(i, 2))

        phase.wq_b.wait_started(lax.rem(count, layers), position(count))
        if debug:
            outs["q8"][...] = scratch["q_stage"][: spec.rows * HEADS]
            outs["weights"][...] = scratch["weights"][: spec.rows]

    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    in_specs = (
        [smem] * 3 + [vmem] * 4 + [hbm] * 5 + ([hbm] if spec.kind == "consume" else [])
    )
    out_specs = [vmem] * len(out_names)
    for name in ("mask", "scores"):
        if name in out_names:
            out_specs[out_names.index(name)] = hbm
    flat_scratch = []
    for name in names:
        entry = spec.scratch()[name]
        flat_scratch.extend(entry if isinstance(entry, list) else [entry])
    call = pl.pallas_call(
        kernel,
        out_shape=tuple(shapes.values()),
        in_specs=in_specs,
        out_specs=tuple(out_specs),
        scratch_shapes=flat_scratch,
        # Mosaic's per-DMA bounds checks are a large share of a page DMA's
        # issue cost; a stack that embeds this phase should disable them too.
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=VMEM_LIMIT,
            has_side_effects=True,
            disable_bounds_checks=True,
            collective_id=collectives.COLLECTIVE_ID if mesh is not None else None,
        ),
        interpret=interpret if interpret is not None else False,
        name=f"dsv41_indexer_{spec.kind}_{spec.mode}_r{spec.ratio}",
    )

    def run(*args):
        return dict(zip(out_names, call(*args)))

    if mesh is None:
        return jax.jit(run)
    from jax.sharding import PartitionSpec as P

    (axis,) = mesh.axis_names

    consume = spec.kind == "consume"

    def local(*args):
        if consume:  # the mask is per rank: [1, groups, rows, 128] here
            args = (*args[:-1], args[-1][0])
        return tuple(o[None] for o in call(*args))

    in_specs = (P(),) * 12 + ((P(axis),) if consume else ())
    sharded = jax.shard_map(
        local, mesh=mesh, in_specs=in_specs, out_specs=P(axis), check_vma=False
    )

    def run_mesh(*args):
        return dict(zip(out_names, sharded(*args)))

    return jax.jit(run_mesh)
