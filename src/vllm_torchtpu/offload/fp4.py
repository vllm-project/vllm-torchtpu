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
"""FP4 host copy of the main KV (VLLM_TPU_OFFLOAD_FP4).

With the host tier classes and the victim policy, the ``main`` class (the QSA
layers' FP8 main KV) keeps MXFP4 on the host instead of the pool's FP8 bytes:
e2m1 values (0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives) with one
power-of-two (e8m0) scale per 32 consecutive values. A token row of 1,024 FP8
values (4 head slots x 256 lanes) becomes 512 packed bytes and 32 scale bytes,
so a host entry is 544 / 1024 = 53% of the FP8 page.

Raiden copies bytes between registered device rows and host slots and never
runs device code, so the conversion happens on each worker around the DMA, in
small HBM staging buffers that the class registers in place of the pool:

- store (a victim block HBM evicts): the scheduler gives each main-class key a
  staging slot and ships ``(pool block, slot)`` in the step's metadata; every
  worker quantizes those pool pages into its staging slots at ``start_load_kv``,
  ahead of the step's forward on the same stream (which may already write the
  block's new owner), records an event and acknowledges it once retired. The
  scheduler then saves the slots (``submit_store_job`` with the slots as device
  rows); the pool block is free as soon as the quantize ran, so the main class
  needs no drain.
- load: the class's child job lands in staging slots; when the whole job has
  finished, the scheduler ships ``(slot, pool block)`` with the job's completion
  and every worker dequantizes into the pool block at ``start_load_kv``, before
  the request is scheduled again. The slots return to the free list once every
  worker acknowledges that the dequantize retired.

The Pallas DMA helpers and MXFP4 quant/dequant kernels live in
``vllm_torchtpu.kernels.offload_fp4``; this module owns staging layout, HBM
reserve estimation, worker transcoder lifecycle, and scheduler ``SlotPool``.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from vllm_torchtpu.kernels.offload_fp4 import (
    E2M1_GRID as E2M1_GRID,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    E2M1_THRESHOLDS as E2M1_THRESHOLDS,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    E2M1_TIE_UP as E2M1_TIE_UP,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    FP8_MAX as FP8_MAX,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    GDN_ROW_FP4 as GDN_ROW_FP4,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    GDN_ROW_VALUES as GDN_ROW_VALUES,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    GROUP as GROUP,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    PACKED_LANES as PACKED_LANES,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    ROW_LANES as ROW_LANES,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    ROW_SLOTS as ROW_SLOTS,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    ROW_VALUES as ROW_VALUES,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    SCALE_BIAS as SCALE_BIAS,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    SCALES_PER_ROW as SCALES_PER_ROW,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    dequantize_gdn_pages as dequantize_gdn_pages,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    dequantize_pages as dequantize_pages,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    fp4_gdn_page_bytes as fp4_gdn_page_bytes,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    fp4_page_bytes as fp4_page_bytes,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    gdn_f32_from_rows as gdn_f32_from_rows,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    gdn_packed_rows as gdn_packed_rows,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    gdn_rows_from_f32 as gdn_rows_from_f32,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    make_fp4_dequant_fn,
    make_fp4_quant_fn,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    packed_rows as packed_rows,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    page_gather as page_gather,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    page_gather_u8 as page_gather_u8,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    page_rows as page_rows,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    page_scatter as page_scatter,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    quantize_gdn_pages as quantize_gdn_pages,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    quantize_pages as quantize_pages,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    quantize_reference as quantize_reference,
)
from vllm_torchtpu.kernels.offload_fp4 import (
    stage_rows as stage_rows,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Batch sizes compiled for each direction (a batch is padded up to the next one by
# repeating its last pair, which rewrites the same bytes; bigger batches are split).
BUCKETS = (1, 4, 16, 32, 64)


def staging_shape(page_bytes: int, slots: int) -> tuple[int, int, int, int]:
    """``[slots, stage_rows, 4, 256]`` uint8, in the pool's 1,024-byte row shape."""
    return (slots, stage_rows(page_rows(page_bytes)), ROW_SLOTS, ROW_LANES)


def slot_layout(main_slots: int, gdn_slots: int) -> dict[str, tuple[int, int]]:
    """Kind -> (first global slot id, slots). One id space over both kinds, so the
    scheduler's pairs and the workers' metadata carry plain ints; a class hands
    Raiden its local slot (id - first)."""
    out = {"main": (0, int(main_slots))}
    if gdn_slots:
        out["gdn"] = (int(main_slots), int(gdn_slots))
    return out


def configured_slot_layout() -> dict[str, tuple[int, int]]:
    from vllm_torchtpu import envs

    main = int(envs.VLLM_TPU_OFFLOAD_FP4_SLOTS)
    if main < BUCKETS[-1]:
        raise ValueError(
            f"VLLM_TPU_OFFLOAD_FP4_SLOTS must be at least {BUCKETS[-1]} "
            f"(largest warmup bucket), got {main}"
        )
    gdn = 0
    if envs.VLLM_TPU_OFFLOAD_FP4_GDN:
        gdn_raw = int(envs.VLLM_TPU_OFFLOAD_FP4_GDN_SLOTS)
        if 0 < gdn_raw < BUCKETS[-1]:
            raise ValueError(
                f"VLLM_TPU_OFFLOAD_FP4_GDN_SLOTS must be 0 or at least {BUCKETS[-1]} "
                f"(largest warmup bucket), got {gdn_raw}"
            )
        gdn = gdn_raw or main
    return slot_layout(main, gdn)


def estimate_staging_hbm_bytes(vllm_config: Any) -> int:
    """Estimate per-worker HBM reserved for FP4 staging buffers before KV sizing."""
    from vllm_torchtpu.offload.model_hooks import get_offload_hooks

    hooks = get_offload_hooks(vllm_config)
    geometry_fn = getattr(hooks, "fp4_staging_geometry", None)
    if not callable(geometry_fn):
        logger.warning_once(
            "VLLM_TPU_OFFLOAD_FP4: model offload hooks do not define "
            "fp4_staging_geometry; HBM reserve for FP4 staging is 0"
        )
        return 0
    page_bytes, main_regions, gdn_regions = geometry_fn(vllm_config)
    layout = configured_slot_layout()
    total = int(main_regions) * layout["main"][1] * fp4_page_bytes(int(page_bytes))
    if "gdn" in layout and gdn_regions:
        total += (
            int(gdn_regions) * layout["gdn"][1] * fp4_gdn_page_bytes(int(page_bytes))
        )
    return total


# -- worker side -----------------------------------------------------------------


def _bucket(n: int) -> int:
    for b in BUCKETS:
        if n <= b:
            return b
    return BUCKETS[-1]


class Fp4Transcoder:
    """One worker's main-class regions, their staging buffers and the two programs.

    ``pools`` are the model's own typed FP8 region tensors (``[pages, kernel rows,
    *row]``, one 1,024-byte token row per kernel row), never reinterpreted views:
    the raiden managers (this connector's and the PD connector's) pin each
    storage's current device buffer, and a program that wrote a view of another
    dtype rebound the storage to a new buffer, which the PD admission then found
    without its TPU layout. Writes into the pool and
    into staging go through ``page_scatter`` (whole-page DMAs, aliased, donated,
    with the ``copy_`` writeback inside ``torch.compile``). Pool pages are read
    as FP8 values and converted to float, never bitcast to an
    integer type (main-KV pages hold FP8 KV values, not reinterpreted bytes);
    pages are read with ``page_gather`` (whole-page DMAs), never an XLA gather.
    """

    def __init__(
        self,
        pools: dict[int, torch.Tensor],
        page_bytes: int,
        slots: int,
        kind: str = "main",
        offset: int = 0,
    ):
        # kind "main": FP8 main-KV pages (1,700 staged rows a page); "gdn": GDN state
        # pages of FP32 words (425 staged rows a page). ``offset``: this kind's first
        # global slot id (slot_layout); pairs carry global ids.
        assert kind in ("main", "gdn"), kind
        if slots < BUCKETS[-1]:
            raise ValueError(
                f"VLLM_TPU_OFFLOAD_FP4: {kind} staging needs at least "
                f"{BUCKETS[-1]} slots (largest warmup bucket), got {slots}; "
                "increase VLLM_TPU_OFFLOAD_FP4_SLOTS / VLLM_TPU_OFFLOAD_FP4_GDN_SLOTS"
            )
        self.kind = kind
        self.offset = int(offset)
        self.pools = dict(pools)
        self.page_bytes = page_bytes
        self.rows = page_rows(page_bytes)
        self.slots = slots
        self.srows = (
            stage_rows(self.rows) if kind == "main" else gdn_packed_rows(self.rows)
        )
        for r, p in self.pools.items():
            if kind == "gdn" and int(p.shape[1]) % 64:
                raise ValueError(
                    f"VLLM_TPU_OFFLOAD_FP4_GDN: region {r} kernel pages of "
                    f"{p.shape[1]} "
                    "rows are not whole 64-row tiles"
                )
            if (
                p.dim() < 3
                or p.dtype != torch.float8_e4m3fn
                or math.prod(p.shape[2:]) * p.element_size() != ROW_VALUES
                or self.rows % int(p.shape[1])
            ):
                raise ValueError(
                    f"VLLM_TPU_OFFLOAD_FP4: region {r} tensor {tuple(p.shape)} "
                    f"{p.dtype} is not "
                    f"FP8 [pages, rows, 1,024-byte row] dividing a {self.rows}-row page"
                )
        self.staging: dict[int, torch.Tensor] = {
            r: torch.zeros(
                self.staging_shape(slots), dtype=torch.uint8, device=p.device
            )
            for r, p in self.pools.items()
        }
        self._quant: dict[int, Any] = {}
        self._dequant: dict[int, Any] = {}
        self._ops: dict[str, Any] = {}

    def staging_shape(self, slots: int) -> tuple[int, int, int, int]:
        return (slots, self.srows, ROW_SLOTS, ROW_LANES)

    @property
    def row_bytes(self) -> int:
        """Host bytes of one entry a region (a staging slot)."""
        return self.srows * ROW_VALUES

    @property
    def staging_bytes(self) -> int:
        return sum(t.numel() for t in self.staging.values())

    def _op(self, kind: str):
        op = self._ops.get(kind)
        if op is None:
            from torch_tpu._internal import pallas

            gdn = self.kind == "gdn"
            tag = "_gdn" if gdn else ""
            if kind == "quant":
                quant_fn = make_fp4_quant_fn(rows=self.rows, srow=self.srows, gdn=gdn)
                op = pallas.jax_op(
                    f"pallas::tpu_offload_fp4_quant{tag}",
                    quant_fn,
                    donate_argnums=(1,),
                )
                op.register_fake(
                    lambda pool, staging, blocks, slots: (
                        torch.empty_like(staging),
                        torch.empty((), dtype=slots.dtype, device=slots.device),
                    )
                )
            else:
                dequant_fn = make_fp4_dequant_fn(rows=self.rows, gdn=gdn)
                op = pallas.jax_op(
                    f"pallas::tpu_offload_fp4_dequant{tag}",
                    dequant_fn,
                    donate_argnums=(0,),
                )
                op.register_fake(
                    lambda pool, staging, slots, blocks: (
                        torch.empty_like(pool),
                        torch.empty((), dtype=blocks.dtype, device=blocks.device),
                    )
                )
            self._ops[kind] = op
        return op

    def _program(self, kind: str, bucket: int):
        cache = self._quant if kind == "quant" else self._dequant
        run = cache.get(bucket)
        if run is None:
            op = self._op(kind)
            if kind == "quant":

                @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
                def run(pool, staging, blocks, slots):
                    new_staging, marker = op(pool, staging, blocks, slots)
                    staging.copy_(new_staging)
                    return marker

            else:

                @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
                def run(pool, staging, slots, blocks):
                    new_pool, marker = op(pool, staging, slots, blocks)
                    pool.copy_(new_pool)
                    return marker

            cache[bucket] = run
        return run

    def _batches(self, pairs: Sequence[tuple[int, int]]):
        pairs = list(pairs)
        top = BUCKETS[-1]
        for i in range(0, len(pairs), top):
            chunk = pairs[i : i + top]
            b = _bucket(len(chunk))
            chunk = chunk + [chunk[-1]] * (b - len(chunk))
            yield b, np.asarray(chunk, dtype=np.int32)

    def owns(self, slot: int) -> bool:
        return self.offset <= slot < self.offset + self.slots

    def _local(self, pairs, slot_at: int) -> list[tuple[int, int]]:
        """This kind's pairs (global slot ids) with local slot ids."""
        out = []
        for p in pairs:
            if self.owns(p[slot_at]):
                q = list(p)
                q[slot_at] -= self.offset
                out.append((q[0], q[1]))
        return out

    def quantize(self, pairs: Sequence[tuple[int, int]]) -> None:
        """``(pool block, global slot)`` pairs: every region's page -> its staging slot.
        Pairs of the other kind are skipped."""
        pairs = self._local(pairs, 1)
        if not pairs or not self.pools:
            return
        for b, arr in self._batches(pairs):
            run = self._program("quant", b)
            blocks_cpu = torch.from_numpy(np.ascontiguousarray(arr[:, 0]))
            slots_cpu = torch.from_numpy(np.ascontiguousarray(arr[:, 1]))
            by_dev: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
            for r, pool in self.pools.items():
                dev = pool.device
                if dev not in by_dev:
                    by_dev[dev] = (blocks_cpu.to(dev), slots_cpu.to(dev))
                blocks, slots = by_dev[dev]
                run(pool, self.staging[r], blocks, slots)

    def dequantize(self, pairs: Sequence[tuple[int, int]]) -> None:
        """``(global slot, pool block)`` pairs:
        every region's staging slot -> its page."""
        pairs = self._local(pairs, 0)
        if not pairs or not self.pools:
            return
        for b, arr in self._batches(pairs):
            run = self._program("dequant", b)
            slots_cpu = torch.from_numpy(np.ascontiguousarray(arr[:, 0]))
            blocks_cpu = torch.from_numpy(np.ascontiguousarray(arr[:, 1]))
            by_dev: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
            for r, pool in self.pools.items():
                dev = pool.device
                if dev not in by_dev:
                    by_dev[dev] = (slots_cpu.to(dev), blocks_cpu.to(dev))
                slots, blocks = by_dev[dev]
                run(pool, self.staging[r], slots, blocks)

    def warmup_and_selftest(self) -> dict:
        """Compiles every bucket of both programs on block 0 (vLLM's null block, never
        read) and checks the round trip on scratch tensors of random FP8 values."""
        if not self.pools:
            return {}
        o = self.offset
        for b in BUCKETS:
            self.quantize([(0, o + i) for i in range(b)])
            self.dequantize([(o + b - 1, 0)] * b)
            # Run them now (execution is deferred): a program that cannot load fails
            # here, attributed to its bucket. Sync the whole tensors (as
            # pooled_cache does), never a slice: a slice read joined the deferred
            # writeback into a program that kept the pool alive, and the copy_ became
            # a 30 GiB copy.
            from vllm_torchtpu.utils import synchronize_tensors

            synchronize_tensors(list(self.pools.values()) + list(self.staging.values()))
            logger.info("offload fp4 %s: bucket %d programs ran", self.kind, b)
        return self.selftest()

    def selftest(self) -> dict:
        """Round trip of one page through both programs on the device, on a scratch pool
        of the region tensor's dtype and row shape: random FP8 values (main), or
        random FP32 words over six decades of magnitude (gdn)."""
        if not self.pools:
            return {}
        pool = next(iter(self.pools.values()))
        dev = pool.device
        kr = int(pool.shape[1])
        rng = np.random.default_rng(0)
        if self.kind == "gdn":
            f32 = rng.standard_normal((2, self.rows, GDN_ROW_VALUES)).astype(np.float32)
            # Per-row magnitudes from 1e-4 to 1e2, as state rows differ by head.
            f32 *= np.float32(10.0) ** rng.uniform(-4, 2, (2, self.rows, 1)).astype(
                np.float32
            )
            raw = gdn_rows_from_f32(f32)  # [2, rows, 4, 256] uint8
            ref = f32
        else:
            vals = (
                rng.standard_normal((2, self.rows, ROW_SLOTS, ROW_LANES)) * 4
            ).astype(np.float32)
            vals[0, :, :, :32] *= 50.0  # a group near the FP8 range
            f8 = torch.from_numpy(vals).to(torch.float8_e4m3fn)
            ref = f8.to(torch.float32).numpy()
            raw = f8.view(torch.uint8).numpy()
        scratch_pool = (
            torch.from_numpy(np.ascontiguousarray(raw))
            .reshape(2 * self.rows // kr, kr, *pool.shape[2:])
            .view(pool.dtype)
            .to(dev)
        )
        scratch_stage = torch.zeros(
            self.staging_shape(2), dtype=torch.uint8, device=dev
        )
        q = self._program("quant", 1)
        d = self._program("dequant", 1)

        def one(v):
            return torch.tensor([v], dtype=torch.int32).to(dev)

        q(scratch_pool, scratch_stage, one(0), one(0))
        d(scratch_pool, scratch_stage, one(0), one(1))  # slot 0 -> block 1
        out_u8 = scratch_pool.cpu().view(torch.uint8).numpy()
        if self.kind == "gdn":
            back = gdn_f32_from_rows(
                out_u8.reshape(2, self.rows, ROW_SLOTS, ROW_LANES)
            )[1]
            src = ref[0]
            # Relative error per row (rows differ by orders of magnitude).
            num = np.sqrt(np.mean((back - src) ** 2, axis=-1))
            den = np.maximum(np.sqrt(np.mean(src**2, axis=-1)), 1e-30)
            row_rel = num / den
            out = {
                "rel_rms_err": round(float(np.mean(row_rel)), 4),
                "max_row_rel_err": round(float(np.max(row_rel)), 4),
                "finite": bool(np.isfinite(back).all()),
                "staging_gb": round(self.staging_bytes / 1e9, 2),
                "regions": len(self.pools),
                "pool": f"{tuple(pool.shape)} {pool.dtype}",
            }
            logger.info("offload fp4 gdn: transcode self-test %s", out)
            if (
                not out["finite"]
                or out["rel_rms_err"] > 0.2
                or out["max_row_rel_err"] > 0.3
            ):
                raise RuntimeError(
                    f"VLLM_TPU_OFFLOAD_FP4_GDN: transcode self-test failed {out}"
                )
            return out
        back = (
            torch.from_numpy(out_u8)
            .view(torch.float8_e4m3fn)
            .to(torch.float32)
            .numpy()
            .reshape(2, self.rows, ROW_SLOTS, ROW_LANES)[1]
        )
        src = ref[0]
        err = np.abs(back - src)
        rel = float(np.sqrt(np.mean(err**2)) / max(np.sqrt(np.mean(src**2)), 1e-12))
        out = {
            "rel_rms_err": round(rel, 4),
            "max_abs_err": float(err.max()),
            "finite": bool(np.isfinite(back).all()),
            "staging_gb": round(self.staging_bytes / 1e9, 2),
            "regions": len(self.pools),
            "pool": f"{tuple(pool.shape)} {pool.dtype}",
        }
        logger.info("offload fp4: transcode self-test %s", out)
        if not out["finite"] or rel > 0.2:
            raise RuntimeError(
                f"VLLM_TPU_OFFLOAD_FP4: transcode self-test failed {out}"
            )
        return out


# Per process: the worker's transcoder, registered by the connector before the class
# workers are built (raiden_store._tier_worker reads the staging buffers from it).
_TRANSCODERS: dict[str, Fp4Transcoder] = {}
_LOCK = threading.Lock()


def set_transcoder(t: Fp4Transcoder | None, kind: str = "main") -> None:
    with _LOCK:
        if t is None:
            _TRANSCODERS.pop(kind, None)
        else:
            assert t.kind == kind, (t.kind, kind)
            _TRANSCODERS[kind] = t


def transcoder(kind: str = "main") -> Fp4Transcoder | None:
    return _TRANSCODERS.get(kind)


def transcoders() -> list[Fp4Transcoder]:
    return list(_TRANSCODERS.values())


def quantize_all(pairs: Sequence[tuple[int, int]]) -> None:
    """``(pool block, global slot)``: each kind's transcoder takes its own slots."""
    for t in transcoders():
        t.quantize(pairs)


def dequantize_all(pairs: Sequence[tuple[int, int]]) -> None:
    for t in transcoders():
        t.dequantize(pairs)


# -- scheduler side --------------------------------------------------------------


class SlotPool:
    """Free list of staging slots (one id space shared by every worker and region)."""

    def __init__(self, slots: int):
        self.total = slots
        self._free = list(range(slots - 1, -1, -1))

    @property
    def free(self) -> int:
        return len(self._free)

    def take(self, n: int) -> list[int] | None:
        if n > len(self._free):
            return None
        out = [self._free.pop() for _ in range(n)]
        return out

    def give(self, slots: Sequence[int]) -> None:
        self._free.extend(slots)
        assert len(self._free) <= self.total, (len(self._free), self.total)
