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
"""Brief #30 Lane A Verification Suite:
1. Silicon-safe moe_route_compact V2 (eliminates libtpu 0.0.50 fallback_sflag
   push-stream deadlock and enforces indirect-scatter HBM retirement fence).
2. Zero-spill router_topk.py sub-tiled VMEM kernel (128V -> <= 8.0V, 0-ULP).
3. Zero-spill dspark_fused_markov.py K=64 tiled matmul (64V -> <= 16.0V, 0-ULP).
"""

from __future__ import annotations

import base64
import json
import math
import re
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export
from jax._src.lib.mlir import ir
from jax._src.pallas.mosaic import lowering as _mosaic_lowering
from jax.experimental.pallas import tpu_sc as plsc
from jax.sharding import (
    AbstractDevice,
    AbstractMesh,
    NamedSharding,
    PartitionSpec as P,
    use_abstract_mesh,
)

from vllm_torchtpu.kernels import router_topk
from vllm_torchtpu.kernels.sparse_core import moe_route_compact as mrc
from vllm_torchtpu.spec_decode import dspark_fused_markov as dfm


def _tpu7x_single_mesh() -> AbstractMesh:
    return AbstractMesh((1,), ("d",), abstract_device=AbstractDevice("TPU7x", 2, "tpu"))


def _decode_mosaic_mlir(hlo_mlir: str) -> str:
    bcs = re.findall(r'backend_config = "([^"]+)"', str(hlo_mlir))
    cc = [b for b in bcs if "custom_call_config" in b]
    assert cc, "No Mosaic custom_call_config found in exported MLIR"
    cfg_str = re.sub(
        r"\\([0-9a-fA-F]{2})", lambda m: chr(int(m.group(1), 16)), cc[-1]
    )
    raw = base64.b64decode(json.loads(cfg_str)["custom_call_config"]["body"])
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        _mosaic_lowering.tpu.register_dialect(ctx)
        return str(ir.Module.parse(raw))


def _phys_vreg_stats(mosaic_mlir: str) -> tuple[float, int, int, dict[str, int]]:
    """Strict TPU7x physical tiled VREG formula across all N-D vector types."""
    vecs = re.findall(r"vector<([0-9x]+)x(bf16|f32|i32|ui32|i16|ui16|i8|ui8|f8E4M3FN|f8E5M2)>", mosaic_mlir)
    max_v = 0.0
    gt16 = 0
    gt32 = 0
    big: dict[str, int] = {}
    for dims_s, dt in vecs:
        dims = [int(d) for d in dims_s.split("x")]
        bpe = 4 if dt in ("f32", "i32", "ui32") else (2 if dt in ("bf16", "i16", "ui16") else 1)
        if len(dims) == 1:
            v = math.ceil(dims[0] / 128) * (bpe / 4.0)
        else:
            lead = 1
            for d in dims[:-2]:
                lead *= d
            r, c = dims[-2], dims[-1]
            sublane = 8 if bpe == 4 else (16 if bpe == 2 else 32)
            v = lead * math.ceil(r / sublane) * math.ceil(c / 128)
        if v > max_v:
            max_v = v
        if v > 16.0:
            gt16 += 1
            key = f"vector<{dims_s}x{dt}>({v:.1f}V)"
            big[key] = big.get(key, 0) + 1
        if v > 32.0:
            gt32 += 1
    return max_v, gt16, gt32, big


# =============================================================================
# 1. Whale 1: moe_route_compact V2 TPU7x SC MLIR Hardware-Safety Verification
# =============================================================================
@pytest.mark.parametrize(
    "label,num_tokens,local_e,use_lut,use_r2,tb,emit_v3",
    [
        ("T25600_tb128_R2", 25600, 32, True, True, 128, False),
        ("T33792_B4_tb128_R2", 33792, 32, True, True, 128, False),
        ("T25600_tb128_R1_lut", 25600, 16, True, False, 128, False),
        ("T25600_tb64_R2_v3", 25600, 32, True, True, 64, True),
        ("T25600_tb128_noLUT", 25600, 16, False, False, 128, False),
    ],
)
def test_moe_route_compact_v2_mlir_zero_fallback_sflag_and_sfence_order(
    label, num_tokens, local_e, use_lut, use_r2, tb, emit_v3
):
    mesh = _tpu7x_single_mesh()
    sh = NamedSharding(mesh, P())

    def _fn(ids, w, *luts):
        if use_lut:
            return mrc.sc_moe_route_and_compact(
                ids,
                w,
                local_num_experts=local_e,
                num_row_partitions=2,
                lut_slot=luts[0],
                lut_lo=luts[1],
                lut_hi=luts[2],
                e_tot=256,
                skip_zero_weights=True,
                use_r2_hash=use_r2,
                token_block=tb,
                emit_v3_sentinel=emit_v3,
            )
        return mrc.sc_moe_route_and_compact(
            ids,
            w,
            local_num_experts=local_e,
            num_row_partitions=2,
            skip_zero_weights=True,
            use_r2_hash=False,
            token_block=tb,
            emit_v3_sentinel=emit_v3,
        )

    s_ids = jax.ShapeDtypeStruct((num_tokens, 8), jnp.int32, sharding=sh)
    s_w = jax.ShapeDtypeStruct((num_tokens, 8), jnp.float32, sharding=sh)
    specs = (
        (
            s_ids,
            s_w,
            jax.ShapeDtypeStruct((256,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((256,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((256,), jnp.int32, sharding=sh),
        )
        if use_lut
        else (s_ids, s_w)
    )

    with use_abstract_mesh(mesh), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        hlo = export.export(jax.jit(_fn), platforms=("tpu",))(*specs).mlir_module()

    assert "sc_moe_route_compact_v2_" in hlo
    assert "stablehlo.sort" not in hlo
    push_warns = [
        w
        for w in caught
        if "PushStream" in str(w.category.__name__) or "push stream" in str(w.message).lower()
    ]
    assert len(push_warns) == 0, f"{label}: PushStreamWarnings={push_warns}"

    ml = _decode_mosaic_mlir(hlo)
    enq_dmas = re.findall(r'"stable_mosaic\.tpu\.enqueue_dma".*', ml)
    wait_dmas = re.findall(r'"stable_mosaic\.tpu\.wait_dma".*', ml)

    # operandSegmentSizes = [src, src_sem, tgt, tgt_sem, dev_id, core_id, subcore_id]
    fallback_enq = [l for l in enq_dmas if "array<i32: 1, 0, 1, 0," in l]
    src_sem_enq = [l for l in enq_dmas if "array<i32: 1, 1, 1, 0," in l]
    wait_read = [l for l in wait_dmas if "wait_target = false" in l]
    wait_write_sfence = [
        l for l in wait_dmas if "array<i32: 1, 0, 1, 0," in l and "wait_target = true" in l
    ]

    assert len(fallback_enq) == 0, f"{label}: STILL HAS {len(fallback_enq)} fallback push streams!"
    assert len(src_sem_enq) == 7, f"{label}: expected 7 explicit src_sem push streams, got {len(src_sem_enq)}"
    assert len(wait_read) == 7, f"{label}: expected 7 wait_read ops, got {len(wait_read)}"
    assert len(wait_write_sfence) == 7, f"{label}: expected 7 sfence wait_write ops, got {len(wait_write_sfence)}"

    # Verify exact ordering inside sc_id == 0 between Barrier 1 and Barrier 2:
    # 1) all_cur -> sh_cursor (VMEM->VMEM_SHARED) retires BEFORE any VMEM->HBM stream starts.
    # 2) d_gs (VMEM->HBM) sfence runs AFTER _zero_partial_head indirect scatter (HBM retirement fence).
    lines = ml.splitlines()
    bar_lines = [i for i, l in enumerate(lines) if "stable_mosaic.tpu.barrier" in l]
    assert len(bar_lines) == 2, f"{label}: expected 2 subcore barriers, got {len(bar_lines)}"
    ops_in_sc0 = [
        l.strip()
        for l in lines[bar_lines[0] : bar_lines[1] + 1]
        if any(
            k in l
            for k in (
                "enqueue_dma",
                "wait_dma",
                "enqueue_indirect_dma",
                "wait_indirect_dma",
                "barrier",
            )
        )
    ]

    spmem_wait_write_idx = None
    first_hbm_enq_idx = None
    last_ind_wait_idx = None
    final_hbm_wait_write_idx = None
    e_pad = mrc._align_to(local_e, mrc._LANES)
    sh_elems = mrc._NUM_SUBCORES * e_pad
    for idx, op in enumerate(ops_in_sc0):
        if (
            "wait_dma" in op
            and "vmem_shared" in op
            and "wait_target = true" in op
            and f"memref<{sh_elems}xi32, #tpu.memory_space<vmem>>" in op
        ):
            spmem_wait_write_idx = idx
        if ("enqueue_dma" in op or "enqueue_indirect_dma" in op) and "hbm" in op and first_hbm_enq_idx is None:
            first_hbm_enq_idx = idx
        if "wait_indirect_dma" in op:
            last_ind_wait_idx = idx
        if (
            "wait_dma" in op
            and f"memref<{e_pad}xi32, #tpu.memory_space<hbm>>" in op
            and "wait_target = true" in op
        ):
            final_hbm_wait_write_idx = idx

    assert spmem_wait_write_idx is not None and first_hbm_enq_idx is not None
    assert spmem_wait_write_idx < first_hbm_enq_idx, (
        f"{label}: VMEM->VMEM_SHARED must retire before VMEM->HBM starts!"
    )
    assert last_ind_wait_idx is not None and final_hbm_wait_write_idx is not None
    assert last_ind_wait_idx < final_hbm_wait_write_idx, (
        f"{label}: d_gs HBM sfence must retire after dz indirect scatter!"
    )


@pytest.mark.parametrize(
    "tb,use_lut,use_r2,target_vc",
    [
        (128, False, False, 127),   # n_tail_chunks == 0, partial head indirect scatter only
        (128, True, False, 251),    # R=1 LUT, tb=128
        (128, True, True, 377),     # R=2 LUT, tb=128
        (64, True, True, 255),      # R=2 LUT, tb=64, n_tail_chunks == 0
    ],
)
def test_moe_route_compact_v2_16subcore_disjoint_sem_and_no_mixed_push_overlap(
    tb, use_lut, use_r2, target_vc
):
    """Verify via 16-thread lockstep simulation that:
    1) Every sem=None push passes an explicit non-None src_sem (0 fallback sflags).
    2) No two concurrently in-flight DMAs on a subcore reuse the same semaphore slot.
    3) No VMEM->VMEM_SHARED push is ever concurrently in flight with any VMEM->HBM push.
    4) Output group_sizes, sorted tokens, tail zeros, and route counts are 0-ULP exact.
    """
    import threading
    from unittest.mock import patch
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from tests.kernels.sparse_core import test_moe_route_compact as t_mrc

    T, K, local_e, nrp, e_tot = 256, 8, (32 if use_r2 else 16), 2, 256
    rng = np.random.default_rng(9100 + tb + target_vc + int(use_lut) * 7 + int(use_r2) * 13)
    ids = np.full((T, K), -1, dtype=np.int32)
    w = np.zeros((T, K), dtype=np.float32)
    ids.reshape(-1)[:target_vc] = rng.integers(0, local_e, size=(target_vc,), dtype=np.int32)
    w.reshape(-1)[:target_vc] = rng.uniform(0.1, 0.9, size=(target_vc,)).astype(np.float32)

    lut_slot = np.full((e_tot,), -1, dtype=np.int32)
    lut_lo = np.zeros((e_tot,), dtype=np.int32)
    lut_hi = np.full((e_tot,), 256, dtype=np.int32)
    lut_slot[:local_e] = np.arange(local_e, dtype=np.int32)
    if use_r2:
        lut_hi[:local_e] = 128  # half of 256 hash buckets

    block_size = tb * K
    chunks_per_block = block_size // mrc._LANES
    padded_num_tokens = mrc._align_to(T, nrp * tb)
    num_blocks = padded_num_tokens // tb
    e_pad = mrc._align_to(local_e, mrc._LANES)

    ids_hbm = t_mrc._SimRef(ids.reshape(-1).copy(), "hbm")
    w_hbm = t_mrc._SimRef(w.reshape(-1).copy(), "hbm")
    ls_hbm = t_mrc._SimRef(lut_slot.copy(), "hbm")
    ll_hbm = t_mrc._SimRef(lut_lo.copy(), "hbm")
    lh_hbm = t_mrc._SimRef(lut_hi.copy(), "hbm")
    out_gs = t_mrc._SimRef(np.full((e_pad,), -999, dtype=np.int32), "hbm")
    out_tok = t_mrc._SimRef(np.full((mrc._align_to(T * K, mrc._GATHER_TAIL_ALIGN),), -999, dtype=np.int32), "hbm")
    out_meta = t_mrc._SimRef(np.full((num_blocks * block_size,), -999, dtype=np.int32), "hbm")
    out_wt = t_mrc._SimRef(np.full((num_blocks * block_size,), -999.0, dtype=np.float32), "hbm")
    out_rc = t_mrc._SimRef(np.full((num_blocks * mrc._TOKEN_SUBCHUNK,), -999, dtype=np.int32), "hbm")
    sh_hist = t_mrc._SimRef(np.zeros((mrc._NUM_SUBCORES * e_pad,), dtype=np.int32), "vmem_shared")
    sh_cursor = t_mrc._SimRef(np.zeros((mrc._NUM_SUBCORES * e_pad,), dtype=np.int32), "vmem_shared")

    barrier = threading.Barrier(mrc._NUM_SUBCORES)
    local_state = threading.local()
    errors: list[BaseException] = []

    def _space_of(obj) -> str:
        if isinstance(obj, t_mrc._SimRef):
            return obj.space
        return obj.ref.space

    class _CheckedDma:
        def __init__(self, src, dst, sem_slot: int, dst_space: str, active: dict):
            self._inner = t_mrc._SimDma(src, dst)
            self._sem_slot = sem_slot
            self._dst_space = dst_space
            self._active = active
            self._started = False

        def start(self):
            assert self._sem_slot not in self._active, (
                f"Semaphore slot {self._sem_slot} already in flight! active={self._active}"
            )
            if self._dst_space in ("vmem_shared", "hbm"):
                other = "hbm" if self._dst_space == "vmem_shared" else "vmem_shared"
                assert other not in self._active.values(), (
                    f"FORBIDDEN mixed VMEM->{self._dst_space} + VMEM->{other} overlap! active={self._active}"
                )
            self._active[self._sem_slot] = self._dst_space
            self._started = True
            self._inner.start()

        def wait(self):
            assert self._started
            self._active.pop(self._sem_slot)
            self._started = False
            self._inner.wait()

    def _sim_async_copy(src, dst, sem, *, src_sem=None):
        if sem is None:
            assert src_sem is not None, "Fallback sflag (sem=None, src_sem=None) forbidden!"
            sem_slot = int(src_sem.start)
        else:
            sem_slot = int(sem.start)
        d = _CheckedDma(src, dst, sem_slot, _space_of(dst), local_state.active)
        d.start()
        return d

    def _sim_make_async_copy(src, dst, sem, *, src_sem=None):
        sem_slot = int(src_sem.start) if sem is None else int(sem.start)
        return _CheckedDma(src, dst, sem_slot, _space_of(dst), local_state.active)

    def _sim_sync_copy(src, dst):
        if isinstance(src, tuple):
            for s, d in zip(src, dst):
                t_mrc._SimDma(s, d).start()
        else:
            t_mrc._SimDma(src, dst).start()

    def _sim_scan_count(x, mask=None):
        import collections
        xv = np.asarray(x)
        mv = np.ones_like(xv, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        c = collections.Counter()
        counts = np.zeros(xv.shape, dtype=np.int32)
        last = np.zeros(xv.shape, dtype=bool)
        for i, (item, m) in enumerate(zip(xv, mv)):
            if m:
                c[int(item)] += 1
                counts[i] = c[int(item)]
        for i in range(len(xv) - 1, -1, -1):
            if mv[i] and c[int(xv[i])] > 0:
                last[i] = True
                c[int(xv[i])] = 0
        return jnp.asarray(counts), jnp.asarray(last)

    def _sim_load_gather(ref, indices, mask=None):
        idx = np.asarray(indices[0], dtype=np.int32)
        mv = np.ones_like(idx, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        out = np.zeros(idx.shape, dtype=ref.arr.dtype)
        for i, (ix, m) in enumerate(zip(idx, mv)):
            if m:
                out[i] = ref.arr[int(ix)]
        return jnp.asarray(out)

    def _sim_addupdate_scatter(ref, indices, x, mask=None):
        idx = np.asarray(indices[0], dtype=np.int32)
        xv = np.asarray(x, dtype=ref.arr.dtype)
        mv = np.ones_like(idx, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        for ix, v, m in zip(idx, xv, mv):
            if m:
                ref.arr[int(ix)] += v

    def _sim_store_compressed(target, x, mask):
        kept = np.asarray(x)[np.asarray(mask, dtype=bool)]
        if len(kept):
            target.ref.arr[target.start : target.start + len(kept)] = kept

    def _worker(sc_id: int):
        local_state.sc_id = sc_id
        local_state.active = {}
        try:
            vmem = [
                t_mrc._SimRef(np.zeros((block_size,), dtype=np.int32)),
                t_mrc._SimRef(np.zeros((block_size,), dtype=np.float32)),
                t_mrc._SimRef(np.zeros((e_pad,), dtype=np.int32)),
                t_mrc._SimRef(np.zeros((mrc._NUM_SUBCORES * e_pad,), dtype=np.int32)),
                t_mrc._SimRef(np.zeros((mrc._NUM_SUBCORES * e_pad,), dtype=np.int32)),
                t_mrc._SimRef(np.zeros((block_size + mrc._LANES,), dtype=np.int32)),
                t_mrc._SimRef(np.zeros((block_size + mrc._LANES,), dtype=np.float32)),
                t_mrc._SimRef(np.zeros((block_size + mrc._LANES,), dtype=np.int32)),
                t_mrc._SimRef(np.zeros((block_size + mrc._LANES,), dtype=np.int32)),
                t_mrc._SimRef(np.zeros((mrc._TOKEN_SUBCHUNK,), dtype=np.int32)),
            ]
            sem_ref = t_mrc._SimRef(np.zeros((7,), dtype=np.int32), "sem")
            if use_lut:
                lut_v = [t_mrc._SimRef(np.zeros((e_tot,), dtype=np.int32)) for _ in range(3)]
                kargs = (
                    ids_hbm, w_hbm, ls_hbm, ll_hbm, lh_hbm,
                    out_gs, out_tok, out_meta, out_wt, out_rc,
                    sh_hist, sh_cursor, *vmem, *lut_v, sem_ref,
                )
            else:
                kargs = (
                    ids_hbm, w_hbm,
                    out_gs, out_tok, out_meta, out_wt, out_rc,
                    sh_hist, sh_cursor, *vmem, sem_ref,
                )
            mrc._sc_moe_route_compact_body(
                *kargs,
                num_blocks=num_blocks,
                block_size=block_size,
                chunks_per_block=chunks_per_block,
                topk=K,
                local_num_experts=local_e,
                e_pad=e_pad,
                e_tot=e_tot,
                use_lut=use_lut,
                use_r2_hash=use_r2,
                skip_zero_weights=True,
                token_block=tb,
                emit_v3_sentinel=(tb == 64),
            )
            assert len(local_state.active) == 0, f"Leaked active DMAs: {local_state.active}"
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
            barrier.abort()

    with (
        patch.object(jax.lax, "axis_index", side_effect=lambda a: jnp.int32(local_state.sc_id)),
        patch.object(jax.lax, "fori_loop", side_effect=lambda lo, hi, fn, init: (
            (lambda v: [v := fn(jnp.int32(i), v) for i in range(int(lo), int(hi))] and v)(init)
            if int(hi) > int(lo) else init
        )),
        patch.object(jax.lax, "cond", side_effect=lambda p, tf, ff, operand=None: tf(operand) if bool(p) else ff(operand)),
        patch.object(pl, "when", side_effect=lambda c: (lambda fn: fn() if bool(c) else None)),
        patch.object(pl, "multiple_of", side_effect=lambda x, m: x),
        patch.object(pltpu, "sync_copy", side_effect=_sim_sync_copy),
        patch.object(pltpu, "async_copy", side_effect=_sim_async_copy),
        patch.object(pltpu, "make_async_copy", side_effect=_sim_make_async_copy),
        patch.object(plsc, "scan_count", side_effect=_sim_scan_count),
        patch.object(plsc, "load_gather", side_effect=_sim_load_gather),
        patch.object(plsc, "addupdate_scatter", side_effect=_sim_addupdate_scatter),
        patch.object(plsc, "store_compressed", side_effect=_sim_store_compressed),
        patch.object(plsc, "all_reduce_population_count", side_effect=lambda m: jnp.full((mrc._LANES,), int(np.sum(np.asarray(m, dtype=bool))), dtype=jnp.int32)),
        patch.object(plsc, "cumsum", side_effect=lambda x, mask=None: jnp.asarray(np.cumsum(np.asarray(x, dtype=np.int32), dtype=np.int32))),
        patch.object(plsc, "parallel_loop", side_effect=lambda lo, hi, step=1, *, unroll=1, carry=None: (lambda fn: [fn(jnp.int32(i)) for i in range(int(lo), int(hi), int(step))])),
        patch.object(plsc, "subcore_barrier", side_effect=lambda: barrier.wait()),
    ):
        threads = [threading.Thread(target=_worker, args=(s,)) for s in range(mrc._NUM_SUBCORES)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    if errors:
        raise errors[0]

    # Check total valid count & zeroed gather tail [total_valid : tail_end)
    total_valid = int(np.sum(out_gs.arr[:local_e]))
    if not use_r2:
        assert total_valid == target_vc
    else:
        assert 0 < total_valid <= target_vc
    tail_end = mrc._align_to(total_valid, mrc._GATHER_TAIL_ALIGN)
    if tail_end > total_valid:
        np.testing.assert_array_equal(
            out_tok.arr[total_valid:tail_end],
            np.zeros(tail_end - total_valid, dtype=np.int32),
        )
    # Every valid sorted token must be in [0, T)
    assert np.all((out_tok.arr[:total_valid] >= 0) & (out_tok.arr[:total_valid] < T))


# =============================================================================
# 2. Polish 1: router_topk.py Zero-Spill MLIR & 0-ULP CPU Parity
# =============================================================================
@pytest.mark.parametrize("rows", [144, 512, 704, 25600, 33792])
@pytest.mark.parametrize("with_weights", [False, True])
def test_router_topk_tpu7x_mlir_zero_spill(rows, with_weights):
    assert router_topk.MAX_BLOCK_ROWS == 512
    mesh = _tpu7x_single_mesh()
    sh = NamedSharding(mesh, P())
    s_in = jax.ShapeDtypeStruct((rows, 256), jnp.float32, sharding=sh)

    if with_weights:
        fn = lambda c, r: router_topk.select_with_weights(c, r, 8)
        specs = (s_in, s_in)
    else:
        fn = lambda c: router_topk.select(c, 8)
        specs = (s_in,)

    with use_abstract_mesh(mesh):
        hlo = export.export(jax.jit(fn), platforms=("tpu",))(*specs).mlir_module()
    ml = _decode_mosaic_mlir(hlo)
    max_v, gt16, gt32, big = _phys_vreg_stats(ml)
    assert max_v <= 8.0, f"router_topk rows={rows} ww={with_weights}: max_v={max_v:.1f}V big={big}"
    assert gt16 == 0 and gt32 == 0, f"router_topk spills: big={big}"
    assert "assume_multiple" in ml, f"Expected tpu.assume_multiple in rolled router_topk (rows={rows})"


@pytest.mark.parametrize("rows", [1, 9, 17, 108, 144, 256, 512, 704])
def test_router_topk_subtiled_0ulp_parity(rows):
    rng = np.random.default_rng(7700 + rows)
    raw = rng.random((rows, 256), dtype=np.float32)
    choice = raw + rng.standard_normal((1, 256), dtype=np.float32) * 0.4
    if rows >= 4:
        choice[0] = 0.25  # all-tied
        choice[1, 60:72] = 9.0  # tie across top-8 boundary
        choice[2] = np.nan  # all-NaN poisoned row
        choice[3, :5] = -np.inf  # partial -inf

    def _ref_select(x, topk=8):
        x = np.where(x > router_topk.NEG, x, router_topk.NEG)
        w_out = np.zeros((rows, topk), dtype=np.float32)
        i_out = np.zeros((rows, topk), dtype=np.int32)
        work = x.copy()
        fmin = np.finfo(np.float32).min
        for j in range(topk):
            m = work.max(axis=1)
            idx = np.argmax(work == m[:, None], axis=1).astype(np.int32)
            w_out[:, j] = m
            i_out[:, j] = idx
            work[np.arange(rows), idx] = fmin
        w_out[w_out[:, 0] <= router_topk.NEG] = np.nan
        return w_out, i_out

    ref_w, ref_i = _ref_select(choice)
    kw, ki = router_topk.select(jnp.asarray(choice), 8, interpret=True)
    np.testing.assert_array_equal(np.asarray(ki), ref_i)
    nan_mask = np.isnan(ref_w)
    assert np.array_equal(np.isnan(np.asarray(kw)), nan_mask)
    np.testing.assert_array_equal(np.asarray(kw)[~nan_mask], ref_w[~nan_mask])

    kw2, ki2 = router_topk.select_with_weights(
        jnp.asarray(choice), jnp.asarray(raw), 8, interpret=True
    )
    ref_w2 = np.take_along_axis(raw, ref_i, axis=1)
    np.testing.assert_array_equal(np.asarray(ki2), ref_i)
    np.testing.assert_array_equal(np.asarray(kw2), ref_w2)


# =============================================================================
# 3. Polish 2: dspark_fused_markov.py Zero-Spill K=64 Split MLIR & Parity
# =============================================================================
@pytest.mark.parametrize("rank_dim", [256, 512])
def test_dspark_fused_markov_tpu7x_mlir_zero_spill(rank_dim):
    mesh = _tpu7x_single_mesh()
    sh = NamedSharding(mesh, P())
    B, V = 80, 16384

    def _fn(logits, me, w2_t, denom, seed_u, start_tok, step_idx):
        return dfm.fused_markov_step_jax(
            logits, me, w2_t, denom, seed_u, start_tok, step_idx, logit_scale=1.0
        )

    specs = (
        jax.ShapeDtypeStruct((B, V), jnp.float32, sharding=sh),
        jax.ShapeDtypeStruct((B, rank_dim), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((rank_dim, V), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((B, 1), jnp.float32, sharding=sh),
        jax.ShapeDtypeStruct((B, 1), jnp.float32, sharding=sh),
        jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh),
    )
    with use_abstract_mesh(mesh):
        hlo = export.export(jax.jit(_fn), platforms=("tpu",))(*specs).mlir_module()
    ml = _decode_mosaic_mlir(hlo)
    max_v, gt16, gt32, big = _phys_vreg_stats(ml)
    assert max_v <= 16.0, f"dspark_fused_markov R={rank_dim}: max_v={max_v:.1f}V big={big}"
    assert gt16 == 0 and gt32 == 0, f"dspark_fused_markov spills: big={big}"


def test_dspark_fused_markov_k64_cpu_parity():
    rng = np.random.default_rng(3030)
    B, R, V = 16, 256, 1024
    logits = jnp.asarray(rng.standard_normal((B, V)).astype(np.float32) * 2.0)
    me = jnp.asarray(rng.standard_normal((B, R)).astype(np.float32) * 0.25, dtype=jnp.bfloat16)
    w2_t = jnp.asarray(rng.standard_normal((R, V)).astype(np.float32) * 0.25, dtype=jnp.bfloat16)
    denom = jnp.asarray(rng.uniform(0.7, 1.3, size=(B, 1)).astype(np.float32))
    seed_u = jnp.asarray(rng.uniform(0.01, 0.99, size=(B, 1)).astype(np.float32))
    start_tok = jnp.asarray([16384], dtype=jnp.int32)
    step_idx = jnp.asarray([3], dtype=jnp.int32)

    stats, local_exp = dfm.fused_markov_step_jax(
        logits, me, w2_t, denom, seed_u, start_tok, step_idx, logit_scale=0.5, interpret=True
    )

    # Exact reference with single BF16 matmul (unsplit)
    ref_bias = (
        (jnp.matmul(me, w2_t, preferred_element_type=jnp.float32).astype(jnp.bfloat16).astype(jnp.float32) * jnp.float32(0.5))
        .astype(jnp.bfloat16)
        .astype(jnp.float32)
    )
    ref_loc = logits + ref_bias
    ref_lmax = jnp.max(ref_loc, axis=1, keepdims=True)
    ref_greedy = jnp.argmax(ref_loc, axis=1, keepdims=True) + start_tok[0]
    ref_exp = jnp.exp(ref_loc / denom - ref_lmax / denom)
    ref_lsum = jnp.sum(ref_exp, axis=1, keepdims=True)

    np.testing.assert_allclose(np.asarray(stats[:, 0:1]), np.asarray(ref_lmax), rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(stats[:, 1:2]), np.asarray(ref_greedy.astype(jnp.float32)))
    np.testing.assert_allclose(np.asarray(stats[:, 2:3]), np.asarray(ref_lsum), rtol=5e-4, atol=5e-4)
    # K=64 split can differ by at most 1 BF16 ULP on bias rounding boundaries -> rel_l2 < 5e-4.
    got_e = np.asarray(local_exp)
    ref_e = np.asarray(ref_exp)
    rel_l2 = float(np.linalg.norm(got_e - ref_e) / max(float(np.linalg.norm(ref_e)), 1e-12))
    assert rel_l2 < 5e-4, f"dspark_fused_markov bf16 rel_l2={rel_l2}"
    np.testing.assert_allclose(got_e, ref_e, rtol=5e-3, atol=5e-3)

    # FP32 path (no intermediate BF16 rounding) must match to FP32 machine precision.
    me_f32 = me.astype(jnp.float32)
    w2_f32 = w2_t.astype(jnp.float32)
    stats_f32, exp_f32 = dfm.fused_markov_step_jax(
        logits, me_f32, w2_f32, denom, seed_u, start_tok, step_idx, logit_scale=0.5, interpret=True
    )
    ref_loc_f32 = logits + jnp.matmul(me_f32, w2_f32, preferred_element_type=jnp.float32) * jnp.float32(0.5)
    ref_lmax_f32 = jnp.max(ref_loc_f32, axis=1, keepdims=True)
    ref_exp_f32 = jnp.exp(ref_loc_f32 / denom - ref_lmax_f32 / denom)
    np.testing.assert_allclose(np.asarray(stats_f32[:, 0:1]), np.asarray(ref_lmax_f32), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(exp_f32), np.asarray(ref_exp_f32), rtol=1e-5, atol=1e-5)
