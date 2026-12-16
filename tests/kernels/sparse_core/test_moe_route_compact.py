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
"""Unit tests & TPU7x Mosaic MLIR export verification for ERGO_SP_FUSED_MOE_ROUTE."""

from __future__ import annotations

import collections
import os
import sys
import types
import warnings
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
from jax.sharding import (
    AbstractDevice,
    AbstractMesh,
    NamedSharding,
    PartitionSpec as P,
    use_abstract_mesh,
)

from vllm_torchtpu.kernels.sparse_core import moe_route_compact as mrc
from vllm_torchtpu.kernels.sparse_core import ragged_gather_reduce_v3 as rgr3


def _import_fused_moe_gmm():
    """Import fused_moe_gmm cleanly even in minimal CPU venvs without torch."""
    if "vllm_torchtpu.layers" not in sys.modules:
        pkg = types.ModuleType("vllm_torchtpu.layers")
        pkg.__path__ = [
            os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(mrc.__file__))),
                "layers",
            )
        ]
        sys.modules["vllm_torchtpu.layers"] = pkg
    from vllm_torchtpu.layers.core import fused_moe_gmm as fmg

    return fmg


class _SimSlice:
    def __init__(self, ref: "_SimRef", start: int, size: int):
        self.ref = ref
        self.start = int(start)
        self.size = int(size)


class _SimIndirect:
    def __init__(self, ref: "_SimRef", idx_ref: "_SimRef | _SimSlice", ignored_value: int | None):
        self.ref = ref
        self.idx_ref = idx_ref
        self.ignored_value = ignored_value


class _SimAt:
    def __init__(self, ref: "_SimRef"):
        self.ref = ref

    def __getitem__(self, key):
        if isinstance(key, pl.Slice):
            return _SimSlice(self.ref, int(key.start), int(key.size))
        if isinstance(key, plsc.Indices):
            return _SimIndirect(self.ref, key.values, key.ignored_value)
        if isinstance(key, int):
            return _SimSlice(self.ref, key, 1)
        raise TypeError(f"Unsupported .at key: {type(key)}")


class _SimRef:
    """Exact NumPy-backed ref emulating SparseCore VMEM / VMEM_SHARED / HBM."""

    def __init__(self, arr: np.ndarray, space: str = "vmem"):
        self.arr = arr
        self.space = space

    @property
    def shape(self):
        return self.arr.shape

    @property
    def dtype(self):
        return self.arr.dtype

    @property
    def at(self):
        return _SimAt(self)

    def __getitem__(self, key):
        if key is Ellipsis:
            return jnp.asarray(self.arr.copy())
        if isinstance(key, pl.Slice):
            s = int(key.start)
            e = s + int(key.size)
            assert 0 <= s and e <= self.arr.shape[0], f"OOB read [{s}:{e}] on {self.arr.shape}"
            return jnp.asarray(self.arr[s:e].copy())
        return jnp.asarray(self.arr[key])

    def __setitem__(self, key, val):
        v = np.asarray(val, dtype=self.arr.dtype)
        if key is Ellipsis:
            assert v.shape == self.arr.shape
            self.arr[...] = v
        elif isinstance(key, pl.Slice):
            s = int(key.start)
            e = s + int(key.size)
            assert 0 <= s and e <= self.arr.shape[0], f"OOB write [{s}:{e}] on {self.arr.shape}"
            self.arr[s:e] = v
        else:
            self.arr[key] = v


class _SimDma:
    def __init__(self, src, dst):
        self.src = src
        self.dst = dst

    def start(self):
        if isinstance(self.dst, _SimIndirect):
            src_vals = _read_target(self.src)
            idx_vals = np.asarray(_read_target(self.dst.idx_ref), dtype=np.int32)
            assert src_vals.shape == idx_vals.shape
            for val, idx in zip(src_vals, idx_vals):
                if self.dst.ignored_value is not None and int(idx) == int(self.dst.ignored_value):
                    continue
                assert 0 <= int(idx) < self.dst.ref.arr.shape[0], (
                    f"Indirect scatter OOB idx={idx} for len={self.dst.ref.arr.shape[0]}"
                )
                self.dst.ref.arr[int(idx)] = val
        else:
            val = _read_target(self.src)
            _write_target(self.dst, val)

    def wait(self):
        return None


def _read_target(obj) -> np.ndarray:
    if isinstance(obj, _SimRef):
        return obj.arr.copy()
    if isinstance(obj, _SimSlice):
        assert 0 <= obj.start and obj.start + obj.size <= obj.ref.arr.shape[0]
        return obj.ref.arr[obj.start : obj.start + obj.size].copy()
    raise TypeError(f"Unsupported DMA src: {type(obj)}")


def _write_target(obj, val: np.ndarray):
    if isinstance(obj, _SimRef):
        assert val.shape == obj.arr.shape
        obj.arr[...] = val
    elif isinstance(obj, _SimSlice):
        assert 0 <= obj.start and obj.start + obj.size <= obj.ref.arr.shape[0]
        obj.ref.arr[obj.start : obj.start + obj.size] = val
    else:
        raise TypeError(f"Unsupported DMA dst: {type(obj)}")


def _simulate_sc_moe_route_and_compact(
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    *,
    local_num_experts: int,
    num_row_partitions: int,
    lut_slot: jax.Array | None = None,
    lut_lo: jax.Array | None = None,
    lut_hi: jax.Array | None = None,
    e_tot: int = 256,
    skip_zero_weights: bool = True,
    use_r2_hash: bool = False,
):
    """Execute production _sc_moe_route_compact_body across all 16 subcores in lockstep."""
    num_tokens, topk = topk_ids.shape
    block_size = mrc._TOKEN_BLOCK * topk
    chunks_per_block = block_size // mrc._LANES
    token_alignment = num_row_partitions * mrc._TOKEN_BLOCK
    padded_num_tokens = mrc._align_to(num_tokens, token_alignment)
    num_blocks = padded_num_tokens // mrc._TOKEN_BLOCK
    e_pad = mrc._align_to(local_num_experts, mrc._LANES)
    use_lut = lut_slot is not None

    ids_2d = np.asarray(topk_ids, dtype=np.int32)
    w_2d = np.asarray(topk_weights, dtype=np.float32)
    if padded_num_tokens > num_tokens:
        pad_t = padded_num_tokens - num_tokens
        ids_2d = np.pad(ids_2d, ((0, pad_t), (0, 0)), constant_values=-1)
        w_2d = np.pad(w_2d, ((0, pad_t), (0, 0)), constant_values=0.0)
    ids_hbm = _SimRef(ids_2d.reshape(num_blocks * block_size).copy(), "hbm")
    w_hbm = _SimRef(w_2d.reshape(num_blocks * block_size).copy(), "hbm")

    if use_lut:
        e_lut = mrc._align_to(e_tot, mrc._LANES)
        ls = np.asarray(lut_slot, dtype=np.int32)
        ll = np.asarray(lut_lo, dtype=np.int32)
        lh = np.asarray(lut_hi, dtype=np.int32)
        if ls.shape[0] < e_lut:
            pad_e = e_lut - ls.shape[0]
            ls = np.pad(ls, (0, pad_e), constant_values=-1)
            ll = np.pad(ll, (0, pad_e), constant_values=256)
            lh = np.pad(lh, (0, pad_e), constant_values=0)
        lut_slot_hbm = _SimRef(ls.copy(), "hbm")
        lut_lo_hbm = _SimRef(ll.copy(), "hbm")
        lut_hi_hbm = _SimRef(lh.copy(), "hbm")

    out_gs_hbm = _SimRef(np.full((e_pad,), -999, dtype=np.int32), "hbm")
    out_tok_len = mrc._align_to(num_tokens * topk, mrc._GATHER_TAIL_ALIGN)
    out_tok_hbm = _SimRef(np.full((out_tok_len,), -999, dtype=np.int32), "hbm")
    out_meta_hbm = _SimRef(np.full((num_blocks * block_size,), -999, dtype=np.int32), "hbm")
    out_wt_hbm = _SimRef(np.full((num_blocks * block_size,), -999.0, dtype=np.float32), "hbm")
    out_rc_hbm = _SimRef(np.full((num_blocks * mrc._TOKEN_SUBCHUNK,), -999, dtype=np.int32), "hbm")
    sh_hist = _SimRef(np.zeros((mrc._NUM_SUBCORES * e_pad,), dtype=np.int32), "vmem_shared")
    sh_cursor = _SimRef(np.zeros((mrc._NUM_SUBCORES * e_pad,), dtype=np.int32), "vmem_shared")

    # Simulate exact 3 barrier-separated phases using 16 threads synchronized at subcore_barrier!
    import threading

    barrier = threading.Barrier(mrc._NUM_SUBCORES)
    local_state = threading.local()

    def _sim_axis_index(axis_name):
        assert axis_name == "subcore"
        return jnp.int32(local_state.sc_id)

    def _sim_sync_copy(src, dst):
        if isinstance(src, tuple):
            for s, d in zip(src, dst):
                _SimDma(s, d).start()
        else:
            _SimDma(src, dst).start()

    def _sim_async_copy(src, dst, sem, *, src_sem=None):
        if sem is None:
            assert src_sem is not None, (
                "Fallback sflag push stream (sem=None, src_sem=None) forbidden on libtpu 0.0.50!"
            )
        d = _SimDma(src, dst)
        d.start()
        return d

    def _sim_make_async_copy(src, dst, sem):
        del sem
        return _SimDma(src, dst)

    def _sim_scan_count(x, mask=None):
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
                assert 0 <= int(ix) < ref.arr.shape[0]
                out[i] = ref.arr[int(ix)]
        return jnp.asarray(out)

    def _sim_addupdate_scatter(ref, indices, x, mask=None):
        idx = np.asarray(indices[0], dtype=np.int32)
        xv = np.asarray(x, dtype=ref.arr.dtype)
        mv = np.ones_like(idx, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        for ix, v, m in zip(idx, xv, mv):
            if m:
                assert 0 <= int(ix) < ref.arr.shape[0]
                ref.arr[int(ix)] += v

    def _sim_store_compressed(target, x, mask):
        xv = np.asarray(x)
        mv = np.asarray(mask, dtype=bool)
        kept = xv[mv]
        if len(kept):
            assert isinstance(target, _SimSlice)
            s = target.start
            assert 0 <= s and s + len(kept) <= target.ref.arr.shape[0]
            target.ref.arr[s : s + len(kept)] = kept

    def _sim_popcount(mask):
        n = int(np.sum(np.asarray(mask, dtype=bool)))
        return jnp.full((mrc._LANES,), n, dtype=jnp.int32)

    def _sim_cumsum(x, mask=None):
        xv = np.asarray(x, dtype=np.int32)
        if mask is not None:
            xv = np.where(np.asarray(mask, dtype=bool), xv, 0)
        return jnp.asarray(np.cumsum(xv, dtype=np.int32))

    def _sim_parallel_loop(lower, upper, step=1, *, unroll=1, carry=None):
        del unroll
        def deco(fn):
            c = carry
            for i in range(int(lower), int(upper), int(step)):
                if carry is None:
                    fn(jnp.int32(i))
                else:
                    c = fn(jnp.int32(i), c)
            return c
        return deco

    def _sim_fori_loop(lower, upper, body_fun, init_val):
        val = init_val
        for i in range(int(lower), int(upper)):
            val = body_fun(jnp.int32(i), val)
        return val

    def _sim_when(cond):
        def deco(fn):
            if bool(cond):
                fn()
        return deco

    def _sim_cond(pred, true_fun, false_fun, operand):
        return true_fun(operand) if bool(pred) else false_fun(operand)

    def _sim_multiple_of(x, m):
        assert int(x) % int(m) == 0, f"{int(x)} is not a multiple of {int(m)}"
        return x

    errors: list[BaseException] = []

    def _worker(sc_id: int):
        local_state.sc_id = sc_id
        try:
            ids_blk = _SimRef(np.zeros((block_size,), dtype=np.int32))
            w_blk = _SimRef(np.zeros((block_size,), dtype=np.float32))
            hist_loc = _SimRef(np.zeros((e_pad,), dtype=np.int32))
            all_hist = _SimRef(np.zeros((mrc._NUM_SUBCORES * e_pad,), dtype=np.int32))
            all_cur = _SimRef(np.zeros((mrc._NUM_SUBCORES * e_pad,), dtype=np.int32))
            meta_blk = _SimRef(np.zeros((block_size + mrc._LANES,), dtype=np.int32))
            wt_blk = _SimRef(np.zeros((block_size + mrc._LANES,), dtype=np.float32))
            comp_tok = _SimRef(np.zeros((block_size + mrc._LANES,), dtype=np.int32))
            comp_pos = _SimRef(np.zeros((block_size + mrc._LANES,), dtype=np.int32))
            rc_blk = _SimRef(np.zeros((mrc._TOKEN_SUBCHUNK,), dtype=np.int32))
            sem_ref = _SimRef(np.zeros((7,), dtype=np.int32), "sem")
            if use_lut:
                lut_slot_v = _SimRef(np.zeros((e_lut,), dtype=np.int32))
                lut_lo_v = _SimRef(np.zeros((e_lut,), dtype=np.int32))
                lut_hi_v = _SimRef(np.zeros((e_lut,), dtype=np.int32))
                kargs = (
                    ids_hbm, w_hbm, lut_slot_hbm, lut_lo_hbm, lut_hi_hbm,
                    out_gs_hbm, out_tok_hbm, out_meta_hbm, out_wt_hbm, out_rc_hbm,
                    sh_hist, sh_cursor,
                    ids_blk, w_blk, hist_loc, all_hist, all_cur,
                    meta_blk, wt_blk, comp_tok, comp_pos, rc_blk,
                    lut_slot_v, lut_lo_v, lut_hi_v,
                    sem_ref,
                )
            else:
                kargs = (
                    ids_hbm, w_hbm,
                    out_gs_hbm, out_tok_hbm, out_meta_hbm, out_wt_hbm, out_rc_hbm,
                    sh_hist, sh_cursor,
                    ids_blk, w_blk, hist_loc, all_hist, all_cur,
                    meta_blk, wt_blk, comp_tok, comp_pos, rc_blk,
                    sem_ref,
                )
            mrc._sc_moe_route_compact_body(
                *kargs,
                num_blocks=num_blocks,
                block_size=block_size,
                chunks_per_block=chunks_per_block,
                topk=topk,
                local_num_experts=local_num_experts,
                e_pad=e_pad,
                e_tot=e_tot,
                use_lut=use_lut,
                use_r2_hash=use_r2_hash,
                skip_zero_weights=skip_zero_weights,
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
            barrier.abort()

    with (
        patch.object(jax.lax, "axis_index", side_effect=_sim_axis_index),
        patch.object(jax.lax, "fori_loop", side_effect=_sim_fori_loop),
        patch.object(jax.lax, "cond", side_effect=_sim_cond),
        patch.object(pl, "when", side_effect=_sim_when),
        patch.object(pl, "multiple_of", side_effect=_sim_multiple_of),
        patch.object(pltpu, "sync_copy", side_effect=_sim_sync_copy),
        patch.object(pltpu, "async_copy", side_effect=_sim_async_copy),
        patch.object(pltpu, "make_async_copy", side_effect=_sim_make_async_copy),
        patch.object(plsc, "scan_count", side_effect=_sim_scan_count),
        patch.object(plsc, "load_gather", side_effect=_sim_load_gather),
        patch.object(plsc, "addupdate_scatter", side_effect=_sim_addupdate_scatter),
        patch.object(plsc, "store_compressed", side_effect=_sim_store_compressed),
        patch.object(plsc, "all_reduce_population_count", side_effect=_sim_popcount),
        patch.object(plsc, "cumsum", side_effect=_sim_cumsum),
        patch.object(plsc, "parallel_loop", side_effect=_sim_parallel_loop),
        patch.object(plsc, "subcore_barrier", side_effect=lambda: barrier.wait()),
    ):
        threads = [threading.Thread(target=_worker, args=(s,)) for s in range(mrc._NUM_SUBCORES)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    if errors:
        raise errors[0]

    return (
        jnp.asarray(out_gs_hbm.arr[:local_num_experts]),
        jnp.asarray(out_tok_hbm.arr[: num_tokens * topk]),
        jnp.asarray(out_meta_hbm.arr),
        jnp.asarray(out_wt_hbm.arr),
        jnp.asarray(out_rc_hbm.arr),
    )


def _reference_route_and_compact(local_ids, weights, local_e, nrp, skip_zero_weights=True):
    fmg = _import_fused_moe_gmm()
    T, K = local_ids.shape
    ids_flat = local_ids.reshape(-1)
    w_flat = weights.astype(jnp.float32).reshape(-1)
    valid = (ids_flat >= 0) & (ids_flat < local_e)
    if skip_zero_weights:
        valid = valid & (w_flat != 0.0)
    sort_keys = jnp.where(valid, ids_flat, local_e)
    rev, bcnt = fmg._counting_sort_positions(sort_keys, local_e + 1)
    ref_gs = bcnt[:local_e]
    order = jnp.argsort(sort_keys, stable=True)
    tok_flat = jnp.arange(T, dtype=jnp.int32).repeat(K)
    ref_tok = tok_flat[order]
    ref_rm, ref_rw, ref_rc, _, _, _ = rgr3._prepare_route_metadata(
        rev, w_flat, valid, K, nrp
    )
    return ref_gs, ref_tok, ref_rm, ref_rw, ref_rc


@pytest.mark.parametrize("my_rank", [0, 3, 7, 15])
@pytest.mark.parametrize("nrp", [4, 8])
def test_sc_moe_route_compact_r2_fused_lut_bit_exact(my_rank, nrp):
    fmg = _import_fused_moe_gmm()
    rng = np.random.default_rng(100 + my_rank * 17 + nrp)
    T, K = 1024, 8
    ids = jnp.asarray(rng.integers(0, 256, size=(T, K), dtype=np.int32))
    # Inject a few invalid/OOB expert IDs and zero-weight padded rows.
    ids = ids.at[5, 2].set(-1).at[17, 5].set(256)
    w = jnp.asarray(rng.uniform(0.05, 0.5, size=(T, K)).astype(np.float32))
    w = w.at[975:].set(0.0)

    ref_local_ids, ref_w = fmg.route_replicated_prefill_experts(
        ids, w, jnp.int32(my_rank), ep_size=16, n_prim=16, ep_num_replicas=2, mode="load", min_tok=8
    )
    ref_gs, ref_tok, ref_rm, ref_rw, ref_rc = _reference_route_and_compact(
        ref_local_ids, ref_w, local_e=32, nrp=nrp, skip_zero_weights=True
    )

    lut_slot, lut_lo, lut_hi = fmg._compute_r2_prefill_load_luts(
        ids, w, jnp.int32(my_rank), ep_size=16, n_prim=16, ep_num_replicas=2, min_tok=8
    )
    gs, tok, rm, rw, rc = _simulate_sc_moe_route_and_compact(
        ids, w,
        local_num_experts=32, num_row_partitions=nrp,
        lut_slot=lut_slot, lut_lo=lut_lo, lut_hi=lut_hi,
        e_tot=256, skip_zero_weights=True, use_r2_hash=True,
    )
    valid_cnt = int(ref_gs.sum())
    assert valid_cnt > 0
    np.testing.assert_array_equal(np.asarray(gs), np.asarray(ref_gs))
    np.testing.assert_array_equal(np.asarray(tok[:valid_cnt]), np.asarray(ref_tok[:valid_cnt]))
    # ragged_gather_v2 tail [valid_cnt .. cdiv(valid_cnt, 2048)*2048) must be zeroed.
    tail_end = min(len(tok), mrc._align_to(valid_cnt, mrc._GATHER_TAIL_ALIGN))
    np.testing.assert_array_equal(
        np.asarray(tok[valid_cnt:tail_end]),
        np.zeros(tail_end - valid_cnt, dtype=np.int32),
    )
    np.testing.assert_array_equal(np.asarray(rc), np.asarray(ref_rc))
    np.testing.assert_array_equal(np.asarray(rm), np.asarray(ref_rm))
    np.testing.assert_array_equal(np.asarray(rw), np.asarray(ref_rw))


@pytest.mark.parametrize("my_rank", [0, 8, 15])
def test_sc_moe_route_compact_r1_ep_lut_bit_exact(my_rank):
    rng = np.random.default_rng(200 + my_rank)
    T, K = 512, 8
    ids = jnp.asarray(rng.integers(0, 256, size=(T, K), dtype=np.int32))
    w = jnp.asarray(rng.uniform(0.05, 0.5, size=(T, K)).astype(np.float32))
    w = w.at[490:].set(0.0)
    experts_start = jnp.int32(my_rank * 16)
    local_ids = ids - experts_start
    valid = (local_ids >= 0) & (local_ids < 16)
    ref_ids = jnp.where(valid, local_ids, -1)
    ref_w = jnp.where(valid, w, 0.0)

    ref_gs, ref_tok, ref_rm, ref_rw, ref_rc = _reference_route_and_compact(
        ref_ids, ref_w, local_e=16, nrp=4, skip_zero_weights=True
    )
    lut_slot, lut_lo, lut_hi = mrc.build_r1_ep_luts(
        experts_start, e_tot=256, active_local_experts=16
    )
    gs, tok, rm, rw, rc = _simulate_sc_moe_route_and_compact(
        ids, w,
        local_num_experts=16, num_row_partitions=4,
        lut_slot=lut_slot, lut_lo=lut_lo, lut_hi=lut_hi,
        e_tot=256, skip_zero_weights=True, use_r2_hash=False,
    )
    valid_cnt = int(ref_gs.sum())
    np.testing.assert_array_equal(np.asarray(gs), np.asarray(ref_gs))
    np.testing.assert_array_equal(np.asarray(tok[:valid_cnt]), np.asarray(ref_tok[:valid_cnt]))
    tail_end = min(len(tok), mrc._align_to(valid_cnt, mrc._GATHER_TAIL_ALIGN))
    np.testing.assert_array_equal(
        np.asarray(tok[valid_cnt:tail_end]),
        np.zeros(tail_end - valid_cnt, dtype=np.int32),
    )
    np.testing.assert_array_equal(np.asarray(rc), np.asarray(ref_rc))
    np.testing.assert_array_equal(np.asarray(rm), np.asarray(ref_rm))
    np.testing.assert_array_equal(np.asarray(rw), np.asarray(ref_rw))


def test_sc_moe_route_compact_edge_cases_count128_empty_dense_unaligned():
    rng = np.random.default_rng(777)

    # 1. Exact count==128 paired block (rc MUST stay 128) AND non-paired count==128 (rc MUST bump to 129)
    ids_p = np.full((256, 8), -1, dtype=np.int32)
    w_p = np.zeros((256, 8), dtype=np.float32)
    ids_p[:64, 0] = rng.integers(0, 32, size=(64,))
    ids_p[:64, 4] = rng.integers(0, 32, size=(64,))
    w_p[:64, 0] = 0.35
    w_p[:64, 4] = 0.65
    # Block 1: count=128 with odd token multiplicity (token 64 has 3 routes,
    # token 65 has 1 route -> adjacent pair (2, 3) is (0, 1) -> NOT paired -> rc MUST bump to 129!)
    ids_p[64, :3] = rng.integers(0, 32, size=(3,))
    w_p[64, :3] = 0.25
    ids_p[65, 0] = rng.integers(0, 32)
    w_p[65, 0] = 0.25
    ids_p[66:97, :4] = rng.integers(0, 32, size=(31, 4))
    w_p[66:97, :4] = 0.25
    ref_gs, ref_tok, ref_rm, ref_rw, ref_rc = _reference_route_and_compact(
        jnp.asarray(ids_p), jnp.asarray(w_p), local_e=32, nrp=4
    )
    assert int(ref_rc[0]) == 128 and int(ref_rc[16]) == 129
    gs, tok, rm, rw, rc = _simulate_sc_moe_route_and_compact(
        jnp.asarray(ids_p), jnp.asarray(w_p), local_num_experts=32, num_row_partitions=4
    )
    vc = int(ref_gs.sum())
    np.testing.assert_array_equal(np.asarray(gs), np.asarray(ref_gs))
    np.testing.assert_array_equal(np.asarray(tok[:vc]), np.asarray(ref_tok[:vc]))
    tail_end = min(len(tok), mrc._align_to(vc, mrc._GATHER_TAIL_ALIGN))
    np.testing.assert_array_equal(
        np.asarray(tok[vc:tail_end]),
        np.zeros(tail_end - vc, dtype=np.int32),
    )
    np.testing.assert_array_equal(np.asarray(rc), np.asarray(ref_rc))
    np.testing.assert_array_equal(np.asarray(rm), np.asarray(ref_rm))
    np.testing.assert_array_equal(np.asarray(rw), np.asarray(ref_rw))

    # 2. All-empty rank (0 valid routes)
    ids_e = jnp.full((256, 8), -1, dtype=jnp.int32)
    w_e = jnp.zeros((256, 8), dtype=jnp.float32)
    ref_gs, _, ref_rm, ref_rw, ref_rc = _reference_route_and_compact(ids_e, w_e, local_e=32, nrp=4)
    gs, _, rm, rw, rc = _simulate_sc_moe_route_and_compact(ids_e, w_e, local_num_experts=32, num_row_partitions=4)
    np.testing.assert_array_equal(np.asarray(gs), np.asarray(ref_gs))
    np.testing.assert_array_equal(np.asarray(rc), np.asarray(ref_rc))
    np.testing.assert_array_equal(np.asarray(rm), np.asarray(ref_rm))
    np.testing.assert_array_equal(np.asarray(rw), np.asarray(ref_rw))

    # 3. 100% dense valid routes (all 2048 routes active!)
    ids_d = jnp.asarray(rng.integers(0, 32, size=(256, 8), dtype=np.int32))
    w_d = jnp.asarray(rng.uniform(0.1, 1.0, size=(256, 8)).astype(np.float32))
    ref_gs, ref_tok, ref_rm, ref_rw, ref_rc = _reference_route_and_compact(ids_d, w_d, local_e=32, nrp=4)
    gs, tok, rm, rw, rc = _simulate_sc_moe_route_and_compact(ids_d, w_d, local_num_experts=32, num_row_partitions=4)
    vc = int(ref_gs.sum())
    assert vc == 2048
    np.testing.assert_array_equal(np.asarray(gs), np.asarray(ref_gs))
    np.testing.assert_array_equal(np.asarray(tok[:vc]), np.asarray(ref_tok[:vc]))
    np.testing.assert_array_equal(np.asarray(rc), np.asarray(ref_rc))
    np.testing.assert_array_equal(np.asarray(rm), np.asarray(ref_rm))
    np.testing.assert_array_equal(np.asarray(rw), np.asarray(ref_rw))

    # 4. Unaligned num_tokens (192 padded to 256 with nrp=4)
    ids_u = jnp.asarray(np.where(rng.random((192, 8)) < 0.15, rng.integers(0, 32, size=(192, 8)), -1).astype(np.int32))
    w_u = jnp.asarray(rng.uniform(0.1, 0.9, size=(192, 8)).astype(np.float32))
    ref_gs, ref_tok, ref_rm, ref_rw, ref_rc = _reference_route_and_compact(ids_u, w_u, local_e=32, nrp=4)
    gs, tok, rm, rw, rc = _simulate_sc_moe_route_and_compact(ids_u, w_u, local_num_experts=32, num_row_partitions=4)
    vc = int(ref_gs.sum())
    np.testing.assert_array_equal(np.asarray(gs), np.asarray(ref_gs))
    np.testing.assert_array_equal(np.asarray(tok[:vc]), np.asarray(ref_tok[:vc]))
    tail_end = min(len(tok), mrc._align_to(vc, mrc._GATHER_TAIL_ALIGN))
    np.testing.assert_array_equal(
        np.asarray(tok[vc:tail_end]),
        np.zeros(tail_end - vc, dtype=np.int32),
    )
    np.testing.assert_array_equal(np.asarray(rc), np.asarray(ref_rc))
    np.testing.assert_array_equal(np.asarray(rm), np.asarray(ref_rm))
    np.testing.assert_array_equal(np.asarray(rw), np.asarray(ref_rw))

    # 5. Unaligned total_valid % 16 != 0 (e.g., valid_cnt = 13 and valid_cnt = 2047)
    #    explicitly exercising partial-head indirect zero scatter + full tail push stream.
    for target_vc in (1, 13, 16, 2047):
        ids_t = np.full((256, 8), -1, dtype=np.int32)
        w_t = np.zeros((256, 8), dtype=np.float32)
        flat_ids = ids_t.reshape(-1)
        flat_w = w_t.reshape(-1)
        flat_ids[:target_vc] = rng.integers(0, 32, size=(target_vc,))
        flat_w[:target_vc] = 0.5
        ref_gs_t, ref_tok_t, ref_rm_t, ref_rw_t, ref_rc_t = _reference_route_and_compact(
            jnp.asarray(ids_t), jnp.asarray(w_t), local_e=32, nrp=4
        )
        gs_t, tok_t, rm_t, rw_t, rc_t = _simulate_sc_moe_route_and_compact(
            jnp.asarray(ids_t), jnp.asarray(w_t), local_num_experts=32, num_row_partitions=4
        )
        assert int(gs_t.sum()) == target_vc
        np.testing.assert_array_equal(np.asarray(gs_t), np.asarray(ref_gs_t))
        np.testing.assert_array_equal(np.asarray(tok_t[:target_vc]), np.asarray(ref_tok_t[:target_vc]))
        t_end = mrc._align_to(target_vc, mrc._GATHER_TAIL_ALIGN)
        np.testing.assert_array_equal(
            np.asarray(tok_t[target_vc:t_end]),
            np.zeros(t_end - target_vc, dtype=np.int32),
        )
        np.testing.assert_array_equal(np.asarray(rc_t), np.asarray(ref_rc_t))
        np.testing.assert_array_equal(np.asarray(rm_t), np.asarray(ref_rm_t))
        np.testing.assert_array_equal(np.asarray(rw_t), np.asarray(ref_rw_t))


@pytest.mark.parametrize("with_scales", [False, True])
def test_ragged_gather_reduce_v3_precomputed_routes_cpu_parity(with_scales):
    fmg = _import_fused_moe_gmm()
    rng = np.random.default_rng(505 + int(with_scales))
    T, K, H = 256, 8, 256
    ids = jnp.asarray(np.where(rng.random((T, K)) < 0.2, rng.integers(0, 32, size=(T, K)), -1).astype(np.int32))
    w = jnp.asarray(rng.uniform(0.05, 0.5, size=(T, K)).astype(np.float32))
    x = jnp.asarray(rng.standard_normal((T * K, H)).astype(np.float32), dtype=jnp.bfloat16)
    scales = (
        jnp.asarray(rng.uniform(0.2, 2.0, size=(T * K,)).astype(np.float32))
        if with_scales
        else None
    )

    valid_flat = (ids.reshape(-1) >= 0) & (w.reshape(-1) != 0)
    sort_keys = jnp.where(valid_flat, ids.reshape(-1), 32)
    rev, _ = fmg._counting_sort_positions(sort_keys, 33)

    _, _, rm, rw, rc = _simulate_sc_moe_route_and_compact(
        ids, w, local_num_experts=32, num_row_partitions=4
    )
    pre = (rm, rw, rc)

    ref_full = rgr3.ragged_gather_reduce(
        x, rev, w.reshape(-1), valid_flat, reduce_group_size=K, source_scales=scales
    )
    got_full = rgr3.ragged_gather_reduce(
        x, None, None, None, reduce_group_size=K, source_scales=scales,
        precomputed_routes=pre, precomputed_num_tokens=T,
    )
    np.testing.assert_array_equal(np.asarray(got_full.astype(jnp.float32)), np.asarray(ref_full.astype(jnp.float32)))

    ref_h0, ref_h1 = rgr3.ragged_gather_reduce_halves(
        x, rev, w.reshape(-1), valid_flat, reduce_group_size=K, source_scales=scales
    )
    got_h0, got_h1 = rgr3.ragged_gather_reduce_halves(
        x, None, None, None, reduce_group_size=K, source_scales=scales,
        precomputed_routes=pre, precomputed_num_tokens=T,
    )
    np.testing.assert_array_equal(np.asarray(got_h0.astype(jnp.float32)), np.asarray(ref_h0.astype(jnp.float32)))
    np.testing.assert_array_equal(np.asarray(got_h1.astype(jnp.float32)), np.asarray(ref_h1.astype(jnp.float32)))


@pytest.mark.parametrize("T", [1024, 2048, 9216, 17408, 25600, 33792])
@pytest.mark.parametrize("nrp", [4, 8])
@pytest.mark.parametrize("mode", ["direct", "r1_lut", "r2_lut"])
def test_sc_moe_route_compact_tpu7x_mlir_export_zero_warnings(T, nrp, mode):
    abstract_dev = AbstractDevice("TPU7x", 2, "tpu")
    amesh = AbstractMesh((1,), ("x",), abstract_device=abstract_dev)
    sh = NamedSharding(amesh, P())
    local_e = 16 if mode == "r1_lut" else 32

    with use_abstract_mesh(amesh), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", plsc.SparseCorePushStreamWarning)

        def _fn(ids, w, *luts):
            if luts:
                return mrc.sc_moe_route_and_compact(
                    ids, w,
                    local_num_experts=local_e,
                    num_row_partitions=nrp,
                    lut_slot=luts[0],
                    lut_lo=luts[1],
                    lut_hi=luts[2],
                    e_tot=256,
                    skip_zero_weights=True,
                    use_r2_hash=(mode == "r2_lut"),
                )
            return mrc.sc_moe_route_and_compact(
                ids, w,
                local_num_experts=local_e,
                num_row_partitions=nrp,
                skip_zero_weights=True,
            )

        s_ids = jax.ShapeDtypeStruct((T, 8), jnp.int32, sharding=sh)
        s_w = jax.ShapeDtypeStruct((T, 8), jnp.float32, sharding=sh)
        if mode != "direct":
            s_l = jax.ShapeDtypeStruct((256,), jnp.int32, sharding=sh)
            exp = export.export(jax.jit(_fn), platforms=("tpu",))(s_ids, s_w, s_l, s_l, s_l)
        else:
            exp = export.export(jax.jit(_fn), platforms=("tpu",))(s_ids, s_w)

        mlir = exp.mlir_module()
        assert "tpu_custom_call" in mlir
        assert "AllocateBuffer" not in mlir
        assert "stablehlo.sort" not in mlir
        # JAX 0.10.2+ defaults needs_layout_passes=True, which crashes XLA
        # InferVectorLayoutPass on plsc.cumsum (tpu.scan) on TPU7x silicon.
        assert "needs_layout_passes" not in mlir or "needs_layout_passes\\22: false" in mlir or '"needs_layout_passes": false' in mlir
        push_warns = [w_i for w_i in caught if issubclass(w_i.category, plsc.SparseCorePushStreamWarning)]
        assert len(push_warns) == 0, f"Unexpected push stream warnings: {push_warns}"


def test_default_off_and_tpu7x_end_to_end_zero_sort_mlir_export(monkeypatch):
    fmg = _import_fused_moe_gmm()
    monkeypatch.delenv("ERGO_SP_FUSED_MOE_ROUTE", raising=False)
    assert fmg._ergo_sp_fused_moe_route() is False

    monkeypatch.setenv("ERGO_SP_FUSED_MOE_ROUTE", "1")
    monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE", "load")
    monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE_SMEM", "1")
    monkeypatch.setenv("ERGO_GMM_FOLDED_RMS_NORM", "1")
    assert fmg._ergo_sp_fused_moe_route() is True

    abstract_dev = AbstractDevice("TPU7x", 2, "tpu")
    amesh = AbstractMesh((1,), ("x",), abstract_device=abstract_dev)
    sh = NamedSharding(amesh, P())
    T, H, I, E = 25600, 8192, 4096, 32

    from unittest.mock import MagicMock

    with (
        use_abstract_mesh(amesh),
        patch.object(fmg, "ragged_gather_reduce", rgr3.ragged_gather_reduce),
        patch.object(fmg, "logger", MagicMock()),
    ):
        def _e2e_split(hs, w1, w2, w1s, w2s, tw, tids, estart, nscale):
            return fmg.fused_moe_func_split(
                hs,
                w1,
                w2,
                w1s,
                w2s,
                None,
                None,
                tw,
                tids,
                experts_start=estart,
                expert_output_norm_scale=nscale,
                topk=8,
                activation="relu2_no_mul",
                rhs_quant_dtype=jnp.float4_e2m1fn,
                use_ep=True,
                use_sparse_core=True,
                ep_size=16,
                ep_num_replicas=2,
                skip_padded_tokens=True,
            )

        def _e2e_full(hs, w1, w2, w1s, w2s, tw, tids, estart, nscale):
            return fmg.fused_moe_func(
                hs,
                w1,
                w2,
                w1s,
                w2s,
                None,
                None,
                tw,
                tids,
                experts_start=estart,
                expert_output_norm_scale=nscale,
                topk=8,
                activation="relu2_no_mul",
                rhs_quant_dtype=jnp.float4_e2m1fn,
                use_ep=True,
                use_sparse_core=True,
                ep_size=16,
                ep_num_replicas=2,
                skip_padded_tokens=True,
            )

        specs = (
            jax.ShapeDtypeStruct((T, H), jnp.bfloat16, sharding=sh),
            jax.ShapeDtypeStruct((E, H, I), jnp.float4_e2m1fn, sharding=sh),
            jax.ShapeDtypeStruct((E, I, H), jnp.float4_e2m1fn, sharding=sh),
            jax.ShapeDtypeStruct((E, H // 32, I), jnp.uint8, sharding=sh),
            jax.ShapeDtypeStruct((E, I // 32, H), jnp.uint8, sharding=sh),
            jax.ShapeDtypeStruct((T, 8), jnp.float32, sharding=sh),
            jax.ShapeDtypeStruct((T, 8), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((E, H), jnp.float32, sharding=sh),
        )
        mlir_split = export.export(jax.jit(_e2e_split), platforms=("tpu",))(*specs).mlir_module()
        assert "sc_moe_route_compact_v2_e32_nrp8" in mlir_split
        assert "sc_ragged_gather_reduce_v3_scaled_h0" in mlir_split
        assert "sc_ragged_gather_reduce_v3_scaled_h1" in mlir_split
        # PROVES ALL THREE XLA SORTS ARE 100% ELIMINATED FROM THE ENTIRE MOE GRAPH!
        assert "stablehlo.sort" not in mlir_split

        mlir_full = export.export(jax.jit(_e2e_full), platforms=("tpu",))(*specs).mlir_module()
        assert "sc_moe_route_compact_v2_e32_nrp4" in mlir_full
        assert "sc_ragged_gather_reduce_v3_scaled" in mlir_full
        assert "stablehlo.sort" not in mlir_full
