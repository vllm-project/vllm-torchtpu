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
"""TPU7x SC MLIR, semaphore-balance, race-detection, and 0-bit parity tests for
opt-in Cross-Block Pipelined SparseCore RGR V3 (``ERGO_RGR_V3_PIPE=1``, default OFF).
"""

from __future__ import annotations

import base64
import collections
import json
import re

import jax
import jax.export
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.lib.mlir import ir
from jax._src.pallas.mosaic import lowering as _ml
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu.kernels.sparse_core import ragged_gather_reduce_v3 as rgr3

_TPU7X_MESH = AbstractMesh(
    (1,), ("x",), abstract_device=AbstractDevice("TPU7x", 2, "tpu")
)


def _extract_sc_mlir(hlo_text: str) -> list[dict[str, object]]:
    bcs = [
        b
        for b in re.findall(r'backend_config = "([^"]+)"', hlo_text)
        if "custom_call_config" in b
    ]
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    _ml.tpu.register_dialect(ctx)
    out = []
    for bc in bcs:
        cfg = re.sub(
            r"\\([0-9a-fA-F]{2})", lambda m: chr(int(m.group(1), 16)), bc
        )
        txt = str(
            ir.Module.parse(
                base64.b64decode(json.loads(cfg)["custom_call_config"]["body"]),
                context=ctx,
            )
        )
        kname = (re.search(r"module @([^\s{]+)", txt) or [None, "anon"])[1]
        ops = collections.Counter(re.findall(r'"([a-zA-Z0-9_.]+)"\(', txt))
        add_true = len(re.findall(r"add = true", txt))
        out.append(
            dict(
                name=kname,
                lines=len(txt.splitlines()),
                ops=ops,
                add_true=add_true,
                vector_store_idx=ops["stable_mosaic.tpu.vector_store_idx"],
                enqueue_indirect=ops["stable_mosaic.tpu.enqueue_indirect_dma"],
                wait_indirect=ops["stable_mosaic.tpu.wait_indirect_dma"],
                enqueue_dma=ops["stable_mosaic.tpu.enqueue_dma"],
                wait_dma=ops["stable_mosaic.tpu.wait_dma"],
            )
        )
    return out


def test_flag_default_off_preserves_stock_v3(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ERGO_RGR_V3_PIPE", raising=False)
    assert not rgr3._ergo_rgr_v3_pipe_enabled()
    for val in ("", "0", "false", "no", "off"):
        monkeypatch.setenv("ERGO_RGR_V3_PIPE", val)
        assert not rgr3._ergo_rgr_v3_pipe_enabled()
    for val in ("1", "true", "yes", "on"):
        monkeypatch.setenv("ERGO_RGR_V3_PIPE", val)
        assert rgr3._ergo_rgr_v3_pipe_enabled()

    monkeypatch.setenv("ERGO_RGR_V3_PIPE", "0")
    T, K, H = 25600, 8, 8192
    M, nb = T * K, T // 64
    specs = (
        jax.ShapeDtypeStruct((M, H), jnp.bfloat16),
        jax.ShapeDtypeStruct((nb * 64 * K,), jnp.int32),
        jax.ShapeDtypeStruct((nb * 64 * K,), jnp.float32),
        jax.ShapeDtypeStruct((nb * 16,), jnp.int32),
        jax.ShapeDtypeStruct((M,), jnp.float32),
    )
    with use_abstract_mesh(_TPU7X_MESH):
        hlo = jax.export.export(
            jax.jit(
                lambda x, rm, rw, rc, s: rgr3.ragged_gather_reduce(
                    x,
                    None,
                    None,
                    None,
                    reduce_group_size=K,
                    source_scales=s,
                    precomputed_routes=(rm, rw, rc),
                    precomputed_num_tokens=T,
                )
            ),
            platforms=("tpu",),
        )(*specs).mlir_module()
    kernels = _extract_sc_mlir(hlo)
    assert len(kernels) == 1
    assert kernels[0]["name"] == "sc_ragged_gather_reduce_v3_scaled"


@pytest.mark.parametrize(
    "label,T,H,K,scaled,halves",
    [
        ("EP16_25600_scaled", 25600, 8192, 8, True, False),
        ("EP16_25600_unscaled", 25600, 8192, 8, False, False),
        ("HC8_12800_scaled", 12800, 8192, 8, True, False),
        ("EP16_33792_scaled", 33792, 8192, 8, True, False),
        ("EP16_25600_halves_scaled", 25600, 8192, 8, True, True),
        ("EP16_25600_halves_unscaled", 25600, 8192, 8, False, True),
        ("B1_single_block_edge", 256, 8192, 8, True, False),
    ],
)
def test_tpu7x_sc_mlir_pipe_all_shapes(
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    T: int,
    H: int,
    K: int,
    scaled: bool,
    halves: bool,
):
    monkeypatch.setenv("ERGO_RGR_V3_PIPE", "1")
    M = max(T * K, 32768)  # Keep x large enough for 60% VMEM dispatch threshold
    nb = T // 64
    x_s = jax.ShapeDtypeStruct((M, H), jnp.bfloat16)
    rm_s = jax.ShapeDtypeStruct((nb * 64 * K,), jnp.int32)
    rw_s = jax.ShapeDtypeStruct((nb * 64 * K,), jnp.float32)
    rc_s = jax.ShapeDtypeStruct((nb * 16,), jnp.int32)
    sc_s = jax.ShapeDtypeStruct((M,), jnp.float32)

    with use_abstract_mesh(_TPU7X_MESH):
        tpu_info = pltpu.get_tpu_info()
        out_h = H // 2 if halves else H
        ncp, _ = rgr3.partition_counts(out_h, tpu_info)
        col_sz = out_h // ncp
        vmem_b = rgr3._pipe_vmem_bytes(col_sz, K, scaled)
        assert vmem_b <= int(tpu_info.sparse_core.vmem_capacity_bytes * 0.94), (
            f"{label}: SC VMEM {vmem_b} exceeds 94% cap"
        )

        if halves:
            def _fn(x, rm, rw, rc, s):
                return rgr3.ragged_gather_reduce_halves(
                    x,
                    None,
                    None,
                    None,
                    reduce_group_size=K,
                    source_scales=(s if scaled else None),
                    precomputed_routes=(rm, rw, rc),
                    precomputed_num_tokens=T,
                )
        else:
            def _fn(x, rm, rw, rc, s):
                return rgr3.ragged_gather_reduce(
                    x,
                    None,
                    None,
                    None,
                    reduce_group_size=K,
                    source_scales=(s if scaled else None),
                    precomputed_routes=(rm, rw, rc),
                    precomputed_num_tokens=T,
                )

        hlo = jax.export.export(jax.jit(_fn), platforms=("tpu",))(
            x_s, rm_s, rw_s, rc_s, sc_s
        ).mlir_module()

    assert len(re.findall(r"stablehlo\.gather", hlo)) == 0, f"{label}: stablehlo.gather!"
    kernels = _extract_sc_mlir(hlo)
    assert len(kernels) == (2 if halves else 1), kernels
    for idx_k, k in enumerate(kernels):
        exp_sub = "v3_pipe_scaled" if scaled else "v3_pipe"
        assert exp_sub in str(k["name"]), k
        if halves:
            assert str(k["name"]).endswith(f"_h{idx_k}"), k
        assert k["vector_store_idx"] == 0, k
        assert int(k["add_true"]) >= 16, k
        exp_ind_enq = 6 if scaled else 3
        exp_ind_wait = 2 if scaled else 1
        assert k["enqueue_indirect"] == exp_ind_enq, k
        assert k["wait_indirect"] == exp_ind_wait, k


def _simulate_pipe_kernel_with_race_checks(
    x_bf16: np.ndarray,
    rm: np.ndarray,
    rw: np.ndarray,
    rc: np.ndarray,
    source_scales: np.ndarray | None,
    *,
    num_row_partitions: int,
    num_column_partitions: int,
    topk: int,
    col_block_offset: int = 0,
    out_hidden_size: int | None = None,
) -> np.ndarray:
    """Exact operational simulator of ``_main_kernel_pipe_impl`` enforcing:
      - Exact semaphore balance on ``out_sem[2]``, ``gather_sem[2,2]``, ``meta_sem[2,3]``,
      - Strict buffer lifetime / race checks (no read or overwrite while DMA in flight),
      - Exact row-packed BF16 bit-level extract & interleaved BF16 pack arithmetic.
    """
    H_full = x_bf16.shape[-1]
    out_h = H_full if out_hidden_size is None else out_hidden_size
    col_size = out_h // num_column_partitions
    num_blocks = rc.shape[0] // 16
    bpr = num_blocks // num_row_partitions
    padded_tokens = num_blocks * 64
    mbs = topk * 64
    has_scales = source_scales is not None

    # Bitcast BF16 [M, H] -> int32 [M//2, H] matching TPU row-packing (even in low 16, odd in high 16)
    x_u16 = x_bf16.view(np.uint16).reshape(-1, 2, H_full)
    x_i32 = (
        x_u16[:, 0, :].astype(np.uint32) | (x_u16[:, 1, :].astype(np.uint32) << 16)
    ).view(np.int32)
    out_u32 = np.zeros((padded_tokens // 2, out_h), dtype=np.uint32)

    for rp in range(num_row_partitions):
        for cp in range(num_column_partitions):
            base_block = rp * bpr
            base_out_row_packed = base_block * 32
            col_start = cp * col_size
            x_col_start = (col_block_offset + cp) * col_size

            accum = np.full((64, col_size), np.nan, dtype=np.float32)
            out_tile = np.zeros((2, 8, col_size), dtype=np.uint32)
            gather_buf = np.zeros((2, 16, col_size), dtype=np.int32)
            meta_buf = np.zeros((2, mbs), dtype=np.int32)
            wt_buf = np.zeros((2, mbs), dtype=np.float32)
            cnt_buf = np.zeros((2, 16), dtype=np.int32)
            idx_x_buf = np.zeros((2, 16), dtype=np.int32)
            scale_buf = np.zeros((2, 16), dtype=np.float32)
            idx_s_buf = np.zeros((2, 16), dtype=np.int32)

            # In-flight DMA tables: key -> pending payload tuple
            meta_pending: dict[int, tuple[int, np.ndarray, np.ndarray, np.ndarray]] = {}
            gather_pending: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}
            out_pending: dict[int, tuple[int, np.ndarray]] = {}

            def start_meta(b_idx: int, m_slot: int) -> None:
                assert m_slot not in meta_pending, f"Double start meta slot {m_slot}"
                gb = base_block + b_idx
                meta_pending[m_slot] = (
                    gb,
                    rm[gb * mbs : (gb + 1) * mbs].copy(),
                    rw[gb * mbs : (gb + 1) * mbs].copy(),
                    rc[gb * 16 : (gb + 1) * 16].copy(),
                )

            def wait_meta(b_idx: int, m_slot: int) -> None:
                assert m_slot in meta_pending, f"Unmatched wait meta slot {m_slot}"
                gb, m_d, w_d, c_d = meta_pending.pop(m_slot)
                assert gb == base_block + b_idx, "Meta block mismatch"
                meta_buf[m_slot] = m_d
                wt_buf[m_slot] = w_d
                cnt_buf[m_slot] = c_d

            def start_gather(m_slot: int, c_idx: int, g_slot: int) -> None:
                assert m_slot not in meta_pending, "Race: reading meta in flight"
                assert g_slot not in gather_pending, f"Double start gather slot {g_slot}"
                st = c_idx * 16
                md = meta_buf[m_slot, st : st + 16]
                src = md & ((1 << 20) - 1)
                idx_x_buf[g_slot] = src >> 1
                x_g = x_i32[idx_x_buf[g_slot], x_col_start : x_col_start + col_size].copy()
                s_g = None
                if has_scales:
                    idx_s_buf[g_slot] = src
                    s_g = source_scales[idx_s_buf[g_slot]].copy()
                gather_pending[g_slot] = (x_g, s_g)

            def wait_gather(g_slot: int) -> None:
                assert g_slot in gather_pending, f"Unmatched wait gather slot {g_slot}"
                x_g, s_g = gather_pending.pop(g_slot)
                gather_buf[g_slot] = x_g
                if has_scales:
                    assert s_g is not None
                    scale_buf[g_slot] = s_g

            def start_out(k_idx: int, ob: int) -> None:
                assert ob not in out_pending, f"Double start out slot {ob}"
                rp_row = base_out_row_packed + k_idx * 8
                out_pending[ob] = (rp_row, out_tile[ob].copy())

            def wait_out(k_idx: int, ob: int) -> None:
                assert ob in out_pending, f"Unmatched wait out slot {ob}"
                rp_row, data = out_pending.pop(ob)
                assert rp_row == base_out_row_packed + k_idx * 8, "Out row mismatch"
                out_u32[rp_row : rp_row + 8, col_start : col_start + col_size] = data

            # Prologue
            start_meta(0, 0)
            wait_meta(0, 0)
            if bpr > 1:
                start_meta(1, 1)
            if int(cnt_buf[0, 0]) > 0:
                start_gather(0, 0, 0)
            accum[...] = 0.0

            cur_g_slot = 0
            for b_idx in range(bpr):
                m_slot = b_idx & 1
                next_m_slot = m_slot ^ 1
                assert m_slot not in meta_pending
                valid_cnt = int(cnt_buf[m_slot, 0])
                n_chunks = (valid_cnt + 15) // 16

                g_s = cur_g_slot
                for c_idx in range(n_chunks):
                    next_g_s = g_s ^ 1
                    if c_idx + 1 < n_chunks:
                        start_gather(m_slot, c_idx + 1, next_g_s)
                    wait_gather(g_s)
                    m_start = c_idx * 16
                    md = meta_buf[m_slot, m_start : m_start + 16]
                    src = md & ((1 << 20) - 1)
                    dsts = md >> 20
                    wts = wt_buf[m_slot, m_start : m_start + 16].copy()
                    if has_scales:
                        wts = wts * scale_buf[g_s]
                    shifts = np.where((src & 1) == 0, 16, 0).astype(np.int32)
                    for rl in range(16):
                        if m_start + rl < valid_cnt:
                            v_u32 = gather_buf[g_s, rl].view(np.uint32)
                            shifted = (v_u32 << np.uint32(shifts[rl])) & np.uint32(0xFFFF0000)
                            val = shifted.view(np.float32) * wts[rl]
                            accum[int(dsts[rl])] += val
                    g_s = next_g_s
                after_g_slot = g_s

                if b_idx + 1 < bpr:
                    wait_meta(b_idx + 1, next_m_slot)
                    if b_idx + 2 < bpr:
                        start_meta(b_idx + 2, m_slot)
                    if int(cnt_buf[next_m_slot, 0]) > 0:
                        start_gather(next_m_slot, 0, after_g_slot)

                for s in range(4):
                    ob = s & 1
                    k_idx = b_idx * 4 + s
                    if k_idx >= 2:
                        wait_out(k_idx - 2, ob)
                    assert ob not in out_pending, "Race: overwriting out_tile in flight"
                    ars = s * 16
                    for tl in range(0, 16, 2):
                        b0 = jnp.asarray(accum[ars + tl]).astype(jnp.bfloat16)
                        b1 = jnp.asarray(accum[ars + tl + 1]).astype(jnp.bfloat16)
                        u0 = np.asarray(b0).view(np.uint16).astype(np.uint32)
                        u1 = np.asarray(b1).view(np.uint16).astype(np.uint32)
                        out_tile[ob, tl // 2] = u0 | (u1 << np.uint32(16))
                    start_out(k_idx, ob)

                if b_idx + 1 < bpr:
                    accum[...] = 0.0
                cur_g_slot = after_g_slot

            total_outs = bpr * 4
            wait_out(total_outs - 2, 0)
            wait_out(total_outs - 1, 1)

            assert not meta_pending, f"Leaked meta DMAs: {meta_pending}"
            assert not gather_pending, f"Leaked gather DMAs: {gather_pending}"
            assert not out_pending, f"Leaked out DMAs: {out_pending}"

    # Unpack out_u32 -> bf16 [padded_tokens, out_h]
    lo = (out_u32 & np.uint32(0xFFFF)).astype(np.uint16)
    hi = ((out_u32 >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16)
    out_u16 = np.stack([lo, hi], axis=1).reshape(padded_tokens, out_h)
    return out_u16.view(jnp.bfloat16)


@pytest.mark.parametrize(
    "label,T,H,K,keep_prob,scaled,empty_blks,halves",
    [
        ("B1_single_block_scaled", 256, 256, 8, 0.50, True, (), False),
        ("B2_zero_first_block", 512, 256, 8, 0.50, True, (0,), False),
        ("B4_zero_middle_blocks", 1024, 256, 8, 0.50, True, (1, 2, 5), False),
        ("B4_zero_last_block", 1024, 256, 8, 0.50, True, (15,), False),
        ("B4_all_zero_blocks", 1024, 256, 8, 0.00, True, (), False),
        ("B4_ep16_unscaled", 1024, 256, 8, 0.50, False, (3,), False),
        ("B4_heavy_dense_scaled", 1024, 256, 8, 0.85, True, (), False),
        ("B4_split_halves_scaled", 1024, 512, 8, 0.50, True, (2, 7), True),
        ("B3_exact_16_and_tails", 768, 256, 8, 0.25, True, (4,), False),
    ],
)
def test_pipe_semaphore_race_and_0bit_parity(
    label: str,
    T: int,
    H: int,
    K: int,
    keep_prob: float,
    scaled: bool,
    empty_blks: tuple[int, ...],
    halves: bool,
):
    rng = np.random.default_rng(7100 + T + len(empty_blks) + (1 if halves else 0))
    M = T * K
    x_np = np.asarray(
        jnp.asarray(rng.standard_normal((M, H)).astype(np.float32) * 0.5, dtype=jnp.bfloat16)
    )
    indices = jnp.asarray(rng.integers(0, M, size=(M,), dtype=np.int32))
    wts = jnp.asarray(rng.uniform(0.05, 1.0, size=(M,)).astype(np.float32))
    vm_np = rng.random(M) < keep_prob
    for eb in empty_blks:
        if (eb + 1) * 64 * K <= M:
            vm_np[eb * 64 * K : (eb + 1) * 64 * K] = False
    vm = jnp.asarray(vm_np)
    sc_np = rng.uniform(0.25, 2.0, size=(M,)).astype(np.float32) if scaled else None
    sc = jnp.asarray(sc_np) if sc_np is not None else None

    nrp, ncp = 4, 2
    rm, rw, rc, nt, _, _ = rgr3._prepare_route_metadata(
        indices, wts, vm, K, num_row_partitions=nrp
    )
    ref = np.asarray(
        rgr3._fallback_from_precomputed_routes(
            jnp.asarray(x_np), rm, rw, rc, K, nt, source_scales=sc
        )
    )
    if halves:
        h0 = _simulate_pipe_kernel_with_race_checks(
            x_np, np.asarray(rm), np.asarray(rw), np.asarray(rc), sc_np,
            num_row_partitions=nrp, num_column_partitions=ncp, topk=K,
            col_block_offset=0, out_hidden_size=H // 2,
        )[:nt]
        h1 = _simulate_pipe_kernel_with_race_checks(
            x_np, np.asarray(rm), np.asarray(rw), np.asarray(rc), sc_np,
            num_row_partitions=nrp, num_column_partitions=ncp, topk=K,
            col_block_offset=ncp, out_hidden_size=H // 2,
        )[:nt]
        got = np.concatenate([h0, h1], axis=-1)
    else:
        got = _simulate_pipe_kernel_with_race_checks(
            x_np, np.asarray(rm), np.asarray(rw), np.asarray(rc), sc_np,
            num_row_partitions=nrp, num_column_partitions=ncp, topk=K,
        )[:nt]

    bdiff = int(np.sum(ref.view(np.uint16) != got.view(np.uint16)))
    assert bdiff == 0, f"{label}: expected 0-bit diff, got {bdiff} diffs"
