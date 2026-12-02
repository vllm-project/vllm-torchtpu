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
"""Tests for TPU_DCP_MLA_MIXED_GATHER_ATOMS and TPU_MLA_GATHER_EARLY_DMA_MAX_TOKENS.

Covers:
1. Env parsing, validation, backward-compatible defaults, and wiring through
   `attention_interface.sparse_mla_attention_dcp`.
2. `native_sc_gather.live_vec_geometry` owner-round math across T = 64..128
   and atoms_per_batch in {16, 8, 4, 2, 1}.
3. Exact per-owner gather schedule + early_dma double-buffering + kv_write
   0-ULP parity across atoms_per_batch and early_dma for nw64 (TurboQuant)
   and nw128 (FP8, packed_rope, packed_out).
4. End-to-end `sparse_ragged_paged_attention` CPU Pallas interpret 0-ULP
   bit-identity (with race detection) for both TurboQuant (nw64) and FP8
   (nw128) mixed live-gather buckets with kv_write and positive controls.
5. Deviceless TPU7x Mosaic lowering for a16/a8/a4/a2 x early_dma x nw64/nw128,
   window_cache, and row_live_atoms.
"""

from __future__ import annotations

import os
import sys
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src import tpu_info as jax_tpu_info
from jax._src.pallas.mosaic import tpu_info as mosaic_tpu_info
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, AxisType, use_abstract_mesh

sys.path.insert(0, os.path.dirname(__file__))
import sparse_mla_cpu_interpret as cpu_interpret  # noqa: E402

from vllm_torchtpu.kernels.mla import kv_cache_utils  # noqa: E402
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_kernel  # noqa: E402
from vllm_torchtpu.kernels.mla.sparse import native_sc_gather  # noqa: E402
from vllm_torchtpu.layers.core import attention_interface  # noqa: E402
from vllm_torchtpu.layers.core import turboquant as tq  # noqa: E402

ATOM_ENV = "TPU_DCP_MLA_MIXED_GATHER_ATOMS"
EARLY_ENV = "TPU_MLA_GATHER_EARLY_DMA"
EARLY_MAX_ENV = "TPU_MLA_GATHER_EARLY_DMA_MAX_TOKENS"


def _assert_bitwise(a, b):
    a_np, b_np = np.asarray(a), np.asarray(b)
    assert a_np.shape == b_np.shape and a_np.dtype == b_np.dtype
    if a_np.dtype.itemsize == 2:
        view = np.uint16
    elif a_np.dtype.itemsize == 4:
        view = np.uint32
    else:
        view = np.uint8
    np.testing.assert_array_equal(a_np.view(view), b_np.view(view))


# --- 1. Env parsing, defaults, validation, and wiring -----------------------


@pytest.mark.parametrize("value", [None, "", "   "])
@pytest.mark.parametrize("tokens", [16, 32, 64, 80, 96, 112, 128, 256, 512])
def test_mixed_gather_atoms_unset_keeps_default_16(monkeypatch, value, tokens):
    if value is None:
        monkeypatch.delenv(ATOM_ENV, raising=False)
    else:
        monkeypatch.setenv(ATOM_ENV, value)
    assert attention_interface.dcp_mixed_gather_atoms(tokens) == 16


@pytest.mark.parametrize("atoms", [1, 2, 4, 8, 16])
def test_mixed_gather_atoms_single_int_applies_only_above_decode(monkeypatch, atoms):
    monkeypatch.setenv(ATOM_ENV, str(atoms))
    for decode_t in (4, 8, 16, 32):
        assert attention_interface.dcp_mixed_gather_atoms(decode_t) == 16
    for mixed_t in (64, 80, 96, 112, 128, 256, 512):
        assert attention_interface.dcp_mixed_gather_atoms(mixed_t) == atoms


def test_mixed_gather_atoms_per_bucket_and_fallback(monkeypatch):
    monkeypatch.setenv(ATOM_ENV, "64=4,80=4,96=4,112=4,128=8")
    assert attention_interface.dcp_mixed_gather_atoms(16) == 16
    assert attention_interface.dcp_mixed_gather_atoms(32) == 16
    assert attention_interface.dcp_mixed_gather_atoms(64) == 4
    assert attention_interface.dcp_mixed_gather_atoms(80) == 4
    assert attention_interface.dcp_mixed_gather_atoms(96) == 4
    assert attention_interface.dcp_mixed_gather_atoms(112) == 4
    assert attention_interface.dcp_mixed_gather_atoms(128) == 8
    assert attention_interface.dcp_mixed_gather_atoms(256) == 16
    assert attention_interface.dcp_mixed_gather_atoms(512) == 16

    monkeypatch.setenv(ATOM_ENV, "4,256=16,512=16")
    assert attention_interface.dcp_mixed_gather_atoms(32) == 16
    assert attention_interface.dcp_mixed_gather_atoms(112) == 4
    assert attention_interface.dcp_mixed_gather_atoms(128) == 4
    assert attention_interface.dcp_mixed_gather_atoms(256) == 16
    assert attention_interface.dcp_mixed_gather_atoms(512) == 16


@pytest.mark.parametrize(
    "bad_spec",
    [
        "0",
        "-4",
        "abc",
        "4,8",
        "112=0",
        "112=-2",
        "0=4",
        "112=3",
        "112=4,112=8",
        "112=",
        "=4",
        "112=foo",
    ],
)
def test_mixed_gather_atoms_rejects_invalid_spec(monkeypatch, bad_spec):
    monkeypatch.setenv(ATOM_ENV, bad_spec)
    with pytest.raises(ValueError, match=ATOM_ENV):
        attention_interface.dcp_mixed_gather_atoms(112)


def test_gather_early_dma_backward_compat_and_widening(monkeypatch):
    monkeypatch.delenv(EARLY_ENV, raising=False)
    monkeypatch.delenv(EARLY_MAX_ENV, raising=False)
    for t in (4, 16, 32, 64, 112, 128, 256):
        assert attention_interface.dcp_gather_early_dma(t) is False

    # Flag on with default max_tokens=32 matches historical `and decode_bucket`.
    monkeypatch.setenv(EARLY_ENV, "1")
    for t in (4, 8, 16, 32):
        assert attention_interface.dcp_gather_early_dma(t) is True
    for t in (64, 80, 96, 112, 128, 256):
        assert attention_interface.dcp_gather_early_dma(t) is False

    # Opt-in widening to 128 includes mixed decode buckets T=64..128.
    monkeypatch.setenv(EARLY_MAX_ENV, "128")
    for t in (4, 16, 32, 64, 80, 96, 112, 128):
        assert attention_interface.dcp_gather_early_dma(t) is True
    for t in (256, 512):
        assert attention_interface.dcp_gather_early_dma(t) is False

    # 0 disables early DMA; negative raises.
    monkeypatch.setenv(EARLY_MAX_ENV, "0")
    assert attention_interface.dcp_gather_early_dma(16) is False
    monkeypatch.setenv(EARLY_MAX_ENV, "-1")
    with pytest.raises(ValueError, match=EARLY_MAX_ENV):
        attention_interface.dcp_gather_early_dma(16)


@pytest.mark.parametrize(
    (
        "num_tokens",
        "atoms_env",
        "early_env",
        "early_max_env",
        "want_atoms",
        "want_early",
    ),
    [
        (16, "", "0", "", 16, False),
        (16, "4", "1", "", 16, True),
        (64, "", "1", "", 16, False),
        (64, "64=4,112=4,128=8", "1", "128", 4, True),
        (112, "64=4,112=4,128=8", "1", "128", 4, True),
        (128, "64=4,112=4,128=8", "1", "128", 8, True),
        (256, "64=4,112=4,128=8", "1", "128", 16, False),
    ],
)
def test_sparse_mla_attention_dcp_wires_atoms_and_early_dma(
    monkeypatch,
    num_tokens,
    atoms_env,
    early_env,
    early_max_env,
    want_atoms,
    want_early,
):
    """Verify `sparse_mla_attention_dcp` passes the resolved gather knobs to
    `sparse_ragged_paged_attention`."""
    monkeypatch.setenv("TPU_DCP_MLA_MIXED_LIVE", "1")
    monkeypatch.setenv("TPU_DCP_MLA_TOPK_CAP", "512")
    monkeypatch.setenv("TPU_DCP_MLA_MIXED_MASK_IN_KERNEL", "1")
    monkeypatch.setenv("TPU_DCP_MLA_MASK_IN_KERNEL", "1")
    monkeypatch.setenv("TPU_DCP_MLA_FUSED_PREP", "1")
    monkeypatch.setenv("TPU_MLA_KV_WRITE_IN_GATHER", "0")
    if atoms_env:
        monkeypatch.setenv(ATOM_ENV, atoms_env)
    else:
        monkeypatch.delenv(ATOM_ENV, raising=False)
    monkeypatch.setenv(EARLY_ENV, early_env)
    if early_max_env:
        monkeypatch.setenv(EARLY_MAX_ENV, early_max_env)
    else:
        monkeypatch.delenv(EARLY_MAX_ENV, raising=False)

    recorded: dict = {}

    def fake_rpa(q, nope, rope, topk, *args, **kwargs):
        recorded.update(kwargs)
        t, h, d = q.shape
        return jnp.zeros((t, h, d), q.dtype), jnp.zeros((t, h), jnp.float32)

    monkeypatch.setattr(
        attention_interface.sparse_mla_kernel,
        "sparse_ragged_paged_attention",
        fake_rpa,
    )
    monkeypatch.setattr(
        attention_interface,
        "update_sparse_mla_kv_cache_dcp",
        lambda n, r, *a, **k: (n, r),
    )

    heads, lkv, rope_dim, topk, pages, page_size = 8, 512, 64, 2048, 8, 256
    nope_spec = kv_cache_utils.SparseMLAKVCacheSpec.create(
        kv_cache_utils.KVCacheType.NOPE,
        kv_cache_utils.KVCacheLayout.SPARSECORE,
        num_pages=pages,
        page_size=page_size,
        head_dim=lkv,
    )
    rope_spec = kv_cache_utils.SparseMLAKVCacheSpec.create(
        kv_cache_utils.KVCacheType.ROPE,
        kv_cache_utils.KVCacheLayout.SPARSECORE,
        num_pages=pages,
        page_size=page_size,
        head_dim=rope_dim,
    )
    mesh = AbstractMesh((8,), ("dcp",))

    def fake_shard_map(fn, *, in_specs, **kw):
        def _call(*args):
            sliced = [
                a[:num_tokens]
                if ("dcp" in str(spec) and a.shape[0] == 8 * num_tokens)
                else a
                for a, spec in zip(args, in_specs)
            ]
            return fn(*sliced)

        return _call

    monkeypatch.setattr(attention_interface.shard_map, "shard_map", fake_shard_map)
    with (
        mock.patch.object(
            attention_interface.streamindex_topk,
            "cp_rank_as_data",
            return_value=jnp.int32(0),
        ),
        mock.patch.object(attention_interface.jax, "jit", lambda fn, **kw: fn),
    ):
        attention_interface.sparse_mla_attention_dcp(
            jnp.zeros((num_tokens, heads, lkv), jnp.bfloat16),
            jnp.zeros((num_tokens, heads, rope_dim), jnp.bfloat16),
            jnp.zeros((num_tokens, lkv), jnp.float8_e4m3fn),
            jnp.zeros((num_tokens, rope_dim), jnp.float8_e4m3fn),
            jnp.zeros(nope_spec.shape, jnp.uint32),
            jnp.zeros(rope_spec.shape, jnp.uint32),
            jnp.zeros((8 * num_tokens, topk), jnp.int32),
            jnp.ones((4,), jnp.int32),
            jnp.zeros((4 * 2,), jnp.int32),
            jnp.array([0, 1, 2, 3, 4], jnp.int32),
            jnp.array([4, 4, 4], jnp.int32),
            mesh=mesh,
            dcp_axis_name="dcp",
            dcp_size=8,
            interleave_size=4,
            nope_spec=nope_spec,
            rope_spec=rope_spec,
        )
    assert recorded["sparsecore_atoms_per_batch"] == want_atoms
    assert recorded["sparsecore_gather_early_dma"] is want_early


# --- 2. Geometry & owner-round quantization math ----------------------------


def test_live_vec_geometry_quantization_cliff_at_t112():
    """Quantify the exact 32-subcore owner-round reduction at T=112 (35,840 live
    tokens = 112 * 320): a16 crosses 32,768 -> 2 rounds (32 atoms/subcore);
    a8 -> 3 rounds (24 atoms/subcore, -25%); a4 -> 5 rounds (20 atoms/subcore,
    -37.5%); a2 -> 9 rounds (18 atoms/subcore, -43.75%)."""
    out_size = 112 * 2048
    num_live = 112 * 320  # 35,840
    live_multiple = 16 * 64  # 1,024

    expected = {
        16: (32768, 2, 32),
        8: (16384, 3, 24),
        4: (8192, 5, 20),
        2: (4096, 9, 18),
        1: (2048, 18, 18),
    }
    for req_atoms, (want_round_toks, want_owner_b, want_max_atoms) in expected.items():
        nc, nsc, apb, occ, nb = native_sc_gather.live_vec_geometry(out_size, req_atoms)
        owners = nc * nsc
        assert owners == 32 and apb == req_atoms
        assert owners * occ == want_round_toks
        assert live_multiple % occ == 0
        assert live_multiple % (owners * occ) != 0  # guard_tail=True
        live_b = (num_live + occ - 1) // occ
        owner_b = (live_b + owners - 1) // owners
        assert owner_b == want_owner_b
        assert owner_b * apb == want_max_atoms
        assert live_b * occ == num_live  # exact, zero wasted tokens


# --- 3. Exact SparseCore schedule / early_dma / kv_write 0-ULP parity -------


def _simulate_sc_gather_exact(
    nope_cache: np.ndarray,
    rope_cache: np.ndarray,
    indices: np.ndarray,
    *,
    out_size: int,
    atoms_per_batch: int,
    num_live_indices: int,
    live_multiple: int = 16 * 64,
    kv_write: np.ndarray | None = None,
    packed_rope: bool = False,
    packed_out: bool = False,
    nope_words: int = 128,
    early_dma: bool = False,
):
    """Exact per-owner simulation of `native_sc_gather._kernel` and
    `_write_phase`, asserting DMA semaphore balance and double-buffered
    `early_dma` index prefetch invariants on all 32 owners."""
    nc, nsc, apb, occ, nb = native_sc_gather.live_vec_geometry(
        out_size, atoms_per_batch
    )
    num_owners = nc * nsc
    owner_batch_size = num_owners * occ
    guard_tail = live_multiple % owner_batch_size != 0
    rope_words = (
        native_sc_gather.PACKED_ROPE_WORDS
        if packed_rope
        else native_sc_gather.ROPE_WORDS
    )
    nope_flat = nope_cache.reshape(-1, nope_words).copy()
    rope_flat = rope_cache.reshape(-1, rope_words).copy()
    flat_idx = indices.reshape(-1)
    assert flat_idx.size == out_size

    live_b = min(max((num_live_indices + occ - 1) // occ, 0), nb)
    owner_b = (live_b + num_owners - 1) // num_owners

    # Exact _write_phase across 16 subcores per core + subcore_barrier.
    if kv_write is not None:
        tp = kv_write.shape[0] // native_sc_gather.WRITE_PARTS
        assert tp % native_sc_gather.NUM_SUBCORES == 0
        rounds = tp // native_sc_gather.NUM_SUBCORES
        sets = native_sc_gather.write_semaphore_sets(tp, None)
        assert sets == (
            1 if rounds > native_sc_gather.MAX_SEPARATE_WRITE_ROUNDS else rounds
        )
        for subcore in range(native_sc_gather.NUM_SUBCORES):
            for k in range(rounds):
                tok = subcore + k * native_sc_gather.NUM_SUBCORES
                dst = int(kv_write[2 * tp + tok, 0].view(np.int32)) - 1
                if 0 <= dst < nope_flat.shape[0]:
                    nope_flat[dst] = kv_write[tok, :nope_words]
                    rope_flat[dst] = kv_write[tp + tok, :rope_words]

    poison = np.uint32(0x7F7F7F7F)
    nope_out = np.full((out_size * nope_words // 128, 128), poison, dtype=np.uint32)
    rope_rows = (
        native_sc_gather.PACKED_OUT_ROWS
        if packed_out
        else native_sc_gather.QUADS_PER_ATOM
    )
    rope_out = np.full(
        (out_size // native_sc_gather.OCCURRENCES_PER_ATOM * rope_rows, 128),
        poison,
        dtype=np.uint32,
    )

    def run_owner(owner: int) -> None:
        slots: dict[int, np.ndarray | None] = {0: None, 1: None}
        in_flight: dict[int, bool] = {0: False, 1: False}

        def start_idx(ob, slot):
            assert not in_flight[slot], "double-start on busy index slot"
            base = (owner + ob * num_owners) * occ
            assert base >= 0 and base + occ <= out_size, "index_copy OOB"
            slots[slot] = flat_idx[base : base + occ].copy()
            in_flight[slot] = True

        def wait_idx(slot):
            assert in_flight[slot], "wait without matching start"
            in_flight[slot] = False

        if early_dma:
            start_idx(0, 0)
            wait_idx(0)

        def serve(ob, idx_block):
            lb = owner + ob * num_owners
            if guard_tail and lb >= live_b:
                return
            for atom in range(apb):
                a_idx = idx_block[
                    atom * native_sc_gather.OCCURRENCES_PER_ATOM : (atom + 1)
                    * native_sc_gather.OCCURRENCES_PER_ATOM
                ]
                global_atom = lb * apb + atom
                if nope_words == 64:
                    raw = nope_flat[a_idx]
                    x, y = native_sc_gather._delta_swap(
                        jnp.asarray(raw[0::2]),
                        jnp.asarray(raw[1::2]),
                        16,
                        jnp.uint32(0x0000FFFF),
                    )
                    paired = np.concatenate([np.asarray(x), np.asarray(y)], axis=-1)
                    nope_out[global_atom * 32 : (global_atom + 1) * 32] = paired
                else:
                    nope_out[global_atom * 64 : (global_atom + 1) * 64] = nope_flat[
                        a_idx
                    ]
                r_raw = rope_flat[a_idx].reshape(16, 4, rope_words)
                bands = native_sc_gather.transpose_quad(
                    [jnp.asarray(r_raw[:, t, :]) for t in range(4)]
                )
                r_quads = np.concatenate([np.asarray(b) for b in bands], axis=-1)
                if packed_out:
                    half = native_sc_gather.PACKED_OUT_ROWS
                    packed = np.concatenate(
                        [
                            r_quads[:half, : native_sc_gather.QUAD_ROPE_WORDS],
                            r_quads[half:, : native_sc_gather.QUAD_ROPE_WORDS],
                        ],
                        axis=-1,
                    )
                    rope_out[global_atom * half : (global_atom + 1) * half] = packed
                else:
                    if r_quads.shape[-1] < 128:
                        r_quads = np.pad(
                            r_quads, ((0, 0), (0, 128 - r_quads.shape[-1]))
                        )
                    rope_out[global_atom * 16 : (global_atom + 1) * 16] = r_quads

        if owner_b > 0:
            if early_dma:
                slot = 0
                for ob in range(owner_b):
                    next_slot = 1 - slot
                    if ob + 1 < owner_b:
                        start_idx(ob + 1, next_slot)
                    if ob > 0:
                        wait_idx(slot)
                    assert slots[slot] is not None
                    serve(ob, slots[slot])
                    slot = next_slot
            else:
                for ob in range(owner_b):
                    base = (owner + ob * num_owners) * occ
                    serve(ob, flat_idx[base : base + occ])

        # Every started index DMA must be waited before exit (incl. owner_b == 0).
        assert not in_flight[0] and not in_flight[1]

    for owner in range(num_owners):
        run_owner(owner)

    return (
        nope_out,
        rope_out,
        nope_flat.reshape(nope_cache.shape),
        rope_flat.reshape(rope_cache.shape),
    )


@pytest.mark.parametrize(
    ("nope_words", "packed_rope", "packed_out"),
    [
        pytest.param(64, False, False, id="tq_nw64"),
        pytest.param(128, False, False, id="fp8_nw128"),
        pytest.param(128, True, False, id="fp8_packed_rope"),
        pytest.param(128, True, True, id="fp8_packed_rope_packed_out"),
    ],
)
@pytest.mark.parametrize("num_live", [0, 1024, 30720, 32768, 35840, 40960])
def test_sc_gather_schedule_0ulp_across_atoms_and_early_dma(
    nope_words, packed_rope, packed_out, num_live
):
    """Exact schedule parity for T=112 across a16, a8, a4, a2, a1 and
    early_dma=False/True with kv_write planting step rows at owner batch 0."""
    rng = np.random.default_rng(20261126 + nope_words + num_live)
    t_bucket, topk = 112, 2048
    out_size = t_bucket * topk
    pages, page_size = 8, 256
    num_tokens_cache = pages * page_size
    nope_rows_per_page = page_size * nope_words // 128
    rope_rows_per_page = page_size // (8 if packed_rope else 4)
    nope_cache = rng.integers(
        0, 1 << 31, (pages, nope_rows_per_page, 128), dtype=np.uint32
    )
    rope_cache = rng.integers(
        0, 1 << 31, (pages, rope_rows_per_page, 128), dtype=np.uint32
    )
    dst_rows = rng.integers(-2, num_tokens_cache, (t_bucket,), dtype=np.int32)
    dst_rows[:16] = np.arange(16, dtype=np.int32)
    dst_rows[16:24] = -1
    w_nope = rng.integers(0, 1 << 31, (t_bucket, nope_words), dtype=np.uint32)
    w_rope = rng.integers(
        0,
        1 << 31,
        (
            t_bucket,
            native_sc_gather.PACKED_ROPE_WORDS
            if packed_rope
            else native_sc_gather.ROPE_WORDS,
        ),
        dtype=np.uint32,
    )
    kv_write = np.asarray(
        native_sc_gather.pack_write_rows(
            jnp.asarray(dst_rows), jnp.asarray(w_nope), jnp.asarray(w_rope)
        )
    )
    indices = rng.integers(0, num_tokens_cache, (t_bucket, topk), dtype=np.int32)
    # Plant step-written rows at slot 0 so kv_write visibility is verified.
    indices[0, :16] = np.arange(16, dtype=np.int32)

    ref_n, ref_r, ref_nc, ref_rc = _simulate_sc_gather_exact(
        nope_cache,
        rope_cache,
        indices,
        out_size=out_size,
        atoms_per_batch=16,
        num_live_indices=num_live,
        kv_write=kv_write,
        packed_rope=packed_rope,
        packed_out=packed_out,
        nope_words=nope_words,
        early_dma=False,
    )
    live_nope_rows = num_live * nope_words // 128
    live_rope_rows = num_live // (8 if packed_out else 4)

    for atoms in (16, 8, 4, 2, 1):
        for early in (False, True):
            got_n, got_r, got_nc, got_rc = _simulate_sc_gather_exact(
                nope_cache,
                rope_cache,
                indices,
                out_size=out_size,
                atoms_per_batch=atoms,
                num_live_indices=num_live,
                kv_write=kv_write,
                packed_rope=packed_rope,
                packed_out=packed_out,
                nope_words=nope_words,
                early_dma=early,
            )
            np.testing.assert_array_equal(
                got_n[:live_nope_rows], ref_n[:live_nope_rows]
            )
            np.testing.assert_array_equal(
                got_r[:live_rope_rows], ref_r[:live_rope_rows]
            )
            np.testing.assert_array_equal(got_nc, ref_nc)
            np.testing.assert_array_equal(got_rc, ref_rc)


# --- 4. End-to-end CPU Pallas interpret 0-ULP verification ------------------


def _build_mixed_attention_inputs(
    num_tokens: int,
    *,
    turboquant: bool,
    packed_rope: bool,
    seed: int,
):
    """Build realistic mixed live-gather sparse MLA inputs (T=64..128, topk=2048,
    topk_cap=512, mixed kv_lens spanning empty / 192 / 256 / 384 / overflow)."""
    rng = np.random.default_rng(seed)
    heads, lkv, rope_dim, topk = 16, 512, 64, 2048
    num_seqs = num_tokens // 4
    pages_per_seq = 4
    page_size = 256
    total_pages = num_seqs * pages_per_seq
    cache_tokens = total_pages * page_size

    q_nope = jnp.asarray(
        rng.standard_normal((num_tokens, heads, lkv)) * 0.25, jnp.bfloat16
    )
    q_pe = jnp.asarray(
        rng.standard_normal((num_tokens, heads, rope_dim)) * 0.25, jnp.bfloat16
    )

    if turboquant:
        tables = tq.make_mla_latent_tables()
        lat = jnp.asarray(rng.standard_normal((cache_tokens, lkv)) * 0.5, jnp.bfloat16)
        k_pe = jnp.asarray(
            rng.standard_normal((cache_tokens, rope_dim)) * 0.5, jnp.float32
        ).astype(jnp.float8_e4m3fn)
        codes, rope_row = attention_interface._tq_pack_sparse_mla_latent(
            lat, k_pe, tables
        )
        nope_packed = kv_cache_utils.pack_tokens(codes, tq.MLA_TQ_NOPE_BYTES)
        rope_packed = kv_cache_utils.pack_tokens(rope_row, 128)
        cache_nope = nope_packed.reshape(total_pages, page_size // 2, 128)
        cache_rope = rope_packed.reshape(total_pages, page_size // 4, 128)
        new_lat = jnp.asarray(
            rng.standard_normal((num_tokens, lkv)) * 0.5, jnp.bfloat16
        )
        new_kpe = jnp.asarray(
            rng.standard_normal((num_tokens, rope_dim)) * 0.5, jnp.float32
        ).astype(jnp.float8_e4m3fn)
        new_codes, new_rope_row = attention_interface._tq_pack_sparse_mla_latent(
            new_lat, new_kpe, tables
        )
        w_nope = attention_interface._pack_lane_dense(new_codes, tq.MLA_TQ_NOPE_BYTES)
        w_rope = attention_interface._pack_lane_dense(new_rope_row, 128)
    else:
        kv_nope_fp8 = jnp.asarray(
            rng.standard_normal((cache_tokens, lkv)) * 0.5, jnp.float32
        ).astype(jnp.float8_e4m3fn)
        kv_rope_fp8 = jnp.asarray(
            rng.standard_normal((cache_tokens, rope_dim)) * 0.5, jnp.float32
        ).astype(jnp.float8_e4m3fn)
        nope_packed = kv_cache_utils.pack_tokens(kv_nope_fp8, lkv)
        if packed_rope:
            rope_packed = kv_cache_utils.pack_tokens(kv_rope_fp8, 64)
            cache_rope = rope_packed.reshape(total_pages, page_size // 8, 128)
        else:
            rope_pad = jnp.pad(kv_rope_fp8, ((0, 0), (0, 64)))
            rope_packed = kv_cache_utils.pack_tokens(rope_pad, 128)
            cache_rope = rope_packed.reshape(total_pages, page_size // 4, 128)
        cache_nope = nope_packed.reshape(total_pages, page_size, 128)
        new_nope_fp8 = jnp.asarray(
            rng.standard_normal((num_tokens, lkv)) * 0.5, jnp.float32
        ).astype(jnp.float8_e4m3fn)
        new_rope_fp8 = jnp.asarray(
            rng.standard_normal((num_tokens, rope_dim)) * 0.5, jnp.float32
        ).astype(jnp.float8_e4m3fn)
        w_nope = attention_interface._pack_lane_dense(new_nope_fp8, lkv)
        if packed_rope:
            w_rope = attention_interface._pack_lane_dense(new_rope_fp8, 64)
        else:
            w_rope = attention_interface._pack_lane_dense(
                jnp.pad(new_rope_fp8, ((0, 0), (0, 64))), 128
            )

    page_indices = jnp.arange(total_pages, dtype=jnp.int32)
    cu_q_lens = jnp.arange(0, num_tokens + 1, 4, dtype=jnp.int32)
    # Leave last sequence as padding so live token_end < num_tokens is also exercised.
    live_seqs = max(1, num_seqs - 1)
    distribution = jnp.array([live_seqs, live_seqs, live_seqs], dtype=jnp.int32)
    max_seq_len = pages_per_seq * page_size

    # Varied per-token kv_lens across groups: 0, ~180, ~310, ~360, and >512 overflow.
    topk_np = np.full((num_tokens, topk), -1, dtype=np.int32)
    group_targets = (180, 310, 360, 560, 250, 320, 340, 290)
    for tok in range(live_seqs * 4):
        g = tok // 16
        if tok == 1:
            kl = 0  # empty rank ownership -> lse = -inf
        else:
            kl = min(group_targets[g % len(group_targets)] + (tok % 7), max_seq_len)
        topk_np[tok, :kl] = rng.integers(0, max_seq_len, size=kl, dtype=np.int32)

    # Plant kv_write targets (some owned, some skipped=-1) into topk slots.
    dst_rows = np.full((num_tokens,), -1, dtype=np.int32)
    for s in range(live_seqs):
        row = s * pages_per_seq * page_size + (s % 16)
        dst_rows[s * 4] = row
        topk_np[s * 4, 0] = s % 16  # local offset inside seq's page 0
    kv_write = native_sc_gather.pack_write_rows(jnp.asarray(dst_rows), w_nope, w_rope)

    return dict(
        q_nope=q_nope,
        q_pe=q_pe,
        cache_nope=cache_nope,
        cache_rope=cache_rope,
        topk_indices=jnp.asarray(topk_np),
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        kv_write=kv_write,
    )


@pytest.mark.parametrize(
    ("num_tokens", "turboquant", "packed_rope", "packed_gather", "mixed_fused_prep"),
    [
        pytest.param(64, True, False, False, False, id="t64_tq_nw64"),
        pytest.param(112, True, False, False, False, id="t112_tq_nw64"),
        pytest.param(128, True, False, False, True, id="t128_tq_nw64_fusedprep"),
        pytest.param(64, False, True, True, False, id="t64_fp8_nw128_packed"),
        pytest.param(112, False, True, True, False, id="t112_fp8_nw128_packed"),
        pytest.param(128, False, True, False, True, id="t128_fp8_nw128_fusedprep"),
    ],
)
def test_mixed_live_attention_cpu_interpret_0ulp_across_atoms_and_early_dma(
    num_tokens, turboquant, packed_rope, packed_gather, mixed_fused_prep
):
    """End-to-end `sparse_ragged_paged_attention` in Pallas CPU interpret mode
    with race detection: `sparsecore_atoms_per_batch` in {16, 8, 4, 2} and
    `sparsecore_gather_early_dma` in {False, True} produce 0-ULP bit-identical
    output, LSE, and updated KV caches."""
    inp = _build_mixed_attention_inputs(
        num_tokens,
        turboquant=turboquant,
        packed_rope=packed_rope,
        seed=42 + num_tokens + int(turboquant) * 7,
    )

    def run(atoms: int, early: bool):
        info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
        pltpu.reset_tpu_interpret_mode_state()
        with (
            mock.patch.object(pltpu, "get_tpu_info", return_value=info),
            mock.patch.object(
                native_sc_gather,
                "dsa_gather_native_sc",
                cpu_interpret.dsa_gather_cpu_interpret,
            ),
            pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)),
        ):
            res = sparse_kernel.sparse_ragged_paged_attention(
                inp["q_nope"],
                inp["cache_nope"],
                inp["cache_rope"],
                inp["topk_indices"],
                inp["page_indices"],
                inp["cu_q_lens"],
                inp["distribution"],
                sm_scale=(512 + 64) ** -0.5,
                k_scale=1.0,
                return_lse=True,
                is_dcp_mode=True,
                cache_layout=sparse_kernel.SPARSECORE_CACHE_LAYOUT,
                topk_cap=512,
                gather_and_attention_chunk_size=256,
                sparsecore_atoms_per_batch=atoms,
                sparsecore_gather_early_dma=early,
                q_pe=inp["q_pe"],
                lse_lane_dense=True,
                lse_mask_empty=True,
                mixed_live_gather=True,
                mixed_live_widths=(192, 256, 384),
                mixed_fused_prep=mixed_fused_prep,
                kv_write=inp["kv_write"],
                packed_rope=packed_rope,
                packed_gather=packed_gather,
                turboquant=turboquant,
            )
            res = jax.block_until_ready(res)
            from jax._src.pallas.mosaic.interpret import interpret_pallas_call

            assert not interpret_pallas_call.races.races_found
            return tuple(np.asarray(x) for x in res)

    ref = run(16, False)
    # Token 1 has kv_len=0 -> lse must be -inf; live non-empty tokens are finite.
    assert np.all(ref[1][1] == -np.inf)
    live_non_empty = [t for t in range(num_tokens - 4) if t != 1]
    assert np.all(np.isfinite(ref[0][live_non_empty]))
    assert np.all(np.isfinite(ref[1][live_non_empty]))

    for atoms, early in ((8, False), (4, False), (2, False), (4, True), (8, True)):
        got = run(atoms, early)
        for g, r in zip(got, ref):
            _assert_bitwise(g, r)


def test_cpu_interpret_positive_control_catches_under_gather():
    """Positive control: deliberately under-gathering live slots poisons them
    with 0x7F7F7F7F and MUST fail bit-equality."""
    inp = _build_mixed_attention_inputs(64, turboquant=True, packed_rope=False, seed=99)

    def run(halve_live: bool):
        def gather_fn(*args, num_live_indices=None, **kwargs):
            if num_live_indices is not None and halve_live:
                num_live_indices = num_live_indices // jnp.int32(4)
            return cpu_interpret.dsa_gather_cpu_interpret(
                *args, num_live_indices=num_live_indices, **kwargs
            )

        info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
        pltpu.reset_tpu_interpret_mode_state()
        sparse_kernel.sparse_ragged_paged_attention.clear_cache()
        with (
            mock.patch.object(pltpu, "get_tpu_info", return_value=info),
            mock.patch.object(native_sc_gather, "dsa_gather_native_sc", gather_fn),
            pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()),
        ):
            out, lse, _, _ = jax.block_until_ready(
                sparse_kernel.sparse_ragged_paged_attention(
                    inp["q_nope"],
                    inp["cache_nope"],
                    inp["cache_rope"],
                    inp["topk_indices"],
                    inp["page_indices"],
                    inp["cu_q_lens"],
                    inp["distribution"],
                    sm_scale=(512 + 64) ** -0.5,
                    k_scale=1.0,
                    return_lse=True,
                    is_dcp_mode=True,
                    cache_layout=sparse_kernel.SPARSECORE_CACHE_LAYOUT,
                    topk_cap=512,
                    gather_and_attention_chunk_size=256,
                    sparsecore_atoms_per_batch=4,
                    sparsecore_gather_early_dma=True,
                    q_pe=inp["q_pe"],
                    lse_lane_dense=True,
                    lse_mask_empty=True,
                    mixed_live_gather=True,
                    mixed_live_widths=(192, 256, 384),
                    kv_write=inp["kv_write"],
                    turboquant=True,
                )
            )
            return np.asarray(out), np.asarray(lse)

    good_out, _ = run(False)
    bad_out, _ = run(True)
    assert not np.array_equal(good_out.view(np.uint16), bad_out.view(np.uint16)), (
        "positive control failed: under-gather must change output bits"
    )


# --- 5. Deviceless TPU7x Mosaic lowering check (no libtpu required) ---------


@pytest.mark.parametrize("atoms", [16, 8, 4, 2])
@pytest.mark.parametrize("early_dma", [False, True])
@pytest.mark.parametrize(
    ("nope_words", "packed_rope", "packed_out"),
    [(64, False, False), (128, True, True)],
)
def test_tpu7x_deviceless_lowering_mixed_gather_atoms_and_early_dma(
    monkeypatch, atoms, early_dma, nope_words, packed_rope, packed_out
):
    """Verify TPU7x deviceless lowering emits the expected SparseCore gather
    symbol across a16/a8/a4/a2 x early_dma x nw64/nw128 with kv_write."""
    tpu7x_dev = AbstractDevice(device_kind="TPU7x", num_cores=1, platform="tpu")
    amesh = AbstractMesh(
        (1,), ("x",), axis_types=(AxisType.Auto,), abstract_device=tpu7x_dev
    )
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    monkeypatch.setattr(mosaic_tpu_info, "get_tpu_info", lambda: info)
    monkeypatch.setattr(jax_tpu_info, "get_tpu_info", lambda: info)

    t_bucket = 112
    nope = jax.ShapeDtypeStruct((16, 256, 128), jnp.uint32)
    rope = jax.ShapeDtypeStruct((16, 32 if packed_rope else 64, 128), jnp.uint32)
    idx = jax.ShapeDtypeStruct((t_bucket * 2048 // 128, 128), jnp.int32)
    live = jax.ShapeDtypeStruct((), jnp.int32)
    kvw = jax.ShapeDtypeStruct((3 * t_bucket, 128), jnp.uint32)

    fn = jax.jit(
        lambda n, r, i, nlive, w: native_sc_gather.dsa_gather_native_sc(
            n,
            r,
            i,
            out_size=t_bucket * 2048,
            atoms_per_batch=atoms,
            wait_mode="overlap_rope",
            serve_pipelined=True,
            num_live_indices=nlive,
            live_multiple=16 * 64,
            linear_indices=True,
            kv_write=w,
            nope_words=nope_words,
            early_dma=early_dma,
            packed_rope=packed_rope,
            packed_out=packed_out,
        )
    )
    with use_abstract_mesh(amesh):
        hlo = (
            fn.trace(nope, rope, idx, live, kvw)
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
    want_sym = (
        f"sc_native_sc_gather_a{atoms}_overlap_rope_"
        f"{'' if nope_words == 128 else f'nw{nope_words}_'}"
        f"pipe_live_kvw"
        f"{'_packedrope' if packed_rope else ''}"
        f"{'_early' if early_dma else ''}"
        f"{'_packedout' if packed_out else ''}"
    )
    assert want_sym in hlo
