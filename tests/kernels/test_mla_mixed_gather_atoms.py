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
3. End-to-end `sparse_ragged_paged_attention` CPU Pallas interpret live-bound
   0-ULP integration check (with race detection) across atoms_per_batch and
   positive controls (`kv_write` enabled only when T <= MAX_WRITE_TOKENS=64).
4. Deviceless TPU7x Mosaic lowering for a16/a8/a4/a2 x early_dma x
   packed_rope/packed_out at T=64 (with kv_write) and T=112 (without kv_write).
5. TPU SparseCore test (`tpu_test`) running the real `dsa_gather_native_sc`
   kernel at T=48/64 (with kv_write) and T=112 (without kv_write) across
   atoms in {16, 8, 4} and early_dma in {False, True} vs a NumPy reference.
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
from vllm_torchtpu.kernels.mla.sparse import (  # noqa: E402
    native_sc_cache_layout,
    native_sc_gather,
)
from vllm_torchtpu.layers.core import attention_interface  # noqa: E402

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
        "16=4",
        "32=4",
        "3",
        "32",
        "48=12",
        "48=24",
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


def test_mixed_gather_atoms_rejects_resolved_non_divisor(monkeypatch):
    monkeypatch.setenv(ATOM_ENV, "8")
    with pytest.raises(ValueError, match=ATOM_ENV):
        attention_interface.dcp_mixed_gather_atoms(44)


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
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    with mock.patch.object(pltpu, "get_tpu_info", return_value=info):
        for req_atoms, (
            want_round_toks,
            want_owner_b,
            want_max_atoms,
        ) in expected.items():
            nc, nsc, apb, occ, nb = native_sc_gather.live_vec_geometry(
                out_size, req_atoms
            )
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


# --- 4. End-to-end CPU Pallas interpret 0-ULP verification ------------------


def _build_mixed_attention_inputs(
    num_tokens: int,
    *,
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

    # Mirror production kv_write_in_gather_supported: only fuse kv_write into
    # the gather when num_tokens <= MAX_WRITE_TOKENS (64).
    if num_tokens <= native_sc_gather.MAX_WRITE_TOKENS:
        dst_rows = np.full((num_tokens,), -1, dtype=np.int32)
        for s in range(live_seqs):
            row = s * pages_per_seq * page_size + (s % 16)
            dst_rows[s * 4] = row
            topk_np[s * 4, 0] = s % 16  # local offset inside seq's page 0
        kv_write = native_sc_gather.pack_write_rows(
            jnp.asarray(dst_rows), w_nope, w_rope
        )
    else:
        kv_write = None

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
    ("num_tokens", "packed_rope", "packed_gather", "mixed_fused_prep"),
    [
        pytest.param(64, False, False, False, id="t64_fp8_std"),
        pytest.param(64, True, True, False, id="t64_fp8_packed"),
        pytest.param(112, True, True, False, id="t112_fp8_packed"),
        pytest.param(128, True, False, True, id="t128_fp8_fusedprep"),
    ],
)
def test_mixed_live_attention_cpu_interpret_live_bound_0ulp(
    num_tokens, packed_rope, packed_gather, mixed_fused_prep
):
    """CPU Pallas interpret check (with race detection) that
    `sparse_ragged_paged_attention` stays inside the gathered live bound across
    `sparsecore_atoms_per_batch` in {16, 8, 4, 2} (the CPU stand-in replaces
    the SparseCore gather and ignores `early_dma`; the real gather kernel and
    early-DMA loop are verified by `test_tpu_native_sc_gather_atoms_and_early_dma`)."""
    inp = _build_mixed_attention_inputs(
        num_tokens,
        packed_rope=packed_rope,
        seed=42 + num_tokens + int(packed_rope) * 7,
    )

    def run(atoms: int, early: bool):
        info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
        pltpu.reset_tpu_interpret_mode_state()
        try:
            with (
                mock.patch.object(pltpu, "get_tpu_info", return_value=info),
                mock.patch.object(
                    native_sc_gather,
                    "dsa_gather_native_sc",
                    cpu_interpret.dsa_gather_cpu_interpret,
                ),
                pltpu.force_tpu_interpret_mode(
                    pltpu.InterpretParams(detect_races=True)
                ),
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
                    mixed_live_widths=(256, 384),
                    mixed_fused_prep=mixed_fused_prep,
                    kv_write=inp["kv_write"],
                    packed_rope=packed_rope,
                    packed_gather=packed_gather,
                )
                res = jax.block_until_ready(res)
                from jax._src.pallas.mosaic.interpret import interpret_pallas_call

                assert not interpret_pallas_call.races.races_found
                return tuple(np.asarray(x) for x in res)
        finally:
            sparse_kernel.sparse_ragged_paged_attention.clear_cache()

    ref = run(16, False)
    # Token 1 has kv_len=0 -> lse must be -inf; live non-empty tokens are finite.
    assert np.all(ref[1][1] == -np.inf)
    live_non_empty = [t for t in range(num_tokens - 4) if t != 1]
    assert np.all(np.isfinite(ref[0][live_non_empty]))
    assert np.all(np.isfinite(ref[1][live_non_empty]))

    for atoms in (8, 4, 2):
        got = run(atoms, False)
        for g, r in zip(got, ref):
            _assert_bitwise(g, r)


def test_cpu_interpret_positive_control_catches_under_gather():
    """Positive control: deliberately under-gathering live slots poisons them
    with 0x7F7F7F7F and MUST fail bit-equality."""
    inp = _build_mixed_attention_inputs(64, packed_rope=False, seed=99)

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
        try:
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
                        mixed_live_widths=(256, 384),
                        kv_write=inp["kv_write"],
                    )
                )
                return np.asarray(out), np.asarray(lse)
        finally:
            sparse_kernel.sparse_ragged_paged_attention.clear_cache()

    good_out, _ = run(False)
    bad_out, _ = run(True)
    assert not np.array_equal(good_out.view(np.uint16), bad_out.view(np.uint16)), (
        "positive control failed: under-gather must change output bits"
    )


# --- 4. Deviceless TPU7x Mosaic lowering check (no libtpu required) ---------


@pytest.mark.parametrize(("t_bucket", "with_kvw"), [(64, True), (112, False)])
@pytest.mark.parametrize("atoms", [16, 8, 4, 2])
@pytest.mark.parametrize("early_dma", [False, True])
@pytest.mark.parametrize(
    ("packed_rope", "packed_out"),
    [(False, False), (True, True)],
)
def test_tpu7x_deviceless_lowering_mixed_gather_atoms_and_early_dma(
    monkeypatch, t_bucket, with_kvw, atoms, early_dma, packed_rope, packed_out
):
    """Verify TPU7x deviceless lowering emits the expected SparseCore gather
    symbol across a16/a8/a4/a2 x early_dma x packed_rope/packed_out, with
    kv_write at T=64 (<= MAX_WRITE_TOKENS) and kv_write=None at T=112."""
    tpu7x_dev = AbstractDevice(device_kind="TPU7x", num_cores=1, platform="tpu")
    amesh = AbstractMesh(
        (1,), ("x",), axis_types=(AxisType.Auto,), abstract_device=tpu7x_dev
    )
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    monkeypatch.setattr(mosaic_tpu_info, "get_tpu_info", lambda: info)
    monkeypatch.setattr(jax_tpu_info, "get_tpu_info", lambda: info)

    nope = jax.ShapeDtypeStruct((16, 256, 128), jnp.uint32)
    rope = jax.ShapeDtypeStruct((16, 32 if packed_rope else 64, 128), jnp.uint32)
    idx = jax.ShapeDtypeStruct((t_bucket * 2048 // 128, 128), jnp.int32)
    live = jax.ShapeDtypeStruct((), jnp.int32)
    kvw = jax.ShapeDtypeStruct((3 * t_bucket, 128), jnp.uint32) if with_kvw else None

    if with_kvw:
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
                early_dma=early_dma,
                packed_rope=packed_rope,
                packed_out=packed_out,
            )
        )
        args = (nope, rope, idx, live, kvw)
    else:
        fn = jax.jit(
            lambda n, r, i, nlive: native_sc_gather.dsa_gather_native_sc(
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
                kv_write=None,
                early_dma=early_dma,
                packed_rope=packed_rope,
                packed_out=packed_out,
            )
        )
        args = (nope, rope, idx, live)

    with use_abstract_mesh(amesh):
        hlo = fn.trace(*args).lower(lowering_platforms=("tpu",)).as_text()
    want_sym = (
        f"sc_native_sc_gather_a{atoms}_overlap_rope_"
        f"pipe_live"
        f"{'_kvw' if with_kvw else ''}"
        f"{'_packedrope' if packed_rope else ''}"
        f"{'_early' if early_dma else ''}"
        f"{'_packedout' if packed_out else ''}"
    )
    assert want_sym in hlo


# --- 5. Real TPU SparseCore kernel parity (atoms x early_dma x kv_write) ----


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("t_bucket", "num_live", "with_kvw"),
    [(48, 15 * 1024, True), (64, 21 * 1024, True), (112, 35 * 1024, False)],
)
@pytest.mark.parametrize("atoms", [16, 8, 4])
@pytest.mark.parametrize("early_dma", [False, True])
def test_tpu_native_sc_gather_atoms_and_early_dma(
    t_bucket, num_live, with_kvw, atoms, early_dma
):
    """Run the real `dsa_gather_native_sc` SparseCore kernel on TPU across
    atoms in {16, 8, 4}, early_dma in {False, True}, linear_indices, live
    bounds, and kv_write (<= 64 tokens), checking 0-ULP parity vs NumPy."""
    if jax.devices()[0].platform != "tpu":
        pytest.skip("native-SC gather requires a TPU SparseCore")

    pages, page_size = 32, 256
    cache_tokens = pages * page_size
    out_size = t_bucket * 2048
    rng = np.random.default_rng(20261129 + t_bucket)
    nope_u8 = rng.integers(0, 256, (pages, page_size, 4, 128), np.uint8)
    rope_u8 = rng.integers(0, 0x7E, (pages, page_size // 4, 4, 128), np.uint8)
    rope_u8[..., 64:] = 0
    nope_i32 = native_sc_cache_layout.pack_nope(nope_u8)
    rope_i32 = native_sc_cache_layout.pack_rope_banded(rope_u8)

    flat_idx = rng.integers(0, cache_tokens, out_size, dtype=np.int32)
    idx_2d = flat_idx.reshape(out_size // 128, 128)

    # Expected caches after kv_write (if active)
    exp_nope_flat = native_sc_cache_layout.flatten_nope_rows(nope_i32).copy()
    exp_rope_u8 = rope_u8.reshape(-1, 128).copy()
    kv_write = None
    if with_kvw:
        dst_rows = np.full((t_bucket,), -1, dtype=np.int32)
        for i in range(0, t_bucket, 2):
            dst_rows[i] = (i * 19 + 5) % cache_tokens
        w_nope_u8 = rng.integers(0, 256, (t_bucket, 512), np.uint8)
        w_rope_u8 = rng.integers(0, 0x7E, (t_bucket, 128), np.uint8)
        w_rope_u8[:, 64:] = 0
        w_nope = jnp.asarray(w_nope_u8.view(np.uint32).reshape(t_bucket, 128))
        w_rope = jnp.asarray(w_rope_u8.view(np.uint32).reshape(t_bucket, 32))
        kv_write = native_sc_gather.pack_write_rows(
            jnp.asarray(dst_rows), w_nope, w_rope
        )
        for i, d in enumerate(dst_rows):
            if d >= 0:
                exp_nope_flat[d] = w_nope_u8[i].view(np.uint32)
                exp_rope_u8[d] = w_rope_u8[i]

    res = native_sc_gather.dsa_gather_native_sc(
        jnp.asarray(nope_i32),
        jnp.asarray(rope_i32),
        jnp.asarray(idx_2d),
        out_size=out_size,
        atoms_per_batch=atoms,
        wait_mode="overlap_rope",
        serve_pipelined=True,
        num_live_indices=jnp.int32(num_live),
        live_multiple=16 * 64,
        linear_indices=True,
        kv_write=kv_write,
        early_dma=early_dma,
    )
    res = jax.block_until_ready(res)
    got_nope, got_rope = np.asarray(res[0]), np.asarray(res[1])

    np.testing.assert_array_equal(
        got_nope[:num_live], exp_nope_flat[flat_idx[:num_live]]
    )
    exp_rope_tc = native_sc_cache_layout.pack_selected_rope_for_tc(
        exp_rope_u8[flat_idx[:num_live]]
    )
    np.testing.assert_array_equal(got_rope[: num_live // 4], exp_rope_tc)
    if with_kvw:
        got_cache_nope = native_sc_cache_layout.flatten_nope_rows(np.asarray(res[2]))
        np.testing.assert_array_equal(got_cache_nope, exp_nope_flat)
