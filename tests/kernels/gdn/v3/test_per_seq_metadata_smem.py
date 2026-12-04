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
"""Parity and HLO tests for TPU SMEM compute_per_seq_metadata tile-map builder."""

from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.gdn.v3 import config, metadata


def _cfg(batch_size: int, chunk_size: int = 64, tile_size: int = 64):
    if chunk_size != tile_size:
        return SimpleNamespace(
            batch_size=batch_size,
            chunk_size=chunk_size,
            tile_size=tile_size,
            seq_tile_size=1,
        )
    return config.GDNConfig(
        mode=config.GDNMode.PER_SEQ,
        dtypes=config.Dtypes(
            act_in=jnp.float32.dtype,
            act_out=jnp.float32.dtype,
            compute=jnp.float32.dtype,
            recurrent_state=jnp.float32.dtype,
            conv_state=jnp.float32.dtype,
        ),
        batch_size=batch_size,
        dim_size=1536,
        kernel_size=4,
        tile_size=tile_size,
        num_kq_heads=2,
        num_v_heads=8,
        kq_head_dim=128,
        v_head_dim=128,
    )


def _qsl(query_lens: list[int], max_seqs: int) -> jnp.ndarray:
    arr = np.zeros((max_seqs + 1,), dtype=np.int32)
    arr[1 : len(query_lens) + 1] = np.cumsum(query_lens, dtype=np.int32)
    arr[len(query_lens) + 1 :] = arr[len(query_lens)]
    return jnp.asarray(arr, dtype=jnp.int32)


def _unwrap(x):
    return np.asarray(x.data if hasattr(x, "data") else x)


def _stock_ref(cfg, **kwargs):
    with mock.patch.object(metadata.jax, "default_backend", return_value="cpu"):
        return metadata.compute_per_seq_metadata(cfg=cfg, **kwargs)


@pytest.mark.parametrize("with_ckpt", [False, True])
@pytest.mark.parametrize(
    (
        "case_name",
        "max_tokens",
        "max_seqs",
        "qlens",
        "start_seq",
        "end_seq",
        "offsets",
        "indices",
        "chunk_size",
        "tile_size",
    ),
    [
        ("empty", 64, 8, [1, 1], 2, 2, [0, 0], [-1, -1], 64, 64),
        ("single_64", 64, 8, [64], 0, 1, [0], [-1], 64, 64),
        ("non_aligned_m65", 65, 8, [65], 0, 1, [33], [5], 64, 64),
        (
            "start_seq_roll_and_zero_mid",
            642,
            8,
            [1, 1, 192, 0, 130, 64],
            2,
            6,
            [0, 0, 70, 0, 64, 0],
            [-1, -1, 6, -1, 8, -1],
            64,
            64,
        ),
        (
            "all_slots_active",
            256,
            4,
            [64, 64, 64, 64],
            0,
            4,
            [32, 0, 64, 16],
            [1, -1, 2, 3],
            64,
            64,
        ),
        ("tile_ne_chunk", 256, 8, [100, 50], 0, 2, [40, 0], [3, -1], 32, 64),
        (
            "trunc_num_tiles_gt_max_tokens",
            64,
            128,
            [1] * 80,
            0,
            80,
            [0] * 80,
            [-1] * 80,
            64,
            64,
        ),
        (
            "unaligned_2x8191",
            16384,
            128,
            [8191, 8191],
            0,
            2,
            [192, 4099],
            [7, 9],
            64,
            64,
        ),
        (
            "full_128_seqs_16k",
            16384,
            128,
            [128] * 128,
            0,
            128,
            [64] * 64 + [0] * 64,
            list(range(64)) + [-1] * 64,
            64,
            64,
        ),
        (
            "k3_prefill_16640_super",
            16640,
            128,
            [8192, 8448],
            0,
            2,
            [4096, 4096],
            [60, 61],
            256,
            256,
        ),
    ],
)
def test_compute_per_seq_metadata_matches_stock_exact(
    with_ckpt,
    case_name,
    max_tokens,
    max_seqs,
    qlens,
    start_seq,
    end_seq,
    offsets,
    indices,
    chunk_size,
    tile_size,
):
    del case_name
    cfg = _cfg(max_tokens, chunk_size=chunk_size, tile_size=tile_size)
    seq_lens = np.zeros((max_seqs,), dtype=np.int32)
    seq_lens[: len(qlens)] = np.asarray(qlens, dtype=np.int32) + 16
    kwargs = dict(
        seq_lens=jnp.asarray(seq_lens, dtype=jnp.int32),
        query_start_loc=_qsl(qlens, max_seqs),
        state_indices=jnp.arange(max_seqs, dtype=jnp.int32),
        read_offsets=jnp.zeros((max_seqs,), dtype=jnp.int32),
        start_seq=jnp.int32(start_seq),
        end_seq=jnp.int32(end_seq),
    )
    if with_ckpt:
        off = np.zeros((max_seqs,), dtype=np.int32)
        idx = np.full((max_seqs,), -1, dtype=np.int32)
        off[: len(offsets)] = offsets
        idx[: len(indices)] = indices
        kwargs["prefill_ckpt_offsets"] = jnp.asarray(off, dtype=jnp.int32)
        kwargs["prefill_ckpt_indices"] = jnp.asarray(idx, dtype=jnp.int32)

    ref = _stock_ref(cfg, **kwargs)
    got = metadata.compute_per_seq_metadata(cfg=cfg, **kwargs)

    nt = int(ref.num_tiles)
    assert int(got.num_tiles) == nt
    valid_len = min(nt, max_tokens)
    for field in (
        "p_id_to_s_idx",
        "p_id_to_r_base",
        "p_id_to_r_size",
        "p_id_is_first_tile",
        "p_id_is_last_tile",
    ):
        got_arr = _unwrap(getattr(got, field))
        ref_arr = _unwrap(getattr(ref, field))
        assert got_arr.dtype == ref_arr.dtype
        assert got_arr.shape == ref_arr.shape
        np.testing.assert_array_equal(got_arr[:valid_len], ref_arr[:valid_len])
        if jax.default_backend() == "tpu" and valid_len < max_tokens:
            assert int(np.sum(got_arr[valid_len:] != 0)) == 0

    np.testing.assert_array_equal(
        np.asarray(got.s_idx_has_initial_state), np.asarray(ref.s_idx_has_initial_state)
    )
    if with_ckpt:
        np.testing.assert_array_equal(
            np.asarray(got.s_idx_to_prefill_ckpt_row),
            np.asarray(ref.s_idx_to_prefill_ckpt_row),
        )
        np.testing.assert_array_equal(
            np.asarray(got.s_idx_to_prefill_ckpt_index),
            np.asarray(ref.s_idx_to_prefill_ckpt_index),
        )


@pytest.mark.parametrize("max_tokens", [16384, 16640])
def test_smem_metadata_eliminates_hlo_gathers_on_tpu(max_tokens: int):
    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU backend.")
    cfg = _cfg(max_tokens, chunk_size=256, tile_size=256)
    max_seqs = 128
    sl = jnp.asarray([max_tokens] + [0] * (max_seqs - 1), dtype=jnp.int32)
    qsl = _qsl([max_tokens], max_seqs)
    si = jnp.arange(max_seqs, dtype=jnp.int32)
    ro = jnp.zeros((max_seqs,), dtype=jnp.int32)
    pco = jnp.full((max_seqs,), -1, dtype=jnp.int32)
    pci = jnp.full((max_seqs,), -1, dtype=jnp.int32)

    @jax.jit
    def _run(sl, qsl, si, ro, pco, pci):
        m = metadata.compute_per_seq_metadata(
            cfg,
            sl,
            qsl,
            si,
            ro,
            jnp.int32(0),
            jnp.int32(1),
            prefill_ckpt_offsets=pco,
            prefill_ckpt_indices=pci,
        )
        return (
            m.num_tiles,
            m.p_id_to_s_idx.data,
            m.p_id_to_r_base.data,
            m.p_id_to_r_size.data,
            m.p_id_is_first_tile.data,
            m.p_id_is_last_tile.data,
        )

    hlo = _run.lower(sl, qsl, si, ro, pco, pci).compile().as_text()
    assert "build_per_seq_tile_maps_smem_ckpt" in hlo
    assert "gather(" not in hlo
