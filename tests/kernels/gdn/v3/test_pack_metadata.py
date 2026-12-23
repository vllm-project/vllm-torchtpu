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
"""CPU tests for packing the GDN v3 kernel metadata into one SMEM operand."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.kernels.gdn.v3 import config, memory_ref, metadata

MAX_SEQS, WINDOW, BATCH = 6, 4, 64
# Three verify windows (one short), then a 20-token prefill.
QUERY_LENS = [4, 4, 3, 20, 0, 0]
SEQ_LENS = [30, 40, 50, 20, 0, 0]


def _cfg(mode: config.GDNMode, tile_size: int) -> config.GDNConfig:
    return config.GDNConfig(
        mode=mode,
        dtypes=config.Dtypes(
            act_in=jnp.bfloat16.dtype,
            act_out=jnp.bfloat16.dtype,
            compute=jnp.float32.dtype,
            recurrent_state=jnp.float32.dtype,
            conv_state=jnp.float32.dtype,
        ),
        batch_size=BATCH,
        dim_size=768,
        kernel_size=4,
        tile_size=tile_size,
        num_kq_heads=1,
        num_v_heads=4,
        kq_head_dim=128,
        v_head_dim=128,
        window_size=WINDOW if mode == config.GDNMode.BATCHED else 1,
    )


def _metas() -> tuple[memory_ref.MetadataRef, memory_ref.MetadataRef]:
    query_start_loc = jnp.asarray(np.cumsum([0, *QUERY_LENS]), jnp.int32)
    seq_lens = jnp.asarray(SEQ_LENS, jnp.int32)
    state_indices = jnp.arange(1, MAX_SEQS + 1, dtype=jnp.int32) * WINDOW
    read_offsets = jnp.asarray([1, 0, 3, 0, 0, 0], jnp.int32)
    ckpt_indices = state_indices[:, None] + jnp.arange(WINDOW, dtype=jnp.int32)
    common = dict(
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        read_offsets=read_offsets,
        ckpt_indices=ckpt_indices,
    )
    batched = metadata.compute_batched_seq_metadata(
        cfg=_cfg(config.GDNMode.BATCHED, 4), end_seq=jnp.int32(3), **common
    )
    per_seq = metadata.compute_per_seq_metadata(
        cfg=_cfg(config.GDNMode.PER_SEQ, 16),
        start_seq=jnp.int32(3),
        end_seq=jnp.int32(4),
        prefill_ckpt_offsets=jnp.asarray([0, 0, 0, 16, 0, 0], jnp.int32),
        prefill_ckpt_indices=jnp.asarray([-1, -1, -1, 40, -1, -1], jnp.int32),
        **common,
    )
    return batched, per_seq


def _reads(meta) -> list:
    """Every scalar the kernel can read from `meta`, in a fixed order."""
    out = [meta.num_tiles[...]]
    for wrapped in (
        meta.p_id_to_s_idx,
        meta.p_id_to_r_base,
        meta.p_id_to_r_size,
        meta.p_id_is_first_tile,
        meta.p_id_is_last_tile,
    ):
        rows = wrapped.data.shape[0] // wrapped.shape[1]
        out += [
            wrapped[p, i]
            for p, i in itertools.product(range(rows), range(wrapped.shape[1]))
        ]
    for name in (
        "s_idx_has_initial_state",
        "s_idx_to_state_indices",
        "s_idx_to_read_offset",
        "s_idx_to_prefill_ckpt_row",
        "s_idx_to_prefill_ckpt_index",
    ):
        if getattr(meta, name) is not None:
            out += [getattr(meta, name)[s] for s in range(MAX_SEQS)]
    out += [
        meta.s_idx_to_ckpt_indices[s, t]
        for s, t in itertools.product(range(MAX_SEQS), range(WINDOW))
    ]
    return out


def test_packed_views_read_what_the_separate_operands_hold():
    metas = _metas()
    packed, unpack = memory_ref.pack_metadata(metas)
    assert packed.dtype == jnp.int32 and packed.ndim == 1
    assert packed.size == sum(leaf.size for leaf in jax.tree.leaves(metas))

    views = unpack(np.asarray(packed))
    for meta, view in zip(metas, views, strict=True):
        expected, got = _reads(meta), _reads(view)
        assert len(expected) == len(got)
        for e, g in zip(expected, got, strict=True):
            e, g = np.asarray(e), np.asarray(g)
            want_dtype = np.bool_ if e.dtype == np.bool_ else np.int32
            assert g.dtype == want_dtype
            assert g == e
