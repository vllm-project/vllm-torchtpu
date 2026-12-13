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
"""`TPU_DCP_MLA_SORT_LIVE_GROUPS`: the live-group decode call with its grid
steps formed from the tokens sorted by live count must return every real
row's partial and lse bit for bit as in batch order, on the served decode
arguments (fused live-group prep, capped windows, in-kernel q rope, q / q_pe /
output in VMEM, quad and per-token bodies), with an empty row, an
overflowing row (the fix-up pass) and padding rows. Positive control: a
slot -> token map that is not the prep's moves rows.
"""

import importlib.util
import os

import jax
import numpy as np
import pytest

from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla

pytestmark = pytest.mark.tpu_test


def _load(rel):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", rel)
    spec = importlib.util.spec_from_file_location(
        "_sl_" + os.path.basename(rel)[:-3], path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OV = _load("kernels/test_mla_out_vmem.py")


def _call(p, sort, small_levers, **gather):
    kw = dict(
        sm_scale=OV.SM_SCALE,
        k_scale=OV.K_SCALE,
        return_lse=True,
        cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
        gather_and_attention_chunk_size=512,
        topk_cap=OV.CAP,
        small_chunk_batch_size=4,
        small_chunk_tokens=32,
        q_pe=p["q_raw"],
        q_rope_table=p["rope_table"],
        lse_lane_dense=True,
        lse_mask_empty=True,
        is_dcp_mode=True,
        fused_window_prep=True,
        mixed_live_gather=True,
        mixed_live_widths=(256, 384),
        mixed_body_levers=sparse_mla.MIXED_BODY_DEFAULT
        + sparse_mla.MIXED_KERNEL_V2_LEVERS,
        mixed_body_small_levers=small_levers,
        mixed_body_small_max_tokens=128,
        mixed_fused_prep=True,
        out_vmem=OV.OUT_VMEM_BYTES,
        q_vmem=True,
        sort_live_groups=sort,
        **gather,
    )
    out, lse = jax.block_until_ready(
        sparse_mla.sparse_ragged_paged_attention(*OV._arrays(p)[:7], **kw)
    )
    return OV._bits16(out), np.asarray(lse).view(np.uint32)


LEVERS = (
    sparse_mla.MIXED_BODY_SMALL_DEFAULT + ("quad",),
    sparse_mla.MIXED_BODY_SMALL_DEFAULT,
    sparse_mla.MIXED_BODY_SMALL_DEFAULT + ("pair",),
    sparse_mla.MIXED_BODY_SMALL_DEFAULT + ("xqk",),
)


# The decode gathers: a 4-deep ring that skips the dead streams the prep marks
# (TPU_SPARSE_MLA_GATHER_BUFFERS=4, TPU_SPARSE_MLA_GATHER_SKIP_DEAD=1), and the
# served one, which also deals the prep's live-atom list
# (TPU_SPARSE_MLA_GATHER_ATOM_LIST=1).
SKIP_DEAD = {"sparsecore_gather_buffers": 4, "sparsecore_gather_skip_dead": True}
GATHERS = ({}, SKIP_DEAD, {**SKIP_DEAD, "sparsecore_gather_atom_list": True})


@pytest.mark.parametrize("real", [36, 64])
@pytest.mark.parametrize("levers", LEVERS, ids=["quad", "per_token", "pair", "xqk"])
@pytest.mark.parametrize("gather", GATHERS, ids=["pipelined", "skip_dead", "atom_list"])
def test_sorted_groups_bit_identical(real, levers, gather):
    if jax.devices()[0].platform != "tpu":
        pytest.skip("SparseCore-layout sparse MLA needs a TPU")
    p = OV._problem(real, seed=real + 3)
    ref_out, ref_lse = _call(p, False, levers, **gather)
    out, lse = _call(p, True, levers, **gather)
    np.testing.assert_array_equal(out[:real], ref_out[:real])
    np.testing.assert_array_equal(lse[:real], ref_lse[:real])
    # Rows past the real tokens keep the lse the call was handed (-inf).
    np.testing.assert_array_equal(lse[real:], ref_lse[real:])


def test_live_group_order_sorts_real_tokens_first():
    topk = np.full((8, 128), -1, np.int32)
    for t, n in enumerate([5, 0, 9, 5, 2, 7, 1, 3]):
        topk[t, :n] = np.arange(n)
    order = np.asarray(sparse_mla.live_group_order(jax.numpy.asarray(topk), 6))
    # Real tokens 0..5 by count (stable), then padding tokens 6, 7.
    np.testing.assert_array_equal(order, [1, 4, 0, 3, 5, 2, 6, 7])


def test_positive_control_wrong_slot_map(monkeypatch):
    """A slot -> token map that is not the prep's (two slots swapped) makes
    the kernel attend those tokens with each other's KV."""
    if jax.devices()[0].platform != "tpu":
        pytest.skip("SparseCore-layout sparse MLA needs a TPU")
    real = 64
    p = OV._problem(real, seed=real + 3)
    ref_out, _ = _call(p, False, LEVERS[0], **GATHERS[-1])
    prep = sparse_mla.prepare_capped_window_live_fused

    def swapped_map(*args, **kwargs):
        out = prep(*args, **kwargs)
        if not kwargs.get("sort_tokens"):
            return out
        order = out[-1]
        return (*out[:-1], order.at[0:2].set(order[1::-1]))

    monkeypatch.setattr(sparse_mla, "prepare_capped_window_live_fused", swapped_map)
    jax.clear_caches()
    out, _ = _call(p, True, LEVERS[0], **GATHERS[-1])
    jax.clear_caches()
    assert not np.array_equal(out[:real], ref_out[:real])


def test_prep_slot_order_matches_reference():
    """The prep's in-kernel order, kv_lens and group table against
    `live_group_order` and the batch-order prep."""
    if jax.devices()[0].platform != "tpu":
        pytest.skip("Mosaic kernel")
    rng = np.random.default_rng(0)
    tokens, topk_w, cap, page, pages, seqs = 96, 2048, 512, 256, 512, 24
    bt = np.concatenate([rng.permutation(pages) for _ in range(seqs)]).astype(np.int32)
    topk = np.full((tokens, topk_w), -1, np.int32)
    counts = rng.integers(0, 700, tokens)
    for t in range(tokens):
        topk[t, : counts[t]] = np.sort(rng.choice(64 * page, counts[t], replace=False))
    cu = (np.arange(seqs + 1) * 4).astype(np.int32)
    end = jax.numpy.int32(88)
    kw = dict(
        chunk_size=tokens,
        kernel_batch_size=16,
        topk_cap=cap,
        page_size=page,
        total_num_pages=pages,
    )
    args = (jax.numpy.asarray(topk), jax.numpy.asarray(bt), jax.numpy.asarray(cu), end)
    _, kv, _, _ = sparse_mla.prepare_capped_window_live_fused(*args, **kw)
    _, kv_s, tab_s, _, order = sparse_mla.prepare_capped_window_live_fused(
        *args, sort_tokens=True, **kw
    )
    order = np.asarray(order)
    ref = np.asarray(sparse_mla.live_group_order(args[0], end))
    np.testing.assert_array_equal(order, ref)
    np.testing.assert_array_equal(np.asarray(kv_s), np.asarray(kv)[order])
    ref_tab, _ = sparse_mla.live_group_table(
        jax.numpy.asarray(np.asarray(kv)[order]),
        end,
        chunk_size=tokens,
        kernel_batch_size=16,
        topk_cap=cap,
        num_windows=topk_w // cap,
    )
    np.testing.assert_array_equal(np.asarray(tab_s), np.asarray(ref_tab))
