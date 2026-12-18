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
"""CPU unit tests for QWEN4_EXP_PD_REPACK_L2 (pd_staging / pd_paired)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from vllm_torchtpu.models.qwen4_exp.experimental import pd_paired as pp  # noqa: E402
from vllm_torchtpu.models.qwen4_exp.experimental import pd_staging as st  # noqa: E402

F8 = jnp.float8_e4m3fn


@pytest.mark.parametrize(
    ("overrides", "expected_substr"),
    [
        ({"route": None}, "QWEN4_EXP_PD_ROUTED_DST"),
        ({"_l2_gdn": None}, "GDN conv channels"),
        ({"pool_rows": 48}, "pool kernel pages of 48 rows"),
        ({"kv_head": 2}, "2 KV heads"),
    ],
)
def test_l2_unsupported_reasons(overrides, expected_substr):
    c = object.__new__(st.StagedConsumer)
    c.route = overrides.get("route", object())
    c._l2_gdn = overrides.get("_l2_gdn", object())
    rows = overrides.get("pool_rows", 64)
    c.pool = torch.empty((2, rows, 1, st.ROW_SUBLANES, st.ROW_LANES), dtype=torch.uint8)
    c.rank = SimpleNamespace(kv_head=overrides.get("kv_head", 0))
    reasons = c._l2_unsupported()
    assert any(expected_substr in r for r in reasons), reasons


def test_l2_plan_draft_cached_guard_falls_back_or_builds(monkeypatch):
    c = object.__new__(st.StagedConsumer)
    c.route = object()
    c._l2_gdn = object()
    c.pool = torch.empty((4, 64, 1, st.ROW_SUBLANES, st.ROW_LANES), dtype=torch.uint8)
    c.rank = SimpleNamespace(kv_head=0, tp_rank=0)
    c.skips = {1: (16, None), 2: (16, None)}
    c.draft_zero = {1: 64, 2: 64}
    c.draft_cached = {1: 32, 2: 16}  # uuid 1: Dp=32 > skip=16; uuid 2: Dp=16 <= skip
    c.draft_kv = True
    c._main_pairs = {}
    c._dst_compressed = {}
    c._dst_owner = {}
    c._gdn_names = ()
    c._state_entry = 0
    c.dst_block = 64
    c.ratio = 4
    c.reservations = {1: {}, 2: {}}
    c._l2_dcap = 16

    # uuid 1: Dp (32) > skip (16) -> must fall back and increment l2_stats["fallbacks"].
    assert c._l2_plan(1, {}, num_tokens=64) is None
    assert c.l2_stats["fallbacks"] == 1

    # uuid 2: Dp (16) <= skip (16) -> proceeds to l2_routed_runs and returns tables.
    fake_runs = np.array([[1, 64, 8, st.L2_COPY]], dtype=np.int64)
    monkeypatch.setattr(st, "l2_routed_runs", lambda **kw: (fake_runs, 8, 0, 8))
    tables = c._l2_plan(2, {}, num_tokens=64)
    assert tables is not None and len(tables) == 1
    assert c.l2_stats["loads"] == 1
    assert c.l2_stats["fallbacks"] == 1


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("dcap", [16, 4])
def test_l2_interpret_matches_reference_byte_for_byte(paired, dcap):
    """Interpret-mode L2 (unpaired and paired, COPY, FILL, multi-table dcap)."""
    rng = np.random.default_rng(42 if not paired else 43)
    pool_pages, krows = 4, 32
    stage_pages, srows = 3, 32
    stage_u8 = rng.integers(0, 256, size=(stage_pages * srows, 4, 256), dtype=np.uint8)
    stage_u8[0] = 0  # null row
    pool_init_u8 = rng.integers(
        0, 256, size=(pool_pages, krows, 1, 4, 256), dtype=np.uint8
    )

    pool_j = jax.lax.bitcast_convert_type(jnp.asarray(pool_init_u8), F8)
    stage_j = jax.lax.bitcast_convert_type(
        jnp.asarray(stage_u8.reshape(stage_pages, srows, 1, 4, 256)), F8
    )

    # Build descriptors: HEAD0 (or PAIR0), COPY, and FILL (draft-gap zero fill).
    # Keep dst ranges disjoint across pages.
    base_runs = np.array(
        [
            [5, 32, 6, st.L2_COPY],  # COPY 6 rows from stage[5..11) -> pool page 1
            [0, 40, 4, st.L2_FILL],  # FILL 4 zero rows -> pool page 1 [8..12)
        ],
        dtype=np.int64,
    )
    if not paired:
        head_runs = np.array([[10, 64, 8, st.L2_HEAD0]], dtype=np.int64)
        desc = st.l2_pieces(np.concatenate([head_runs, base_runs]), krows)
        l2_fn = st.make_repack_l2(dcap=dcap, block=min(dcap, 4), interpret=True)
    else:
        pair_runs = np.array([[10, 64, 8, pp.L2_PAIR0, 40]], dtype=np.int64)
        desc = pp.l2_with_pairs(
            st,
            st.l2_pieces(base_runs, krows),
            pp.l2_pieces_paired(st, pair_runs, krows),
        )
        l2_fn = pp.make_repack_l2_paired(
            st, dcap=dcap, block=min(dcap, 4), interpret=True
        )

    tables = st.l2_tables(desc, dcap=dcap)
    if dcap == 4:
        assert len(tables) >= 1

    out_pool = pool_j
    for t in tables:
        out_pool, _ = l2_fn(out_pool, stage_j, jnp.asarray(t, dtype=jnp.int32))

    got_u8 = np.asarray(jax.lax.bitcast_convert_type(out_pool, jnp.uint8))

    # Build byte-exact numpy reference.
    ref_u8 = pool_init_u8.reshape(-1, 4, 256).copy()
    ref_u8[32:38] = stage_u8[5:11]
    ref_u8[40:44] = 0
    if not paired:
        ref_u8[64:72, 0:2] = stage_u8[10:18, 0:2]
        ref_u8[64:72, 2:4] = 0
    else:
        ref_u8[64:72, 0:2] = stage_u8[10:18, 0:2]
        ref_u8[64:72, 2:4] = stage_u8[40:48, 0:2]

    assert np.array_equal(got_u8.reshape(-1, 4, 256), ref_u8)
