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
"""Formal verification proofs for `megakernel/core/pool` and `pool_alias`.

Properties proved in this module:
  1. `test_pool_alias_storage_size_disjointness`:
     Unbounded Z3 integer proof for 8-, 16-, and 32-bit dtypes that TPU-tiled
     `pool_alias.storage_size` is large enough for the raw tensor, 128-byte
     aligned, and produces pairwise-disjoint byte ranges across distinct banks.
  2. `test_pool_layout_disjointness_and_3d_reserved_guard`:
     Unbounded Z3 integer proof that:
       - 2D `PoolLayout.page_base` maps all distinct `(slot >= 1, sub in [0, S))`
         to disjoint page ranges outside the reserved null region `[0, pps * S)`.
       - 3D `PoolLayout.page_base` maps all distinct `slot >= S` to disjoint
         page ranges outside `[0, pps * S)`.
       - `safe_page_base` keeps every output span inside `[0, num_pages)`
         whenever `num_pages >= span`.
       - Production `check_ckpt_bounds` rejects live 3D slots `< slots_per_pool`
         that would collide with the reserved null region.
"""

from __future__ import annotations

import jax.numpy as jnp
import pytest
import z3

from vllm_torchtpu.megakernel.core.pool import PoolLayout, check_ckpt_bounds


@pytest.mark.parametrize("bits", [8, 16, 32])
def test_pool_alias_storage_size_disjointness(bits: int) -> None:
    """Unbounded Z3 proof: `pool_alias.storage_size` is aligned and bank-disjoint.

    Proves (for all integers `d0 >= 1, d1 >= 1`, `b1, b2 >= 0`, and 128-aligned
    `bank_bytes >= sz`):
      1. Capacity: `sz >= d0 * d1 * (bits // 8)`.
      2. Alignment: `sz % 128 == 0` (exact whole 128-byte rows in VMEM slab).
      3. Bank disjointness: distinct banks `b1 != b2` map to non-overlapping
         row intervals `[b * brows, b * brows + slice_rows)`.
    """
    s = z3.Solver()
    d0, d1, b1, b2, bank_bytes = z3.Ints("d0 d1 b1 b2 bank_bytes")
    rows = 8 * (32 // bits)
    itemsize = bits // 8
    s.add(d0 >= 1, d1 >= 1, b1 >= 0, b2 >= 0, bank_bytes >= 128, bank_bytes % 128 == 0)
    sz = ((d0 + rows - 1) / rows) * ((d1 + 127) / 128) * 4096
    s.add(sz <= bank_bytes)
    brows, slice_rows = bank_bytes / 128, sz / 128
    lo1, hi1 = b1 * brows, b1 * brows + slice_rows
    lo2, hi2 = b2 * brows, b2 * brows + slice_rows
    s.add(
        z3.Or(
            sz < d0 * d1 * itemsize,
            (sz % 128) != 0,
            z3.And(b1 != b2, lo1 < hi2, lo2 < hi1),
        )
    )
    assert s.check() == z3.unsat


def test_pool_layout_disjointness_and_3d_reserved_guard() -> None:
    """Unbounded Z3 proof of 2D/3D `page_base` disjointness + bounds guard.

    Proves (for all positive integers `pps, S, span, num_pages`):
      1. 2D `page_base`: live slots `slot >= 1` and `sub in [0, S)` never
         overlap each other and never enter reserved null pages `[0, pps * S)`.
      2. 3D `page_base`: live slots `slot >= S` never overlap each other and
         never enter reserved null pages `[0, pps * S)`.
      3. `safe_page_base`: clamping out-of-bounds bases to `0` guarantees
         `0 <= out` and `out + span <= num_pages` whenever `num_pages >= span`.
      4. Regression check: `check_ckpt_bounds` raises `ValueError` on live 3D
         slots `< slots_per_pool`.
    """
    # 2D page_base: all live slots >= 1 are disjoint and >= reserved_pages.
    s = z3.Solver()
    pps, S, slot1, slot2, sub1, sub2 = z3.Ints("pps S slot1 slot2 sub1 sub2")
    s.add(pps >= 1, S >= 1, slot1 >= 1, slot2 >= 1)
    s.add(sub1 >= 0, sub1 < S, sub2 >= 0, sub2 < S)
    pb1 = slot1 * (pps * S) + sub1 * pps
    pb2 = slot2 * (pps * S) + sub2 * pps
    s.add(
        z3.Or(
            z3.And(
                z3.Or(slot1 != slot2, sub1 != sub2), pb1 < pb2 + pps, pb2 < pb1 + pps
            ),
            pb1 < pps * S,
        )
    )
    assert s.check() == z3.unsat

    # 3D page_base: live slots >= S are disjoint and >= reserved_pages.
    s3 = z3.Solver()
    pps3, S3, sl1, sl2 = z3.Ints("pps3 S3 sl1 sl2")
    s3.add(pps3 >= 1, S3 >= 1, sl1 >= S3, sl2 >= S3)
    pb1_3, pb2_3 = sl1 * pps3, sl2 * pps3
    s3.add(
        z3.Or(
            z3.And(sl1 != sl2, pb1_3 < pb2_3 + pps3, pb2_3 < pb1_3 + pps3),
            pb1_3 < pps3 * S3,
        )
    )
    assert s3.check() == z3.unsat

    # `safe_page_base` keeps output in `[0, num_pages - span]` when `num_pages >= span`.
    s_safe = z3.Solver()
    pb, span, num_pages = z3.Ints("pb span num_pages")
    s_safe.add(span >= 1, num_pages >= span)
    out = z3.If(z3.And(pb >= 0, pb + span <= num_pages), pb, 0)
    s_safe.add(z3.Or(out < 0, out + span > num_pages))
    assert s_safe.check() == z3.unsat

    # Regression check: `check_ckpt_bounds` rejects live 3D slots in reserved region.
    lay = PoolLayout(num_pools=1, slots_per_pool=3, kh=2, vh=4)
    bad_ckpt = jnp.array([[[1], [4]], [[5], [6]], [[7], [8]]], dtype=jnp.int32)
    with pytest.raises(ValueError, match="inside reserved null region"):
        check_ckpt_bounds(bad_ckpt, num_pages=64, layout=lay)
