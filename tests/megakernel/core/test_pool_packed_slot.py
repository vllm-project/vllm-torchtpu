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
"""Split pool I/O on a GDN slot sized to its state.

TorchTPU's vLLM packs a GDN checkpoint slot from the start: the recurrent
state, then the conv window (`vllm_torchtpu.gdn_pool_layout`), in a block just
large enough for both. `PoolLayout.with_packed_slots` lays a slot out the same
way, so 4 value heads per rank (Qwen3.6-35B-A3B at R=8) give 2 recurrent pages
and the conv window on page 2 (2 + 1), against 4 + 1 for 8 heads
(Qwen3.5-397B). These run the gather and scatter kernels in interpret mode on
that geometry against the reference packer, and lowered on TPU.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import pytest

from tests.megakernel.core import test_pool_gather as tg
from tests.megakernel.core import test_pool_scatter as ts
from vllm_torchtpu.gdn_pool_layout import derive_pooled_gdn_state_layout
from vllm_torchtpu.megakernel.core import pool
from vllm_torchtpu.megakernel.core.decls import KVCacheDecl, RecurrentCacheDecl
from vllm_torchtpu.megakernel.core.errors import MegakernelConfigError
from vllm_torchtpu.megakernel.core.ops import BF16, F32
from vllm_torchtpu.megakernel.core.pool import with_cache


@pytest.fixture(autouse=True)
def _use_cpu_default_device(request: pytest.FixtureRequest):
    # The TPU test picks its own device, and skips when the TPU backend is
    # unavailable; `jax.devices("cpu")` would raise there instead.
    if request.node.get_closest_marker("tpu_test") is not None:
        yield
        return
    with jax.default_device(jax.devices("cpu")[0]):
        yield


def _derived(
    R: int, kh_per_rank: int, vh_per_rank: int, slots: int = 3, conv: Any = BF16
) -> pool.PoolLayout:
    rec = RecurrentCacheDecl(kh=kh_per_rank * R, vh=vh_per_rank * R)
    decls = ([rec] * slots + [KVCacheDecl(hd=256)]) * 2
    return pool.derive_pool_layout(decls, R=R, conv_dtype=conv)


def _packed(R: int, slots: int = 3, conv: Any = BF16) -> pool.PoolLayout:
    """2 key and 4 value heads per rank, packed: 2 + 1 pages per slot."""
    lay = _derived(R, 2, 4, slots, conv).with_packed_slots(R)
    assert (lay.rec_pages_per_slot, lay.conv_page, lay.pages_per_slot) == (2, 2, 3)
    return lay


@pytest.mark.parametrize(
    "vh_per_rank,rec_pages", [(1, 1), (2, 1), (3, 2), (4, 2), (6, 3), (8, 4)]
)
def test_with_packed_slots_shrinks_the_slot(vh_per_rank: int, rec_pages: int):
    """The state region becomes the pages the state fills (two 128 x 128 bf16
    value heads a page), followed by the conv page."""
    R = 8
    derived = _derived(R, 1, vh_per_rank)
    assert (derived.rec_pages_per_slot, derived.conv_pages_per_slot) == (4, 1)
    lay = derived.with_packed_slots(R)
    assert lay.rec_pages_per_slot == lay.conv_page == lay.state_pages(R) == rec_pages
    assert lay.pages_per_slot == rec_pages + 1
    assert lay == replace(derived, rec_pages_per_slot=rec_pages)
    assert lay.with_packed_slots(R) == lay
    assert lay.state_fills_whole_pages(R) == (vh_per_rank % 2 == 0)
    lay.validate(ts._exec(R=R, B=8, T=1))
    kv_only = pool.derive_pool_layout([KVCacheDecl(hd=256)] * 2)
    assert kv_only.with_packed_slots(R) == kv_only
    assert kv_only.state_fills_whole_pages(R)


@pytest.mark.parametrize("R,vh", [(0, 8), (8, 4), (8, 12), (3, 8)])
def test_packed_slot_needs_whole_value_heads_per_rank(R: int, vh: int):
    """`vh=4` at `R=8` would truncate to 0 heads per rank: raise instead."""
    lay = replace(_derived(1, 1, 8), kh=1, vh=vh)
    for fn in (lay.state_pages, lay.state_fills_whole_pages, lay.with_packed_slots):
        with pytest.raises(MegakernelConfigError, match="vh % R == 0"):
            fn(R)


@pytest.mark.parametrize("conv", [BF16, F32])
@pytest.mark.parametrize("vh_per_rank", range(1, 9))
def test_packed_slot_matches_the_framework_slot(vh_per_rank: int, conv: Any):
    """The conv page starts at the framework's `ssm_tokens`, and its block
    covers the packed slot, whenever the state fills whole pages."""
    R = 8
    lay = _derived(R, 1, vh_per_rank, conv=conv).with_packed_slots(R)
    token_bytes = lay.page_bytes // lay.page_size
    fw = derive_pooled_gdn_state_layout(
        ssm_bytes=vh_per_rank * lay.KD * lay.VD * 2,
        conv_bytes=lay.conv_bytes(R),
        token_bytes=token_bytes,
    )
    assert fw.ssm_bytes == 4 * lay.ssm_u32_rows(R) * lay.VD
    fills = lay.state_fills_whole_pages(R)
    assert fills == (fw.ssm_tokens % lay.page_size == 0)
    if fills:
        assert lay.conv_page * lay.page_size == fw.ssm_tokens
        assert -(-fw.required_tokens // lay.page_size) == lay.pages_per_slot


def test_validate_accepts_state_sized_slots():
    ex = ts._exec(R=1, B=2, T=1)
    _packed(1).validate(ex)
    ts._layout(3).validate(ex)  # 4 + 1
    for rec in (1, 2, 3, 4):
        replace(_packed(1), kh=1, vh=1, rec_pages_per_slot=rec).validate(ex)
    for rec, conv in ((2, 0), (2, 2), (2, 3), (5, 1), (0, 1)):
        bad = replace(_packed(1), rec_pages_per_slot=rec, conv_pages_per_slot=conv)
        with pytest.raises(MegakernelConfigError, match="recurrent pages, then 1 conv"):
            bad.validate(ex)
    with pytest.raises(MegakernelConfigError, match="per-rank recurrent state"):
        replace(_packed(1), kh=4, vh=8).validate(ex)  # 8 heads need 4 pages


@pytest.mark.parametrize("conv", [BF16, F32])
@pytest.mark.parametrize("T", [1, 2])
@pytest.mark.parametrize("ckpt_ndim", [3, 2])
def test_gather_reads_the_packed_slot(ckpt_ndim: int, T: int, conv: Any):
    tg._check_gather(
        _packed(2, conv=conv), tg._exec(R=2, B=2 * T, T=T), ckpt_ndim, 71 + T
    )


@pytest.mark.parametrize("conv", [BF16, F32])
@pytest.mark.parametrize("T", [1, 2])
@pytest.mark.parametrize("ckpt_ndim", [3, 2])
def test_scatter_writes_the_packed_slot(ckpt_ndim: int, T: int, conv: Any):
    lay = _packed(1, conv=conv)
    ts._check_scatter(lay, ts._exec(R=1, B=2 * T, T=T), ckpt_ndim, 81 + T)


def test_scatter_cold_start_on_the_packed_slot():
    ts._check_scatter(_packed(1), ts._exec(R=1, B=2, T=1), 3, 91, cold_start=True)


def _tpu_device() -> Any:
    try:
        tpu_devs = jax.devices("tpu")
    except RuntimeError:
        tpu_devs = []
    if not tpu_devs:
        pytest.skip("Requires TPU device for Mosaic lowering")
    return tpu_devs[0]


@pytest.mark.tpu_test
@pytest.mark.parametrize("pool_gather", [False, True])
@pytest.mark.parametrize("conv", [BF16, F32])
@pytest.mark.parametrize("T", [1, 2])
def test_gather_and_scatter_on_the_packed_slot_on_tpu(
    T: int, conv: Any, pool_gather: bool
):
    """On TPU (`interpret=False`), the lowered gather and scatter kernels read
    and write the 2 + 1 slot exactly as the reference packer lays it out. With
    `pool_gather=True` the scatter writes bf16 conv with the partial slot copy
    (recurrent pages and live conv rows only)."""
    if pool_gather and conv is F32:
        pytest.skip("the partial slot copy stores bf16 conv")
    dev = _tpu_device()
    lay = _packed(1, conv=conv)
    ex = with_cache(
        replace(ts._exec(R=1, B=2 * T, T=T), interpret=False), pool_gather=pool_gather
    )
    with jax.default_device(dev):
        for ckpt_ndim in (3, 2):
            if not pool_gather:
                ex_g = replace(tg._exec(R=1, B=2 * T, T=T), interpret=False)
                tg._check_gather(lay, ex_g, ckpt_ndim, 171 + T)
            ts._check_scatter(lay, ex, ckpt_ndim, 181 + T)
