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
"""History KV blocks (history_kv_pages) and lean per-page work in PCP RPA.

PCP4 over four TPU devices with an FP8 SEQ_ALONG_LANE cache (128-token pages
and interleave): requests with cached prefixes whose full virtual pages are
and are not multiples of the block (the tile's last history group covers
fewer pages), mid-page history (the current pass's boundary page), a cold
request and an attention sink. Every variant must match today's kernel
closely and exact attention as closely as today's kernel, and write the same
KV cache.
"""

import functools

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.experimental.batched_rpa.configs import KVLayout
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.kernel import (
    history_auto_kv_pages,
    history_kernel_name,
    select_history_kv_block,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.pcp_layout import (
    build_pcp_rank_major_token_order,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.schedule import (
    build_pcp_streaming_schedule_inputs_from_metadata_jax,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.wrapper import (
    PCP_AXIS_NAME,
    sharded_pcp_ragged_paged_attention,
)

PCP = 4
PAGE = 128
VBLOCK = PAGE * PCP
HQ, HKV, D = 32, 2, 256
SM = D**-0.5
MIB = 1024 * 1024


def _fp8(x):
    return np.asarray(x, np.float32).astype(ml_dtypes.float8_e4m3fn)


def _case(histories, news, sink_logit=None, seed=11):
    rng = np.random.default_rng(seed)
    reqs = len(histories)
    totals = [h + n for h, n in zip(histories, news)]
    vb = -(-max(totals) // VBLOCK) + 1
    planes = 2 * HKV
    sk = np.full(D, np.sqrt(2.0), np.float32)
    sq = np.full(D, np.sqrt(2.0), np.float32)
    out = rng.choice(D, 4, replace=False)
    sk[out], sq[out] = 6.0, 2.0
    u = rng.standard_normal(D).astype(np.float32)
    u /= np.linalg.norm(u)
    # Token pos of request r lives on rank (pos // PAGE) % PCP, local page
    # r * vb + pos // VBLOCK, lane pos % PAGE. Pages past the history hold
    # random values (stale cache contents).
    hist_kv = []
    cache = rng.standard_normal((PCP, reqs * vb, planes, D, PAGE)).astype(np.float32)
    for r, h in enumerate(histories):
        kv = rng.standard_normal((planes, h, D)).astype(np.float32)
        kv[0::2] *= sk
        if sink_logit is not None and h > 0:
            kv[0::2, 0] = u * (sink_logit / SM / 3.0)
        kv = _fp8(kv).astype(np.float32)
        hist_kv.append(kv)
        for pos0 in range(0, h, PAGE):
            n = min(PAGE, h - pos0)
            rank = (pos0 // PAGE) % PCP
            page = r * vb + pos0 // VBLOCK
            cache[rank, page, :, :, :n] = kv[:, pos0 : pos0 + n].transpose(0, 2, 1)
    cache = _fp8(cache.reshape(PCP * reqs * vb, planes, D // 4, 4, PAGE))
    n_tok = sum(news)
    q = (rng.standard_normal((n_tok, HQ, D)) * sq + 3.0 * u).astype(jnp.bfloat16)
    k = (rng.standard_normal((n_tok, HKV, D)) * sk).astype(jnp.bfloat16)
    v = rng.standard_normal((n_tok, HKV, D)).astype(jnp.bfloat16)
    cu = np.concatenate(([0], np.cumsum(news))).astype(np.int32)
    padded = -(-n_tok // (PCP * 256)) * PCP * 256 * 2
    order, _ = build_pcp_rank_major_token_order(
        np.asarray(news), PCP, PAGE, padded, token_owner_start_offsets_per_req=cu[:-1]
    )
    table = (np.arange(reqs)[:, None] * vb + np.arange(vb)).astype(np.int32)
    return dict(
        cache=cache, q=q, k=k, v=v, cu=cu, order=order, table=table,
        kv_lens=np.asarray(totals, np.int32), hist_kv=hist_kv,
        histories=histories, news=news,
    )  # fmt: skip


def _pack(x, order):
    out = np.zeros((len(order),) + x.shape[1:], x.dtype)
    out[order >= 0] = x[order[order >= 0]]
    return out


def _run(c, mesh, **variant):
    fn = jax.jit(
        functools.partial(
            sharded_pcp_ragged_paged_attention,
            mesh,
            attention_sink=None,
            sm_scale=SM,
            k_scale=1.0,
            v_scale=1.0,
            cp_kv_cache_interleave_size=PAGE,
            q_block_size=256,
            kv_layout=KVLayout.SEQ_ALONG_LANE,
            **variant,
        )  # fmt: skip
    )
    shard = NamedSharding(mesh, P(PCP_AXIS_NAME))
    dist = np.array([0, 0, len(c["news"])], np.int32)
    out, cache = fn(
        jax.device_put(_pack(c["q"], c["order"]), shard),
        jax.device_put(_pack(c["k"], c["order"]), shard),
        jax.device_put(_pack(c["v"], c["order"]), shard),
        jax.device_put(c["cache"], shard), jnp.asarray(c["kv_lens"]),
        jnp.asarray(c["table"].ravel()), jnp.asarray(c["cu"]), jnp.asarray(dist),
    )  # fmt: skip
    return np.asarray(out.astype(jnp.float32)), np.asarray(cache)


def _reference(c):
    """Exact causal attention of every new token (float64), in packed order."""
    q = np.asarray(c["q"], np.float64)
    k_new = _fp8(np.asarray(c["k"], np.float32)).astype(np.float64)
    v_new = _fp8(np.asarray(c["v"], np.float32)).astype(np.float64)
    ref_rm = np.zeros(q.shape, np.float64)
    grp = HQ // HKV
    for r, (h, n) in enumerate(zip(c["histories"], c["news"])):
        rows = slice(c["cu"][r], c["cu"][r + 1])
        for kvh in range(HKV):
            K = np.concatenate([c["hist_kv"][r][2 * kvh], k_new[rows, kvh]])
            V = np.concatenate([c["hist_kv"][r][2 * kvh + 1], v_new[rows, kvh]])
            qh = q[rows, kvh * grp : (kvh + 1) * grp]  # [n, grp, D]
            s = np.einsum("ngd,td->ngt", qh, K) * SM
            pos = h + np.arange(n)
            s = np.where(
                np.arange(h + n)[None, None, :] <= pos[:, None, None], s, -np.inf
            )
            w = np.exp(s - s.max(axis=-1, keepdims=True))
            w /= w.sum(axis=-1, keepdims=True)
            ref_rm[rows, kvh * grp : (kvh + 1) * grp] = np.einsum("ngt,td->ngd", w, V)
    return _pack(ref_rm, c["order"]), c["order"] >= 0


def _rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _record_pallas_names(monkeypatch):
    """The `name` of every pallas_call traced from here on."""
    names = []
    pallas_call = pl.pallas_call

    def recording_pallas_call(*args, **kwargs):
        names.append(kwargs.get("name", ""))
        return pallas_call(*args, **kwargs)

    monkeypatch.setattr(pl, "pallas_call", recording_pallas_call)
    return names


@pytest.fixture
def mesh():
    if jax.default_backend() != "tpu" or len(jax.local_devices()) < PCP:
        pytest.skip("PCP streaming RPA needs four TPU devices")
    return Mesh(np.asarray(jax.local_devices()[:PCP]), (PCP_AXIS_NAME,))


@pytest.mark.multichip
@pytest.mark.parametrize(
    "variant",
    [
        pytest.param(dict(lean=True), id="lean"),
        pytest.param(dict(history_kv_pages=2), id="kv2"),
        pytest.param(dict(history_kv_pages=3), id="kv3"),
        pytest.param(dict(history_kv_pages=4, history_q_compute_size=64), id="kv4_q64"),
        pytest.param(
            dict(history_kv_pages=4, history_q_compute_size=64, history_q_unroll=2),
            id="kv4_q64_unroll2",
        ),
        pytest.param(dict(history_kv_pages=4, lean=True), id="kv4_lean"),
        pytest.param(dict(history_kv_pages="auto", lean=True), id="auto_lean"),
    ],
)
@pytest.mark.parametrize(
    ("histories", "news", "sink"),
    [
        # 4096 = 8 full virtual pages, 2560 = 5: blocks of 2/3/4 leave tails.
        pytest.param((4096, 2560), (1024, 1024), None, id="prefix"),
        pytest.param((0, 1500), (1024, 512), None, id="cold_and_mid_page"),
        pytest.param((6144, 1700), (512, 1024), 12.0, id="sink_and_mid_page"),
    ],
)
def test_history_variants_match_today(
    mesh, release_jax_backend, monkeypatch, histories, news, sink, variant
):
    c = _case(histories, news, sink_logit=sink)
    base_out, base_cache = _run(c, mesh)
    names = _record_pallas_names(monkeypatch)
    out, cache = _run(c, mesh, **variant)
    # The variant's own history kernel ran: its name carries the block's KV
    # pages and lean ("auto" takes two pages at this cache and Q tile).
    pages = variant.get("history_kv_pages", 1)
    if pages == "auto":
        pages = history_auto_kv_pages(
            KVLayout.SEQ_ALONG_LANE, PAGE, pltpu.get_tpu_info().chip_version
        )
    assert history_kernel_name(pages, variant.get("lean", False)) in names, names
    np.testing.assert_array_equal(cache.view(np.uint8), base_cache.view(np.uint8))
    ref, valid = _reference(c)
    base_err = _rel_l2(base_out[valid], ref[valid])
    err = _rel_l2(out[valid], ref[valid])
    vs_base = _rel_l2(out[valid], base_out[valid])
    max_abs = float(np.max(np.abs(out[valid] - base_out[valid])))
    print(
        f"rel_l2 vs exact: variant {err:.6f} today {base_err:.6f}; "
        f"vs today rel_l2 {vs_base:.2e} max_abs {max_abs:.2e}"
    )
    assert np.all(np.isfinite(out[valid]))
    assert base_err < 0.02, base_err
    assert err < base_err * 1.05 + 1e-4, (err, base_err)
    assert vs_base < 5e-3, vs_base
    if variant == {"lean": True}:
        # Lean drops only work that does not change results: with one page per
        # update the outputs are the one-page kernel's, bit for bit.
        np.testing.assert_array_equal(out[valid], base_out[valid])


def test_schedule_counts_history_groups_per_block():
    news, histories = (512, 512), (4096, 2560)
    kv_lens = np.asarray([h + n for h, n in zip(histories, news)], np.int32)
    cu = np.concatenate(([0], np.cumsum(news))).astype(np.int32)
    table = np.arange(2 * 16, dtype=np.int32)
    counts = {}
    for pages in (1, 2, 3, 4):
        out = build_pcp_streaming_schedule_inputs_from_metadata_jax(
            kv_lens=kv_lens, page_indices=table, cu_q_lens=cu,
            distribution=np.asarray([0, 0, 2], np.int32),
            global_bucket_tokens=2048, local_kv_cache_num_blocks=64,
            page_size=PAGE, pcp_size=PCP, interleave_size=PAGE,
            q_block_size=256, history_pages_per_group=pages,
        )  # fmt: skip
        counts[pages] = int(out[7][1])
    # Per tile: request 0 has 8 full virtual pages, request 1 has 5; one
    # 256-row tile per request and rank.
    assert counts == {1: 13, 2: 4 + 3, 3: 3 + 2, 4: 2 + 2}


@pytest.mark.parametrize(
    ("geom", "vmem_mib", "requested", "q_rows", "expected"),
    [
        # PCP16xTP2 rank: 2 KV heads x 16 Q heads, Q tile 512. On v7 (64 MiB)
        # two pages fit as one 512-row step, three pages do not (compile
        # reports), and "auto" keeps two; with 128 MiB, where four pages fit
        # as one step, "auto" still takes two.
        pytest.param((2, 16, 512), 64, 1, None, (1, 512, 1), id="v7_one_page"),
        pytest.param((2, 16, 512), 64, 1, 256, (1, 256, 2), id="v7_one_page_q256"),
        pytest.param((2, 16, 512), 64, 2, None, (2, 512, 1), id="v7_two_pages"),
        pytest.param((2, 16, 512), 64, 3, None, (3, 256, 1), id="v7_three_pages"),
        pytest.param((2, 16, 512), 64, 4, None, (4, 256, 1), id="v7_four_pages"),
        pytest.param((2, 16, 512), 64, 4, 128, (4, 128, 2), id="v7_four_pages_q128"),
        pytest.param((2, 16, 512), 64, 8, None, (8, 128, 1), id="v7_eight_pages"),
        pytest.param((2, 16, 512), 64, "auto", None, (2, 512, 1), id="v7_auto"),
        pytest.param((2, 16, 512), 128, 4, None, (4, 512, 1), id="vmem128_four_pages"),
        pytest.param((2, 16, 512), 128, "auto", None, (2, 512, 1), id="vmem128_auto"),
        pytest.param((2, 16, 512), 128, 8, None, (8, 512, 1), id="vmem128_eight_pages"),
        # PP4xPCP8 stage: 4 KV heads x 16 Q heads, Q tile 256.
        pytest.param((4, 16, 256), 64, 3, None, (3, 128, 1), id="v7_stage_three"),
        pytest.param((4, 16, 256), 64, 4, None, (4, 128, 1), id="v7_stage_four"),
        pytest.param((4, 16, 256), 64, 8, None, (8, 64, 1), id="v7_stage_eight"),
        pytest.param((4, 16, 256), 64, "auto", None, (2, 256, 1), id="v7_stage_auto"),
        pytest.param(
            (4, 16, 256), 128, "auto", None, (2, 256, 1), id="vmem128_stage_auto"
        ),
        # Smaller Q tiles and fewer KV heads per rank: a TP1 stage at a 128-row
        # tile, a PCP16xTP2 rank at a 256-row tile and a PCP16xTP4 rank (one KV
        # head) at a 512-row tile.
        pytest.param((4, 16, 128), 64, "auto", None, (2, 128, 1), id="v7_stage_q128"),
        pytest.param((2, 16, 256), 64, "auto", None, (2, 256, 1), id="v7_q256"),
        pytest.param((1, 16, 512), 64, "auto", None, (2, 512, 1), id="v7_one_kv_head"),
    ],
)
def test_select_history_kv_block_fits_vmem(geom, vmem_mib, requested, q_rows, expected):
    kv_heads, q_per_kv, q_block = geom
    picked = select_history_kv_block(
        kv_pages=requested,
        q_compute_size=q_rows,
        q_unroll=None,
        q_block_size=q_block,
        kv_heads=kv_heads,
        q_per_kv=q_per_kv,
        head_dim=D,
        page_size=PAGE,
        kv_page_bytes=2 * kv_heads * D * PAGE,
        q_itemsize=2,
        vmem_capacity_bytes=vmem_mib * MIB,
    )
    assert tuple(picked) == expected


@pytest.mark.parametrize(
    ("q_rows", "q_unroll", "auto_kv_pages", "expected"),
    [
        # Under "auto", Q rows or an unroll that are set are kept: two pages
        # at them where they fit.
        pytest.param(128, None, 2, (2, 128, 4), id="rows"),
        pytest.param(None, 2, 2, (2, 256, 2), id="unroll"),
        # Outside the measured range "auto" takes one page, with the rows.
        pytest.param(None, None, 1, (1, 512, 1), id="one_page"),
        pytest.param(128, None, 1, (1, 128, 4), id="one_page_rows"),
    ],
)
def test_auto_keeps_set_q_steps(q_rows, q_unroll, auto_kv_pages, expected):
    picked = select_history_kv_block(
        kv_pages="auto",
        q_compute_size=q_rows,
        q_unroll=q_unroll,
        q_block_size=512,
        kv_heads=2,
        q_per_kv=16,
        head_dim=D,
        page_size=PAGE,
        kv_page_bytes=2 * 2 * D * PAGE,
        q_itemsize=2,
        vmem_capacity_bytes=64 * MIB,
        auto_kv_pages=auto_kv_pages,
    )
    assert tuple(picked) == expected


@pytest.mark.parametrize(
    ("layout", "page_size", "chip", "pages"),
    [
        (KVLayout.SEQ_ALONG_LANE, 128, pltpu.ChipVersion.TPU_7X, 2),
        (KVLayout.SEQ_ALONG_LANE, 256, pltpu.ChipVersion.TPU_7X, 1),
        (KVLayout.HEAD_ALONG_SUBLANE, 128, pltpu.ChipVersion.TPU_7X, 1),
        (KVLayout.SEQ_ALONG_LANE, 128, pltpu.ChipVersion.TPU_V6E, 1),
        (KVLayout.SEQ_ALONG_LANE, 128, pltpu.ChipVersion.TPU_V5P, 1),
    ],
)
def test_auto_takes_two_pages_only_in_the_measured_range(
    layout, page_size, chip, pages
):
    assert history_auto_kv_pages(layout, page_size, chip) == pages


def test_history_kernel_name_carries_pages_and_lean():
    base = "pcp_streaming_attention_history_output_page_groups_multi_head"
    assert history_kernel_name(1, False) == base
    assert history_kernel_name(1, True) == base + "_lean"
    assert history_kernel_name(2, True) == base + "_kv2_lean"
