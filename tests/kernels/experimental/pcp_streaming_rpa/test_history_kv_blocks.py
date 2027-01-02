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
import vllm.logger as vllm_logger
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import (
    AbstractDevice,
    AbstractMesh,
    AxisType,
    Mesh,
    NamedSharding,
    use_abstract_mesh,
)
from jax.sharding import PartitionSpec as P

from tests.log_capture import captured_records
from vllm_torchtpu.kernels.experimental.batched_rpa.configs import KVLayout
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa import (
    kernel as pcp_kernel,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.kernel import (
    DENSE_STATE_ROWS,
    _pack_rows_to_lanes,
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
        pytest.param(
            dict(history_kv_pages=4, lean=True, dense_state=True), id="kv4_lean_dense"
        ),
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
    assert (
        history_kernel_name(
            pages, variant.get("lean", False), variant.get("dense_state", False)
        )
        in names
    ), names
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


@pytest.mark.multichip
@pytest.mark.parametrize(
    ("histories", "news"),
    [
        pytest.param((4096, 2560), (1024, 1024), id="prefix"),
        pytest.param((6144, 1700), (512, 1024), id="mid_page"),
    ],
)
@pytest.mark.parametrize("pages", [1, 2, "auto"])
def test_dense_state_is_bit_identical(
    mesh, release_jax_backend, monkeypatch, histories, news, pages
):
    # The lane-dense running sum changes only where l lives: outputs and the
    # written cache are the padded state's, bit for bit.
    c = _case(histories, news)
    base_out, base_cache = _run(c, mesh, history_kv_pages=pages, lean=True)
    names = _record_pallas_names(monkeypatch)
    out, cache = _run(c, mesh, history_kv_pages=pages, lean=True, dense_state=True)
    assert any(name.endswith("_lean_dl") for name in names), names
    np.testing.assert_array_equal(cache.view(np.uint8), base_cache.view(np.uint8))
    np.testing.assert_array_equal(out, base_out)


@pytest.mark.multichip
@pytest.mark.parametrize(
    ("histories", "news"),
    [
        # 512 / 1024 cached tokens: 1 / 2 full virtual pages, so each
        # request's only history block is a tail of at most half of 4 pages.
        pytest.param((512, 1024), (1024, 1024), id="one_and_two_pages"),
        # 1500: 2 full pages, the rest in the current pass's boundary page.
        pytest.param((1500, 0), (1024, 1024), id="two_pages_mid_page"),
    ],
)
def test_dense_four_page_tails_of_half_a_block_match_two_page_blocks(
    mesh, release_jax_backend, monkeypatch, histories, news
):
    # A history of at most half a 4-page block is one tail block. Its half
    # update (whose mask selects every slot when both pages are valid) is the
    # 2-page kernel's block update, in the same order, so the outputs are its
    # bits.
    c = _case(histories, news)
    base_out, base_cache = _run(c, mesh, history_kv_pages=2, lean=True)
    names = _record_pallas_names(monkeypatch)
    out, cache = _run(c, mesh, history_kv_pages=4, lean=True, dense_state=True)
    assert history_kernel_name(4, True, True) in names, names
    np.testing.assert_array_equal(cache.view(np.uint8), base_cache.view(np.uint8))
    np.testing.assert_array_equal(out, base_out)


_TPU_7X_INFO = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)


def _history_updates(monkeypatch, through_adapter=False, **variant):
    """Trace the PCP4 wrapper on CPU for a TPU7x mesh with an FP8
    SEQ_ALONG_LANE cache; with through_adapter, through the vLLM adapter's
    entry (vllm_adapter.make_pcp_streaming_rpa_kernel, whose op
    layers/adapter/attention.py registers) instead.

    Returns the names of the Pallas kernels it builds and the update paths
    the history kernel's body traces: (kv_tokens, masked) of each history
    _consume_scheduled_kv_page_multi_head call, kv_tokens None for the whole
    block and masked when it passes kv_valid_tokens.
    """
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: _TPU_7X_INFO)
    updates = set()
    consume = pcp_kernel._consume_scheduled_kv_page_multi_head

    def recording_consume(*args, **kwargs):
        if not kwargs.get("causal"):
            updates.add(
                (kwargs.get("kv_tokens"), kwargs.get("kv_valid_tokens") is not None)
            )
        return consume(*args, **kwargs)

    monkeypatch.setattr(
        pcp_kernel, "_consume_scheduled_kv_page_multi_head", recording_consume
    )
    names = _record_pallas_names(monkeypatch)
    tokens, pages, reqs = PCP * 1024, PCP * 16, 2
    shapes = [
        jax.ShapeDtypeStruct(shape, dtype)
        for shape, dtype in (
            ((tokens, HQ, D), jnp.bfloat16),
            ((tokens, HKV, D), jnp.bfloat16),
            ((tokens, HKV, D), jnp.bfloat16),
            ((pages, 2 * HKV, D // 4, 4, PAGE), jnp.float8_e4m3fn),
            ((reqs,), jnp.int32),
            ((reqs * 8,), jnp.int32),
            ((reqs + 1,), jnp.int32),
            ((3,), jnp.int32),
        )
    ]
    mesh = AbstractMesh(
        (PCP,),
        (PCP_AXIS_NAME,),
        (AxisType.Auto,),
        abstract_device=AbstractDevice("TPU7x", 1, "tpu"),
    )
    if through_adapter:
        # Imported here: the adapter module imports torch and torch_tpu.
        from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa import (
            vllm_adapter,
        )

        entry = vllm_adapter.make_pcp_streaming_rpa_kernel(
            q_scale=None, k_scale=1.0, v_scale=1.0, mesh=mesh, sliding_window=None,
            sm_scale=SM, skip_kv_update=False, cp_kv_cache_interleave_size=PAGE,
            q_block_size=256, kv_layout=KVLayout.SEQ_ALONG_LANE, **variant,
        )  # fmt: skip

        def fn(q, k, v, kv_cache, *metadata):
            # The entry takes the KV cache first, as the op passes it.
            return entry(kv_cache, q, k, v, *metadata)

    else:
        fn = functools.partial(
            sharded_pcp_ragged_paged_attention, mesh, attention_sink=None,
            sm_scale=SM, k_scale=1.0, v_scale=1.0, cp_kv_cache_interleave_size=PAGE,
            q_block_size=256, kv_layout=KVLayout.SEQ_ALONG_LANE, **variant,
        )  # fmt: skip
    with use_abstract_mesh(mesh):
        jax.make_jaxpr(fn)(*shapes)
    return names, updates


_HALF = 2 * PAGE


@pytest.mark.parametrize(
    ("variant", "pages", "expected"),
    [
        # Full blocks run unmasked; a tail block runs masked half-block
        # updates.
        pytest.param(
            dict(history_kv_pages=4, lean=True, dense_state=True), 4,
            {(None, False), (_HALF, True)}, id="kv4_dense",
        ),
        # Without the dense sum, or at 2 pages, a tail block is one masked
        # update of the whole block.
        pytest.param(
            dict(history_kv_pages=4, lean=True), 4, {(None, False), (None, True)},
            id="kv4_padded",
        ),
        pytest.param(
            dict(history_kv_pages=2, lean=True, dense_state=True), 2,
            {(None, False), (None, True)}, id="kv2_dense",
        ),
    ],
)  # fmt: skip
def test_history_tail_blocks_take_half_block_updates(
    monkeypatch, variant, pages, expected
):
    names, updates = _history_updates(monkeypatch, **variant)
    assert (
        history_kernel_name(pages, True, variant.get("dense_state", False)) in names
    ), names
    assert updates == expected


@pytest.mark.parametrize("dense_state", [None, False, True])
def test_adapter_entry_runs_the_dense_state_history_kernel(monkeypatch, dense_state):
    # The serving path enters through vllm_adapter.make_pcp_streaming_rpa_kernel
    # (TPU_PCP_ATTN_DENSE_STATE=1 makes attention.py pass dense_state=True).
    # With 4 pages the entry must run the lane-dense history kernel (`_dl`,
    # half-block tail updates); without dense_state (omitted or False), the
    # padded one (one masked update of a tail block).
    variant = dict(history_kv_pages=4, lean=True)
    if dense_state is not None:
        variant["dense_state"] = dense_state
    names, updates = _history_updates(monkeypatch, through_adapter=True, **variant)
    history_names = [name for name in names if "_history_output_page_groups" in name]
    assert history_names == [history_kernel_name(4, True, bool(dense_state))], names
    assert updates == (
        {(None, False), (_HALF, True)} if dense_state else {(None, False), (None, True)}
    )


_STATE_LOG = "PCP streaming attention history state: "


@pytest.mark.parametrize(
    ("history_q_compute_size", "state"),
    [
        pytest.param(None, "on", id="packed"),
        # 64-row history steps are not whole 128-row slabs: the padded sum
        # runs, and the log names every condition the packed sum needs.
        pytest.param(
            64,
            "off (Q tile or steps not whole 128-row slabs, or head_dim < 128)",
            id="padded_fallback",
        ),
    ],
)
def test_dense_state_logs_whether_the_packed_sum_runs(
    monkeypatch, history_q_compute_size, state
):
    vllm_logger._print_info_once.cache_clear()
    with captured_records(pcp_kernel.logger) as records:
        names, _ = _history_updates(
            monkeypatch,
            history_kv_pages=4,
            history_q_compute_size=history_q_compute_size,
            lean=True,
            dense_state=True,
        )
    assert history_kernel_name(4, True, state == "on") in names, names
    assert [
        r.getMessage() for r in records if r.getMessage().startswith(_STATE_LOG)
    ] == [f"{_STATE_LOG}lane-dense running sum {state} (requested on)"]


def test_pack_rows_to_lanes_puts_row_r_in_lane_r():
    rows, q_per_kv = 2 * DENSE_STATE_ROWS, 16
    values = np.random.default_rng(0).standard_normal((rows, q_per_kv, 1))
    values = values.astype(np.float32)
    expected = (
        values[:, :, 0]
        .reshape(rows // DENSE_STATE_ROWS, DENSE_STATE_ROWS, q_per_kv)
        .transpose(0, 2, 1)
    )
    # A reduction's one-lane result and the padded state's replicated lanes.
    for lanes in (1, 128):
        packed = _pack_rows_to_lanes(
            jnp.asarray(np.broadcast_to(values, (rows, q_per_kv, lanes)))
        )
        np.testing.assert_array_equal(np.asarray(packed), expected)


@pytest.mark.parametrize(
    ("requested", "dense_l", "expected"),
    [
        # PP4xPCP8 stage (4 KV heads x 16 Q heads, Q tile 256) on v7: four
        # pages fit as one 256-row step only with the lane-dense sum; "auto"
        # keeps two pages either way.
        pytest.param(4, False, (4, 128, 1), id="four_pages_padded"),
        pytest.param(4, True, (4, 256, 1), id="four_pages_dense"),
        pytest.param("auto", True, (2, 256, 1), id="auto_dense"),
        # Eight pages take 64-row steps with the padded sum (v7_stage_eight
        # below), 128-row steps with the lane-dense one (62.1 MiB estimated).
        pytest.param(8, True, (8, 128, 1), id="eight_pages_dense"),
    ],
)
def test_dense_sum_admits_four_page_steps(requested, dense_l, expected):
    picked = select_history_kv_block(
        kv_pages=requested,
        q_compute_size=None,
        q_unroll=None,
        q_block_size=256,
        kv_heads=4,
        q_per_kv=16,
        head_dim=D,
        page_size=PAGE,
        kv_page_bytes=2 * 4 * D * PAGE,
        q_itemsize=2,
        vmem_capacity_bytes=64 * MIB,
        dense_l=dense_l,
    )
    assert tuple(picked) == expected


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
    assert history_kernel_name(4, True, True) == base + "_kv4_lean_dl"
