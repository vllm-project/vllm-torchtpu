# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""FP8 candidate metadata: SparseCore bitmaps against a NumPy reference."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.models.deepseek_v41.experimental.kernels import index_selection
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection import (
    fp8 as index_selection_fp8,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection import (
    publication,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection.fp8 import (
    candidates,
    sparse_logits,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection.fp8.cache import (  # noqa: E501
    PAGE_RECORDS,
    PAGE_ROWS,
    PackedFP8Layout,
)

BLOCK, PER_QUERY = 8, 2048
# (request sizes, invalid-request rows, half-width page table). Odd-sized
# requests leave single queries unpaired; the narrow table invalidates IDs
# past its last column.
CASES = {
    "edge": ([2, 1, 3, 4, 2, 5, 2, 6, 1, 2, 2, 4], 3, True),
    "decode": ([6] * 48, 0, False),
    "prefill": ([256], 0, False),
}
# Score widths with their page sizes; 1M-token contexts at ratios 2 and 1, and
# one block per page.
WIDTHS = [(98816, 256), (524288, 128), (1048576, 256), (16384, 8)]


def _rows(rng, requests, blocks):
    """Ascending -1-suffixed rows; queries of a request share most blocks."""
    rows = []
    for index, request in enumerate(requests):
        shared = np.random.default_rng(max(request, 0)).choice(blocks, 1434, False)
        full = np.unique(np.concatenate((shared, rng.choice(blocks, 614, False))))
        row = (
            full,
            full[: rng.integers(1, PER_QUERY)],
            full[:0],
            np.sort(rng.choice(shared[:1000], PER_QUERY)),  # adjacent repeats
            np.unique(rng.integers(blocks - 1000, blocks + 1000, PER_QUERY)),
            np.arange(blocks - rng.integers(PER_QUERY // 2, PER_QUERY), blocks),
        )[index % 6]
        rows.append(np.pad(row, (0, PER_QUERY - row.size), constant_values=-1))
    return np.asarray(rows, np.int32)


def _reference(candidates, table, requests, offsets, blocks, per_page, cache_pages):
    """Per-query windows, per-pair physical unions and spans in NumPy."""
    tokens, per_query = candidates.shape
    columns = table.shape[1]
    ids = np.full((tokens, per_query), -1, np.int32)
    union = np.full((tokens, 2 * per_query), -1, np.int32)
    spans = np.zeros((tokens, 2), np.int32)

    def valid(row, request):
        if not 0 <= request < len(table):
            return row[:0]
        row = np.unique(row[(row >= 0) & (row < blocks)])
        column = row // per_page
        page = np.where(
            column < columns, table[request, np.minimum(column, columns - 1)], -1
        )
        return row[(page >= 0) & (page < cache_pages)]

    for pair, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        if start == end:
            continue
        request = requests[start]
        a = valid(candidates[start], request)
        b = valid(candidates[start + 1], request) if end - start == 2 else a[:0]
        a_only, shared, b_only = (
            np.setdiff1d(a, b),
            np.intersect1d(a, b),
            np.setdiff1d(b, a),
        )
        windows = (np.concatenate((a_only, shared)), np.concatenate((shared, b_only)))
        for member in range(end - start):
            ids[start + member, : windows[member].size] = windows[member]
        spans[start] = 0, a_only.size
        if end - start == 2:
            spans[start + 1] = a_only.size, shared.size
        blocks_of_pair = np.concatenate((a_only, shared, b_only))
        page = table[request, blocks_of_pair // per_page]
        union[pair, : blocks_of_pair.size] = page * per_page + blocks_of_pair % per_page
    return ids, union, spans


@pytest.mark.tpu_test
@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize("width,page_size", WIDTHS)
@pytest.mark.parametrize("case", CASES)
def test_metadata_matches_reference(case, width, page_size, ascending):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore candidate metadata requires TPU")
    sizes, invalid, narrow = CASES[case]
    rng = np.random.default_rng(7)
    requests = np.repeat(np.arange(-1, len(sizes)), [invalid, *sizes])
    requests = np.roll(requests, -invalid).astype(np.int32)
    columns = -(-width // page_size) // (2 if narrow else 1)
    layout = PackedFP8Layout(len(sizes) * columns + 8, page_size=page_size)
    table = rng.permutation(layout.pages)[: len(sizes) * columns]
    table = table.reshape(len(sizes), columns).astype(np.int32)
    bad = rng.random(table.shape) < 0.02
    table[bad] = np.where(rng.random(bad.sum()) < 0.5, -1, layout.pages + 3)
    if narrow:
        table[-2] = -1  # a request whose pages are all invalid
    rows = _rows(rng, requests, width // BLOCK)
    # Unordered rows, padding included, take the sorting path.
    inputs = rows if ascending else rng.permuted(rows, axis=1)

    got = candidates.prepare_candidate_metadata(
        jnp.asarray(table),
        jnp.asarray(inputs),
        jnp.asarray(requests),
        layout,
        BLOCK,
        width,
        ascending=ascending,
    )
    # Only valid even-sized requests are paired. Every unused group ends at T.
    groups = []
    for size in sizes:
        groups.extend([2] * (size // 2) if size % 2 == 0 else [1] * size)
    groups.extend([1] * invalid)
    offsets = np.cumsum([0, *groups], dtype=np.int32)
    offsets = np.pad(offsets, (0, len(requests) - len(groups)), mode="edge")
    np.testing.assert_array_equal(got.offsets, offsets)
    np.testing.assert_array_equal(
        got.valid_queries, np.arange(len(requests)) < sum(sizes)
    )
    want = _reference(
        rows,
        table,
        requests,
        offsets,
        width // BLOCK,
        page_size // BLOCK,
        layout.pages,
    )
    for name, value, expected in zip(
        ("candidate_block_ids", "physical_block_ids", "block_spans"),
        (got.candidate_block_ids, got.physical_block_ids, got.block_spans),
        want,
    ):
        np.testing.assert_array_equal(np.asarray(value), expected, err_msg=name)


@pytest.mark.parametrize("block,page_size", [(0, 256), (3, 256), (256, 256), (16, 8)])
def test_metadata_rejects_invalid_block(block, page_size):
    with pytest.raises(NotImplementedError, match="block dividing"):
        candidates.prepare_candidate_metadata(
            jnp.zeros((1, 1), jnp.int32),
            jnp.zeros((2, PER_QUERY), jnp.int32),
            jnp.zeros((2,), jnp.int32),
            PackedFP8Layout(1, page_size=page_size),
            block,
            width=256,
            ascending=True,
        )


@pytest.mark.parametrize(
    "block,width,error", [(256, 16, "block dividing"), (8, 15, "width 15")]
)
def test_gather_rejects_invalid_geometry(block, width, error):
    with pytest.raises(ValueError, match=error):
        candidates.gather_candidate_keys(
            (),
            jnp.zeros((1, width), jnp.int32),
            jnp.array([0, 1], jnp.int32),
            block=block,
            layout=PackedFP8Layout(1, page_size=256),
        )


@pytest.mark.parametrize(
    "block,bank_rows",
    [(8, 1 << 27), (16, 1 << 28)],
)
def test_gather_rejects_bank_rows_overflowing_int32(block, bank_rows):
    """Banks where bank_rows * per_page >= 2**31 fail fast before int32 wrap."""
    small = jax.ShapeDtypeStruct((33, 128), jnp.int32)
    large = jax.ShapeDtypeStruct((bank_rows, 128), jnp.int32)
    ids = jax.ShapeDtypeStruct((1, 128 // block), jnp.int32)
    offsets = jax.ShapeDtypeStruct((2,), jnp.int32)
    layout = PackedFP8Layout(1, page_size=256)

    with pytest.raises(ValueError, match=f"bank rows {bank_rows}"):
        jax.eval_shape(
            lambda b0, b1, phys, offs: candidates.gather_candidate_keys(
                (b0, b1),
                phys,
                offs,
                block=block,
                layout=layout,
            ),
            small,
            large,
            ids,
            offsets,
        )


@pytest.mark.parametrize(
    "vmem_bytes,match",
    [
        (200_000, "Candidate gather buffer does not fit SparseCore VMEM"),
        (290_000, "Candidate gather metadata does not fit SparseCore VMEM"),
    ],
)
def test_gather_rejects_insufficient_sparsecore_vmem(monkeypatch, vmem_bytes, match):
    fake_sc = SimpleNamespace(
        num_lanes=16,
        num_cores=2,
        num_subcores=16,
        vmem_capacity_bytes=vmem_bytes,
    )
    monkeypatch.setattr(plsc, "get_sparse_core_info", lambda: fake_sc)
    with pytest.raises(ValueError, match=match):
        candidates.gather_candidate_keys(
            (jnp.zeros((33, 128), jnp.int32), jnp.zeros((33, 128), jnp.int32)),
            jnp.zeros((1, 1), jnp.int32),
            jnp.array([0, 1], jnp.int32),
            block=128,
            layout=PackedFP8Layout(1, page_size=256),
        )


def test_can_gather_candidate_keys_admission(monkeypatch):
    """Kernel-owned admission rejects VMEM/int32 overflows and admits valid shapes."""
    assert index_selection.can_gather_candidate_keys is (
        candidates.can_gather_candidate_keys
    )
    assert index_selection_fp8.can_gather_candidate_keys is (
        candidates.can_gather_candidate_keys
    )
    assert index_selection.gathered_candidate_keys_bytes is (
        candidates.gathered_candidate_keys_bytes
    )
    assert index_selection_fp8.gathered_candidate_keys_bytes is (
        candidates.gathered_candidate_keys_bytes
    )
    assert index_selection.gathered_mqa_vmem_bytes is (
        sparse_logits.gathered_mqa_vmem_bytes
    )

    # On CPU without explicit tpu_info, always False.
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    assert not candidates.can_gather_candidate_keys(
        8, 2048, 98816, 256, (1024 * 66, 1024 * 66), 288
    )

    # On TPU without SparseCore (e.g. v6e), always False.
    v6e = SimpleNamespace(
        num_lanes=128,
        num_sublanes=8,
        mxu_column_size=256,
        vmem_capacity_bytes=32 << 20,
        sparse_core=None,
    )
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: v6e)
    assert not candidates.can_gather_candidate_keys(
        8, 2048, 98816, 256, (1024 * 66, 1024 * 66), 288
    )

    # On TPU v7x (64 MiB VMEM/core, SparseCore 512 KiB/subcore):
    v7x = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: v7x)

    # Valid production candidate shapes across 96K/512K/1M contexts.
    assert candidates.can_gather_candidate_keys(
        8, 2048, 98816, 256, (1024 * 66, 1024 * 66), 288
    )
    assert candidates.can_gather_candidate_keys(
        8, 2048, 524288, 128, (4096 * 33, 4096 * 33), 288
    )
    assert candidates.can_gather_candidate_keys(
        8, 2048, 1048576, 256, (4096 * 66, 4096 * 66), 288
    )
    assert candidates.can_gather_candidate_keys(16, 1024, 32768, 128, (256 * 33,), 288)

    # 2048 candidates, block 32, page 128, width 131072: 6 K buffers alone need
    # 6 * (131072 // 128 * 33) * 128 * 4 = 99 MiB on a 64 MiB v7x core.
    k_only_bytes = 6 * (131072 // PAGE_RECORDS * PAGE_ROWS) * PAGE_RECORDS * 4
    assert k_only_bytes == 99 << 20
    assert sparse_logits.gathered_mqa_vmem_bytes(
        131072, 65536, 288
    ) > sparse_logits.gathered_mqa_vmem_limit_bytes(v7x.vmem_capacity_bytes)
    assert not candidates.can_gather_candidate_keys(
        32, 2048, 131072, 128, (1024 * 33,), 288
    )

    # 2432 candidates, block 16, page 128, width 65536: logical buffers take
    # 66.6 MB (only ~472 KiB below 64 MiB), rejected by the VMEM headroom limit.
    assert (
        sparse_logits.gathered_mqa_vmem_bytes(2 * 2432 * 16, 2432 * 16, 288)
        < v7x.vmem_capacity_bytes
    )
    assert not candidates.can_gather_candidate_keys(
        16, 2432, 65536, 128, (4096 * 33,), 288
    )

    # Bank-row int32 index limit: max_bank_rows * (128 // block) < 2**31.
    assert not candidates.can_gather_candidate_keys(
        8, 128, 32768, 128, (33, 1 << 27), 288
    )
    assert candidates.can_gather_candidate_keys(
        8, 128, 32768, 128, (33, (1 << 27) - 1), 288
    )
    assert not candidates.can_gather_candidate_keys(
        16, 128, 32768, 256, (66, 1 << 28), 288
    )
    assert candidates.can_gather_candidate_keys(
        16, 128, 32768, 256, (66, (1 << 28) - 1), 288
    )

    # Geometry, alignment, empty count/tokens, and bank count/size guards.
    assert not candidates.can_gather_candidate_keys(8, 0, 32768, 128, (33,), 288)
    assert not candidates.can_gather_candidate_keys(8, 128, 32768, 128, (33,), 0)
    assert not candidates.can_gather_candidate_keys(8, 130, 32768, 128, (33,), 288)
    assert not candidates.can_gather_candidate_keys(8, 2048, 16384, 128, (33,), 288)
    assert not candidates.can_gather_candidate_keys(4, 128, 32768, 128, (33,), 288)
    assert not candidates.can_gather_candidate_keys(128, 128, 32768, 64, (33,), 288)
    assert not candidates.can_gather_candidate_keys(8, 128, 32768, 24, (33,), 288)
    assert not candidates.can_gather_candidate_keys(8, 128, 32768, 20, (33,), 288)
    assert not candidates.can_gather_candidate_keys(8, 128, 32768, 128, (), 288)
    assert not candidates.can_gather_candidate_keys(
        8, 128, 32768, 128, (33, 33, 33), 288
    )
    assert not candidates.can_gather_candidate_keys(8, 128, 32768, 256, (33,), 288)

    # Gathered K HBM output cap: 288 tokens @ count 2048, block 8 is ~1.16 GiB
    # (admitted), while 8192 tokens @ count 2048, block 8 is 33 GiB (rejected).
    decode_bytes = candidates.gathered_candidate_keys_bytes(8, 2048, 288)
    assert decode_bytes == 288 * 256 * PAGE_ROWS * PAGE_RECORDS * 4
    large_bytes = candidates.gathered_candidate_keys_bytes(8, 2048, 8192)
    assert large_bytes == 8192 * 256 * PAGE_ROWS * PAGE_RECORDS * 4
    assert large_bytes == 33 << 30
    assert candidates.can_gather_candidate_keys(
        8, 2048, 524288, 128, (4096 * 33, 4096 * 33), 288
    )
    assert not candidates.can_gather_candidate_keys(
        8, 2048, 524288, 128, (4096 * 33, 4096 * 33), 8192
    )
    # Explicit max_output_bytes overrides the default cap at exact byte boundary;
    # non-positive caps reject and None disables the HBM output cap.
    assert candidates.can_gather_candidate_keys(
        8, 2048, 524288, 128, (4096 * 33, 4096 * 33), 288, max_output_bytes=decode_bytes
    )
    assert not candidates.can_gather_candidate_keys(
        8,
        2048,
        524288,
        128,
        (4096 * 33, 4096 * 33),
        288,
        max_output_bytes=decode_bytes - 1,
    )
    assert not candidates.can_gather_candidate_keys(
        8, 2048, 524288, 128, (4096 * 33, 4096 * 33), 288, max_output_bytes=0
    )
    assert not candidates.can_gather_candidate_keys(
        8, 2048, 524288, 128, (4096 * 33, 4096 * 33), 288, max_output_bytes=-1
    )
    assert candidates.can_gather_candidate_keys(
        8,
        2048,
        524288,
        128,
        (4096 * 33, 4096 * 33),
        8192,
        max_output_bytes=large_bytes,
    )
    assert candidates.can_gather_candidate_keys(
        8, 2048, 524288, 128, (4096 * 33, 4096 * 33), 8192, max_output_bytes=None
    )

    # Metadata SparseCore VMEM overflow on large token batch at 1M width
    # (max_output_bytes=None isolates the SparseCore metadata VMEM check).
    assert not candidates.can_gather_candidate_keys(
        8, 2048, 1048576, 128, (4096 * 33,), 8192, max_output_bytes=None
    )

    # Gather SparseCore VMEM overflow (mirrors gather_candidate_keys tests).
    for sc_vmem in (200_000, 290_000):
        tight_v7x = SimpleNamespace(
            num_lanes=v7x.num_lanes,
            num_sublanes=v7x.num_sublanes,
            mxu_column_size=v7x.mxu_column_size,
            vmem_capacity_bytes=v7x.vmem_capacity_bytes,
            sparse_core=SimpleNamespace(
                num_cores=v7x.sparse_core.num_cores,
                num_subcores=v7x.sparse_core.num_subcores,
                num_lanes=v7x.sparse_core.num_lanes,
                vmem_capacity_bytes=sc_vmem,
            ),
        )
        assert not candidates.can_gather_candidate_keys(
            128, 128, 32768, 256, (66, 66), 288, tpu_info=tight_v7x
        )


def test_gathered_mqa_vmem_bytes_exact_and_near_boundary():
    """Verify every VMEM term for resident (<=1024) and non-resident (>1024) batches."""
    v7x = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    headroom = sparse_logits._GATHERED_MQA_VMEM_HEADROOM_BYTES
    block, count, width, page_size = 8, 2048, 98816, 256
    union_capacity = 2 * count * block
    output_width = count * block
    padded_rows = union_capacity // PAGE_RECORDS * PAGE_ROWS
    queries_bytes = 4 * 2 * 32 * 128 * 1
    keys_bytes = 6 * padded_rows * 128 * 4
    scores_bytes = 4 * 2 * (union_capacity + output_width + PAGE_RECORDS) * 4

    # Resident boundary: tokens=1024 -> q_bytes == 4 MiB (kept in VMEM).
    res_tokens = 1024
    res_q = res_tokens * 32 * 128 * 1
    res_weights = res_tokens * 32 * 4
    assert res_q == sparse_logits._RESIDENT_QUERY_BYTES
    expected_res = queries_bytes + keys_bytes + scores_bytes + res_q + res_weights
    assert (
        sparse_logits.gathered_mqa_vmem_bytes(union_capacity, output_width, res_tokens)
        == expected_res
    )

    # Non-resident: tokens=1025 -> q_bytes > 4 MiB (streams from HBM; weights stay).
    nonres_tokens = 1025
    nonres_weights = nonres_tokens * 32 * 4
    expected_nonres = queries_bytes + keys_bytes + scores_bytes + nonres_weights
    assert (
        sparse_logits.gathered_mqa_vmem_bytes(
            union_capacity, output_width, nonres_tokens
        )
        == expected_nonres
    )
    assert expected_nonres < expected_res

    # Near-boundary admission: dropping queries, scores, resident_q, or weights
    # makes the `exact + headroom - 1` assertion fail.
    for tokens, exact in (
        (res_tokens, expected_res),
        (2048, queries_bytes + keys_bytes + scores_bytes + 2048 * 32 * 4),
    ):
        fit_info = SimpleNamespace(
            num_lanes=v7x.num_lanes,
            num_sublanes=v7x.num_sublanes,
            mxu_column_size=v7x.mxu_column_size,
            vmem_capacity_bytes=exact + headroom,
            sparse_core=v7x.sparse_core,
        )
        tight_info = SimpleNamespace(
            num_lanes=v7x.num_lanes,
            num_sublanes=v7x.num_sublanes,
            mxu_column_size=v7x.mxu_column_size,
            vmem_capacity_bytes=exact + headroom - 1,
            sparse_core=v7x.sparse_core,
        )
        assert candidates.can_gather_candidate_keys(
            block,
            count,
            width,
            page_size,
            (1024 * 66,),
            tokens,
            max_output_bytes=None,
            tpu_info=fit_info,
        )
        assert not candidates.can_gather_candidate_keys(
            block,
            count,
            width,
            page_size,
            (1024 * 66,),
            tokens,
            max_output_bytes=None,
            tpu_info=tight_info,
        )


def test_gathered_mqa_logits_rejects_vmem_overflow(monkeypatch):
    """Direct fp8_gathered_mqa_logits calls fail fast on VMEM overflow."""
    v7x = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: v7x)
    # 2048 candidates, block 32 -> union capacity 131072, output_width 65536 (99+ MiB).
    q = jax.ShapeDtypeStruct((2, 32, 128), jnp.float8_e4m3fn)
    keys = jax.ShapeDtypeStruct(
        (2 * (131072 // PAGE_RECORDS * PAGE_ROWS), PAGE_RECORDS), jnp.int32
    )
    weights = jax.ShapeDtypeStruct((2, 32), jnp.float32)
    windows = jax.ShapeDtypeStruct((2, 4), jnp.int32)
    offsets = jax.ShapeDtypeStruct((3,), jnp.int32)
    with pytest.raises(ValueError, match="exceeding usable core budget"):
        jax.eval_shape(
            lambda q_, k_, w_, win_, off_: sparse_logits.fp8_gathered_mqa_logits(
                q_, k_, w_, win_, query_start_loc=off_, output_width=65536
            ),
            q,
            keys,
            weights,
            windows,
            offsets,
        )

    # Non-resident batch (tokens=2048) fails fast at exact usable budget - 1.
    exact_nonres = sparse_logits.gathered_mqa_vmem_bytes(32768, 16384, 2048)
    tight_v7x = SimpleNamespace(
        num_lanes=v7x.num_lanes,
        num_sublanes=v7x.num_sublanes,
        mxu_column_size=v7x.mxu_column_size,
        vmem_capacity_bytes=exact_nonres
        + sparse_logits._GATHERED_MQA_VMEM_HEADROOM_BYTES
        - 1,
    )
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: tight_v7x)
    q_big = jax.ShapeDtypeStruct((2048, 32, 128), jnp.float8_e4m3fn)
    k_big = jax.ShapeDtypeStruct(
        (1024 * (32768 // PAGE_RECORDS * PAGE_ROWS), PAGE_RECORDS), jnp.int32
    )
    w_big = jax.ShapeDtypeStruct((2048, 32), jnp.float32)
    win_big = jax.ShapeDtypeStruct((2048, 4), jnp.int32)
    off_big = jax.ShapeDtypeStruct((1025,), jnp.int32)
    with pytest.raises(ValueError, match="exceeding usable core budget"):
        jax.eval_shape(
            lambda q_, k_, w_, win_, off_: sparse_logits.fp8_gathered_mqa_logits(
                q_, k_, w_, win_, query_start_loc=off_, output_width=16384
            ),
            q_big,
            k_big,
            w_big,
            win_big,
            off_big,
        )


def test_visible_block_scores_match_masked_reduction():
    width, rows = 65536, 8
    rng = np.random.default_rng(11)
    lengths = rng.integers(1, width, rows, dtype=np.int32)
    lengths[:4] = (0, BLOCK, BLOCK + 1, width)
    scores = rng.normal(size=(rows, width)).astype(np.float32)
    scores[np.arange(width)[None, :] >= lengths[:, None]] = -np.inf
    maxima = scores.reshape(rows, -1, BLOCK).max(-1)
    blocks = np.arange(maxima.shape[1])[None, :]
    live = (lengths[:, None] + BLOCK - 1) // BLOCK
    expected = np.where(blocks == live - 1, np.inf, maxima)
    maxima[blocks >= live] = np.nan
    actual = publication.visible_block_scores(
        jnp.asarray(maxima), jnp.asarray(lengths), block_size=BLOCK
    )
    np.testing.assert_array_equal(np.asarray(actual), expected)


def test_candidate_block_scores_partial_and_clipped_lengths():
    scores = jnp.tile(jnp.array([-3.0, -2.0, 4.0, 1.0, -6.0]), (5, 1))
    reduced = publication.candidate_block_scores(
        scores, jnp.array([-1, 0, 1, 3, 99]), block_size=2
    )
    inf = np.inf
    np.testing.assert_array_equal(
        reduced,
        [
            [-inf, -inf, -inf],
            [-inf, -inf, -inf],
            [inf, -inf, -inf],
            [-2.0, inf, -inf],
            [-2.0, 4.0, inf],
        ],
    )


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.tpu_test
def test_large_group_offsets_and_skip(skip):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore candidate metadata requires TPU")
    tokens = 4097
    requests = jnp.zeros(tokens, jnp.int32).at[-1].set(-1)
    ids = jnp.full((tokens, 128), -1, jnp.int32).at[:, 0].set(1)
    metadata = candidates.prepare_candidate_metadata(
        jnp.array([[2]], jnp.int32),
        ids,
        requests,
        PackedFP8Layout(3),
        BLOCK,
        128,
        ascending=True,
        skip=jnp.array([False, skip]),
    )
    expected = np.full(tokens + 1, tokens, np.int32)
    expected[:2049] = np.arange(0, 4097, 2)
    np.testing.assert_array_equal(metadata.offsets, expected)
    np.testing.assert_array_equal(metadata.valid_queries, np.arange(tokens) < 4096)
    # With skip=True only completion and the host-computed grouping are
    # defined. The skipped SparseCore output buffers are uninitialized.
    if not skip:
        np.testing.assert_array_equal(metadata.candidate_block_ids[:-1, 0], 1)
        np.testing.assert_array_equal(metadata.physical_block_ids[:2048, 0], 33)
        np.testing.assert_array_equal(metadata.candidate_block_ids[-1], -1)
