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
"""Pure-CPU tests for DFlashProposer._slice_ctx_kv_metadata request_distribution."""

from __future__ import annotations

import ast
import dataclasses
import pathlib
import types

import numpy as np

_REPO = pathlib.Path(__file__).resolve().parents[2]
_DFLASH_PY = _REPO / "src" / "vllm_torchtpu" / "spec_decode" / "dflash.py"


class _FakeTensor:
    def __init__(self, arr: np.ndarray, device: str = "cpu") -> None:
        self.arr = np.asarray(arr)
        self.device = device

    @property
    def shape(self) -> tuple[int, ...]:
        return self.arr.shape

    @property
    def dtype(self) -> np.dtype:
        return self.arr.dtype

    def to(self, dtype: np.dtype) -> _FakeTensor:
        return _FakeTensor(self.arr.astype(dtype), self.device)

    def clamp(self, min=None, max=None) -> _FakeTensor:
        return _FakeTensor(np.clip(self.arr, min, max), self.device)

    def sum(self, dtype=None) -> _FakeTensor:
        out = np.sum(self.arr, dtype=dtype)
        return _FakeTensor(np.asarray(out, dtype=dtype or self.arr.dtype), self.device)

    def any(self) -> _FakeTensor:
        return _FakeTensor(np.asarray(bool(np.any(self.arr))), self.device)

    def view(self, *shape: int) -> _FakeTensor:
        return _FakeTensor(self.arr.reshape(*shape), self.device)

    def reshape(self, *shape: int) -> _FakeTensor:
        return _FakeTensor(self.arr.reshape(*shape), self.device)

    def __getitem__(self, idx):
        if isinstance(idx, _FakeTensor):
            idx = idx.arr
        return _FakeTensor(self.arr[idx], self.device)

    def __sub__(self, other) -> _FakeTensor:
        rhs = other.arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self.arr - rhs, self.device)

    def __add__(self, other) -> _FakeTensor:
        rhs = other.arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self.arr + rhs, self.device)

    def __lt__(self, other) -> _FakeTensor:
        rhs = other.arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self.arr < rhs, self.device)

    def __le__(self, other) -> _FakeTensor:
        rhs = other.arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self.arr <= rhs, self.device)

    def __gt__(self, other) -> _FakeTensor:
        rhs = other.arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self.arr > rhs, self.device)

    def __ge__(self, other) -> _FakeTensor:
        rhs = other.arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self.arr >= rhs, self.device)

    def __and__(self, other) -> _FakeTensor:
        rhs = other.arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self.arr & rhs, self.device)

    def __or__(self, other) -> _FakeTensor:
        rhs = other.arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self.arr | rhs, self.device)

    def __invert__(self) -> _FakeTensor:
        return _FakeTensor(~self.arr, self.device)


@dataclasses.dataclass
class _FakeAttentionMetadata:
    input_positions: _FakeTensor
    block_tables: _FakeTensor
    seq_lens: _FakeTensor
    query_start_loc: _FakeTensor
    request_distribution: _FakeTensor


def _extract_slice_ctx_kv_metadata():
    tree = ast.parse(_DFLASH_PY.read_text())
    cls_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "DFlashProposer"
    )
    fn_node = next(
        n
        for n in cls_node.body
        if isinstance(n, ast.FunctionDef) and n.name == "_slice_ctx_kv_metadata"
    )
    fn_node.decorator_list = []
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)

    fake_torch = types.SimpleNamespace(
        int32=np.int32,
        Tensor=_FakeTensor,
        arange=lambda n, dtype=np.int32, device="cpu": _FakeTensor(
            np.arange(n, dtype=dtype), device
        ),
        maximum=lambda a, b: _FakeTensor(np.maximum(a.arr, b.arr), a.device),
        argsort=lambda x, stable=False: _FakeTensor(
            np.argsort(x.arr, kind="stable" if stable else "quicksort").astype(np.int64),
            x.device,
        ),
        zeros_like=lambda x: _FakeTensor(np.zeros_like(x.arr), x.device),
        zeros=lambda shape, dtype=np.int32, device="cpu": _FakeTensor(
            np.zeros(shape, dtype=dtype), device
        ),
        where=lambda cond, a, b: _FakeTensor(
            np.where(
                cond.arr,
                a.arr if isinstance(a, _FakeTensor) else a,
                b.arr if isinstance(b, _FakeTensor) else b,
            ),
            a.device if isinstance(a, _FakeTensor) else b.device,
        ),
        cat=lambda seq: _FakeTensor(np.concatenate([t.arr for t in seq], axis=0), seq[0].device),
        cumsum=lambda x, dim=0, dtype=None: _FakeTensor(
            np.cumsum(x.arr, axis=dim, dtype=dtype), x.device
        ),
        stack=lambda seq: _FakeTensor(np.stack([t.arr for t in seq], axis=0), seq[0].device),
    )

    ns = {
        "torch": fake_torch,
        "AttentionMetadata": _FakeAttentionMetadata,
    }
    exec(compile(mod, str(_DFLASH_PY), "exec"), ns)
    return ns["_slice_ctx_kv_metadata"]


def _scatter_kv(kv_buf: np.ndarray, tokens: np.ndarray, md: _FakeAttentionMetadata, page_sz: int):
    r_count = md.seq_lens.shape[0]
    bt = md.block_tables.arr.reshape(r_count, -1)
    cu = md.query_start_loc.arr
    kv_lens = md.seq_lens.arr
    n_active = int(md.request_distribution.arr[2])
    for r in range(n_active):
        q0, q1 = int(cu[r]), int(cu[r + 1])
        q_len = q1 - q0
        kv_len = int(kv_lens[r])
        assert q_len > 0, f"zero-query active req {r}"
        kv_start = kv_len - q_len
        for j in range(q_len):
            pos = kv_start + j
            page = int(bt[r, pos // page_sz])
            slot = pos % page_sz
            kv_buf[page, slot] = tokens[q0 + j]


def test_chunk0_preserves_decode_segment_c32_and_c64():
    slice_md = _extract_slice_ctx_kv_metadata()
    page_sz = 16
    for n_dec, n_pref, pref_len, total_padded in [
        (32, 1, 8192, 9216),
        (64, 2, 8192, 17408),
    ]:
        r_count = 128
        q_lens = [9] * n_dec + [pref_len] * n_pref
        kv_lens = [500 + 7 * i for i in range(n_dec)] + [pref_len] * n_pref
        cu = np.zeros(r_count + 1, dtype=np.int32)
        cu[1 : len(q_lens) + 1] = np.cumsum(q_lens, dtype=np.int32)
        cu[len(q_lens) + 1 :] = cu[len(q_lens)]
        kv_arr = np.zeros(r_count, dtype=np.int32)
        kv_arr[: len(kv_lens)] = kv_lens
        max_pages = 600
        bt = np.zeros((r_count, max_pages), dtype=np.int32)
        next_page = 0
        for r in range(len(kv_lens)):
            p_needed = (kv_lens[r] + page_sz - 1) // page_sz
            bt[r, :p_needed] = np.arange(next_page, next_page + p_needed, dtype=np.int32)
            next_page += p_needed

        rd = np.array([n_dec, n_dec, n_dec + n_pref], dtype=np.int32)
        pos_all = np.arange(total_padded, dtype=np.int32)
        md_full = _FakeAttentionMetadata(
            input_positions=_FakeTensor(pos_all),
            block_tables=_FakeTensor(bt.reshape(-1)),
            seq_lens=_FakeTensor(kv_arr),
            query_start_loc=_FakeTensor(cu),
            request_distribution=_FakeTensor(rd),
        )

        tokens = np.arange(1, total_padded + 1, dtype=np.int32)
        kv_ref = np.zeros((next_page + 1, page_sz), dtype=np.int32)
        _scatter_kv(kv_ref, tokens, md_full, page_sz)

        kv_chunked = np.zeros_like(kv_ref)
        chunk_rds = []
        for lo in range(0, total_padded, 2048):
            hi = min(lo + 2048, total_padded)
            sub_md = slice_md(md_full, lo, hi, _FakeTensor(pos_all[lo:hi]))
            sub_rd = sub_md.request_distribution.arr.tolist()
            assert sub_md.request_distribution.dtype == np.int32
            assert 0 <= sub_rd[0] <= sub_rd[1] <= sub_rd[2]
            chunk_rds.append(sub_rd)
            _scatter_kv(kv_chunked, tokens[lo:hi], sub_md, page_sz)

        # Chunk 0 must route all piggybacked decode reqs into [0, n_dec) (RPAd).
        assert chunk_rds[0] == [n_dec, n_dec, n_dec + 1], chunk_rds[0]
        # Subsequent pure-prefill chunks have 0 decode reqs.
        for rd_i in chunk_rds[1:]:
            assert rd_i[0] == 0 and rd_i[1] == 0, rd_i
        assert np.array_equal(kv_chunked, kv_ref)


def test_middle_segment_unsplit_vs_split_and_empty_chunk():
    slice_md = _extract_slice_ctx_kv_metadata()
    page_sz = 4
    r_count = 6
    # req 0,1: decode (q=1 each, tokens [0,1), [1,2))
    # req 2,3: static-q verify / prefill-only (q=4 each, tokens [2,6), [6,10))
    # req 4: mixed prefill (q=10, tokens [10,20))
    q_lens = [1, 1, 4, 4, 10]
    kv_lens = [8, 9, 4, 4, 14]
    cu = np.array([0, 1, 2, 6, 10, 20, 20], dtype=np.int32)
    kv_arr = np.array([8, 9, 4, 4, 14, 0], dtype=np.int32)
    bt = np.arange(r_count * 4, dtype=np.int32).reshape(r_count, 4)
    rd = np.array([2, 4, 5], dtype=np.int32)
    pos_all = np.arange(32, dtype=np.int32)
    md = _FakeAttentionMetadata(
        input_positions=_FakeTensor(pos_all),
        block_tables=_FakeTensor(bt.reshape(-1)),
        seq_lens=_FakeTensor(kv_arr),
        query_start_loc=_FakeTensor(cu),
        request_distribution=_FakeTensor(rd),
    )

    # Chunk [0, 16): both middle-segment reqs (2, 3) are completely inside -> preserved!
    sub_unsplit = slice_md(md, 0, 16, _FakeTensor(pos_all[:16]))
    assert sub_unsplit.request_distribution.arr.tolist() == [2, 4, 5]

    # Chunk [0, 8): req 3 ([6, 10)) straddles hi=8 -> middle segment demoted to MIXED!
    sub_split_hi = slice_md(md, 0, 8, _FakeTensor(pos_all[:8]))
    assert sub_split_hi.request_distribution.arr.tolist() == [2, 2, 4]

    # Chunk [8, 16): req 3 ([6, 10)) straddles lo=8 -> middle segment demoted to MIXED!
    sub_split_lo = slice_md(md, 8, 16, _FakeTensor(pos_all[8:16]))
    assert sub_split_lo.request_distribution.arr.tolist() == [0, 0, 2]

    # Empty trailing chunk [24, 32): all zeros!
    sub_empty = slice_md(md, 24, 32, _FakeTensor(pos_all[24:32]))
    assert sub_empty.request_distribution.arr.tolist() == [0, 0, 0]
