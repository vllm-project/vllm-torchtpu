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
"""`TorchStepMetaOps`: the library's step-metadata packing (`pack_step_meta`)
over torch tensors matches the JAX ops and a plain-torch reference bit for bit,
and traces under Dynamo `fullgraph=True`."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
import torch

# Through the adapter package, so its lazy export is exercised.
from vllm_torchtpu.megakernel.adapter import TorchStepMetaOps
from vllm_torchtpu.megakernel.core.runtime import (
    JaxStepMetaOps,
    StepMetaOps,
    check_ckpt_write_cols_distinct,
    pack_step_meta,
)

_TORCH_OPS = TorchStepMetaOps()
_BOTH_OPS = pytest.mark.parametrize(
    "ops", [JaxStepMetaOps(), _TORCH_OPS], ids=["jax", "torch"]
)


def _array_fn(ops: StepMetaOps) -> Callable[[list], Any]:
    """int32 arrays of the framework `ops` packs."""
    if isinstance(ops, JaxStepMetaOps):
        return lambda x: jnp.asarray(x, dtype=jnp.int32)
    return lambda x: torch.tensor(x, dtype=torch.int32)


def _pack_torch(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    block_tables: torch.Tensor,
    s0: torch.Tensor,
    c0: torch.Tensor,
    r0: torch.Tensor,
    s1: torch.Tensor,
    c1: torch.Tensor,
    r1: torch.Tensor,
    s2: torch.Tensor,
    c2: torch.Tensor,
    r2: torch.Tensor,
    bucket_t: int,
    tokens_per_seq: int,
    max_pages_per_seq: int,
    has_roff: bool,
    use_ckpt_2d: bool,
) -> tuple[torch.Tensor, ...]:
    """`pack_step_meta` over `TorchStepMetaOps` for three recurrent groups."""
    return pack_step_meta(
        input_ids,
        positions,
        block_tables,
        ((s0, c0, r0), (s1, c1, r1), (s2, c2, r2)),
        bucket_t=bucket_t,
        tokens_per_seq=tokens_per_seq,
        max_pages_per_seq=max_pages_per_seq,
        has_roff=has_roff,
        use_ckpt_2d=use_ckpt_2d,
        ops=_TORCH_OPS,
    ).as_tuple()


def _ref_pack(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    block_tables: torch.Tensor,
    s0: torch.Tensor,
    c0: torch.Tensor,
    r0: torch.Tensor,
    s1: torch.Tensor,
    c1: torch.Tensor,
    r1: torch.Tensor,
    s2: torch.Tensor,
    c2: torch.Tensor,
    r2: torch.Tensor,
    bucket_t: int,
    tokens_per_seq: int,
    max_pages_per_seq: int,
    has_roff: bool,
    use_ckpt_2d: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """A plain-torch reference of the step-metadata packing, for parity tests."""

    def _sp_1d(x: torch.Tensor, target_len: int) -> torch.Tensor:
        x1 = x.reshape(-1)
        n = int(x1.shape[0])
        if n >= target_len:
            return x1[:target_len]
        return torch.nn.functional.pad(x1, (0, target_len - n), value=0)

    def _sp_2d(x: torch.Tensor, target_rows: int, target_cols: int) -> torch.Tensor:
        r, c = int(x.shape[0]), int(x.shape[1])
        out = x[: min(r, target_rows), : min(c, target_cols)]
        pad_r = max(0, target_rows - r)
        pad_c = max(0, target_cols - c)
        if pad_r > 0 or pad_c > 0:
            out = torch.nn.functional.pad(out, (0, pad_c, 0, pad_r), value=0)
        return out

    T = tokens_per_seq
    B = bucket_t
    nseq_bkt = B // T

    bt = block_tables
    if bt.ndim == 1:
        n_rows_bt = int(s0.shape[0])
        if n_rows_bt > 0 and bt.numel() % n_rows_bt == 0:
            bt = bt.reshape(n_rows_bt, bt.numel() // n_rows_bt)
        elif max_pages_per_seq > 0 and bt.numel() % max_pages_per_seq == 0:
            bt = bt.reshape(-1, max_pages_per_seq)
        else:
            raise ValueError("invalid 1-D block_tables")
    pt_b = _sp_2d(bt, nseq_bkt, max_pages_per_seq).to(torch.int32)

    ckpt_rows: list[torch.Tensor] = []
    roff_rows: list[torch.Tensor] = []
    for s_raw, c_raw, r_raw in ((s0, c0, r0), (s1, c1, r1), (s2, c2, r2)):
        s_b = (
            _sp_1d(s_raw[:, 0], nseq_bkt).to(torch.int32)
            if s_raw.ndim == 2
            else _sp_1d(s_raw, nseq_bkt).to(torch.int32)
        )
        if has_roff:
            s_idx = s_b.to(torch.long).clamp(min=0, max=r_raw.numel() - 1)
            roff_g = r_raw.reshape(-1)[s_idx].to(torch.int32)
        else:
            roff_g = torch.zeros_like(s_b)

        if T > 1:
            if use_ckpt_2d and c_raw.ndim == 2 and c_raw.shape[1] >= T:
                ckpt_g = _sp_2d(c_raw, nseq_bkt, T).to(torch.int32)
            else:
                src_1d = c_raw[:, 0] if c_raw.ndim == 2 else c_raw.reshape(-1)
                ckpt_1d = _sp_1d(src_1d, nseq_bkt).to(torch.int32)
                ckpt_g = ckpt_1d.unsqueeze(1).expand(nseq_bkt, T).contiguous()
                roff_g = torch.where(roff_g < 0, roff_g, torch.zeros_like(roff_g))
        else:
            if use_ckpt_2d and has_roff and c_raw.ndim == 2 and c_raw.shape[1] > 1:
                c_b = _sp_2d(c_raw, nseq_bkt, int(c_raw.shape[1])).to(torch.int32)
                r_idx = roff_g.to(torch.long).clamp(min=0, max=c_raw.shape[1] - 1)
                read_col = c_b.gather(1, r_idx.unsqueeze(1))
            else:
                read_col = s_b.unsqueeze(1)
            write_col = s_b.unsqueeze(1)
            ckpt_g = torch.cat([read_col, write_col], dim=1)
            roff_g = torch.where(roff_g < 0, roff_g, torch.zeros_like(roff_g))

        active_g = (s_b > 0) & (ckpt_g[:, 0] > 0)
        ckpt_g = torch.where(active_g.unsqueeze(1), ckpt_g, torch.zeros_like(ckpt_g))
        roff_g = torch.where(active_g, roff_g, torch.zeros_like(roff_g))
        ckpt_rows.append(ckpt_g)
        roff_rows.append(roff_g)

    ckpt_b = torch.stack(ckpt_rows, dim=0)
    roff_b = torch.stack(roff_rows, dim=0)
    active_seq = ckpt_b[0, :, 0] > 0
    active_tok = active_seq.unsqueeze(1).expand(nseq_bkt, T).reshape(B)
    zero_b = torch.zeros((B,), dtype=torch.int32, device=input_ids.device)
    ids_b = torch.where(active_tok, _sp_1d(input_ids, B).to(torch.int32), zero_b)
    pos_1d = positions[0] if positions.ndim == 2 else positions
    pos_b = torch.where(active_tok, _sp_1d(pos_1d, B).to(torch.int32), zero_b)
    return ids_b, pos_b, pt_b, ckpt_b, roff_b


def _groups() -> SimpleNamespace:
    """Three recurrent groups' state / checkpoint / read-offset tensors and
    block tables, shared by the parity and the compile tests."""
    max_pages_per_seq = 4
    num_req_rows = 6

    s0 = torch.tensor([1, 0, 5, 8, 0, 12], dtype=torch.int32)
    s1 = torch.tensor([2, 0, 6, 9, 0, 13], dtype=torch.int32)
    s2 = torch.tensor([3, 0, 7, 10, 0, 14], dtype=torch.int32)
    c0_2d = torch.tensor(
        [
            [1, 2, 3, 4],
            [0, 0, 0, 0],
            [5, 6, 7, 8],
            [0, 9, 10, 11],
            [15, 16, 17, 18],
            [12, 13, 14, 15],
        ],
        dtype=torch.int32,
    )
    c1_2d = c0_2d + 20
    c1_2d[1] = 0
    c1_2d[3, 0] = 0
    c2_2d = c0_2d + 40
    c2_2d[1] = 0
    c2_2d[3, 0] = 0

    roff_pos = torch.zeros((32,), dtype=torch.int32)
    roff_pos[1] = 2
    roff_pos[5] = 1
    roff_pos[8] = 3
    roff_pos[12] = 0

    roff_neg = roff_pos.clone()
    roff_neg[1] = -1
    roff_neg[5] = 2
    roff_neg[8] = -2
    roff_neg[12] = -1

    bt_2d = torch.arange(
        10, 10 + num_req_rows * max_pages_per_seq, dtype=torch.int32
    ).reshape(num_req_rows, max_pages_per_seq)
    bt_1d_req_blocks = torch.arange(50, 50 + num_req_rows * 2, dtype=torch.int32)
    bt_1d_max_pages = torch.arange(80, 80 + 5 * max_pages_per_seq, dtype=torch.int32)
    return SimpleNamespace(
        max_pages_per_seq=max_pages_per_seq,
        s0=s0,
        s1=s1,
        s2=s2,
        c0_2d=c0_2d,
        c1_2d=c1_2d,
        c2_2d=c2_2d,
        roff_pos=roff_pos,
        roff_neg=roff_neg,
        bt_2d=bt_2d,
        bt_1d_req_blocks=bt_1d_req_blocks,
        bt_1d_max_pages=bt_1d_max_pages,
    )


def test_torch_and_jax_step_meta_ops_pack_bitwise_like_the_reference() -> None:
    """`pack_step_meta` over `TorchStepMetaOps` and over `JaxStepMetaOps` is
    bitwise equal to a plain-torch reference across decode / verify buckets,
    1-D and M-RoPE positions, 1-D and 2-D block tables, read offsets and 1-D /
    2-D checkpoint indices."""
    jax_ops = JaxStepMetaOps()
    g = _groups()
    max_pages_per_seq = g.max_pages_per_seq
    s0, s1, s2 = g.s0, g.s1, g.s2
    c0_2d, c1_2d, c2_2d = g.c0_2d, g.c1_2d, g.c2_2d
    roff_pos, roff_neg = g.roff_pos, g.roff_neg
    bt_2d, bt_1d_req_blocks, bt_1d_max_pages = (
        g.bt_2d,
        g.bt_1d_req_blocks,
        g.bt_1d_max_pages,
    )
    s0_j, s1_j, s2_j = (
        jnp.asarray(s0.numpy()),
        jnp.asarray(s1.numpy()),
        jnp.asarray(s2.numpy()),
    )
    c0_2d_j, c1_2d_j, c2_2d_j = (
        jnp.asarray(c0_2d.numpy()),
        jnp.asarray(c1_2d.numpy()),
        jnp.asarray(c2_2d.numpy()),
    )
    r_zero = torch.zeros((1,), dtype=torch.int32)
    r_zero_j = jnp.zeros((1,), dtype=jnp.int32)
    roff_pos_j = jnp.asarray(roff_pos.numpy())
    roff_neg_j = jnp.asarray(roff_neg.numpy())
    bt_pairs = (
        (bt_2d, jnp.asarray(bt_2d.numpy())),
        (bt_1d_req_blocks, jnp.asarray(bt_1d_req_blocks.numpy())),
        (bt_1d_max_pages, jnp.asarray(bt_1d_max_pages.numpy())),
    )

    for T in (1, 4):
        for bucket_t in (4, 8, 16):
            raw_tok_len = 12
            ids_in = torch.arange(100, 100 + raw_tok_len, dtype=torch.int32)
            ids_j = jnp.asarray(ids_in.numpy())
            pos_1d = torch.arange(200, 200 + raw_tok_len, dtype=torch.int32)
            # Distinct rows, so only row 0 (the text positions) can match.
            pos_mrope = torch.stack([pos_1d, pos_1d + 100, pos_1d + 200], dim=0)
            for pos_in, pos_j in (
                (pos_1d, jnp.asarray(pos_1d.numpy())),
                (pos_mrope, jnp.asarray(pos_mrope.numpy())),
            ):
                for bt_in, bt_j in bt_pairs:
                    for has_roff, r_in, r_j in (
                        (False, r_zero, r_zero_j),
                        (True, roff_pos, roff_pos_j),
                        (True, roff_neg, roff_neg_j),
                    ):
                        for use_ckpt_2d, c_set, c_set_j in (
                            (False, (s0, s1, s2), (s0_j, s1_j, s2_j)),
                            (True, (c0_2d, c1_2d, c2_2d), (c0_2d_j, c1_2d_j, c2_2d_j)),
                        ):
                            c0_in, c1_in, c2_in = c_set
                            c0_j, c1_j, c2_j = c_set_j
                            if T > 1 and not use_ckpt_2d:
                                with pytest.raises(
                                    ValueError,
                                    match="requires 2-D ckpt_indices with >= T=",
                                ):
                                    _pack_torch(
                                        ids_in,
                                        pos_in,
                                        bt_in,
                                        s0,
                                        c0_in,
                                        r_in,
                                        s1,
                                        c1_in,
                                        r_in,
                                        s2,
                                        c2_in,
                                        r_in,
                                        bucket_t,
                                        T,
                                        max_pages_per_seq,
                                        has_roff,
                                        use_ckpt_2d,
                                    )
                                continue
                            ref_out = _ref_pack(
                                ids_in,
                                pos_in,
                                bt_in,
                                s0,
                                c0_in,
                                r_in,
                                s1,
                                c1_in,
                                r_in,
                                s2,
                                c2_in,
                                r_in,
                                bucket_t,
                                T,
                                max_pages_per_seq,
                                has_roff,
                                use_ckpt_2d,
                            )
                            head_out = _pack_torch(
                                ids_in,
                                pos_in,
                                bt_in,
                                s0,
                                c0_in,
                                r_in,
                                s1,
                                c1_in,
                                r_in,
                                s2,
                                c2_in,
                                r_in,
                                bucket_t,
                                T,
                                max_pages_per_seq,
                                has_roff,
                                use_ckpt_2d,
                            )
                            for r_t, h_t in zip(ref_out, head_out, strict=True):
                                assert torch.equal(r_t, h_t)
                            if bucket_t == 8:
                                meta_jax = pack_step_meta(
                                    ids_j,
                                    pos_j,
                                    bt_j,
                                    (
                                        (s0_j, c0_j, r_j),
                                        (s1_j, c1_j, r_j),
                                        (s2_j, c2_j, r_j),
                                    ),
                                    bucket_t=bucket_t,
                                    tokens_per_seq=T,
                                    max_pages_per_seq=max_pages_per_seq,
                                    has_roff=has_roff,
                                    use_ckpt_2d=use_ckpt_2d,
                                    ops=jax_ops,
                                ).as_tuple()
                                for r_t, m_j in zip(ref_out, meta_jax, strict=True):
                                    assert np.array_equal(r_t.numpy(), np.asarray(m_j))

    # Extra edge cases: int64 inputs, PAD_SLOT_ID = -1 in s/c, slot beyond
    # r_raw.numel()-1, and 2-D ckpt narrower than T (shape=(6, 2) at T=4).
    s_edge = torch.tensor([1, -1, 999, 8, -1, 12], dtype=torch.int64)
    c_narrow = torch.tensor(
        [[1, 2], [-1, -1], [5, 6], [-1, 9], [15, 16], [12, 13]], dtype=torch.int64
    )
    r_edge = roff_neg.to(torch.int64)
    ids_64 = torch.arange(10, 22, dtype=torch.int64)
    pos_64 = torch.arange(30, 42, dtype=torch.int64)
    bt_64 = bt_2d.to(torch.int64)
    for T_edge, bkt_edge in ((1, 4), (4, 8)):
        if T_edge > 1:
            with pytest.raises(
                ValueError, match="requires 2-D ckpt_indices with >= T="
            ):
                _pack_torch(
                    ids_64,
                    pos_64,
                    bt_64,
                    s_edge,
                    c_narrow,
                    r_edge,
                    s_edge,
                    c_narrow,
                    r_edge,
                    s_edge,
                    c_narrow,
                    r_edge,
                    bkt_edge,
                    T_edge,
                    max_pages_per_seq,
                    True,
                    True,
                )
            continue
        ref_edge = _ref_pack(
            ids_64,
            pos_64,
            bt_64,
            s_edge,
            c_narrow,
            r_edge,
            s_edge,
            c_narrow,
            r_edge,
            s_edge,
            c_narrow,
            r_edge,
            bkt_edge,
            T_edge,
            max_pages_per_seq,
            True,
            True,
        )
        head_edge = _pack_torch(
            ids_64,
            pos_64,
            bt_64,
            s_edge,
            c_narrow,
            r_edge,
            s_edge,
            c_narrow,
            r_edge,
            s_edge,
            c_narrow,
            r_edge,
            bkt_edge,
            T_edge,
            max_pages_per_seq,
            True,
            True,
        )
        jax_edge = pack_step_meta(
            jnp.asarray(ids_64.numpy()),
            jnp.asarray(pos_64.numpy()),
            jnp.asarray(bt_64.numpy()),
            tuple(
                (
                    jnp.asarray(s_edge.numpy()),
                    jnp.asarray(c_narrow.numpy()),
                    jnp.asarray(r_edge.numpy()),
                )
                for _ in range(3)
            ),
            bucket_t=bkt_edge,
            tokens_per_seq=T_edge,
            max_pages_per_seq=max_pages_per_seq,
            has_roff=True,
            use_ckpt_2d=True,
            ops=jax_ops,
        ).as_tuple()
        for r_t, h_t, j_t in zip(ref_edge, head_edge, jax_edge, strict=True):
            assert r_t.dtype == torch.int32 and h_t.dtype == torch.int32
            assert torch.equal(r_t, h_t)
            assert np.array_equal(r_t.numpy(), np.asarray(j_t))


def test_duplicate_write_slots_checked_only_under_validate() -> None:
    """`TorchStepMetaOps` declares the `StepMetaOps` distinct-slot check, and
    `pack_step_meta` runs it only with `validate=True`."""
    assert isinstance(_TORCH_OPS, StepMetaOps)
    s = torch.tensor([1, 2], dtype=torch.int32)
    r = torch.zeros((4,), dtype=torch.int32)

    def pack(validate: bool, c_2d: torch.Tensor) -> torch.Tensor:
        return pack_step_meta(
            torch.arange(4, dtype=torch.int32),
            torch.arange(4, dtype=torch.int32),
            torch.tensor([[7], [8]], dtype=torch.int32),
            ((s, c_2d, r),),
            bucket_t=4,
            tokens_per_seq=2,
            max_pages_per_seq=1,
            has_roff=True,
            use_ckpt_2d=True,
            ops=_TORCH_OPS,
            validate=validate,
        ).ckpt_b

    c_dup = torch.tensor([[3, 3], [4, 5]], dtype=torch.int32)
    assert pack(False, c_dup)[0].tolist() == [[3, 3], [4, 5]]
    with pytest.raises(ValueError, match="2 distinct positive checkpoint slots"):
        pack(True, c_dup)
    c_ok = torch.tensor([[3, 6], [4, 5]], dtype=torch.int32)
    assert pack(True, c_ok)[0].tolist() == [[3, 6], [4, 5]]


@_BOTH_OPS
def test_validate_ignores_inactive_rows_and_rejects_non_positive_slots(
    ops: StepMetaOps,
) -> None:
    """Eager `pack_step_meta(validate=True)` over either ops: an inactive or
    padded sequence (its checkpoint row masked to `[0, 0]`, whatever its slots
    were) passes, and an active sequence with a non-positive or repeated slot
    raises, also a repeat past column 2 at T=4."""
    arr = _array_fn(ops)

    def pack(s: list[int], c: list[list[int]], bucket_t: int = 4) -> list:
        T = len(c[0])
        return np.asarray(
            pack_step_meta(
                arr(list(range(bucket_t))),
                arr(list(range(bucket_t))),
                arr([[7], [8]]),
                ((arr(s), arr(c), arr([0, 0, 0, 0])),),
                bucket_t=bucket_t,
                tokens_per_seq=T,
                max_pages_per_seq=1,
                has_roff=True,
                use_ckpt_2d=True,
                ops=ops,
                validate=True,
            ).ckpt_b
        ).tolist()

    # Sequence 1 inactive (state slot 0): its row is masked to [0, 0].
    assert pack([1, 0], [[3, 6], [4, 5]]) == [[[3, 6], [0, 0]]]
    # Also with a repeated slot: an inactive row isn't checked.
    assert pack([1, 0], [[3, 6], [4, 4]]) == [[[3, 6], [0, 0]]]
    # bucket_t=6 pads a third sequence with a [0, 0] row.
    assert pack([1, 2], [[3, 6], [4, 5]], bucket_t=6) == [[[3, 6], [4, 5], [0, 0]]]
    for bad in ([[3, 0], [4, 5]], [[3, -1], [4, 5]], [[3, 3], [4, 5]]):
        with pytest.raises(ValueError, match="2 distinct positive checkpoint slots"):
            pack([1, 2], bad)
    # T=4 (one sequence): a repeat in the last column is caught too.
    assert pack([1], [[1, 2, 3, 4]], bucket_t=4) == [[[1, 2, 3, 4]]]
    with pytest.raises(ValueError, match="4 distinct positive checkpoint slots"):
        pack([1], [[1, 2, 3, 2]], bucket_t=4)


def test_check_ckpt_write_cols_distinct_is_a_no_op_for_one_token() -> None:
    """With one token per sequence there is only one checkpoint column to
    write, so there is nothing to check (`pack_step_meta` only calls it for
    T > 1)."""
    check_ckpt_write_cols_distinct(np.array([[3, 3], [0, 9]], dtype=np.int32), 1)
    with pytest.raises(ValueError, match="2 distinct positive checkpoint slots"):
        check_ckpt_write_cols_distinct(np.array([[3, 3]], dtype=np.int32), 2)


@_BOTH_OPS
@pytest.mark.parametrize("T", [1, 2])
def test_pack_reads_state_slots_from_column_0_of_2d_state_ids(
    ops: StepMetaOps, T: int
) -> None:
    """2-D state ids (`(num_seqs, k)`) pack exactly like their column 0; the
    other columns are distinct, positive and would change every output."""
    arr = _array_fn(ops)
    s_2d = [[1, 11, 12], [2, 21, 22]]
    c = [[3, 6], [4, 5]]
    # Column 0's slots (1, 2) have read offsets; column 1's (11, 21) don't.
    roff = [0, 1, -1] + [0] * 29

    def pack(s: list) -> tuple:
        return pack_step_meta(
            arr([5, 6, 7, 8]),
            arr([10, 11, 12, 13]),
            arr([[7], [8]]),
            ((arr(s), arr(c), arr(roff)),),
            bucket_t=4,
            tokens_per_seq=T,
            max_pages_per_seq=1,
            has_roff=True,
            use_ckpt_2d=True,
            ops=ops,
        ).as_tuple()

    got, want = pack(s_2d), pack([row[0] for row in s_2d])
    for g, w in zip(got, want, strict=True):
        assert np.asarray(g).tolist() == np.asarray(w).tolist()
    # Column 1 would read other read offsets / write slots.
    other = pack([row[1] for row in s_2d])
    assert any(
        np.asarray(g).tolist() != np.asarray(o).tolist()
        for g, o in zip(got, other, strict=True)
    )


@_BOTH_OPS
@pytest.mark.parametrize("T", [1, 2])
def test_pack_without_recurrent_groups(ops: StepMetaOps, T: int) -> None:
    """No recurrent groups (attention-only): empty checkpoint / read-offset
    stacks, ids and positions unmasked, and a 1-D block table reshaped by
    `max_pages_per_seq` (there is no state-id row count to go by)."""
    arr = _array_fn(ops)
    B, nseq = 4, 4 // T
    meta = pack_step_meta(
        arr([5, 6, 7, 8]),
        arr([10, 11, 12, 13]),
        arr([20, 21, 30, 31]),
        (),
        bucket_t=B,
        tokens_per_seq=T,
        max_pages_per_seq=2,
        has_roff=True,
        use_ckpt_2d=True,
        ops=ops,
    )
    assert tuple(meta.ckpt_b.shape) == (0, nseq, 2 if T == 1 else T)
    assert tuple(meta.roff_b.shape) == (0, nseq)
    assert np.asarray(meta.ids_b).tolist() == [5, 6, 7, 8]
    assert np.asarray(meta.pos_b).tolist() == [10, 11, 12, 13]
    want_pt = [[20, 21], [30, 31]] + [[0, 0]] * (nseq - 2)
    assert np.asarray(meta.pt_b).tolist() == want_pt


def test_torch_distinct_slot_check_is_skipped_while_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While Dynamo traces (`torch.compiler.is_compiling()`), the check
    returns without reading the values (eager coverage of the branch the
    compiled test takes)."""
    dup = torch.tensor([[3, 3]], dtype=torch.int32)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    _TORCH_OPS.check_distinct_cols_2d(dup, 2)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    with pytest.raises(ValueError, match="2 distinct positive checkpoint slots"):
        _TORCH_OPS.check_distinct_cols_2d(dup, 2)


class _DeviceTensor:
    """A non-CPU tensor stand-in for `check_distinct_cols_2d`: reports a TPU
    device and hands back `host` when copied to the host."""

    def __init__(self, host: torch.Tensor) -> None:
        self.device = SimpleNamespace(type="tpu")
        self.host, self.copied = host, 0

    def detach(self) -> _DeviceTensor:
        return self

    def cpu(self) -> torch.Tensor:
        self.copied += 1
        return self.host


def test_validate_checks_a_device_tensor_on_the_host() -> None:
    """With `validate=True`, a device tensor's slots are copied to the host and
    checked, as `JaxStepMetaOps` does with device arrays (not skipped)."""
    dup = _DeviceTensor(torch.tensor([[3, 3], [4, 5]], dtype=torch.int32))
    with pytest.raises(ValueError, match="2 distinct positive checkpoint slots"):
        _TORCH_OPS.check_distinct_cols_2d(dup, 2)  # type: ignore[arg-type]
    assert dup.copied == 1
    ok = _DeviceTensor(torch.tensor([[3, 6], [4, 5]], dtype=torch.int32))
    _TORCH_OPS.check_distinct_cols_2d(ok, 2)  # type: ignore[arg-type]
    assert ok.copied == 1


def _pack_validated(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    block_tables: torch.Tensor,
    s: torch.Tensor,
    c: torch.Tensor,
    r: torch.Tensor,
) -> torch.Tensor:
    """`pack_step_meta(validate=True)` over `TorchStepMetaOps` at T=2."""
    return pack_step_meta(
        input_ids,
        positions,
        block_tables,
        ((s, c, r),),
        bucket_t=4,
        tokens_per_seq=2,
        max_pages_per_seq=1,
        has_roff=True,
        use_ckpt_2d=True,
        ops=TorchStepMetaOps(),
        validate=True,
    ).ckpt_b


def test_torch_step_meta_ops_compile_with_dynamo_fullgraph() -> None:
    """`pack_step_meta` over `TorchStepMetaOps` compiles with Dynamo
    `fullgraph=True` (no graph break) for decode (T=1, read-offset column
    gather) and verify (T=4) buckets, with 2-D and 1-D block tables, and
    matches the plain-torch reference; under `validate=True` the distinct-slot
    check is skipped while tracing, so duplicate slots don't raise."""
    torch._dynamo.reset()
    g = _groups()
    compiled = torch.compile(
        _pack_torch, backend="eager", fullgraph=True, dynamic=False
    )
    for T in (1, 4):
        for bt in (g.bt_2d, g.bt_1d_req_blocks):
            args = (
                torch.arange(10, 18, dtype=torch.int32),
                torch.arange(20, 28, dtype=torch.int32),
                bt,
                g.s0,
                g.c0_2d,
                g.roff_neg,
                g.s1,
                g.c1_2d,
                g.roff_neg,
                g.s2,
                g.c2_2d,
                g.roff_neg,
                8,
                T,
                g.max_pages_per_seq,
                True,
                True,
            )
            got = compiled(*args)
            for c_t, e_t in zip(got, _ref_pack(*args), strict=True):
                assert torch.equal(c_t, e_t), (T, bt.ndim)

    validated = torch.compile(
        _pack_validated, backend="eager", fullgraph=True, dynamic=False
    )
    c_dup = torch.tensor([[3, 3], [4, 5]], dtype=torch.int32)
    ckpt_b = validated(
        torch.arange(4, dtype=torch.int32),
        torch.arange(4, dtype=torch.int32),
        torch.tensor([[7], [8]], dtype=torch.int32),
        torch.tensor([1, 2], dtype=torch.int32),
        c_dup,
        torch.zeros((4,), dtype=torch.int32),
    )
    assert ckpt_b[0].tolist() == [[3, 3], [4, 5]]
