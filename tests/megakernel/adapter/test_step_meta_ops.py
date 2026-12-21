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
from vllm_torchtpu.megakernel.core import MegakernelConfigError
from vllm_torchtpu.megakernel.core.runtime import (
    JaxStepMetaOps,
    StepMetaOps,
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
    c0: torch.Tensor | None,
    r0: torch.Tensor | None,
    s1: torch.Tensor,
    c1: torch.Tensor | None,
    r1: torch.Tensor | None,
    s2: torch.Tensor,
    c2: torch.Tensor | None,
    r2: torch.Tensor | None,
    bucket_t: int,
    tokens_per_seq: int,
    max_pages_per_seq: int,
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
        ops=_TORCH_OPS,
    ).as_tuple()


def _ref_pack(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    block_tables: torch.Tensor,
    s0: torch.Tensor,
    c0: torch.Tensor | None,
    r0: torch.Tensor | None,
    s1: torch.Tensor,
    c1: torch.Tensor | None,
    r1: torch.Tensor | None,
    s2: torch.Tensor,
    c2: torch.Tensor | None,
    r2: torch.Tensor | None,
    bucket_t: int,
    tokens_per_seq: int,
    max_pages_per_seq: int,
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

    assert block_tables.ndim == 2
    pt_b = _sp_2d(block_tables, nseq_bkt, max_pages_per_seq).to(torch.int32)

    ckpt_rows: list[torch.Tensor] = []
    roff_rows: list[torch.Tensor] = []
    for s_raw, c_raw, r_raw in ((s0, c0, r0), (s1, c1, r1), (s2, c2, r2)):
        s_b = (
            _sp_1d(s_raw[:, 0], nseq_bkt).to(torch.int32)
            if s_raw.ndim == 2
            else _sp_1d(s_raw, nseq_bkt).to(torch.int32)
        )
        if r_raw is not None:
            s_idx = s_b.to(torch.long).clamp(min=0, max=r_raw.numel() - 1)
            roff_g = r_raw.reshape(-1)[s_idx].to(torch.int32)
        else:
            roff_g = torch.zeros_like(s_b)

        if T > 1:
            assert c_raw is not None and c_raw.ndim == 2 and c_raw.shape[1] >= T
            ckpt_g = _sp_2d(c_raw, nseq_bkt, T).to(torch.int32)
        else:
            if (
                r_raw is not None
                and c_raw is not None
                and c_raw.ndim == 2
                and c_raw.shape[1] > 1
            ):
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
    2-D block tables, shared by the parity and the compile tests."""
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
    bt_2d_narrow = torch.arange(50, 50 + num_req_rows * 2, dtype=torch.int32).reshape(
        num_req_rows, 2
    )
    bt_2d_short = torch.arange(
        80, 80 + 5 * max_pages_per_seq, dtype=torch.int32
    ).reshape(5, max_pages_per_seq)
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
        bt_2d_narrow=bt_2d_narrow,
        bt_2d_short=bt_2d_short,
    )


def test_torch_and_jax_step_meta_ops_pack_bitwise_like_the_reference() -> None:
    """`pack_step_meta` over `TorchStepMetaOps` and over `JaxStepMetaOps` is
    bitwise equal to a plain-torch reference across decode / verify buckets,
    1-D and M-RoPE positions, 2-D block tables of varied shapes, optional read
    offsets, and None / 1-D / 2-D checkpoint indices."""
    assert isinstance(_TORCH_OPS, StepMetaOps)
    jax_ops = JaxStepMetaOps()
    g = _groups()
    max_pages_per_seq = g.max_pages_per_seq
    s0, s1, s2 = g.s0, g.s1, g.s2
    c0_2d, c1_2d, c2_2d = g.c0_2d, g.c1_2d, g.c2_2d
    roff_pos, roff_neg = g.roff_pos, g.roff_neg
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
    roff_pos_j = jnp.asarray(roff_pos.numpy())
    roff_neg_j = jnp.asarray(roff_neg.numpy())
    bt_pairs = (
        (g.bt_2d, jnp.asarray(g.bt_2d.numpy())),
        (g.bt_2d_narrow, jnp.asarray(g.bt_2d_narrow.numpy())),
        (g.bt_2d_short, jnp.asarray(g.bt_2d_short.numpy())),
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
                    for r_in, r_j in (
                        (None, None),
                        (roff_pos, roff_pos_j),
                        (roff_neg, roff_neg_j),
                    ):
                        for c_set, c_set_j in (
                            ((None, None, None), (None, None, None)),
                            ((s0, s1, s2), (s0_j, s1_j, s2_j)),
                            ((c0_2d, c1_2d, c2_2d), (c0_2d_j, c1_2d_j, c2_2d_j)),
                        ):
                            c0_in, c1_in, c2_in = c_set
                            c0_j, c1_j, c2_j = c_set_j
                            has_2d_ckpt = (
                                c0_in is not None
                                and c0_in.ndim == 2
                                and c0_in.shape[1] >= T
                            )
                            if T > 1 and not has_2d_ckpt:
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
    bt_64 = g.bt_2d.to(torch.int64)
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
            ops=jax_ops,
        ).as_tuple()
        for r_t, h_t, j_t in zip(ref_edge, head_edge, jax_edge, strict=True):
            assert r_t.dtype == torch.int32 and h_t.dtype == torch.int32
            assert torch.equal(r_t, h_t)
            assert np.array_equal(r_t.numpy(), np.asarray(j_t))


@_BOTH_OPS
def test_pack_derives_roff_and_ckpt_2d_per_group(ops: StepMetaOps) -> None:
    """`pack_step_meta` derives read-offset lookup and 2-D checkpoint window
    handling independently per recurrent group from `r_raw is not None` and
    `c_raw`'s shape."""
    arr = _array_fn(ops)
    roff = [0, 2, -1, -2, 1] + [0] * 11
    c_2d = [[10, 11, 12, 13], [20, 21, 22, 23]]
    c_1col = [[30], [40]]

    # T=1: group 0 gathers via r_raw from 2-D c_raw; group 1 has r_raw=None so
    # 2-D c_raw is not gathered and read_col=s; group 2 has r_raw with 1-col
    # c_raw so read_col=s while negative roff is preserved.
    meta_t1 = pack_step_meta(
        arr([5, 6]),
        arr([10, 11]),
        arr([[7], [8]]),
        (
            (arr([1, 2]), arr(c_2d), arr(roff)),
            (arr([3, 4]), arr(c_2d), None),
            (arr([3, 4]), arr(c_1col), arr(roff)),
        ),
        bucket_t=2,
        tokens_per_seq=1,
        max_pages_per_seq=1,
        ops=ops,
    )
    assert np.asarray(meta_t1.ckpt_b).tolist() == [
        [[12, 1], [20, 2]],
        [[3, 3], [4, 4]],
        [[3, 3], [4, 4]],
    ]
    assert np.asarray(meta_t1.roff_b).tolist() == [
        [0, -1],
        [0, 0],
        [-2, 0],
    ]

    # T=2: group 0 uses r_raw while group 1 has r_raw=None.
    meta_t2 = pack_step_meta(
        arr([5, 6, 7, 8]),
        arr([10, 11, 12, 13]),
        arr([[7], [8]]),
        (
            (arr([1, 2]), arr([[10, 11], [20, 21]]), arr(roff)),
            (arr([3, 4]), arr([[30, 31], [40, 41]]), None),
        ),
        bucket_t=4,
        tokens_per_seq=2,
        max_pages_per_seq=1,
        ops=ops,
    )
    assert np.asarray(meta_t2.ckpt_b).tolist() == [
        [[10, 11], [20, 21]],
        [[30, 31], [40, 41]],
    ]
    assert np.asarray(meta_t2.roff_b).tolist() == [
        [2, -1],
        [0, 0],
    ]


@_BOTH_OPS
def test_pack_rejects_non_positive_dims_and_non_2d_block_tables(
    ops: StepMetaOps,
) -> None:
    """`pack_step_meta` rejects `T <= 0`, `B <= 0`, non-divisible `B % T`, and
    non-2-D `block_tables` (both with and without recurrent groups)."""
    arr = _array_fn(ops)
    ids = arr([1, 2, 3, 4])
    pos = arr([10, 11, 12, 13])
    bt_2d = arr([[7, 8], [9, 10]])
    group = ((arr([1, 2]), arr([[3, 4], [5, 6]]), None),)

    for bad_t in (0, -1, -2):
        with pytest.raises(MegakernelConfigError, match="tokens_per_seq must be > 0"):
            pack_step_meta(
                ids,
                pos,
                bt_2d,
                group,
                bucket_t=4,
                tokens_per_seq=bad_t,
                max_pages_per_seq=2,
                ops=ops,
            )

    for bad_b in (0, -1, -4):
        with pytest.raises(MegakernelConfigError, match="bucket_t must be > 0"):
            pack_step_meta(
                ids,
                pos,
                bt_2d,
                group,
                bucket_t=bad_b,
                tokens_per_seq=1,
                max_pages_per_seq=2,
                ops=ops,
            )

    with pytest.raises(ValueError, match="divisible"):
        pack_step_meta(
            ids,
            pos,
            bt_2d,
            group,
            bucket_t=5,
            tokens_per_seq=2,
            max_pages_per_seq=2,
            ops=ops,
        )

    for bad_bt in (arr([7, 8, 9, 10]), arr([[[7], [8]], [[9], [10]]])):
        for groups in (group, ()):
            with pytest.raises(ValueError, match="2-D block_tables"):
                pack_step_meta(
                    ids,
                    pos,
                    bad_bt,
                    groups,
                    bucket_t=4,
                    tokens_per_seq=2,
                    max_pages_per_seq=2,
                    ops=ops,
                )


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
@pytest.mark.parametrize("T", [1, 4])
def test_pack_without_recurrent_groups(ops: StepMetaOps, T: int) -> None:
    """No recurrent groups (attention-only): empty checkpoint / read-offset
    stacks sized `(0, B // T, 2 if T == 1 else T)` and `(0, B // T)`, ids and
    positions unmasked, and 2-D `block_tables` sliced/padded to `B // T`."""
    arr = _array_fn(ops)
    B = 8
    nseq = B // T
    meta = pack_step_meta(
        arr([5, 6, 7, 8, 9, 10, 11, 12]),
        arr([10, 11, 12, 13, 14, 15, 16, 17]),
        arr([[20, 21], [30, 31]]),
        (),
        bucket_t=B,
        tokens_per_seq=T,
        max_pages_per_seq=2,
        ops=ops,
    )
    assert tuple(meta.ckpt_b.shape) == (0, nseq, 2 if T == 1 else T)
    assert tuple(meta.roff_b.shape) == (0, nseq)
    assert np.asarray(meta.ids_b).tolist() == [5, 6, 7, 8, 9, 10, 11, 12]
    assert np.asarray(meta.pos_b).tolist() == [10, 11, 12, 13, 14, 15, 16, 17]
    want_pt = [[20, 21], [30, 31]] + [[0, 0]] * (nseq - 2)
    assert np.asarray(meta.pt_b).tolist() == want_pt


def test_torch_step_meta_ops_compile_with_dynamo_fullgraph() -> None:
    """`pack_step_meta` over `TorchStepMetaOps` compiles with Dynamo
    `fullgraph=True` (no graph break) for decode (T=1, read-offset column
    gather) and verify (T=4) buckets, with full and narrow 2-D block tables,
    and matches the plain-torch reference."""
    torch._dynamo.reset()
    g = _groups()
    compiled = torch.compile(
        _pack_torch, backend="eager", fullgraph=True, dynamic=False
    )
    for T in (1, 4):
        for bt in (g.bt_2d, g.bt_2d_narrow):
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
            )
            got = compiled(*args)
            for c_t, e_t in zip(got, _ref_pack(*args), strict=True):
                assert torch.equal(c_t, e_t), (T, tuple(bt.shape))
