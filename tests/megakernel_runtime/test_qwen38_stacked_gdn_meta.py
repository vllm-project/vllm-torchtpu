# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_MK_STACKED_MAMBA_OPERANDS on the segment calls' torch side: a call
over more than KERNEL_ROWS rows hands each chunk the stacks' request columns, the
same ids the per-layer operands' chunks carry, and the head groups get their own
kinds."""

import types

import torch

from vllm_torchtpu.megakernel_runtime import qwen38_driver as drv


def _kind(stack_rows, pre_blocks=False):
    kind = object.__new__(drv._SegmentKind)
    kind.head, kind.has_gdn, kind.stack_rows = True, True, stack_rows
    kind.pre_blocks = pre_blocks
    calls = []

    def callable_for(b):
        def call(h, *rest):
            calls.append((b, rest))
            return h, rest[0]  # (residual, pool)

        return call

    kind.callable_for = callable_for
    return kind, calls


def test_chunked_stacks_carry_the_per_layer_chunks():
    rows, G, n = (3, 1), 5, 48  # 192 rows: three 64-row chunks
    B = n * drv.T_VERIFY
    st = torch.arange(G * n, dtype=torch.int32).reshape(G, n)
    ck = torch.arange(G * n * 4, dtype=torch.int32).reshape(G, n, 4)
    off = torch.arange(100, dtype=torch.int32)
    qsl = torch.arange(n + 1, dtype=torch.int32) * drv.T_VERIFY
    seq = torch.arange(n, dtype=torch.int32) + 7
    hidden, pool = torch.zeros(B, 8), torch.zeros(3)
    per_layer = [x for r in rows for x in (st[r], off, ck[r], qsl, seq)]

    k_per, calls_per = _kind(None)
    k_stk, calls_stk = _kind(rows)
    k_per._chunked(hidden, None, [], [pool, *per_layer], B)
    k_stk._chunked(hidden, None, [], [pool, st, off, ck, qsl, seq], B)
    assert len(calls_per) == len(calls_stk) == B // drv.KERNEL_ROWS
    for (b0, io_per), (b1, io_stk) in zip(calls_per, calls_stk, strict=True):
        assert b0 == b1
        _, st_c, off_c, ck_c, qsl_c, seq_c = io_stk
        for o, r in enumerate(rows):
            want = io_per[1 + 5 * o : 6 + 5 * o]
            got = (st_c[r], off_c, ck_c[r], qsl_c, seq_c)
            for a, b in zip(want, got, strict=True):
                assert torch.equal(a, b)


def test_chunked_block_ids_carry_their_request_columns():
    """GdnPrepKind's block ids ([layers, requests, ...]) chunk by request."""
    n = 48
    B = n * drv.T_VERIFY
    rb = torch.arange(2 * n, dtype=torch.int32).reshape(2, n)
    wb = torch.arange(2 * n * 4, dtype=torch.int32).reshape(2, n, 4)
    hi = rb % 2
    kind, calls = _kind(None, pre_blocks=True)
    kind._chunked(torch.zeros(B, 8), None, [], [torch.zeros(3), rb, wb, hi], B)
    for i, (b, io) in enumerate(calls):
        s0 = i * drv.KERNEL_ROWS // drv.T_VERIFY
        ns = b // drv.T_VERIFY
        for got, full in zip(io[1:], (rb, wb, hi), strict=True):
            assert torch.equal(got, full[:, s0 : s0 + ns])


def test_head_groups_get_kinds_keyed_by_their_stack_rows():
    seg = object.__new__(drv.Qwen38Segments)
    object.__setattr__(seg, "_shared", None)
    seg.g = types.SimpleNamespace(L=8, att_every=4)
    seg.n_seg, seg.head_groups = 2, [[0], [1, 2]]
    seg.gdn_rows = None
    assert seg._kind_key([0], True) == (1, True, None, False)
    seg.gdn_rows = {(0,): (0,), (1, 2): (1, 2)}
    assert seg._kind_key([0], True) == (1, True, (0,), False)
    assert seg._kind_key([1, 2], True, True) == (2, True, (1, 2), True)
