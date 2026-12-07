# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for HostRowChannel tickets, zero-edge ordering, and Engram prefetch."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import pytest
import torch

from vllm_torchtpu.kernels.host_row_channel import (
    ROW_BYTES,
    ROW_WORDS,
    extract_order_signal,
    order_after,
)
from vllm_torchtpu.layers.adapter.custom_ops.host_row_channel_op import (
    HostRowChannel,
    load_host_row_library,
)
from vllm_torchtpu.models.vllm.deepseek_v41.common.engram import Engram

pytestmark = pytest.mark.cpu_test


@pytest.fixture(scope="module", autouse=True)
def _cleanup_native_workers():
    yield
    load_host_row_library().StopAllHostRowWorkers()


def _make_int32_table(num_rows: int, salt: int = 0) -> torch.Tensor:
    rows = torch.arange(num_rows, dtype=torch.int32).unsqueeze(1)
    cols = torch.arange(ROW_WORDS, dtype=torch.int32).unsqueeze(0)
    return ((rows * 1315423911) ^ (cols * 2654435761) ^ salt).contiguous()


def _make_fp8_table_and_scales(
    num_rows: int, block_size: int, seed: int = 7
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Avoid FP8 E4M3fn NaN byte 0x7F / 0xFF so every table entry is finite.
    raw_u8 = torch.randint(0, 120, (num_rows, ROW_BYTES), generator=gen).to(torch.uint8)
    weight = raw_u8.view(torch.float8_e4m3fn)
    scales = torch.randint(
        120, 134, (num_rows, ROW_BYTES // block_size), generator=gen
    ).to(torch.uint8)
    return weight, scales


def _make_host_engram(
    weight: torch.Tensor,
    scales: torch.Tensor,
    *,
    max_tokens: int,
    n_hash_cols: int,
    head_start: int = 0,
    part_n_hash_cols: int | None = None,
    vocab_start_idx: int = 0,
    padded_num_embeddings: int | None = None,
    layer_hash_index: int = 0,
) -> Engram:
    local_heads = n_hash_cols if part_n_hash_cols is None else part_n_hash_cols
    block_size = ROW_BYTES // int(scales.shape[1])
    engram = object.__new__(Engram)
    torch.nn.Module.__init__(engram)
    engram.layer_hash_index = layer_hash_index
    engram.use_sequence_parallel = False
    engram.embed_tokens = SimpleNamespace(  # type: ignore[assignment]
        host_offload=True,
        cpu_offload=False,
        n_hash_cols=n_hash_cols,
        head_start=head_start,
        part_n_hash_cols=local_heads,
        vocab_start_idx=vocab_start_idx,
        max_shard_embeddings=padded_num_embeddings,
        dp_size=1,
        tp_size=1,
        block_size=block_size,
        _storage=lambda: (
            SimpleNamespace(data=weight),
            SimpleNamespace(data=scales),
        ),
    )
    engram.q_weight = torch.nn.Parameter(
        torch.zeros((1, 16), dtype=torch.bfloat16), requires_grad=False
    )
    engram._host_max_tokens = max_tokens
    engram._uses_hbm = False
    engram._host_channel = None
    engram._host_prefetch = None
    assert engram.publish_host_table(device="cpu", rank=0)
    return engram


def _reference_lookup(
    weight: torch.Tensor,
    scales: torch.Tensor,
    hashes: torch.Tensor,
    *,
    n_hash_cols: int,
    head_start: int,
    part_n_hash_cols: int,
    vocab_start_idx: int,
) -> torch.Tensor:
    block_size = ROW_BYTES // scales.shape[1]
    heads = torch.arange(part_n_hash_cols, dtype=torch.int64) + head_start
    selected = hashes[:, heads.clamp(max=n_hash_cols - 1)].to(torch.int64)
    valid = (
        (heads < n_hash_cols).unsqueeze(0)
        & (selected >= vocab_start_idx)
        & (selected < vocab_start_idx + weight.shape[0])
    )
    clamped = (selected - vocab_start_idx).clamp(0, weight.shape[0] - 1)
    vals = weight[clamped].float()
    scale_pow = (
        (scales[clamped].float() - 127.0).exp2().repeat_interleave(block_size, dim=-1)
    )
    return (vals * scale_pow).masked_fill(~valid.unsqueeze(-1), 0.0).to(torch.bfloat16)


@pytest.mark.parametrize("request_rows", [0, 1, 3, 4, 17, 128])
def test_host_row_channel_ticket_roundtrip(request_rows: int) -> None:
    table = _make_int32_table(256, salt=0x1234)
    channel = HostRowChannel(
        table.view(torch.uint8), max_rows=128, device="cpu", rank=0
    )
    try:
        gen = torch.Generator(device="cpu").manual_seed(42 + request_rows)
        row_ids = torch.randint(0, 256, (request_rows,), generator=gen).to(torch.int32)
        hidden = torch.linspace(-1.0, 1.0, 32, dtype=torch.bfloat16).reshape(4, 8)

        issued, h1 = channel.issue(row_ids, before=hidden)
        transferring, h2 = issued.start_h2d(after=h1)
        gathered, h3 = transferring.wait(after=h2)

        assert torch.equal(h1, hidden)
        assert torch.equal(h2, hidden)
        assert torch.equal(h3, hidden)
        expected = table[row_ids.to(torch.int64)]
        assert gathered.shape == (request_rows, ROW_WORDS)
        assert torch.equal(gathered, expected)
        assert channel.invalid_request_count == 0
    finally:
        channel.close()


@pytest.mark.parametrize("bad_index", [-1, 64])
def test_host_row_channel_rejects_oob_with_zeros(bad_index: int) -> None:
    table = _make_int32_table(64, salt=0x99)
    channel = HostRowChannel(table.view(torch.uint8), max_rows=16, device="cpu", rank=0)
    try:
        # Populate staging with non-zero rows first so stale data would be visible.
        valid_ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
        hidden = torch.ones((2, 4), dtype=torch.float32)
        t0, hidden = channel.issue(valid_ids, before=hidden)
        t1, hidden = t0.start_h2d(after=hidden)
        warm, _ = t1.wait(after=hidden)
        assert bool((warm != 0).any())

        bad_ids = torch.tensor([1, bad_index, 3, 4], dtype=torch.int32)
        b0, hidden = channel.issue(bad_ids, before=hidden)
        b1, hidden = b0.start_h2d(after=hidden)
        zeroed, _ = b1.wait(after=hidden)
        assert channel.invalid_request_count == 1
        assert torch.equal(zeroed, torch.zeros_like(warm))
    finally:
        channel.close()


def test_multi_channel_round_robin_on_one_rank() -> None:
    table_a = _make_int32_table(128, salt=0xA1)
    table_b = _make_int32_table(128, salt=0xB2)
    ch_a = HostRowChannel(table_a.view(torch.uint8), max_rows=32, device="cpu", rank=1)
    ch_b = HostRowChannel(table_b.view(torch.uint8), max_rows=32, device="cpu", rank=1)
    try:
        ids_a = torch.tensor([0, 15, 63, 127, 9], dtype=torch.int32)
        ids_b = torch.tensor([127, 3, 19, 88, 42, 7, 1], dtype=torch.int32)
        hidden = torch.ones((4, 4), dtype=torch.bfloat16)

        ia, hidden = ch_a.issue(ids_a, before=hidden)
        ib, hidden = ch_b.issue(ids_b, before=hidden)
        ta, hidden = ia.start_h2d(after=hidden)
        tb, hidden = ib.start_h2d(after=hidden)
        out_a, hidden = ta.wait(after=hidden)
        out_b, _ = tb.wait(after=hidden)

        assert torch.equal(out_a, table_a[ids_a.to(torch.int64)])
        assert torch.equal(out_b, table_b[ids_b.to(torch.int64)])
    finally:
        ch_a.close()
        ch_b.close()


def test_zero_order_edge_has_no_optimization_barrier() -> None:
    @jax.jit
    def chained(x: jax.Array, receipt: jax.Array, czero: jax.Array):
        x = order_after(x, receipt[0], czero)
        y = x * jnp.bfloat16(2.0)
        sig = extract_order_signal(y, czero)
        return y, receipt.at[1].set(sig)

    x_in = jnp.ones((4, 8), dtype=jnp.bfloat16)
    rec_in = jnp.array([7, 0], dtype=jnp.int32)
    zero_in = jnp.int32(0)

    hlo_text = chained.lower(x_in, rec_in, zero_in).as_text()
    assert "opt-barrier" not in hlo_text
    assert "optimization_barrier" not in hlo_text

    y_out, rec_out = chained(x_in, rec_in, zero_in)
    assert jnp.array_equal(y_out, jnp.full((4, 8), 2.0, dtype=jnp.bfloat16))
    assert int(rec_out[1]) == 0


@pytest.mark.parametrize(
    ("block_size", "n_hash_cols", "head_start", "part_n_hash_cols", "vocab_start"),
    [
        (32, 8, 0, 8, 0),
        (32, 8, 3, 3, 100),
        (64, 6, 4, 4, 50),
    ],
)
def test_host_engram_prefetch_matches_reference_dequant(
    block_size: int,
    n_hash_cols: int,
    head_start: int,
    part_n_hash_cols: int,
    vocab_start: int,
) -> None:
    weight, scales = _make_fp8_table_and_scales(128, block_size=block_size)
    engram = _make_host_engram(
        weight,
        scales,
        max_tokens=16,
        n_hash_cols=n_hash_cols,
        head_start=head_start,
        part_n_hash_cols=part_n_hash_cols,
        vocab_start_idx=vocab_start,
    )
    try:
        gen = torch.Generator(device="cpu").manual_seed(99 + block_size)
        hashes = torch.randint(
            vocab_start - 20,
            vocab_start + 150,
            (9, n_hash_cols),
            generator=gen,
        ).to(torch.int32)
        hidden = torch.randn((9, 16), dtype=torch.bfloat16)

        hidden = engram.prefetch_host(hashes, before=hidden)
        hidden = engram.prefetch_h2d(after=hidden)
        actual, _ = engram._finish_host_prefetch(after=hidden)

        expected = _reference_lookup(
            weight,
            scales,
            hashes,
            n_hash_cols=n_hash_cols,
            head_start=head_start,
            part_n_hash_cols=part_n_hash_cols,
            vocab_start_idx=vocab_start,
        )
        assert torch.equal(actual, expected)
    finally:
        engram.close_host_channel()


@pytest.mark.parametrize("use_attn_hook", [True, False])
def test_multilayer_early_issue_and_h2d_split(use_attn_hook: bool) -> None:
    w1, s1 = _make_fp8_table_and_scales(80, block_size=32, seed=31)
    w14, s14 = _make_fp8_table_and_scales(80, block_size=32, seed=37)
    e1 = _make_host_engram(w1, s1, max_tokens=8, n_hash_cols=4, layer_hash_index=0)
    e14 = _make_host_engram(w14, s14, max_tokens=8, n_hash_cols=4, layer_hash_index=1)
    try:
        host_engrams = {1: e1, 14: e14}
        attn0 = torch.nn.Identity()
        if use_attn_hook:

            def _advance_h2d(_mod, _inp, output):
                if e1.has_issued_host_prefetch and isinstance(output, torch.Tensor):
                    return e1.prefetch_h2d(after=output)
                return output

            attn0.register_forward_hook(_advance_h2d)

        gen = torch.Generator(device="cpu").manual_seed(777)
        engram_hashes = torch.randint(0, 80, (5, 2, 4), generator=gen).to(torch.int32)
        hidden = torch.randn((5, 16), dtype=torch.bfloat16)

        # Issue both Host gathers at L0 entry; launch L14 H2D early at L2.
        for target_idx in sorted(host_engrams):
            eng = host_engrams[target_idx]
            hidden = eng.prefetch_host(
                engram_hashes[:, eng.layer_hash_index], before=hidden
            )

        consumed: dict[int, torch.Tensor] = {}
        for idx in range(16):
            if idx == 2 and e14.has_issued_host_prefetch:
                hidden = e14.prefetch_h2d(after=hidden)
            if idx == 1 and e1.has_issued_host_prefetch:
                hidden = e1.prefetch_h2d(after=hidden)
            if idx == 0:
                hidden = attn0(hidden)
            if idx in host_engrams:
                rows, hidden = host_engrams[idx]._finish_host_prefetch(after=hidden)
                consumed[idx] = rows

        assert not any(e.has_pending_host_prefetch for e in host_engrams.values())
        assert set(consumed) == {1, 14}
        ref1 = _reference_lookup(
            w1,
            s1,
            engram_hashes[:, 0],
            n_hash_cols=4,
            head_start=0,
            part_n_hash_cols=4,
            vocab_start_idx=0,
        )
        ref14 = _reference_lookup(
            w14,
            s14,
            engram_hashes[:, 1],
            n_hash_cols=4,
            head_start=0,
            part_n_hash_cols=4,
            vocab_start_idx=0,
        )
        assert torch.equal(consumed[1], ref1)
        assert torch.equal(consumed[14], ref14)
    finally:
        e1.close_host_channel()
        e14.close_host_channel()


def test_engram_prefetch_fail_fast_guards() -> None:
    w, s = _make_fp8_table_and_scales(32, block_size=32, seed=5)
    engram = _make_host_engram(w, s, max_tokens=4, n_hash_cols=2)
    try:
        hashes = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
        hidden = torch.zeros((2, 8), dtype=torch.bfloat16)

        with pytest.raises(RuntimeError, match="before prefetch_host"):
            engram._finish_host_prefetch(after=hidden)

        hidden = engram.prefetch_host(hashes, before=hidden)
        with pytest.raises(RuntimeError, match="already pending"):
            engram.prefetch_host(hashes, before=hidden)

        hidden = engram.prefetch_h2d(after=hidden)
        with pytest.raises(RuntimeError, match="more than once"):
            engram.prefetch_h2d(after=hidden)

        _, hidden = engram._finish_host_prefetch(after=hidden)
        assert not engram.has_pending_host_prefetch
    finally:
        engram.close_host_channel()


def test_dynamo_dynamic_capture_and_dp_fingerprint_parity() -> None:
    """Verify TPU custom-op path traces with 0 graph breaks under dynamic=True
    and produces identical _graph_fingerprint across uneven DP head shards."""
    from torch_tpu._internal.compile import _backend

    from vllm_torchtpu.compilation.tpu_compiler import _graph_fingerprint
    from vllm_torchtpu.layers.adapter.custom_ops.host_row_channel_op import (
        _initialize_tpu_ops,
    )

    _initialize_tpu_ops()

    class _PipelineHarness(torch.nn.Module):
        def __init__(
            self,
            *,
            num_rows: int,
            padded_rows: int,
            head_start: int,
            vocab_start: int,
        ) -> None:
            super().__init__()
            w, s = _make_fp8_table_and_scales(num_rows, block_size=32, seed=51)
            self.engram = _make_host_engram(
                w,
                s,
                max_tokens=32,
                n_hash_cols=8,
                head_start=head_start,
                part_n_hash_cols=1,
                vocab_start_idx=vocab_start,
                padded_num_embeddings=padded_rows,
            )
            # Route issue / start_h2d / await_h2d through the TPU custom ops
            # rather than the eager CPU ctypes fallback during Dynamo tracing.
            assert self.engram._host_channel is not None
            self.engram._host_channel.target_device = torch.device("meta")
            self.attn0 = torch.nn.Identity()

            def _advance_h2d(_mod, _inp, output):
                if self.engram.has_issued_host_prefetch:
                    return self.engram.prefetch_h2d(after=output)
                return output

            self.attn0.register_forward_hook(_advance_h2d)

        def forward(
            self, hidden: torch.Tensor, hashes: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            hidden = self.engram.prefetch_host(hashes, before=hidden)
            hidden = self.attn0(hidden)
            rows, hidden = self.engram._finish_host_prefetch(after=hidden)
            return rows, hidden

    rank0 = _PipelineHarness(num_rows=97, padded_rows=103, head_start=0, vocab_start=0)
    rank1 = _PipelineHarness(
        num_rows=103, padded_rows=103, head_start=1, vocab_start=97
    )
    try:
        captured: dict[str, list[tuple[torch.fx.GraphModule, list[torch.Tensor]]]] = {
            "rank0": [],
            "rank1": [],
        }

        def make_backend(tag: str):
            def _backend_fn(gm: torch.fx.GraphModule, example_inputs: list[Any]):
                _backend._mark_pinned_host_inputs(gm, example_inputs)
                concrete_inputs = [
                    v.node.hint if isinstance(v, torch.SymInt) else v
                    for v in example_inputs
                ]
                fp = _graph_fingerprint(gm, concrete_inputs)
                assert fp is not None, "Graph fingerprint must not be None"
                captured[tag].append((gm, concrete_inputs))
                return lambda *args: (
                    torch.zeros((hashes_holder[0], 1, ROW_BYTES), dtype=torch.bfloat16),
                    torch.zeros((hashes_holder[0], 16), dtype=torch.bfloat16),
                )

            return _backend_fn

        hashes_holder = [6]
        torch._dynamo.reset()
        c0 = torch.compile(
            rank0, backend=make_backend("rank0"), dynamic=True, fullgraph=True
        )
        for tok in (6, 16):
            hashes_holder[0] = tok
            h_in = torch.ones((tok, 16), dtype=torch.bfloat16)
            ids_in = torch.zeros((tok, 8), dtype=torch.int32)
            out_rows, out_h = c0(h_in, ids_in)
            assert out_rows.shape == (tok, 1, ROW_BYTES)
            assert out_h.shape == (tok, 16)
            assert not rank0.engram.has_pending_host_prefetch

        assert len(captured["rank0"]) == 1

        torch._dynamo.reset()
        c1 = torch.compile(
            rank1, backend=make_backend("rank1"), dynamic=True, fullgraph=True
        )
        hashes_holder[0] = 6
        c1(
            torch.ones((6, 16), dtype=torch.bfloat16),
            torch.zeros((6, 8), dtype=torch.int32),
        )
        assert len(captured["rank1"]) == 1
        assert not rank1.engram.has_pending_host_prefetch

        gm0, in0 = captured["rank0"][0]
        gm1, in1 = captured["rank1"][0]
        assert _graph_fingerprint(gm0, in0) == _graph_fingerprint(gm1, in1)
    finally:
        rank0.engram.close_host_channel()
        rank1.engram.close_host_channel()
