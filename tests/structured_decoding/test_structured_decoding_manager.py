# Copyright 2025 Google LLC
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
import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.structured_decoding import StructuredDecodingManager

VOCAB_SIZE = 64  # 2 packed int32 words per bitmask row.
ALLOW_ALL = -1  # All 32 bits set.
BLOCK_ALL = 0


def make_manager(
    vocab_size: int = VOCAB_SIZE,
    max_num_reqs: int = 8,
    req_id_to_index: dict[str, int] | None = None,
    num_spec_tokens: int | None = None,
    num_tokens_paddings: list[int] | None = None,
    pcp_enabled: bool = False,
    mtp_enabled: bool = False,
    device: torch.device | str = "cpu",
):
    speculative_config = (
        SimpleNamespace(num_speculative_tokens=num_spec_tokens)
        if num_spec_tokens is not None
        else None
    )
    runner = SimpleNamespace(
        vocab_size=vocab_size,
        max_num_reqs=max_num_reqs,
        device=torch.device(device),
        input_batch=SimpleNamespace(req_id_to_index=req_id_to_index or {}),
        speculative_config=speculative_config,
        num_tokens_paddings=num_tokens_paddings or [16, 32, 64],
        _pcp_enabled=pcp_enabled,
        _mtp_enabled=mtp_enabled,
        _mtp_prefill_only=pcp_enabled and mtp_enabled,
    )
    return StructuredDecodingManager(runner)


def make_grammar_output(
    req_ids: list[str],
    rows: list[list[int]],
):
    return SimpleNamespace(
        structured_output_request_ids=req_ids,
        grammar_bitmask=np.array(rows, dtype=np.int32),
    )


def reference_apply_bitmask(
    logits: torch.Tensor, bitmask: torch.Tensor, vocab_size: int
) -> torch.Tensor:
    """Per-bit reference for the vectorized unpack."""
    out = logits.clone()
    for row in range(logits.shape[0]):
        for token in range(vocab_size):
            word = int(bitmask[row, token // 32])
            if not (word >> (token % 32)) & 1:
                out[row, token] = float("-inf")
    return out


class TestPrepareStructuredDecodingInput:
    def test_scatter_mixed_batch(self):
        # 3 requests; req0 and req2 are structured, req1 is not.
        manager = make_manager(req_id_to_index={"req0": 0, "req1": 1, "req2": 2})
        grammar_output = make_grammar_output(
            ["req0", "req2"],
            [[ALLOW_ALL, BLOCK_ALL], [BLOCK_ALL, ALLOW_ALL]],
        )
        logits = torch.zeros(4, VOCAB_SIZE)  # Padded to 4 rows.

        require, bitmask, arange = manager.prepare_structured_decoding_input(
            logits, grammar_output, cur_start_idx=0, cur_end_idx=3
        )

        assert require.shape == (4, 1)
        assert bitmask.shape == (4, 2)
        assert require[:, 0].tolist() == [True, False, True, False]
        assert bitmask[0].tolist() == [ALLOW_ALL, BLOCK_ALL]
        assert bitmask[1].tolist() == [0, 0]
        assert bitmask[2].tolist() == [BLOCK_ALL, ALLOW_ALL]
        assert arange.tolist() == list(range(32))

    def test_second_chunk_uses_local_rows(self):
        # Chunk 2 covers batch rows [2, 4): its structured request (global
        # row 3) must land on local row 1, and chunk 1's rows must not
        # leak in.
        manager = make_manager(
            req_id_to_index={"req0": 0, "req1": 1, "req2": 2, "req3": 3}
        )
        grammar_output = make_grammar_output(
            ["req0", "req3"],
            [[ALLOW_ALL, BLOCK_ALL], [BLOCK_ALL, ALLOW_ALL]],
        )
        logits = torch.zeros(2, VOCAB_SIZE)

        require, bitmask, _ = manager.prepare_structured_decoding_input(
            logits, grammar_output, cur_start_idx=2, cur_end_idx=4
        )

        assert require[:, 0].tolist() == [False, True]
        assert bitmask[0].tolist() == [0, 0]
        assert bitmask[1].tolist() == [BLOCK_ALL, ALLOW_ALL]

    def test_finished_request_keeps_row_alignment(self):
        # A request that was already removed from the batch still owns a
        # bitmask row; later rows must not shift up.
        manager = make_manager(req_id_to_index={"req1": 0})
        grammar_output = make_grammar_output(
            ["req0", "req1"],
            [[ALLOW_ALL, BLOCK_ALL], [BLOCK_ALL, ALLOW_ALL]],
        )
        logits = torch.zeros(1, VOCAB_SIZE)

        require, bitmask, _ = manager.prepare_structured_decoding_input(
            logits, grammar_output, cur_start_idx=0, cur_end_idx=1
        )

        assert require[0, 0].item() is True
        assert bitmask[0].tolist() == [BLOCK_ALL, ALLOW_ALL]

    def test_stale_rows_are_reset(self):
        # A later call must not see rows written by an earlier one.
        manager = make_manager(req_id_to_index={"req0": 0, "req1": 1})
        first = make_grammar_output(["req0", "req1"], [[ALLOW_ALL, ALLOW_ALL]] * 2)
        logits = torch.zeros(2, VOCAB_SIZE)
        manager.prepare_structured_decoding_input(logits, first, 0, 2)

        second = make_grammar_output(["req1"], [[BLOCK_ALL, BLOCK_ALL]])
        require, bitmask, _ = manager.prepare_structured_decoding_input(
            logits, second, 0, 2
        )

        assert require[:, 0].tolist() == [False, True]
        assert bitmask[0].tolist() == [0, 0]
        assert bitmask[1].tolist() == [BLOCK_ALL, BLOCK_ALL]

    def test_fast_path_no_structured_requests(self):
        manager = make_manager(req_id_to_index={"req0": 0, "req1": 1})
        grammar_output = make_grammar_output([], [])
        logits = torch.zeros(2, VOCAB_SIZE)

        require, bitmask, arange = manager.prepare_structured_decoding_input(
            logits, grammar_output, 0, 2
        )

        assert require.data_ptr() == manager.device_all_false_require.data_ptr()
        assert require[:, 0].tolist() == [False, False]
        assert bitmask.data_ptr() == manager.device_dummy_bitmask.data_ptr()
        assert bitmask.shape == (2, 2)
        assert arange.tolist() == list(range(32))

    def test_fast_path_all_contiguous_structured(self):
        manager = make_manager(req_id_to_index={"req0": 0, "req1": 1})
        grammar_output = make_grammar_output(
            ["req0", "req1"],
            [[ALLOW_ALL, BLOCK_ALL], [BLOCK_ALL, ALLOW_ALL]],
        )
        logits = torch.zeros(2, VOCAB_SIZE)

        require, bitmask, arange = manager.prepare_structured_decoding_input(
            logits, grammar_output, 0, 2
        )

        assert require[:, 0].tolist() == [True, True]
        assert bitmask[0].tolist() == [ALLOW_ALL, BLOCK_ALL]
        assert bitmask[1].tolist() == [BLOCK_ALL, ALLOW_ALL]
        assert arange.tolist() == list(range(32))

    def test_fast_path_all_contiguous_structured_with_padding(self):
        # 1 real structured request, but padded bucket size is 2
        manager = make_manager(req_id_to_index={"req0": 0})
        grammar_output = make_grammar_output(
            ["req0"],
            [[ALLOW_ALL, BLOCK_ALL]],
        )
        logits = torch.zeros(2, VOCAB_SIZE)

        require, bitmask, arange = manager.prepare_structured_decoding_input(
            logits, grammar_output, 0, 1
        )

        assert require[:, 0].tolist() == [True, False]
        assert bitmask[0].tolist() == [ALLOW_ALL, BLOCK_ALL]
        assert bitmask[1].tolist() == [0, 0]
        assert arange.tolist() == list(range(32))

    def test_scheduler_order_permutes_batch_order(self):
        # Bitmask rows follow `structured_output_request_ids`, i.e. the
        # scheduler's order. That order is not the runner's batch order:
        # `InputBatch.condense()` moves the last request into the slot a
        # finished request vacated, so with more requests than `max_num_seqs`
        # the two orders permute against each other.
        #
        # Here all four requests are structured, they fill batch rows 0..3,
        # and their bitmask rows are contiguous -- every property a
        # block-copy shortcut keys on -- yet rows 1 and 2 belong to the
        # requests sitting at batch rows 2 and 1. Each row must still land on
        # its own request's logits.
        manager = make_manager(
            req_id_to_index={
                "reqA": 0,
                "reqB": 2,
                "reqC": 1,
                "reqD": 3,
            }
        )
        grammar_output = make_grammar_output(
            ["reqA", "reqB", "reqC", "reqD"],
            [row(10), row(20), row(30), row(40)],
        )
        logits = torch.zeros(4, VOCAB_SIZE)

        require, bitmask, _ = manager.prepare_structured_decoding_input(
            logits, grammar_output, cur_start_idx=0, cur_end_idx=4
        )

        assert require[:, 0].tolist() == [True, True, True, True]
        assert bitmask[0].tolist() == row(10)
        assert bitmask[1].tolist() == row(30)  # reqC sits at batch row 1.
        assert bitmask[2].tolist() == row(20)  # reqB sits at batch row 2.
        assert bitmask[3].tolist() == row(40)

    def test_scheduler_order_permutes_batch_order_in_later_chunk(self):
        # Same permutation one chunk further in, so the block of rows does
        # not start at row 0: `req0` belongs to an earlier chunk and owns
        # bitmask row 0, and the four rows that follow cover batch rows 4..7
        # in a different order than the scheduler listed them.
        manager = make_manager(
            req_id_to_index={
                "req0": 0,
                "reqA": 4,
                "reqB": 6,
                "reqC": 5,
                "reqD": 7,
            }
        )
        grammar_output = make_grammar_output(
            ["req0", "reqA", "reqB", "reqC", "reqD"],
            [row(1), row(10), row(20), row(30), row(40)],
        )
        logits = torch.zeros(4, VOCAB_SIZE)

        require, bitmask, _ = manager.prepare_structured_decoding_input(
            logits, grammar_output, cur_start_idx=4, cur_end_idx=8
        )

        assert require[:, 0].tolist() == [True, True, True, True]
        assert bitmask[0].tolist() == row(10)  # reqA sits at batch row 4.
        assert bitmask[1].tolist() == row(30)  # reqC sits at batch row 5.
        assert bitmask[2].tolist() == row(20)  # reqB sits at batch row 6.
        assert bitmask[3].tolist() == row(40)  # reqD sits at batch row 7.

    def test_spec_config_prefill_strides_over_unused_draft_rows(self):
        # When speculative decoding is configured, StructuredOutputManager
        # allocates 1 + num_spec_tokens rows per request even on prefill steps
        # where 0 draft tokens are scheduled and `prepare_structured_decoding_input`
        # is called. Each request's bonus mask sits at `grammar_idx * mask_stride`.
        manager = make_manager(
            num_spec_tokens=2,
            req_id_to_index={"req0": 0, "req1": 1, "req2": 2},
        )
        grammar_output = make_grammar_output(
            ["req0", "req2"],
            [row(10), row(99), row(99), row(20), row(99), row(99)],
        )
        logits = torch.zeros(4, VOCAB_SIZE)

        require, bitmask, _ = manager.prepare_structured_decoding_input(
            logits, grammar_output, cur_start_idx=0, cur_end_idx=3
        )

        assert require[:, 0].tolist() == [True, False, True, False]
        assert bitmask[0].tolist() == row(10)
        assert bitmask[1].tolist() == [0, 0]
        assert bitmask[2].tolist() == row(20)


class TestStructuredDecode:
    @pytest.mark.parametrize("vocab_size", [64, 50])
    def test_matches_per_bit_reference(self, vocab_size):
        # vocab_size=50 also checks tail truncation when the vocab is not
        # a multiple of 32.
        torch.manual_seed(0)
        num_reqs = 4
        num_words = -(-vocab_size // 32)
        manager = make_manager(vocab_size=vocab_size)
        logits = torch.randn(num_reqs, vocab_size)
        bitmask = torch.randint(
            torch.iinfo(torch.int32).min,
            torch.iinfo(torch.int32).max,
            (num_reqs, num_words),
            dtype=torch.int32,
        )
        arange = torch.arange(32)

        out = manager.apply_grammar_bitmask(logits, bitmask, arange)

        expected = reference_apply_bitmask(logits, bitmask, vocab_size)
        assert torch.equal(out, expected)

    def test_unstructured_rows_pass_through(self):
        torch.manual_seed(0)
        manager = make_manager()
        logits = torch.randn(3, VOCAB_SIZE)
        # Row 0 structured (blocks the upper half), rows 1-2 not.
        bitmask = torch.tensor(
            [[ALLOW_ALL, BLOCK_ALL], [0, 0], [0, 0]], dtype=torch.int32
        )
        require = torch.tensor([[True], [False], [False]])
        arange = torch.arange(32)

        out = manager._structured_decode(require, bitmask, logits, arange)

        assert torch.equal(out[0, :32], logits[0, :32])
        assert torch.isinf(out[0, 32:]).all()
        assert torch.equal(out[1:], logits[1:])

    @pytest.mark.parametrize(
        ("vocab_size", "padded_vocab_dim"),
        [
            (50, 128),  # Tail truncation + padding (bitmask unpacks 64 cols < 128)
            (64, 128),  # Exact multiple of 32 + padding
            (100, 128),  # 4 packed words (128 cols), target_dim=128
            (128, 256),  # Padded to 256 lanes
        ],
    )
    def test_padded_vocab_dimension(self, vocab_size, padded_vocab_dim):
        """Hardware-padded logits slots (target_dim > vocab_size)
        must be masked to -inf."""
        torch.manual_seed(0)
        num_reqs = 4
        num_words = -(-vocab_size // 32)
        manager = make_manager(vocab_size=vocab_size)
        logits = torch.randn(num_reqs, padded_vocab_dim)
        bitmask = torch.randint(
            torch.iinfo(torch.int32).min,
            torch.iinfo(torch.int32).max,
            (num_reqs, num_words),
            dtype=torch.int32,
        )
        arange = torch.arange(32)

        out = manager.apply_grammar_bitmask(logits, bitmask, arange)

        assert out.shape == (num_reqs, padded_vocab_dim)
        # Active vocab tokens match reference bitmask behavior.
        expected_active = reference_apply_bitmask(
            logits[:, :vocab_size], bitmask, vocab_size
        )
        assert torch.equal(out[:, :vocab_size], expected_active)
        # Padded slots beyond vocab_size must be masked to -inf.
        assert torch.isneginf(out[:, vocab_size:]).all()

    def test_smaller_vocab_dimension_raises(self):
        """Logits dimension smaller than vocab_size must raise AssertionError."""
        vocab_size = 64
        num_words = -(-vocab_size // 32)
        manager = make_manager(vocab_size=vocab_size)
        logits = torch.randn(2, 32)  # 32 < 64
        bitmask = torch.zeros((2, num_words), dtype=torch.int32)
        arange = torch.arange(32)

        with pytest.raises(
            AssertionError,
            match=r"TPU logits vocab dimension must be at least vocab_size \(64\) "
            r"\(padded to hardware alignment boundary\), "
            r"but got logits\.shape\[-1\]=32",
        ):
            manager.apply_grammar_bitmask(logits, bitmask, arange)

    def test_mismatched_batch_rows_raise_with_shapes(self):
        """A bitmask with a different row count than the logits must raise."""
        vocab_size = 64
        num_words = -(-vocab_size // 32)
        manager = make_manager(vocab_size=vocab_size)
        logits = torch.randn(4, vocab_size)
        bitmask = torch.zeros((3, num_words), dtype=torch.int32)
        arange = torch.arange(32)

        with pytest.raises(
            AssertionError,
            match=r"grammar_bitmask must have one row per logits row: "
            r"logits\.shape\[0\]=4, grammar_bitmask\.shape\[0\]=3",
        ):
            manager.apply_grammar_bitmask(logits, bitmask, arange)

    def test_compiled_mismatched_batch_rows_raise_with_shapes(self):
        """Under fullgraph compile the caller still gets the AssertionError."""
        vocab_size = 64
        num_words = -(-vocab_size // 32)
        manager = make_manager(vocab_size=vocab_size)
        require = torch.ones((4, 1), dtype=torch.bool)
        logits = torch.randn(4, vocab_size)
        bitmask = torch.zeros((3, num_words), dtype=torch.int32)
        arange = torch.arange(32)
        torch._dynamo.reset()
        compiled = torch.compile(
            manager._structured_decode, backend="eager", fullgraph=True, dynamic=False
        )

        with pytest.raises(
            AssertionError,
            match=r"grammar_bitmask must have one row per logits row: "
            r"logits\.shape\[0\]=4, grammar_bitmask\.shape\[0\]=3",
        ):
            compiled(require, bitmask, logits, arange)

    def test_structured_decode_with_padded_vocab(self):
        """End-to-end _structured_decode with mixed batch and hardware-padded logits."""
        torch.manual_seed(0)
        vocab_size = 50
        padded_vocab_dim = 128
        manager = make_manager(vocab_size=vocab_size)
        logits = torch.randn(3, padded_vocab_dim)
        # Row 0 structured (blocks tokens 32..49), rows 1-2 unstructured.
        bitmask = torch.tensor(
            [[ALLOW_ALL, BLOCK_ALL], [0, 0], [0, 0]], dtype=torch.int32
        )
        require = torch.tensor([[True], [False], [False]])
        arange = torch.arange(32)

        out = manager._structured_decode(require, bitmask, logits, arange)

        assert out.shape == (3, padded_vocab_dim)
        # Row 0 (structured): tokens 0..31 allowed, 32..49 blocked (-inf),
        # 50..127 padded (-inf)
        assert torch.equal(out[0, :32], logits[0, :32])
        assert torch.isneginf(out[0, 32:vocab_size]).all()
        assert torch.isneginf(out[0, vocab_size:]).all()
        # Rows 1-2 (unstructured): untouched, pass through all logits intact
        assert torch.equal(out[1:], logits[1:])


def row(value: int) -> list[int]:
    """A distinguishable bitmask row: both packed words carry `value`."""
    return [value, value]


class TestPrepareSpecStructuredDecodingInput:
    """Each structured request owns a fixed block of 1 + num_spec_tokens
    bitmask rows (s_r draft rows + 1 bonus row + unused tail rows)."""

    def test_spec_buffers_only_allocated_with_spec_config(self):
        manager = make_manager()
        assert not hasattr(manager, "target_grammar_bitmask_cpu")

        spec_manager = make_manager(
            num_spec_tokens=3, max_num_reqs=8, num_tokens_paddings=[16, 32, 64]
        )
        # 8 reqs * (1 + 3) = 32 rows -> the 32 bucket covers it exactly.
        assert spec_manager.target_grammar_bitmask_cpu.shape == (32, 2)
        assert spec_manager.require_structured_out_target_cpu.shape == (32, 1)

    def test_prefill_only_pcp_mtp_k1_skips_target_buffers(self):
        # Prefill-only PCP MTP K1 never verifies drafts.
        manager = make_manager(num_spec_tokens=1, pcp_enabled=True, mtp_enabled=True)
        assert not hasattr(manager, "target_grammar_bitmask_cpu")
        assert not hasattr(manager, "require_structured_out_target_cpu")

    def test_variable_draft_counts_single_chunk(self):
        # req0 structured, 2 drafts; req1 unstructured, 1 draft;
        # req2 structured, 0 drafts (plus 2 unused tail rows in its 3-row block).
        manager = make_manager(
            num_spec_tokens=2, req_id_to_index={"req0": 0, "req1": 1, "req2": 2}
        )
        grammar_output = make_grammar_output(
            ["req0", "req2"],
            # req0: draft rows 10, 11, bonus 12;
            # req2: bonus row 20 + 2 unused tail rows.
            [row(10), row(11), row(12), row(20), row(99), row(99)],
        )
        scheduled = {"req0": [7, 8], "req1": [9]}
        draft_lengths = np.array([2, 1, 0], dtype=np.int32)
        target_logits = torch.zeros(8, VOCAB_SIZE)
        bonus_logits = torch.zeros(4, VOCAB_SIZE)

        (require_target, target_bitmask, require_bonus, bonus_bitmask, arange) = (
            manager.prepare_spec_structured_decoding_input(
                target_logits,
                bonus_logits,
                grammar_output,
                scheduled,
                draft_lengths,
                0,
                3,
            )
        )

        # Target row j aligns with target_logits row j (the target
        # model's logits at draft position j). Rows 0-1 belong to req0's
        # draft positions, row 2 to req1's (unstructured -> untouched),
        # rest padding.
        assert require_target.shape == (8, 1)
        assert require_target[:, 0].tolist() == [
            True,
            True,
            False,
            False,
            False,
            False,
            False,
            False,
        ]
        assert target_bitmask[0].tolist() == row(10)
        assert target_bitmask[1].tolist() == row(11)
        assert target_bitmask[2].tolist() == [0, 0]
        # Bonus: req0 row 0, req2 row 2; req1 untouched.
        assert require_bonus[:, 0].tolist() == [True, False, True, False]
        assert bonus_bitmask[0].tolist() == row(12)
        assert bonus_bitmask[1].tolist() == [0, 0]
        assert bonus_bitmask[2].tolist() == row(20)
        assert arange.tolist() == list(range(32))

    def test_second_chunk_uses_local_rows(self):
        # Chunk 2 covers batch rows [2, 4). req0 (chunk 1) has 1 draft;
        # req2/req3 (chunk 2) have 1 and 2 drafts, req3 structured.
        manager = make_manager(
            num_spec_tokens=2,
            req_id_to_index={"req0": 0, "req1": 1, "req2": 2, "req3": 3},
        )
        grammar_output = make_grammar_output(
            ["req0", "req3"],
            # req0: draft row 10, bonus 11, 1 unused tail row;
            # req3: draft rows 30, 31, bonus 32.
            [row(10), row(11), row(99), row(30), row(31), row(32)],
        )
        scheduled = {"req0": [1], "req2": [2], "req3": [3, 4]}
        # Chunk-local draft lengths for [req2, req3].
        draft_lengths = np.array([1, 2], dtype=np.int32)
        target_logits = torch.zeros(4, VOCAB_SIZE)
        bonus_logits = torch.zeros(2, VOCAB_SIZE)

        (require_target, target_bitmask, require_bonus, bonus_bitmask, _) = (
            manager.prepare_spec_structured_decoding_input(
                target_logits,
                bonus_logits,
                grammar_output,
                scheduled,
                draft_lengths,
                2,
                4,
            )
        )

        # Target rows by draft position:
        # [req2 draft0, req3 draft0, req3 draft1, pad].
        assert require_target[:, 0].tolist() == [False, True, True, False]
        assert target_bitmask[1].tolist() == row(30)
        assert target_bitmask[2].tolist() == row(31)
        # req0's rows (chunk 1) must not leak in.
        assert target_bitmask[0].tolist() == [0, 0]
        # Bonus: [req2 (unstructured), req3].
        assert require_bonus[:, 0].tolist() == [False, True]
        assert bonus_bitmask[1].tolist() == row(32)

    def test_draft_free_chunk_walks_row_strides(self):
        # md is None for this chunk (its requests carry no drafts), but a
        # structured request in another chunk owns 1 + 2 rows; the cursor
        # must stride over them to find this chunk's bonus row.
        manager = make_manager(
            num_spec_tokens=2, req_id_to_index={"req0": 0, "req1": 1}
        )
        grammar_output = make_grammar_output(
            ["req0", "req1"],
            # req0 (other chunk): drafts 10, 11, bonus 12;
            # req1: bonus 20 + 2 unused tail rows.
            [row(10), row(11), row(12), row(20), row(99), row(99)],
        )
        scheduled = {"req0": [5, 6]}
        logits = torch.zeros(2, VOCAB_SIZE)

        (require_target, target_bitmask, require_bonus, bonus_bitmask, _) = (
            manager.prepare_spec_structured_decoding_input(
                None, logits, grammar_output, scheduled, None, 1, 2
            )
        )

        assert require_target is None
        assert target_bitmask is None
        # req1 is local row 0 of this chunk.
        assert require_bonus[:, 0].tolist() == [True, False]
        assert bonus_bitmask[0].tolist() == row(20)

    def test_finished_request_keeps_row_alignment(self):
        # A request already removed from the batch still owns its
        # 1 + num_spec_tokens rows; later requests must not shift up.
        manager = make_manager(num_spec_tokens=2, req_id_to_index={"req1": 0})
        grammar_output = make_grammar_output(
            ["req0", "req1"],
            # req0 (gone, had 2 drafts): rows 10, 11, 12; req1: draft 20,
            # bonus 21, 1 unused tail row.
            [row(10), row(11), row(12), row(20), row(21), row(99)],
        )
        scheduled = {"req0": [1, 2], "req1": [3]}
        draft_lengths = np.array([1], dtype=np.int32)
        target_logits = torch.zeros(2, VOCAB_SIZE)
        bonus_logits = torch.zeros(1, VOCAB_SIZE)

        (require_target, target_bitmask, require_bonus, bonus_bitmask, _) = (
            manager.prepare_spec_structured_decoding_input(
                target_logits,
                bonus_logits,
                grammar_output,
                scheduled,
                draft_lengths,
                0,
                1,
            )
        )

        assert require_target[:, 0].tolist() == [True, False]
        assert target_bitmask[0].tolist() == row(20)
        assert require_bonus[0, 0].item() is True
        assert bonus_bitmask[0].tolist() == row(21)

    def test_stale_rows_are_reset(self):
        manager = make_manager(
            num_spec_tokens=1, req_id_to_index={"req0": 0, "req1": 1}
        )
        first = make_grammar_output(
            ["req0", "req1"],
            [row(10), row(11), row(20), row(21)],
        )
        scheduled = {"req0": [1], "req1": [2]}
        draft_lengths = np.array([1, 1], dtype=np.int32)
        target_logits = torch.zeros(4, VOCAB_SIZE)
        bonus_logits = torch.zeros(2, VOCAB_SIZE)
        manager.prepare_spec_structured_decoding_input(
            target_logits, bonus_logits, first, scheduled, draft_lengths, 0, 2
        )

        # Second step: only req1 is structured.
        second = make_grammar_output(["req1"], [row(30), row(31)])
        scheduled = {"req1": [3]}
        draft_lengths = np.array([0, 1], dtype=np.int32)
        (require_target, target_bitmask, require_bonus, bonus_bitmask, _) = (
            manager.prepare_spec_structured_decoding_input(
                target_logits, bonus_logits, second, scheduled, draft_lengths, 0, 2
            )
        )

        # req0's rows from the first call must be gone.
        assert require_target[:, 0].tolist() == [True, False, False, False]
        assert target_bitmask[0].tolist() == row(30)
        assert require_bonus[:, 0].tolist() == [False, True]
        assert bonus_bitmask[0].tolist() == [0, 0]
        assert bonus_bitmask[1].tolist() == row(31)


@contextlib.contextmanager
def capture_trace():
    """Captures PyTorch CPU profiler events during test execution."""
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as prof:
        yield prof


class TestMaskLogitsWithTrace:
    def test_mask_logits(self, monkeypatch):
        manager = make_manager(req_id_to_index={"req0": 0, "req1": 1})
        grammar_output = make_grammar_output(
            ["req0"],
            [[ALLOW_ALL, BLOCK_ALL]],
        )
        logits = torch.zeros(4, VOCAB_SIZE)  # Padded to 4 rows for 2 requests
        monkeypatch.setattr(manager, "structured_decode", manager._structured_decode)

        with capture_trace() as prof:
            out = manager.mask_logits(
                logits, grammar_output, cur_start_idx=0, cur_end_idx=2
            )

        # 1. Output correctness: row 0 masked on second half, row 1 untouched.
        assert torch.equal(out[0, :32], logits[0, :32])
        assert torch.isinf(out[0, 32:]).all()
        assert torch.equal(out[1:], logits[1:])

        # 2. TraceAnnotation verification.
        events = [evt.name for evt in prof.events()]
        assert any(
            "SD:PrepareInput#num_reqs=2,padded_num_reqs=4,cur_start_idx=0,cur_end_idx=2#"
            in name
            for name in events
        ), f"SD:PrepareInput not found in {events}"
        assert any(
            "SD:MaskLogits#num_reqs=2,padded_num_reqs=4,cur_start_idx=0,cur_end_idx=2#"
            in name
            for name in events
        ), f"SD:MaskLogits not found in {events}"

    def test_mask_spec_logits(self, monkeypatch):
        manager = make_manager(num_spec_tokens=1, req_id_to_index={"req0": 0})
        grammar_output = make_grammar_output(
            ["req0"],
            [[ALLOW_ALL, BLOCK_ALL], [BLOCK_ALL, ALLOW_ALL]],
        )
        target_logits = torch.zeros(1, VOCAB_SIZE)
        bonus_logits = torch.zeros(1, VOCAB_SIZE)
        scheduled = {"req0": [1]}
        draft_lengths = np.array([1], dtype=np.int32)
        monkeypatch.setattr(manager, "structured_decode", manager._structured_decode)

        with capture_trace() as prof:
            out_target, out_bonus = manager.mask_spec_logits(
                target_logits,
                bonus_logits,
                grammar_output,
                scheduled,
                draft_lengths,
                0,
                1,
            )

        # 1. Output correctness: target masked top half, bonus masked bottom half.
        assert torch.isinf(out_target[0, 32:]).all()
        assert torch.isinf(out_bonus[0, :32]).all()

        # 2. TraceAnnotation verification with target_logits.
        events = [evt.name for evt in prof.events()]
        assert any(
            "SD:PrepareSpecInput#num_reqs=1,num_target_rows=1,num_bonus_rows=1,cur_start_idx=0,cur_end_idx=1#"
            in name
            for name in events
        ), f"SD:PrepareSpecInput not found in {events}"
        assert any(
            "SD:MaskSpecLogits#num_reqs=1,num_target_rows=1,num_bonus_rows=1,cur_start_idx=0,cur_end_idx=1#"
            in name
            for name in events
        ), f"SD:MaskSpecLogits not found in {events}"

        # 3. TraceAnnotation verification when target_logits is None (non-draft chunk).
        # The scheduler still sends the request's full 1 + K row block.
        grammar_output_none = make_grammar_output(
            ["req0"], [[ALLOW_ALL, BLOCK_ALL], [ALLOW_ALL, ALLOW_ALL]]
        )
        with capture_trace() as prof_none:
            manager.mask_spec_logits(
                None, bonus_logits, grammar_output_none, {}, None, 0, 1
            )
        events_none = [evt.name for evt in prof_none.events()]
        assert any(
            "SD:PrepareSpecInput#num_reqs=1,num_target_rows=0,num_bonus_rows=1,cur_start_idx=0,cur_end_idx=1#"
            in name
            for name in events_none
        ), f"SD:PrepareSpecInput (target=None) not found in {events_none}"


def _make_sharded_owner(
    *,
    vocab_size: int,
    shard_vocab: int,
    padded_start: int,
    org_start: int | None = None,
    num_pad: int = 0,
):
    head = SimpleNamespace(
        num_embeddings_per_partition=shard_vocab,
        org_vocab_size=vocab_size,
        shard_indices=SimpleNamespace(
            padded_org_vocab_start_index=padded_start,
            org_vocab_start_index=padded_start if org_start is None else org_start,
            num_org_vocab_padding=num_pad,
            num_added_elements=0,
        ),
    )
    return SimpleNamespace(lm_head=head)


class TestShardedStructuredDecodingInput:
    def test_sharded_identity_fast_path_and_slicing(self):
        # 256 vocab -> 8 words across TP=4 (2 words = 64 tokens per rank).
        vocab_size = 256
        full_rows = [
            [100 + w for w in range(8)],
            [200 + w for w in range(8)],
            [300 + w for w in range(8)],
        ]
        grammar_output = make_grammar_output(["req0", "req1", "req2"], full_rows)

        for rank in range(4):
            manager = make_manager(
                vocab_size=vocab_size,
                max_num_reqs=8,
                req_id_to_index={"req0": 0, "req1": 1, "req2": 2},
            )
            manager.configure_sharded_vocab(
                _make_sharded_owner(
                    vocab_size=vocab_size, shard_vocab=64, padded_start=rank * 64
                )
            )
            require, bitmask, arange = (
                manager.prepare_sharded_structured_decoding_input(
                    padded_num_reqs=4,
                    device=torch.device("cpu"),
                    grammar_output=grammar_output,
                    cur_start_idx=0,
                    cur_end_idx=3,
                )
            )
            assert require.shape == (4, 1)
            assert bitmask.shape == (4, 2)
            assert require[:, 0].tolist() == [True, True, True, False]
            ws = rank * 2
            assert bitmask[0].tolist() == full_rows[0][ws : ws + 2]
            assert bitmask[1].tolist() == full_rows[1][ws : ws + 2]
            assert bitmask[2].tolist() == full_rows[2][ws : ws + 2]
            assert arange.tolist() == list(range(32))

    def test_sharded_mixed50_skips_zeroing_unconstrained_rows(self):
        vocab_size = 128  # 4 words, TP=2 -> 2 words/rank.
        manager = make_manager(
            vocab_size=vocab_size,
            max_num_reqs=8,
            req_id_to_index={"req0": 0, "req1": 1, "req2": 2, "req3": 3},
        )
        manager.configure_sharded_vocab(
            _make_sharded_owner(vocab_size=vocab_size, shard_vocab=64, padded_start=64)
        )
        # Pre-seed slot 0 with non-zero sentinel bytes to prove .zero_() is skipped.
        sentinel = 0x5A5A5A5A
        manager._sharded_bitmask_ring_cpu[0].fill_(sentinel)

        grammar_output = make_grammar_output(
            ["req0", "req2"],
            [[1, 2, 11, 12], [3, 4, 21, 22]],
        )
        require, bitmask, _ = manager.prepare_sharded_structured_decoding_input(
            padded_num_reqs=4,
            device=torch.device("cpu"),
            grammar_output=grammar_output,
            cur_start_idx=0,
            cur_end_idx=4,
        )
        assert require[:, 0].tolist() == [True, False, True, False]
        assert bitmask[0].tolist() == [11, 12]
        assert bitmask[2].tolist() == [21, 22]
        # Unconstrained rows keep the sentinel because ~require_sd gates them.
        assert bitmask[1].tolist() == [sentinel, sentinel]
        assert bitmask[3].tolist() == [sentinel, sentinel]

    def test_sharded_permuted_scheduler_order_and_later_chunk(self):
        # Includes the classic [0, 2, 1, 3] permutation where first==0 and last==3.
        vocab_size = 128
        manager = make_manager(
            vocab_size=vocab_size,
            max_num_reqs=8,
            req_id_to_index={"req0": 0, "reqA": 4, "reqB": 6, "reqC": 5, "reqD": 7},
        )
        manager.configure_sharded_vocab(
            _make_sharded_owner(vocab_size=vocab_size, shard_vocab=64, padded_start=64)
        )
        grammar_output = make_grammar_output(
            ["req0", "reqA", "reqB", "reqC", "reqD"],
            [
                [0, 0, 1, 2],
                [0, 0, 10, 11],
                [0, 0, 20, 21],
                [0, 0, 30, 31],
                [0, 0, 40, 41],
            ],
        )
        require, bitmask, _ = manager.prepare_sharded_structured_decoding_input(
            padded_num_reqs=4,
            device=torch.device("cpu"),
            grammar_output=grammar_output,
            cur_start_idx=4,
            cur_end_idx=8,
        )
        assert require[:, 0].tolist() == [True, True, True, True]
        assert bitmask[0].tolist() == [10, 11]  # reqA at global 4 -> local 0
        assert bitmask[1].tolist() == [30, 31]  # reqC at global 5 -> local 1
        assert bitmask[2].tolist() == [20, 21]  # reqB at global 6 -> local 2
        assert bitmask[3].tolist() == [40, 41]  # reqD at global 7 -> local 3

    def test_sharded_finished_request_and_single_offset_row(self):
        vocab_size = 128
        manager = make_manager(
            vocab_size=vocab_size,
            max_num_reqs=8,
            req_id_to_index={"req1": 2},
        )
        manager.configure_sharded_vocab(
            _make_sharded_owner(vocab_size=vocab_size, shard_vocab=64, padded_start=0)
        )
        grammar_output = make_grammar_output(
            ["req0_finished", "req1"],
            [[99, 99, 0, 0], [77, 88, 0, 0]],
        )
        require, bitmask, _ = manager.prepare_sharded_structured_decoding_input(
            padded_num_reqs=4,
            device=torch.device("cpu"),
            grammar_output=grammar_output,
            cur_start_idx=0,
            cur_end_idx=4,
        )
        assert require[:, 0].tolist() == [False, False, True, False]
        assert bitmask[2].tolist() == [77, 88]

    def test_sharded_grammar_output_none_and_empty_chunk_zero_copy(self):
        vocab_size = 128
        manager = make_manager(
            vocab_size=vocab_size,
            max_num_reqs=8,
            req_id_to_index={"req0": 0, "req1": 1},
        )
        manager.configure_sharded_vocab(
            _make_sharded_owner(vocab_size=vocab_size, shard_vocab=64, padded_start=0)
        )
        # grammar_output is None (e.g. mid-chunked-prefill step).
        req_none, bm_none, _ = manager.prepare_sharded_structured_decoding_input(
            padded_num_reqs=4,
            device=torch.device("cpu"),
            grammar_output=None,
            cur_start_idx=0,
            cur_end_idx=2,
        )
        assert req_none.data_ptr() == manager.device_all_false_require.data_ptr()
        assert bm_none.data_ptr() == manager.device_dummy_sharded_bitmask.data_ptr()
        assert req_none.shape == (4, 1)
        assert bm_none.shape == (4, 2)

        # Empty structured request list in this chunk.
        empty_go = make_grammar_output([], np.empty((0, 4), dtype=np.int32).tolist())
        empty_go.grammar_bitmask = np.empty((0, 4), dtype=np.int32)
        req_empty, bm_empty, _ = manager.prepare_sharded_structured_decoding_input(
            padded_num_reqs=4,
            device=torch.device("cpu"),
            grammar_output=empty_go,
            cur_start_idx=0,
            cur_end_idx=2,
        )
        assert req_empty.data_ptr() == manager.device_all_false_require.data_ptr()
        assert bm_empty.data_ptr() == manager.device_dummy_sharded_bitmask.data_ptr()

    def test_sharded_trailing_partial_and_all_padding_ranks(self):
        # vocab_size=80 -> 3 total words. shard_vocab=64 (2 words/rank), TP=4.
        # Rank 0: words [0, 2) (avail=2); Rank 1: word [2, 3) (avail=1);
        # Rank 2: padded_start=128 >= 80 (avail=0 -> zero-copy dummy path).
        vocab_size = 80
        grammar_output = make_grammar_output(
            ["req0", "req1"],
            [[10, 11, 12], [20, 21, 22]],
        )
        # Rank 1: avail=1 < shard_words=2 (both identity and scatter paths).
        m1 = make_manager(
            vocab_size=vocab_size,
            max_num_reqs=4,
            req_id_to_index={"req0": 1, "req1": 0},  # permuted -> scatter branch
        )
        m1.configure_sharded_vocab(
            _make_sharded_owner(
                vocab_size=vocab_size, shard_vocab=64, padded_start=64, num_pad=48
            )
        )
        assert m1._sharded_avail_words == 1
        req1, bm1, _ = m1.prepare_sharded_structured_decoding_input(
            padded_num_reqs=4,
            device=torch.device("cpu"),
            grammar_output=grammar_output,
            cur_start_idx=0,
            cur_end_idx=2,
        )
        assert req1[:, 0].tolist() == [True, True, False, False]
        assert bm1[0, 0].item() == 22  # req1 word 2
        assert bm1[1, 0].item() == 12  # req0 word 2

        # Rank 2: all-padding rank (padded_start=128, org_start=80, avail=0).
        m2 = make_manager(
            vocab_size=vocab_size,
            max_num_reqs=4,
            req_id_to_index={"req0": 0, "req1": 1},
        )
        m2.configure_sharded_vocab(
            _make_sharded_owner(
                vocab_size=vocab_size,
                shard_vocab=64,
                padded_start=128,
                org_start=80,
                num_pad=64,
            )
        )
        assert m2._sharded_avail_words == 0
        req2, bm2, _ = m2.prepare_sharded_structured_decoding_input(
            padded_num_reqs=4,
            device=torch.device("cpu"),
            grammar_output=grammar_output,
            cur_start_idx=0,
            cur_end_idx=2,
        )
        assert req2.data_ptr() == m2.device_all_false_require.data_ptr()
        assert bm2.data_ptr() == m2.device_dummy_sharded_bitmask.data_ptr()

    def test_sharded_ring_cycling_event_sync_and_non_blocking_h2d(self, monkeypatch):
        vocab_size = 128
        manager = make_manager(
            vocab_size=vocab_size,
            max_num_reqs=4,
            req_id_to_index={"req0": 0},
        )
        manager.configure_sharded_vocab(
            _make_sharded_owner(vocab_size=vocab_size, shard_vocab=64, padded_start=0)
        )

        sync_log: list[int] = []
        created_events: list[int] = []

        class _FakeEvent:
            def __init__(self, idx: int) -> None:
                self.idx = idx

            def synchronize(self) -> None:
                sync_log.append(self.idx)

        def _fake_record(_device):
            idx = len(created_events)
            created_events.append(idx)
            return _FakeEvent(idx)

        monkeypatch.setattr(manager, "_record_h2d_event", _fake_record)

        # Wrap ring CPU buffers to verify non_blocking=True on BOTH require and bitmask
        # when target device reports type == "tpu".
        to_calls: list[tuple[tuple[int, ...], torch.dtype, bool]] = []

        class _SpyTensor:
            def __init__(self, tensor: torch.Tensor) -> None:
                self._t = tensor

            def __getitem__(self, item):
                return _SpyTensor(self._t[item])

            def to(self, _device, non_blocking: bool = False):
                to_calls.append((tuple(self._t.shape), self._t.dtype, non_blocking))
                return self._t.clone()

        manager._sharded_require_ring_cpu = [
            _SpyTensor(t) for t in manager._sharded_require_ring_cpu
        ]
        manager._sharded_bitmask_ring_cpu = [
            _SpyTensor(t) for t in manager._sharded_bitmask_ring_cpu
        ]
        fake_tpu_device = SimpleNamespace(type="tpu")

        for step in range(6):
            go = make_grammar_output(["req0"], [[step, step + 10, 0, 0]])
            req, bm, _ = manager.prepare_sharded_structured_decoding_input(
                padded_num_reqs=4,
                device=fake_tpu_device,
                grammar_output=go,
                cur_start_idx=0,
                cur_end_idx=1,
            )
            assert req[0, 0].item() is True
            assert bm[0].tolist() == [step, step + 10]

        # 6 steps -> 12 H2D transfers, EVERY ONE with non_blocking=True!
        assert len(to_calls) == 12
        assert all(nb is True for _, _, nb in to_calls)
        # Slots 0..3 fill on steps 0..3; steps 4 & 5 wrap and sync slots 0 & 1.
        assert created_events == [0, 1, 2, 3, 4, 5]
        assert sync_log == [0, 1]

    def test_configure_sharded_vocab_rejects_unaligned_shard(self):
        manager = make_manager(vocab_size=128, max_num_reqs=4)
        with pytest.raises(ValueError, match="shard_vocab % 32 == 0"):
            manager.configure_sharded_vocab(
                _make_sharded_owner(vocab_size=128, shard_vocab=48, padded_start=0)
            )
        with pytest.raises(ValueError, match="32-aligned shard start"):
            manager.configure_sharded_vocab(
                _make_sharded_owner(vocab_size=128, shard_vocab=64, padded_start=16)
            )


class TestPatchXgrammarPrewarm:
    def test_prewarms_only_explicit_xgrammar_backend(self, monkeypatch):
        import logging

        import vllm.v1.structured_output as so_mod

        from vllm_torchtpu.structured_decoding.engine_core_patches import (
            patch_xgrammar_prewarm,
        )

        # Save original class state so the test leaves StructuredOutputManager clean.
        monkeypatch.setattr(
            so_mod.StructuredOutputManager,
            "__init__",
            so_mod.StructuredOutputManager.__init__,
        )
        monkeypatch.delattr(
            so_mod.StructuredOutputManager, "_tpu_xgrammar_prewarm_patch", raising=False
        )

        built_backends: list[tuple[int, object]] = []
        allocated_sizes: list[int] = []

        class _FakeXgrammarBackend:
            def __init__(self, vllm_config, tokenizer, vocab_size):
                built_backends.append((vocab_size, tokenizer))

            def allocate_token_bitmask(self, max_rows: int):
                allocated_sizes.append(max_rows)
                return torch.zeros((max_rows, 4), dtype=torch.int32)

        def _fake_orig_init(self, vllm_config):
            self.backend = None
            self.backend_name = None
            self._grammar_bitmask = None
            self.vllm_config = vllm_config
            if not vllm_config.model_config.skip_tokenizer_init:
                self.tokenizer = "fake_tok"

        monkeypatch.setattr(so_mod.StructuredOutputManager, "__init__", _fake_orig_init)
        monkeypatch.setattr(so_mod, "XgrammarBackend", _FakeXgrammarBackend)

        patch_xgrammar_prewarm()
        # Idempotent re-application must not double-wrap.
        wrapped = so_mod.StructuredOutputManager.__init__
        patch_xgrammar_prewarm()
        assert so_mod.StructuredOutputManager.__init__ is wrapped

        def _cfg(backend: str, skip_tok: bool = False, num_spec: int = 0):
            return SimpleNamespace(
                structured_outputs_config=SimpleNamespace(backend=backend),
                model_config=SimpleNamespace(
                    skip_tokenizer_init=skip_tok, get_vocab_size=lambda: 248320
                ),
                scheduler_config=SimpleNamespace(max_num_seqs=64),
                num_speculative_tokens=num_spec,
            )

        # 1. backend="auto" MUST stay lazy (never lock backend_name="xgrammar").
        mgr_auto = so_mod.StructuredOutputManager(_cfg("auto"))
        assert mgr_auto.backend is None
        assert mgr_auto.backend_name is None
        assert mgr_auto._grammar_bitmask is None
        assert built_backends == []

        # 2. skip_tokenizer_init=True stays lazy.
        mgr_skip = so_mod.StructuredOutputManager(_cfg("xgrammar", skip_tok=True))
        assert mgr_skip.backend is None
        assert built_backends == []

        # 3. backend="xgrammar" pre-warms backend + bitmask and logs timing.
        records: list[logging.LogRecord] = []
        handler = logging.Handler(logging.INFO)
        handler.emit = records.append  # type: ignore[method-assign]
        vllm_log = logging.getLogger("vllm")
        old_level = vllm_log.level
        old_disable = logging.root.manager.disable
        vllm_log.addHandler(handler)
        vllm_log.setLevel(logging.INFO)
        logging.disable(logging.NOTSET)
        try:
            mgr_xgr = so_mod.StructuredOutputManager(_cfg("xgrammar", num_spec=2))
        finally:
            vllm_log.removeHandler(handler)
            vllm_log.setLevel(old_level)
            logging.disable(old_disable)

        assert isinstance(mgr_xgr.backend, _FakeXgrammarBackend)
        assert mgr_xgr.backend_name == "xgrammar"
        assert built_backends == [(248320, "fake_tok")]
        assert allocated_sizes == [64 * 3]
        assert mgr_xgr._grammar_bitmask is not None
        assert mgr_xgr._grammar_bitmask.shape == (192, 4)
        assert any("Pre-warmed XgrammarBackend" in r.getMessage() for r in records)
