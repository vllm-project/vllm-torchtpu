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
"""Unit tests for the align-mode Mamba state-block seed copies.

These cover the decision logic in
``TPUModelRunner._collect_mamba_state_seed_copies`` — which state block is
seeded from which when a request's last-token block advances (chunked-prefill
boundary, decode crossing, or prefix-cache resume). The method stages
``(raw, src, dst)`` copies into ``_pending_mamba_state_copies``; the tests
assert on those staged pairs (CPU only, no TPU op), and one test drives
``_flush_mamba_state_seed_copies`` through a CPU stand-in to check the pairs
are applied.

The seed copies are the mamba half of prefix-cache correctness: a wrong pair
here reads stale recurrent state on a cache hit. End-to-end this is covered by
MMLU-with-prefix-caching parity; this file pins the block-selection logic
directly and cheaply.
"""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from model_features_test_utils import turn_on

import vllm_torchtpu.runner.tpu_runner as runner_mod
from vllm_torchtpu.gdn_pool_layout import PrefillCheckpointUnits
from vllm_torchtpu.runner import spec_seed_rows
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

BLOCK_SIZE = 256
STATE_DIM = 8
NUM_BLOCKS = 32

_HAS_SPLIT = "_pool_block_split" in inspect.getsource(
    TPUModelRunner._collect_mamba_state_seed_copies
)


@pytest.fixture(autouse=True, params=[False, True], ids=["eager_seed", "fused_seed"])
def spec_seed_rows_compiled(request, monkeypatch):
    """Every selection test runs with SharedFeatures.spec_seed_rows_compiled
    off (the default, eager per-group selection) and on (one program per
    buffer set): both must stage the same pairs."""
    turn_on(monkeypatch, spec_seed_rows_compiled=request.param)
    return request.param


def _table(block_rows, num_rows=16, num_cols=8):
    cpu = torch.zeros((num_rows, num_cols), dtype=torch.int32)
    for row, blocks in enumerate(block_rows):
        cpu[row, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
    return SimpleNamespace(get_cpu_tensor=lambda cpu=cpu: cpu)


def _make_self(
    req_ids,
    num_computed,
    group_block_rows,
    *,
    state_pos=None,
    split=1,
    num_cols=8,
    state_block_size=BLOCK_SIZE,
    ckpt_window=1,
    read_offsets=None,
    bm_layout=None,
    two_slot=False,
):
    """Build a minimal fake runner ``self`` for the collector.

    ``group_block_rows`` is a list (one entry per mamba group) of block-table
    rows; each group gets its own block table and its own raw pool buffer.
    ``state_block_size`` is the mamba groups' spec block size
    (``_mamba_state_block_size``, captured from the kv-cache config when the
    copy plan is built); the collector strides columns by it times the CP
    world size, never by the attention ``block_size``.
    """
    input_batch = SimpleNamespace(
        req_id_to_index={rid: i for i, rid in enumerate(req_ids)},
        num_computed_tokens_cpu=np.array(num_computed + [0] * (16 - len(num_computed))),
        req_ids=list(req_ids) + [None] * (16 - len(req_ids)),
        # block_table is indexed by group id; give attn gid 0 a dummy table
        # so mamba gids start at 1 (matching a real hybrid model layout).
        block_table=[_table([], num_cols=num_cols)]
        + [_table(rows, num_cols=num_cols) for rows in group_block_rows],
    )
    raws = [
        torch.zeros((NUM_BLOCKS, STATE_DIM), dtype=torch.float32)
        for _ in group_block_rows
    ]
    plan = [(gid + 1, [raws[gid]]) for gid in range(len(group_block_rows))]
    ns = SimpleNamespace(
        requests={rid: object() for rid in req_ids},
        _mamba_copy_plan=plan,
        scheduler_config=SimpleNamespace(async_scheduling=False),
        speculative_config=None,
        _pre_async_results=None,
        _mamba_state_pos=dict(state_pos or {}),
        _mamba_offset_seeded=set(req_ids),
        _mamba_state_block_size=state_block_size,
        _pool_block_split=split,
        # Merged block-major pool layout (`None` for per-region pools); row seed
        # copies index directly by manager block ID (`_pool_block_split == 1`).
        bm_pool_layout=bm_layout,
        # 1 = no speculative checkpoint group; > 1 takes the sliding-group
        # path exercised at the bottom of this file.
        _mamba_ckpt_window=ckpt_window,
        # Two-slot GDN checkpoints (read codes instead of offsets).
        _two_slot_ckpts=two_slot,
        # The collector reads the manager block size from cache_config, not
        # the runner's init-time snapshot (the executor finalizes it after
        # the runner is constructed).
        cache_config=SimpleNamespace(block_size=BLOCK_SIZE),
        block_size=BLOCK_SIZE,
        device="cpu",
        mamba_slot_read_offsets=read_offsets,
        _pending_mamba_state_copies=[],
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        input_batch=input_batch,
    )
    # Padding/expansion/source-selection helpers the collector calls on
    # self; bind the real implementations onto the stand-in. The static and
    # class methods are already callable as-is.
    ns._bucket_len = TPUModelRunner._bucket_len
    ns._pad_to_bucket = TPUModelRunner._pad_to_bucket
    for name in (
        "_pad_dev_to_bucket",
        "_expand_pool_split",
        "_spec_seed_sources",
        "_spec_seed_copies",
        "_copy_mamba_state_blocks",
        "_mamba_column_stride",
    ):
        setattr(ns, name, getattr(TPUModelRunner, name).__get__(ns))
    return ns, raws


def _sched(num_scheduled):
    return SimpleNamespace(num_scheduled_tokens=num_scheduled)


def _real_pairs(staged):
    """Non-padding (src, dst) pairs from one staged (raws, src_t, dst_t)."""
    _raws, src_t, dst_t = staged
    return [
        (int(s), int(d))
        for s, d in zip(src_t.tolist(), dst_t.tolist())
        if (s, d) != (0, 0)
    ]


def _collect(fake, sched, num_reqs=None):
    if num_reqs is None:
        num_reqs = len([r for r in fake.input_batch.req_ids if r is not None])
    TPUModelRunner._collect_mamba_state_seed_copies(fake, sched, 0, num_reqs)


# --- crossing detection -------------------------------------------------


def test_first_prefill_chunk_no_copy():
    # computed=0 => prev block index is -1 (no prior state) => never a copy.
    fake, _ = _make_self(["a"], [0], [[[5, 6, 7, 8]]])
    _collect(fake, _sched({"a": 2 * BLOCK_SIZE}))
    assert fake._pending_mamba_state_copies == []
    assert fake._mamba_state_pos["a"] == 1


def test_chunk_advance_copies_state():
    fake, _ = _make_self(["a"], [2 * BLOCK_SIZE], [[[5, 6, 7, 8]]], state_pos={"a": 1})
    _collect(fake, _sched({"a": BLOCK_SIZE}))
    assert fake._mamba_state_pos["a"] == 2
    assert len(fake._pending_mamba_state_copies) == 1
    # block col 1 -> col 2 in the table [5,6,7,8] => seed block 7 from 6.
    assert _real_pairs(fake._pending_mamba_state_copies[0]) == [(6, 7)]


def test_pcp_uses_rank_local_state_block_size(monkeypatch):
    monkeypatch.setattr(
        runner_mod, "get_pcp_group", lambda: SimpleNamespace(world_size=8)
    )
    # A PCP rank's two table columns cover 16 logical manager blocks. The
    # third global chunk is still in local column 0 and must not index column 2.
    fake, _ = _make_self(["a"], [2 * BLOCK_SIZE], [[[5, 6]]])
    _collect(fake, _sched({"a": BLOCK_SIZE}))
    assert fake._mamba_state_pos["a"] == 0
    assert fake._pending_mamba_state_copies == []


def test_pcp_local_state_block_crossing_copies(monkeypatch):
    monkeypatch.setattr(
        runner_mod, "get_pcp_group", lambda: SimpleNamespace(world_size=8)
    )
    fake, _ = _make_self(["a"], [8 * BLOCK_SIZE], [[[5, 6]]], state_pos={"a": 0})
    _collect(fake, _sched({"a": BLOCK_SIZE}))
    assert fake._mamba_state_pos["a"] == 1
    assert _real_pairs(fake._pending_mamba_state_copies[0]) == [(5, 6)]


def test_pcp_disagg_mamba_block_table_dimensions(monkeypatch):
    monkeypatch.setattr(
        runner_mod, "get_pcp_group", lambda: SimpleNamespace(world_size=8)
    )
    # Simulate disaggregated serving where Mamba physical block size is 2048
    # (rounded up power-of-two fit size for TP=2 decode).
    # With max_model_len = 4096 and mamba_block_size = 2048, the block table
    # is allocated with exactly 2 columns ([0, 1]).
    # Under CP=8, each logical column spans 2048 * 8 = 16384 logical tokens.
    max_model_len = 4096
    mamba_block_size = 2048
    num_cols = max_model_len // mamba_block_size  # 2 columns

    fake, _ = _make_self(
        ["a"], [32], [[[5, 6]]], num_cols=num_cols, state_block_size=mamba_block_size
    )
    _collect(fake, _sched({"a": 1}))

    assert fake._mamba_state_pos["a"] == 0
    assert fake._pending_mamba_state_copies == []


def test_pcp_disagg_mamba_block_stride_comparison(monkeypatch):
    """Documents the two historical wrong strides against the correct one.

    The collector must stride mamba tables by the mamba groups' physical
    block size times the CP world; the two bugs both strode by an
    attention-derived size instead. Each wrong stride is simulated here by
    installing it as ``_mamba_state_block_size``.
    """
    monkeypatch.setattr(
        runner_mod, "get_pcp_group", lambda: SimpleNamespace(world_size=8)
    )

    # Wrong stride 1 (pre-PR172): attention block_size=16 with no cp factor,
    # i.e. an effective stride of 16 logical tokens per column.
    # At token 32, curr = 32 // 16 = 2 -> IndexError on a 2-column table.
    fake_bug, _ = _make_self(
        ["a"], [32], [[[5, 6]]], num_cols=2, state_block_size=16 // 8
    )
    with pytest.raises(IndexError):
        _collect(fake_bug, _sched({"a": 1}))

    # Wrong stride 2 (PR 172): attention block_size * cp = 16 * 8 = 128.
    # Survives token 32 (32 // 128 = 0) -- the CI's short prompts hid it...
    fake_pr172, _ = _make_self(["a"], [32], [[[5, 6]]], num_cols=2, state_block_size=16)
    _collect(fake_pr172, _sched({"a": 1}))
    assert fake_pr172._mamba_state_pos["a"] == 0

    # ...but any sequence past 2 columns * 128 tokens crashes again:
    # curr = 256 // 128 = 2 -> IndexError.
    fake_pr172_large, _ = _make_self(
        ["a"], [256], [[[5, 6]]], num_cols=2, state_block_size=16
    )
    with pytest.raises(IndexError):
        _collect(fake_pr172_large, _sched({"a": 1}))

    # Correct stride: the mamba groups' physical block size (2048), giving
    # 2048 * 8 = 16384 logical tokens per column.
    fake_mamba_true, _ = _make_self(
        ["a"], [256], [[[5, 6]]], num_cols=2, state_block_size=2048
    )
    _collect(fake_mamba_true, _sched({"a": 1}))
    assert fake_mamba_true._mamba_state_pos["a"] == 0


def test_cache_hit_resume_copies_from_checkpoint():
    # No prior state_pos: a resumed request's prev block is derived from its
    # computed-token count (the cached prefix boundary), then seeded forward.
    fake, _ = _make_self(["b"], [2 * BLOCK_SIZE], [[[9, 10, 11, 12]]])
    _collect(fake, _sched({"b": BLOCK_SIZE}))
    assert fake._mamba_state_pos["b"] == 2
    assert _real_pairs(fake._pending_mamba_state_copies[0]) == [(10, 11)]


def test_cache_hit_uses_mamba_group_block_size():
    mamba_block_size = 768
    fake, _ = _make_self(
        ["b"],
        [2 * mamba_block_size],
        [[[5, 6, 7, 8, 9, 10]]],
        state_block_size=mamba_block_size,
    )
    # The runner's constructor-time attention scalars can still contain the
    # input value after the platform derives the physical Mamba geometry.
    fake.block_size = 16

    _collect(fake, _sched({"b": mamba_block_size}))

    assert fake._mamba_state_pos["b"] == 2
    assert _real_pairs(fake._pending_mamba_state_copies[0]) == [(6, 7)]


def test_decode_within_block_no_copy():
    fake, _ = _make_self(
        ["a"], [3 * BLOCK_SIZE - 1], [[[5, 6, 7, 8]]], state_pos={"a": 2}
    )
    _collect(fake, _sched({"a": 1}))
    assert fake._pending_mamba_state_copies == []
    assert fake._mamba_state_pos["a"] == 2


def test_decode_boundary_crossing_copies():
    fake, _ = _make_self(["a"], [3 * BLOCK_SIZE], [[[5, 6, 7, 8]]], state_pos={"a": 2})
    _collect(fake, _sched({"a": 1}))
    assert fake._mamba_state_pos["a"] == 3
    assert _real_pairs(fake._pending_mamba_state_copies[0]) == [(7, 8)]


# --- request lifecycle / windowing --------------------------------------


def test_stale_request_positions_are_forgotten():
    # Finished requests no longer own KV state.
    fake, _ = _make_self(
        ["live"], [2 * BLOCK_SIZE], [[[5, 6, 7, 8]]], state_pos={"live": 1, "gone": 3}
    )
    _collect(fake, _sched({"live": BLOCK_SIZE}))
    assert "gone" not in fake._mamba_state_pos
    assert "live" in fake._mamba_state_pos


@pytest.mark.parametrize("scheduled", [1, 4])
@pytest.mark.parametrize("offset", [0, 1])
def test_unscheduled_request_resumes_last_written_checkpoint(scheduled, offset):
    """Rejection can leave the committed position before the written state column."""
    offsets = torch.zeros(NUM_BLOCKS, dtype=torch.int32)
    offsets[6] = offset
    fake, raws = _make_self(
        ["a"],
        [BLOCK_SIZE - 1],
        [[[5, 6, 7, 8, 9]]],
        state_pos={"a": 1},
        ckpt_window=4,
        read_offsets=offsets,
    )
    # Each offset corresponds to a legal four-token window ending in column 1
    # and accepting offset + 1 inputs, leaving computed == BLOCK_SIZE - 1.
    raw = raws[0]
    raw[5].fill_(float("nan"))
    raw[6:10] = torch.arange(4).unsqueeze(1).expand(4, STATE_DIM) + 100
    batch_a = fake.input_batch
    batch_b, _ = _make_self(["b"], [10], [[[15, 16, 17, 18]]])
    fake.requests["b"] = object()
    fake.input_batch = batch_b.input_batch
    _collect(fake, _sched({"b": 1}))
    fake.input_batch = batch_a
    _collect(fake, _sched({"a": scheduled}))
    for buffers, src, dst in fake._pending_mamba_state_copies:
        buffers[0][dst.long()] = buffers[0][src.long()].clone()
    column = (BLOCK_SIZE - 1 + scheduled - 1) // BLOCK_SIZE
    base = 5 + column
    actual = raw[base + int(offsets[base])]
    torch.testing.assert_close(actual, torch.full_like(actual, 100 + offset))


def test_start_index_window_skips_other_rows():
    # num_reqs covers only a sub-window; rows outside it are untouched.
    fake, _ = _make_self(
        ["a", "b"],
        [2 * BLOCK_SIZE, 2 * BLOCK_SIZE],
        [[[5, 6, 7, 8], [9, 10, 11, 12]]],
        state_pos={"a": 1, "b": 1},
    )
    TPUModelRunner._collect_mamba_state_seed_copies(
        fake, _sched({"a": BLOCK_SIZE, "b": BLOCK_SIZE}), 1, 1
    )
    # only row 1 (req "b") processed
    assert fake._mamba_state_pos["b"] == 2
    assert fake._mamba_state_pos["a"] == 1
    assert _real_pairs(fake._pending_mamba_state_copies[0]) == [(10, 11)]


# --- pool / group structure ---------------------------------------------


def test_no_plan_is_noop():
    # Non-align modes leave the copy plan empty => collector does nothing.
    fake, _ = _make_self(["a"], [2 * BLOCK_SIZE], [[[5, 6, 7, 8]]], state_pos={"a": 1})
    fake._mamba_copy_plan = []
    _collect(fake, _sched({"a": BLOCK_SIZE}))
    assert fake._pending_mamba_state_copies == []


def test_null_block_pairs_filtered():
    # Block 0 is vLLM's null block; a pair touching it is skipped, not copied.
    fake, _ = _make_self(["a"], [BLOCK_SIZE], [[[3, 0]]], state_pos={"a": 0})
    _collect(fake, _sched({"a": 1}))
    assert fake._mamba_state_pos["a"] == 1
    # src=3, dst=0 (col1) => filtered => nothing staged.
    assert fake._pending_mamba_state_copies == []


def test_multiple_mamba_groups_get_independent_copies():
    fake, raws = _make_self(
        ["a"],
        [2 * BLOCK_SIZE],
        [[[5, 6, 7, 8]], [[15, 16, 17, 18]]],
        state_pos={"a": 1},
    )
    _collect(fake, _sched({"a": BLOCK_SIZE}))
    # Each group lives on its own raw buffer here, so each gets its own
    # program; groups sharing a buffer set would be merged into one.
    staged = {
        tuple(id(r) for r in s[0]): _real_pairs(s)
        for s in fake._pending_mamba_state_copies
    }
    assert staged[(id(raws[0]),)] == [(6, 7)]
    assert staged[(id(raws[1]),)] == [(16, 17)]


def test_pairs_padded_to_bucket_ladder():
    # 3 real pairs pad up to the first bucket (8); 9 pairs to the next (32).
    fake, _ = _make_self(
        ["a", "b", "c"],
        [2 * BLOCK_SIZE] * 3,
        [[[5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]],
        state_pos={"a": 1, "b": 1, "c": 1},
    )
    _collect(fake, _sched({"a": BLOCK_SIZE, "b": BLOCK_SIZE, "c": BLOCK_SIZE}))
    _raws, src_t, _dst_t = fake._pending_mamba_state_copies[0]
    assert len(src_t) == 8
    assert _real_pairs(fake._pending_mamba_state_copies[0]) == [
        (6, 7),
        (10, 11),
        (14, 15),
    ]


# --- apply path ---------------------------------------------------------


def test_flush_applies_and_clears(monkeypatch):
    calls = []
    monkeypatch.setattr(
        runner_mod,
        "copy_mamba_state_blocks",
        lambda raws, src, dst: calls.append(
            ([id(r) for r in raws], src.tolist(), dst.tolist())
        ),
    )
    fake, raws = _make_self(
        ["a"], [2 * BLOCK_SIZE], [[[5, 6, 7, 8]]], state_pos={"a": 1}
    )
    _collect(fake, _sched({"a": BLOCK_SIZE}))
    TPUModelRunner._flush_mamba_state_seed_copies(fake)
    assert len(calls) == 1
    assert calls[0][0] == [id(raws[0])]
    assert fake._pending_mamba_state_copies == []


def test_flush_block_major_copies_rows(monkeypatch):
    from vllm_torchtpu.block_major_pool import BlockMajorPoolLayout

    calls = []
    monkeypatch.setattr(
        runner_mod,
        "copy_mamba_state_rows",
        lambda pool, src, dst, num_pools, split: calls.append(
            (id(pool), src.tolist(), dst.tolist(), (num_pools, split))
        ),
    )
    layout = BlockMajorPoolLayout(
        num_blocks=NUM_BLOCKS, num_pools=4, split=3, pool_index_by_layer={}
    )
    fake, raws = _make_self(
        ["a"], [2 * BLOCK_SIZE], [[[5, 6, 7, 8]]], state_pos={"a": 1}, bm_layout=layout
    )
    _collect(fake, _sched({"a": BLOCK_SIZE}))
    TPUModelRunner._flush_mamba_state_seed_copies(fake)
    assert len(calls) == 1
    pool_id, src, dst, geometry = calls[0]
    assert pool_id == id(raws[0])
    assert geometry == (4, 3)
    assert (src[0], dst[0]) == (6, 7)
    assert fake._pending_mamba_state_copies == []


# --- split expansion (batched-RPA kernel-granular pool birth, #405) ------


@pytest.mark.skipif(
    not _HAS_SPLIT, reason="split expansion only exists on the batched-RPA PR"
)
def test_split_expansion_fans_out_pairs():
    # split=3: manager pair (6,7) fans out to 3 consecutive kernel-block pairs
    # (6*3+j, 7*3+j) for j in 0..2.
    fake, _ = _make_self(
        ["a"], [2 * BLOCK_SIZE], [[[5, 6, 7, 8]]], state_pos={"a": 1}, split=3
    )
    _collect(fake, _sched({"a": BLOCK_SIZE}))
    assert _real_pairs(fake._pending_mamba_state_copies[0]) == [
        (18, 21),
        (19, 22),
        (20, 23),
    ]


def test_block_major_pool_keeps_manager_pairs():
    # Merged block-major pools copy full manager rows (`_pool_block_split == 1`),
    # keeping manager block pair `(6, 7)` unexpanded despite `layout.split == 3`.
    from vllm_torchtpu.block_major_pool import BlockMajorPoolLayout

    layout = BlockMajorPoolLayout(
        num_blocks=NUM_BLOCKS, num_pools=4, split=3, pool_index_by_layer={}
    )
    fake, _ = _make_self(
        ["a"], [2 * BLOCK_SIZE], [[[5, 6, 7, 8]]], state_pos={"a": 1}, bm_layout=layout
    )
    _collect(fake, _sched({"a": BLOCK_SIZE}))
    assert _real_pairs(fake._pending_mamba_state_copies[0]) == [(6, 7)]


# --- speculative decoding: the checkpoint group slides with the state ----
#
# With `num_speculative_blocks = window - 1`, vLLM's MambaManager appends a
# block and never shifts, so when the state column advances the whole
# checkpoint group slides one column right: what was checkpoint 1 becomes the
# state block, checkpoint 2 becomes checkpoint 1, and a fresh (stateless)
# block appears at the end. Seeding the new state block from the OLD state
# block would leave the request resuming one checkpoint late. What has to
# move is the checkpoint it is about to resume from, which lands as
# checkpoint 0 of the new group -- so the read offset resets to 0.


def _spec_self(offset, *, window=3, row=(10, 11, 12, 13), split=1):
    """One request about to cross from state column 0 to column 1.

    Pre-crossing the group is blocks (10, 11, 12) with the state at 10;
    post-crossing the manager has appended 13 and the group is (11, 12, 13).
    ``offset`` is the read offset parked on the old state block, i.e. the
    checkpoint of the request's last accepted token.
    """
    read_offsets = torch.zeros(NUM_BLOCKS, dtype=torch.int32)
    read_offsets[row[0]] = offset
    return _make_self(
        ["a"],
        [BLOCK_SIZE],
        [[list(row)]],
        state_pos={"a": 0},
        ckpt_window=window,
        read_offsets=read_offsets,
        split=split,
    )


@pytest.mark.parametrize("offset,expected_src", [(0, 10), (1, 11), (2, 12)])
def test_spec_crossing_seeds_from_the_resumed_checkpoint(offset, expected_src):
    fake, _ = _spec_self(offset)
    _collect(fake, _sched({"a": 1}))
    assert _real_pairs(fake._pending_mamba_state_copies[0]) == [(expected_src, 11)]


def test_spec_crossing_does_not_carry_the_stale_state_block():
    # Regression: seeding from the old state block (10) regardless of the
    # offset left the request one checkpoint late, and at the top of the
    # window pointed it at the freshly appended block, which holds no state.
    fake, _ = _spec_self(2)
    _collect(fake, _sched({"a": 1}))
    srcs = [s for s, _ in _real_pairs(fake._pending_mamba_state_copies[0])]
    assert srcs == [12] and 10 not in srcs


@pytest.mark.parametrize("offset", [0, 1, 2])
def test_spec_crossing_resets_the_read_offset(offset):
    # The seeded checkpoint IS checkpoint 0 of the post-crossing group.
    fake, _ = _spec_self(offset)
    _collect(fake, _sched({"a": 1}))
    assert int(fake.mamba_slot_read_offsets[11]) == 0


def test_spec_crossing_offset_past_the_row_falls_back_to_the_state_block():
    # A row too short to hold the whole group must not gather out of range.
    fake, _ = _spec_self(2, window=3, row=(10, 11))
    _collect(fake, _sched({"a": 1}))
    assert _real_pairs(fake._pending_mamba_state_copies[0]) == [(10, 11)]


@pytest.mark.skipif(
    not _HAS_SPLIT, reason="split expansion only exists on the batched-RPA PR"
)
def test_spec_crossing_fans_out_pool_split():
    # The device-side source selection still expands to kernel blocks.
    fake, _ = _spec_self(2, split=3)
    _collect(fake, _sched({"a": 1}))
    assert _real_pairs(fake._pending_mamba_state_copies[0]) == [
        (36, 33),
        (37, 34),
        (38, 35),
    ]


def test_non_spec_crossing_keeps_the_state_block_source():
    # window == 1: no checkpoint group, so the old state block is the source
    # and its offset migrates to the new state block unchanged.
    read_offsets = torch.zeros(NUM_BLOCKS, dtype=torch.int32)
    read_offsets[7] = 3
    fake, _ = _make_self(
        ["a"],
        [3 * BLOCK_SIZE],
        [[[5, 6, 7, 8]]],
        state_pos={"a": 2},
        ckpt_window=1,
        read_offsets=read_offsets,
    )
    _collect(fake, _sched({"a": 1}))
    assert _real_pairs(fake._pending_mamba_state_copies[0]) == [(7, 8)]
    assert int(fake.mamba_slot_read_offsets[8]) == 3


# --- copy-plan pool split derivation -----------------------------------------


def _copy_plan_split(
    raw_shape, raw_dtype, manager_tokens, page_bytes, num_speculative_blocks=0, **fields
):
    """Run `_build_mamba_copy_plan` on a minimal config (runner `fields`
    override the fake's); return the split."""
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheTensor, MambaSpec

    spec = MambaSpec(
        shapes=((3, 4), (2, 2)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=manager_tokens,
        page_size_padded=page_bytes,
    )
    raw = torch.zeros(raw_shape, dtype=raw_dtype)
    kv_cache_config = SimpleNamespace(
        num_blocks=raw.nbytes // page_bytes,
        kv_cache_tensors=[
            KVCacheTensor(
                size=raw.nbytes,
                layers=["model.layers.0.lin"],
                layer_stride=raw.nbytes,
                block_stride=page_bytes,
            )
        ],
        kv_cache_groups=[
            KVCacheGroup.from_layers(
                {
                    "model.layers.0.lin": MambaManager.layer_config(
                        spec, num_speculative_blocks=num_speculative_blocks
                    )
                }
            )
        ],
    )
    fake = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        _mamba_copy_plan=None,
        _mamba_state_block_size=None,
        _pool_block_split=1,
        _two_slot_ckpts=False,
    )
    for name, value in fields.items():
        setattr(fake, name, value)
    fake._mamba_column_stride = lambda: TPUModelRunner._mamba_column_stride(fake)
    TPUModelRunner._build_mamba_copy_plan(
        fake, kv_cache_config, {"model.layers.0.lin": raw}, None
    )
    return fake._pool_block_split


@pytest.mark.parametrize("manager_tokens,allowed", [(256, True), (4, True), (3, False)])
def test_two_slot_copy_plan_needs_mamba_blocks_of_one_verify_window(
    manager_tokens, allowed
):
    # A verify window of 3 drafts must complete at most one mamba block.
    kernel_block_bytes = 2 * 64 * 2 * 128 * 2
    args = ((16, 2, 64, 2, 128), torch.bfloat16, manager_tokens, kernel_block_bytes)
    fields = dict(
        _two_slot_ckpts=True,
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
    )
    if allowed:
        _copy_plan_split(*args, num_speculative_blocks=1, **fields)
    else:
        with pytest.raises(ValueError, match="one verify window"):
            _copy_plan_split(*args, num_speculative_blocks=1, **fields)


def test_two_slot_copy_plan_refuses_a_group_with_other_speculative_blocks():
    # A mamba group whose layers keep one block per window position does not
    # run the two-slot kernel.
    kernel_block_bytes = 2 * 64 * 2 * 128 * 2
    args = ((16, 2, 64, 2, 128), torch.bfloat16, 256, kernel_block_bytes)
    fields = dict(
        _two_slot_ckpts=True,
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
    )
    with pytest.raises(ValueError, match="declares 3 speculative blocks"):
        _copy_plan_split(*args, num_speculative_blocks=3, **fields)


def test_copy_plan_block_major_maps_every_region_to_the_merged_pool():
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
    )
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheGroup,
        KVCacheTensor,
        MambaSpec,
    )

    from vllm_torchtpu.block_major_pool import BlockMajorPoolLayout

    page_bytes = 64 * 1024
    num_blocks = 4
    attn = AttentionSpec(
        block_size=64,
        num_kv_heads=2,
        head_size=128,
        dtype=torch.bfloat16,
        page_size_padded=page_bytes,
    )
    mamba = MambaSpec(
        block_size=64,
        shapes=((2, 8),),
        dtypes=(torch.bfloat16,),
        page_size_padded=page_bytes,
    )
    pool_bytes = num_blocks * page_bytes
    kv_cache_config = SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=2 * pool_bytes,
                layers=["a.0", "a.1"],
                layer_stride=pool_bytes,
                block_stride=page_bytes,
            ),
            KVCacheTensor(
                size=2 * pool_bytes,
                layers=["m.0", "m.1"],
                layer_stride=pool_bytes,
                block_stride=page_bytes,
            ),
        ],
        kv_cache_groups=[
            KVCacheGroup.from_layers(
                dict.fromkeys(["a.0", "a.1"], FullAttentionManager.layer_config(attn))
            ),
            KVCacheGroup.from_layers(
                dict.fromkeys(["m.0", "m.1"], MambaManager.layer_config(mamba))
            ),
        ],
    )
    # Merged pool with 1 row per 64-token manager block
    # (2 regions x 2 32-token kernel blocks).
    pool = torch.zeros((num_blocks, 2 * 2, 32, 4, 128), dtype=torch.bfloat16)
    layout = BlockMajorPoolLayout(
        num_blocks=num_blocks, num_pools=2, split=2, pool_index_by_layer={}
    )
    fake = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        _mamba_copy_plan=None,
        _mamba_state_block_size=None,
        _pool_block_split=1,
        _two_slot_ckpts=False,
    )
    TPUModelRunner._build_mamba_copy_plan(
        fake,
        kv_cache_config,
        {name: pool for name in ("a.0", "a.1", "m.0", "m.1")},
        layout,
    )
    assert fake._mamba_copy_plan == [(1, [pool])]
    # Rows correspond to manager blocks, so seed copies use unexpanded
    # manager block IDs.
    assert fake._pool_block_split == 1


def test_copy_plan_split_is_one_for_token_packed_mla_pool():
    # MLA pool: a 214-token manager block is one pool block of 107 packed
    # rows (2 tokens each) x 2560 B; a row count of 107 must not read as a
    # 214 // 107 = 2 split.
    split = _copy_plan_split(
        (8, 107, 2, 640),
        torch.bfloat16,
        manager_tokens=214,
        page_bytes=107 * 2 * 640 * 2,
    )
    assert split == 1


def test_copy_plan_split_from_kernel_granular_rpa_pool():
    # RPA pool born at kernel granularity: a 256-token manager block spans
    # four 64-token kernel blocks.
    manager_page = 256 * 1024
    kernel_page = 64 * 1024
    raw_numel_per_block = kernel_page // 2  # bf16
    split = _copy_plan_split(
        (16, 64, raw_numel_per_block // 64),
        torch.bfloat16,
        manager_tokens=256,
        page_bytes=manager_page,
    )
    assert split == 4


def test_copy_plan_split_for_seq_on_lane_pool():
    # SEQ_ALONG_LANE / HND pool: the token axis is LAST — (blocks, kv_heads*2,
    # head_dim/packing, packing, tokens). The bytes-based split does not care
    # which axis holds tokens: a 256-token manager block spans two 128-token
    # kernel blocks either way.
    kernel_block_bytes = 2 * 64 * 2 * 128 * 2  # (kv2, hd/2, packing, 128 tok)
    split = _copy_plan_split(
        (16, 2, 64, 2, 128),
        torch.bfloat16,
        manager_tokens=256,
        page_bytes=2 * kernel_block_bytes,
    )
    assert split == 2


@pytest.mark.parametrize("offset", [0, 1, 2, 3])
@pytest.mark.parametrize("computed,scheduled", [(384, 1), (382, 4)])
def test_new_owner_crossing_ignores_recycled_checkpoint_offset(
    offset, computed, scheduled
):
    offsets = torch.zeros(NUM_BLOCKS, dtype=torch.int32)
    offsets[10] = offset
    offsets[20] = offset
    fake, raws = _make_self(
        ["new"],
        [computed],
        [[[10, 11, 12, 13, 14]], [[20, 21, 22, 23, 24]]],
        state_block_size=384,
        ckpt_window=4,
        read_offsets=offsets,
    )
    fake._mamba_offset_seeded.clear()
    for raw in raws:
        raw.copy_(torch.arange(NUM_BLOCKS).unsqueeze(1).expand_as(raw))
    _collect(fake, _sched({"new": scheduled}))
    for staged, src, dst in zip(fake._pending_mamba_state_copies, [10, 20], [11, 21]):
        assert _real_pairs(staged) == [(src, dst)]
        buffers, src_t, dst_t = staged
        buffers[0][dst_t.long()] = buffers[0][src_t.long()]
        assert torch.all(buffers[0][dst] == src)
        assert int(offsets[src]) == offset  # Do not mutate shared source metadata.
        assert int(offsets[dst]) == 0
    assert fake._mamba_offset_seeded == set()  # First-forward reset owns this mark.


@pytest.mark.parametrize("offset", [1, 2, 3])
def test_new_and_live_owners_share_checkpoint_selection_path(offset):
    offsets = torch.zeros(NUM_BLOCKS, dtype=torch.int32)
    offsets[10] = offsets[20] = offset
    fake, _ = _make_self(
        ["new", "live"],
        [384, 384],
        [[[10, 11, 12, 13, 14], [20, 21, 22, 23, 24]]],
        state_block_size=384,
        ckpt_window=4,
        read_offsets=offsets,
    )
    fake._mamba_offset_seeded.remove("new")
    _collect(fake, _sched({"new": 1, "live": 1}))
    assert _real_pairs(fake._pending_mamba_state_copies[0]) == [
        (10, 11),
        (20 + offset, 21),
    ]


def test_new_owner_without_crossing_leaves_source_selection_to_forward_reset():
    fake, _ = _spec_self(3, window=4, row=(10, 11, 12, 13, 14))
    fake._mamba_offset_seeded.clear()
    fake.input_batch.num_computed_tokens_cpu[0] = BLOCK_SIZE - 2
    _collect(fake, _sched({"a": 1}))
    assert fake._pending_mamba_state_copies == []
    assert int(fake.mamba_slot_read_offsets[10]) == 3


@pytest.mark.parametrize("rejected", [1, 2, 3])
@pytest.mark.parametrize("cp_world", [1, 2])
def test_async_rejections_seed_only_at_actual_state_crossing(
    monkeypatch, rejected, cp_world
):
    """A rejected checkpoint must never become the next block's live state."""
    monkeypatch.setattr(
        runner_mod, "get_pcp_group", lambda: SimpleNamespace(world_size=cp_world)
    )
    stride = 384 * cp_world
    fake, pools = _make_self(
        ["a"],
        [stride - 4 + rejected],
        [[[5, 6, 7, 8, 9]]],
        state_pos={"a": 0},
        state_block_size=384,
        ckpt_window=4,
        read_offsets=torch.zeros(NUM_BLOCKS, dtype=torch.int32),
    )
    sampled = torch.tensor([[77] * (4 - rejected) + [-1] * rejected])
    fake.scheduler_config = SimpleNamespace(async_scheduling=True)
    fake.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    fake._pre_async_results = SimpleNamespace(
        req_id_to_index_copy={"a": 0},
        num_draft_per_req={0: 3},
        spec_decode_num_rejected_tokens=torch.tensor([rejected]),
        wait_for_copy=lambda: sampled,
    )
    _collect(fake, _sched({"a": 4}))
    assert fake._pending_mamba_state_copies == []
    assert fake._mamba_state_pos["a"] == 0
    for i in range(4):
        pools[0][5 + i].fill_(1000 + i)
    fake.mamba_slot_read_offsets[5] = 3 - rejected
    fake.input_batch.num_computed_tokens_cpu[0] += 4 - rejected
    _collect(fake, _sched({"a": 4}))
    assert _real_pairs(fake._pending_mamba_state_copies[0]) == [(8 - rejected, 6)]
    for source, destination in _real_pairs(fake._pending_mamba_state_copies[0]):
        pools[0][destination].copy_(pools[0][source].clone())
    assert pools[0][6, 0].item() == 1003 - rejected
    assert fake.mamba_slot_read_offsets[6].item() == 0


def test_async_state_seed_away_from_boundary_does_not_wait():
    fake, _ = _make_self(
        ["a"], [100], [[[5, 6, 7, 8]]], state_pos={"a": 0}, state_block_size=384
    )

    def unexpected_wait():
        raise AssertionError("Copy must not be awaited away from a boundary")

    fake.scheduler_config = SimpleNamespace(async_scheduling=True)
    fake.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    fake._pre_async_results = SimpleNamespace(
        req_id_to_index_copy={"a": 0},
        num_draft_per_req={0: 3},
        spec_decode_num_rejected_tokens=torch.tensor([3]),
        wait_for_copy=unexpected_wait,
    )
    _collect(fake, _sched({"a": 4}))
    assert fake._pending_mamba_state_copies == []


def test_async_state_seed_uses_previous_request_order():
    fake, _ = _make_self(
        ["b", "a"],
        [100, 383],
        [[[10, 11, 12, 13, 14], [5, 6, 7, 8, 9]]],
        state_pos={"a": 0, "b": 0},
        state_block_size=384,
        ckpt_window=4,
        read_offsets=torch.zeros(NUM_BLOCKS, dtype=torch.int32),
    )
    fake.scheduler_config = SimpleNamespace(async_scheduling=True)
    fake.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    fake._pre_async_results = SimpleNamespace(
        req_id_to_index_copy={"a": 0, "b": 1},
        num_draft_per_req={0: 3, 1: 3},
        wait_for_copy=lambda: torch.tensor([[77, -1, -1, -1], [77, 88, 99, 11]]),
    )
    before = fake.input_batch.num_computed_tokens_cpu.copy()
    _collect(fake, _sched({"a": 4, "b": 4}))
    assert fake._pending_mamba_state_copies == []
    np.testing.assert_array_equal(fake.input_batch.num_computed_tokens_cpu, before)


def test_async_state_seed_can_return_to_previous_column_after_rejection():
    fake, pools = _make_self(
        ["a"],
        [386],
        [[[5, 6, 7, 8, 9]]],
        state_pos={"a": 1},
        state_block_size=384,
        ckpt_window=4,
        read_offsets=torch.zeros(NUM_BLOCKS, dtype=torch.int32),
    )
    pools[0][6].fill_(42)
    fake.scheduler_config = SimpleNamespace(async_scheduling=True)
    fake.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    fake._pre_async_results = SimpleNamespace(
        req_id_to_index_copy={"a": 0},
        num_draft_per_req={0: 3},
        wait_for_copy=lambda: torch.tensor([[77, -1, -1, -1]]),
    )
    _collect(fake, _sched({"a": 1}))
    assert fake._mamba_state_pos["a"] == 0
    assert _real_pairs(fake._pending_mamba_state_copies[0]) == [(6, 5)]
    for source, destination in _real_pairs(fake._pending_mamba_state_copies[0]):
        pools[0][destination].copy_(pools[0][source].clone())
    assert pools[0][5, 0].item() == 42


def test_async_state_seed_keeps_actual_crossing_when_all_drafts_accepted():
    offsets = torch.zeros(NUM_BLOCKS, dtype=torch.int32)
    offsets[5] = 3
    fake, _ = _make_self(
        ["a"],
        [383],
        [[[5, 6, 7, 8, 9]]],
        state_pos={"a": 0},
        state_block_size=384,
        ckpt_window=4,
        read_offsets=offsets,
    )
    fake.scheduler_config = SimpleNamespace(async_scheduling=True)
    fake.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    fake._pre_async_results = SimpleNamespace(
        req_id_to_index_copy={"a": 0},
        num_draft_per_req={0: 3},
        wait_for_copy=lambda: torch.tensor([[77, 88, 99, 11]]),
    )
    _collect(fake, _sched({"a": 4}))
    assert fake._mamba_state_pos["a"] == 1
    assert _real_pairs(fake._pending_mamba_state_copies[0]) == [(8, 6)]


# --- internal prefill checkpoints -------------------------------------------
#
# A step that ends at seq_len has its prefill checkpoint block at column
# cdiv(seq_len, B) - 2, one before the state column. It lies strictly between
# the seed source (the previous state column) and destination (the new one),
# so no seed copy reads or writes it in the step that exports it. The tables
# below are the worker's append-only rows that MambaManager produces (vLLM
# #59759 moves a spec block into the checkpoint column), scaled from B = 3072
# to B = BLOCK_SIZE.

_B = BLOCK_SIZE


def _ckpt_units(num_hash_lookahead_tokens):
    return PrefillCheckpointUnits(
        hash_block_size=_B,
        cache_hit_alignment_tokens=_B,
        mamba_block_size=_B,
        alignment=64,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
    )


def _ckpt_block(units, row, computed, scheduled):
    """The block the step's prefill checkpoint is exported into, or None."""
    offsets = np.zeros(1, dtype=np.int32)
    units.fill_offsets(offsets, np.array([computed + scheduled]), np.array([scheduled]))
    if offsets[0] == 0:
        return None
    return row[(computed + scheduled - 1) // _B - 1]


# (steps, num_hash_lookahead_tokens): each step is (computed, scheduled, worker
# row after the step's allocation, expected seed pairs, expect a checkpoint).
# MTP hashes one lookahead token.
_CKPT_LAYOUTS = {
    # 8191 tokens in one chunk with MTP: [null, ckpt, state, spec]; the next
    # verify step crosses from the state into the spec column.
    "one_chunk_mtp": (
        [
            (0, 2 * _B + 255, [0, 4, 5, 6], [], True),
            (2 * _B + 255, 2, [0, 4, 5, 6], [(5, 6)], False),
        ],
        1,
    ),
    # 22000 tokens as [15360, 22000] with MTP: chunk 2 relocates chunk 1's
    # spec block 8 into its checkpoint column 6.
    "two_chunks_mtp_relocated": (
        [
            (0, 5 * _B, [0, 0, 0, 6, 7, 8], [], True),
            (5 * _B, 2 * _B + 41, [0, 0, 0, 6, 7, 8, 8, 11, 12], [(7, 11)], True),
        ],
        1,
    ),
    # 19456 tokens as [15360, 19456] without MTP: checkpoint at column 5.
    "two_chunks_no_mtp": (
        [
            (0, 5 * _B, [0, 0, 0, 6, 7], [], True),
            (5 * _B, _B + 85, [0, 0, 0, 6, 7, 9, 10], [(7, 10)], True),
        ],
        0,
    ),
}


@pytest.mark.parametrize("window", [1, 2])
@pytest.mark.parametrize("layout", sorted(_CKPT_LAYOUTS))
def test_prefill_checkpoint_block_is_never_a_seed_copy_operand(layout, window):
    steps, num_hash_lookahead_tokens = _CKPT_LAYOUTS[layout]
    units = _ckpt_units(num_hash_lookahead_tokens)
    fake, _ = _make_self(
        ["a"],
        [0],
        [[[0]]],
        num_cols=12,
        ckpt_window=window,
        # Prefill steps leave every read offset at 0.
        read_offsets=(
            torch.zeros(NUM_BLOCKS, dtype=torch.int32) if window > 1 else None
        ),
    )
    table = fake.input_batch.block_table[1].get_cpu_tensor()
    for computed, scheduled, row, expected_pairs, expect_ckpt in steps:
        fake.input_batch.num_computed_tokens_cpu[0] = computed
        table[0, : len(row)] = torch.tensor(row, dtype=torch.int32)
        fake._pending_mamba_state_copies = []

        _collect(fake, _sched({"a": scheduled}))

        pairs = [
            pair
            for staged in fake._pending_mamba_state_copies
            for pair in _real_pairs(staged)
        ]
        assert pairs == expected_pairs
        ckpt = _ckpt_block(units, row, computed, scheduled)
        assert (ckpt is not None) == expect_ckpt
        if ckpt is not None:
            assert ckpt != 0
            assert all(ckpt not in pair for pair in pairs)


@pytest.mark.parametrize("split", [1, 2, 3])
@pytest.mark.parametrize("num_crossings", [1, 5, 9])
def test_spec_seed_copies_split_lands_on_bucket_ladder(split, num_crossings):
    offsets = torch.zeros(128, dtype=torch.int32)
    offsets[10] = 2
    fake, _ = _spec_self(0, window=3, split=split)
    fake.mamba_slot_read_offsets = offsets
    rows = []
    expected_pairs = []
    for i in range(num_crossings):
        base = 10 + 4 * i
        new_owner = int(i % 2 == 1)
        dst = base + 3
        ckpts = [base, base + 1, base + 2]
        rows.append([base, new_owner, 1, dst, *ckpts])
        picked = ckpts[0] if new_owner else ckpts[int(offsets[base])]
        for j in range(split):
            expected_pairs.append((picked * split + j, dst * split + j))

    src_t, dst_t = fake._spec_seed_copies(rows, window=3)
    expected_len = TPUModelRunner._bucket_len(num_crossings * split)
    assert src_t.shape == (expected_len,)
    assert dst_t.shape == (expected_len,)
    actual_pairs = [(s, d) for s, d in zip(src_t.tolist(), dst_t.tolist()) if s or d]
    assert actual_pairs == expected_pairs


def _seed_rows_case(split, two_slot=False):
    """Read offsets, packed rows and out_len of a live and a new owner (two
    live owners and a new one under two-slot checkpoints)."""
    offsets = torch.zeros(32, dtype=torch.int32)
    offsets[5] = 2
    offsets[10] = 1
    rows = [
        spec_seed_rows.spec_row(5, False, 8, [5, 6, 7]),  # offset 2 -> block 7
        spec_seed_rows.spec_row(10, True, 13, [10, 11, 12]),  # new owner -> 10
    ]
    window = 3
    if two_slot:
        # Codes 1 + 2 * 3 (start block 1) and 2 * 2 (start block 0); the new
        # owner's block keeps a stale 1 + 2 * 2 with two tokens pending.
        offsets[5], offsets[10], offsets[20] = 1 + 2 * 3, 1 + 2 * 2, 2 * 2
        rows = [
            spec_seed_rows.spec_row(5, False, 8, [5, 6]),  # -> 6, code 2 * 3
            spec_seed_rows.spec_row(10, True, 13, [10, 11]),  # -> 10, code 0
            spec_seed_rows.spec_row(20, False, 22, [20, 21]),  # -> 20, code 2 * 2
        ]
        window = 2
    out_len = TPUModelRunner._bucket_len(len(rows) * split)
    packed = spec_seed_rows.pack_rows(rows, out_len, split, window=window)
    assert tuple(packed.shape) == spec_seed_rows.packed_shape(out_len, split, window)
    return offsets, packed, out_len


@pytest.mark.parametrize("two_slot", [False, True])
@pytest.mark.parametrize("split", [1, 2, 3])
def test_spec_seed_rows_impl_fullgraph_compile(split, two_slot):
    offsets, packed, out_len = _seed_rows_case(split, two_slot)
    ref = spec_seed_rows.spec_seed_rows_impl(offsets, packed, split, out_len, two_slot)
    compiled = torch.compile(
        spec_seed_rows.spec_seed_rows_impl,
        backend="eager",
        fullgraph=True,
        dynamic=False,
    )
    got = compiled(offsets, packed, split, out_len, two_slot)
    assert len(got) == len(ref) == (4 if two_slot else 2)
    for got_t, ref_t in zip(got, ref, strict=True):
        assert torch.equal(got_t, ref_t)


def test_spec_seed_rows_impl_seeds_two_slot_codes():
    """Two-slot checkpoints: each row seeds from its start block, and its
    destination takes the source code minus the start bit (0 for a new owner
    and on padding rows, whose destination is the null block)."""
    offsets, packed, out_len = _seed_rows_case(1, two_slot=True)
    src, dst, code_dst, codes = spec_seed_rows.spec_seed_rows_impl(
        offsets, packed, 1, out_len, True
    )
    assert src[:3].tolist() == [6, 10, 20]
    assert dst[:3].tolist() == [8, 13, 22]
    assert code_dst.tolist() == [8, 13, 22] + [0] * (out_len - 3)
    assert codes.tolist() == [2 * 3, 0, 2 * 2] + [0] * (out_len - 3)
    assert codes.dtype == offsets.dtype


@pytest.mark.tpu_test
@pytest.mark.parametrize("two_slot", [False, True])
@pytest.mark.parametrize("split", [1, 2])
def test_spec_seed_rows_compiled_on_tpu_matches_reference(split, two_slot):
    import torch_tpu  # noqa: F401

    offsets, packed, out_len = _seed_rows_case(split, two_slot)
    ref = spec_seed_rows.spec_seed_rows_impl(offsets, packed, split, out_len, two_slot)
    device = torch.device("tpu")
    got = runner_mod._spec_seed_rows_compiled(
        offsets.to(device), packed.to(device), split, out_len, two_slot
    )
    assert len(got) == len(ref)
    for got_t, ref_t in zip(got, ref, strict=True):
        assert torch.equal(got_t.cpu(), ref_t)


@pytest.mark.parametrize("two_slot", [False, True])
@pytest.mark.parametrize("split", [1, 2, 3])
def test_precompile_mamba_rollback_helpers_warms_spec_seed_ladder(
    monkeypatch, split, two_slot, spec_seed_rows_compiled
):
    """The warm-up compiles every seed-row program a step can run: each
    packed shape, split, row count and the runner's two-slot setting."""
    from contextlib import nullcontext

    from vllm_torchtpu.runner import gdn_two_slot, tpu_runner

    warmed_spec_shapes: set[tuple[tuple[int, int], int, int, bool]] = set()

    def warm_rows(offsets, packed, sp, out_len, two_slot_ckpts):
        warmed_spec_shapes.add((tuple(packed.shape), sp, out_len, two_slot_ckpts))
        return spec_seed_rows.spec_seed_rows_impl(
            offsets, packed, sp, out_len, two_slot_ckpts
        )

    def seed_codes(offsets, dst):
        assert two_slot, "wrote read codes without two-slot checkpoints"

    monkeypatch.setattr(
        tpu_runner,
        "_rollback_offsets_seed_compiled",
        lambda offsets, dst: None,
    )
    monkeypatch.setattr(
        tpu_runner,
        "_rollback_offsets_migrate_compiled",
        lambda offsets, src, dst: None,
    )
    monkeypatch.setattr(tpu_runner, "_spec_seed_rows_compiled", warm_rows)
    monkeypatch.setattr(gdn_two_slot, "precompile_seed_codes", seed_codes)

    window = 3
    max_num_reqs = 6
    fake, _ = _spec_self(0, window=window, split=split)
    fake._two_slot_ckpts = two_slot
    fake.mamba_slot_read_offsets = torch.zeros(128, dtype=torch.int32)
    fake.max_num_reqs = max_num_reqs
    fake.kv_cache_config = None
    fake._precompile_timed = lambda _label: nullcontext()
    TPUModelRunner._precompile_mamba_rollback_helpers(fake)
    if not spec_seed_rows_compiled:
        # Off: the program is never built, so nothing is warmed for it.
        assert warmed_spec_shapes == set()
        return

    num_groups = len(fake._mamba_copy_plan)
    observed_shapes: set[tuple[tuple[int, int], int, int, bool]] = set()
    monkeypatch.setattr(
        spec_seed_rows,
        "spec_seed_rows_impl",
        lambda offsets, packed, sp, out_len, two_slot_ckpts: (
            observed_shapes.add((tuple(packed.shape), sp, out_len, two_slot_ckpts))
            or (
                torch.zeros(out_len, dtype=torch.int32),
                torch.zeros(out_len, dtype=torch.int32),
            )
        ),
    )
    for count in range(1, num_groups * max_num_reqs + 1):
        rows = [[10, 0, 1, 13, 10, 11, 12] for _ in range(count)]
        fake._spec_seed_copies(rows, window=window)

    # The steps run the program of the runner's two-slot setting, which the
    # warm-up must have compiled: the first crossing would compile it
    # mid-serving otherwise.
    assert {key[3] for key in observed_shapes} == {two_slot}
    assert observed_shapes <= warmed_spec_shapes


def test_precompile_mamba_rollback_helpers_skips_spec_seed_ladder_without_plan(
    monkeypatch, spec_seed_rows_compiled
):
    """Outside align mode the copy plan is empty and the collector returns
    before any selection, so the warm-up builds no seed-row program."""
    from contextlib import nullcontext

    from vllm_torchtpu.runner import tpu_runner

    warmed = []
    monkeypatch.setattr(tpu_runner, "_rollback_offsets_seed_compiled", lambda *a: None)
    monkeypatch.setattr(
        tpu_runner, "_rollback_offsets_migrate_compiled", lambda *a: None
    )
    monkeypatch.setattr(
        tpu_runner, "_spec_seed_rows_compiled", lambda *a: warmed.append(a)
    )
    fake, _ = _spec_self(0, window=3)
    fake._mamba_copy_plan = []
    fake.mamba_slot_read_offsets = torch.zeros(128, dtype=torch.int32)
    fake.max_num_reqs = 6
    fake.kv_cache_config = None
    fake._precompile_timed = lambda _label: nullcontext()
    TPUModelRunner._precompile_mamba_rollback_helpers(fake)
    assert warmed == []


@pytest.mark.parametrize("split", [1, 2])
def test_precompile_mamba_rollback_helpers_warms_two_slot_seed_codes(
    monkeypatch, split, spec_seed_rows_compiled
):
    """Two-slot checkpoints: the warm-up compiles the read-code writes at every
    bucket length up to the crossing limit (the eager seed path's) and, with
    compiled seed rows, the two-slot seed-row program and the code write of
    each of its row counts."""
    from contextlib import nullcontext

    from vllm_torchtpu.runner import gdn_two_slot, tpu_runner

    seeded, warmed_rows = [], []

    def warm_rows(offsets, packed, sp, out_len, two_slot):
        warmed_rows.append((tuple(packed.shape), out_len, two_slot))
        return spec_seed_rows.spec_seed_rows_impl(
            offsets, packed, sp, out_len, two_slot
        )

    monkeypatch.setattr(tpu_runner, "_rollback_offsets_seed_compiled", lambda *a: None)
    monkeypatch.setattr(
        tpu_runner, "_rollback_offsets_migrate_compiled", lambda *a: None
    )
    monkeypatch.setattr(tpu_runner, "_spec_seed_rows_compiled", warm_rows)
    monkeypatch.setattr(
        gdn_two_slot,
        "precompile_seed_codes",
        lambda offsets, dst: seeded.append((dst.shape[0], dst.dtype)),
    )
    # The start block and the last-state block of one mamba group.
    fake, _ = _spec_self(0, window=2, split=split)
    fake._two_slot_ckpts = True
    fake.mamba_slot_read_offsets = torch.zeros(128, dtype=torch.int32)
    fake.max_num_reqs = 40
    fake.kv_cache_config = None
    fake._precompile_timed = lambda _label: nullcontext()
    TPUModelRunner._precompile_mamba_rollback_helpers(fake)
    # 40 crossings of one group pad to 128.
    if not spec_seed_rows_compiled:
        assert seeded == [(n, torch.long) for n in (8, 32, 128)]
        assert warmed_rows == []
        return
    # 40 crossings of `split` pool blocks each: rows of 8, 32 and 128 copies.
    rows = [8 // split, 32 // split, 128 // split]
    assert warmed_rows == [((n, 4 + 2), n * split, True) for n in rows]
    # The code writes index by int64 destination blocks, one per row.
    assert seeded == [(n, torch.long) for n in (8, 32, 128, *rows)]


@pytest.mark.parametrize("split", [1, 2, 3])
def test_two_slot_compiled_seed_matches_eager(split, spec_seed_rows_compiled):
    """Two-slot crossings of three requests (a new owner among them) in two
    mamba groups on one buffer set and a third on another: compiled seed rows
    stage the same copies and leave the same read codes as the eager
    selection."""
    if spec_seed_rows_compiled:
        pytest.skip("runs both paths itself")
    # Codes on the state blocks (a, b, new per group), and a stale code on the
    # new owner's destination in the first group.
    codes = {10: 1 + 2 * 3, 14: 2 * 2, 18: 1, 19: 5}
    codes |= {30: 1 + 2 * 1, 34: 0, 38: 1 + 2 * 2, 50: 2 * 1, 54: 1, 58: 1}

    def run(compiled, monkeypatch):
        turn_on(monkeypatch, spec_seed_rows_compiled=compiled)
        offsets = torch.zeros(64, dtype=torch.int32)
        for block, code in codes.items():
            offsets[block] = code
        fake, raws = _make_self(
            ["a", "b", "new"],
            [BLOCK_SIZE] * 3,
            [
                [[10, 11, 12], [14, 15, 16], [18, 19, 20]],
                [[30, 31, 32], [34, 35, 36], [38, 39, 40]],
                [[50, 51, 52], [54, 55, 56], [58, 59, 60]],
            ],
            state_pos={"a": 0, "b": 0, "new": 0},
            split=split,
            ckpt_window=2,
            read_offsets=offsets,
            two_slot=True,
        )
        fake._mamba_offset_seeded.discard("new")

        def other_selection(*_args):
            raise AssertionError(f"compiled={compiled} ran the other selection")

        # The compiled run selects in `_spec_seed_copies` only, the eager run
        # in `_spec_seed_sources` only.
        if compiled:
            fake._spec_seed_sources = other_selection
        else:
            fake._spec_seed_copies = other_selection
        # Groups 1 and 2 share a buffer set; group 3 has its own.
        fake._mamba_copy_plan = [(1, [raws[0]]), (2, [raws[0]]), (3, [raws[2]])]
        _collect(fake, _sched({"a": 1, "b": 1, "new": 1}))
        index = {id(raw): i for i, raw in enumerate(raws)}
        copies = [
            ([index[id(raw)] for raw in staged_raws], src_t, dst_t)
            for staged_raws, src_t, dst_t in fake._pending_mamba_state_copies
        ]
        return copies, offsets

    with pytest.MonkeyPatch.context() as mp:
        eager_copies, eager_offsets = run(False, mp)
    with pytest.MonkeyPatch.context() as mp:
        compiled_copies, compiled_offsets = run(True, mp)
    assert [raws for raws, *_ in eager_copies] == [[0], [2]]
    assert len(compiled_copies) == len(eager_copies)
    for (c_raws, c_src, c_dst), (e_raws, e_src, e_dst) in zip(
        compiled_copies, eager_copies, strict=True
    ):
        assert c_raws == e_raws
        assert torch.equal(c_src, e_src)
        assert torch.equal(c_dst, e_dst)
    assert torch.equal(compiled_offsets, eager_offsets)
    # `a` keeps its three pending tokens; the new owner starts at 0.
    assert int(eager_offsets[11]) == 2 * 3
    assert int(eager_offsets[19]) == 0


def test_spec_seed_rows_join_groups_on_one_buffer_set(spec_seed_rows_compiled):
    """Feature on: two mamba groups on the same raw buffers are selected by
    one `_spec_seed_copies` call holding both groups' rows, and the eager
    `_spec_seed_sources` never runs."""
    if not spec_seed_rows_compiled:
        pytest.skip("feature-on path")
    read_offsets = torch.zeros(NUM_BLOCKS, dtype=torch.int32)
    read_offsets[10] = 2
    fake, raws = _make_self(
        ["a"],
        [BLOCK_SIZE],
        [[[10, 11, 12, 13]], [[20, 21, 22, 23]]],
        state_pos={"a": 0},
        ckpt_window=3,
        read_offsets=read_offsets,
    )
    shared = [raws[0]]
    fake._mamba_copy_plan = [(1, shared), (2, shared)]
    calls = []
    real = fake._spec_seed_copies

    def record(rows, window):
        calls.append([list(r) for r in rows])
        return real(rows, window)

    def eager(*_args):
        raise AssertionError("eager selection ran with the feature on")

    fake._spec_seed_copies = record
    fake._spec_seed_sources = eager
    _collect(fake, _sched({"a": 1}))
    assert calls == [
        [
            spec_seed_rows.spec_row(10, False, 11, [10, 11, 12]),
            spec_seed_rows.spec_row(20, False, 21, [20, 21, 22]),
        ]
    ]
    assert len(fake._pending_mamba_state_copies) == 1
    staged_raws, *_ = fake._pending_mamba_state_copies[0]
    assert staged_raws is shared
    assert _real_pairs(fake._pending_mamba_state_copies[0]) == [(12, 11), (20, 21)]


def test_spec_seed_source_read_before_destination_offset_reset():
    """A crossing whose state block is another crossing's destination reads
    its offset before `_rollback_offsets_seed` zeroes that destination, on
    both paths (the eager path selects inside the group loop)."""
    read_offsets = torch.zeros(NUM_BLOCKS, dtype=torch.int32)
    read_offsets[11] = 2
    fake, _ = _make_self(
        ["a", "b"],
        [BLOCK_SIZE, BLOCK_SIZE],
        [[[10, 11, 12, 13], [11, 20, 21, 22]]],
        state_pos={"a": 0, "b": 0},
        ckpt_window=3,
        read_offsets=read_offsets,
    )
    _collect(fake, _sched({"a": 1, "b": 1}))
    # a: offset 0 on block 10 -> source 10; b: offset 2 on block 11 -> 21.
    assert _real_pairs(fake._pending_mamba_state_copies[0]) == [(10, 11), (21, 20)]
    assert int(fake.mamba_slot_read_offsets[11]) == 0


@pytest.mark.parametrize(
    "code,src,dst_code",
    [
        (0, 10, 0),  # start state in block 0 of the pair, nothing pending
        (1, 11, 0),  # start state in block 1, which becomes block 0
        (2 * 3, 10, 2 * 3),  # three accepted tokens still to recompute
        (1 + 2 * 2, 11, 2 * 2),
    ],
)
def test_two_slot_crossing_seeds_the_start_block_and_keeps_pending(code, src, dst_code):
    # Two-slot pair = columns (prev, prev + 1) = blocks (10, 11). The start
    # block (low bit of the read code) moves into the new state column's
    # block 11, with the accepted-but-pending tokens (which ride in its conv
    # tile) still pending; the destination is block 0 of the new pair.
    offsets = torch.zeros(NUM_BLOCKS, dtype=torch.int32)
    offsets[10] = offsets[20] = code
    fake, _ = _make_self(
        ["a"],
        [BLOCK_SIZE],
        [[[10, 11, 12]], [[20, 21, 22]]],
        state_pos={"a": 0},
        ckpt_window=2,
        read_offsets=offsets,
        two_slot=True,
    )
    _collect(fake, _sched({"a": 1}))
    for staged, base in zip(fake._pending_mamba_state_copies, (0, 10), strict=True):
        assert _real_pairs(staged) == [(src + base, 11 + base)]
    assert int(offsets[11]) == int(offsets[21]) == dst_code
    assert int(offsets[10]) == code  # The source keeps its code.


def test_two_slot_new_owner_crossing_seeds_block_zero_with_nothing_pending():
    offsets = torch.zeros(NUM_BLOCKS, dtype=torch.int32)
    offsets[10] = 1 + 2 * 3  # Left by the block's previous owner.
    fake, _ = _make_self(
        ["new"],
        [BLOCK_SIZE],
        [[[10, 11, 12]]],
        ckpt_window=2,
        read_offsets=offsets,
        two_slot=True,
    )
    fake._mamba_offset_seeded.clear()
    _collect(fake, _sched({"new": 1}))
    assert _real_pairs(fake._pending_mamba_state_copies[0]) == [(10, 11)]
    assert int(offsets[11]) == 0
