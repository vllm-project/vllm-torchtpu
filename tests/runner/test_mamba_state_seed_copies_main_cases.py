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
"""Main's test cases for `test_mamba_state_seed_copies.py` that the submitted version
of that file does not carry.

Kept beside it unchanged (both sides kept); the helpers and imports are main's.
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


def _copy_plan_split(raw_shape, raw_dtype, manager_tokens, page_bytes):
    """Run `_build_mamba_copy_plan` on a minimal config; return the split."""
    from vllm.v1.kv_cache_interface import KVCacheTensor, MambaSpec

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
            SimpleNamespace(kv_cache_spec=spec, layer_names=["model.layers.0.lin"])
        ],
    )
    raw = torch.zeros(raw_shape, dtype=raw_dtype)
    fake = SimpleNamespace(
        cache_config=SimpleNamespace(mamba_cache_mode="align"),
        _mamba_copy_plan=None,
        _mamba_state_block_size=None,
        _pool_block_split=1,
    )
    TPUModelRunner._build_mamba_copy_plan(
        fake, kv_cache_config, {"model.layers.0.lin": raw}, None
    )
    return fake._pool_block_split


_B = BLOCK_SIZE


def _ckpt_units(drop_eagle_block):
    return PrefillCheckpointUnits(
        hash_block_size=_B,
        cache_hit_alignment_tokens=_B,
        mamba_block_size=_B,
        alignment=64,
        drop_eagle_block=drop_eagle_block,
    )


def _ckpt_block(units, row, computed, scheduled):
    """The block the step's prefill checkpoint is exported into, or None."""
    offsets = np.zeros(1, dtype=np.int32)
    units.fill_offsets(offsets, np.array([computed + scheduled]), np.array([scheduled]))
    if offsets[0] == 0:
        return None
    return row[(computed + scheduled - 1) // _B - 1]


_CKPT_LAYOUTS = {
    # 8191 tokens in one chunk with MTP: [null, ckpt, state, spec]; the next
    # verify step crosses from the state into the spec column.
    "one_chunk_mtp": (
        [
            (0, 2 * _B + 255, [0, 4, 5, 6], [], True),
            (2 * _B + 255, 2, [0, 4, 5, 6], [(5, 6)], False),
        ],
        True,
    ),
    # 22000 tokens as [15360, 22000] with MTP: chunk 2 relocates chunk 1's
    # spec block 8 into its checkpoint column 6.
    "two_chunks_mtp_relocated": (
        [
            (0, 5 * _B, [0, 0, 0, 6, 7, 8], [], True),
            (5 * _B, 2 * _B + 41, [0, 0, 0, 6, 7, 8, 8, 11, 12], [(7, 11)], True),
        ],
        True,
    ),
    # 19456 tokens as [15360, 19456] without MTP: checkpoint at column 5.
    "two_chunks_no_mtp": (
        [
            (0, 5 * _B, [0, 0, 0, 6, 7], [], True),
            (5 * _B, _B + 85, [0, 0, 0, 6, 7, 9, 10], [(7, 10)], True),
        ],
        False,
    ),
}


def _seed_rows_case(split):
    """Read offsets, packed rows and out_len of a live and a new owner."""
    offsets = torch.zeros(32, dtype=torch.int32)
    offsets[5] = 2
    offsets[10] = 1
    rows = [
        spec_seed_rows.spec_row(5, False, 8, [5, 6, 7]),  # offset 2 -> block 7
        spec_seed_rows.spec_row(10, True, 13, [10, 11, 12]),  # new owner -> 10
    ]
    out_len = TPUModelRunner._bucket_len(len(rows) * split)
    packed = spec_seed_rows.pack_rows(rows, out_len, split, window=3)
    assert tuple(packed.shape) == spec_seed_rows.packed_shape(out_len, split, 3)
    return offsets, packed, out_len


@pytest.mark.parametrize("split", [1, 2, 3])
def test_spec_seed_rows_impl_fullgraph_compile(split):
    offsets, packed, out_len = _seed_rows_case(split)
    ref_src, ref_dst = spec_seed_rows.spec_seed_rows_impl(
        offsets, packed, split, out_len
    )
    compiled = torch.compile(
        spec_seed_rows.spec_seed_rows_impl,
        backend="eager",
        fullgraph=True,
        dynamic=False,
    )
    got_src, got_dst = compiled(offsets, packed, split, out_len)
    assert torch.equal(got_src, ref_src)
    assert torch.equal(got_dst, ref_dst)


@pytest.mark.tpu_test
@pytest.mark.parametrize("split", [1, 2])
def test_spec_seed_rows_compiled_on_tpu_matches_reference(split):
    import torch_tpu  # noqa: F401

    offsets, packed, out_len = _seed_rows_case(split)
    ref_src, ref_dst = spec_seed_rows.spec_seed_rows_impl(
        offsets, packed, split, out_len
    )
    device = torch.device("tpu")
    got_src, got_dst = runner_mod._spec_seed_rows_compiled(
        offsets.to(device), packed.to(device), split, out_len
    )
    assert torch.equal(got_src.cpu(), ref_src)
    assert torch.equal(got_dst.cpu(), ref_dst)
