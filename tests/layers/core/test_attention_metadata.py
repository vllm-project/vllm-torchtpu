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

from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadataBuilder,
    AttentionMetadataBuilderContext,
    stage_block_table_uploads,
    stage_h2d_upload,
)
from vllm_torchtpu.layers.core.sequence_layout import (
    PCP_STREAMING_SEQUENCE_LAYOUT_PROTOCOL,
    SequenceLayoutDescriptor,
    SequenceLayoutKind,
)


class TestAttentionMetadataBuilderPlumbing:
    def _make_runner_mock(
        self,
        most_model_len=None,
        num_groups=1,
        max_num_blocks_per_req=4,
        max_num_reqs=4,
    ):
        runner = MagicMock()
        runner.device = torch.device("cpu")
        runner.block_size = 16
        runner.max_num_reqs = max_num_reqs
        runner.most_model_len = most_model_len
        runner.position_ids = torch.full((8,), 42, dtype=torch.int32)
        runner._unfenced_h2d_sources = []
        runner._free_h2d_sources = {}
        runner._registered_h2d_sources = set()
        runner.attn_groups = []
        runner._unified_kv_layout = False

        block_tables = []
        for gid in range(num_groups):
            bt = MagicMock()
            bt.max_num_blocks_per_req = max_num_blocks_per_req
            bt.get_cpu_tensor.return_value = (
                torch.arange(
                    max_num_reqs * max_num_blocks_per_req, dtype=torch.int32
                ).reshape(max_num_reqs, max_num_blocks_per_req)
                + gid * 100
            )
            block_tables.append(bt)
        runner.input_batch.block_table = block_tables
        return runner

    def _make_builder(self, runner, kv_cache_group_id=0):
        spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
            page_size_padded=16384,
        )
        return AttentionMetadataBuilder(
            kv_cache_spec=spec,
            layer_names=["attn.0"],
            vllm_config=MagicMock(),
            device=runner.device,
            runner=runner,
            kv_cache_group_id=kv_cache_group_id,
        )

    def _make_mamba_builder(self, runner, kv_cache_group_id=0):
        spec = MambaSpec(
            block_size=16,
            shapes=[(4, 128), (8, 64, 32)],
            dtypes=[torch.bfloat16, torch.float32],
            page_size_padded=16384,
        )
        return AttentionMetadataBuilder(
            kv_cache_spec=spec,
            layer_names=["gdn.0"],
            vllm_config=MagicMock(),
            device=runner.device,
            runner=runner,
            kv_cache_group_id=kv_cache_group_id,
        )

    def _make_cm(self, num_reqs):
        cm = MagicMock()
        cm.num_reqs = num_reqs
        return cm

    def test_build_position_ids_override_uses_zero_block_table(self):
        runner = self._make_runner_mock()
        builder = self._make_builder(runner)

        position_override = torch.zeros((3, 8), dtype=torch.int32)
        runner._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
            num_reqs=4,
            start_index=0,
            use_max_model_len=True,
            seq_lens=torch.ones((4,), dtype=torch.int32),
            query_start_loc=torch.arange(5, dtype=torch.int32),
            request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
            position_ids_override=position_override,
        )

        meta = builder.build(common_prefix_len=0, common_attn_metadata=self._make_cm(4))

        assert meta.input_positions is position_override
        runner.input_batch.block_table[0].get_cpu_tensor.assert_not_called()
        assert torch.equal(meta.block_tables, torch.zeros(16, dtype=torch.int32))

    def test_build_carries_sequence_layout_metadata(self):
        runner = self._make_runner_mock()
        builder = self._make_builder(runner)

        descriptor = SequenceLayoutDescriptor(
            kind=SequenceLayoutKind.PARTIAL,
            protocol=PCP_STREAMING_SEQUENCE_LAYOUT_PROTOCOL,
            version=7,
        )
        runner._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
            num_reqs=2,
            start_index=0,
            use_max_model_len=True,
            seq_lens=torch.ones((4,), dtype=torch.int32),
            query_start_loc=torch.arange(5, dtype=torch.int32),
            request_distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
            sequence_layout_descriptor=descriptor,
        )

        meta = builder.build(common_prefix_len=0, common_attn_metadata=self._make_cm(4))

        assert meta.sequence_layout_kind == SequenceLayoutKind.PARTIAL.value
        assert meta.sequence_layout_protocol == PCP_STREAMING_SEQUENCE_LAYOUT_PROTOCOL
        assert meta.sequence_layout_version == 7

    def test_build_mamba_state_indices_from_current_block_table_entry(self):
        runner = self._make_runner_mock(max_num_blocks_per_req=4)
        runner._unified_kv_layout = True
        builder = self._make_mamba_builder(runner)

        seq_lens = torch.tensor([1, 16, 17, 64], dtype=torch.int32)
        runner._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
            num_reqs=4,
            start_index=0,
            use_max_model_len=True,
            seq_lens=seq_lens,
            query_start_loc=torch.arange(5, dtype=torch.int32),
            request_distribution=torch.tensor([4, 4, 4], dtype=torch.int32),
        )

        meta = builder.build(common_prefix_len=0, common_attn_metadata=self._make_cm(4))

        block_tables = runner.input_batch.block_table[0].get_cpu_tensor.return_value
        expected = torch.tensor(
            [
                block_tables[0, 0],
                block_tables[1, 0],
                block_tables[2, 1],
                block_tables[3, 3],
            ],
            dtype=torch.int32,
        )
        assert torch.equal(meta.mamba_state_indices, expected)

    def test_ckpt_window_names_the_blocks_after_the_state_block(self):
        """Checkpoint t is the row entry `state_block_offset + t`.

        The manager allocates the `window - 1` speculative blocks by
        inflating the request's token count, so they sit immediately after
        the positional state block; checkpoint 0 must stay the state block
        itself, keeping `mamba_state_indices` its column 0.
        """
        window = 3
        runner = self._make_runner_mock(max_num_blocks_per_req=6)
        runner._unified_kv_layout = True
        builder = self._make_mamba_builder(runner)

        seq_lens = torch.tensor([1, 17, 33, 33], dtype=torch.int32)
        runner._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
            num_reqs=4,
            start_index=0,
            use_max_model_len=True,
            seq_lens=seq_lens,
            query_start_loc=torch.arange(5, dtype=torch.int32),
            request_distribution=torch.tensor([4, 4, 4], dtype=torch.int32),
            mamba_ckpt_window=window,
        )

        meta = builder.build(common_prefix_len=0, common_attn_metadata=self._make_cm(4))

        block_tables = runner.input_batch.block_table[0].get_cpu_tensor.return_value
        # (seq_len - 1) // 16 for a 16-token block: 0, 1, 2, 2.
        base_cols = [0, 1, 2, 2]
        assert meta.mamba_ckpt_indices is not None
        assert meta.mamba_ckpt_indices.shape == (4, window)
        for row, col0 in enumerate(base_cols):
            for t in range(window):
                assert meta.mamba_ckpt_indices[row, t] == block_tables[row, col0 + t], (
                    row,
                    t,
                )
        # Checkpoint 0 is the state block the affine path also uses.
        assert torch.equal(meta.mamba_ckpt_indices[:, 0], meta.mamba_state_indices)

    def test_no_ckpt_indices_without_a_window(self):
        runner = self._make_runner_mock(max_num_blocks_per_req=4)
        runner._unified_kv_layout = True
        builder = self._make_mamba_builder(runner)
        runner._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
            num_reqs=2,
            start_index=0,
            use_max_model_len=True,
            seq_lens=torch.tensor([1, 16], dtype=torch.int32),
            query_start_loc=torch.arange(3, dtype=torch.int32),
            request_distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
        )
        meta = builder.build(common_prefix_len=0, common_attn_metadata=self._make_cm(2))
        assert meta.mamba_ckpt_indices is None

    def test_most_model_len_row_covers_the_checkpoint_blocks(self):
        """The `most_model_len` row must include the speculative blocks.

        `MambaSpec.max_num_blocks_per_req` is
        `cdiv(max_model_len, B) + num_speculative_blocks`, which the
        `use_max_model_len` branch picks up for free. Deriving the shorter
        row from `most_model_len` alone stops before the checkpoint group,
        and the in-row mask then silently redirects checkpoints to the null
        block -- rollback accuracy lost with no error.
        """
        window = 3
        runner = self._make_runner_mock(most_model_len=32, max_num_blocks_per_req=6)
        runner._unified_kv_layout = True
        builder = self._make_mamba_builder(runner)

        runner._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
            num_reqs=4,
            start_index=0,
            use_max_model_len=False,
            seq_lens=torch.full((4,), 17, dtype=torch.int32),
            query_start_loc=torch.arange(5, dtype=torch.int32),
            request_distribution=torch.tensor([4, 4, 4], dtype=torch.int32),
            mamba_ckpt_window=window,
        )
        meta = builder.build(common_prefix_len=0, common_attn_metadata=self._make_cm(4))

        # cdiv(32, 16) = 2 positional columns + (window - 1) checkpoints.
        assert meta.block_tables.numel() == 4 * 4
        block_tables = runner.input_batch.block_table[0].get_cpu_tensor.return_value
        # (17 - 1) // 16 = column 1, so checkpoints are columns 1, 2, 3.
        for row in range(4):
            for t in range(window):
                assert meta.mamba_ckpt_indices[row, t] == block_tables[row, 1 + t]
        # Nothing was masked onto the null block.
        assert int(meta.mamba_ckpt_indices.min()) > 0

    def test_most_model_len_row_unchanged_without_a_window(self):
        # No speculative blocks are allocated without spec decode, so the
        # row stays exactly cdiv(most_model_len, block_size) wide.
        runner = self._make_runner_mock(most_model_len=32, max_num_blocks_per_req=6)
        runner._unified_kv_layout = True
        builder = self._make_mamba_builder(runner)
        runner._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
            num_reqs=4,
            start_index=0,
            use_max_model_len=False,
            seq_lens=torch.full((4,), 17, dtype=torch.int32),
            query_start_loc=torch.arange(5, dtype=torch.int32),
            request_distribution=torch.tensor([4, 4, 4], dtype=torch.int32),
        )
        meta = builder.build(common_prefix_len=0, common_attn_metadata=self._make_cm(4))
        assert meta.block_tables.numel() == 4 * 2

    def test_unified_spec_stashes_state_indices_for_offset_scatter(self):
        # With spec decoding the runner seeds unified_mamba_state_indices
        # with an empty list; each mamba group's builder appends the state
        # blocks it derived so the post-sampling read-offset scatter can
        # address them.
        runner = self._make_runner_mock(max_num_blocks_per_req=4)
        runner._unified_kv_layout = True
        builder = self._make_mamba_builder(runner)

        ctx = AttentionMetadataBuilderContext(
            num_reqs=4,
            start_index=0,
            use_max_model_len=True,
            seq_lens=torch.tensor([1, 16, 17, 64], dtype=torch.int32),
            query_start_loc=torch.arange(5, dtype=torch.int32),
            request_distribution=torch.tensor([4, 4, 4], dtype=torch.int32),
            unified_mamba_state_indices=[],
        )
        runner._attn_metadata_builder_ctx = ctx

        meta = builder.build(common_prefix_len=0, common_attn_metadata=self._make_cm(4))

        assert len(ctx.unified_mamba_state_indices) == 1
        assert ctx.unified_mamba_state_indices[0] is meta.mamba_state_indices

    def test_unified_without_spec_does_not_stash_state_indices(self):
        runner = self._make_runner_mock(max_num_blocks_per_req=4)
        runner._unified_kv_layout = True
        builder = self._make_mamba_builder(runner)

        ctx = AttentionMetadataBuilderContext(
            num_reqs=4,
            start_index=0,
            use_max_model_len=True,
            seq_lens=torch.tensor([1, 16, 17, 64], dtype=torch.int32),
            query_start_loc=torch.arange(5, dtype=torch.int32),
            request_distribution=torch.tensor([4, 4, 4], dtype=torch.int32),
        )
        runner._attn_metadata_builder_ctx = ctx

        builder.build(common_prefix_len=0, common_attn_metadata=self._make_cm(4))

        assert ctx.unified_mamba_state_indices is None

    def test_unified_none_mode_derives_state_indices_from_block_table(self):
        runner = self._make_runner_mock(max_num_blocks_per_req=4)
        runner._unified_kv_layout = True
        builder = self._make_mamba_builder(runner)

        runner._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
            num_reqs=4,
            start_index=0,
            use_max_model_len=True,
            seq_lens=torch.tensor([1, 16, 17, 64], dtype=torch.int32),
            query_start_loc=torch.arange(5, dtype=torch.int32),
            request_distribution=torch.tensor([4, 4, 4], dtype=torch.int32),
        )

        meta = builder.build(common_prefix_len=0, common_attn_metadata=self._make_cm(4))

        block_tables = runner.input_batch.block_table[0].get_cpu_tensor.return_value
        expected = torch.tensor(
            [
                block_tables[0, 0],
                block_tables[1, 0],
                block_tables[2, 1],
                block_tables[3, 3],
            ],
            dtype=torch.int32,
        )
        assert torch.equal(meta.mamba_state_indices, expected)

    def test_mamba_groups_share_row_plan_but_not_block_tables(self):
        """The shared row plan must not leak one group's blocks into another.

        Every mamba group derives the same row offsets from `seq_lens`, so the
        derivation runs once per chunk and all of them reuse it — only the
        gather into each group's own block table stays per-group. This pins
        that sharing the offsets does not also share the blocks.
        """
        window = 3
        runner = self._make_runner_mock(num_groups=2, max_num_blocks_per_req=6)
        runner._unified_kv_layout = True
        ctx = AttentionMetadataBuilderContext(
            num_reqs=4,
            start_index=0,
            use_max_model_len=True,
            seq_lens=torch.tensor([1, 17, 33, 33], dtype=torch.int32),
            query_start_loc=torch.arange(5, dtype=torch.int32),
            request_distribution=torch.tensor([4, 4, 4], dtype=torch.int32),
            mamba_ckpt_window=window,
        )
        runner._attn_metadata_builder_ctx = ctx

        metas = [
            self._make_mamba_builder(runner, kv_cache_group_id=gid).build(
                common_prefix_len=0, common_attn_metadata=self._make_cm(4)
            )
            for gid in range(2)
        ]

        # Derived once, reused by the second group.
        assert len(ctx.mamba_row_plans) == 1

        # (seq_len - 1) // 16 for a 16-token block: 0, 1, 2, 2.
        base_cols = [0, 1, 2, 2]
        for gid, meta in enumerate(metas):
            block_tables = runner.input_batch.block_table[
                gid
            ].get_cpu_tensor.return_value
            for row, col0 in enumerate(base_cols):
                for t in range(window):
                    assert (
                        meta.mamba_ckpt_indices[row, t] == block_tables[row, col0 + t]
                    ), (gid, row, t)

        # Group 1's block ids sit 100 above group 0's; a plan that carried
        # blocks rather than offsets would have collapsed them together.
        assert not torch.equal(
            metas[0].mamba_state_indices, metas[1].mamba_state_indices
        )

    def _make_attn_groups(self, runner, builders):
        """Wrap builders in the runner.attn_groups structure the walks use."""
        groups = []
        for builder in builders:
            group = MagicMock()
            group.metadata_builders = [builder]
            group.layer_names = list(builder.layer_names)
            groups.append([group])
        runner.attn_groups = groups
        return groups

    def test_staged_build_matches_unstaged_build(self):
        """One batched upload must hand every group exactly what it would
        have uploaded itself — including the batched mamba derivation, which
        engages when at least two uniform mamba groups are staged. Padded
        rows (seq_lens == 0) are included to pin the null-block handling."""
        window = 3
        num_reqs = 4

        def make(staged):
            runner = self._make_runner_mock(num_groups=3, max_num_blocks_per_req=6)
            runner._unified_kv_layout = True
            attn = self._make_builder(runner, kv_cache_group_id=0)
            mambas = [
                self._make_mamba_builder(runner, kv_cache_group_id=gid)
                for gid in (1, 2)
            ]
            self._make_attn_groups(runner, [attn] + mambas)
            ctx = AttentionMetadataBuilderContext(
                num_reqs=num_reqs,
                start_index=0,
                use_max_model_len=True,
                seq_lens=torch.tensor([0, 17, 33, 33], dtype=torch.int32),
                query_start_loc=torch.arange(5, dtype=torch.int32),
                request_distribution=torch.tensor([4, 4, 4], dtype=torch.int32),
                mamba_ckpt_window=window,
                unified_mamba_state_indices=[],
            )
            runner._attn_metadata_builder_ctx = ctx
            if staged:
                stage_block_table_uploads(runner, ctx, num_reqs)
                assert ctx.staged_block_tables is not None
                assert set(ctx.staged_block_tables) == {0, 1, 2}
                assert ctx.staged_mamba_products is not None
                assert set(ctx.staged_mamba_products) == {1, 2}
            metas = [
                b.build(
                    common_prefix_len=0, common_attn_metadata=self._make_cm(num_reqs)
                )
                for b in [attn] + mambas
            ]
            assert len(ctx.unified_mamba_state_indices) == 2
            return metas

        for meta_staged, meta_plain in zip(make(staged=True), make(staged=False)):
            assert torch.equal(meta_staged.block_tables, meta_plain.block_tables)
            assert (meta_staged.mamba_state_indices is None) == (
                meta_plain.mamba_state_indices is None
            )
            if meta_plain.mamba_state_indices is not None:
                assert torch.equal(
                    meta_staged.mamba_state_indices, meta_plain.mamba_state_indices
                )
                assert torch.equal(
                    meta_staged.mamba_ckpt_indices, meta_plain.mamba_ckpt_indices
                )
                assert (
                    meta_staged.mamba_state_indices.dtype
                    == meta_plain.mamba_state_indices.dtype
                )
                assert (
                    meta_staged.mamba_ckpt_indices.dtype
                    == meta_plain.mamba_ckpt_indices.dtype
                )

    def test_single_group_fast_path(self):
        """Single-group pure attention must stage directly without mamba derivation."""
        runner = self._make_runner_mock(num_groups=1)
        builder = self._make_builder(runner, kv_cache_group_id=0)
        self._make_attn_groups(runner, [builder])
        ctx = AttentionMetadataBuilderContext(
            num_reqs=2,
            start_index=0,
            use_max_model_len=True,
            seq_lens=torch.ones((4,), dtype=torch.int32),
            query_start_loc=torch.arange(5, dtype=torch.int32),
            request_distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
        )
        runner._attn_metadata_builder_ctx = ctx
        stage_block_table_uploads(runner, ctx, 4)
        assert ctx.staged_block_tables is not None
        assert set(ctx.staged_block_tables) == {0}
        assert ctx.staged_mamba_products is None
        assert ctx.staged_block_tables[0].numel() == 4 * 4

    def test_unchanged_block_tables_reuse_the_upload(self, monkeypatch):
        """TPU_REUSE_UNCHANGED_BLOCK_TABLES: a walk whose packed tables repeat
        hands back the previous device copy (no new H2D source); a change
        uploads again."""
        from vllm_torchtpu import envs

        monkeypatch.setattr(envs, "TPU_REUSE_UNCHANGED_BLOCK_TABLES", True, raising=False)
        runner = self._make_runner_mock(num_groups=1)
        runner._staged_block_tables_reuse = {}
        self._make_attn_groups(runner, [self._make_builder(runner, 0)])

        def walk():
            ctx = AttentionMetadataBuilderContext(
                num_reqs=2,
                start_index=0,
                use_max_model_len=True,
                seq_lens=torch.ones(4, dtype=torch.int32),
                query_start_loc=torch.arange(5, dtype=torch.int32),
                request_distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
            )
            stage_block_table_uploads(runner, ctx, 4)
            return ctx.staged_block_tables[0]

        first = walk()
        n = len(runner._unfenced_h2d_sources)
        second = walk()
        assert len(runner._unfenced_h2d_sources) == n
        torch.testing.assert_close(second, first, rtol=0, atol=0)
        runner.input_batch.block_table[0].get_cpu_tensor()[0, 0] += 1
        third = walk()
        assert len(runner._unfenced_h2d_sources) == n + 1
        assert not torch.equal(third, first)

    def _prep_walk(self, runner, num_reqs, start=0, padded=4, dummy=False):
        ctx = AttentionMetadataBuilderContext(
            num_reqs=num_reqs,
            start_index=start,
            use_max_model_len=True,
            seq_lens=torch.ones(padded, dtype=torch.int32),
            query_start_loc=torch.arange(padded + 1, dtype=torch.int32),
            request_distribution=torch.tensor([num_reqs] * 3, dtype=torch.int32),
            position_ids_override=torch.zeros(1) if dummy else None,
        )
        stage_block_table_uploads(runner, ctx, padded)
        return ctx.staged_block_tables

    def _prep_runner(self, monkeypatch, prep, num_groups=1):
        from vllm_torchtpu import envs

        monkeypatch.setattr(envs, "TPU_REUSE_UNCHANGED_BLOCK_TABLES", True, raising=False)
        monkeypatch.setattr(envs, "TPU_HOST_PREP_REUSE", prep, raising=False)
        runner = self._make_runner_mock(num_groups=num_groups)
        runner._staged_block_tables_reuse = {}
        runner._staged_block_tables_fast = {}
        self._make_attn_groups(
            runner, [self._make_builder(runner, g) for g in range(num_groups)]
        )
        return runner

    def test_prep_reuse_hit_skips_the_buffer(self, monkeypatch):
        """TPU_HOST_PREP_REUSE: a repeat walk returns the same device tensor
        without building a host buffer; a live-row change or a new row count
        uploads again; a padding-row change does not (padding stays zero)."""
        runner = self._prep_runner(monkeypatch, True)
        table = runner.input_batch.block_table[0].get_cpu_tensor()
        first = self._prep_walk(runner, 2)[0]
        n = len(runner._unfenced_h2d_sources)
        assert self._prep_walk(runner, 2)[0].data_ptr() == first.data_ptr()
        assert len(runner._unfenced_h2d_sources) == n
        table[3, 0] += 7  # a row past num_reqs: padding in the staged buffer
        assert self._prep_walk(runner, 2)[0].data_ptr() == first.data_ptr()
        table[1, 0] += 1  # a live row
        changed = self._prep_walk(runner, 2)[0]
        assert len(runner._unfenced_h2d_sources) == n + 1
        assert not torch.equal(changed, first)
        self._prep_walk(runner, 3)
        assert len(runner._unfenced_h2d_sources) == n + 2

    def _versioned_runner(self, monkeypatch, num_groups, broken=False):
        """A prep runner over real vLLM BlockTables with TPU_HOST_PREP_REUSE_VERSION
        (row mutators bump a per-table version). broken: the version is ignored."""
        from vllm.v1.worker.block_table import BlockTable, SlotMappingMode

        import vllm_torchtpu.layers.core.attention_metadata as am
        from vllm_torchtpu.runner import kernel_block_table as kbt

        for name in kbt._ROW_MUTATORS:
            monkeypatch.setattr(BlockTable, name, getattr(BlockTable, name))
        monkeypatch.setattr(BlockTable, "_tpu_rows_versioned", False, raising=False)
        kbt.install_block_table_versions(True)
        monkeypatch.setattr(am.envs, "TPU_HOST_PREP_REUSE_VERSION", True, raising=False)
        if broken:
            monkeypatch.setattr(am, "block_table_version", lambda t: 0)
        runner = self._prep_runner(monkeypatch, True, num_groups)
        tables = []
        for g in range(num_groups):
            bt = BlockTable(16, 8, 16, 64, False, torch.device("cpu"), 1, slot_mapping_mode=SlotMappingMode.NONE)
            bt.max_num_blocks_per_req = runner.input_batch.block_table[g].max_num_blocks_per_req
            tables.append(bt)
        runner.input_batch.block_table = tables
        return runner, tables

    def test_prep_reuse_version_hit_reads_no_rows(self, monkeypatch):
        """A hit under TPU_HOST_PREP_REUSE_VERSION reads no table rows; a
        mutator call uploads again."""
        runner, (bt,) = self._versioned_runner(monkeypatch, 1)
        bt.add_row([3, 4], 0)
        bt.add_row([7], 1)
        first = self._prep_walk(runner, 2)[0]
        n = len(runner._unfenced_h2d_sources)
        reads = []
        orig = bt.get_cpu_tensor
        monkeypatch.setattr(bt, "get_cpu_tensor", lambda: reads.append(1) or orig())
        assert self._prep_walk(runner, 2)[0].data_ptr() == first.data_ptr()
        assert not reads and len(runner._unfenced_h2d_sources) == n
        bt.append_row([9], 1)
        changed = self._prep_walk(runner, 2)[0]
        assert len(runner._unfenced_h2d_sources) == n + 1 and not torch.equal(changed, first)

    @pytest.mark.parametrize("broken", [False, True])
    @pytest.mark.parametrize("num_groups", [1, 3])
    def test_prep_reuse_version_matches_the_full_staging(self, monkeypatch, num_groups, broken):
        """Random walks with the InputBatch mutators (add/append/clear/move/swap
        rows, clear): the version key hands back exactly what the full staging
        builds. Negative control: ignoring the version is caught."""
        import vllm_torchtpu.layers.core.attention_metadata as am

        fast, tables = self._versioned_runner(monkeypatch, num_groups, broken)
        g = torch.Generator().manual_seed(7 + num_groups)
        rnd = lambda n: int(torch.randint(0, n, (1,), generator=g))  # noqa: E731
        mismatches = 0
        for step in range(60):
            t = tables[rnd(num_groups)]
            op = rnd(6)
            if op == 0:
                t.add_row([1 + rnd(50) for _ in range(1 + rnd(3))], rnd(4))
            elif op == 1:
                row = rnd(4)
                if t.num_blocks_per_row[row] < 12:
                    t.append_row([1 + rnd(50)], row)
            elif op == 2:
                t.clear_row(rnd(4))
            elif op == 3:
                t.move_row(rnd(4), rnd(4))
            elif op == 4:
                t.swap_row(rnd(4), rnd(4))
            num_reqs, start = 1 + rnd(2), rnd(2)
            dummy = step % 17 == 16
            got = self._prep_walk(fast, num_reqs, start=start, dummy=dummy)
            ref = self._make_runner_mock(num_groups=num_groups)
            self._make_attn_groups(ref, [self._make_builder(ref, x) for x in range(num_groups)])
            for x in range(num_groups):
                ref.input_batch.block_table[x].get_cpu_tensor.return_value = tables[x].get_cpu_tensor().clone()
            monkeypatch.setattr(am.envs, "TPU_HOST_PREP_REUSE", False, raising=False)
            monkeypatch.setattr(am.envs, "TPU_REUSE_UNCHANGED_BLOCK_TABLES", False, raising=False)
            want = self._prep_walk(ref, num_reqs, start=start, dummy=dummy)
            monkeypatch.setattr(am.envs, "TPU_HOST_PREP_REUSE", True, raising=False)
            monkeypatch.setattr(am.envs, "TPU_REUSE_UNCHANGED_BLOCK_TABLES", True, raising=False)
            mismatches += sum(not torch.equal(got[k], want[k]) for k in want)
        assert (mismatches > 0) == broken, mismatches

    def test_prep_reuse_version_off_reads_rows(self, monkeypatch):
        """Versions off: the live-row key (rows read every walk) is used."""
        runner, (bt,) = self._versioned_runner(monkeypatch, 1)
        import vllm_torchtpu.layers.core.attention_metadata as am

        monkeypatch.setattr(am.envs, "TPU_HOST_PREP_REUSE_VERSION", False, raising=False)
        bt.add_row([3], 0)
        self._prep_walk(runner, 1)
        bt.get_cpu_tensor()[0, 0] = 11  # a write around the mutators: seen by the row key
        assert self._prep_walk(runner, 1)[0][0] == 11

    @pytest.mark.parametrize("flag", [True, False])
    def test_prep_reuse_proof_line_only_on_a_hit(self, monkeypatch, flag):
        """The served proof line is logged on a fast-key hit only: not on the
        first (miss) walk, and never with the flag off (negative control)."""
        from unittest import mock

        import vllm_torchtpu.layers.core.attention_metadata as am

        log = mock.MagicMock()
        monkeypatch.setattr(am, "logger", log)
        runner = self._prep_runner(monkeypatch, flag)
        self._prep_walk(runner, 2)
        assert not log.warning_once.called
        self._prep_walk(runner, 2)
        msgs = [c.args[0] for c in log.warning_once.call_args_list]
        assert any("TPU_HOST_PREP_REUSE=1 on" in m for m in msgs) == flag

    @pytest.mark.parametrize("broken", [False, True])
    @pytest.mark.parametrize("num_groups", [1, 3])
    def test_prep_reuse_matches_the_full_staging(self, monkeypatch, num_groups, broken):
        """Random walks (row counts, starts, edits to live and padding rows,
        dummy walks): the fast key hands back exactly what the full staging
        builds. Negative control: a key without the live rows is caught."""
        import vllm_torchtpu.layers.core.attention_metadata as am

        if broken:
            orig = am._fast_reuse_lookup

            class _NoRows:
                def __init__(self, t):
                    self.t = t

                def get_cpu_tensor(self):
                    return self.t[:0]

            def lookup(runner, ctx, entries, padded):
                return orig(runner, ctx, [(g, _NoRows(b.get_cpu_tensor()), t) for g, b, t in entries], padded)

            monkeypatch.setattr(am, "_fast_reuse_lookup", lookup)
        fast = self._prep_runner(monkeypatch, True, num_groups)
        tables = [fast.input_batch.block_table[g].get_cpu_tensor() for g in range(num_groups)]
        g = torch.Generator().manual_seed(num_groups)
        mismatches = 0
        for step in range(40):
            r = int(torch.randint(0, 4, (1,), generator=g))
            if r == 0:  # edit a live or padding row of one group
                t = tables[int(torch.randint(0, num_groups, (1,), generator=g))]
                t[int(torch.randint(0, t.shape[0], (1,), generator=g)), 0] += 1
            num_reqs = 1 + int(torch.randint(0, 2, (1,), generator=g))
            start = int(torch.randint(0, 2, (1,), generator=g))
            dummy = step % 13 == 12
            got = self._prep_walk(fast, num_reqs, start=start, dummy=dummy)
            ref_runner = self._make_runner_mock(num_groups=num_groups)
            self._make_attn_groups(
                ref_runner, [self._make_builder(ref_runner, x) for x in range(num_groups)]
            )
            for x in range(num_groups):
                ref_runner.input_batch.block_table[x].get_cpu_tensor().copy_(tables[x])
            monkeypatch.setattr(am.envs, "TPU_HOST_PREP_REUSE", False, raising=False)
            monkeypatch.setattr(am.envs, "TPU_REUSE_UNCHANGED_BLOCK_TABLES", False, raising=False)
            want = self._prep_walk(ref_runner, num_reqs, start=start, dummy=dummy)
            monkeypatch.setattr(am.envs, "TPU_HOST_PREP_REUSE", True, raising=False)
            monkeypatch.setattr(am.envs, "TPU_REUSE_UNCHANGED_BLOCK_TABLES", True, raising=False)
            mismatches += sum(not torch.equal(got[k], want[k]) for k in want)
        assert (mismatches > 0) == broken, mismatches

    @pytest.mark.parametrize("num_groups", [1, 3])
    def test_each_staged_walk_owns_its_host_buffer(self, num_groups):
        """TorchTPU reads a non-blocking H2D source until the copy drains, so a
        later chunk, draft or dummy walk must neither refill nor drop an earlier
        walk's buffer before the staging fence releases it."""
        runner = self._make_runner_mock(num_groups=num_groups)
        self._make_attn_groups(
            runner, [self._make_builder(runner, gid) for gid in range(num_groups)]
        )
        snapshots = []
        for start, count, padded, dummy in [
            (0, 2, 4, False),
            (1, 1, 2, False),
            (0, 3, 4, True),
        ]:
            ctx = AttentionMetadataBuilderContext(
                num_reqs=count,
                start_index=start,
                use_max_model_len=True,
                seq_lens=torch.ones(padded, dtype=torch.int32),
                query_start_loc=torch.arange(padded + 1, dtype=torch.int32),
                request_distribution=torch.tensor(
                    [count, count, count], dtype=torch.int32
                ),
                position_ids_override=torch.zeros(1) if dummy else None,
            )
            stage_block_table_uploads(runner, ctx, padded)
            snapshots.append(runner._unfenced_h2d_sources[-1][0].clone())

        sources = [src for src, _ in runner._unfenced_h2d_sources]
        assert len(sources) == 3
        assert len({src.data_ptr() for src in sources}) == 3
        for src, snapshot in zip(sources, snapshots, strict=True):
            torch.testing.assert_close(src, snapshot, rtol=0, atol=0)
        # The first walk's rows survived the smaller batch and the dummy walk.
        expected = torch.zeros((4, 4), dtype=torch.int32)
        expected[:2] = runner.input_batch.block_table[0].get_cpu_tensor()[:2]
        torch.testing.assert_close(
            sources[0][: 4 * 4].view(4, 4), expected, rtol=0, atol=0
        )

    def test_each_unstaged_build_owns_its_host_buffer(self):
        """The unstaged build() fallback must not reuse a shared block table
        buffer across walks either."""
        runner = self._make_runner_mock(num_groups=1)
        builder = self._make_builder(runner, kv_cache_group_id=0)
        snapshots = []
        for start, count, padded in [(0, 2, 4), (1, 1, 2)]:
            runner._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
                num_reqs=count,
                start_index=start,
                use_max_model_len=True,
                seq_lens=torch.ones(padded, dtype=torch.int32),
                query_start_loc=torch.arange(padded + 1, dtype=torch.int32),
                request_distribution=torch.tensor(
                    [count, count, count], dtype=torch.int32
                ),
            )
            builder.build(
                common_prefix_len=0, common_attn_metadata=self._make_cm(padded)
            )
            snapshots.append(runner._unfenced_h2d_sources[-1][0].clone())

        sources = [src for src, _ in runner._unfenced_h2d_sources]
        assert len(sources) == 2
        assert sources[0].data_ptr() != sources[1].data_ptr()
        for src, snapshot in zip(sources, snapshots, strict=True):
            torch.testing.assert_close(src, snapshot, rtol=0, atol=0)

    def test_stage_h2d_upload_rejects_non_contiguous_source(self):
        runner = self._make_runner_mock(num_groups=1)
        non_contig = torch.zeros((4, 4), dtype=torch.int32)[:, :2]
        assert not non_contig.is_contiguous()
        with pytest.raises(AssertionError):
            stage_h2d_upload(runner, non_contig)
        assert runner._unfenced_h2d_sources == []

    def test_recycled_free_list_buffer_is_reused_and_zeroed(self):
        runner = self._make_runner_mock(num_groups=1)
        builder = self._make_builder(runner, kv_cache_group_id=0)
        self._make_attn_groups(runner, [builder])
        recycled = torch.full((4 * 4,), 99, dtype=torch.int32)
        ptr = recycled.data_ptr()
        runner._free_h2d_sources[(4 * 4, torch.int32)] = [recycled]

        ctx = AttentionMetadataBuilderContext(
            num_reqs=2,
            start_index=0,
            use_max_model_len=True,
            seq_lens=torch.ones(4, dtype=torch.int32),
            query_start_loc=torch.arange(5, dtype=torch.int32),
            request_distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
        )
        stage_block_table_uploads(runner, ctx, 4)

        assert runner._free_h2d_sources[(4 * 4, torch.int32)] == []
        used, release_cb = runner._unfenced_h2d_sources[-1]
        assert id(used) in runner._registered_h2d_sources
        assert used.data_ptr() == ptr
        # Padded tail rows (2..3) were zeroed before refilling rows 0..1.
        assert used.view(4, 4)[2:].tolist() == [[0, 0, 0, 0], [0, 0, 0, 0]]
        release_cb()
        assert runner._free_h2d_sources[(4 * 4, torch.int32)] == [used]

    def test_staged_build_skips_per_group_upload(self):
        """With views staged, build() must not touch the CPU block table."""
        runner = self._make_runner_mock(num_groups=1)
        builder = self._make_builder(runner, kv_cache_group_id=0)
        self._make_attn_groups(runner, [builder])
        ctx = AttentionMetadataBuilderContext(
            num_reqs=2,
            start_index=0,
            use_max_model_len=True,
            seq_lens=torch.ones((4,), dtype=torch.int32),
            query_start_loc=torch.arange(5, dtype=torch.int32),
            request_distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
        )
        runner._attn_metadata_builder_ctx = ctx
        stage_block_table_uploads(runner, ctx, 4)
        source = runner.input_batch.block_table[0].get_cpu_tensor
        assert source.call_count == 1  # staging read it once

        builder.build(common_prefix_len=0, common_attn_metadata=self._make_cm(4))
        assert source.call_count == 1  # build() did not read it again

    def test_staging_respects_gid_subset_and_dummy_override(self):
        runner = self._make_runner_mock(num_groups=2)
        builders = [
            self._make_builder(runner, kv_cache_group_id=gid) for gid in range(2)
        ]
        self._make_attn_groups(runner, builders)
        ctx = AttentionMetadataBuilderContext(
            num_reqs=2,
            start_index=0,
            use_max_model_len=True,
            seq_lens=torch.ones((4,), dtype=torch.int32),
            query_start_loc=torch.arange(5, dtype=torch.int32),
            request_distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
        )
        runner._attn_metadata_builder_ctx = ctx

        # Subset: only gid 1 is staged (the draft's targeted walk).
        stage_block_table_uploads(runner, ctx, 4, gids={1})
        assert set(ctx.staged_block_tables) == {1}

        # Dummy runs stage the same layout with zero-filled tables (so
        # warmup dispatches the same program sequence serving does) and
        # never read the CPU source tables.
        source_calls_before = runner.input_batch.block_table[
            0
        ].get_cpu_tensor.call_count
        override = torch.zeros((3, 8), dtype=torch.int32)
        ctx_dummy = AttentionMetadataBuilderContext(
            num_reqs=2,
            start_index=0,
            use_max_model_len=True,
            seq_lens=torch.ones((4,), dtype=torch.int32),
            query_start_loc=torch.arange(5, dtype=torch.int32),
            request_distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
            position_ids_override=override,
        )
        stage_block_table_uploads(runner, ctx_dummy, 4)
        assert set(ctx_dummy.staged_block_tables) == {0, 1}
        for staged in ctx_dummy.staged_block_tables.values():
            assert torch.equal(staged, torch.zeros_like(staged))
        assert (
            runner.input_batch.block_table[0].get_cpu_tensor.call_count
            == source_calls_before
        )

        # And build() must consume the staged zero table while keeping the
        # override positions.
        runner._attn_metadata_builder_ctx = ctx_dummy
        meta = builders[0].build(
            common_prefix_len=0, common_attn_metadata=self._make_cm(4)
        )
        assert meta.input_positions is override
        assert torch.equal(meta.block_tables, torch.zeros_like(meta.block_tables))

        # Pre-init runs (no attn_groups yet) skip staging entirely.
        runner.attn_groups = []
        ctx_preinit = AttentionMetadataBuilderContext(
            num_reqs=2,
            start_index=0,
            use_max_model_len=True,
            seq_lens=torch.ones((4,), dtype=torch.int32),
            query_start_loc=torch.arange(5, dtype=torch.int32),
            request_distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
        )
        stage_block_table_uploads(runner, ctx_preinit, 4)
        assert ctx_preinit.staged_block_tables is None


class TestDraftReuseTargetBlockTables:
    """TPU_HOST_DRAFT_REUSE_TARGET_BT: the draft walk's tables sliced from the
    target walk's staged upload must be bitwise what the draft walk would
    stage itself, and every unprovable case must fall back (None)."""

    _P = TestAttentionMetadataBuilderPlumbing
    _make_runner_mock = _P._make_runner_mock
    _make_builder = _P._make_builder
    _make_mamba_builder = _P._make_mamba_builder
    _make_attn_groups = _P._make_attn_groups
    _prep_runner = _P._prep_runner
    _versioned_runner = _P._versioned_runner

    def _ctx(self, num_reqs, start=0, padded=4, dummy=False):
        return AttentionMetadataBuilderContext(
            num_reqs=num_reqs,
            start_index=start,
            use_max_model_len=True,
            seq_lens=torch.ones(padded, dtype=torch.int32),
            query_start_loc=torch.arange(padded + 1, dtype=torch.int32),
            request_distribution=torch.tensor([num_reqs] * 3, dtype=torch.int32),
            position_ids_override=torch.zeros(1) if dummy else None,
        )

    def _runner(self, monkeypatch, num_groups=3, flag=True):
        import vllm_torchtpu.layers.core.attention_metadata as am

        runner, tables = self._versioned_runner(monkeypatch, num_groups)
        monkeypatch.setattr(am.envs, "TPU_HOST_DRAFT_REUSE_TARGET_BT", flag, raising=False)
        return runner, tables

    def _fresh(self, runner, num_reqs, start, padded, gids, dummy=False):
        """What the draft walk stages without reuse (reuse caches cleared so
        the fresh path packs the current rows)."""
        runner._staged_block_tables_reuse = {}
        runner._staged_block_tables_fast = {}
        ctx = self._ctx(num_reqs, start, padded, dummy)
        stage_block_table_uploads(runner, ctx, padded, gids=gids)
        return ctx.staged_block_tables

    def _fill(self, tables, g):
        rnd = lambda n: int(torch.randint(0, n, (1,), generator=g))  # noqa: E731
        for t in tables:
            for row in range(4):
                t.add_row([1 + rnd(50) for _ in range(1 + rnd(5))], row)
        return rnd

    @pytest.mark.parametrize("gids", [{2}, {1, 2}, {0, 1, 2}])
    def test_slice_is_bitwise_the_draft_staging(self, monkeypatch, gids):
        from vllm_torchtpu.layers.core.attention_metadata import reuse_staged_block_tables

        runner, tables = self._runner(monkeypatch)
        g = torch.Generator().manual_seed(11 + len(gids))
        rnd = self._fill(tables, g)
        hits = 0
        for step in range(40):
            num_reqs = 1 + rnd(3)
            start = rnd(4 - num_reqs + 1)
            target_pad = num_reqs + rnd(5 - num_reqs) if step % 3 else 4
            draft_pad = num_reqs + rnd(5 - num_reqs)
            dummy = step % 13 == 12
            if step % 5 == 0:
                t = tables[rnd(3)]
                t.append_row([1 + rnd(50)], rnd(4))
            target = self._ctx(num_reqs, start, target_pad, dummy)
            stage_block_table_uploads(runner, target, target_pad)
            draft = self._ctx(num_reqs, start, draft_pad, dummy)
            got = reuse_staged_block_tables(runner, target, draft, draft_pad, gids)
            want = self._fresh(runner, num_reqs, start, draft_pad, gids, dummy)
            if draft_pad > target_pad:
                assert got is None
                continue
            assert got is not None and set(got) == set(want)
            for k in want:
                assert got[k].shape == want[k].shape
                assert torch.equal(got[k], want[k]), (step, k)
            hits += 1
        assert hits > 10

    def test_fallbacks(self, monkeypatch):
        from vllm_torchtpu.layers.core.attention_metadata import reuse_staged_block_tables

        runner, tables = self._runner(monkeypatch)
        self._fill(tables, torch.Generator().manual_seed(3))
        target = self._ctx(2, 1, 4)
        stage_block_table_uploads(runner, target, 4)
        ok = reuse_staged_block_tables(runner, target, self._ctx(2, 1, 3), 3, {2})
        assert ok is not None
        # different live rows / start / dummy-ness / no source / unknown gid
        assert reuse_staged_block_tables(runner, target, self._ctx(1, 1, 3), 3, {2}) is None
        assert reuse_staged_block_tables(runner, target, self._ctx(2, 0, 3), 3, {2}) is None
        assert reuse_staged_block_tables(runner, target, self._ctx(2, 1, 3, True), 3, {2}) is None
        assert reuse_staged_block_tables(runner, None, self._ctx(2, 1, 3), 3, {2}) is None
        assert reuse_staged_block_tables(runner, target, self._ctx(2, 1, 3), 3, {7}) is None
        # draft padding larger than the target's
        assert reuse_staged_block_tables(runner, target, self._ctx(2, 1, 4), 5, {2}) is None
        # a row mutator ran after the target walk (version moved)
        tables[2].append_row([9], 1)
        assert reuse_staged_block_tables(runner, target, self._ctx(2, 1, 3), 3, {2}) is None
        # another group's mutation does not block group 2
        target = self._ctx(2, 1, 4)
        stage_block_table_uploads(runner, target, 4)
        tables[0].append_row([9], 1)
        assert reuse_staged_block_tables(runner, target, self._ctx(2, 1, 3), 3, {2}) is not None
        assert reuse_staged_block_tables(runner, target, self._ctx(2, 1, 3), 3, {0, 2}) is None

    def test_width_mismatch_falls_back(self, monkeypatch):
        from vllm_torchtpu.layers.core.attention_metadata import reuse_staged_block_tables

        runner, tables = self._runner(monkeypatch)
        self._fill(tables, torch.Generator().manual_seed(5))
        target = self._ctx(2, 0, 4)
        stage_block_table_uploads(runner, target, 4)
        n, w, v = target.staged_block_table_geom[2]
        target.staged_block_table_geom[2] = (n, w + 1, v)
        assert reuse_staged_block_tables(runner, target, self._ctx(2, 0, 4), 4, {2}) is None

    def test_versions_off_never_reuse(self, monkeypatch):
        import vllm_torchtpu.layers.core.attention_metadata as am
        from vllm_torchtpu.layers.core.attention_metadata import reuse_staged_block_tables

        runner, tables = self._runner(monkeypatch)
        self._fill(tables, torch.Generator().manual_seed(6))
        monkeypatch.setattr(am, "block_table_version", lambda t: None)
        target = self._ctx(2, 0, 4)
        stage_block_table_uploads(runner, target, 4)
        assert reuse_staged_block_tables(runner, target, self._ctx(2, 0, 4), 4, {2}) is None

    def test_flag_off_records_nothing_and_never_reuses(self, monkeypatch):
        from vllm_torchtpu.layers.core.attention_metadata import reuse_staged_block_tables

        runner, tables = self._runner(monkeypatch, flag=False)
        self._fill(tables, torch.Generator().manual_seed(8))
        target = self._ctx(2, 0, 4)
        stage_block_table_uploads(runner, target, 4)
        assert target.staged_block_table_geom is None
        assert reuse_staged_block_tables(runner, target, self._ctx(2, 0, 4), 4, {2}) is None

    def test_mamba_group_falls_back(self, monkeypatch):
        from vllm_torchtpu.layers.core.attention_metadata import reuse_staged_block_tables

        runner, tables = self._runner(monkeypatch, num_groups=2)
        self._fill(tables, torch.Generator().manual_seed(9))
        self._make_attn_groups(
            runner, [self._make_builder(runner, 0), self._make_mamba_builder(runner, 1)]
        )
        target = self._ctx(2, 0, 4)
        stage_block_table_uploads(runner, target, 4)
        assert reuse_staged_block_tables(runner, target, self._ctx(2, 0, 4), 4, {1}) is None
        assert reuse_staged_block_tables(runner, target, self._ctx(2, 0, 4), 4, {0}) is not None
