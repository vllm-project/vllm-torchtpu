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
"""Kimi-K3.1's gathered-fold lists (dsa_gather) in interpret mode."""

import numpy as np
import pytest


class _Selection:
    """The attributes dsa_gather.compact reads of a TopkSelect."""

    def __init__(self, mask_ref, bounds_ref, vrows, words):
        self.mask_ref, self.bounds_ref, self.vrows, self.words = (
            mask_ref,
            bounds_ref,
            vrows,
            words,
        )
        self.parts, self.blocks = 1, vrows // 8
        self.word_mode = words

    def plane_bits(self, s, block):
        import jax

        if self.words:
            return (
                jax.lax.shift_right_logical(self.mask_ref[s // 32, block, :], s % 32)
                & 1
            )
        return (
            jax.lax.shift_right_logical(self.mask_ref[s // 4, block, :], 8 * (s % 4))
            & 255
        )

    def plane_tile(self, t, block):
        return self.mask_ref[t, block, :]

    def _block_planes(self, b):
        return self.bounds_ref[b]


def _reference(mask, bounds, capacity, sequence_rows=1, table=None):
    """Per virtual row: (codes, bits, count) of the distinct sublane rows its
    sequence (``sequence_rows`` aligned rows) selects, with its own tokens; with
    ``table`` ([rows, pages] pool blocks) the codes name pool rows."""
    vrows = mask.shape[0]
    codes = np.zeros((vrows, capacity), np.int64)
    bits = np.zeros((vrows, capacity), np.int64)
    counts = np.zeros(vrows, np.int64)
    for v in range(vrows):
        first = v // sequence_rows * sequence_rows
        union = mask[first : first + sequence_rows, : 128 * bounds[v // 8]].any(axis=0)
        rows = np.unique(np.flatnonzero(union) // 4)
        tokens = np.flatnonzero(mask[v, : 128 * bounds[v // 8]])
        word = np.zeros(len(rows), np.int64)
        np.bitwise_or.at(word, np.searchsorted(rows, tokens // 4), 1 << (tokens % 4))
        counts[v] = len(rows)
        n = min(len(rows), capacity)
        pages = rows[:n] // 128 if table is None else table[v, rows[:n] // 128]
        codes[v, :n] = (pages << 7) | (rows[:n] % 128)
        bits[v, :n] = word[:n]
    return codes, bits, counts


@pytest.mark.parametrize(
    "words,sequence_rows,resolved,trip_pages,bounds",
    [
        (False, 1, False, 0, (96, 45)),
        (True, 1, False, 0, (96, 45)),
        (False, 4, False, 0, (96, 45)),
        (False, 1, True, 0, (96, 45)),
        (False, 4, True, 0, (96, 45)),
        (True, 1, True, 32, (96, 45)),  # by pages, bit words, resolved
        (False, 1, True, 2, (96, 45)),
        (False, 1, False, 1, (96, 45)),
        (False, 4, True, 16, (96, 45)),  # by pages, a verify sequence's union
        (True, 4, False, 32, (96, 45)),
        (True, 1, True, 16, (68, 45)),  # by pages, a page past a full trip: folded
        (False, 4, True, 16, (68, 45)),
        (True, 4, True, 16, (0, 45)),  # by pages, an empty block beside a marked one
        (False, 1, True, 16, (68,)),  # by pages, a call of one block
    ],
)
def test_compact_lists_each_rows_selected_sublane_rows(
    words, sequence_rows, resolved, trip_pages, bounds
):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

    vrows, planes, capacity = 8 * len(bounds), 96, dsa_gather.capacity(sequence_rows)
    rng = np.random.default_rng(0)
    mask = np.zeros((vrows, planes * 128), np.uint8)
    for v in range(vrows):
        count = [0, 1, 40, 300, 128, 900, 5, 2048][
            v % 8
        ]  # 900 and 2048: past the capacity
        mask[
            v,
            rng.choice(
                planes * 128 if v % 3 else 4000, min(count, 4000), replace=False
            ),
        ] = 1
    bounds = np.array(bounds, np.int32)  # 45: not whole trips
    for b, bound in enumerate(bounds):
        mask[8 * b : 8 * b + 8, 128 * bound :] = 0
    if words:
        bits = mask.reshape(vrows, planes // 32, 32, 128).astype(np.uint32)
        packed = (bits << np.arange(32, dtype=np.uint32)[None, None, :, None]).sum(
            axis=2, dtype=np.uint32
        )
        packed = packed.transpose(1, 0, 2).view(np.int32)
    else:
        planes_major = mask.reshape(vrows, planes // 4, 4, 128).astype(np.uint32)
        packed = (
            planes_major << (8 * np.arange(4, dtype=np.uint32))[None, None, :, None]
        ).sum(axis=2, dtype=np.uint32)
        packed = packed.transpose(1, 0, 2).view(np.int32)

    # Resolved lists: each row's local pages on distinct pool blocks.
    pages = planes // 4
    table = rng.permutation(1 << 17)[: vrows * pages].reshape(vrows, pages)
    field = dsa_gather.ROW_BITS if resolved else dsa_gather.CODE_BITS

    def kernel(
        bounds_ref, table_ref, mask_ref, words_out, counts_out, smem_out, *scratch
    ):
        lists = dsa_gather.GatherScratch.of(scratch)
        if not resolved:
            blocks = None
        elif trip_pages:
            blocks = dsa_gather.PoolBlocks(
                table_ref,
                lambda row: row * pages,
                lambda page: jnp.minimum(page, pages - 1),
            )
        else:
            blocks = lambda row, page: table_ref[  # noqa: E731
                row * pages + jnp.minimum(page, pages - 1)
            ]
        dsa_gather.compact(
            _Selection(mask_ref, bounds_ref, vrows, words),
            lists,
            0,
            sequence_rows,
            blocks,
            pages=trip_pages,
        )
        words_out[...] = lists.codes[...]
        counts_out[...] = lists.counts[...]
        for v in range(vrows):
            smem_out[v] = lists.smem_counts[v, 0] * 65536 + (
                lists.smem_codes[v, 1] & 0xFFFF
            )

    vmem, smem = (
        pl.BlockSpec(memory_space=pltpu.VMEM),
        pl.BlockSpec(memory_space=pltpu.SMEM),
    )
    words, counts, check = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((vrows, capacity), jnp.int32),
            jax.ShapeDtypeStruct((vrows, 128), jnp.int32),
            jax.ShapeDtypeStruct((vrows,), jnp.int32),
        ),
        in_specs=[smem, smem, vmem],
        out_specs=(vmem, vmem, smem),
        scratch_shapes=dsa_gather.scoped_scratch(vrows, sequence_rows),
        interpret=pltpu.InterpretParams(),
    )(
        jnp.asarray(bounds),
        jnp.asarray(table.reshape(-1), jnp.int32),
        jnp.asarray(packed),
    )
    want_codes, want_bits, want_counts = _reference(
        mask, bounds, capacity, sequence_rows, table if resolved else None
    )
    words = np.asarray(words)
    codes, bits = words & (2**field - 1), words >> field
    np.testing.assert_array_equal(np.asarray(counts)[:, 0], want_counts)
    held = np.minimum(want_counts, capacity)
    for v in range(vrows):
        np.testing.assert_array_equal(
            np.asarray(codes)[v, : held[v]], want_codes[v, : held[v]], err_msg=str(v)
        )
        np.testing.assert_array_equal(
            np.asarray(bits)[v, : held[v]], want_bits[v, : held[v]], err_msg=str(v)
        )
        assert not np.asarray(bits)[v, held[v] :].any()
    np.testing.assert_array_equal(
        np.asarray(check), want_counts * 65536 + (want_codes[:, 1] & 0xFFFF)
    )


@pytest.mark.parametrize("trip_pages", [16, 32])  # PAGE_LISTS: B16x4-B64x4, B8x4
@pytest.mark.parametrize(
    "resolved,wait,tile",
    [
        (False, True, False),
        (True, True, False),
        (True, False, False),
        (True, True, True),
    ],
)
def test_count_lists_and_compact_groups_match_compact(resolved, wait, tile, trip_pages):
    """The deferred lists (dsa_gather.deferred): count_lists' counts from the mask
    words and compact_groups' lists, group by group, are compact's by pages, with
    stale bytes in the words past each block's plane bound; with ``wait`` False,
    once wait_groups has waited for the groups' SMEM copies; with ``tile``, the pool
    blocks read from fill_block_tile's tile instead of the table."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

    sequence_rows = 4
    bounds = np.array((96, 45, 68, 0), np.int32)
    vrows, planes, capacity = 8 * len(bounds), 96, dsa_gather.capacity(sequence_rows)
    rng = np.random.default_rng(1)
    mask = np.zeros((vrows, planes * 128), np.uint8)
    for v in range(vrows):
        count = [0, 1, 40, 300, 128, 900, 5, 2048][
            v % 8
        ]  # 900 and 2048: past the capacity
        mask[v, rng.choice(planes * 128, count, replace=False)] = 1
    for b, bound in enumerate(bounds):
        mask[8 * b : 8 * b + 8, 128 * bound :] = 0
    planes_major = mask.reshape(vrows, planes // 4, 4, 128).astype(np.uint32)
    packed = (
        planes_major << (8 * np.arange(4, dtype=np.uint32))[None, None, :, None]
    ).sum(axis=2, dtype=np.uint32)
    packed = packed.transpose(1, 0, 2).view(np.int32).copy()
    for b, bound in enumerate(
        bounds
    ):  # the select leaves words past a block's bound stale
        stale = (
            rng.integers(0, 2, size=(planes // 4, 8, 128), dtype=np.int32) * 0x01010101
        )
        keep = (np.arange(planes)[:, None] < bound).reshape(planes // 4, 4)
        bytes_kept = (keep * (0xFF << (8 * np.arange(4)))).sum(axis=1).astype(np.int64)
        held = packed[:, 8 * b : 8 * b + 8, :].astype(np.int64)
        packed[:, 8 * b : 8 * b + 8, :] = (
            ((held & bytes_kept[:, None, None]) | (stale & ~bytes_kept[:, None, None]))
            .astype(np.uint32)
            .view(np.int32)
        )
    pages = planes // 4
    table = rng.permutation(1 << 17)[: vrows * pages].reshape(vrows, pages)
    field = dsa_gather.ROW_BITS if resolved else dsa_gather.CODE_BITS

    class Selection(_Selection):
        def __init__(self, mask_ref, bounds_ref):
            super().__init__(mask_ref, bounds_ref, vrows, False)
            self.words = planes // 4  # TopkSelect.words: the mask's words a row

    def kernel(
        bounds_ref, table_ref, mask_ref, words_out, counts_out, smem_out, *scratch
    ):
        block_tile = scratch[-1] if tile else None
        lists = dsa_gather.GatherScratch.of(scratch[:-1] if tile else scratch)
        blocks = (
            dsa_gather.PoolBlocks(
                table_ref,
                lambda row: row * pages,
                lambda page: jnp.minimum(page, pages - 1),
                block_tile,
            )
            if resolved
            else None
        )
        if tile:
            dsa_gather.fill_block_tile(blocks, vrows, pages)
        selection = Selection(mask_ref, bounds_ref)
        dsa_gather.count_lists(selection, lists, 0, sequence_rows)
        groups = vrows // dsa_gather.list_group_rows(selection)
        for g in range(groups):
            dsa_gather.compact_groups(
                selection,
                lists,
                0,
                sequence_rows,
                blocks,
                trip_pages,
                jnp.int32(g),
                jnp.int32(g + 1),
                wait,
            )
        if not wait:
            dsa_gather.wait_groups(selection, lists, 0, jnp.int32(0), jnp.int32(groups))
        words_out[...] = lists.codes[...]
        counts_out[...] = lists.counts[...]
        for v in range(vrows):
            smem_out[v] = lists.smem_counts[v, 0] * 65536 + (
                lists.smem_codes[v, 1] & 0xFFFF
            )

    vmem, smem = (
        pl.BlockSpec(memory_space=pltpu.VMEM),
        pl.BlockSpec(memory_space=pltpu.SMEM),
    )
    scratch = list(dsa_gather.scoped_scratch(vrows, sequence_rows))
    if tile:
        scratch.append(pltpu.VMEM((vrows, 128), jnp.int32))
    words, counts, check = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((vrows, capacity), jnp.int32),
            jax.ShapeDtypeStruct((vrows, 128), jnp.int32),
            jax.ShapeDtypeStruct((vrows,), jnp.int32),
        ),
        in_specs=[smem, smem, vmem],
        out_specs=(vmem, vmem, smem),
        scratch_shapes=scratch,
        interpret=pltpu.InterpretParams(),
    )(
        jnp.asarray(bounds),
        jnp.asarray(table.reshape(-1), jnp.int32),
        jnp.asarray(packed),
    )
    want_codes, want_bits, want_counts = _reference(
        mask, bounds, capacity, sequence_rows, table if resolved else None
    )
    words = np.asarray(words)
    codes, bits = words & (2**field - 1), words >> field
    np.testing.assert_array_equal(np.asarray(counts)[:, 0], want_counts)
    held = np.minimum(want_counts, capacity)
    for v in range(vrows):
        np.testing.assert_array_equal(
            codes[v, : held[v]], want_codes[v, : held[v]], err_msg=str(v)
        )
        np.testing.assert_array_equal(
            bits[v, : held[v]], want_bits[v, : held[v]], err_msg=str(v)
        )
    np.testing.assert_array_equal(
        np.asarray(check), want_counts * 65536 + (want_codes[:, 1] & 0xFFFF)
    )


def test_token_lanes_spread_each_rows_bits():
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

    bits = np.random.default_rng(1).integers(0, 16, (1, 128)).astype(np.int32)

    def kernel(bits_ref, lanes_out):
        lanes_out[...] = dsa_gather.token_lanes(bits_ref[...])

    lanes = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((1, 512), jnp.int32),
        interpret=pltpu.InterpretParams(),
    )(jnp.asarray(bits))
    want = (bits[0][:, None] >> np.arange(4)[None, :]) & 1
    np.testing.assert_array_equal(np.asarray(lanes)[0], want.reshape(-1))


def test_token_lanes_rows_spread_like_token_lanes():
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

    bits = np.random.default_rng(2).integers(0, 256, (8, 128)).astype(np.int32)

    def kernel(bits_ref, rows_out, each_out):
        rows_out[...] = dsa_gather.token_lanes_rows(bits_ref[...])
        for r in range(8):
            each_out[pl.ds(r, 1), :] = dsa_gather.token_lanes(bits_ref[pl.ds(r, 1), :])

    rows, each = pl.pallas_call(
        kernel,
        out_shape=(jax.ShapeDtypeStruct((8, 512), jnp.int32),) * 2,
        interpret=pltpu.InterpretParams(),
    )(jnp.asarray(bits))
    want = (bits[:, :, None] >> np.arange(4)[None, None, :]) & 1
    np.testing.assert_array_equal(np.asarray(rows), want.reshape(8, -1))
    np.testing.assert_array_equal(np.asarray(rows), np.asarray(each))


def test_gathered_64_row_calls_take_three_ring_slots():
    """Gathered plain B128 and B32x4 verifies (64 group rows, six heads) hold
    three query/partial ring slots and fewer page steps; the verifies keep
    each row's new-token latent once. Other calls keep their plans."""
    import jax.numpy as jnp

    from vllm_torchtpu.megakernel.kimi_k3.kernels import mla_dcp

    fp8 = jnp.float8_e4m3fn
    for sequence_rows, buffers in ((1, 3), (4, 2)):
        ring = mla_dcp.persistent_scratch(
            64, 16, 6, cache_dtype=fp8, sequence_rows=sequence_rows, gathered=True
        )
        assert ring[0].shape[0] == ring[2].shape[0] == 3
        plan = mla_dcp.target_page_plan(64, 6, sequence_rows, fp8, gathered=True)
        assert plan["buffers"] == buffers
        assert (
            mla_dcp.persistent_scratch(
                64, 16, 6, cache_dtype=fp8, sequence_rows=sequence_rows
            )[0].shape[0]
            == 2
        )
        assert mla_dcp.target_page_plan(64, 6, sequence_rows, fp8) == mla_dcp.page_plan(
            64, 6, sequence_rows, fp8
        )
    # The DSpark draft's chunk_rows calls keep their own ring.
    draft = dict(cache_dtype=fp8, sequence_rows=4, force_chunks=True, chunk_rows=4)
    assert (
        mla_dcp.persistent_scratch(64, 16, 6, gathered=True, **draft)[0].shape
        == mla_dcp.persistent_scratch(64, 16, 6, **draft)[0].shape
    )
    assert (
        mla_dcp.persistent_scratch(48, 16, 6, cache_dtype=fp8, gathered=True)[0].shape[
            0
        ]
        == 3
    )  # B96 as before
    compact = mla_dcp.scoped_scratch(
        64,
        2,
        2,
        heads=6,
        group=16,
        cache_dtype=fp8,
        page_tokens=512,
        sequence_rows=4,
        compact_new_rows=True,
    )
    full = mla_dcp.scoped_scratch(
        64, 2, 2, heads=6, group=16, cache_dtype=fp8, page_tokens=512, sequence_rows=4
    )
    assert compact[7].shape == (16, 8, mla_dcp.LANES) and full[7].shape == (
        16,
        24,
        mla_dcp.LANES,
    )


def test_compact_two_part_rows_list_each_rows_halves_in_order():
    """Four rows of two parts (virtual rows 2 r, 2 r + 1: the first and second
    half of the local tokens) list each row's selection over both halves."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_gather

    part, capacity = 48, dsa_gather.capacity(1)
    rng = np.random.default_rng(1)
    rows = np.zeros((4, 2 * part * 128), np.uint8)
    for r, (count, span) in enumerate(
        [(200, 2 * part * 128), (60, part * 128), (2048, 2 * part * 128), (0, 1)]
    ):
        rows[r, rng.choice(span, count, replace=False)] = 1
    mask = np.zeros((8, part * 128), np.uint8)
    for r in range(4):
        mask[2 * r], mask[2 * r + 1] = rows[r, : part * 128], rows[r, part * 128 :]
    planes_major = mask.reshape(8, part // 4, 4, 128).astype(np.uint32)
    packed = (
        planes_major << (8 * np.arange(4, dtype=np.uint32))[None, None, :, None]
    ).sum(axis=2, dtype=np.uint32)
    packed = packed.transpose(1, 0, 2).view(np.int32)
    bounds = np.array([part], np.int32)

    def kernel(bounds_ref, mask_ref, words_out, counts_out, *scratch):
        selection = _Selection(mask_ref, bounds_ref, 8, False)
        selection.parts, selection.planes = 2, part
        lists = dsa_gather.GatherScratch.of(scratch)
        dsa_gather.compact(selection, lists, 0, 1)
        words_out[...] = lists.codes[...]
        counts_out[...] = lists.counts[...]

    vmem, smem = (
        pl.BlockSpec(memory_space=pltpu.VMEM),
        pl.BlockSpec(memory_space=pltpu.SMEM),
    )
    words, counts = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((8, capacity), jnp.int32),
            jax.ShapeDtypeStruct((8, 128), jnp.int32),
        ),
        in_specs=[smem, vmem],
        out_specs=(vmem, vmem),
        scratch_shapes=dsa_gather.scoped_scratch(8, 1),
        interpret=pltpu.InterpretParams(),
    )(jnp.asarray(bounds), jnp.asarray(packed))
    full = np.zeros((8, 2 * part * 128), np.uint8)
    full[:4] = rows
    want_codes, want_bits, want_counts = _reference(
        full, np.array([2 * part]), capacity
    )
    words = np.asarray(words)
    codes, bits = words & (2**dsa_gather.CODE_BITS - 1), words >> dsa_gather.CODE_BITS
    np.testing.assert_array_equal(np.asarray(counts)[:, 0], want_counts)
    held = np.minimum(want_counts, capacity)
    for v in range(8):
        np.testing.assert_array_equal(
            codes[v, : held[v]], want_codes[v, : held[v]], err_msg=str(v)
        )
        np.testing.assert_array_equal(
            bits[v, : held[v]], want_bits[v, : held[v]], err_msg=str(v)
        )
