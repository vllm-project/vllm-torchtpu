# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of the prefill window plan: pieces, aligned packing, the N-1
decoder rows, prefix-hit replay starts, and the commit's visible-row rule
(every pool row a later reader reads is committed)."""

import numpy as np
import pytest

from vllm_torchtpu.megakernel.deepseek_v41 import prefill_plan as pp
from vllm_torchtpu.megakernel.program import RequestInput

pytestmark = pytest.mark.cpu_test

ENCODER, DECODER = range(20), range(20, 40)


def _request(req_id, computed, scheduled, num_tokens, prompt=None, replay=-1):
    return RequestInput(
        req_id=req_id,
        computed=computed,
        scheduled=scheduled,
        token_ids=np.zeros(num_tokens + 8, np.int32),
        num_tokens=num_tokens,
        num_prompt_tokens=num_tokens if prompt is None else prompt,
        block_tables=(),
        replay_start=replay,
    )


def test_prompt_rows_follow_the_split_step():
    # A middle chunk: every scheduled row; the final chunk: all but the last.
    assert pp.prompt_rows(0, 2044, 8192) == 2044
    assert pp.prompt_rows(6132, 2044, 8192) == 2044
    assert pp.prompt_rows(8176, 16, 8192) == 15
    assert pp.prompt_rows(8191, 1, 8192) == 0  # the decode program's row only
    assert pp.prompt_rows(100, 1, 101) == 0  # a decode
    assert pp.prompt_rows(0, 0, 50) == 0  # not scheduled
    requests = [
        _request("a", 0, 2044, 8192),
        _request("b", 4092, 1000, 5092),
        _request("c", 300, 1, 301),
        _request("d", 1152, 300, 1452, prompt=1000, replay=1152),  # resumed
    ]
    chunks = pp.prompt_chunks(requests)
    assert [(c.request, c.start, c.end) for c in chunks] == [
        (0, 0, 2044),
        (1, 4092, 5091),
        (3, 1152, 1451),
    ]
    assert chunks[2].replay_start == 1152 and chunks[2].prompt_len == 1000
    # The resumed request's decoder rows start at its replay start.
    assert chunks[2].decoder_start == 1152


def test_chunk_rejects_rows_past_the_next_to_last_token():
    with pytest.raises(ValueError):
        pp.PromptChunk(0, 0, 100, 100, 100)
    with pytest.raises(ValueError):
        pp.PromptChunk(0, 10, 50, 100, 100, replay_start=128)


def test_final_chunk_decoder_rows_are_n_minus_128_to_n_minus_2():
    for n in (2048, 8192, 131072, 300, 129, 128, 40):
        chunk = pp.PromptChunk(0, max(0, n - 1500), n - 1, n, n)
        (piece,) = pp.plan_pieces(chunk, 8192)
        assert piece.decoder_first == max(0, n - 128)
        assert piece.end - 1 == n - 2
        assert piece.decoder_length == min(n - 1, 127)
        assert piece.draft_first == max(0, n - 128)
        assert piece.draft_length == min(n - 1, 127)
        assert piece.final


def test_middle_chunk_has_no_decoder_rows():
    piece = pp.plan_pieces(pp.PromptChunk(0, 0, 2044, 8192, 8192), 8192)[0]
    assert piece.decoder_length == 0 and piece.draft_length == 0 and not piece.final
    # A middle chunk ending inside the last 128 runs its tail through the decoder.
    piece = pp.plan_pieces(pp.PromptChunk(0, 6000, 8150, 8192, 8192), 8192)[0]
    assert (piece.decoder_first, piece.decoder_length) == (8064, 86)
    assert (piece.draft_first, piece.draft_length) == (8064, 86)


def test_pieces_split_at_the_largest_window_and_decoder_bucket():
    chunk = pp.PromptChunk(3, 100, 20000, 30000, 30000)
    pieces = pp.plan_pieces(chunk, 8192)
    assert [(p.start, p.end) for p in pieces] == [
        (100, 8292),
        (8292, 16484),
        (16484, 20000),
    ]
    # A resumed request: every row past prompt_len - 128 is a decoder row.
    chunk = pp.PromptChunk(0, 0, 6000, 1000, 6001)
    pieces = pp.plan_pieces(chunk, 8192, 2048)
    assert [(p.start, p.end, p.decoder_length) for p in pieces] == [
        (0, 2920, 2048),
        (2920, 4968, 2048),
        (4968, 6000, 1032),
    ]


def _check_window(window):
    end = 0
    for piece, offset in zip(window.pieces, window.offsets):
        assert offset % pp.ALIGN == 0 and offset >= end
        end = offset + piece.length
    assert end <= window.size and window.size in pp.WINDOWS
    assert len(window.pieces) <= pp.SLOTS
    smaller = [w for w in pp.WINDOWS if w < window.size]
    assert not smaller or end > max(smaller)
    positions = window.positions()
    slots = window.row_slots()
    assert (positions >= 0).sum() == window.rows == (slots >= 0).sum()
    table = window.descriptor()
    for i, (piece, offset) in enumerate(zip(window.pieces, window.offsets)):
        assert table[pp.FIELD["offset"], i] == offset
        assert table[pp.FIELD["start"], i] == piece.start
        assert table[pp.FIELD["length"], i] == piece.length
        np.testing.assert_array_equal(
            positions[offset : offset + piece.length], np.arange(piece.start, piece.end)
        )
    assert (table[:, len(window.pieces) :] == 0).all()
    rows = window.decoder_rows()
    dpos = window.decoder_positions()
    ends = [
        d + p.decoder_length
        for p, d in zip(window.pieces, window.decoder_offsets)
        if p.decoder_length
    ]
    expected = min(b for b in pp.DECODER_BUCKETS if b >= max(ends)) if ends else 0
    assert window.decoder_size == expected
    for piece, doff in zip(window.pieces, window.decoder_offsets):
        if piece.decoder_length:
            assert doff % pp.ALIGN == 0
            np.testing.assert_array_equal(
                dpos[doff : doff + piece.decoder_length],
                np.arange(piece.decoder_first, piece.end),
            )
    assert (rows >= 0).sum() == sum(p.decoder_length for p in window.pieces)
    # Stripes cover every real row once.
    covered = np.zeros(window.size, bool)
    for rank in range(pp.RANKS):
        lo = rank * window.stripe_rows
        for slot, row, count, first in window.segments(rank):
            assert lo <= row and row + count <= lo + window.stripe_rows
            assert not covered[row : row + count].any()
            covered[row : row + count] = True
            np.testing.assert_array_equal(
                positions[row : row + count], np.arange(first, first + count)
            )
            assert (slots[row : row + count] == slot).all()
    np.testing.assert_array_equal(covered, positions >= 0)


def test_single_request_w_minus_4_fits_its_window():
    for w in pp.WINDOWS:
        chunk = pp.PromptChunk(0, 0, w - 4, 4 * w, 4 * w)
        (window,) = pp.step_windows([chunk])
        _check_window(window)
        assert window.size == w and window.offsets == (0,)


def test_packed_pieces_take_aligned_offsets():
    # 16 requests of W/16 - 4 rows (a full step under DSpark's draft slots).
    w = 2048
    chunks = [pp.PromptChunk(i, 0, w // 16 - 4, 1000, 1000) for i in range(16)]
    (window,) = pp.step_windows(chunks)
    _check_window(window)
    assert window.size == w
    assert window.offsets == tuple(range(0, w, w // 16))


def test_alignment_overflow_takes_the_next_window():
    # Two pieces of 17 + 2023 = 2040 = W - 4 k rows: aligned they need 2055.
    chunks = [pp.PromptChunk(0, 0, 17, 18, 18), pp.PromptChunk(1, 0, 2023, 9000, 9000)]
    (window,) = pp.step_windows(chunks)
    _check_window(window)
    assert window.size == 4096 and window.offsets == (0, 32)
    # Past the largest window the wave closes and opens a second one.
    chunks = [pp.PromptChunk(0, 0, 17, 18, 18), pp.PromptChunk(1, 0, 8167, 9000, 9000)]
    windows = pp.step_windows(chunks)
    assert [w.size for w in windows] == [512, 8192]
    for window in windows:
        _check_window(window)


def test_seventeen_requests_open_a_second_window():
    chunks = [pp.PromptChunk(i, 0, 60, 61, 61) for i in range(17)]
    windows = pp.step_windows(chunks)
    assert [len(w.pieces) for w in windows] == [16, 1]
    for window in windows:
        _check_window(window)
    # Every piece is final: 60 decoder rows each, padded to 64 in the block.
    assert windows[0].decoder_size == 1024
    assert windows[0].decoder_offsets == tuple(range(0, 1024, 64))


def test_waves_put_a_requests_next_piece_in_a_later_window():
    chunks = [
        pp.PromptChunk(0, 0, 9000, 10000, 10000),
        pp.PromptChunk(1, 0, 100, 101, 101),
    ]
    windows = pp.step_windows(chunks)
    seen = {}
    for k, window in enumerate(windows):
        _check_window(window)
        for piece in window.pieces:
            if piece.request in seen:
                assert seen[piece.request][0] < k
                assert seen[piece.request][1] == piece.start
            seen[piece.request] = (k, piece.end)
    # Wave 0 holds both first pieces (they do not fit one window), wave 1
    # the long request's second piece.
    assert [[(p.request, p.start) for p in w.pieces] for w in windows] == [
        [(0, 0)],
        [(1, 0)],
        [(0, 8192)],
    ]


def test_decoder_rows_close_the_window_past_the_deepest_bucket():
    # Resumed requests (outputs past the prompt): many decoder rows each.
    chunks = [pp.PromptChunk(i, 0, 1500, 100, 1600) for i in range(3)]
    windows = pp.step_windows(chunks)
    for window in windows:
        _check_window(window)
        assert window.decoder_size <= pp.DECODER_BUCKETS[-1]
    assert [len(w.pieces) for w in windows] == [1, 1, 1]


def test_replay_rows_mask_records_and_keep_swa_and_ring():
    hit = 4096
    chunk = pp.PromptChunk(0, hit - 128, hit + 512, 8192, 8192, replay_start=hit - 128)
    (piece,) = pp.plan_pieces(chunk, 8192)
    assert piece.replay_end == hit
    assert piece.replayed(hit - 128) and piece.replayed(hit - 1)
    assert not piece.replayed(hit)
    for ratio in (1, 2):
        rec = piece.record_positions(ratio)
        assert rec.min() >= hit and (rec % ratio == ratio - 1).all()
        expected = [p for p in range(hit, hit + 512) if p % ratio == ratio - 1]
        np.testing.assert_array_equal(rec, expected)
    # The SWA and ring rows of the piece's tail are committed as usual.
    assert piece.swa_first == hit + 512 - 127 and piece.ring_first == hit + 504
    table = pp.Window(
        size=1024, pieces=(piece,), offsets=(0,), decoder_size=0, decoder_offsets=(0,)
    ).descriptor()
    assert table[pp.FIELD["window_start"], 0] == hit - 128
    assert table[pp.FIELD["replay_end"], 0] == hit


# -- the commit's visible-row rule ---------------------------------------------


def _schedule(n, budget, hit=0, budget_rows=None):
    """One request's prompt-side chunks over steps under the N-1 rule: each
    step schedules up to ``budget - 4`` tokens (DSpark's draft slots)."""
    start = hit - 128 if hit else 0
    out = []
    while True:
        scheduled = min(budget - 4 if budget_rows is None else budget_rows, n - start)
        rows = pp.prompt_rows(start, scheduled, n)
        if rows:
            out.append(
                pp.PromptChunk(0, start, start + rows, n, n, hit - 128 if hit else 0)
            )
        start += scheduled
        if start >= n:
            return out


def _commits(chunks):
    """Run every chunk through the planner (one step each) and collect what
    each window commits: SWA rows per layer, draft rows, records, ring rows
    (position -> window index of the last writer)."""
    swa = {layer: {} for layer in range(40)}
    draft, records, rings = {}, {1: {}, 2: {}}, {}
    computed = []
    for k, chunk in enumerate(chunks):
        for window in pp.step_windows([chunk]):
            (piece,) = window.pieces
            computed.append(piece)
            table = window.descriptor()
            first = table[pp.FIELD["swa_first"], 0]
            dfirst = table[pp.FIELD["decoder_swa_first"], 0]
            # Only the last 127 positions of a piece are committed.
            assert dfirst >= first
            for layer in ENCODER:
                for p in range(first, piece.end):
                    swa[layer][p] = k
            if piece.decoder_length:
                for layer in DECODER:
                    for p in range(dfirst, piece.end):
                        swa[layer][p] = k
            for p in range(table[pp.FIELD["draft_first"], 0], piece.end):
                draft[p] = k
            for ratio in (1, 2):
                for p in piece.record_positions(ratio):
                    records[ratio][int(p)] = k
            for p in range(table[pp.FIELD["ring_first"], 0], piece.end):
                rings[p] = k
    return computed, swa, draft, records, rings


@pytest.mark.parametrize(
    "n, budget, hit",
    [
        (2048, 2048, 0),
        (8192, 2048, 0),
        (8192, 8192, 0),
        (5000, 512, 0),
        (130, 512, 0),
        (100, 512, 0),
        (2100, 2048, 0),  # the final step carries 48 rows
        (2049, 2048, 0),  # the final step carries the decode program's row only
        (8192, 2048, 4096),
        (131072, 8192, 65536),
        (700, 512, 512),
    ],
)
def test_every_row_a_later_reader_reads_is_committed(n, budget, hit):
    chunks = _schedule(n, budget, hit)
    computed, swa, draft, records, rings = _commits(chunks)
    start = hit - 128 if hit else 0
    # Every position before N - 1 is computed exactly once, in order.
    assert [p.start for p in computed] == sorted(p.start for p in computed)
    assert sum(p.length for p in computed) == n - 1 - start
    piece = computed[0]
    window_start, decoder_start = piece.replay_start, piece.decoder_start
    # Readers of the SWA pools: every later piece's rows, the decode
    # program's row N - 1, verify / decode rows after it.
    readers = [(p.start, p.end) for p in computed[1:]] + [(n - 1, n + 8)]
    for lo, hi in readers:
        for p in range(lo, hi):
            for layer in range(40):
                clip = window_start if layer < 20 else decoder_start
                if layer >= 20 and p < decoder_start:
                    continue  # this row skips the decoder layers
                for q in range(max(p - 127, clip), min(p, lo)):
                    assert q in swa[layer], (layer, p, q)
    # The first draft after the prompt reads its context [N - 128, N - 1).
    for q in range(max(n - 128, 0), n - 1):
        assert q in draft, q
    # Records of every non-replayed position before N - 1, once.
    for ratio in (1, 2):
        expect = [
            q
            for q in range(start, n - 1)
            if q % ratio == ratio - 1 and not (hit and hit - 128 <= q < hit)
        ]
        assert sorted(records[ratio]) == expect
    # Ring reads: the first row of each later piece and the decode row
    # N - 1, when odd, pair with the row before them.
    for p in [c.start for c in computed[1:]] + [n - 1]:
        if p % 2 == 1:
            assert p - 1 in rings


def test_pool_tables_follow_each_layers_unit_geometry():
    chunk = pp.PromptChunk(0, 1000, 1500, 1501, 1501)
    (window,) = pp.step_windows([chunk])
    table = np.arange(100, 200)  # block ids by logical block (256 tokens)
    swa_table = np.arange(500, 600)  # the SWA group's table (64-token pages)
    tables = [[swa_table, table, np.array([7, 8])]]
    layers = [pp.SwaLayer(group=0, stride=8, offset=k) for k in range(2)]
    out = pp.pool_tables(
        window,
        tables,
        layers,
        [pp.SwaLayer(group=0, stride=8, offset=5)],
        record_group=1,
        ring_group=2,
        block_columns=16,
        ring_base=lambda b: b * 128,
    )
    piece = window.pieces[0]
    read0 = (1000 - 127) // 64
    write0 = (1500 - 127) // 64
    for k in range(2):
        np.testing.assert_array_equal(
            out["swa_read"][k, 0], (swa_table[read0 : read0 + 3]) * 8 + k
        )
        np.testing.assert_array_equal(
            out["swa_write"][k, 0], (swa_table[write0 : write0 + 3]) * 8 + k
        )
    np.testing.assert_array_equal(
        out["draft_write"][0, 0], swa_table[write0 : write0 + 3] * 8 + 5
    )
    assert (out["swa_write"][:, 1:] == 0).all()
    np.testing.assert_array_equal(out["blocks"][0], table[:16])
    assert out["ring_base"][0] == 7 * 128
    # Every committed page is in the write table's three columns.
    for p in range(piece.swa_first, piece.end):
        assert 0 <= p // 64 - write0 < 3
    for p in range(max(piece.start - 127, 0), piece.start):
        assert 0 <= p // 64 - read0 < 3


@pytest.mark.parametrize("hit", [0, 1024])
def test_record_fields_follow_the_window_scratch_slot_map(hit):
    """``lo, hi, shift, pg, pn, pb`` per ratio (the window scratch slot map):
    ids emitted = the non-replayed complete groups; the record of emitting
    window row ``w`` sits at slot ``w // r == id - shift``."""
    rs = hit - 128 if hit else 0
    chunks = [
        pp.PromptChunk(0, rs or 77, (rs or 77) + 700, 5000, 5000, rs),
        pp.PromptChunk(1, 300, 301, 302, 302),
        pp.PromptChunk(2, 4093, 4300, 4301, 4301),
        pp.PromptChunk(3, 0, 255, 9000, 9000),
    ]
    (window,) = pp.step_windows(chunks)
    table = window.descriptor(ring_base=[8 * (i + 1) for i in range(4)])
    pages = {1: 0, 2: 0}
    for i, (piece, offset) in enumerate(zip(window.pieces, window.offsets)):
        assert table[pp.FIELD["ring_base"], i] == 8 * (i + 1)
        for r in pp.RATIOS:
            f = {k: table[pp.FIELD[f"{k}{r}"], i] for k in pp.FIELDS_PER_RATIO}
            positions = piece.record_positions(r)
            ids = positions // r
            np.testing.assert_array_equal(ids, np.arange(f["lo"], f["hi"]))
            rows = offset + positions - piece.start
            np.testing.assert_array_equal(rows // r, ids - f["shift"])
            per = 256 // r
            if ids.size:
                assert f["pg"] == ids[0] // per
                assert f["pn"] == ids[-1] // per - ids[0] // per + 1
            else:  # the indexer reads every visible page from the pool
                assert f["pn"] == 0
                assert f["pg"] * per >= piece.end // r
            assert f["pb"] == pages[r]
            pages[r] += f["pn"]
    for r in pp.RATIOS:
        assert pages[r] <= pp.key_pages(window.size)
    # Decoder rows name their piece.
    slots, rows = window.decoder_slots(), window.decoder_rows()
    np.testing.assert_array_equal(slots[rows >= 0], window.row_slots()[rows[rows >= 0]])
