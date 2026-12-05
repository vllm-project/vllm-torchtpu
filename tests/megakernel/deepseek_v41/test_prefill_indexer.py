# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill indexer over a packed window's stripes (8 ranks) vs a NumPy
reference: queries, scores over pool and window key pages, exact top-512.

Inputs make every sum exact (query rows of powers of two, keys with two
nonzero features), so the kernel's FP32 head sums equal the reference's bit
for bit and the selections must be equal, ties (many) to the lowest id."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.deepseek_v41 import prefill_plan as plan
from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_indexer as pi

from .helpers import interpret_params, rank_mesh, tpu_only
from .references import indexer as indexer_ref
from .references import prefill_indexer as prefill_indexer_ref

RANKS = 8
BLOCK_COLUMNS = 160
KEY_STRIDE = 72
POOL_BLOCKS = 512
# The pool as two banks (blocks 0-255, 256-511): a piece's pages read from both.
BANK_ROWS = (256 * KEY_STRIDE, 256 * KEY_STRIDE)
# Several score pieces: 16384 columns each (the rows of "long512" see up to
# 33,150 ids, so their top-512s merge over three pieces at ratio 1).
PIECE = 16384


# The phase runs layer ``(first + i) % layers`` of the stacked weights: the
# real weights sit at layer 1 of 2, reached as (3 + 0) % 2 in one iteration.
CTL = np.array([1, 3], np.int32)


def _stacked(w):
    w = jnp.asarray(w)
    return jnp.stack([jnp.zeros_like(w), w])


HIDDEN, Q_RANK = 256, 128
FP8 = jnp.float8_e4m3fn


def _window(size, specs):
    pieces, offsets = [], []
    for i, (offset, start, length, replay) in enumerate(specs):
        n = start + length + 400
        pieces.append(plan.Piece(i, start, start + length, n, n, replay))
        offsets.append(offset)
    return plan.Window(size, tuple(pieces), tuple(offsets), 0, tuple(0 for _ in pieces))


def _fields(values, scales):
    """FP8 values [n, 128] (as FP32) and FP32 scales [n] -> page fields [n, 33]."""
    q = np.asarray(jnp.asarray(values, jnp.float32).astype(FP8)).view(np.uint8)
    words = q.reshape(-1, 32, 4).astype(np.uint32)
    words = (
        words[..., 0]
        | (words[..., 1] << 8)
        | (words[..., 2] << 16)
        | (words[..., 3] << 24)
    )
    out = np.zeros((values.shape[0], 33), np.int32)
    out[:, :32] = words.view(np.int32)
    out[:, 32] = np.asarray(scales, np.float32).view(np.int32)
    return out


def _case(window, ratio, rng):
    desc = window.descriptor()
    page_ids, parts = 256 // ratio, 256 // ratio // 128
    n_blocks = POOL_BLOCKS
    key_pool = np.zeros((n_blocks * KEY_STRIDE, 128), np.int32)
    blocks = np.zeros((plan.SLOTS, BLOCK_COLUMNS), np.int32)
    key_pages = plan.key_pages(window.size)
    rows_per_page = -(-(34 * parts) // 8) * 8
    win_key = np.zeros((key_pages, rows_per_page, 128), np.int32)
    tables = []
    order = rng.permutation(np.arange(1, n_blocks))  # each piece its own blocks
    for k, piece in enumerate(window.pieces):
        blocks[k] = order[k * BLOCK_COLUMNS : (k + 1) * BLOCK_COLUMNS]
        ids = piece.end // ratio + 1
        values = np.zeros((ids, 128), np.float32)
        for i in range(ids):
            dims = rng.choice(128, 2, replace=False)
            values[i, dims] = rng.choice([-1.0, 1.0], 2) * 2.0 ** rng.integers(-3, 4, 2)
        scales = 2.0 ** rng.integers(-6, 0, ids).astype(np.float32)
        fields = _fields(values, scales)
        tables.append((values, scales))
        hi = desc[plan.FIELD[f"hi{ratio}"], k]
        pg, pn, pb = (desc[plan.FIELD[f"{n}{ratio}"], k] for n in ("pg", "pn", "pb"))
        for j in range(-(-ids // page_ids)):
            for h in range(parts):
                first = j * page_ids + h * 128
                lane_ids = first + np.arange(128)
                live = lane_ids < ids
                block_fields = np.zeros((128, 33), np.int32)
                block_fields[live] = fields[lane_ids[live]]
                if j < pg:
                    base = blocks[k, j] * KEY_STRIDE
                    for f in range(33):
                        key_pool[base + f * parts + h] = block_fields[:, f]
                elif j < pg + pn:
                    keep = lane_ids < hi
                    for f in range(33):
                        win_key[pb + j - pg, f * parts + h] = np.where(
                            keep, block_fields[:, f], 0
                        )
    # Query inputs that keep every product exact.
    rows = window.size
    qr = rng.choice([-448.0, -224.0, -112.0, 0.0, 112.0, 224.0], (rows, Q_RANK)).astype(
        np.float32
    )
    qr[:, 0] = 448.0
    wq = rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0], (Q_RANK, 4096)).astype(np.float32)
    # The column scales as lane rows (``dense.pack_scales``).
    wq_scale = (2.0 ** rng.integers(-8, -4, (32, 128))).astype(np.float32)
    x = rng.choice([-1.0, 0.0, 1.0, 2.0], (rows, HIDDEN)).astype(np.float32)
    wp = np.zeros((HIDDEN, 128), np.float32)
    wp[:, :32] = rng.choice([-0.25, 0.0, 0.125, 0.25], (HIDDEN, 32))
    positions = window.positions()
    angles = rng.uniform(0, 6.3, (rows, 32)).astype(np.float32)
    rope = np.concatenate((np.cos(angles), np.sin(angles)), 1).astype(np.float32)
    return dict(
        desc=desc,
        blocks=blocks,
        key_pool=key_pool,
        win_key=win_key,
        tables=tables,
        qr=qr,
        wq=wq,
        wq_scale=wq_scale,
        x=x,
        wp=wp,
        rope=rope,
        positions=positions,
    )


WINDOWS = {
    "mixed512": (512, [(0, 8191, 200, 0), (208, 3000, 150, 0), (368, 1408, 130, 1408)]),
    "short512": (512, [(0, 0, 300, 0), (304, 100, 200, 0)]),
    "long512": (512, [(0, 33000, 150, 0)]),
}


@pytest.mark.parametrize(
    ("case", "piece_records", "keys"),
    [
        ("mixed512", 0, 4096),
        ("short512", 0, 4096),
        ("long512", 0, 4096),
        ("long512", PIECE, 4096),
        ("mixed512", 0, 8192),
        ("long512", 0, 8192),
    ],
)
@pytest.mark.parametrize("ratio", [2, 1])
def test_selection_matches_reference(case, piece_records, keys, ratio):
    """Exact inputs (many equal scores: ties within and across pieces);
    ``piece_records``: rows scored and selected piece by piece, their
    top-512s merged; ``keys``: the key chunk and logit product width."""
    tpu_only("too slow in Pallas interpret mode")
    size, pieces = WINDOWS[case]
    window = _window(size, pieces)
    rng = np.random.default_rng(size + ratio)
    c = _case(window, ratio, rng)
    longest = max(int(p.end) // ratio for p in window.pieces)
    max_records = -(-longest // 16384) * 16384
    spec = pi.PrefillIndexerSpec(
        rows=size // RANKS,
        ratio=ratio,
        fields=plan.FIELDS,
        max_records=max_records,
        key_stride=KEY_STRIDE,
        bank_rows=BANK_ROWS,
        block_columns=BLOCK_COLUMNS,
        hidden=HIDDEN,
        q_rank=Q_RANK,
        group_block=4,
        piece_records=min(piece_records, max_records),
        chunk_keys=keys,
        sub_keys=keys,
    )
    assert spec.pieces > 1 or not piece_records or piece_records >= max_records
    call = pi.prefill_indexer_call(rank_mesh(), spec, interpret=interpret_params())
    sel, meta = call(
        jnp.asarray(CTL),
        jnp.asarray(c["desc"].reshape(-1)),
        jnp.asarray(c["blocks"].reshape(-1)),
        jnp.asarray(c["qr"], jnp.bfloat16),
        jnp.asarray(c["x"], jnp.bfloat16),
        jnp.asarray(c["rope"]),
        _stacked(jnp.asarray(c["wq"]).astype(FP8)),
        _stacked(c["wq_scale"]),
        _stacked(jnp.asarray(c["wp"], jnp.bfloat16)),
        jnp.asarray(c["key_pool"][: BANK_ROWS[0]]),
        jnp.asarray(c["key_pool"][BANK_ROWS[0] :]),
        jnp.asarray(np.tile(c["win_key"], (RANKS, 1, 1))),
    )
    sel, meta = np.asarray(sel), np.asarray(meta)
    q8, w = prefill_indexer_ref.reference_query(
        jnp.asarray(c["qr"], jnp.bfloat16),
        jnp.asarray(c["wq"]).astype(FP8),
        jnp.asarray(c["wq_scale"]),
        jnp.asarray(c["x"], jnp.bfloat16),
        jnp.asarray(c["wp"], jnp.bfloat16),
        jnp.asarray(c["rope"]),
    )
    q8, w = np.asarray(q8), np.asarray(w)
    slots = window.row_slots()
    desc = c["desc"]
    checked = 0
    for row in range(size):
        k = slots[row]
        if k < 0:
            assert meta[row, 0] == 0 and (sel[row] == -1).all(), f"padding row {row}"
            continue
        p = c["positions"][row]
        visible = (p + 1) // ratio
        values, scales = c["tables"][k]
        lo = desc[plan.FIELD[f"lo{ratio}"], k]
        if visible <= 512:
            want = np.full(512, -1, np.int32)
            want[:visible] = np.arange(visible)
        else:
            scores = np.asarray(
                prefill_indexer_ref.reference_scores(
                    q8[row : row + 1],
                    w[row : row + 1],
                    values[:visible],
                    scales[:visible],
                )
            )
            want = indexer_ref.reference_topk(scores, [visible], 512)[0]
        np.testing.assert_array_equal(sel[row], want, err_msg=f"row {row} position {p}")
        assert meta[row, 0] == min(visible, 512)
        assert meta[row, 1] == int(((want >= 0) & (want < lo)).sum())
        checked += visible > 512
    assert checked or case == "short512"


def _decoder_case(rng):
    """Two pieces ending in the window: decoder rows [N - 128, N - 2] of a long
    prompt (over 2048 blocks of 8 visible: real candidate filtering) and of a
    short one."""
    pieces = [
        plan.Piece(0, 19700, 20000, 20001, 20001),
        plan.Piece(1, 3000, 3100, 3101, 3101),
    ]
    (window,) = plan.pack_windows(pieces)
    return window


def _decoder_inputs(window, rng):
    c = _case(window, 1, rng)
    rows = window.decoder_size
    dpos = window.decoder_positions()
    angles = rng.uniform(0, 6.3, (rows, 32)).astype(np.float32)
    c.update(
        qr=c["qr"][:rows]
        if rows <= window.size
        else np.resize(c["qr"], (rows, Q_RANK)),
        x=c["x"][:rows] if rows <= window.size else np.resize(c["x"], (rows, HIDDEN)),
        rope=np.concatenate((np.cos(angles), np.sin(angles)), 1).astype(np.float32),
        dpos=dpos,
        dslots=window.decoder_slots(),
    )
    return c


def _decoder_call(window, c, kind, mask=None, piece_records=0):
    rows = window.decoder_size // RANKS
    longest = max(int(p.end) for p in window.pieces)
    spec = pi.PrefillIndexerSpec(
        rows=rows,
        ratio=1,
        fields=plan.FIELDS,
        max_records=-(-longest // 16384) * 16384,
        kind=kind,
        decoder=True,
        key_stride=KEY_STRIDE,
        bank_rows=BANK_ROWS,
        block_columns=BLOCK_COLUMNS,
        hidden=HIDDEN,
        q_rank=Q_RANK,
        group_block=2,
        gather=True,
        piece_records=piece_records,
    )
    call = pi.prefill_indexer_call(rank_mesh(), spec, interpret=interpret_params())
    args = [
        jnp.asarray(CTL),
        jnp.asarray(c["desc"].reshape(-1)),
        jnp.asarray(c["blocks"].reshape(-1)),
        jnp.asarray(c["qr"], jnp.bfloat16),
        jnp.asarray(c["x"], jnp.bfloat16),
        jnp.asarray(c["rope"]),
        _stacked(jnp.asarray(c["wq"]).astype(FP8)),
        _stacked(c["wq_scale"]),
        _stacked(jnp.asarray(c["wp"], jnp.bfloat16)),
        jnp.asarray(c["key_pool"][: BANK_ROWS[0]]),
        jnp.asarray(c["key_pool"][BANK_ROWS[0] :]),
        jnp.asarray(np.tile(c["win_key"], (RANKS, 1, 1))),
    ]
    if mask is not None:
        args.append(mask)
    return dict(zip(spec.out_shapes(), call(*args)))


@pytest.mark.parametrize("piece_records", [0, PIECE])
def test_layer20_publication_and_consumers(piece_records):
    """``piece_records``: two pieces for the long rows (the last partial),
    the block maxima merged and the mask built from the merged threshold."""
    tpu_only("too slow in Pallas interpret mode")
    rng = np.random.default_rng(20)
    window = _decoder_case(rng)
    c = _decoder_inputs(window, rng)
    published = _decoder_call(window, c, "publish", piece_records=piece_records)
    consumed = _decoder_call(
        window, c, "consume", mask=published["mask"], piece_records=piece_records
    )
    q8, w = prefill_indexer_ref.reference_query(
        jnp.asarray(c["qr"], jnp.bfloat16),
        jnp.asarray(c["wq"]).astype(FP8),
        jnp.asarray(c["wq_scale"]),
        jnp.asarray(c["x"], jnp.bfloat16),
        jnp.asarray(c["wp"], jnp.bfloat16),
        jnp.asarray(c["rope"]),
    )
    q8, w = np.asarray(q8), np.asarray(w)
    sel = np.asarray(published["sel"])
    cand = np.asarray(published["candidates"])
    csel = np.asarray(consumed["sel"])
    filtered = 0
    for row in range(window.decoder_size):
        k = c["dslots"][row]
        if k < 0:
            continue
        p = c["dpos"][row]
        visible = p + 1
        values, scales = c["tables"][k]
        scores = np.asarray(
            prefill_indexer_ref.reference_scores(
                q8[row : row + 1], w[row : row + 1], values[:visible], scales[:visible]
            )
        )
        if visible <= 512:
            want = np.full(512, -1, np.int32)
            want[:visible] = np.arange(visible)
            np.testing.assert_array_equal(sel[row], want)
            np.testing.assert_array_equal(csel[row], want)
            continue
        np.testing.assert_array_equal(
            sel[row],
            indexer_ref.reference_topk(scores, [visible], 512)[0],
            err_msg=f"layer 20 ids, row {row}",
        )
        blocks = indexer_ref.reference_blocks(scores, [visible])[0]
        np.testing.assert_array_equal(
            cand[row], blocks, err_msg=f"candidates, row {row}"
        )
        member = np.zeros(visible, bool)
        for b in blocks[blocks >= 0]:
            member[b * 8 : b * 8 + 8] = True
        member = member[:visible]
        masked = np.where(member[None], scores, -np.inf)
        np.testing.assert_array_equal(
            csel[row],
            indexer_ref.reference_topk(masked, [visible], 512)[0],
            err_msg=f"consumer ids, row {row}",
        )
        filtered += int((~member).any())
    assert filtered, "no row exercised the candidate filter"
    # Every rank holds all rows' selections (the decoder's attention core).
    for out in (published, consumed):
        every = np.asarray(out["sel_all"]).reshape(RANKS, window.decoder_size, 512)
        mine = np.asarray(out["sel"])
        for rank in range(RANKS):
            np.testing.assert_array_equal(
                every[rank], mine, err_msg=f"sel_all rank {rank}"
            )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("kind", "rows", "ratio"),
    [
        ("dense", 2048, 2),
        ("dense", 8192, 2),
        ("publish", 128, 1),
        ("publish", 1024, 1),
        ("consume", 128, 1),
        ("consume", 1024, 1),
    ],
)
@pytest.mark.parametrize("records", [524288, 1048576])
def test_every_kind_fits_vmem_at_long_context(kind, rows, ratio, records):
    """Long contexts (a 1M-token prompt: 524,288 records per row at ratio 2,
    1,048,576 at ratio 1): every kind's scratch fits the VMEM budget, in
    pieces where the whole row does not (the spec raises at build when it
    does not fit), for windows / decoder blocks of ``rows`` rows."""
    spec = pi.PrefillIndexerSpec(
        rows=rows // RANKS,
        ratio=ratio,
        fields=plan.FIELDS,
        max_records=records,
        kind=kind,
        decoder=kind != "dense",
    )
    assert spec.vmem_bytes() <= pi.VMEM_FIT
    assert records % spec.piece_records == 0


@pytest.mark.cpu_test
@pytest.mark.parametrize("window", [1024, 2048])
def test_the_engines_encoder_indexer_fits_vmem(window):
    """The prefill stack's encoder indexer (8192-key chunks) at a 1M-token
    max_model_len (524,288 records a row at ratio 2): one piece."""
    from vllm_torchtpu.megakernel.deepseek_v41 import prefill_stack as ps

    keys = ps.ENCODER_INDEX_KEYS
    spec = pi.PrefillIndexerSpec(
        rows=window // RANKS,
        ratio=2,
        fields=plan.FIELDS,
        max_records=524288,
        chunk_keys=keys,
        sub_keys=keys,
    )
    assert spec.vmem_bytes() <= pi.VMEM_FIT
    assert spec.pieces == 1
