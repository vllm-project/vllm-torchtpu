# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of the prefill program's call path: a step's requests become
windows in run order, each window's tables (tokens, pool tables, the decoder
rows' hand-off) and the encoder -> decoder -> commit sequence, with stand-in
ops."""

import numpy as np
import pytest

from vllm_torchtpu.megakernel.deepseek_v41 import prefill_plan as pp
from vllm_torchtpu.megakernel.deepseek_v41 import prefill_program as prog
from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_moe as pm
from vllm_torchtpu.megakernel.program import RequestInput

pytestmark = pytest.mark.cpu_test

RANKS = 8
GROUPS = 45  # 43 SWA layers (40 target + 3 draft), the compressed group, the rings


def _binding():
    # One SWA group per 8 layers (unit = block * 8 + layer % 8), as vLLM's pool.
    swa = tuple(pp.SwaLayer(layer - layer % 8, 8, layer % 8) for layer in range(40))
    draft = tuple(pp.SwaLayer(40, 8, d) for d in range(3))
    return prog.Binding(
        swa=swa,
        draft=draft,
        record_group=43,
        ring_group=44,
        record_columns=64,
        ring_base=lambda block: block * 128,
    )


def _request(req_id, computed, scheduled, num_tokens, rng, first_block):
    tokens = rng.integers(0, 1000, num_tokens + 8).astype(np.int32)
    tables = []
    for g in range(GROUPS):
        tables.append(np.arange(4096, dtype=np.int64) + first_block + 4096 * g)
    return RequestInput(
        req_id=req_id,
        computed=computed,
        scheduled=scheduled,
        token_ids=tokens,
        num_tokens=num_tokens,
        num_prompt_tokens=num_tokens,
        block_tables=tuple(tables),
    )


class FakeOps:
    """Records the calls; outputs carry the window size so the order shows."""

    def __init__(self, log, size, decoder):
        self.log, self.size, self.decoder_size = log, size, decoder

    def encoder(self, weights, tables, pool):
        self.log.append(
            ("encoder", self.size, int(np.diff(tables["valid"].reshape(-1, 2)).sum()))
        )
        return {"size": self.size, "ids": tables["ids"]}

    def decoder(self, enc, weights, tables, pool):
        assert enc["size"] == self.size
        self.log.append(
            (
                "decoder",
                self.size,
                int(np.diff(tables["dec_valid"].reshape(-1, 2)).sum()),
            )
        )
        return {"size": self.size}

    def commit(self, tables, pools, enc, dec=None):
        self.log.append(("commit", self.size, dec is not None))
        return [p + 1 for p in pools]


def _program(log, windows=(2048, 8192)):
    rope = np.arange(70000 * 64, dtype=np.float32).reshape(70000, 64)
    ops = {}

    def ops_for(size, decoder):
        return ops.setdefault((size, decoder), FakeOps(log, size, decoder))

    return prog.PrefillProgram(
        binding=_binding(),
        ranks=RANKS,
        rope_swa=rope,
        rope_compressed=-rope,
        ops_for=ops_for,
        place=lambda host: host,
        engram_rows=lambda window, requests: np.zeros(1),
        windows=windows,
    )


def _live(spans, rows):
    """The rows the MoE routes of a window's span table."""
    return np.asarray(pm.in_spans(np.arange(rows), spans))


def test_every_row_of_a_packed_window_routes():
    """Short prompts packed at aligned rows: padding between the pieces, so
    the live rows are not a prefix of the window."""
    rng = np.random.default_rng(5)
    lengths = [13, 10, 13, 9, 16, 18, 9, 250, 1, 128, 333]
    requests = [
        _request(str(i), 0, n, n + 1, rng, i + 1) for i, n in enumerate(lengths)
    ]
    (window,) = _program([]).plan(requests)
    rope = np.zeros((70000, 64), np.float32)
    t = prog.window_tables(
        window,
        requests,
        _binding(),
        ranks=RANKS,
        rope_swa=rope,
        rope_compressed=rope,
    )
    assert len(window.pieces) == len(lengths)
    live = window.positions() >= 0
    assert not live[: live.sum()].all()
    assert np.array_equal(_live(t["valid"], window.size), live)
    dec = window.decoder_rows() >= 0
    assert dec.any() and not dec[: dec.sum()].all()
    assert np.array_equal(_live(t["dec_valid"], window.decoder_size), dec)


def test_window_tables_rows_and_handoff():
    rng = np.random.default_rng(0)
    requests = [
        _request("a", 0, 1500, 1501, rng, 1),  # final: 1500 rows, decoder [1373, 1499]
        _request("b", 4000, 300, 5000, rng, 2),  # middle: no decoder rows
    ]
    (window,) = _program([]).plan(requests)
    rope = np.arange(70000 * 64, dtype=np.float32).reshape(70000, 64)
    t = prog.window_tables(
        window,
        requests,
        _binding(),
        ranks=RANKS,
        rope_swa=rope,
        rope_compressed=-rope,
    )
    positions = window.positions()
    # RoPE rows at each row's position; a ratio-2 record's at its group start.
    at = np.maximum(positions, 0)
    assert np.array_equal(t["rope_swa"], rope[at])
    assert np.array_equal(t["rope_comp"], -rope[at])
    assert np.array_equal(t["rope_comp2"], -rope[np.maximum(positions // 2 * 2, 0)])
    # The decoder rows' RoPE: every rank's copy, and placed by rank.
    dec = np.maximum(t["dec_positions"], 0)
    assert np.array_equal(t["dec_rope"], -rope[dec])
    assert np.array_equal(t["dec_rope_own"], t["dec_rope"])
    for piece, offset in zip(window.pieces, window.offsets):
        tokens = requests[piece.request].token_ids
        rows = slice(offset, offset + piece.length)
        assert np.array_equal(t["ids"][rows], tokens[piece.start : piece.end])
        assert np.array_equal(positions[rows], np.arange(piece.start, piece.end))
    assert (t["ids"][positions < 0] == -1).all()
    assert np.array_equal(_live(t["valid"], window.size), positions >= 0)
    # Every decoder row comes from exactly the window row the plan maps it to.
    send, source = t["send"], t["source"]
    s_rows, d_rows = window.size // RANKS, window.decoder_size // RANKS
    for b, w in enumerate(window.decoder_rows()):
        dst, j = divmod(b, d_rows)
        if w < 0:
            assert source[dst, j] == -1
            continue
        src = source[dst, j]
        assert src == w // s_rows and send[src, dst, j] == w % s_rows
    live = _live(t["dec_valid"], window.decoder_size)
    assert np.array_equal(live, window.decoder_rows() >= 0)
    assert live.sum() == 127  # [N - 128, N - 2] of the final prompt
    # Each piece's SWA rows are handed out by exactly one rank.
    assert (t["ends"].sum(0)[: len(window.pieces)] == 1).all()
    assert t["swa_write"].size == 40 * pp.SLOTS * pp.SWA_COLUMNS


def test_runs_windows_in_order_with_commits():
    rng = np.random.default_rng(1)
    log = []
    program = _program(log)
    # A 10K prompt: an 8K-window piece, then its final piece in a later window.
    requests = [_request("long", 0, 10000, 10001, rng, 1)]
    pools, runs = program.run(requests, weights={}, pool={}, pools=[np.zeros(1)])
    sizes = [r.window.size for r in runs]
    assert len(runs) == 2 and sizes[0] == 8192
    assert [e[0] for e in log] == ["encoder", "commit", "encoder", "decoder", "commit"]
    assert pools[0][0] == 2  # both commits ran, in order
    assert runs[0].decoder is None and runs[1].decoder is not None


@pytest.mark.parametrize("prompts", [1, 4, 16])
def test_packed_final_prompts_share_a_window(prompts):
    rng = np.random.default_rng(2)
    log = []
    rows = 2048 // prompts - 32
    requests = [
        _request(f"r{i}", 0, rows + 1, rows + 1, rng, 100 * i + 1)
        for i in range(prompts)
    ]
    _, runs = _program(log).run(requests, weights={}, pool={}, pools=[np.zeros(1)])
    assert len(runs) == 1 and runs[0].window.size == 2048
    decoder_rows = sum(min(rows, 127) for _ in range(prompts))
    assert ("decoder", 2048, decoder_rows) in log


def test_decoder_rows_of_an_earlier_chunk_come_from_the_pool():
    """A final chunk shorter than the decoder clip (the prompt's last 128 rows
    span two chunks) reads the earlier chunk's decoder rows from the pool
    pages of its window slot, and its commit block is that slot's."""
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_swa as ps

    rng = np.random.default_rng(1)
    requests = [
        _request("b", 4000, 300, 5000, rng, 2),  # middle first: no decoder rows
        _request("a", 1460, 40, 1501, rng, 1),  # final 40 rows; clip at 1373
    ]
    (window,) = _program([]).plan(requests)
    slot = next(i for i, p in enumerate(window.pieces) if p.request == 1)
    assert slot > 0  # a window slot past the one decoder piece's index
    rope = np.arange(70000 * 64, dtype=np.float32).reshape(70000, 64)
    t = prog.window_tables(
        window,
        requests,
        _binding(),
        ranks=RANKS,
        rope_swa=rope,
        rope_compressed=-rope,
    )
    rows = window.decoder_size
    meta = t["dec_meta"]
    seg0 = rows + ps.HALO
    segs = meta[seg0 : seg0 + ps.SEGMENTS * ps.SEG_FIELDS].reshape(-1, ps.SEG_FIELDS)
    pooled = segs[segs[:, 1] > segs[:, 0]]
    assert pooled.shape[0] == 1
    lo, hi, first, seg_slot = pooled[0, :4]
    assert (lo, hi, seg_slot) == (1373, 1460, slot)
    assert first == ps.swa_read_page(1460) * ps.SWA_PAGE
    # The pool pages it reads are the planner's history pages of that slot.
    assert (t["swa_read"][20:40, slot] > 0).all()
    out0 = seg0 + ps.SEGMENTS * ps.SEG_FIELDS
    outs = meta[out0 : out0 + ps.PIECES * ps.OUT_FIELDS].reshape(-1, ps.OUT_FIELDS)
    assert outs[0, 0] == slot and (outs[1:, 0] == -1).all()
    assert tuple(outs[0, 2:]) == (1460, 1500)  # the commit's rows of this chunk


def test_window_tables_without_draft_layers():
    """A program without DSpark draft layers: the same target tables, and the
    commit's draft table one layer of zeros (no draft rows written)."""
    import dataclasses

    rng = np.random.default_rng(1)
    requests = [_request("a", 0, 1500, 1501, rng, 1)]
    (window,) = _program([]).plan(requests)
    rope = np.zeros((2048, 64), np.float32)
    kw = dict(ranks=RANKS, rope_swa=rope, rope_compressed=rope)
    with_draft = prog.window_tables(window, requests, _binding(), **kw)
    plain = prog.window_tables(
        window, requests, dataclasses.replace(_binding(), draft=()), **kw
    )
    assert with_draft.keys() == plain.keys()
    for name in with_draft:
        if name != "draft_write":
            np.testing.assert_array_equal(plain[name], with_draft[name], err_msg=name)
    assert plain["draft_write"].shape == (pp.SLOTS * pp.SWA_COLUMNS,)
    assert not plain["draft_write"].any()


def test_prefill_spec_without_draft_layers():
    from vllm_torchtpu.megakernel.deepseek_v41 import prefill_stack as ps
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import stack

    pool = stack.BoundPool(
        (1 << 20,), 1024, (256, 384, 512, 0), (712, 752, 792, 640), (0, 64, 128)
    )
    dspark = ps.PrefillSpec(window=2048, pool=pool, decoder=256)
    plain = ps.PrefillSpec(window=2048, pool=pool, decoder=256, draft=False)
    assert dspark.commit().draft_layers == 3 and "context" in ps.placements(dspark)
    assert plain.commit().draft_layers == 0 and "context" not in ps.placements(plain)
    assert "draft_swa" not in plain.commit().handoff_shapes()
