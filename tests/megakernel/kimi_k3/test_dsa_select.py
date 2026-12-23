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
"""Kimi-K3.1's decode select (dsa_select) on interpreted ranks."""

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_test


def _rank_inputs(rows, page, group, positions, data, seed):
    """Global scores per row (normal, rounded ties, or exact ties at the
    threshold: on even rows across the quota, on odd rows filling it, the new
    token among them) and each member's local scores in the scorer's layout."""
    from tools.megakernel import dsa_reference as ref
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_decode

    rng = np.random.default_rng(seed)
    held = max(
        int(dsa_decode.local_pages(p + 1, o, page, group))
        for p in positions
        for o in range(group)
    )
    tokens = held * page
    local = [np.full((rows, tokens), np.nan, np.float32) for _ in range(group)]
    for r, position in enumerate(positions):
        values = rng.standard_normal(position + 1).astype(np.float32)
        if data == "ties":
            values = np.round(values * 2).astype(np.float32)
        if data == "exact" and position + 1 > 2048:
            order = np.argsort(-values, kind="stable")
            order = order[order != position]
            # With the new token: across the quota, or exactly filling it.
            ties = 20 if r % 2 == 0 else 7
            values[order[2040 : 2040 + ties]] = values[order[2040]]
            values[position] = values[order[2040]]
        for o in range(group):
            length = int(dsa_decode.local_length(position, o, page, group))
            local[o][r, :length] = values[
                ref.global_token(np.arange(length), o, page, group)
            ]
    return local, tokens


def _place(by_row, rows, tokens, fill=np.nan):
    """[rows, T] -> the scorer's [planes, V, 128] (dsa_decode.scores_by_row's
    inverse), ``fill`` padding."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_decode

    planes, vrows, _ = dsa_decode.score_shape(tokens, rows)
    parts = dsa_decode.virtual_rows(rows)[1]
    out = np.full((planes, vrows, 128), fill, by_row.dtype)
    padded = np.full((rows, parts * planes * 128), fill, by_row.dtype)
    padded[:, :tokens] = by_row
    out[:, : rows * parts] = (
        padded.reshape(rows, parts, planes, 128)
        .transpose(2, 0, 1, 3)
        .reshape(planes, -1, 128)
    )
    return out


SELECT_POINTS = [
    # rows, page tokens, positions (cycled), scores
    (1, 256, [9000], "normal"),
    (2, 512, [12000, 1500], "ties"),
    (4, 256, [5000, 2047, 2048, 9999], "exact"),
    (8, 512, [12287, 100, 4000, 2049, 7000, 12000, 3000, 2048], "normal"),
    (16, 256, [6000, 2000, 9000, 4097], "ties"),
    (1, 256, [20000], "ties"),  # the tie round over eight parts
    (32, 512, [9000, 3000, 30000, 2100], "ties"),
    (4, 256, [100, 2047, 0, 1500], "normal"),  # no row scores
]
# Eight rows (dsa_select_pack16): normal, rounded and threshold ties.
PACK16_POINTS = [
    (8, 512, [12287, 100, 4000, 2049, 7000, 12000, 3000, 2048], "normal"),
    (8, 256, [6000, 2000, 9000, 4097, 5000, 2047, 2048, 9999], "ties"),
    (8, 256, [5000, 2047, 2048, 9999, 6000, 2000, 9000, 4097], "exact"),
]


def _threshold_keys(local, positions):
    """Each row's threshold key: the select's int32 key of its INDEX_TOPK-th highest
    score over every member's local scores (0 for a row of at most that many tokens)."""
    keys = np.zeros(len(positions), np.int64)
    for r, position in enumerate(positions):
        values = np.concatenate([part[r][~np.isnan(part[r])] for part in local])
        if position + 1 > 2048:
            raw = values.astype(np.float32).view(np.int32)
            keys[r] = int(np.sort(raw ^ ((raw >> 31) & 0x7FFFFFFF))[::-1][2047])
    return keys


def _select_on_ranks(
    group,
    points,
    races=False,
    owners=None,
    form=None,
    stops=None,
    words=False,
    seeds=None,
    passes=1,
    bounds_table=False,
):
    """select_rows on ``group`` interpreted ranks (a shard_map over the host
    devices; rank ``d`` the page owner ``owners[d]``, default ``d``; ``form``
    the select form, default ``SELECT_FORMS[rows]``): every rank's mask and
    new-token flags against dsa_reference.decode_selection; a row of at most k
    tokens (its fold is dense) keeps an empty mask. ``stops`` (a list): each
    point's rank-0 stop flag is appended. With ``words`` (rows of one virtual
    row) the select marks bit words, checked with their summary and counts.
    ``seeds`` (a seeded form): the rows' seed keys from their threshold keys
    (:func:`_threshold_keys`); a row then leaves a key at or at most a window
    block below its threshold's, and a short row its seed. ``passes``: the rows
    selected in that many passes (dsa_select.select_rows). ``bounds_table``: the
    bounds from a table the call builds (dsa_select.bounds_table)."""
    import jax
    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from tools.megakernel import dsa_reference as ref
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select

    mesh = Mesh(np.array(jax.devices("cpu")[:group]), ("tp",))
    owners = list(range(group)) if owners is None else list(owners)
    failed = []
    for rows, page, cycle, data in points:
        positions = [cycle[i % len(cycle)] for i in range(rows)]
        local, tokens = _rank_inputs(
            rows, page, group, positions, data, seed=rows + page
        )
        want, want_new = ref.decode_selection(
            local, positions, page_tokens=page, group=group
        )
        short = np.asarray(positions) + 1 <= 2048
        # Every rank's copy of the new token's score.
        new_scores = np.zeros(rows, np.float32)
        for r, position in enumerate(positions):
            owner = position // page % group
            length = int(np.sum(~np.isnan(local[owner][r])))
            new_scores[r] = local[owner][r, length - 1]
        scores = np.stack([_place(local[o], rows, tokens) for o in owners])
        taus = _threshold_keys(local, positions)
        row_seeds = None
        if seeds is not None:
            row_seeds = np.zeros(128, np.int64)
            row_seeds[:rows] = seeds(taus)
            row_seeds = (row_seeds + 2**31) % 2**32 - 2**31
        interpret = pltpu.InterpretParams(
            dma_execution_mode="eager" if races else "on_wait",
            detect_races=races,
            uninitialized_memory="nan",
        )

        def body(s, p, n, seed, rows=rows, page=page, interpret=interpret):
            return dsa_select.select_rows(
                s[0],
                p[0],
                n[0],
                page_tokens=page,
                group=group,
                form=form or dsa_select.SELECT_FORMS[rows],
                owners=owners,
                words=words,
                interpret=interpret,
                stats=True,
                passes=passes,
                bounds_table=bounds_table,
                **({"seeds": seed[0]} if seed is not None else {}),
            )

        operands = (
            jnp.asarray(scores),
            jnp.asarray(np.tile(np.asarray(positions, np.int32), (group, 1))),
            jnp.asarray(np.tile(new_scores, (group, 1))),
        )
        seeded = row_seeds is not None
        if seeded:
            operands += (jnp.asarray(np.tile(row_seeds.astype(np.int32), (group, 1))),)
        call = jax.shard_map(
            (lambda s, p, n, seed: body(s, p, n, seed=seed))
            if seeded
            else (lambda s, p, n: body(s, p, n, seed=None)),
            mesh=mesh,
            in_specs=(P("tp"),) * len(operands),
            out_specs=((P("tp"),) * 3 if words else P("tp"), P("tp"), P("tp"))
            + ((P("tp"),) if seeded else ()),
            check_vma=False,
        )
        selection, flags, stopped, *left = call(*operands)
        if seeded:
            left = np.asarray(left[0]).reshape(group, 128)[:, :rows].astype(np.int64)
            late = ~(np.asarray(positions) + 1 <= 2048)
            below = taus[None, :] - left
            if not (
                (left == left[0]).all()
                and np.array_equal(left[0][~late], row_seeds[:rows][~late])
                and ((below[:, late] >= 0) & (below[:, late] < 2**22)).all()
            ):
                failed.append((rows, page, data, "seeds", left[0], taus))
        if words:
            bits, summary, counts = (np.asarray(x) for x in selection)
            bits = bits.reshape(group, -1, *bits.shape[1:])
            summary = summary.reshape(group, -1, *summary.shape[1:])
            counts = counts.reshape(group, -1, counts.shape[-1])
        else:
            mask_words = np.asarray(selection)
            mask_words = mask_words.reshape(group, -1, *mask_words.shape[1:])
        if races:
            assert not interpret_pallas_call.races.races_found, (rows, page, data)
        flags = np.asarray(flags).reshape(group, rows)
        stopped = np.asarray(stopped).reshape(group)
        assert (stopped == stopped[0]).all(), (rows, page, data, stopped)
        if stops is not None:
            stops.append(int(stopped[0]))
        for d, o in enumerate(owners):
            expect = want[o] & ~short[:, None]
            if words:
                got = dsa_select.unpack_words(bits[d], rows, tokens)
                word_rows = bits[d].transpose(1, 0, 2).reshape(bits.shape[2], -1)[:rows]
                nonzero = (word_rows != 0)[:, : 32 * 128]
                marked = (
                    summary[d][0, :rows].view(np.uint32)[:, :, None]
                    >> np.arange(32, dtype=np.uint32)
                ) & 1
                marked = marked.reshape(rows, -1)[:, : nonzero.shape[1]] != 0
                sparse = ~short
                if not (
                    np.array_equal(counts[d][:rows, 0][sparse], got.sum(axis=1)[sparse])
                    and np.array_equal(marked[sparse], nonzero[sparse])
                ):
                    failed.append((rows, page, data, d, "summary or count"))
            else:
                got = dsa_select.unpack_mask(mask_words[d], rows, tokens)
            if not (
                np.array_equal(got, expect) and np.array_equal(flags[d] != 0, want_new)
            ):
                failed.append((rows, page, data, d))
    assert not failed, failed


@pytest.mark.parametrize("races", [False, True])
def test_select_on_8_interpreted_ranks_is_the_reference(races):
    _select_on_ranks(8, SELECT_POINTS, races=races)


@pytest.mark.parametrize("stop", ["off", "any"])
def test_dcp16_forms_on_8_interpreted_ranks_are_the_reference(stop):
    """The 4-bit forms of 16-rank DCP groups at four and eight rows."""
    import dataclasses

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select

    for rows, form in dsa_select.DCP16_FORMS.items():
        points = [point for point in SELECT_POINTS + STOP_POINTS if point[0] == rows]
        _select_on_ranks(8, points, form=dataclasses.replace(form, stop=stop))


def test_dcp16_groups_take_their_forms(monkeypatch):
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select, mla_dcp

    monkeypatch.setattr(mla_dcp, "GROUP", 16)
    for rows in (4, 8):
        assert dsa_select.select_form(rows, 4096) == dsa_select.DCP16_FORMS[rows]
    assert dsa_select.select_form(16, 4096) == dsa_select.SELECT_FORMS[16]
    monkeypatch.setattr(mla_dcp, "GROUP", 32)
    assert dsa_select.select_form(4, 4096) == dsa_select.SELECT_FORMS[4]


def test_dcp16_verifies_take_the_window_form(monkeypatch):
    """Attention DP2's 4- and 8-row verifies of 16 group rows and more take the
    window form with 6-bit digits after it, as plain decode does: one pass, or
    halves stopping after an even number of rounds."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select, mla_dcp

    monkeypatch.setattr(mla_dcp, "GROUP", 16)
    monkeypatch.setattr(dsa_select, "STOP", True)
    monkeypatch.setattr(dsa_select, "PACKED_UNROLL", 4)
    for rows, passes, stop in ((16, 1, "any"), (32, 1, "any"), (32, 2, "even")):
        form = dsa_select.select_form(rows, 2**16, passes, 4)
        assert (form.window, form.bits, form.stop) == (True, 6, stop)
        assert form == dsa_select.select_form(rows, 2**16, passes, 1)
        assert form == dsa_select.select_form(rows, 2**16, passes, 8)
    # 16-bit counts while every member's count stays below 2^16.
    monkeypatch.setattr(dsa_select, "PACK16", True)
    assert dsa_select.select_form(32, 2**16 - 512, 1, 4).wire == "pack16"
    assert dsa_select.select_form(32, 2**16, 1, 4).wire == "int32"


def test_dcp16_b64x4_verify_passes_carry_the_parity(monkeypatch):
    """Attention DP2's B64x4 verify (dsa_select_carry_parity_shapes) selects its 128
    group rows in carried, seeded passes stopping after any round: two of 64 rows,
    or four of 32 at wide tables. Plain B256's two passes keep the even stop. Within
    dsa_select_capped_tokens' width the verify's 128 rows go in one seeded pass."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_decode, dsa_select, mla_dcp

    monkeypatch.setattr(mla_dcp, "GROUP", 16)
    monkeypatch.setattr(dsa_select, "STOP", True)
    monkeypatch.setattr(dsa_select, "PACKED_UNROLL", 4)
    config = dsa_select._config().replace(
        attention_dp=2, dcp_group=16, dsa_select_window_gather=30
    )
    monkeypatch.setattr(dsa_select, "_config", lambda: config)
    monkeypatch.setattr(dsa_decode, "_config", lambda: config)
    for rows, passes in ((64, 2), (32, 4)):
        form = dsa_select.select_form(rows, 9216, passes, 4, seeded=True)
        assert (form.carry, form.stop, form.seeded) == (True, "any", True)
    form = dsa_select.select_form(64, 9216, 2, 1, seeded=True)
    assert (form.carry, form.stop, form.seeded) == (False, "even", False)
    assert dsa_decode.select_rows(128, 9216, 4) == 128
    # Plain B128: one pass within its capped width (11264 tokens), halves above.
    assert dsa_decode.select_rows(128, 9216, 1) == 128
    assert dsa_decode.select_rows(128, 12288, 1) == 64
    form = dsa_select.select_form(128, 9216, 1, 4, seeded=True)
    assert (form.carry, form.stop, form.seeded) == (False, "any", True)


def test_dcp16_b48x4_and_b64x4_verifies_select_in_tile_parts(monkeypatch):
    """Attention DP2's B48x4 and B64x4 verifies (dsa_select_tile_parts_shapes)
    send the first round and the gathered keys of their one seeded pass in runs of
    packet tiles; their carried passes and plain B96 do not."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select, mla_dcp

    monkeypatch.setattr(mla_dcp, "GROUP", 16)
    monkeypatch.setattr(dsa_select, "STOP", True)
    monkeypatch.setattr(dsa_select, "PACK16", True)
    monkeypatch.setattr(dsa_select, "PACKED_UNROLL", 4)
    config = dsa_select._config().replace(
        attention_dp=2, dcp_group=16, dsa_select_window_gather=30, dsa_select_seeds=True
    )
    monkeypatch.setattr(dsa_select, "_config", lambda: config)
    for rows in (96, 128):
        form = dsa_select.select_form(rows, 9216, 1, 4, seeded=True)
        assert (form.tile_parts, form.seeded, form.wire) == (True, True, "pack16")
    assert not dsa_select.select_form(64, 9216, 1, 4, seeded=True).tile_parts  # B32x4
    assert not dsa_select.select_form(64, 9216, 2, 4, seeded=True).tile_parts
    assert not dsa_select.select_form(96, 9216, 1, 1, seeded=True).tile_parts


def test_dcp16_b48x4_and_b64x4_verifies_take_one_gathered_prefix_dot(monkeypatch):
    """Attention DP2's B48x4 and B64x4 verifies (dsa_select_gather_prefix_shapes) take
    their gathered keys' lane prefixes in one dot a trip; B32x4 does not."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select, mla_dcp

    monkeypatch.setattr(mla_dcp, "GROUP", 16)
    monkeypatch.setattr(dsa_select, "STOP", True)
    monkeypatch.setattr(dsa_select, "PACK16", True)
    monkeypatch.setattr(dsa_select, "PACKED_UNROLL", 4)
    config = dsa_select._config().replace(
        attention_dp=2, dcp_group=16, dsa_select_window_gather=30, dsa_select_seeds=True
    )
    monkeypatch.setattr(dsa_select, "_config", lambda: config)
    for rows, prefix in ((64, False), (96, True), (128, True)):
        assert (
            dsa_select.select_form(rows, 9216, 1, 4, seeded=True).gather_prefix
            == prefix
        )


def test_dcp16_eight_row_verifies_take_the_listed_window_form(monkeypatch):
    """Attention DP2's B4x4 and B2x8 verifies (8 group rows, dsa_select_window_shapes)
    take the window form with 6-bit digits and seeds; other 8-row calls keep theirs."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select, mla_dcp

    monkeypatch.setattr(mla_dcp, "GROUP", 16)
    monkeypatch.setattr(dsa_select, "STOP", True)
    monkeypatch.setattr(dsa_select, "PACKED_UNROLL", 4)
    dp2 = dsa_select._config().replace(
        attention_dp=2, dcp_group=16, dsa_select_window_gather=30
    )
    monkeypatch.setattr(dsa_select, "_config", lambda: dp2)
    for sequence_rows in (4, 8):
        form = dsa_select.select_form(8, 2**16, 1, sequence_rows, seeded=True)
        assert (form.window, form.bits, form.seeded) == (True, 6, True)
        assert form.mark_bound
    assert not dsa_select.select_form(8, 2**16, 1, 1).window
    dp1 = dp2.replace(attention_dp=1, dcp_group=32)
    monkeypatch.setattr(dsa_select, "_config", lambda: dp1)
    assert not dsa_select.select_form(8, 2**16, 1, 4).window


def test_dcp16_verifies_gather_far_first(monkeypatch):
    """Attention DP2's verifies (GATHER_FAR_FIRST_SHAPES) send the gathered keys to the
    farthest peers first; plain decode, the B48x4/B64x4 verifies and DCP32 keep the
    nearest-first order."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select, mla_dcp

    monkeypatch.setattr(mla_dcp, "GROUP", 16)
    monkeypatch.setattr(dsa_select, "STOP", True)
    monkeypatch.setattr(dsa_select, "PACKED_UNROLL", 4)
    dp2 = dsa_select._config().replace(attention_dp=2, dcp_group=16)
    monkeypatch.setattr(dsa_select, "_config", lambda: dp2)
    # (group rows, sequence rows): B2x8, B4x4, B8x4 .. B32x4, then plain B32/B64 and
    # B48x4/B64x4.
    for rows, sequence_rows, far in (
        (8, 8, True),
        (8, 4, True),
        (16, 4, True),
        (32, 4, True),
        (48, 4, True),
        (64, 4, True),
        (16, 1, False),
        (32, 1, False),
        (96, 4, False),
        (128, 4, False),
    ):
        form = dsa_select.select_form(rows, 9216, 1, sequence_rows, seeded=True)
        assert form.gather and form.far_gather == far, (rows, sequence_rows)
    dp1 = dp2.replace(attention_dp=1, dcp_group=32)
    monkeypatch.setattr(dsa_select, "_config", lambda: dp1)
    assert not dsa_select.select_form(8, 2**16, 1, 4, seeded=True).far_gather


WORD_POINTS = [
    # rows, page tokens, positions (cycled), scores: one virtual row a row
    (8, 512, [12287, 100, 4000, 2049, 7000, 12000, 3000, 2048], "normal"),
    (16, 256, [6000, 2000, 9000, 4097], "ties"),
    (32, 512, [9000, 3000, 30000, 2100], "ties"),
]


@pytest.mark.parametrize("races", [False, True])
def test_select_words_on_8_interpreted_ranks_are_the_reference(races):
    """The selection as lane-major bit words, with their summary and counts."""
    _select_on_ranks(8, WORD_POINTS, races=races, words=True)


def test_select_ties_follow_the_owner_table():
    """Ranks holding the page owners of a permuted table: the tie round's
    ranks still follow global token order (slots by owner, not by rank)."""
    _select_on_ranks(8, SELECT_POINTS[1:3], owners=[3, 0, 6, 1, 7, 2, 5, 4])


def _pack16_form():
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select

    return dsa_select.SelectForm(8, "flat", "packed", "after", "pack16")


@pytest.mark.parametrize("races", [False, True])
def test_pack16_select_on_8_interpreted_ranks_is_the_reference(races):
    """Eight rows with 16-bit counts in a flat exchange (two counts a lane,
    every member's packet unpacked before the sum): exact, ties included."""
    _select_on_ranks(8, PACK16_POINTS, races=races, form=_pack16_form())


def _two_sequences(first, second):
    """Positions of two 8-row sequences (rows 0-7, then 8-15), each at consecutive positions."""
    return [first + i for i in range(8)] + [second + i for i in range(8)]


# Two sequences of 8 rows (B2x8) in the 8-row window form; each sequence fills one 8-row block.
TWO_SEQUENCE_POINTS = [
    (16, 512, _two_sequences(149984, 299968), "normal"),  # both long, different lengths
    (
        16,
        512,
        _two_sequences(2992, 299968),
        "normal",
    ),  # a short first sequence: block 1 holds most candidates
    (
        16,
        512,
        _two_sequences(1000, 299968),
        "normal",
    ),  # an early first sequence (at most k tokens)
    (16, 256, _two_sequences(5000, 40000), "exact"),  # the tie round over both blocks
]


def _window_form():
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select

    return dsa_select.SelectForm(
        8,
        "chip",
        "packed",
        "after",
        "pack16",
        "any",
        2,
        window=True,
        compact=dsa_select.COMPACT_SLOTS,
    )


@pytest.mark.parametrize("point", range(len(TWO_SEQUENCE_POINTS)))
def test_window_form_at_two_sequences_of_eight_is_the_reference(point):
    _select_on_ranks(8, [TWO_SEQUENCE_POINTS[point]], form=_window_form())


def test_window_form_at_two_sequences_of_eight_with_races_is_the_reference():
    _select_on_ranks(8, [TWO_SEQUENCE_POINTS[1]], races=True, form=_window_form())


def _four_sequences(*starts):
    """Positions of four 4-row sequences (B4x4: rows 0-3, 4-7, 8-11, 12-15), each
    at consecutive positions; two sequences share each 8-row block."""
    return [start + i for start in starts for i in range(4)]


# Four sequences of 4 rows (B4x4) in the 8-row window form: each 8-row block holds
# two sequences of different lengths (not multiples of the window or of a page).
FOUR_SEQUENCE_POINTS = [
    # short + long; early (at most k tokens) + mid
    (16, 512, _four_sequences(2992, 299968, 1000, 40001), "normal"),
    # long + short; long + one below k
    (16, 512, _four_sequences(299968, 4099, 131071, 2047), "normal"),
    # the tie round over mixed blocks
    (16, 256, _four_sequences(5000, 40000, 9999, 2049), "exact"),
    # rounded ties
    (16, 256, _four_sequences(31337, 6000, 2100, 98303), "ties"),
]


@pytest.mark.parametrize("point", range(len(FOUR_SEQUENCE_POINTS)))
def test_window_form_at_four_sequences_of_four_is_the_reference(point):
    _select_on_ranks(8, [FOUR_SEQUENCE_POINTS[point]], form=_window_form())


def test_window_form_at_four_sequences_of_four_with_races_is_the_reference():
    _select_on_ranks(8, [FOUR_SEQUENCE_POINTS[0]], races=True, form=_window_form())


def test_two_sequences_of_eight_take_the_window_form(monkeypatch):
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select

    monkeypatch.setattr(dsa_select, "PACK16", True)
    monkeypatch.setattr(dsa_select, "STOP", True)
    monkeypatch.setattr(dsa_select, "COUNT_UNROLL", 2)
    config = dsa_select._config().replace(dsa_select_window_gather=30)
    monkeypatch.setattr(dsa_select, "_config", lambda: config)
    # B2x8 and B4x4 at DCP32 take the seeded 16-rank window form.
    for sequence_rows in (8, 4):
        form = dsa_select.select_form(16, 4096, 1, sequence_rows)
        gather = config.dsa_select_window_gather
        assert (form.bits, form.exchange, form.wire, form.window, form.gather) == (
            6,
            "flat",
            "pack16",
            True,
            gather,
        )
        assert dsa_select.select_form(16, 4096, 1, sequence_rows, seeded=True).seeded
    # Other 16-row calls keep the 16-row form.
    for args in ((16, 4096, 1, 1), (16, 4096, 2, 8)):
        assert not dsa_select.select_form(*args).window
    # At 2^16 local tokens both take the 16-row window form: 16-bit counts would overflow.
    for args in ((16, 2**16, 1, 8), (16, 2**16, 1, 4)):
        form = dsa_select.select_form(*args)
        assert (form.bits, form.wire, form.window) == (6, "int32", True)


def test_pack16_form_needs_a_flat_exchange_of_packed_counts():
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select

    for fields in (
        (8, "host", "packed", "after"),
        (4, "flat", "cumulative", "after"),
        (8, "flat", "packed", "before"),
    ):
        with pytest.raises(ValueError, match="16-bit counts"):
            dsa_select.SelectForm(*fields, "pack16")
    assert dsa_select.select_form(8, 4096) == dsa_select.SELECT_FORMS[8]


# Eight rows and the stop (dsa_select_stop): normal scores (rows decided after 20-30
# bits, so the rounds stop early), rounded scores and threshold ties (no row is decided
# before the last round; the tie round runs).
STOP_POINTS = [
    (8, 512, [24575, 30000, 20000, 18000, 26000, 28000, 22000, 16000], "normal"),
    (8, 256, [6000, 2000, 9000, 4097, 5000, 2047, 2048, 9999], "ties"),
    (8, 256, [5000, 2047, 2048, 9999, 6000, 2000, 9000, 4097], "exact"),
]


def _forms(stop):
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select

    return [
        dsa_select.SelectForm(8, "host", "packed", "after", "int32", stop),
        dsa_select.SelectForm(8, "flat", "packed", "after", "pack16", stop),
    ]


def test_stop_on_8_interpreted_ranks_is_the_reference():
    """Eight rows, int32 counts in the host exchange and 16-bit counts in the
    flat one, with and without the stop: exact, ties included; the stop ends the
    rounds early on the normal point and every member agrees."""
    for stop in ("off", "any"):
        for form in _forms(stop):
            stops = []
            _select_on_ranks(8, STOP_POINTS, form=form, stops=stops)
            if stop == "off":
                assert stops == [0, 0, 0], (form, stops)
            else:
                assert stops[0] == 1 and stops[2] == 0, (form, stops)


def test_stop_at_16_and_32_rows_is_the_reference():
    """4-bit digits at 16 and 32 rows with the stop after any round and after
    an even number of rounds (two passes a layer), and 8-bit digits below
    eight rows (virtual rows summed before the exchange)."""
    import dataclasses

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select

    points = SELECT_POINTS[:3] + SELECT_POINTS[4:7]
    for stop in ("any", "even"):
        for point in points:
            form = dataclasses.replace(dsa_select.SELECT_FORMS[point[0]], stop=stop)
            _select_on_ranks(8, [point], form=form)


# Below eight rows, eight, 16 and 32 rows (ties), and 16 rows at 300K tokens:
# over 255 planes a row, so two spans of 8-bit counters, in every block and with
# a block of short rows, whose second span holds no planes.
UNROLL_POINTS = [
    *SELECT_POINTS[:3],
    PACK16_POINTS[1],
    SELECT_POINTS[4],
    SELECT_POINTS[6],
    (16, 512, [300000, 280000, 9000, 2100], "normal"),
    (16, 512, [300000] * 8 + [9000] * 8, "normal"),
]


@pytest.mark.parametrize("unroll", [1, 2, 4])
def test_count_passes_at_each_unroll_are_the_reference(unroll):
    """KernelConfig.dsa_select_count_unroll and dsa_select_packed_unroll: the
    packed forms with the count pass ``unroll`` planes a trip (each block's odd
    planes in the tail), packed counts at 16 and 32 rows with and without the
    stop, and at eight rows the form with 16-bit counts: exact, ties included;
    at 300K tokens two spans of counters, each folded into 16-bit lane pairs."""
    import dataclasses

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select

    for point in UNROLL_POINTS:
        rows = point[0]
        base = dsa_select.SELECT_FORMS[rows]
        forms = [dataclasses.replace(base, histogram="packed", unroll=unroll)]
        if rows < 16 and unroll == 1:
            forms = []
        if rows >= 16 and unroll > 1:
            forms += [dataclasses.replace(forms[0], stop=s) for s in ("any", "even")]
        if rows == 8 and unroll > 1:
            forms += [dataclasses.replace(_forms("off")[1], unroll=unroll)]
        for form in forms:
            _select_on_ranks(8, [point], form=form)


@pytest.mark.parametrize("races", [False, True])
def test_pack16_stop_has_no_races(races):
    """The 16-bit-count packet and the stop under the race detector."""
    _select_on_ranks(8, STOP_POINTS[:1], races=races, form=_forms("any")[1])


def test_forms_and_rounds():
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select

    for bits, rounds, first in ((4, 8, 4), (8, 4, 2)):
        form = dsa_select.SelectForm(bits, "flat", "packed", "after", stop="any")
        assert (form.rounds, form.first_stop) == (rounds, first)
    # After the window: a row that starts over takes ceil(32 / 6) rounds.
    for bits, rounds, first in ((4, 9, 3), (6, 7, 2)):
        form = dsa_select.SelectForm(
            bits,
            "flat",
            "packed",
            "after",
            stop="any",
            unroll=4,
            window=True,
            compact=8,
        )
        assert (form.rounds, form.first_stop) == (rounds, first)
    assert (
        dsa_select.SelectForm(4, "flat", "cumulative", "after", stop="even").first_stop
        == 5
    )
    with pytest.raises(ValueError, match="unknown select form"):
        dsa_select.SelectForm(5, "flat", "packed", "after")
    with pytest.raises(ValueError, match="unknown select form"):
        dsa_select.SelectForm(8, "flat", "packed", "after", stop="yes")
    with pytest.raises(ValueError, match="16-bit counts"):
        dsa_select.SelectForm(4, "flat", "packed", "after", "pack16")
    with pytest.raises(ValueError, match="unknown select form"):
        dsa_select.SelectForm(4, "flat", "packed", "after", unroll=3)
    with pytest.raises(ValueError, match="unknown select form"):
        dsa_select.SelectForm(4, "flat", "cumulative", "after", unroll=2)
    with pytest.raises(ValueError, match="unknown select form"):
        dsa_select.SelectForm(6, "flat", "packed", "after")
    # 6-bit digits after the candidates' window: 6, 6, 6, 4 (6 x 5 and 2 starting over).
    window6 = dsa_select.SelectForm(
        6, "flat", "packed", "after", "int32", "any", 4, window=True, compact=8
    )
    assert (window6.rounds, window6.first_stop) == (7, 2)
    assert dsa_select._histogram_packet(32, 1, window6) == (16, 128)
    # Gathered keys with the round over a 16-bit bin: 15 offset pairs and a count.
    gathered = _gathered_form()
    assert (gathered.gather_round, gathered.gather_width) == (2, 16)
    entries = dsa_select.persistent_scratch(32, 64 * 512, 512, 16, gathered)
    assert len(entries) == len(dsa_select.persistent_names(gathered, 16)) == 6
    with pytest.raises(ValueError, match="gathered keys"):
        _gathered_form(gather=31)
    with pytest.raises(ValueError, match="gathered keys"):  # no candidates
        dsa_select.SelectForm(
            8, "flat", "packed", "after", "int32", "any", 4, True, 0, 30
        )
    assert dsa_select._histogram_packet(8, 1, _forms("off")[1]) == (8, 128)
    for form in _forms("any"):
        for group in (8, 32):
            entries = dsa_select.persistent_scratch(8, 64 * 512, 512, group, form)
            assert len(entries) == len(dsa_select.persistent_names(form, group))


@pytest.mark.parametrize("rows", [4, 8, 16, 32])
def test_select_refuses_inboxes_of_another_group(rows):
    """The histogram and tie exchanges index their inboxes by peer slot: wires
    sized for another group are refused when the select is built."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select

    form, local_tokens, page = dsa_select.SELECT_FORMS[rows], 2048, 256

    def select(group, wired):
        wires = dsa_select.persistent_scratch(rows, local_tokens, page, wired, form)
        return dsa_select.TopkSelect(
            dsa_select.SelectScratch(None, None, None, None, None, wires),
            batch=rows, local_tokens=local_tokens, position_ref=None, owner=0,
            member=0, base=0, group=group, page_tokens=page, form=form,
        )  # fmt: skip

    select(16, 16)
    for wired in (8, 32):
        with pytest.raises(ValueError, match="inboxes"):
            select(16, wired)


@pytest.mark.slow
def test_select_on_32_interpreted_ranks_is_the_reference(request):
    """The select on 32 interpreted ranks (the production group: radix8 host
    exchange in both stages at R 8), in a subprocess (the host device count is
    process-wide). Several minutes: it runs when ``-m`` selects ``slow``."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    if "slow" not in (request.config.option.markexpr or ""):
        pytest.skip(
            "a 32-rank interpret run of several minutes: select it with -m slow"
        )
    root = Path(__file__).resolve().parents[3]
    path = [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=32",
        "PYTHONPATH": os.pathsep.join(path),
    }
    code = (
        "from tests.megakernel.kimi_k3.test_dsa_select import _select_on_ranks, "
        "SELECT_POINTS, PACK16_POINTS, _pack16_form; "
        "_select_on_ranks(32, SELECT_POINTS[:2] + SELECT_POINTS[3:4]); "
        "_select_on_ranks(32, PACK16_POINTS, form=_pack16_form()); "
        "from tests.megakernel.kimi_k3.test_dsa_select import STOP_POINTS, _forms; "
        "[_select_on_ranks(32, STOP_POINTS, form=f) for f in _forms('any')]"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    print(done.stdout)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]


@pytest.mark.parametrize(
    "rows, local_tokens",
    [
        (1, 2048),  # eight parts of two planes: every 512-token call crosses parts
        (4, 1536),  # two parts of six planes, the last mask word half used
        (16, 1024),
    ],
)
def test_lanes_read_each_rows_selection(rows, local_tokens):
    """lanes(row, first, 512) at traced rows and starts against unpack_mask;
    calls running past the table read inside it (their tokens are unchecked:
    past the row's limit); a row of at most k tokens reads ones."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_decode, dsa_select

    page, width = 256, 512
    planes = dsa_decode.score_shape(local_tokens, rows)[0]
    rng = np.random.default_rng(rows)
    by_plane = _place(rng.random((rows, local_tokens)) < 0.5, rows, local_tokens, False)
    by_plane = np.concatenate(
        (by_plane, np.zeros((-planes % 4, *by_plane.shape[1:]), bool))
    ).astype(np.uint8)
    words = by_plane.reshape(-1, 4, *by_plane.shape[1:]).transpose(0, 2, 3, 1)
    words = np.ascontiguousarray(words).view(np.int32)[..., 0]
    want = dsa_select.unpack_mask(words, rows, local_tokens)
    positions = np.full(rows, 40000, np.int32)
    positions[-1] = 2047 if rows > 1 else positions[-1]
    cases = np.asarray(
        [(r, f) for r in range(rows) for f in range(0, local_tokens, 128)], np.int32
    ).T

    def kernel(position_ref, row_ref, first_ref, words_ref, out_ref):
        scratch = dsa_select.SelectScratch(words_ref, None, None, None, None, ())
        select = dsa_select.TopkSelect(
            scratch,
            batch=rows,
            local_tokens=local_tokens,
            position_ref=position_ref,
            owner=0,
            member=0,
            base=0,
            group=8,
            page_tokens=page,
            form=dsa_select.SELECT_FORMS[rows],
        )

        @pl.loop(0, cases.shape[1])
        def _(i):
            out_ref[pl.ds(i, 1), :] = select.lanes(row_ref[i], first_ref[i], width)

    got = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((cases.shape[1], width), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
        interpret=pltpu.InterpretParams(),
    )(jnp.asarray(positions), jnp.asarray(cases[0]), jnp.asarray(cases[1]), words)
    got = np.asarray(got)
    for i, (r, first) in enumerate(cases.T):
        if positions[r] + 1 <= 2048:
            assert (got[i] == 1).all(), (r, first)
            continue
        inside = min(width, local_tokens - first)
        np.testing.assert_array_equal(
            got[i, :inside], want[r, first : first + inside], err_msg=f"{r}, {first}"
        )


@pytest.mark.parametrize(
    "rows, local_tokens, width", [(8, 8192, 512), (32, 5120, 1024), (16, 4096, 256)]
)
def test_word_lanes_read_each_rows_selection(rows, local_tokens, width):
    """lanes(row, first, width) from bit words (``first`` a multiple of
    ``width``, as the attention's fold steps call it) against unpack_words; a
    row of at most k tokens reads ones."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_decode, dsa_select

    planes, vrows, _ = dsa_decode.score_shape(local_tokens, rows)
    tiles = -(-planes // 32)
    rng = np.random.default_rng(rows)
    chosen = np.zeros((vrows, tiles * 32 * 128), bool)
    chosen[:rows, :local_tokens] = rng.random((rows, local_tokens)) < 0.5
    bits = (
        chosen.reshape(vrows, tiles, 32, 128).astype(np.uint32)
        << np.arange(32, dtype=np.uint32)[:, None]
    )
    words = np.ascontiguousarray(
        bits.sum(axis=2, dtype=np.uint32).transpose(1, 0, 2)
    ).view(np.int32)
    want = dsa_select.unpack_words(words, rows, local_tokens)
    assert np.array_equal(want, chosen[:rows, :local_tokens])
    positions = np.full(rows, 40000, np.int32)
    positions[-1] = 2047
    cases = np.asarray(
        [(r, f) for r in range(rows) for f in range(0, local_tokens, width)], np.int32
    ).T

    def kernel(position_ref, row_ref, first_ref, words_ref, out_ref):
        scratch = dsa_select.SelectScratch(
            None, None, None, None, None, (), words=words_ref
        )
        select = dsa_select.TopkSelect(
            scratch,
            batch=rows,
            local_tokens=local_tokens,
            position_ref=position_ref,
            owner=0,
            member=0,
            base=0,
            group=8,
            page_tokens=256,
            form=dsa_select.SELECT_FORMS[rows],
        )

        @pl.loop(0, cases.shape[1])
        def _(i):
            out_ref[pl.ds(i, 1), :] = select.lanes(row_ref[i], first_ref[i], width)

    got = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((cases.shape[1], width), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
        interpret=pltpu.InterpretParams(),
    )(
        jnp.asarray(positions),
        jnp.asarray(cases[0]),
        jnp.asarray(cases[1]),
        jnp.asarray(words),
    )
    got = np.asarray(got)
    for i, (r, first) in enumerate(cases.T):
        if positions[r] + 1 <= 2048:
            assert (got[i] == 1).all(), (r, first)
            continue
        np.testing.assert_array_equal(
            got[i], want[r, first : first + width], err_msg=f"{r}, {first}"
        )


def test_tables_over_the_tie_packet_are_refused():
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select

    assert dsa_select.tie_pages(5 * 512, 512) == 8
    with pytest.raises(ValueError, match="128"):
        dsa_select.tie_pages(129 * 256, 256)


def test_every_batch_class_has_a_form():
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_decode, dsa_select

    # Forms go by a pass's rows: attention DP2's 48 group rows, whole or in halves.
    assert set(dsa_select.SELECT_FORMS) == {*dsa_decode.BATCH_CLASSES, 24, 48}
    assert all(
        f.row_sum == "after" for b, f in dsa_select.SELECT_FORMS.items() if b >= 8
    )


def test_persistent_scratch_matches_its_names():
    """One name per persistent entry: the histogram stages of the form (the
    host exchange's second stage only across hosts), then the tie inbox."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select

    for batch, form in dsa_select.SELECT_FORMS.items():
        for group in (8, 32):
            entries = dsa_select.persistent_scratch(batch, 64 * 512, 512, group, form)
            names = dsa_select.persistent_names(form, group)
            assert len(entries) == len(names) and len(set(names)) == len(names)
    host = dsa_select.SELECT_FORMS[8]
    assert len(dsa_select.persistent_names(host, 32)) == 6
    assert len(dsa_select.persistent_names(host, 8)) == 4
    with pytest.raises(ValueError, match="power of two"):
        dsa_select.persistent_names(dsa_select.SELECT_FORMS[1], 24)


# The first round over the window at 16 and 32 rows (attention DP2's forms with
# dsa_select_window_rows): normal scores, rounded ones (many keys in a bin: the
# compaction's full-count fallback) and threshold ties, short rows mixed in.
WINDOW_POINTS = [
    (16, 256, [6000, 2000, 9000, 4097], "normal"),
    (16, 256, [6000, 2000, 9000, 4097], "ties"),
    (16, 512, [5000, 2047, 2048, 9999], "exact"),
    (32, 512, [9000, 3000, 30000, 2100], "normal"),
    (32, 512, [9000, 3000, 30000, 2100], "ties"),
]


@pytest.mark.parametrize(
    "stop,slots,bits",
    [
        ("any", 8, 4),
        ("even", 8, 4),
        ("any", 2, 4),
        ("any", 8, 6),
        ("even", 8, 6),
        ("any", 2, 6),
    ],
)
def test_window_select_at_16_and_32_rows_is_the_reference(stop, slots, bits):
    """4- or 6-bit digits after a first round over the window, the candidates
    compacted in every 8-row block, one pass (stop after any round) or halves
    (after an even number), and two slots (most lanes over them: every plane
    counted): exact, ties included."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select

    form = dsa_select.SelectForm(
        bits, "flat", "packed", "after", "int32", stop, 4, window=True, compact=slots
    )
    for point in WINDOW_POINTS:
        _select_on_ranks(8, [point], form=form)


def _gathered_form(stop="any", slots=8, gather=30, wire="int32"):
    """6-bit digits after the window, with gathered keys."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select

    return dsa_select.SelectForm(
        6, "flat", "packed", "after", wire, stop, 4, True, slots, gather
    )


@pytest.mark.parametrize("stop,slots", [("any", 8), ("even", 8), ("any", 2)])
def test_window_select_with_gathered_keys_is_the_reference(stop, slots):
    """6-bit digits after the window with each member's in-bin candidates gathered:
    rows resolved from them (normal scores), rows past the gather (rounded scores,
    threshold ties, rows that start over) and members counting every plane (two
    slots) finish their digit rounds: exact, ties included."""
    for point in WINDOW_POINTS:
        _select_on_ranks(8, [point], form=_gathered_form(stop, slots))


def test_window_select_with_gathered_keys_has_no_races():
    _select_on_ranks(8, [WINDOW_POINTS[3]], races=True, form=_gathered_form())


@pytest.mark.parametrize("passes", [2, 4])
def test_window_select_in_carried_passes_is_the_reference(passes):
    """The gathered window form in back-to-back passes over the rows, each stopping
    after any round and continuing the exchange parity the pass before ended on:
    exact, ties included."""
    import dataclasses

    form = dataclasses.replace(_gathered_form(wire="pack16"), carry=True)
    for point in WINDOW_POINTS:
        if point[0] // passes >= 8:
            _select_on_ranks(8, [point], form=form, words=True, passes=passes)


def test_window_select_in_carried_passes_has_no_races():
    import dataclasses

    form = dataclasses.replace(_gathered_form(wire="pack16"), carry=True)
    _select_on_ranks(8, [WINDOW_POINTS[3]], races=True, form=form, words=True, passes=2)


@pytest.mark.parametrize("words", [False, True])
def test_window_select_with_a_mark_bound_is_the_reference(words):
    """The gathered window form with 16-bit counts and the new token left out of
    the marking (byte masks or bit words): exact, ties included."""
    import dataclasses

    form = dataclasses.replace(_gathered_form(wire="pack16"), mark_bound=True)
    for point in WINDOW_POINTS:
        _select_on_ranks(8, [point], form=form, words=words)


@pytest.mark.parametrize("stop,slots", [("any", 8), ("even", 8), ("any", 2)])
def test_window_select_with_16_bit_counts_is_the_reference(stop, slots):
    """The gathered window form with its counts as 16-bit halves (32 lanes a row),
    and at 48 rows (12-row packets): exact, ties included."""
    for point in WINDOW_POINTS + [(48, 512, [9000, 3000, 30000, 2100], "normal")]:
        _select_on_ranks(8, [point], form=_gathered_form(stop, slots, wire="pack16"))


def test_window_select_with_16_bit_counts_and_4_bit_digits_is_the_reference():
    """The 4-bit window form without candidates (16 bins, 8 lanes a row) with
    16-bit counts: exact, ties included."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select

    form = dsa_select.SelectForm(
        4, "flat", "packed", "after", "pack16", "any", 4, window=True
    )
    for point in WINDOW_POINTS:
        _select_on_ranks(8, [point], form=form)


def _seeded_form(wire="int32"):
    import dataclasses

    return dataclasses.replace(_gathered_form(wire=wire), seeded=True)


# Seeds by row from the threshold keys: the threshold's own (every row in a fine bin:
# the gathered keys alone after round 0), one window block above (still a fine bin), five
# blocks above (a whole block: round 2) or zero (far below: the row starts over),
# alternating by row in "mixed".
SEED_MODES = {
    "exact": lambda taus: taus,
    "near": lambda taus: taus + 2**22,
    "coarse": lambda taus: taus + 5 * 2**22,
    "far": lambda taus: np.zeros_like(taus),
    "mixed": lambda taus: np.where(
        np.arange(taus.size) % 3 == 0,
        taus,
        np.where(np.arange(taus.size) % 3 == 1, taus - 5 * 2**22, 0),
    ),
}


@pytest.mark.parametrize("mode", sorted(SEED_MODES))
@pytest.mark.parametrize("wire", ["int32", "pack16"])
def test_seeded_window_select_is_the_reference(mode, wire):
    """The gathered window form around each row's seed, whatever the seeds: exact,
    ties included, and each row leaves its threshold key (a short row its seed)."""
    for point in WINDOW_POINTS:
        _select_on_ranks(8, [point], form=_seeded_form(wire), seeds=SEED_MODES[mode])


@pytest.mark.parametrize("mode", ["exact", "coarse"])
def test_seeded_window_select_resends_overflowed_gathered_keys(mode):
    """Four gathered keys a row: the gathered keys alone (after round 0 from fine bins,
    before round 2 from whole blocks) overflow on most rows, so the counts that follow
    and, from fine bins, round 2's resend from the narrower bin finish them: exact, ties
    included."""
    import dataclasses

    form = dataclasses.replace(_seeded_form(), gather=4)
    for point in WINDOW_POINTS:
        _select_on_ranks(8, [point], form=form, seeds=SEED_MODES[mode])


def test_seeded_window_select_at_128_rows_is_the_reference():
    """A seeded call of 128 rows (dsa_select.MAX_BLOCKS 8-row blocks, every seed lane):
    exact, ties included, each row leaving its threshold key."""
    _select_on_ranks(
        8,
        [(128, 512, [3000, 2100, 4097, 2048], "ties")],
        form=_seeded_form("pack16"),
        words=True,
        seeds=SEED_MODES["mixed"],
    )


# Eight rows (attention DP2's B4x4 and B2x8 verifies, dsa_select_window_shapes).
EIGHT_ROW_WINDOW_POINTS = [
    (8, 256, [6000, 2000, 9000, 4097], "normal"),
    (8, 256, [6000, 2000, 9000, 4097], "ties"),
    (8, 512, [5000, 2047, 2048, 9999], "exact"),
]


@pytest.mark.parametrize("mode", ["exact", "mixed", "far"])
def test_seeded_window_select_at_eight_rows_is_the_reference(mode):
    """The seeded window form with a mark bound at eight rows: exact, ties included."""
    import dataclasses

    form = dataclasses.replace(_seeded_form("pack16"), mark_bound=True)
    for point in EIGHT_ROW_WINDOW_POINTS:
        _select_on_ranks(8, [point], form=form, seeds=SEED_MODES[mode])


def test_seeded_window_select_has_no_races():
    _select_on_ranks(
        8,
        [WINDOW_POINTS[3]],
        races=True,
        form=_seeded_form(),
        seeds=SEED_MODES["exact"],
    )


@pytest.mark.parametrize("mode", ["exact", "mixed"])
def test_seeded_window_select_in_carried_passes_is_the_reference(mode):
    """Carried passes of the seeded form, each around its own rows' seeds (a pass
    the gathered keys alone decide ends after one round): exact, ties included, and
    every pass leaves its rows' threshold keys."""
    import dataclasses

    form = dataclasses.replace(_seeded_form("pack16"), carry=True)
    for point in WINDOW_POINTS:
        _select_on_ranks(
            8, [point], form=form, words=True, passes=2, seeds=SEED_MODES[mode]
        )


def test_seeded_window_select_in_carried_passes_has_no_races():
    import dataclasses

    form = dataclasses.replace(_seeded_form("pack16"), carry=True)
    _select_on_ranks(
        8,
        [WINDOW_POINTS[3]],
        races=True,
        form=form,
        words=True,
        passes=2,
        seeds=SEED_MODES["exact"],
    )


# Rows whose packets hold several 8-row tiles: two of 16-row packets at 48 rows, two and
# one of 24-row packets at 96 and two and two of 32-row packets at 128 (with a mark
# bound, as at the B48x4 and B64x4 verifies).
TILE_PART_POINTS = [
    ((48, 512, [9000, 3000, 30000, 2100], "normal"), False),
    ((48, 512, [9000, 3000, 30000, 2100], "ties"), False),
    ((64, 512, [7000, 2100, 20000, 2048], "normal"), True),
    ((96, 512, [5000, 2047, 2048, 9999], "exact"), True),
    ((128, 512, [3000, 2100, 4097, 2048], "ties"), True),
]


def _tile_parts_form(mark_bound=False, slots=8):
    import dataclasses

    return dataclasses.replace(
        _seeded_form("pack16"), tile_parts=True, mark_bound=mark_bound, compact=slots
    )


@pytest.mark.parametrize("mode", ["exact", "coarse", "mixed"])
def test_seeded_window_select_in_tile_parts_is_the_reference(mode):
    """The seeded form with round 0 and the gathered keys after it in runs of packet
    tiles, whatever the seeds (rows outside a fine bin go on through round 1 and the
    gathered keys' resend): exact, ties included, each row leaving its threshold key."""
    for point, mark_bound in TILE_PART_POINTS:
        _select_on_ranks(
            8, [point], form=_tile_parts_form(mark_bound), seeds=SEED_MODES[mode]
        )


def test_seeded_window_select_in_tile_parts_counts_every_plane_past_its_slots():
    """Two candidate slots: members past them in one run mark that run's gathered keys
    as overflowed and count every plane after: exact, ties included."""
    for point, mark_bound in TILE_PART_POINTS[:2]:
        _select_on_ranks(
            8,
            [point],
            form=_tile_parts_form(mark_bound, slots=2),
            seeds=SEED_MODES["near"],
        )


def test_seeded_window_select_with_one_gathered_prefix_dot_is_the_reference():
    """The tile-parts form with every candidate plane's lane prefix of a trip's
    blocks in one dot (SelectForm.gather_prefix): exact, ties included."""
    import dataclasses

    for point, mark_bound in TILE_PART_POINTS:
        form = dataclasses.replace(_tile_parts_form(mark_bound), gather_prefix=True)
        _select_on_ranks(8, [point], form=form, seeds=SEED_MODES["mixed"])


def test_seeded_window_select_with_a_bounds_table_is_the_reference():
    """The B48x4/B64x4 verifies' form with each row's bounds, early flags and the
    blocks' plane bounds from the bounds table the MLA layer 0 select builds: exact,
    ties included."""
    import dataclasses

    for point, mark_bound in TILE_PART_POINTS:
        form = dataclasses.replace(_tile_parts_form(mark_bound), gather_prefix=True)
        _select_on_ranks(
            8, [point], form=form, seeds=SEED_MODES["mixed"], bounds_table=True
        )


def test_bounds_table_takes_the_b48x4_and_b64x4_verifies_one_pass(monkeypatch):
    """dsa_select_bounds_table_shapes: a table at B48x4/B64x4's one pass, none at
    B32x4 or in passes."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_decode, dsa_select

    config = dsa_select._config().replace(attention_dp=2, dcp_group=16)
    monkeypatch.setattr(dsa_select, "_config", lambda: config)
    monkeypatch.setattr(dsa_decode, "_config", lambda: config)
    assert (
        len(dsa_select.bounds_table(96, 9216, 4, 1))
        == len(dsa_select.bounds_table(128, 9216, 4, 1))
        == 1
    )
    assert dsa_select.bounds_table(64, 9216, 4, 1) == ()
    assert dsa_select.bounds_table(64, 65536, 4, 2) == ()


def test_seeded_window_select_in_tile_parts_has_no_races():
    _select_on_ranks(
        8,
        [TILE_PART_POINTS[0][0]],
        races=True,
        form=_tile_parts_form(),
        seeds=SEED_MODES["exact"],
    )


@pytest.mark.parametrize("width", [16, 32, 128])
def test_lane_group_sums_are_exact(width):
    """Run sums of entries up to 256 (the gathered counts' bound) are the int32 sums."""
    import jax.numpy as jnp

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select

    rng = np.random.default_rng(width)
    parts = [rng.integers(0, 257, (12, 128)).astype(np.int32) for _ in range(3)]
    parts[0][:, :width] = 256  # a run at its largest sum
    got = dsa_select._lane_group_sums([jnp.asarray(p) for p in parts], width)
    for part, sums in zip(parts, got):
        want = np.repeat(part.reshape(12, -1, width).sum(axis=2), width, axis=1)
        assert np.array_equal(np.asarray(sums), want)


@pytest.mark.parametrize("width", [128, 256])
def test_lane_suffix_counts_are_exact(width):
    """Suffix sums of counts whose row total stays below 2^24 are the int32 ones."""
    import jax.numpy as jnp

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select

    rng = np.random.default_rng(width)
    counts = rng.integers(0, 2**24 // width, (16, width)).astype(np.int32)
    counts[0] = 0
    counts[0, -1] = 2**24 - 1  # one lane at the bound
    got = np.asarray(dsa_select._lane_suffix_counts(jnp.asarray(counts)))
    assert np.array_equal(got, np.cumsum(counts[:, ::-1], axis=1)[:, ::-1])


def test_seeded_window_bins_are_monotonic_and_fill_the_window():
    """The seeded first round's bins are in key order and within the window's 64."""
    import jax.numpy as jnp

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_select

    for seed in (0, 1 << 30, -(1 << 30), 2**31 - 1, -(2**31)):
        keys = np.unique(
            np.concatenate(
                [
                    np.arange(-(2**31), 2**31 - 1, 2**17, dtype=np.int64),
                    seed + np.arange(-(2**26), 2**26, 2**16, dtype=np.int64),
                ]
            ).clip(-(2**31), 2**31 - 1)
        ).astype(np.int32)
        offsets = dsa_select._seed_offsets(jnp.full(keys.shape, seed, jnp.int32))
        bins = np.asarray(dsa_select._seeded_window_bin(jnp.asarray(keys), *offsets))
        assert (np.diff(bins) >= 0).all() and bins.min() >= 0 and bins.max() <= 63


def test_select_seeds_round_trip_through_the_null_blocks_spare_scale_rows():
    """The seeds go into block 0's last scale rows of each layer and come back; no
    key or used scale row changes."""
    import jax.numpy as jnp

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_cache

    rng = np.random.default_rng(0)
    shape = (3, 24, *dsa_cache.index_block_shape(512))
    cache = jnp.asarray(rng.integers(0, 256, shape, dtype=np.uint8))
    seeds = rng.integers(-(2**31), 2**31, (24, 128), dtype=np.int64).astype(np.int32)
    stored = dsa_cache.store_select_seeds(cache, jnp.asarray(seeds))
    assert np.array_equal(np.asarray(dsa_cache.select_seeds(stored)), seeds)
    spare = shape[2] - dsa_cache.SEED_ROWS
    assert np.array_equal(np.asarray(stored)[1:], np.asarray(cache)[1:])
    assert np.array_equal(
        np.asarray(stored)[0, :, :spare], np.asarray(cache)[0, :, :spare]
    )
