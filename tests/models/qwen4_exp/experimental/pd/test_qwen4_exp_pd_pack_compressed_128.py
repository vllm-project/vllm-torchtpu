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
"""Pure-CPU unit tests for QWEN4_EXP_PACK_COMPRESSED_K_128 in pd_staging."""

import ast
import contextlib
import importlib.util
import pathlib
import sys
import types

import numpy as np

try:
    import pytest
except ImportError:  # pragma: no cover - bare workstation fallback

    class _RaisesCtx:
        def __init__(self, exc_type):
            self.exc_type = exc_type

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            if exc_type is None:
                raise AssertionError(f"Expected {self.exc_type} to be raised")
            return issubclass(exc_type, self.exc_type)

    pytest = types.SimpleNamespace(raises=_RaisesCtx)  # type: ignore[assignment]


def _ensure_cpu_stubs() -> None:
    """Provide minimal numpy-backed torch/jax shims only when missing on host."""
    if importlib.util.find_spec("torch") is None and "torch" not in sys.modules:
        torch_mod = types.ModuleType("torch")
        torch_mod.uint8 = np.uint8  # type: ignore[attr-defined]
        torch_mod.int32 = np.int32  # type: ignore[attr-defined]
        torch_mod.float32 = np.float32  # type: ignore[attr-defined]
        sys.modules["torch"] = torch_mod

    if importlib.util.find_spec("jax") is None and "jax" not in sys.modules:
        jax_mod = types.ModuleType("jax")
        jnp_mod = types.ModuleType("jax.numpy")

        class _NPArray(np.ndarray):
            pass

        def _wrap(x, dtype=None):
            return np.asarray(x, dtype=dtype)

        jnp_mod.uint8 = np.uint8  # type: ignore[attr-defined]
        jnp_mod.int32 = np.int32  # type: ignore[attr-defined]
        jnp_mod.int64 = np.int64  # type: ignore[attr-defined]
        jnp_mod.bool_ = np.bool_  # type: ignore[attr-defined]
        jnp_mod.asarray = _wrap  # type: ignore[attr-defined]
        jnp_mod.zeros = np.zeros  # type: ignore[attr-defined]
        jnp_mod.zeros_like = np.zeros_like  # type: ignore[attr-defined]
        jnp_mod.ones = np.ones  # type: ignore[attr-defined]
        jnp_mod.arange = np.arange  # type: ignore[attr-defined]
        jnp_mod.pad = np.pad  # type: ignore[attr-defined]
        jnp_mod.where = np.where  # type: ignore[attr-defined]
        jnp_mod.maximum = np.maximum  # type: ignore[attr-defined]
        jnp_mod.concatenate = np.concatenate  # type: ignore[attr-defined]
        jnp_mod.dtype = np.dtype  # type: ignore[attr-defined]

        lax_mod = types.SimpleNamespace(
            bitcast_convert_type=lambda x, dt: np.asarray(x).view(dt)
        )
        jax_mod.Array = np.ndarray  # type: ignore[attr-defined]
        jax_mod.numpy = jnp_mod  # type: ignore[attr-defined]
        jax_mod.lax = lax_mod  # type: ignore[attr-defined]
        jax_mod.default_backend = lambda: "cpu"  # type: ignore[attr-defined]
        jax_mod.vmap = lambda fn: lambda xs: np.stack([fn(x) for x in xs], axis=0)  # type: ignore[attr-defined]
        sys.modules["jax"] = jax_mod
        sys.modules["jax.numpy"] = jnp_mod


_ensure_cpu_stubs()
import jax.numpy as jnp  # noqa: E402

_REPO_ROOT = pathlib.Path(__file__).parents[5]
_SRC_ROOT = _REPO_ROOT / "src"

_PD_PATH = _SRC_ROOT / "vllm_torchtpu/models/qwen4_exp/experimental/pd_staging.py"
_spec = importlib.util.spec_from_file_location("pd_staging_ck128_test", _PD_PATH)
assert _spec is not None and _spec.loader is not None
st = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(st)

ROWS, LANES = 4, 256
HALF = 128


def _carrier(pages: int, block: int) -> np.ndarray:
    return np.zeros((pages, block, 1, ROWS, LANES), dtype=np.uint8)


def _scatter(pool, rows, page, logical, valid):
    out = np.asarray(pool).copy()
    p = np.asarray(page, dtype=np.int64)
    off = np.asarray(logical, dtype=np.int64) % out.shape[1]
    ok = np.asarray(valid, dtype=bool)
    vals = np.asarray(rows)
    for i in range(len(p)):
        if ok[i] and 0 <= p[i] < out.shape[0]:
            out[p[i], off[i]] = vals[i]
    return jnp.asarray(out)


class _Layout128:
    def __init__(self, owners=(), slots=1, width=0):
        self.compressed_owners = tuple(owners)
        self.compressed_slots = slots
        if width:
            self.compressed_width = width


@contextlib.contextmanager
def _temp_fast_admit(enabled: bool):
    old = st.fast_admit
    st.fast_admit = lambda: enabled
    try:
        yield
    finally:
        st.fast_admit = old


def _qwen38_compressed_owners(with_draft: bool = True):
    target_layers = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]
    prefixes = [f"model.layers.{idx}.self_attn" for idx in target_layers]
    if with_draft:
        prefixes.append("mtp.layers.0.self_attn")
    owner_name = f"{prefixes[0]}.compressed_k"
    return [
        (prefix, owner_name, slot) for slot, prefix in enumerate(prefixes)
    ], owner_name


def test_compressed_destinations_128lane_16_slots_and_overflow():
    owners, group_owner = _qwen38_compressed_owners(with_draft=True)
    dst_owner = {group_owner: 3}
    layout_16 = _Layout128(owners, slots=16, width=256)

    dest = st.compressed_destinations(layout_16, dst_owner, dst_block=512, ratio=4)
    halves = st.compressed_lane_halves(layout_16, dst_block=512, ratio=4)
    assert len(dest) == 13
    assert len(halves) == 13
    for slot, (prefix, _, _) in enumerate(owners):
        key = f"{prefix}.compressed_k"
        assert dest[key] == (3, (slot % 8) * 64)
        assert halves[key] == slot // 8

    # Legacy 8-slot whole-row layout keeps halves empty and rejects slots=9.
    owners_8 = owners[:8]
    layout_8 = _Layout128(owners_8, slots=8, width=256)
    assert st.compressed_lane_halves(layout_8, 512, 4) == {}
    assert st.compressed_destinations(layout_8, dst_owner, 512, 4)[
        f"{owners_8[7][0]}.compressed_k"
    ] == (3, 7 * 64)

    with pytest.raises(ValueError):
        st.compressed_destinations(_Layout128(owners[:1], slots=9), dst_owner, 512, 4)
    with pytest.raises(ValueError):
        st.compressed_destinations(
            _Layout128(owners[:1], slots=17, width=256), dst_owner, 512, 4
        )
    with pytest.raises(ValueError):
        st.compressed_destinations(
            _Layout128([(owners[0][0], group_owner, 16)], slots=16, width=256),
            dst_owner,
            512,
            4,
        )


def _build_ck128_fixture(
    *,
    tp_size: int,
    tp_rank: int,
    dcp: int,
    split_compressed: bool,
    routed: bool,
    with_draft: bool = False,
    pack_main: bool = False,
):
    dst_block = 512
    src_block = 1024
    ratio = 4
    span = 2 * ratio
    comp_owners, comp_group_owner = _qwen38_compressed_owners(with_draft=True)
    layout = _Layout128(comp_owners, slots=16, width=256)

    main_layers = [f"model.layers.{i}.self_attn" for i in (3, 7)]
    if with_draft:
        main_layers.append("mtp.layers.0.self_attn")
    ring_owner = "model.layers.0.raw_ring"
    ple_owner = "model.layers.0.ple"

    if pack_main:
        main_pair_map = {main_layers[0]: (main_layers[0], main_layers[1])}
        away_main = {main_layers[1]}
    else:
        main_pair_map = {}
        away_main = set()

    dst_names = (
        [comp_group_owner]
        + [m for m in main_layers if m not in away_main]
        + [ring_owner, ple_owner]
    )
    dst_owner = {name: gi for gi, name in enumerate(dst_names)}

    raw_comp = st.compressed_destinations(layout, dst_owner, dst_block, ratio)
    raw_halves = st.compressed_lane_halves(layout, dst_block, ratio)
    if not with_draft:
        raw_comp = {k: v for k, v in raw_comp.items() if not k.startswith("mtp.")}

    c = object.__new__(st.StagedConsumer)
    c.rank = st.RankSlice(
        tp_size=tp_size, tp_rank=tp_rank, num_kv_heads=2, main_dcp=dcp
    )
    c.ratio = ratio
    c.src_block = src_block
    c.dst_block = dst_block
    c._state_entry = 0
    c._main_pairs = main_pair_map
    c._dst_owner = dst_owner
    c._dst_compressed = raw_comp
    c._compressed_halves = {k: h for k, h in raw_halves.items() if k in raw_comp}
    c._compressed_pairs = st.compressed_slot_pairs(
        c._dst_compressed, c._compressed_halves
    )
    c._gdn_names = []
    dcp_set = {name for name in dst_owner if st.owner_kind(name) == "main"}
    if split_compressed and dcp > 1:
        dcp_set |= set(c._dst_compressed)
    c._dcp_owners = frozenset(dcp_set)
    c.draft_kv = with_draft

    staged_names = (
        list(c._dst_compressed)
        + list(main_layers)
        + [ring_owner, ple_owner]
    )
    c._src_owner = {name: idx for idx, name in enumerate(staged_names)}
    c.src_groups = [None] * len(staged_names)

    if routed:
        c.route = st.pd_route.RouteGeometry(
            tp=tp_size,
            dcp=dcp,
            dst_block=dst_block,
            src_block=src_block,
            ratio=ratio,
            ssm_rows_src=64 * tp_size,
            conv_rows_src=192,
            ssm_rows_dst=64,
        )
    else:
        c.route = None
    return c, staged_names, main_layers, ring_owner, ple_owner, span


def _populate_and_run_repack(
    c,
    staged_names,
    main_layers,
    ring_owner,
    ple_owner,
    *,
    num_tokens: int,
    skip_tokens: int = 0,
    draft_zero_until: int = 0,
    draft_cached_until: int = 0,
    fast: bool = False,
):
    rng = np.random.default_rng(1234 + c.rank.tp_rank)
    stage_rows_per_page = c.route.stage_rows if c.route is not None else c.src_block
    dst_block = c.dst_block
    dcp = c.rank.main_dcp
    span = 2 * c.ratio
    total_pairs = ( (num_tokens + c.ratio - 1) // c.ratio + 1 ) // 2

    # Allocate distinct staging pages per owner (page 0 stays all-zero null page).
    src_pages: dict[str, list[int]] = {}
    cursor = 1
    for name in staged_names:
        kind = st.owner_kind(name)
        if c.route is not None:
            src_pg_count = -(-num_tokens // c.src_block) if kind in ("main", "compressed") else 1
            need = st.pd_route.staging_pages(
                kind, num_tokens, src_pg_count, skip_tokens, c.route
            )
        else:
            need = max(1, -(-num_tokens // c.src_block))
        src_pages[name] = list(range(cursor, cursor + need))
        cursor += need

    staging = _carrier(cursor + 2, stage_rows_per_page)
    stage_flat = staging.reshape(-1, ROWS, LANES)

    # Logical reference keys per compressed owner: [total_pairs, ROWS, 128]
    comp_truth: dict[str, np.ndarray] = {}
    for idx, name in enumerate(c._dst_compressed):
        vals = rng.integers(1, 251, size=(total_pairs, ROWS, HALF), dtype=np.uint8)
        vals[:, 0, 0] = (idx + 17) & 0xFF
        comp_truth[name] = vals
        split = c._split_rank(name)
        if c.route is not None:
            all_p = np.arange(skip_tokens // span, total_pairs, dtype=np.int64)
            if split is not None and c.route.dcp > 1:
                # Producer routes ALL pairs for compressed keys; consumer selects owned
                pass
            s_all = st.pd_route.compressed_src_rows(
                num_tokens, skip_tokens, src_pages[name], c.route
            )
            for p_idx, s_row in zip(all_p, s_all):
                stage_flat[s_row, :, :HALF] = vals[p_idx]
        else:
            for p_idx in range(total_pairs):
                t = p_idx * span
                s_row = (
                    src_pages[name][t // c.src_block] * c.src_block
                    + (t % c.src_block) // span
                )
                stage_flat[s_row, :, :HALF] = vals[p_idx]

    # Main KV truth: [num_tokens, ROWS, LANES]
    main_truth: dict[str, np.ndarray] = {}
    for name in main_layers:
        kv = rng.integers(1, 251, size=(num_tokens, ROWS, LANES), dtype=np.uint8)
        main_truth[name] = kv
        if c.route is not None:
            t_owned = st.main_tokens_np(num_tokens, dst_block, c.rank, skip_tokens)
            s_rows = st.pd_route.main_src_rows(
                num_tokens, skip_tokens, c.rank.tp_rank, src_pages[name], c.route
            )
            for t_val, s_row in zip(t_owned, s_rows):
                stage_flat[s_row] = kv[t_val]
        else:
            for t_val in range(num_tokens):
                s_row = (
                    src_pages[name][t_val // c.src_block] * c.src_block
                    + t_val % c.src_block
                )
                stage_flat[s_row] = kv[t_val]

    # Ring & PLE truth across ALL 256 lanes (especially upper 128 lanes!)
    prefix_rows = c.route.prefix_rows if c.route is not None else min(c.src_block, dst_block)
    state_truth: dict[str, np.ndarray] = {}
    for name in (ring_owner, ple_owner):
        full = rng.integers(1, 251, size=(prefix_rows, ROWS, LANES), dtype=np.uint8)
        state_truth[name] = full
        if c.route is not None:
            s_rows = st.pd_route.prefix_src_rows(src_pages[name], c.route)
        else:
            s_rows = np.arange(prefix_rows) + src_pages[name][0] * c.src_block
        stage_flat[s_rows] = full

    # Allocate destination tables (page 0 is null page).
    dst_tables: list[list[int]] = []
    pool_cursor = 1
    for name in c._dst_owner:
        kind = st.owner_kind(name)
        if kind in ("ring", "ple"):
            pages = [pool_cursor]
            pool_cursor += 1
        elif kind == "compressed":
            any_split = any(m in c._dcp_owners for m in c._dst_compressed)
            d_eff = dcp if any_split else 1
            n_entries = max(1, -(-num_tokens // (d_eff * dst_block)))
            pages = list(range(pool_cursor, pool_cursor + n_entries))
            pool_cursor += n_entries
        else:
            d_eff = dcp if name in c._dcp_owners else 1
            n_entries = max(1, -(-num_tokens // (d_eff * dst_block)))
            pages = list(range(pool_cursor, pool_cursor + n_entries))
            pool_cursor += n_entries
        dst_tables.append(pages)

    pool = _carrier(pool_cursor + 2, dst_block)
    # Pre-populate pool (> page 0) with sentinel 0xEE on non-skipped pages so we
    # verify unpaired upper halves are cleanly zeroed and never stale!
    pool[1:] = 0xEE

    c.reservations = {77: src_pages}
    c.skips = {77: (skip_tokens, [0] * len(c.src_groups))}
    c._null_rows = (stage_rows_per_page, dst_block)

    with _temp_fast_admit(fast):
        c.__dict__.pop("_fast_admit", None)
        idx = c.indices(
            src_pages,
            dst_tables,
            num_tokens,
            skip_tokens=skip_tokens,
            first=[0] * len(c.src_groups),
            draft_zero_until=draft_zero_until,
            draft_cached_until=draft_cached_until,
        )
        chunk_size = 256
        if fast:
            raw_chunks = list(
                st.repack_chunks_packed(
                    *idx,
                    size=chunk_size,
                    gdn_pages=1,
                    copy_size=chunk_size,
                    null_rows=c._null_rows,
                )
            )
            chunks = [st.unpacked_chunk(ch) for ch in raw_chunks]
        else:
            chunks = list(
                st.repack_chunks(
                    *idx,
                    size=chunk_size,
                    gdn_pages=1,
                    copy_size=chunk_size,
                    null_rows=c._null_rows,
                )
            )

    fn = st.make_repack(
        src_block=c.src_block,
        dst_block=dst_block,
        src_gdn=None,
        dst_gdn=None,
        kv_head=c.rank.kv_head,
        v_head_start=0,
        channels=[0],
        write=_scatter,
    )
    out = jnp.asarray(pool)
    for chunk in chunks:
        out = fn(
            out,
            jnp.asarray(staging),
            *(jnp.asarray(v, dtype=jnp.int32) for v in chunk),
        )
    return (
        np.asarray(out).reshape(-1, ROWS, LANES),
        staging.reshape(-1, ROWS, LANES),
        dst_tables,
        comp_truth,
        main_truth,
        state_truth,
    )


def test_repack_128lane_tp8_dcp4_preserves_both_halves_and_whole_copies():
    for routed, fast, pack_main in (
        (False, False, False),
        (True, False, True),
        (True, True, True),
    ):
        for tp_rank in (0, 5):
            c, staged_names, main_layers, ring_owner, ple_owner, span = (
                _build_ck128_fixture(
                    tp_size=8,
                    tp_rank=tp_rank,
                    dcp=4,
                    split_compressed=True,
                    routed=routed,
                    with_draft=False,
                    pack_main=pack_main,
                )
            )
            num_tokens = 2600
            pool_rows, _, dst_tables, comp_truth, main_truth, state_truth = (
                _populate_and_run_repack(
                    c,
                    staged_names,
                    main_layers,
                    ring_owner,
                    ple_owner,
                    num_tokens=num_tokens,
                    fast=fast,
                )
            )
            b, dcp = c.dst_block, c.rank.main_dcp
            total_pairs = ((num_tokens + c.ratio - 1) // c.ratio + 1) // 2

            # Verify every compressed owner's 128-lane half (slots 0..7 in [0:128),
            # slots 8..11 in [128:256)), and verify unpaired slots 4..7 zero [128:256)!
            partner_at_dest = {
                dest: (m0, m1) for dest, m0, m1 in c._compressed_slot_pairs()
            }
            for name, (gi, offset) in c._dst_compressed.items():
                half = c._compressed_halves[name]
                lo, hi = half * HALF, (half + 1) * HALF
                table = dst_tables[gi]
                for p_idx in range(total_pairs):
                    t = p_idx * span
                    if (t // b) % dcp != tp_rank % dcp:
                        continue
                    row = table[t // (dcp * b)] * b + offset + (t % b) // span
                    np.testing.assert_array_equal(
                        pool_rows[row, :, lo:hi], comp_truth[name][p_idx]
                    )
                    _, m1 = partner_at_dest[(gi, offset)]
                    if m1 is None:
                        assert not pool_rows[row, :, HALF:].any()

            # Verify whole-row 256-lane copies (ring and PLE) kept upper 128 lanes!
            for state_name in (ring_owner, ple_owner):
                gi = c._dst_owner[state_name]
                base_row = dst_tables[gi][0] * b
                want = state_truth[state_name]
                np.testing.assert_array_equal(
                    pool_rows[base_row : base_row + len(want)], want
                )

            # Verify paired main KV if enabled.
            if pack_main:
                owner = main_layers[0]
                gi = c._dst_owner[owner]
                table = dst_tables[gi]
                h = c.rank.kv_head
                for t in range(num_tokens):
                    if (t // b) % dcp != tp_rank % dcp:
                        continue
                    row = table[t // (dcp * b)] * b + t % b
                    np.testing.assert_array_equal(
                        pool_rows[row, 0:2], main_truth[main_layers[0]][t, 2 * h : 2 * h + 2]
                    )
                    np.testing.assert_array_equal(
                        pool_rows[row, 2:4], main_truth[main_layers[1]][t, 2 * h : 2 * h + 2]
                    )


def test_repack_128lane_dp4_tp2_unsplit_and_draft_kv_gap():
    c, staged_names, main_layers, ring_owner, ple_owner, span = _build_ck128_fixture(
        tp_size=2,
        tp_rank=1,
        dcp=1,
        split_compressed=False,
        routed=True,
        with_draft=True,
        pack_main=False,
    )
    num_tokens = 3200
    skip_tokens = 2048
    draft_cached_until = 2304
    draft_zero_until = 2688
    pool_rows, _, dst_tables, comp_truth, _, _ = _populate_and_run_repack(
        c,
        staged_names,
        main_layers,
        ring_owner,
        ple_owner,
        num_tokens=num_tokens,
        skip_tokens=skip_tokens,
        draft_zero_until=draft_zero_until,
        draft_cached_until=draft_cached_until,
        fast=True,
    )
    b = c.dst_block
    target_slot4 = "model.layers.19.self_attn.compressed_k"
    draft_slot12 = "mtp.layers.0.self_attn.compressed_k"
    assert c._dst_compressed[target_slot4] == c._dst_compressed[draft_slot12]
    assert c._compressed_halves[target_slot4] == 0
    assert c._compressed_halves[draft_slot12] == 1

    gi, offset = c._dst_compressed[target_slot4]
    table = dst_tables[gi]
    total_pairs = ((num_tokens + c.ratio - 1) // c.ratio + 1) // 2
    for p_idx in range(skip_tokens // span, total_pairs):
        t = p_idx * span
        row = table[t // b] * b + offset + (t % b) // span
        # Slot 4 (target layer 19, half 0) is NEVER clobbered or zeroed!
        np.testing.assert_array_equal(
            pool_rows[row, :, :HALF], comp_truth[target_slot4][p_idx]
        )
        # Slot 12 (MTP draft, half 1) is zeroed strictly on [Dp, Hp) and landed outside!
        if draft_cached_until <= t < draft_zero_until:
            assert not pool_rows[row, :, HALF:].any()
        else:
            np.testing.assert_array_equal(
                pool_rows[row, :, HALF:], comp_truth[draft_slot12][p_idx]
            )
    assert c.last_draft_rows[1] > 0
    assert c.last_draft_cached > 0


def test_verify_split_keys_128lane_slices_512b_halves():
    c, staged_names, main_layers, ring_owner, ple_owner, _ = _build_ck128_fixture(
        tp_size=8,
        tp_rank=3,
        dcp=4,
        split_compressed=True,
        routed=True,
        with_draft=False,
        pack_main=False,
    )
    num_tokens = 2600
    pool_rows, stage_rows, dst_tables, _, _, _ = _populate_and_run_repack(
        c,
        staged_names,
        main_layers,
        ring_owner,
        ple_owner,
        num_tokens=num_tokens,
        fast=False,
    )

    def host_reader(p):
        return lambda s, d: (stage_rows[s], p[d])

    res = c.verify_split_keys(77, dst_tables, num_tokens, read_rows=host_reader(pool_rows))
    check_rows = c.split_key_check_rows(77, dst_tables, num_tokens)
    checked_names = [r[0] for r in check_rows]
    # Covers both half 0 (first & middle) and half 1 (last target owner, slot 11).
    assert c._compressed_halves[checked_names[0]] == 0
    assert c._compressed_halves[checked_names[-1]] == 1
    total_checked = sum(len(r[1]) for r in check_rows)
    assert res["mismatched"] == 0
    assert res["pairs"] == total_checked > 0
    assert res["pool_digest"] == res["staging_digest"]
    assert res["nonzero"] == total_checked
    assert res["control_equal"] == 0

    # Corrupting partner half [0:128) on a row shared with checked_names[-1] (slot 11,
    # half 1, sharing row_slot 3 with slot 3 which is NOT in checked_names) must NOT
    # trigger a false mismatch on slot 11; corrupting [128:256) MUST flag slot 11!
    last_name, _, last_dst = check_rows[-1]
    target_row = int(last_dst[0])

    partner_touched = pool_rows.copy()
    partner_touched[target_row, 0, 7] ^= 0xFF
    res_partner = c.verify_split_keys(
        77, dst_tables, num_tokens, read_rows=host_reader(partner_touched)
    )
    assert res_partner["by_owner"][last_name] == 0

    own_half_corrupted = pool_rows.copy()
    own_half_corrupted[target_row, 0, HALF + 7] ^= 0xFF
    res_bad = c.verify_split_keys(
        77, dst_tables, num_tokens, read_rows=host_reader(own_half_corrupted)
    )
    assert res_bad["mismatched"] == 1
    assert res_bad["by_owner"][last_name] == 1
    assert res_bad["by_owner"][checked_names[0]] == 0


def test_l2_unsupported_and_top_level_envs_registration():
    c, *_ = _build_ck128_fixture(
        tp_size=8,
        tp_rank=0,
        dcp=4,
        split_compressed=True,
        routed=True,
    )
    c.pool = _carrier(2, 512)
    c._l2_gdn = []
    reasons = c._l2_unsupported()
    assert any("QWEN4_EXP_PACK_COMPRESSED_K_128" in r for r in reasons)

    envs_src = (_SRC_ROOT / "vllm_torchtpu/envs.py").read_text()
    tree = ast.parse(envs_src)
    dict_keys: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if (
                    isinstance(t, ast.Name)
                    and t.id == "environment_variables"
                    and isinstance(node.value, ast.Dict)
                ):
                    for k in node.value.keys:
                        if isinstance(k, ast.Constant) and isinstance(k.value, str):
                            dict_keys.add(k.value)
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "environment_variables"
            and isinstance(node.value, ast.Dict)
        ):
            for k in node.value.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    dict_keys.add(k.value)
    assert "VLLM_TPU_GDN_DIRECT_SOLVE" in dict_keys
    assert "VLLM_TPU_QSA_PREFILL_ALIGN_DMA" in dict_keys


if __name__ == "__main__":
    test_compressed_destinations_128lane_16_slots_and_overflow()
    test_repack_128lane_tp8_dcp4_preserves_both_halves_and_whole_copies()
    test_repack_128lane_dp4_tp2_unsplit_and_draft_kv_gap()
    test_verify_split_keys_128lane_slices_512b_halves()
    test_l2_unsupported_and_top_level_envs_registration()
    print("ALL 5 test_qwen4_exp_pd_pack_compressed_128 tests PASSED!")
