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
"""Unit, fullgraph/fast_dispatch, precompile, and TPU tests for mamba_read_offsets."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_torchtpu.compilation import fast_dispatch
from vllm_torchtpu.runner import mamba_read_offsets
from vllm_torchtpu.runner.tpu_runner import INVALID_TOKEN_ID, TPUModelRunner


def _make_runner(num_blocks: int = 16) -> MagicMock:
    runner = MagicMock(spec=TPUModelRunner)
    runner.mamba_slot_read_offsets = torch.zeros(num_blocks, dtype=torch.int32)
    runner._read_offset_num_reqs = {}
    runner._update_mamba_slot_read_offsets = (
        TPUModelRunner._update_mamba_slot_read_offsets.__get__(runner)
    )
    return runner


@pytest.mark.parametrize("num_reqs", [0, 1, 3, 5, 8])
def test_rows_past_live_count_are_masked_without_slicing(num_reqs: int) -> None:
    """Padding rows in next_tokens may contain non-invalid tokens and
    next_tokens may hold more rows than state slots; rows >= num_reqs
    must still produce offset 0."""
    runner = _make_runner(num_blocks=16)
    rows = 8
    state_indices = torch.arange(1, rows + 1, dtype=torch.int32)
    num_valid = torch.tensor([1, 2, 3, 4, 3, 2, 1, 4])
    cols = torch.arange(4).unsqueeze(0)
    next_tokens = torch.where(cols < num_valid.unsqueeze(1), 7, INVALID_TOKEN_ID).to(
        torch.int32
    )
    # Sampler bucket larger than state slot width.
    next_tokens = torch.cat([next_tokens, torch.full((4, 4), 7, dtype=torch.int32)])

    returned = runner._update_mamba_slot_read_offsets(
        [state_indices], next_tokens, num_reqs
    )

    expected_offsets = torch.zeros(rows, dtype=torch.int32)
    expected_offsets[:num_reqs] = (num_valid[:num_reqs] - 1).to(torch.int32)
    expected_table = torch.zeros(16, dtype=torch.int32)
    expected_table[1 : rows + 1] = expected_offsets
    assert returned is not None
    assert torch.equal(returned, expected_offsets)
    assert torch.equal(runner.mamba_slot_read_offsets, expected_table)


def test_next_tokens_shorter_than_slot_width_pads_with_invalid() -> None:
    """When next_tokens has fewer rows than the padded slot bucket, trailing
    rows receive offset 0 across every mamba group."""
    runner = _make_runner(num_blocks=16)
    group0 = torch.tensor([2, 3, 4, 5], dtype=torch.int32)
    group1 = torch.tensor([8, 9, 10, 11], dtype=torch.int32)
    next_tokens = torch.tensor(
        [[10, 11, 12], [20, 21, INVALID_TOKEN_ID]], dtype=torch.int32
    )

    returned = runner._update_mamba_slot_read_offsets([group0, group1], next_tokens, 2)

    assert returned is not None
    assert returned.tolist() == [2, 1, 0, 0]
    for block, expected in (
        (2, 2),
        (3, 1),
        (4, 0),
        (5, 0),
        (8, 2),
        (9, 1),
        (10, 0),
        (11, 0),
    ):
        assert int(runner.mamba_slot_read_offsets[block]) == expected


@pytest.mark.parametrize(
    ("next_tokens", "num_reqs", "match"),
    [
        (torch.zeros((4,), dtype=torch.int32), 1, "must be 2D"),
        (torch.zeros((4, 4), dtype=torch.int32), -1, "out of range"),
        (torch.zeros((8, 4), dtype=torch.int32), 5, "out of range"),
        (torch.zeros((2, 4), dtype=torch.int32), 3, "out of range"),
    ],
)
def test_invalid_inputs_fail_fast(
    next_tokens: torch.Tensor, num_reqs: int, match: str
) -> None:
    runner = _make_runner(num_blocks=16)
    indices = [torch.tensor([1, 2, 3, 4], dtype=torch.int32)]
    with pytest.raises(ValueError, match=match):
        runner._update_mamba_slot_read_offsets(indices, next_tokens, num_reqs)


def test_verify_and_clear_dispatch_compiled_on_tpu_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TPU-resident read_offsets dispatch through the compiled wrappers."""
    calls: list[str] = []
    fake_tpu_offsets = MagicMock()
    fake_tpu_offsets.device = SimpleNamespace(type="tpu")
    fake_tpu_offsets.dtype = torch.int32

    def fake_verify(read_offsets, next_tokens, num_reqs_t, groups):
        calls.append(f"verify:{len(groups)}:{tuple(num_reqs_t.shape)}")
        return torch.zeros(groups[0].shape[0], dtype=torch.int32)

    def fake_clear(read_offsets, groups):
        calls.append(f"clear:{len(groups)}")
        return torch.zeros(groups[0].shape[0], dtype=torch.int32)

    monkeypatch.setattr(
        mamba_read_offsets, "_update_read_offsets_verify_compiled", fake_verify
    )
    monkeypatch.setattr(mamba_read_offsets, "_clear_read_offsets_compiled", fake_clear)
    monkeypatch.setattr(
        mamba_read_offsets,
        "get_num_reqs_scalar",
        lambda _cache, n, _dev, dtype: torch.tensor(n, dtype=dtype),
    )

    runner = MagicMock(spec=TPUModelRunner)
    runner.mamba_slot_read_offsets = fake_tpu_offsets
    runner._read_offset_num_reqs = {}
    runner._update_mamba_slot_read_offsets = (
        TPUModelRunner._update_mamba_slot_read_offsets.__get__(runner)
    )
    g0 = torch.tensor([1, 2, 0, 0], dtype=torch.int32)
    g1 = torch.tensor([3, 4, 0, 0], dtype=torch.int32)
    runner._update_mamba_slot_read_offsets(
        [g0, g1], torch.zeros((4, 4), dtype=torch.int32), 2
    )
    runner._update_mamba_slot_read_offsets([g0, g1], None, 2)
    assert calls == ["verify:2:()", "clear:2"]


@pytest.mark.parametrize("num_groups", [1, 3])
@pytest.mark.parametrize("next_tokens_rows", [2, 8, 12])
def test_verify_and_clear_fullgraph_compile_and_fast_dispatch(
    num_groups: int, next_tokens_rows: int
) -> None:
    """Both bodies trace fullgraph with 1 Dynamo entry across varying num_reqs
    and dispatch directly through `fast_dispatch` with fresh group tuples."""
    width = 8
    num_blocks = 64
    base_groups = tuple(
        torch.tensor([1 + g * 10 + i for i in range(width)], dtype=torch.int32)
        for g in range(num_groups)
    )
    num_valid = torch.tensor([1, 2, 3, 4, 3, 2, 1, 4, 2, 3, 1, 4])[:next_tokens_rows]
    cols = torch.arange(4).unsqueeze(0)
    next_tokens = torch.where(cols < num_valid.unsqueeze(1), 7, INVALID_TOKEN_ID).to(
        torch.int32
    )

    torch._dynamo.reset()
    compiled_verify = fast_dispatch.wrap(
        torch.compile(
            mamba_read_offsets._update_read_offsets_verify_impl,
            backend="eager",
            fullgraph=True,
            dynamic=False,
        ),
        mamba_read_offsets._update_read_offsets_verify_impl,
    )
    compiled_clear = fast_dispatch.wrap(
        torch.compile(
            mamba_read_offsets._clear_read_offsets_impl,
            backend="eager",
            fullgraph=True,
            dynamic=False,
        ),
        mamba_read_offsets._clear_read_offsets_impl,
    )

    prev_fast = fast_dispatch._CONFIG["fast"]
    fast_dispatch.configure(True)
    try:
        cache: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}
        start_fast, start_slow = fast_dispatch._STATS[:]
        req_counts = [n for n in (0, 1, 3, width) if n <= next_tokens_rows]
        for idx, num_reqs in enumerate(req_counts):
            got_table = torch.full((num_blocks,), 9, dtype=torch.int32)
            ref_table = got_table.clone()
            groups_call = tuple(g.clone() for g in base_groups)
            num_reqs_t = mamba_read_offsets.get_num_reqs_scalar(
                cache, num_reqs, got_table.device, got_table.dtype
            )
            got_offsets = compiled_verify(
                got_table, next_tokens, num_reqs_t, groups_call
            )
            ref_offsets = mamba_read_offsets._update_read_offsets_verify_impl(
                ref_table, next_tokens, num_reqs_t, groups_call
            )
            assert torch.equal(got_offsets, ref_offsets)
            assert torch.equal(got_table, ref_table)
            entry_count = fast_dispatch._entry_count(
                mamba_read_offsets._update_read_offsets_verify_impl.__code__
            )
            assert entry_count == 1
            assert fast_dispatch._STATS[1] - start_slow == 1
            assert fast_dispatch._STATS[0] - start_fast == idx

        # Clear path: first call populates cache, second hits direct dispatch.
        clr_fast, clr_slow = fast_dispatch._STATS[:]
        for idx in range(2):
            got_table = torch.full((num_blocks,), 7, dtype=torch.int32)
            ref_table = got_table.clone()
            groups_call = tuple(g.clone() for g in base_groups)
            got_clr = compiled_clear(got_table, groups_call)
            ref_clr = mamba_read_offsets._clear_read_offsets_impl(
                ref_table, groups_call
            )
            assert torch.equal(got_clr, ref_clr)
            assert torch.equal(got_table, ref_table)
            assert fast_dispatch._STATS[1] - clr_slow == 1
            assert fast_dispatch._STATS[0] - clr_fast == idx
    finally:
        fast_dispatch.configure(prev_fast)


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_groups", [1, 3])
@pytest.mark.parametrize("next_tokens_rows", [2, 8, 12])
def test_verify_and_clear_compiled_on_tpu_matches_reference(
    num_groups: int, next_tokens_rows: int
) -> None:
    """Compiled verify and clear programs match eager on physical TPU across
    short, exact, and wide next_tokens shapes."""
    import torch_tpu  # noqa: F401

    width = 8
    num_blocks = 64
    device = torch.device("tpu")
    groups_cpu = tuple(
        torch.tensor([1 + g * 10 + i for i in range(width)], dtype=torch.int32)
        for g in range(num_groups)
    )
    groups_tpu = tuple(g.to(device) for g in groups_cpu)
    cols = torch.arange(4).unsqueeze(0)
    num_valid = torch.tensor([1, 2, 3, 4, 3, 2, 1, 4, 2, 3, 1, 4])[:next_tokens_rows]
    next_tokens_cpu = torch.where(
        cols < num_valid.unsqueeze(1), 7, INVALID_TOKEN_ID
    ).to(torch.int32)
    next_tokens_tpu = next_tokens_cpu.to(device)
    cache_cpu: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}
    cache_tpu: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}

    for num_reqs in [n for n in (0, 1, 3, width) if n <= next_tokens_rows]:
        tpu_table = torch.full((num_blocks,), 9, dtype=torch.int32, device=device)
        cpu_table = torch.full((num_blocks,), 9, dtype=torch.int32)
        num_reqs_tpu = mamba_read_offsets.get_num_reqs_scalar(
            cache_tpu, num_reqs, device, torch.int32
        )
        num_reqs_cpu = mamba_read_offsets.get_num_reqs_scalar(
            cache_cpu, num_reqs, torch.device("cpu"), torch.int32
        )
        got_off = mamba_read_offsets._update_read_offsets_verify_compiled(
            tpu_table, next_tokens_tpu, num_reqs_tpu, groups_tpu
        )
        ref_off = mamba_read_offsets._update_read_offsets_verify_impl(
            cpu_table, next_tokens_cpu, num_reqs_cpu, groups_cpu
        )
        assert torch.equal(got_off.cpu(), ref_off)
        assert torch.equal(tpu_table.cpu(), cpu_table)

    tpu_table = torch.full((num_blocks,), 7, dtype=torch.int32, device=device)
    cpu_table = torch.full((num_blocks,), 7, dtype=torch.int32)
    got_clr = mamba_read_offsets._clear_read_offsets_compiled(tpu_table, groups_tpu)
    ref_clr = mamba_read_offsets._clear_read_offsets_impl(cpu_table, groups_cpu)
    assert torch.equal(got_clr.cpu(), ref_clr)
    assert torch.equal(tpu_table.cpu(), cpu_table)


@pytest.mark.parametrize(
    ("unified", "has_mamba_state", "mamba_flags", "expected_groups"),
    [
        (False, True, [True, False, True], 1),
        (True, True, [False, True, True, True], 1),
        (True, False, [False, True, True, True], 3),
        (True, False, [False, False], 0),
    ],
)
def test_precompile_updates_warms_all_shapes_and_distinct_groups(
    monkeypatch: pytest.MonkeyPatch,
    unified: bool,
    has_mamba_state: bool,
    mamba_flags: list[bool],
    expected_groups: int,
) -> None:
    """Warmup covers both widths, distinct group tensors, int32 dtypes, and
    pre-populated 0-D num_reqs scalars."""
    cleared: list[tuple[int, int]] = []
    verified: list[tuple[int, int, tuple[int, int]]] = []

    def rec_clear(_off, groups):
        assert len({id(g) for g in groups}) == len(groups)
        assert all(g.dtype == torch.int32 for g in groups)
        cleared.append((len(groups), groups[0].shape[0]))

    def rec_verify(_off, nt, num_reqs_t, groups):
        assert len({id(g) for g in groups}) == len(groups)
        assert nt.dtype == torch.int32
        assert num_reqs_t.shape == ()
        assert num_reqs_t.dtype == torch.int32
        verified.append((len(groups), groups[0].shape[0], tuple(nt.shape)))

    monkeypatch.setattr(mamba_read_offsets, "_clear_read_offsets_compiled", rec_clear)
    monkeypatch.setattr(
        mamba_read_offsets, "_update_read_offsets_verify_compiled", rec_verify
    )
    monkeypatch.setattr(mamba_read_offsets, "synchronize_tensors", lambda *_a: None)

    runner = SimpleNamespace(
        is_pooling_model=False,
        _pp_is_last=True,
        mamba_slot_read_offsets=torch.zeros(32, dtype=torch.int32),
        _read_offset_num_reqs={},
        _unified_kv_layout=unified,
        _has_mamba_state=has_mamba_state,
        attn_groups=[
            [
                SimpleNamespace(
                    metadata_builders=[SimpleNamespace(is_mamba_group=flag)]
                )
                for flag in mamba_flags
            ]
        ],
        num_reqs_max_model_len=8,
        num_reqs_most_model_len=16,
        num_reqs_paddings=[8, 16],
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        _precompile_timed=lambda _label: nullcontext(),
    )
    mamba_read_offsets.precompile_updates(runner)

    if expected_groups == 0:
        assert cleared == []
        assert verified == []
        assert runner._read_offset_num_reqs == {}
        return
    assert cleared == [(expected_groups, 8), (expected_groups, 16)]
    assert verified == [
        (expected_groups, 8, (8, 4)),
        (expected_groups, 8, (16, 4)),
        (expected_groups, 16, (8, 4)),
        (expected_groups, 16, (16, 4)),
    ]
    assert len(runner._read_offset_num_reqs) == 17


@pytest.mark.parametrize(
    "overrides",
    [
        {"is_pooling_model": True},
        {"_pp_is_last": False},
        {"mamba_slot_read_offsets": None},
    ],
)
def test_precompile_updates_skips_inactive_stages(
    monkeypatch: pytest.MonkeyPatch, overrides: dict
) -> None:
    called = []
    monkeypatch.setattr(
        mamba_read_offsets, "_clear_read_offsets_compiled", lambda *a: called.append(a)
    )
    monkeypatch.setattr(
        mamba_read_offsets,
        "_update_read_offsets_verify_compiled",
        lambda *a: called.append(a),
    )
    attrs = {
        "is_pooling_model": False,
        "_pp_is_last": True,
        "mamba_slot_read_offsets": torch.zeros(16, dtype=torch.int32),
        "_read_offset_num_reqs": {},
        "_unified_kv_layout": False,
        "_has_mamba_state": True,
        "attn_groups": [],
        "num_reqs_max_model_len": 8,
        "num_reqs_most_model_len": None,
        "num_reqs_paddings": [8],
        "speculative_config": SimpleNamespace(num_speculative_tokens=3),
        "_precompile_timed": lambda _label: nullcontext(),
    }
    attrs.update(overrides)
    mamba_read_offsets.precompile_updates(SimpleNamespace(**attrs))
    assert called == []


def test_precompile_updates_without_spec_warms_clear_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleared: list[int] = []
    verified: list[int] = []
    monkeypatch.setattr(
        mamba_read_offsets,
        "_clear_read_offsets_compiled",
        lambda _off, groups: cleared.append(groups[0].shape[0]),
    )
    monkeypatch.setattr(
        mamba_read_offsets,
        "_update_read_offsets_verify_compiled",
        lambda *a: verified.append(1),
    )
    monkeypatch.setattr(mamba_read_offsets, "synchronize_tensors", lambda *_a: None)

    runner = SimpleNamespace(
        is_pooling_model=False,
        _pp_is_last=True,
        mamba_slot_read_offsets=torch.zeros(16, dtype=torch.int32),
        _read_offset_num_reqs={},
        _unified_kv_layout=False,
        _has_mamba_state=True,
        attn_groups=[],
        num_reqs_max_model_len=8,
        num_reqs_most_model_len=None,
        num_reqs_paddings=[8],
        speculative_config=None,
        _precompile_timed=lambda _label: nullcontext(),
    )
    mamba_read_offsets.precompile_updates(runner)
    assert cleared == [8]
    assert verified == []
    assert runner._read_offset_num_reqs == {}
