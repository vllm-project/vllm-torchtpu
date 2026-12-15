# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`relayout_rope_tables` re-materializes model-owned RoPE tables row-major."""

from unittest import mock

import torch

from vllm_torchtpu.runner import utils
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


class _Attention(torch.nn.Module):
    def __init__(self, table: torch.Tensor):
        super().__init__()
        self.register_buffer("_tpu_rope_cache", table, persistent=False)


def _relayout(model: torch.nn.Module) -> tuple[list[torch.Tensor], bool]:
    """Runs `relayout_rope_tables` with a fake row-major copy.

    Returns the tensors handed to `_to_row_major` and whether the entry
    layout pin was installed.
    """
    seen: list[torch.Tensor] = []

    def fake_row_major(tensor: torch.Tensor) -> torch.Tensor:
        seen.append(tensor)
        return tensor.clone()

    with (
        mock.patch.object(utils, "_to_row_major", side_effect=fake_row_major),
        mock.patch.object(utils, "_install_entry_layout_pin") as pin,
    ):
        utils.relayout_rope_tables(model)
    return seen, pin.called


def test_shared_tables_relaid_once_and_still_shared():
    shared, other = torch.randn(8, 4), torch.randn(8, 4)
    model = torch.nn.ModuleList(
        [_Attention(shared), _Attention(shared), _Attention(other)]
    )
    seen, pinned = _relayout(model)
    assert [id(t) for t in seen] == [id(shared), id(other)]
    assert pinned
    first, second, third = (m._tpu_rope_cache for m in model)
    assert first is second and first is not shared and third is not other
    assert torch.equal(first, shared) and torch.equal(third, other)


class _Rotary(torch.nn.Module):
    def __init__(self, table: torch.Tensor):
        super().__init__()
        self.register_buffer("cos_sin_cache", table, persistent=False)


class _RotaryAttention(_Attention):
    """An attention whose own table is its rotary module's cache, as
    `compact_rope_caches` leaves it when max_model_len spans the cache."""

    def __init__(self, rotary: _Rotary):
        super().__init__(rotary.cos_sin_cache)
        self.rotary_emb = rotary


def test_a_table_reached_under_several_names_is_copied_once():
    """The rotary cache, the target's own table, a draft layer on the same
    rotary module and their paired rows: one row-major copy each."""
    rotary = _Rotary(torch.randn(8, 64))
    original = rotary.cos_sin_cache
    target = torch.nn.ModuleList([_RotaryAttention(rotary), _RotaryAttention(rotary)])
    seen: list[torch.Tensor] = []

    def fake_row_major(tensor: torch.Tensor) -> torch.Tensor:
        seen.append(tensor)
        return tensor.clone()

    with (
        mock.patch.object(utils, "_to_row_major", side_effect=fake_row_major),
        mock.patch.object(utils, "_install_entry_layout_pin"),
        mock.patch.object(utils, "RotaryEmbeddingBase", _Rotary),
        mock.patch.object(utils.envs, "TPU_ROPE_PAIRED_ROWS", True),
    ):
        copies = utils.RowMajorCopies()
        utils.relayout_rope_caches(target, copies)
        utils.relayout_rope_tables(target, copies)
        copies.release_originals()
        assert original not in copies
        # A draft built after the relayout reads the rotary module's copy.
        draft = torch.nn.ModuleList([_RotaryAttention(rotary)])
        utils.relayout_rope_tables(draft, copies)

    assert len(seen) == 2  # the cache, then its paired rows
    assert seen[0] is original
    copy = rotary.cos_sin_cache
    assert copy is not original and torch.equal(copy, original)
    for attention in (*target, *draft):
        assert attention._tpu_rope_cache is copy
        assert attention._tpu_rope_pairs is target[0]._tpu_rope_pairs
    assert torch.equal(target[0]._tpu_rope_pairs, utils._pair_rows(original))


def test_non_2d_or_missing_tables_are_skipped():
    attention = _Attention(torch.randn(8))
    model = torch.nn.ModuleList([attention, torch.nn.Linear(2, 2)])
    seen, pinned = _relayout(model)
    assert seen == [] and not pinned
    assert attention._tpu_rope_cache.ndim == 1


def _make_dummy_runner() -> TPUModelRunner:
    runner = TPUModelRunner.__new__(TPUModelRunner)
    runner.device_config = mock.MagicMock()
    runner.vllm_config = mock.MagicMock()
    runner.model_config = mock.MagicMock(
        quantization=None,
        hf_config=mock.MagicMock(architectures=[]),
    )
    runner.load_config = mock.MagicMock()
    runner.mesh = mock.MagicMock()
    runner.parallel_config = mock.MagicMock(pipeline_parallel_size=1)
    return runner


def test_relayout_draft_model_rope_tables():
    shared, other = torch.randn(8, 4), torch.randn(8, 4)
    draft_model = torch.nn.ModuleList(
        [_Attention(shared), _Attention(shared), _Attention(other)]
    )
    seen, pinned = _relayout(draft_model)
    assert [id(t) for t in seen] == [id(shared), id(other)]
    assert pinned
    first, second, third = (m._tpu_rope_cache for m in draft_model)
    assert first is second and first is not shared and third is not other
    assert torch.equal(first, shared) and torch.equal(third, other)


def test_runner_load_model_relayouts_draft_model_rope_tables():
    drafter = mock.MagicMock()
    draft_table = torch.randn(8, 4)
    draft_model = torch.nn.ModuleList([_Attention(draft_table)])
    drafter.draft_model = draft_model

    target_table = torch.randn(8, 4)
    target_model = torch.nn.ModuleList([_Attention(target_table)])

    runner = _make_dummy_runner()

    real_torch_device = torch.device

    def fake_torch_device(d):
        if d == "tpu":
            return real_torch_device("cpu")
        return real_torch_device(d)

    with (
        mock.patch("torch.device", side_effect=fake_torch_device),
        mock.patch.object(
            TPUModelRunner,
            "_is_async_drafter",
            new_callable=mock.PropertyMock,
            return_value=True,
        ),
        mock.patch.object(
            TPUModelRunner,
            "_async_drafter",
            new_callable=mock.PropertyMock,
            return_value=drafter,
        ),
        mock.patch("vllm_torchtpu.runner.tpu_runner.get_tpu_quantization_config"),
        mock.patch("vllm_torchtpu.runner.tpu_runner.get_model_loader") as mock_loader,
        mock.patch("vllm_torchtpu.runner.tpu_runner.validate_online_fp8"),
        mock.patch(
            "vllm_torchtpu.model_loader_patches.evict_loaded_weights_page_cache"
        ),
        mock.patch.object(runner, "_initialize_pallas_kernels"),
        mock.patch.object(
            utils, "relayout_rope_tables", wraps=utils.relayout_rope_tables
        ) as mock_relayout,
    ):
        mock_loader.return_value.load_model.return_value = target_model
        runner.load_model()

        drafter.load_model.assert_called_once_with(target_model)
        assert mock_relayout.call_count == 2
        mock_relayout.assert_has_calls(
            [mock.call(target_model, mock.ANY), mock.call(draft_model, mock.ANY)]
        )
