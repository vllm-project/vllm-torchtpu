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
"""`relayout_rope_tables` re-materializes model-owned RoPE tables row-major."""

from unittest import mock

import torch

from vllm_torchtpu.runner import utils


class _Attention(torch.nn.Module):
    def __init__(self, table: torch.Tensor):
        super().__init__()
        self.register_buffer("_tpu_rope_cache", table, persistent=False)


def _relayout(
    model: torch.nn.Module, paired_rows: bool = False
) -> tuple[list[torch.Tensor], bool]:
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
        utils.relayout_rope_tables(model, paired_rows=paired_rows)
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


def test_non_2d_or_missing_tables_are_skipped():
    attention = _Attention(torch.randn(8))
    model = torch.nn.ModuleList([attention, torch.nn.Linear(2, 2)])
    seen, pinned = _relayout(model)
    assert seen == [] and not pinned
    assert attention._tpu_rope_cache.ndim == 1
    assert _relayout(object()) == ([], False)


def test_paired_rows_pack_two_rows_per_lane_row():
    table = torch.arange(7 * 64, dtype=torch.float32).view(7, 64)
    model = torch.nn.ModuleList([_Attention(table), _Attention(table)])
    _relayout(model, paired_rows=True)
    first, second = model
    assert first._tpu_rope_pairs is second._tpu_rope_pairs
    pairs = first._tpu_rope_pairs
    assert pairs.shape == (4, 128)
    assert torch.equal(pairs[0], torch.cat([table[0], table[1]]))
    # An odd table repeats its last row.
    assert torch.equal(pairs[3], torch.cat([table[6], table[6]]))
    unpaired = torch.nn.ModuleList([_Attention(table.clone())])
    _relayout(unpaired)
    assert not hasattr(unpaired[0], "_tpu_rope_pairs")
