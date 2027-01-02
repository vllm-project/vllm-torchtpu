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
"""The runner's padding write.

Every step writes the whole step's padding mask and valid count, the same
on every TP rank, so a path that reads every row never sees another rank's
real rows as padding.
"""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.layers.adapter.token_padding import TokenPaddingState
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

pytestmark = pytest.mark.cpu_test


def _padding_runner(max_tokens=1024):
    return SimpleNamespace(
        _token_padding_state=TokenPaddingState.create(
            max_tokens, device="cpu", track_valid_tokens=True
        ),
        pcp_manager=None,
        _last_non_pcp_local_num_tokens=None,
    )


def _mask(runner, rows):
    return runner._token_padding_state.get_local_padding_mask(rows).tolist()


@pytest.mark.parametrize("rows,valid", [(512, 300), (16, 5)])
def test_every_rank_gets_the_full_mask(rows, valid):
    """A step's explicit valid count gives the whole step's mask and count:
    rows [valid, rows) are padding, so a path that reads every row does not
    see other ranks' real rows as padding."""
    runner = _padding_runner()
    TPUModelRunner._token_padding_update(runner, rows, num_valid_tokens=valid)
    assert _mask(runner, rows) == [i >= valid for i in range(rows)]
    assert runner._token_padding_state.get_local_valid_tokens().item() == valid
