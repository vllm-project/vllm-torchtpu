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
"""The shared runner features the runner steps read, as main has them: off.

`vllm_torchtpu.model_features` (#3990 and the runner PRs stacked on it) is
not on main yet, and neither is the runner code behind its fields. Until it
is, `runner/steps.py` reads the fields it uses here: each is False, the
value main's runner gives, so the steps take the paths main's runner
supports. Once those PRs are on main, steps.py reads
`vllm_torchtpu.model_features` again and this module goes away.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SharedFeatures:
    """The `vllm_torchtpu.model_features.SharedFeatures` fields the runner
    steps read, each at its default (off)."""

    # The post-verify read offsets in one program (#2605). Its three branches
    # in steps.py also call the runner's `_num_reqs_tensor`, which #2609 adds:
    # this stays False until both are on main.
    fused_read_offset_update: bool = False
    # Reuse unchanged sampling-parameter uploads (#2609).
    sampling_params_reuse: bool = False
    # Memoize the padded sampling parameters (#4076).
    sampling_params_memo: bool = False
    # Warm the spec-decode logits lengths (#4079).
    warm_spec_logits_lengths: bool = False


_current = SharedFeatures()


def current() -> SharedFeatures:
    """The features in effect: all off."""
    return _current
