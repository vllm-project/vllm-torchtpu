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
"""pp_stage3_staging_lease_blocks: the Stage-3 packed pools' bounded host
staging hints are capped, and a cap whose arena cannot hold one max-length
request is refused at registration (Raiden takes a transfer's slots at once
and refuses one larger than the arena; it does not cycle it)."""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
    _cap_stage3_lease_hints,
)
from vllm_torchtpu.platforms import pp_validation


def test_off_keeps_hints():
    hints = [4096, 4096, 1, 0]
    assert (
        _cap_stage3_lease_hints(
            hints, [True, False, False, True], cap=0, leases=4, request_pages=4096
        )
        == hints
    )


def test_caps_only_stage3_pools():
    out = _cap_stage3_lease_hints(
        [4096, 4096, 1, 0],
        [True, False, False, True],
        cap=1024,
        leases=4,
        request_pages=4096,
    )
    # Stage-3 pool capped; other pools and full-mirror (0) storages kept.
    assert out == [1024, 4096, 1, 0]


def test_arena_smaller_than_one_request_is_refused():
    # 4 leases x 512 = 2048 slots < 4096 pages of a max-length request:
    # Raiden would refuse that transfer, so the cap is refused up front.
    with pytest.raises(ValueError, match="max-length request"):
        _cap_stage3_lease_hints([4096], [True], cap=512, leases=4, request_pages=4096)


def test_arena_exactly_one_request_is_accepted():
    assert _cap_stage3_lease_hints(
        [4096], [True], cap=1024, leases=4, request_pages=4096
    ) == [1024]


def test_unregistered_architecture_has_no_cap():
    cfg = SimpleNamespace(model_config=SimpleNamespace(architectures=["Nope"]))
    assert pp_validation.pp_stage3_staging_lease_blocks(cfg) == 0


def test_registered_predicate_value(monkeypatch):
    monkeypatch.setitem(
        pp_validation._PP_STAGE3_LEASE_BLOCKS,
        "Fake",
        "tests.distributed.test_stage3_lease_cap:_fake_cap",
    )
    cfg = SimpleNamespace(model_config=SimpleNamespace(architectures=["Fake"]))
    assert pp_validation.pp_stage3_staging_lease_blocks(cfg) == 2048


def _fake_cap(vllm_config):
    return 2048
