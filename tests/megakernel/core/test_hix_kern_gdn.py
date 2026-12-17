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
"""CPU unit tests for HIX-KERN K8 (`gdn/recurrence.py`)."""

from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp

from vllm_torchtpu.megakernel.core.exec_spec import Tiles
from vllm_torchtpu.megakernel.core.modules.gdn import recurrence as gdn_rec


def test_k8_tunable_default_off_and_gate() -> None:
    tiles_off = Tiles()
    tiles_on = Tiles().with_modules({"gdn": {"kern_rec_skip": True}})
    assert not tiles_off.module("gdn").kern_rec_skip
    assert tiles_on.module("gdn").kern_rec_skip

    extra = {"live_rows": jnp.ones((16,), jnp.int32)}
    ctx_off = SimpleNamespace(
        ex=SimpleNamespace(live_rows=1, VER=True, resolved_tiles=tiles_off),
        extra=extra,
    )
    assert not gdn_rec._k8_rec_skip(ctx_off)

    ctx_on = SimpleNamespace(
        ex=SimpleNamespace(live_rows=1, VER=True, resolved_tiles=tiles_on),
        extra=extra,
    )
    assert gdn_rec._k8_rec_skip(ctx_on)
    assert gdn_rec._k8_rec_skip(ctx_off, SimpleNamespace(kern_rec_skip=True))
    assert not gdn_rec._k8_rec_skip(ctx_on, SimpleNamespace(kern_rec_skip=False))

    # Requires live_rows == 1, VER == True, and "live_rows" in ctx.extra.
    assert not gdn_rec._k8_rec_skip(
        SimpleNamespace(
            ex=SimpleNamespace(live_rows=0, VER=True, resolved_tiles=tiles_on),
            extra=extra,
        )
    )
    assert not gdn_rec._k8_rec_skip(
        SimpleNamespace(
            ex=SimpleNamespace(live_rows=1, VER=False, resolved_tiles=tiles_on),
            extra=extra,
        )
    )
    assert not gdn_rec._k8_rec_skip(
        SimpleNamespace(
            ex=SimpleNamespace(live_rows=1, VER=True, resolved_tiles=tiles_on),
            extra={},
        )
    )
