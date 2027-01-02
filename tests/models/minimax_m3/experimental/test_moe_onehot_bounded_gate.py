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
"""TPU_MOE_ONEHOT_BOUNDED_SUBLANE_TOKENS: the bounded one-hot kernels' shape
gate admits the sublane-tiled decode buckets only with the key on."""

import pytest

pytest.importorskip("jax")

from vllm_torchtpu.models.minimax_m3.experimental import envs  # noqa: E402
from vllm_torchtpu.models.minimax_m3.experimental.kernels.megablox import (
    moe_onehot_bounded as mob,  # noqa: E402,
)

HIDDEN, TOPK = 6144, 8


@pytest.mark.parametrize(
    "tokens,off,on",
    [
        (256, True, True),
        (384, True, True),
        (320, False, True),
        (416, False, True),
        (192, False, False),
        (328, False, False),
    ],
)
def test_gate(monkeypatch, tokens, off, on):
    monkeypatch.setattr(mob, "_col_chunk", lambda *a: 128)
    for flag, want in ((False, off), (True, on)):
        monkeypatch.setattr(
            envs, "TPU_MOE_ONEHOT_BOUNDED_SUBLANE_TOKENS", flag, raising=False
        )
        assert mob.can_use_bounded_onehot(tokens, tokens * TOPK, HIDDEN) is want


@pytest.mark.parametrize("tokens", [256, 320])
def test_kernels_compile_for_tpu7x(monkeypatch, tokens):
    """Mosaic lowering of both kernels (traced pipeline grid, capped prefix
    branches, stale-row mask) at the served hidden size and top-k, for a
    lane-aligned and a sublane-tiled (320-token) decode bucket (deviceless
    AOT compile; numerics on hardware stay with the tpu_test lane)."""
    import jax.numpy as jnp

    from tests.models.minimax_m3.experimental.tpu7x_aot import compile_for_tpu7x
    from vllm_torchtpu.models.minimax_m3.experimental import settings

    monkeypatch.setitem(settings.ACTIVE, "TPU_MOE_ONEHOT_BOUNDED_SUBLANE_TOKENS", "1")
    slots = tokens * TOPK
    permute = compile_for_tpu7x(
        mob.bounded_onehot_permute,
        ((tokens, HIDDEN), jnp.bfloat16),
        ((slots,), jnp.int32),
        ((1,), jnp.int32),
    )
    assert permute.out_info.shape == (slots, HIDDEN)
    combine = compile_for_tpu7x(
        mob.bounded_onehot_combine,
        ((slots, HIDDEN), jnp.bfloat16),
        ((slots,), jnp.int32),
        ((tokens, TOPK), jnp.bfloat16),
        ((1,), jnp.int32),
    )
    assert combine.out_info.shape == (tokens, HIDDEN)
