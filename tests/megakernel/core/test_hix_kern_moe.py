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
"""CPU unit tests for vectorized EP hit-list construction (`moe/kern_route.py`)."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from tests.megakernel.core.megakernel_fakes import (
    TINY_TILES,
    FakeFFNModule,
    FakeGeometry,
    FakeMixerModule,
)
from vllm_torchtpu.megakernel.core.errors import MegakernelConfigError
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.core.modules.moe import kern_route as kr
from vllm_torchtpu.megakernel.core.modules.moe.params import (
    MoEDebug,
    MoETunables,
    derive_moe_params,
)
from vllm_torchtpu.megakernel.core.planner import plan
from vllm_torchtpu.megakernel.core.spec import LayerType, ModelSpec


def _ref_list(
    ids: np.ndarray, live: np.ndarray, me: int, ER: int, TOPK: int, B: int
) -> list[int]:
    seen: set[int] = set()
    order: list[int] = []
    live_experts: set[int] = set()
    for b in range(B):
        for k in range(TOPK):
            e = int(ids[b, k])
            if e // ER == me:
                if e not in seen:
                    order.append(e)
                if live[b]:
                    live_experts.add(e)
            seen.add(e)
    return [e for e in order if e in live_experts]


def test_vec_list_equals_scalar_walk() -> None:
    rng = np.random.default_rng(7)
    MR, TOPK, ER, B = 16, 10, 64, 16
    valid_tile = np.ones((MR, 128), np.int32)
    for t in range(400):
        me = int(rng.integers(0, 8))
        hot = rng.integers(0, 512, 24)
        ids = np.zeros((MR, 128), np.int32)
        for b in range(B):
            ids[b, :TOPK] = rng.choice(
                hot if rng.random() < 0.7 else np.arange(512), TOPK, replace=False
            )
        live = rng.random(MR) < (0.5 if t % 3 else 1.0)
        live_tile = np.broadcast_to(live[:, None], (MR, 128)).astype(np.int32)
        el, n = kr.vec_list(
            jnp.asarray(ids),
            jnp.asarray(live_tile),
            me,
            ER,
            TOPK,
            valid=jnp.asarray(valid_tile),
        )
        el_arr, n_val = np.asarray(el)[0], int(np.asarray(n)[0, 0])
        ref = _ref_list(ids, live, me, ER, TOPK, B)
        assert n_val == len(ref) and el_arr[:n_val].tolist() == ref, (
            t,
            me,
            n_val,
            el_arr[:n_val].tolist(),
            ref,
        )


def test_kern_route_vec_preconditions() -> None:
    base_tiles = dataclasses.replace(TINY_TILES, bank=512 << 10)
    dbg = MoEDebug()

    def _derive(
        *,
        E: int = 512,
        R: int = 8,
        B: int = 16,
        TOPK: int = 8,
        moe_tp: bool = False,
        e_slots: int = 0,
        tt: MoETunables | None = None,
    ):
        g = FakeGeometry(
            L=1,
            att_every=1,
            H=256,
            NH=max(2 * R, 2),
            NKV=R,
            I=128 * R,
            IS=128 * R,
            E=E,
            TOPK=TOPK,
            moe_tp=moe_tp,
            e_slots=e_slots,
        )
        ex = ExecSpec(R=R, B=B, T=1, tiles=base_tiles)
        ms = ModelSpec(
            "moe_kr",
            config=g,
            layer_type=LayerType("lt", slots=(FakeMixerModule(), FakeFFNModule())),
        )
        p = plan(ms, ex)
        return derive_moe_params(
            g,
            ex,
            p,
            tt if tt is not None else MoETunables(kern_route_vec=True),
            dbg,
            moe_tp=moe_tp,
            e_slots=e_slots,
            module_name="fake_moe",
        )

    mp_off = _derive(tt=MoETunables(kern_route_vec=False))
    mp_on = _derive(tt=MoETunables(kern_route_vec=True))
    assert not kr.kern_route_vec(SimpleNamespace(mp=mp_off))
    assert kr.kern_route_vec(SimpleNamespace(mp=mp_on))

    bad_cases = (
        {"e_slots": 72, "tt": MoETunables(kern_route_vec=True, route_vec=False)},
        {"e_slots": 72, "tt": MoETunables(kern_route_vec=True, route_vec=True)},
        {"tt": MoETunables(kern_route_vec=True, dedup_vec=True)},
        {"moe_tp": True},
        {"E": 256, "R": 1},
        {"B": 512, "TOPK": 8},
    )
    for bad in bad_cases:
        with pytest.raises(MegakernelConfigError, match="kern_route_vec"):
            _derive(**bad)
