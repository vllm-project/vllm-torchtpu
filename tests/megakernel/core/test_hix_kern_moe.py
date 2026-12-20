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

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.core.errors import MegakernelConfigError
from vllm_torchtpu.megakernel.core.modules.moe import kern_route as kr


def _ref_list(
    ids: np.ndarray, live: np.ndarray, me: int, ER: int, TOPK: int, B: int
) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for b in range(B):
        for k in range(TOPK):
            e = int(ids[b, k])
            if not live[b]:
                continue
            if e // ER == me and e not in seen:
                out.append(e)
            seen.add(e)
    return out


def test_vec_list_equals_scalar_walk() -> None:
    rng = np.random.default_rng(7)
    MR, TOPK, ER, B = 16, 10, 64, 16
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
        el, n = kr.vec_list(jnp.asarray(ids), jnp.asarray(live_tile), me, ER, TOPK)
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
    def _make_emit(**mp_overrides: object) -> SimpleNamespace:
        mp_kw: dict[str, object] = dict(
            kern_route_vec=False,
            ECOPY=False,
            route_vec=False,
            dedup_vec=False,
            moe_tp=False,
            ER=64,
            TOPK=10,
        )
        mp_kw.update(mp_overrides)
        return SimpleNamespace(
            mp=SimpleNamespace(**mp_kw),
            ex=SimpleNamespace(B=16, MR=16),
        )

    assert not kr.kern_route_vec(_make_emit())
    assert kr.kern_route_vec(_make_emit(kern_route_vec=True))

    for bad in (
        {"ECOPY": True},
        {"route_vec": True},
        {"dedup_vec": True},
        {"moe_tp": True},
        {"ER": 129},
    ):
        with pytest.raises(MegakernelConfigError, match="kern_route_vec"):
            kr.kern_route_vec(_make_emit(kern_route_vec=True, **bad))
