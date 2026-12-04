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
"""CPU unit tests for HIX-KERN K3 (`kern_route.py`) and K8 (`recurrence.py`)."""

from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.core.modules.gdn import recurrence as gdn_rec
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


def test_k3_vec_list_equals_scalar_walk() -> None:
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


def test_k3_env_default_off_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(kr.KERN_ROUTE_VEC_ENV, raising=False)
    assert not kr.route_vec_enabled()

    monkeypatch.setenv(kr.KERN_ROUTE_VEC_ENV, "0")
    assert not kr.route_vec_enabled()

    monkeypatch.setenv(kr.KERN_ROUTE_VEC_ENV, "1")
    assert kr.route_vec_enabled()

    monkeypatch.setenv(kr.KERN_ROUTE_VEC_ENV, "bogus")
    with pytest.raises(ValueError, match=kr.KERN_ROUTE_VEC_ENV):
        kr.route_vec_enabled()


def test_k3_kern_route_vec_preconditions(monkeypatch: pytest.MonkeyPatch) -> None:
    def _make_emit(**mp_overrides: object) -> SimpleNamespace:
        mp_kw = dict(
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

    monkeypatch.delenv(kr.KERN_ROUTE_VEC_ENV, raising=False)
    assert not kr.kern_route_vec(_make_emit())

    monkeypatch.setenv(kr.KERN_ROUTE_VEC_ENV, "1")
    assert kr.kern_route_vec(_make_emit())

    for bad in (
        {"ECOPY": True},
        {"route_vec": True},
        {"dedup_vec": True},
        {"moe_tp": True},
        {"ER": 129},
    ):
        with pytest.raises(ValueError, match=kr.KERN_ROUTE_VEC_ENV):
            kr.kern_route_vec(_make_emit(**bad))


def test_k8_env_default_off_and_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(gdn_rec.KERN_REC_SKIP_ENV, raising=False)
    assert not gdn_rec.rec_skip_enabled()

    ctx_ok = SimpleNamespace(
        ex=SimpleNamespace(live_rows=1, VER=True),
        extra={"live_rows": jnp.ones((16,), jnp.int32)},
    )
    assert not gdn_rec._k8_rec_skip(ctx_ok)

    monkeypatch.setenv(gdn_rec.KERN_REC_SKIP_ENV, "1")
    assert gdn_rec.rec_skip_enabled()
    assert gdn_rec._k8_rec_skip(ctx_ok)

    # Requires live_rows == 1, VER == True, and "live_rows" in ctx.extra.
    assert not gdn_rec._k8_rec_skip(
        SimpleNamespace(ex=SimpleNamespace(live_rows=0, VER=True), extra=ctx_ok.extra)
    )
    assert not gdn_rec._k8_rec_skip(
        SimpleNamespace(ex=SimpleNamespace(live_rows=1, VER=False), extra=ctx_ok.extra)
    )
    assert not gdn_rec._k8_rec_skip(
        SimpleNamespace(ex=SimpleNamespace(live_rows=1, VER=True), extra={})
    )

    monkeypatch.setenv(gdn_rec.KERN_REC_SKIP_ENV, "invalid")
    with pytest.raises(ValueError, match=gdn_rec.KERN_REC_SKIP_ENV):
        gdn_rec.rec_skip_enabled()
