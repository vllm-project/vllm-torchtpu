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
"""fused_moe_gmm.combine_rs_applies predicts fused_moe_func's path: on every
config it admits, a trace with ``reduce_scatter=`` reaches the fused combine
reduce-scatter (it raises, never falls back, otherwise), across the one-hot
threshold, the dense-expert caps, the replica route cap and the combine
pieces (a refused step keeps the two-op chain, so only this direction can
fail a server). Traced abstractly (jax.eval_shape) with the TPU kernels
faked."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.collectives import combine_reduce_scatter as crs
from vllm_torchtpu.kernels.collectives import qar_reduce_scatter as qrs
from vllm_torchtpu.layers.core import fused_moe_gmm as fmg

F4, F8 = jnp.float4_e2m1fn, jnp.float8_e4m3fn
HID, FF, E, NATIVE, TOPK, KS = 512, 256, 6, 4, 4, 128
SDS = jax.ShapeDtypeStruct


@pytest.fixture
def fakes(monkeypatch):
    reached = []
    monkeypatch.setattr(
        fmg, "ragged_gather_v2", lambda hs, idx, _o, _c: jnp.take(hs, idx, axis=0)
    )

    def mlp(x, w1, w2, gs, *a, preferred_element_type=None, **kw):
        return jnp.zeros((x.shape[0], w2.shape[-1]), preferred_element_type)

    monkeypatch.setattr(fmg, "gmm_v2_mlp", mlp)

    def fused(x, pos, w, v, gs, act, ws, sc, rank, tab, *, topk, **kw):
        reached.append(gs.shape[0])
        return jnp.zeros((pos.shape[0] // topk // 8, x.shape[1]), jnp.bfloat16)

    monkeypatch.setattr(fmg.combine_rs, "combine_reduce_scatter", fused)
    monkeypatch.setattr(envs, "TPU_MOE_TC_COMBINE", True)
    monkeypatch.setattr(envs, "USE_MOE_SPARSE_CORE", True)
    return reached


def _trace(t, onehot, native):
    tab = np.zeros((6, 8), np.int32)
    tab[qrs.OWNER] = np.arange(8)
    args = (
        SDS((t, HID), jnp.bfloat16),
        SDS((E, HID, 2 * FF), F4),
        SDS((E, FF, HID), F4),
        SDS((E, HID // 128, 1, 2 * FF), jnp.float32),
        SDS((E, FF // 128, 1, HID), jnp.float32),
        None,
        None,
        SDS((t, TOPK), jnp.bfloat16),
        SDS((t, TOPK), jnp.int32),
        SDS((), jnp.int32),
    )

    def f(*a):
        return fmg.fused_moe_func.__wrapped__(
            *a,
            topk=TOPK,
            activation="silu",
            use_ep=True,
            use_sparse_core=True,
            onehot_moe_permute_threshold=onehot,
            shared_act=jnp.zeros((t, KS), jnp.bfloat16),
            shared_w=jnp.zeros((KS, HID), F8),
            shared_scale=jnp.ones((HID,), jnp.bfloat16),
            native_experts=native,
            reduce_scatter=crs.RowScatter.of(tab, 4),
            rs_rank=jnp.zeros((1,), jnp.int32),
        )

    return jax.eval_shape(f, *args)


@pytest.mark.parametrize(
    "t,onehot,native,pieces,dense_cap",
    list(
        itertools.product(
            (2048, 4096, 8192), (0, 2048, 16384), (None, NATIVE), (1, 2), (0, 4096)
        )
    ),
)
def test_gate_predicts_the_fused_path(
    fakes, monkeypatch, t, onehot, native, pieces, dense_cap
):
    monkeypatch.setattr(envs, "TPU_MOE_TC_COMBINE_PIECES", pieces)
    monkeypatch.setattr(envs, "ONEHOT_MOE_PERMUTE_THRESHOLD", onehot)
    monkeypatch.setattr(fmg, "_DENSE_EXPERT_THRESHOLD", dense_cap)
    if not fmg.combine_rs_applies(t, HID, TOPK, E, native, KS, F8, 4):
        return  # the layer keeps the two-op chain: safe whatever the path
    out = _trace(t, onehot, native)
    assert out.shape == (t // 8, HID)
    above_cap = t * TOPK > fmg.moe_replica_assign.MAX_ROUTES
    assert fakes == [native if native and above_cap else E]


def test_gate_admits_the_served_steps(fakes, monkeypatch):
    """The grid above is not vacuous: the served shape of it is admitted."""
    monkeypatch.setattr(envs, "TPU_MOE_TC_COMBINE_PIECES", 1)
    monkeypatch.setattr(envs, "ONEHOT_MOE_PERMUTE_THRESHOLD", 2048)
    monkeypatch.setattr(fmg, "_DENSE_EXPERT_THRESHOLD", 0)
    for t in (4096, 8192):
        assert fmg.combine_rs_applies(t, HID, TOPK, E, NATIVE, KS, F8, 4)
