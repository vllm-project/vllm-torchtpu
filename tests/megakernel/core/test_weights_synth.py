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
"""Direct CPU unit tests for `vllm_torchtpu.megakernel.core.weights.synthetic`."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.megakernel.core.megakernel_fakes import TINY_TILES
from vllm_torchtpu.megakernel.core import planner
from vllm_torchtpu.megakernel.core.errors import MegakernelConfigError
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.core.geometry import ModelGeometry
from vllm_torchtpu.megakernel.core.model_def import Every, FromHF, ModelDef, Schedule
from vllm_torchtpu.megakernel.core.modules import GDN, GQA, MoE, Norm
from vllm_torchtpu.megakernel.core.ops import BF16, I32
from vllm_torchtpu.megakernel.core.pool.config import (
    POOL_STATE_NAME,
    CacheExec,
    resolved_max_pages_per_seq,
)
from vllm_torchtpu.megakernel.core.weights.synthetic import random_inputs


class _TinyHybridSynthModel(ModelDef):
    """Minimal hybrid (`GDN` + `GQA` + `MoE`) `ModelDef` for `random_inputs` tests."""

    name = "test_tiny_hybrid_synth"
    default_hf_config = {
        "num_hidden_layers": 2,
        "hidden_size": 256,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "rope_theta": 500_000.0,
        "partial_rotary_factor": 0.25,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "num_experts": 128,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 128,
        "shared_expert_intermediate_size": 256,
        "rms_norm_eps": 1e-6,
    }
    geometry = FromHF(
        hidden=("hidden_size", 256),
        layers=("num_hidden_layers", 2),
        eps=("rms_norm_eps", 1e-6),
    )
    schedule = Schedule(
        mixer=Every(2, GQA.bind("self_attn"), rest=GDN.bind("linear_attn")),
        ffn=MoE.bind("mlp", moe_tp=False),
        pre_norm=Norm.bind(
            "input_layernorm", zero_centered=True, small_field="in_norm"
        ),
        post_norm=Norm.bind(
            "post_attention_layernorm", zero_centered=True, small_field="post_norm"
        ),
    )
    final_norm = Norm.bind("model.norm", zero_centered=True)


def _tiny_tiles():
    return dataclasses.replace(TINY_TILES, bank=512 << 10).with_modules(
        {"gqa": {"kv_blk": 128, "nkv": 2}}
    )


def test_random_inputs_shapes_dtypes_and_seed_determinism():
    """`random_inputs` produces planner-consistent shapes/dtypes and is deterministic
    for a given PRNG seed."""
    R, B, T, ctx = 2, 4, 1, 128
    g = _TinyHybridSynthModel.derive_geometry()
    ex = ExecSpec(B=B, T=T, R=R, ctx=ctx, stack_e=True, tiles=_tiny_tiles())
    ms = _TinyHybridSynthModel.to_model_spec(g, R=R)
    p = planner.plan(ms, ex)
    wsh = planner.weight_shapes(ms, ex, p)

    pos_a, hid_a, w_a, st_a = random_inputs(jax.random.PRNGKey(123), g, ex)
    pos_b, hid_b, w_b, st_b = random_inputs(jax.random.PRNGKey(123), g, ex)
    _, hid_c, w_c, _ = random_inputs(jax.random.PRNGKey(124), g, ex)

    # Shapes, dtypes, and value sanity.
    assert pos_a.shape == (B,)
    assert jnp.dtype(pos_a.dtype) == jnp.dtype(I32)
    assert bool(jnp.all((pos_a >= 0) & (pos_a < ctx)))

    assert hid_a.shape == (R * ex.M, int(g.H))
    assert jnp.dtype(hid_a.dtype) == jnp.dtype(BF16)
    assert bool(jnp.all(jnp.isfinite(hid_a)))
    assert float(jnp.max(jnp.abs(hid_a))) > 0.0

    assert set(w_a.keys()) == set(wsh.keys())
    for k, (sh, dt) in wsh.items():
        assert w_a[k].shape == (R, *sh), (k, w_a[k].shape, (R, *sh))
        assert jnp.dtype(w_a[k].dtype) == jnp.dtype(dt), (k, w_a[k].dtype, dt)

    assert {"kc", "vc", "conv", "rec"} <= set(st_a.keys())

    # Determinism with identical seed (bitwise equal) vs different seed (distinct).
    np.testing.assert_array_equal(np.asarray(pos_a), np.asarray(pos_b))
    np.testing.assert_array_equal(
        np.asarray(hid_a).view(np.uint16), np.asarray(hid_b).view(np.uint16)
    )
    for k in w_a:
        np.testing.assert_array_equal(
            np.asarray(w_a[k]).view(np.uint8), np.asarray(w_b[k]).view(np.uint8)
        )
    for k in st_a:
        np.testing.assert_array_equal(
            np.asarray(st_a[k]).view(np.uint8), np.asarray(st_b[k]).view(np.uint8)
        )
    assert not np.array_equal(
        np.asarray(hid_a).view(np.uint16), np.asarray(hid_c).view(np.uint16)
    )
    assert not np.array_equal(
        np.asarray(w_a["e13"]).view(np.uint8), np.asarray(w_c["e13"]).view(np.uint8)
    )


def test_random_inputs_paged_kv_verify_mode_and_missing_model_def():
    """`random_inputs` builds paged raw pools for `paged_kv=True` (`T=2`), accepts a
    `ModelDef` class directly, and rejects a bare geometry without `_model_def`."""
    R, B, T, ctx = 2, 4, 2, 256
    ex_paged = ExecSpec(
        B=B,
        T=T,
        R=R,
        ctx=ctx,
        stack_e=True,
        tiles=_tiny_tiles(),
        cache=CacheExec(paged_kv=True, num_pages=64),
    )

    # Passing the `ModelDef` class directly derives its default geometry and builds
    # default paged raw pools + `page_table`.
    pos, hid, w_mk, st_mk = random_inputs(
        jax.random.PRNGKey(7), _TinyHybridSynthModel, ex_paged
    )
    assert pos.shape == (B,)
    assert int(pos[1]) == int(pos[0]) + 1
    assert hid.shape == (R * ex_paged.M, 256)
    assert POOL_STATE_NAME in st_mk and "page_table" in st_mk
    raw_pools = st_mk[POOL_STATE_NAME]
    assert isinstance(raw_pools, tuple) and len(raw_pools) == 1
    assert st_mk["page_table"].shape == (
        R * ex_paged.NS,
        resolved_max_pages_per_seq(ex_paged),
    )
    assert "final_norm" in w_mk

    # Bare `ModelGeometry` without `_model_def` and `model_def=None` is rejected.
    bare_geom = ModelGeometry(
        L=2,
        att_every=2,
        H=256,
        NH=2,
        NKV=2,
        HD=256,
        ROT=64,
        KH=2,
        VH=2,
        KD=128,
        VD=128,
        E=128,
        TOPK=2,
        I=128,
        IS=256,
        moe_tp=False,
    )
    with pytest.raises(MegakernelConfigError, match="A ModelDef is required"):
        random_inputs(jax.random.PRNGKey(8), bare_geom, ex_paged)
