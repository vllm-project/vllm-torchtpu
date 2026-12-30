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
"""Which batched RPA kernels take the decode levers: the static fp8 operands
(`configs.Fp8Operand.STATIC`) and the base-2 decode softmax."""

import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.kernels.experimental.batched_rpa.batched_rpa_test_utils import on_chip
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs,
    flash_attention,
    wrapper,
)


def _serve(**kw):
    base = dict(
        num_seqs=8,
        page_size=128,
        total_q_tokens=64,
        num_page_indices=64,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        dtype_out=jnp.bfloat16,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
    )
    base.update(kw)
    return configs.ServingConfigs(**base)


def _cfgs(mode, soft_cap=None, **serve_kw):
    return SimpleNamespace(
        mode=mode,
        serve=_serve(**serve_kw),
        model=SimpleNamespace(soft_cap=soft_cap),
    )


DECODE, MIXED = configs.RpaCase.DECODE, configs.RpaCase.MIXED
PVS = configs.NativeFp8(pv=configs.Fp8Operand.STATIC)
PV = configs.NativeFp8(pv=configs.Fp8Operand.ROW)


@pytest.mark.parametrize(
    "mode, serve_kw, expected",
    [
        (DECODE, {"native_fp8": PVS}, True),
        (DECODE, {"native_fp8": PV}, False),
        (DECODE, {"native_fp8_prefill": PVS}, False),
        (MIXED, {"native_fp8_prefill": PVS}, True),
        (MIXED, {"native_fp8": PVS}, False),
    ],
)
def test_static_pv_per_kernel(mode, serve_kw, expected):
    assert flash_attention.static_pv(_cfgs(mode, **serve_kw)) is expected


@pytest.mark.parametrize(
    "mode, soft_cap, serve_kw, expected",
    [
        (DECODE, None, {"decode_exp2": True}, True),
        (DECODE, None, {}, False),
        (MIXED, None, {"decode_exp2": True}, False),
        (DECODE, 30.0, {"decode_exp2": True}, False),
        (DECODE, None, {"decode_exp2": True, "return_lse": True}, False),
    ],
)
def test_decode_exp2_gating(mode, soft_cap, serve_kw, expected):
    assert flash_attention.decode_exp2(_cfgs(mode, soft_cap, **serve_kw)) is expected


@pytest.mark.parametrize(
    "native_fp8", [configs.NATIVE_FP8_OFF, PVS], ids=["fp8-off", "pv-static"]
)
@pytest.mark.parametrize(
    ("head_dim", "sm_scale", "k_scale"),
    [(128, 128**-0.5, None), (256, 1 / 16, 0.75)],
    ids=["head-dim-128", "k-scale-0.75"],
)
def test_base2_softmax_scales_the_unfolded_scores(
    native_fp8, head_dim, sm_scale, k_scale
):
    """With decode_exp2 and no native fp8 QK, a scale that cannot be folded
    into q (sm_scale 1/sqrt(128), or k_scale 0.75) multiplies the f32 score
    tile, and log2(e) must multiply it too: the row max the base-2 softmax
    keeps is log2(e) times the scores', and its weights normalize to the
    base-e softmax of the scores."""
    rows, keys = 8, 256
    key_q, key_k = jax.random.split(jax.random.key(0))
    q = jax.random.normal(key_q, (1, 1, rows, head_dim)).astype(jnp.bfloat16)
    k = jax.random.normal(key_k, (1, 1, keys, head_dim)).astype(jnp.bfloat16)
    with on_chip():
        cfgs = configs.RpaConfigs(
            block=configs.BlockSizes(bq_sz=1, bq_c_sz=1, bkv_sz=keys, batch_size=1),
            model=configs.ModelConfigs(
                num_q_heads=rows,
                num_kv_heads=1,
                head_dim=head_dim,
                mask_value=-1e30,
                sm_scale=sm_scale,
            ),
            serve=_serve(
                dtype_out=jnp.float32,
                scale_k=k_scale,
                decode_exp2=True,
                native_fp8=native_fp8,
            ),
            mode=DECODE,
            vmem_limit_bytes=1 << 26,
        )
        assert flash_attention.decode_exp2(cfgs)
        assert flash_attention.q_folded_scale(cfgs) is None
        p, _, m_next, l_next, _, _ = flash_attention.flash_attention_qk_softmax(
            0,
            q,
            jnp.swapaxes(k, -1, -2),
            jnp.full((1, rows, 128), -jnp.inf, jnp.float32),
            jnp.zeros((1, rows, 128), jnp.float32),
            jnp.zeros((1, 1), jnp.int32),
            custom_mask=None,
            cfgs=cfgs,
            bq_start=0,
            k_scale=k_scale,
        )
    scores = jnp.einsum(
        "bkqh,bksh->bkqs", q.astype(jnp.float32), k.astype(jnp.float32)
    ) * (sm_scale * (1.0 if k_scale is None else k_scale))
    np.testing.assert_allclose(
        m_next[..., 0], math.log2(math.e) * scores.max(axis=-1), rtol=1e-5
    )
    np.testing.assert_allclose(
        p / l_next[..., :1], jax.nn.softmax(scores, axis=-1), atol=1e-5
    )


def test_base2_softmax_scales_a_folded_scale_of_one():
    """sm_scale 1 with no k_scale folds into q as a scale of exactly 1, and
    with decode_exp2 log2(e) must still multiply q: the base-2 row max is
    log2(e) times the scores'. The tolerance covers the bf16 rounding of
    log2(e) and of q times it."""
    rows, keys, head_dim = 8, 256, 128
    key_q, key_k = jax.random.split(jax.random.key(1))
    q = (jax.random.normal(key_q, (1, 1, rows, head_dim)) / 8).astype(jnp.bfloat16)
    k = jax.random.normal(key_k, (1, 1, keys, head_dim)).astype(jnp.bfloat16)
    with on_chip():
        cfgs = configs.RpaConfigs(
            block=configs.BlockSizes(bq_sz=1, bq_c_sz=1, bkv_sz=keys, batch_size=1),
            model=configs.ModelConfigs(
                num_q_heads=rows,
                num_kv_heads=1,
                head_dim=head_dim,
                mask_value=-1e30,
                sm_scale=1.0,
            ),
            serve=_serve(dtype_out=jnp.float32, decode_exp2=True),
            mode=DECODE,
            vmem_limit_bytes=1 << 26,
        )
        assert flash_attention.decode_exp2(cfgs)
        assert flash_attention.q_folded_scale(cfgs) == 1.0
        _, _, m_next, _, _, _ = flash_attention.flash_attention_qk_softmax(
            0,
            q,
            jnp.swapaxes(k, -1, -2),
            jnp.full((1, rows, 128), -jnp.inf, jnp.float32),
            jnp.zeros((1, rows, 128), jnp.float32),
            jnp.zeros((1, 1), jnp.int32),
            custom_mask=None,
            cfgs=cfgs,
            bq_start=0,
        )
    scores = jnp.einsum("bkqh,bksh->bkqs", q.astype(jnp.float32), k.astype(jnp.float32))
    np.testing.assert_allclose(
        m_next[..., 0], math.log2(math.e) * scores.max(axis=-1), rtol=2**-6
    )


@pytest.mark.parametrize("row_max", [-251.0, 2064.0])
def test_prescaled_weights_peak_at_p_scale_in_bfloat16(row_max):
    """With the base-2 softmax and the static fp8 PV, the scores and the m
    and l carries are bf16, the wrapper's default dtype_out for a bf16 q.
    The weights' cast to e4m3 (largest finite value 448) must stay finite,
    and each row's largest weight must be P_SCALE, up to bf16 exp2 (on CPU,
    XLA's bf16 exp2(8) is 252). At these row maxima, subtracting
    log2(P_SCALE) from the bf16 row max rounds it down by 1 or 8, which
    would make the largest weight exp2(9) or exp2(16)."""
    rows, keys, head_dim = 8, 256, 128
    with on_chip():
        cfgs = configs.RpaConfigs(
            block=configs.BlockSizes(bq_sz=1, bq_c_sz=1, bkv_sz=keys, batch_size=1),
            model=configs.ModelConfigs(
                num_q_heads=rows,
                num_kv_heads=1,
                head_dim=head_dim,
                mask_value=-1e30,
                # log2(e) * ln(2) == 1, so each score is q . k exactly.
                sm_scale=math.log(2.0),
            ),
            serve=_serve(decode_exp2=True, native_fp8=PVS),
            mode=DECODE,
            vmem_limit_bytes=1 << 26,
        )
        assert flash_attention.p_prescaled(cfgs)
        # q reads k's first channel, which holds row_max and smaller scores.
        q = jnp.zeros((1, 1, rows, head_dim), jnp.bfloat16).at[..., 0].set(1.0)
        scores = row_max - jnp.arange(keys, dtype=jnp.float32) % 7
        k = jnp.zeros((1, 1, keys, head_dim), jnp.bfloat16)
        k = k.at[..., 0].set(scores.astype(jnp.bfloat16))
        p, _, m_next, _, _, _ = flash_attention.flash_attention_qk_softmax(
            0,
            q,
            jnp.swapaxes(k, -1, -2),
            jnp.full((1, rows, 128), -jnp.inf, jnp.bfloat16),
            jnp.zeros((1, rows, 128), jnp.bfloat16),
            jnp.zeros((1, 1), jnp.int32),
            custom_mask=None,
            cfgs=cfgs,
            bq_start=0,
        )
    assert p.dtype == jnp.bfloat16
    np.testing.assert_array_equal(m_next[..., 0], row_max)
    assert jnp.isfinite(p.astype(jnp.float8_e4m3fn).astype(jnp.float32)).all()
    np.testing.assert_allclose(
        p.max(axis=-1).astype(jnp.float32), flash_attention.P_SCALE, rtol=2**-5
    )


def test_p_prescaled_needs_exp2_and_static_pv():
    both = _cfgs(DECODE, decode_exp2=True, native_fp8=PVS)
    assert flash_attention.p_prescaled(both)
    assert not flash_attention.p_prescaled(_cfgs(DECODE, native_fp8=PVS))
    assert not flash_attention.p_prescaled(_cfgs(DECODE, decode_exp2=True))


def _wrapper_serving_config(monkeypatch, **kwargs):
    """The ServingConfigs keyword arguments the wrapper resolves for one call."""

    class _Stop(Exception):
        pass

    seen = {}

    def fake_serving_configs(**kw):
        seen.update(kw)
        raise _Stop

    monkeypatch.setattr(wrapper.configs, "ServingConfigs", fake_serving_configs)
    q = jnp.zeros((8, 2, 128), jnp.bfloat16)
    with pytest.raises(_Stop):
        wrapper.ragged_paged_attention(
            q,
            jnp.zeros((8, 1, 128), jnp.bfloat16),
            jnp.zeros((8, 1, 128), jnp.bfloat16),
            jnp.zeros((4, 16, 2, 2, 128), jnp.bfloat16),
            jnp.zeros((2,), jnp.int32),
            jnp.zeros((8,), jnp.int32),
            jnp.zeros((3,), jnp.int32),
            jnp.zeros((3,), jnp.int32),
            vmem_limit_bytes=1 << 26,
            **kwargs,
        )
    return seen


def test_wrapper_defaults_are_off(monkeypatch):
    seen = _wrapper_serving_config(monkeypatch)
    assert seen["native_fp8"] == configs.NATIVE_FP8_OFF
    assert seen["native_fp8_prefill"] == configs.NATIVE_FP8_OFF
    assert seen["decode_exp2"] is False


def test_wrapper_accepts_static_decode_modes(monkeypatch):
    seen = _wrapper_serving_config(
        monkeypatch, native_fp8=PVS, native_fp8_prefill=PVS, decode_exp2=True
    )
    assert seen["native_fp8"] == PVS
    assert seen["native_fp8_prefill"] == PVS
    assert seen["decode_exp2"] is True


@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("soft_cap", [None, 30.0])
def test_exp2_dropped_for_an_lse_or_soft_cap_call_is_logged(
    monkeypatch, return_lse, soft_cap
):
    warnings = []
    monkeypatch.setattr(
        wrapper,
        "logger",
        SimpleNamespace(warning_once=lambda msg, *args: warnings.append(msg)),
    )
    _wrapper_serving_config(
        monkeypatch, decode_exp2=True, return_lse=return_lse, soft_cap=soft_cap
    )
    assert sum("LSE" in w for w in warnings) == int(return_lse), warnings
    assert sum("soft_cap" in w for w in warnings) == int(soft_cap is not None)
    assert all("decode_exp2" in w for w in warnings)
