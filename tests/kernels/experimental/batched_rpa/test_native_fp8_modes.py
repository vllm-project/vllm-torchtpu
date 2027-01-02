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
"""Native fp8 modes of the batched RPA kernel: typed, validated, DECODE only.

A mode that cannot run raises instead of falling back to the dequantizing
kernel: native fp8 needs an fp8 KV cache, native QK cannot be combined with a
static q scale (that path already casts q to the KV dtype), and the
HEAD_ALONG_SUBLANE layout and per-token KV scales are refused until a TPU test
runs a native matmul with them.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.kernels.experimental.batched_rpa.batched_rpa_test_utils import on_chip
from vllm_torchtpu.kernels.experimental.batched_rpa import configs, flash_attention

_ROW = configs.Fp8Operand.ROW


def _serve(dtype_kv, native_fp8, kv_layout=configs.KVLayout.SEQ_ALONG_LANE, **kwargs):
    return configs.ServingConfigs(
        num_seqs=8,
        page_size=128,
        total_q_tokens=16,
        num_page_indices=64,
        dtype_q=jnp.bfloat16,
        dtype_kv=dtype_kv,
        dtype_out=jnp.bfloat16,
        kv_layout=kv_layout,
        native_fp8=native_fp8,
        **kwargs,
    )


@pytest.mark.parametrize(
    "native_fp8",
    [
        configs.NativeFp8(pv=_ROW),
        configs.NativeFp8(qk=_ROW),
        configs.NativeFp8(qk=_ROW, pv=_ROW),
    ],
)
def test_native_fp8_needs_an_fp8_kv_cache(native_fp8):
    with pytest.raises(ValueError, match="fp8 KV"):
        _serve(jnp.bfloat16, native_fp8)
    for dtype_kv in (jnp.float8_e4m3fn, jnp.float8_e5m2):
        assert _serve(dtype_kv, native_fp8).native_fp8 == native_fp8


def test_native_qk_rejects_a_static_q_scale():
    with pytest.raises(ValueError, match="static q scale"):
        _serve(jnp.float8_e4m3fn, configs.NativeFp8(qk=_ROW), scale_q=2.0)
    _serve(jnp.float8_e4m3fn, configs.NativeFp8(pv=_ROW), scale_q=2.0)


@pytest.mark.parametrize(
    "native_fp8", [configs.NativeFp8(pv=_ROW), configs.NativeFp8(qk=_ROW)]
)
def test_native_fp8_refuses_the_head_along_sublane_layout(native_fp8):
    """The HEAD_ALONG_SUBLANE layout's native QK and PV dots have no TPU test,
    so a mode is refused on that layout; with every operand off it runs."""
    head = configs.KVLayout.HEAD_ALONG_SUBLANE
    with pytest.raises(NotImplementedError, match="HEAD_ALONG_SUBLANE"):
        _serve(jnp.float8_e4m3fn, native_fp8, kv_layout=head)
    _serve(jnp.float8_e4m3fn, configs.NATIVE_FP8_OFF, kv_layout=head)


@pytest.mark.parametrize(
    "native_fp8", [configs.NativeFp8(pv=_ROW), configs.NativeFp8(qk=_ROW)]
)
def test_native_fp8_refuses_per_token_kv_scales(native_fp8):
    """The native QK's per-token k_scale multiply has no TPU test, so a mode
    is refused with per-token KV scales; with every operand off they run."""
    per_token = dict(per_token_scale=True, per_token_scale_dtype=jnp.float32)
    with pytest.raises(NotImplementedError, match="per-token"):
        _serve(jnp.float8_e4m3fn, native_fp8, **per_token)
    _serve(jnp.float8_e4m3fn, configs.NATIVE_FP8_OFF, **per_token)


def test_off_is_the_default_and_runs_on_any_kv_cache():
    serve = _serve(jnp.bfloat16, configs.NATIVE_FP8_OFF)
    assert serve.native_fp8 == configs.NativeFp8()
    assert not serve.native_fp8.any()


def test_operands_given_by_value_are_the_members():
    """`any()` and the kernel compare operands by identity, and a string
    equal to a member compares and hashes as that member: each operand is
    converted to its Fp8Operand, so "off" is OFF and an unknown name raises."""
    modes = configs.NativeFp8(qk="off", pv="row")
    assert modes.qk is configs.Fp8Operand.OFF
    assert modes.pv is configs.Fp8Operand.ROW
    assert modes == configs.NativeFp8(pv=_ROW)
    assert not configs.NativeFp8(qk="off", pv="off").any()
    with pytest.raises(ValueError):
        configs.NativeFp8(qk="split")


@pytest.mark.parametrize("mode", [configs.RpaCase.DECODE, configs.RpaCase.MIXED])
def test_modes_reach_the_decode_kernel_only(mode):
    native_fp8 = configs.NativeFp8(qk=_ROW, pv=_ROW)
    cfgs = configs.RpaConfigs(
        block=configs.BlockSizes(bq_sz=16, bq_c_sz=16, bkv_sz=256, batch_size=1),
        model=configs.ModelConfigs(
            num_q_heads=1, num_kv_heads=1, head_dim=256, mask_value=-1e9
        ),
        serve=_serve(jnp.float8_e4m3fn, native_fp8),
        mode=mode,
        vmem_limit_bytes=1 << 26,
    )
    expected = native_fp8 if mode == configs.RpaCase.DECODE else configs.NativeFp8()
    assert flash_attention._native_fp8(cfgs) == expected


def test_native_qk_scales_each_q_row_on_its_own():
    """A ROW native QK quantizes q with one scale per (token, head) row
    (quantize_block along head_dim), so a row a million times smaller than
    the others keeps fp8 precision: every row's largest score matches the
    f32 one to e4m3's rounding, where one scale for the whole tile would
    round the small row to zero."""
    rows, keys, head_dim = 8, 128, 256
    cfgs = configs.RpaConfigs(
        block=configs.BlockSizes(bq_sz=1, bq_c_sz=1, bkv_sz=keys, batch_size=1),
        model=configs.ModelConfigs(
            num_q_heads=rows, num_kv_heads=1, head_dim=head_dim, mask_value=-1e30
        ),
        serve=_serve(jnp.float8_e4m3fn, configs.NativeFp8(qk=_ROW)),
        mode=configs.RpaCase.DECODE,
        vmem_limit_bytes=1 << 26,
    )
    key_q, key_k = jax.random.split(jax.random.key(0))
    row_scale = jnp.where(jnp.arange(rows) == 0, 1e-6, 1.0)[:, None]
    q = (jax.random.normal(key_q, (rows, head_dim)) * row_scale).astype(jnp.bfloat16)
    # SEQ_ALONG_LANE K: [B, KV, head_dim, S].
    k = jax.random.normal(key_k, (1, 1, head_dim, keys)).astype(jnp.float8_e4m3fn)
    with on_chip():
        _, _, m_next, _, _, _ = flash_attention.flash_attention_qk_softmax(
            0,
            q[None, None],
            k,
            jnp.full((1, rows, 128), -jnp.inf, jnp.float32),
            jnp.zeros((1, rows, 128), jnp.float32),
            jnp.zeros((1, 1), jnp.int32),
            custom_mask=None,
            cfgs=cfgs,
            bq_start=0,
        )
    scores = q.astype(jnp.float32) @ k[0, 0].astype(jnp.float32)
    np.testing.assert_allclose(m_next[0, 0, :, 0], scores.max(axis=-1), rtol=0.1)
