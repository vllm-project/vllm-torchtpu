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
"""Where the batched RPA kernel admits native fp8 matmuls, and that the decode
kernel runs what it admits.

Native fp8 needs the fp8 matmul of the KV dtype on the MXU, so a chip without
fp8 matmuls, or without that dtype's (v6e has e5m2 x e5m2 only), is refused.
Each operand an admitted mode turns on enters its decode matmul in the KV
dtype, e4m3 or e5m2. The chip is selected with `on_chip`, which is part of
jit's trace key.
"""

from types import SimpleNamespace

import jax
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
import pytest

from tests.kernels.experimental.batched_rpa.rpa_test_utils import (
    on_chip,
    rpa_kernel_dots,
)
from vllm_torchtpu.kernels.experimental.batched_rpa import configs, wrapper

_ROW = configs.Fp8Operand.ROW


@pytest.fixture(autouse=True)
def quiet_wrapper(monkeypatch):
    monkeypatch.setattr(
        wrapper, "logger", SimpleNamespace(warning_once=lambda *args: None)
    )


def _serve(dtype_kv, native_fp8, **kwargs):
    return configs.ServingConfigs(
        num_seqs=16,
        page_size=128,
        total_q_tokens=64,
        num_page_indices=16 * 800,
        dtype_q=jnp.bfloat16,
        dtype_kv=dtype_kv,
        dtype_out=jnp.bfloat16,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        decode_query_size=4,
        native_fp8=native_fp8,
        **kwargs,
    )


def test_row_operands_run_on_an_e5m2_kv_cache():
    modes = configs.NativeFp8(qk=_ROW, pv=_ROW)
    assert _serve(jnp.float8_e5m2, modes).native_fp8 == modes


def _call(dtype_kv, native_fp8, *, tuned=False):
    """The jitted wrapper's call with a `dtype_kv` cache, and its abstract
    arguments: 4 q / 1 KV head of 256 (Qwen3.5's TP8 geometry), 4-token
    verify windows, 8 sequence slots of 32 pages of 128, the `native_fp8`
    modes, and with `tuned` the tuned tiles and the empty-MIXED skip."""
    tokens, num_seqs, pages_per_seq = 16, 8, 32
    kv_shape = wrapper.get_kv_cache_shape(
        num_seqs * pages_per_seq,
        128,
        1,
        256,
        dtype_kv,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
    )
    extra = {}
    if tuned:
        extra = dict(
            tile_options=configs.TileOptions(tuned_tiles=True), skip_empty_mixed=True
        )

    def call(*args):
        return wrapper.ragged_paged_attention(
            *args,
            sm_scale=1 / 16,
            k_scale=1.0,
            v_scale=1.0,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            decode_query_size=4,
            native_fp8=native_fp8,
            **extra,
        )

    spec = jax.ShapeDtypeStruct
    return call, (
        spec((tokens, 4, 256), jnp.bfloat16),
        spec((tokens, 1, 256), jnp.bfloat16),
        spec((tokens, 1, 256), jnp.bfloat16),
        spec(kv_shape, dtype_kv),
        spec((num_seqs,), jnp.int32),
        spec((num_seqs * pages_per_seq,), jnp.int32),
        spec((num_seqs + 1,), jnp.int32),
        spec((3,), jnp.int32),
    )


@pytest.mark.parametrize(
    ("device_kind", "admitted"), [("TPU7x", True), ("TPU v5e", False)]
)
def test_native_fp8_needs_fp8_matmuls_on_the_mxu(device_kind, admitted):
    call, args = _call(jnp.float8_e4m3fn, configs.NativeFp8(pv=_ROW))
    with on_chip(device_kind):
        if admitted:
            jax.make_jaxpr(call)(*args)
        else:
            with pytest.raises(ValueError, match="fp8 on the MXU"):
                jax.make_jaxpr(call)(*args)


def test_v6e_has_e5m2_but_not_e4m3_fp8_matmuls():
    """jax's chip info: v6e reports fp8 throughput (the same as its bf16)
    but supports fp8 matmuls of e5m2 x e5m2 only, not e4m3 x e4m3; TPU7x
    supports both."""
    v6e = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_V6E, 1)
    tpu7x = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    assert v6e.fp8_ops_per_second == v6e.bf16_ops_per_second > 0
    e4m3, e5m2 = jnp.float8_e4m3fn, jnp.float8_e5m2
    assert not v6e.is_matmul_supported(e4m3, e4m3)
    assert v6e.is_matmul_supported(e5m2, e5m2)
    assert tpu7x.is_matmul_supported(e4m3, e4m3)
    assert tpu7x.is_matmul_supported(e5m2, e5m2)


@pytest.mark.parametrize(
    ("device_kind", "dtype_kv", "admitted"),
    [
        pytest.param("TPU v6e", jnp.float8_e4m3fn, False, id="native_fp8-v6e-e4m3"),
        pytest.param("TPU v6e", jnp.float8_e5m2, True, id="native_fp8-v6e-e5m2"),
        pytest.param("TPU7x", jnp.float8_e5m2, True, id="native_fp8-tpu7x-e5m2"),
    ],
)
def test_native_fp8_needs_the_kv_dtypes_matmul_on_the_mxu(
    device_kind, dtype_kv, admitted
):
    """v6e reports fp8 compute but has no e4m3 x e4m3 matmul: native fp8
    with an e4m3 cache is refused there, and runs with an e5m2 cache on v6e
    and on TPU7x."""
    call, args = _call(dtype_kv, configs.NativeFp8(pv=_ROW))
    with on_chip(device_kind):
        if admitted:
            jax.make_jaxpr(call)(*args)
        else:
            dtype = jnp.dtype(dtype_kv)
            with pytest.raises(ValueError, match=f"{dtype} x {dtype} matmuls"):
                jax.make_jaxpr(call)(*args)


def _decode_matmul_lhs(dtype_kv, native_fp8):
    """The (dtype, rows) of the LHS of the DECODE kernel's QK and PV matmuls
    on TPU7x at the Qwen3.5 TP8 geometry (4 q / 1 KV head of 256, 4 query
    tokens a request, the tuned tiles). A matmul that contracts head_dim is QK
    (its LHS is q), the other is PV (its LHS is the softmax weights)."""
    call, args = _call(dtype_kv, native_fp8, tuned=True)
    with on_chip():
        dots = rpa_kernel_dots(call, *args, prefix="RPAd")
    lhs = {"qk": set(), "pv": set()}
    for eqn in dots:
        (contracting, _), _ = eqn.params["dimension_numbers"]
        aval = eqn.invars[0].aval
        kind = "qk" if aval.shape[contracting[0]] == 256 else "pv"
        lhs[kind].add((jnp.dtype(aval.dtype), aval.shape[-2]))
    return lhs


@pytest.mark.parametrize(
    ("dtype_kv", "native_fp8"),
    [
        pytest.param(jnp.float8_e4m3fn, configs.NativeFp8(pv=_ROW), id="e4m3-pv"),
        pytest.param(jnp.float8_e4m3fn, configs.NativeFp8(qk=_ROW), id="e4m3-qk"),
        pytest.param(
            jnp.float8_e4m3fn, configs.NativeFp8(qk=_ROW, pv=_ROW), id="e4m3-qk_pv"
        ),
        pytest.param(jnp.float8_e5m2, configs.NativeFp8(pv=_ROW), id="e5m2-pv"),
        pytest.param(
            jnp.float8_e5m2, configs.NativeFp8(qk=_ROW, pv=_ROW), id="e5m2-qk_pv"
        ),
        # Operands given by value: "off" is OFF, so q stays out of fp8.
        pytest.param(
            jnp.float8_e4m3fn,
            configs.NativeFp8(qk="off", pv="row"),
            id="e4m3-pv-by-value",
        ),
    ],
)
def test_the_decode_kernel_runs_each_native_operand_in_fp8(dtype_kv, native_fp8):
    """Each operand the modes turn on enters its DECODE matmul in the KV dtype
    (q for QK, the softmax weights for PV); an operand left off enters as in
    the dequantizing kernel. The TPU tests' error bounds alone do not show
    this: the dequantizing kernel is within them too."""
    off = _decode_matmul_lhs(dtype_kv, configs.NATIVE_FP8_OFF)
    got = _decode_matmul_lhs(dtype_kv, native_fp8)
    for kind, operand in (("qk", native_fp8.qk), ("pv", native_fp8.pv)):
        ((off_dtype, off_rows),) = off[kind]
        assert off_dtype != jnp.dtype(dtype_kv)
        if operand == configs.Fp8Operand.OFF:
            expected = {(off_dtype, off_rows)}
        else:
            expected = {(jnp.dtype(dtype_kv), off_rows)}
        assert got[kind] == expected, (kind, got)
