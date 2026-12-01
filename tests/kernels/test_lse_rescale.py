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
"""Pallas `lse_rescale_head_major` and `lse_rescale_quantize` vs the XLA
expressions they replace, and the VMEM limit `lse_rescale_head_major` asks for
with `right_size` off and on (TPU_LSE_RESCALE_RIGHT_SIZE is read at the call
site; test_lse_rescale_call_sites.py covers that)."""

import json
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import lse_rescale
from vllm_torchtpu.kernels.lse_rescale import (
    LSE_RESCALE_RIGHT_SIZE_TOKENS,
    lse_rescale_head_major,
    lse_rescale_quantize,
)
from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor


def _reference(output, lse, merged_lse, out_dtype):
    weight = jnp.exp(lse - merged_lse)[..., None]
    weighted = jnp.where(weight > 0, output.astype(jnp.float32) * weight, 0.0)
    return jnp.swapaxes(weighted.astype(out_dtype), 0, 1)


def _partial(tokens, heads, dim, ranks=4):
    """Rank 0's partial, lse and the merged lse. Rank 0 owns none of every
    third token: its lse is -inf there and its partial NaN."""
    rng = np.random.default_rng(tokens * heads + dim)
    output = rng.standard_normal((tokens, heads, dim)).astype(np.float32)
    lses = (rng.standard_normal((ranks, tokens, heads)) * 4).astype(np.float32)
    empty = np.arange(tokens) % 3 == 0
    lses[0, empty] = -np.inf
    output[empty] = np.nan
    merged = jax.nn.logsumexp(jnp.asarray(lses), axis=0)
    return jnp.asarray(output, jnp.bfloat16), jnp.asarray(lses[0]), merged


_TOKENS = [1, 4, 15, 16, 64, 80, 200, 4096]


# right_size only changes the limit at the table's token counts, so it is run there.
@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "right_size,tokens",
    [(False, t) for t in _TOKENS] + [(True, t) for t in LSE_RESCALE_RIGHT_SIZE_TOKENS],
)
@pytest.mark.parametrize("out_dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("heads,dim", [(64, 512), (16, 128), (8, 128), (4, 64)])
def test_matches_reference(tokens, heads, dim, out_dtype, right_size):
    output, lse, merged = _partial(tokens, heads, dim)
    got = lse_rescale_head_major(output, lse, merged, out_dtype, right_size)
    got = np.asarray(got, np.float32)
    want = np.asarray(_reference(output, lse, merged, out_dtype), np.float32)
    assert got.shape == (heads, tokens, dim)
    assert not np.isnan(got).any()
    # Mosaic's exp and XLA's differ by an ulp; bf16 can round either way.
    rtol = 1e-2 if out_dtype == "bfloat16" else 1e-5
    np.testing.assert_allclose(got, want, rtol=rtol, atol=1e-6)


@pytest.mark.tpu_test
@pytest.mark.parametrize("heads,dim", [(64, 256), (8, 128)])
@pytest.mark.parametrize("tokens", [1, 200, 2304, 4096])
def test_quantized_matches_reference(tokens, heads, dim):
    output, lse, merged = _partial(tokens, heads, dim)
    head_major = jnp.swapaxes(output, 0, 1)
    chunk = 1024
    q, scale = [], []
    for start in range(0, tokens, chunk):
        stop = min(start + chunk, tokens)
        q_c, s_c = lse_rescale_quantize(
            head_major, lse[start:stop], merged[start:stop], start, "float8_e4m3fn"
        )
        assert q_c.shape == (stop - start, heads * dim)
        assert s_c.shape == (stop - start, 1)
        q.append(q_c)
        scale.append(s_c)
    q, scale = jnp.concatenate(q), jnp.concatenate(scale)
    # The weighted partial, quantized per token as XLA's quantized matmul does.
    weighted = jnp.swapaxes(_reference(output, lse, merged, "float32"), 0, 1)
    want_q, want_scale = quantize_tensor(
        weighted.reshape(tokens, -1), jnp.float8_e4m3fn
    )
    np.testing.assert_allclose(scale, want_scale, rtol=1e-6)
    got = np.asarray(q.astype(jnp.float32) * scale)
    want = np.asarray(want_q.astype(jnp.float32) * want_scale)
    assert not np.isnan(got).any()
    np.testing.assert_array_equal(got[::3], 0.0)  # rank 0 owns none of these
    # Mosaic's exp and XLA's differ by an ulp, which can tip a value to the
    # next FP8 step: an eighth of it, or the subnormal step, scale / 512.
    np.testing.assert_array_less(
        np.abs(got - want), np.abs(want) / 8 + np.asarray(scale) / 256
    )


# Lowering off-device has to name the target TPU: the kernel sizes its block
# and its VMEM limit from the chip's VMEM.
TPU7X = jax.sharding.AbstractMesh(
    (1,),
    ("x",),
    abstract_device=jax.sharding.AbstractDevice(
        device_kind="TPU7x", num_cores=1, platform="tpu"
    ),
)


def _scoped_vmem_bytes(
    tokens, heads=64, dim=512, out_dtype="bfloat16", right_size=False
):
    """The scoped VMEM size in the lowered call's tpu_custom_call config."""
    sds = jax.ShapeDtypeStruct
    with jax.sharding.use_abstract_mesh(TPU7X):
        lowered = (
            jax.jit(lse_rescale_head_major, static_argnums=(3, 4))
            .trace(
                sds((tokens, heads, dim), jnp.bfloat16),
                sds((tokens, heads), jnp.float32),
                sds((tokens, heads), jnp.float32),
                out_dtype,
                right_size,
            )
            .lower(lowering_platforms=("tpu",))
        )
    configs = [
        # MLIR prints the JSON's quotes as \22; the config has no other escapes.
        json.loads(m.group(1).replace("\\22", '"'))
        for line in lowered.as_text().splitlines()
        if "tpu_custom_call" in line
        and (m := re.search(r'backend_config = "(.*?)"', line))
    ]
    assert len(configs) == 1
    (scoped,) = configs[0]["scoped_memory_configs"]
    return scoped["size"]


@pytest.mark.parametrize("tokens", [1, 4, 16, 48, 64, 80, 96, 128, 256, 4096])
def test_vmem_limit_off_is_three_quarters(tokens):
    # right_size off (the default, and the call with the flag off): every call
    # reserves 3/4 of TPU7x's 64 MiB, as before.
    assert _scoped_vmem_bytes(tokens) == 48 << 20


@pytest.mark.parametrize(
    "tokens,mib", [(48, 48), (64, 36), (80, 48), (96, 48), (128, 48), (4096, 48)]
)
def test_vmem_limit_at_the_decode_shapes(tokens, mib):
    # 64 heads x 512 lanes, bf16 in and out (the GLM-5.2 DCP decode): 128 KiB
    # a token, one block of up to 128 tokens on TPU7x (64 MiB of VMEM). With
    # right_size on, a token count in the table asks for 4 x the in + out block
    # + 4 MiB instead of 48 MiB; every other token count keeps 48 MiB.
    assert _scoped_vmem_bytes(tokens, right_size=True) == mib << 20


@pytest.mark.parametrize("tokens,mib", [(48, 28), (64, 36), (80, 44), (96, 48)])
def test_vmem_limit_follows_the_table(monkeypatch, tokens, mib):
    # The sized limit at other table entries, as a later entry would get it.
    monkeypatch.setattr(lse_rescale, "LSE_RESCALE_RIGHT_SIZE_TOKENS", (48, 64, 80))
    jax.clear_caches()
    try:
        assert _scoped_vmem_bytes(tokens, right_size=True) == mib << 20
    finally:
        jax.clear_caches()


def _padded(rows, cols, itemsize):
    """A [rows, cols] VMEM buffer's bytes: 128 lanes by an 8 x 32-bit tile."""
    sublanes = 8 * 4 // itemsize
    return -(-rows // sublanes) * sublanes * -(-cols // 128) * 128 * itemsize


@pytest.mark.parametrize("out_dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("heads,dim", [(64, 512), (16, 128), (8, 128), (4, 64)])
@pytest.mark.parametrize("tokens", [1, 4, 15, 16, 64, 80, 200, 4096])
def test_vmem_limit_covers_the_padded_blocks(
    monkeypatch, tokens, heads, dim, out_dtype
):
    # The shapes test_matches_reference runs on TPU, right_size on, with every
    # one of these token counts in the table. The limit is never more than 3/4
    # of VMEM (48 MiB, the unsized limit), and it still holds two buffers of the
    # tile-padded partial and result blocks and a whole-block relayout.
    monkeypatch.setattr(
        lse_rescale, "LSE_RESCALE_RIGHT_SIZE_TOKENS", (1, 4, 15, 16, 64, 80, 200, 4096)
    )
    jax.clear_caches()
    try:
        limit = _scoped_vmem_bytes(tokens, heads, dim, out_dtype, right_size=True)
    finally:
        jax.clear_caches()
    out_itemsize = jnp.dtype(out_dtype).itemsize
    row_bytes = heads * dim * (2 + out_itemsize)
    tile = 8 * 4 // min(2, out_itemsize)
    block = min(max(tile, (64 << 20) // 4 // row_bytes // tile * tile), tokens)
    partial = block * _padded(heads, dim, 2)
    result = heads * _padded(block, dim, out_itemsize)
    relayout = heads * _padded(block, dim, 2)
    assert limit <= 48 << 20
    assert limit == 48 << 20 or limit >= 2 * (partial + result) + relayout
