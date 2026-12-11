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
"""`rope_q_rows` (a step's q rope at once, lane moves on the MXU) must give
`rope_q_block`'s bits, token by token, with and without each rope fault, on
the served decode step shape (16 tokens x 64 heads), smaller steps and a
32-head one.
Positive control: the comparison catches the `rope_f32` rounding change.
End to end: the served live-group decode call (in-kernel q rope, quad body,
q / out in VMEM) returns the per-token body's partials and lse bit for bit;
the row-widths decode body is covered by test_mla_decode_body_levers.py."""

import functools
import importlib.util
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla

pytestmark = pytest.mark.tpu_test

FAULTS = (None, "skip_q_rope", "rope_swap", "rope_f32")


def _load(rel):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", rel)
    spec = importlib.util.spec_from_file_location(
        "_rq_" + os.path.basename(rel)[:-3], path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _inputs(tokens, heads, seed=0):
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.normal(size=(tokens, heads, 128)), jnp.bfloat16)
    ang = rng.uniform(0, 2 * np.pi, size=(tokens, 32))
    # cos / sin come from a bf16 cache: exact in the f32 table.
    cos = np.asarray(jnp.asarray(np.cos(ang), jnp.bfloat16), np.float32)
    sin = np.asarray(jnp.asarray(np.sin(ang), jnp.bfloat16), np.float32)
    tab = np.stack([np.tile(cos, 4), np.concatenate([-sin, sin, -sin, sin], 1)], 1)
    return x, jnp.asarray(tab)


def _both(x, tab, fault):
    tokens, heads, _ = x.shape

    def kernel(x_ref, tab_ref, per_token_ref, rows_ref):
        for t in range(tokens):
            per_token_ref[t] = sparse_mla.rope_q_block(x_ref[t], tab_ref[t], fault)
        rows = sparse_mla.rope_q_rows(
            x_ref[...].reshape(tokens * heads, 128), tab_ref[...], heads, fault
        )
        rows_ref[...] = rows.reshape(tokens, heads, 128)

    out = jax.ShapeDtypeStruct(x.shape, x.dtype)
    a, b = pl.pallas_call(kernel, out_shape=(out, out))(x, tab)
    bits = functools.partial(jax.lax.bitcast_convert_type, new_dtype=jnp.uint16)
    return np.asarray(bits(a)), np.asarray(bits(b))


@pytest.mark.parametrize("tokens,heads", [(16, 64), (8, 32), (4, 64), (1, 64)])
@pytest.mark.parametrize("fault", FAULTS)
def test_rope_rows_bit_identical(tokens, heads, fault):
    if jax.devices()[0].platform != "tpu":
        pytest.skip("Mosaic kernel")
    per_token, rows = _both(*_inputs(tokens, heads), fault)
    np.testing.assert_array_equal(rows, per_token)


def test_positive_control_fails():
    if jax.devices()[0].platform != "tpu":
        pytest.skip("Mosaic kernel")
    x, tab = _inputs(16, 64, seed=1)
    exact, _ = _both(x, tab, None)
    _, f32 = _both(x, tab, "rope_f32")
    assert not np.array_equal(exact, f32)


@pytest.mark.parametrize("q_pe_form", ["raw256", "narrow128", "flat128"])
@pytest.mark.parametrize("q_vmem", [False, True])
def test_live_quad_call_bit_identical(q_vmem, q_pe_form):
    """The 64-token live-group decode call: the quad body (step rope) against
    the per-token body (`rope_q_block` per token), every written row, for the
    raw q head, its 128-lane tail and the flat tail."""
    if jax.devices()[0].platform != "tpu":
        pytest.skip("SparseCore-layout sparse MLA needs a TPU")
    ov = _load("kernels/test_mla_out_vmem.py")
    real = 64
    p = ov._problem(real, seed=7)
    q_pe = p["q_raw"]
    if q_pe_form != "raw256":
        q_pe = q_pe[..., ov.RAW_HEAD - 128 :]
    if q_pe_form == "flat128":
        q_pe = q_pe.reshape(ov.TOKENS, ov.HEADS * 128)

    def call(small_levers):
        out, lse = sparse_mla.sparse_ragged_paged_attention(
            *ov._arrays(p)[:7],
            sm_scale=ov.SM_SCALE,
            k_scale=ov.K_SCALE,
            return_lse=True,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            gather_and_attention_chunk_size=512,
            topk_cap=ov.CAP,
            small_chunk_batch_size=4,
            small_chunk_tokens=32,
            q_pe=q_pe,
            q_rope_table=p["rope_table"],
            lse_lane_dense=True,
            lse_mask_empty=True,
            is_dcp_mode=True,
            fused_window_prep=True,
            mixed_live_gather=True,
            mixed_live_widths=(256, 384),
            mixed_body_levers=sparse_mla.MIXED_BODY_DEFAULT
            + sparse_mla.MIXED_KERNEL_V2_LEVERS,
            mixed_body_small_levers=small_levers,
            mixed_body_small_max_tokens=128,
            mixed_fused_prep=True,
            out_vmem=ov.OUT_VMEM_BYTES,
            q_vmem=q_vmem,
        )
        out, lse = jax.block_until_ready((out, lse))
        return ov._bits16(out)[:real], np.asarray(lse)[:real].view(np.uint32)

    base = sparse_mla.MIXED_BODY_SMALL_DEFAULT
    ref_out, ref_lse = call(base)
    out, lse = call(base + ("quad",))
    np.testing.assert_array_equal(out, ref_out)
    np.testing.assert_array_equal(lse, ref_lse)
