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
"""VLLM_TPU_DECODE_ROWS_GLUE: GDN's packed gate operand built by one
concatenate gives the same values as the stack form.

The kernel check runs on CPU in the Pallas interpreter with dense states and
the ba_packed lean-glue piece, the only path that builds the packed operand.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.gdn_v3 import wrapper

N_KQ, N_V, D, KS = 1, 2, 128, 4
DIM = 2 * N_KQ * D + N_V * D


@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv(wrapper.ROWS_GLUE_ENV, raising=False)
    wrapper._GATE_GLUE_TRACED.clear()
    return monkeypatch


def test_rows_glue_parse(env):
    assert wrapper.rows_glue() is False
    for value, want in (("", False), ("0", False), ("1", True)):
        env.setenv(wrapper.ROWS_GLUE_ENV, value)
        assert wrapper.rows_glue() is want
    env.setenv(wrapper.ROWS_GLUE_ENV, "true")
    with pytest.raises(ValueError):
        wrapper.rows_glue()


@pytest.mark.parametrize(
    "rows,pad,lanes_pad",
    [(256, 0, 96), (192, 0, 96), (447, 1, 96), (9, 7, 126)],
)
def test_pack_gate_inputs_same_values(env, rows, pad, lanes_pad):
    rng = np.random.default_rng(rows)
    width = 128 - lanes_pad
    b = jnp.asarray(rng.standard_normal((rows, width)).astype(np.float32))
    a = jnp.asarray(rng.standard_normal((rows, width)).astype(np.float32))
    off = np.asarray(wrapper.pack_gate_inputs(b, a, pad, lanes_pad, rows + pad))
    env.setenv(wrapper.ROWS_GLUE_ENV, "1")
    on = np.asarray(wrapper.pack_gate_inputs(b, a, pad, lanes_pad, rows + pad))
    assert on.shape == off.shape == (rows + pad, 1, 256)
    assert on.dtype == off.dtype
    assert np.array_equal(on.view(np.uint8), off.view(np.uint8))


def _run(rows_glue, env, num_seqs, rows):
    if rows_glue:
        env.setenv(wrapper.ROWS_GLUE_ENV, "1")
    else:
        env.delenv(wrapper.ROWS_GLUE_ENV, raising=False)
    rngs = iter(jax.random.split(jax.random.key(5), 9))
    qkv = jax.random.normal(next(rngs), (rows, DIM), dtype=jnp.bfloat16)
    b = jax.random.normal(next(rngs), (rows, N_V), dtype=jnp.bfloat16)
    a = jax.random.normal(next(rngs), (rows, N_V), dtype=jnp.bfloat16)
    conv_w = jax.random.normal(next(rngs), (DIM, 1, KS), dtype=jnp.bfloat16)
    conv_b = jax.random.normal(next(rngs), (DIM,), dtype=jnp.bfloat16)
    a_log = jax.random.normal(next(rngs), (N_V,), dtype=jnp.float32)
    dt_bias = jax.random.normal(next(rngs), (N_V,), dtype=jnp.float32)
    conv = jax.random.normal(next(rngs), (num_seqs, KS - 1, DIM), dtype=jnp.bfloat16)
    rec = jax.random.normal(next(rngs), (num_seqs, N_V, D, D), dtype=jnp.float32)
    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    pltpu.reset_tpu_interpret_mode_state()
    jax.clear_caches()
    with (
        use_abstract_mesh(mesh),
        pltpu.force_tpu_interpret_mode(
            pltpu.InterpretParams(
                dma_execution_mode="eager",
                skip_floating_point_ops=False,
                uninitialized_memory="nan",
            )
        ),
    ):
        (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
            qkv=qkv,
            b=b,
            a=a,
            conv_state=conv,
            recurrent_state=rec,
            conv_weight=conv_w,
            conv_bias=conv_b,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=jnp.arange(num_seqs + 1, dtype=jnp.int32),
            state_indices=jnp.arange(num_seqs, dtype=jnp.int32),
            distribution=jnp.asarray([num_seqs] * 3, jnp.int32),
            seq_lens=jnp.full((num_seqs,), 11, dtype=jnp.int32),
            n_kq=N_KQ,
            n_v=N_V,
            d_k=D,
            d_v=D,
            kernel_size=KS,
            decode_tile_size=2,
            mixed_tile_size=1,
            lean_glue=("ba_packed",),
        )
        jax.block_until_ready((conv_out, rec_out, out))
    return np.asarray(conv_out), np.asarray(rec_out), np.asarray(out)


@pytest.mark.parametrize("num_seqs,rows", [(6, 6), (6, 9)], ids=["no_pad", "pad"])
def test_kernel_bytes_same_with_rows_glue(env, num_seqs, rows):
    off = _run(False, env, num_seqs, rows)
    on = _run(True, env, num_seqs, rows)
    assert wrapper._GATE_GLUE_TRACED
    for name, x, y in zip(("conv", "recurrent", "out"), off, on):
        assert np.array_equal(x.view(np.uint8), y.view(np.uint8)), name


def test_compile_cache_key_only_when_on(env):
    for value in (None, "", "0"):
        if value is not None:
            env.setenv(wrapper.ROWS_GLUE_ENV, value)
        assert wrapper.ROWS_GLUE_ENV not in tpu_compiler._tpu_compile_env_factors()
    env.setenv(wrapper.ROWS_GLUE_ENV, "1")
    assert tpu_compiler._tpu_compile_env_factors()[wrapper.ROWS_GLUE_ENV] == "1"
