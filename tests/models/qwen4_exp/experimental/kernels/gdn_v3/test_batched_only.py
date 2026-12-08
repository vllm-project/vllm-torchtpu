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
"""VLLM_TPU_GDN_DECODE_BATCHED_ONLY: a decode-only step needs only the BATCHED
kernel, and the pooled GDN call takes the knob.

The kernel check runs on CPU in the Pallas interpreter with dense states.
Unwritten memory reads as NaN in the interpreter, so a padding row that only
the PER_SEQ call wrote shows up.
"""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.models.qwen4_exp.experimental import (
    gdn_attention,
    gdn_batched_only,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.gdn_v3 import wrapper

N_KQ, N_V, D, KS = 1, 2, 128, 4
DIM = 2 * N_KQ * D + N_V * D


def _run(batched_only, num_seqs, rows, lean_glue):
    rngs = iter(jax.random.split(jax.random.key(11), 9))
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
            lean_glue=lean_glue,
            batched_only=batched_only,
        )
        jax.block_until_ready((conv_out, rec_out, out))
    return np.asarray(conv_out), np.asarray(rec_out), np.asarray(out)


@pytest.mark.parametrize(
    "num_seqs,rows,lean_glue",
    [(6, 6, False), (6, 9, False), (6, 9, ("zero_fill",))],
    ids=["no_pad", "pad", "pad_zero_fill"],
)
def test_batched_only_matches_both_kernels_on_decode(num_seqs, rows, lean_glue):
    both = _run(False, num_seqs, rows, lean_glue)
    only = _run(True, num_seqs, rows, lean_glue)
    for name, x, y in zip(("conv", "recurrent", "out"), both, only):
        np.testing.assert_allclose(
            y.astype(np.float32),
            x.astype(np.float32),
            rtol=1e-2,
            atol=1e-2,
            err_msg=name,
        )
    assert np.isfinite(only[2].astype(np.float32)).all()


@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv(gdn_batched_only.ENV, raising=False)
    return monkeypatch


def test_enabled_parse(env):
    assert gdn_batched_only.enabled() is False
    for value, want in (("", False), ("0", False), ("1", True)):
        env.setenv(gdn_batched_only.ENV, value)
        assert gdn_batched_only.enabled() is want
    env.setenv(gdn_batched_only.ENV, "true")
    with pytest.raises(ValueError):
        gdn_batched_only.enabled()


def _pooled_call(env, **kwargs):
    """Runs run_jax_gdn_attention_pooled_local up to its kernel call and
    returns the kernel call's keyword arguments."""
    seen = {}

    def kernel(*args, **kw):
        seen.update(kw)
        return "state", "out"

    env.setattr(gdn_attention, "_build_v3_pool_state_plan", lambda *a, **k: None)
    env.setattr(
        gdn_attention,
        "gdn_v3_wrapper",
        SimpleNamespace(fused_conv1d_gdn=kernel),
    )
    z = jnp.zeros((4,), jnp.int32)
    gdn_attention.run_jax_gdn_attention_pooled_local(
        jnp.zeros((4, DIM), jnp.bfloat16),
        jnp.zeros((4, N_V), jnp.bfloat16),
        jnp.zeros((4, N_V), jnp.bfloat16),
        jnp.zeros((8, 16, 128), jnp.float32),
        jnp.zeros((DIM, 1, KS), jnp.bfloat16),
        None,
        jnp.zeros((N_V,), jnp.float32),
        jnp.zeros((N_V,), jnp.float32),
        jnp.arange(5, dtype=jnp.int32),
        z,
        jnp.full((3,), 4, jnp.int32),
        z,
        n_kq=N_KQ,
        n_v=N_V,
        d_k=D,
        d_v=D,
        kernel_size=KS,
        pool_block_tokens=16,
        **kwargs,
    )
    return seen


def test_pooled_call_takes_the_knob(env):
    assert _pooled_call(env)["batched_only"] is False
    env.setenv(gdn_batched_only.ENV, "1")
    assert _pooled_call(env)["batched_only"] is True


def test_pooled_call_refuses_step_kernel_metadata(env):
    env.setenv(gdn_batched_only.ENV, "1")
    with pytest.raises(ValueError, match="STEP_KERNEL_METADATA"):
        _pooled_call(env, packed_metadata=jnp.zeros((8,), jnp.int32))


def test_compile_cache_key_only_when_on(env):
    for value in (None, "", "0"):
        if value is not None:
            env.setenv(gdn_batched_only.ENV, value)
        assert gdn_batched_only.ENV not in tpu_compiler._tpu_compile_env_factors()
    env.setenv(gdn_batched_only.ENV, "1")
    assert tpu_compiler._tpu_compile_env_factors()[gdn_batched_only.ENV] == "1"
