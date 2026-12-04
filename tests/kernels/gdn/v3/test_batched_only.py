# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_GDN_DECODE_BATCHED_ONLY: a decode-only step needs only the BATCHED kernel.

CPU, Pallas interpreter, dense states. Unwritten memory reads as NaN in the
interpreter, so a padding row that only the PER_SEQ call wrote shows up. The
pooled form of the same check runs on TPU
(test_v3_pool_state_seam.test_batched_only_decode_matches_both_kernels).
"""

from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.gdn.v3 import wrapper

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
        mock.patch.object(envs, "TPU_ENABLE_GDN_DYNAMIC_TILING", False),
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
