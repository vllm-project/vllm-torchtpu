"""N16b Phase A regression tests: VREG s_commit, fast_slab DMA, general window_size."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.gdn.v3 import config as gdn_config
from vllm_torchtpu.kernels.gdn.v3 import memory_ref
from vllm_torchtpu.kernels.gdn.v3 import spec_deferred_replay as sdr
from vllm_torchtpu.kernels.gdn.v3 import wrapper as gdn_wrapper

_N_KQ = 8
_N_V = 24
_D_K = 128
_D_V = 128
_DIM = 2 * _N_KQ * _D_K + _N_V * _D_V
_K_SIZE = 4
_POOL_BLOCKS = 680


def _require_tpu():
    if jax.default_backend() != "tpu":
        pytest.skip("TPU backend required")


@pytest.mark.parametrize(
    "window_size,dtype,row_align",
    [
        (1, jnp.bfloat16, 16),
        (2, jnp.bfloat16, 16),
        (5, jnp.bfloat16, 16),
        (5, jnp.float32, 8),
    ],
)
def test_extract_2d_act_window_general_window_size(window_size, dtype, row_align):
    _require_tpu()
    cols = 128
    tile = 4
    in_act_rows = (
        (row_align - 1 + window_size + row_align - 1) // row_align
    ) * row_align
    total_rows = 64
    key = jax.random.key(window_size * 17 + row_align)
    src = (jax.random.normal(key, (total_rows, cols), dtype=jnp.float32) * 0.5).astype(
        dtype
    )

    # Exercise arbitrary unaligned offsets [0..row_align-1] and partial r_size.
    r_base = np.array([1, 7, 13, 19], dtype=np.int32)
    r_size = np.array(
        [window_size, max(1, window_size - 1), 1, window_size], dtype=np.int32
    )
    tables = sdr.BucketTables(
        num_tiles=jnp.array([1], dtype=jnp.int32),
        p_id_to_r_base=memory_ref.SmemWrapper(jnp.array(r_base), (1, tile)),
        p_id_to_r_size=memory_ref.SmemWrapper(jnp.array(r_size), (1, tile)),
        p_id_to_valid=memory_ref.SmemWrapper(
            jnp.ones((tile,), dtype=jnp.bool_), (1, tile)
        ),
        p_id_to_has_init=memory_ref.SmemWrapper(
            jnp.ones((tile,), dtype=jnp.bool_), (1, tile)
        ),
        p_id_to_rlen=memory_ref.SmemWrapper(
            jnp.zeros((tile,), dtype=jnp.int32), (1, tile)
        ),
        p_id_to_in_slot=memory_ref.SmemWrapper(
            jnp.zeros((tile,), dtype=jnp.int32), (1, tile)
        ),
        p_id_to_commit_slot=memory_ref.SmemWrapper(
            jnp.zeros((tile,), dtype=jnp.int32), (1, tile)
        ),
        p_id_to_end_slot=memory_ref.SmemWrapper(
            jnp.zeros((tile,), dtype=jnp.int32), (1, tile)
        ),
        p_id_to_replay_slot=memory_ref.SmemWrapper(
            jnp.zeros((tile,), dtype=jnp.int32), (1, tile)
        ),
        p_id_to_slab_base=memory_ref.SmemWrapper(
            jnp.array([0], dtype=jnp.int32), (1, 1)
        ),
    )

    def _kern(in_ref, tbls, out_ref):
        out_ref[...] = sdr._extract_2d_act_window(
            in_ref, tbls, jnp.int32(0), tile, window_size, row_align
        )

    # Pre-stage aligned windows into [tile, in_act_rows, cols] as BucketInActRef does.
    staged = np.zeros((tile, in_act_rows, cols), dtype=np.float32)
    src_np = np.asarray(src, dtype=np.float32)
    for i in range(tile):
        rb_a = (int(r_base[i]) // row_align) * row_align
        dm_a = (
            (int(r_base[i]) - rb_a + int(r_size[i]) + row_align - 1) // row_align
        ) * row_align
        staged[i, :dm_a] = src_np[rb_a : rb_a + dm_a]
    staged_arr = jnp.array(staged, dtype=dtype)

    smem_spec = pl.BlockSpec(memory_space=pltpu.SMEM)
    out = pl.pallas_call(
        _kern,
        out_shape=jax.ShapeDtypeStruct((tile, window_size, 1, cols), jnp.float32),
        grid=(1,),
        in_specs=[
            pl.BlockSpec(
                (tile, in_act_rows, cols), lambda _: (0, 0, 0), memory_space=pltpu.VMEM
            ),
            jax.tree_util.tree_map(lambda _: smem_spec, tables),
        ],
        out_specs=pl.BlockSpec(
            (tile, window_size, 1, cols),
            lambda _: (0, 0, 0, 0),
            memory_space=pltpu.VMEM,
        ),
    )(staged_arr, tables)

    expected = np.zeros((tile, window_size, 1, cols), dtype=np.float32)
    for i in range(tile):
        rb, rs = int(r_base[i]), int(r_size[i])
        expected[i, :rs, 0, :] = src_np[rb : rb + rs]
    np.testing.assert_array_equal(np.asarray(out), expected)


@pytest.mark.parametrize("dtype,tol", [(jnp.bfloat16, 2e-2), (jnp.float32, 1e-4)])
def test_n16b_fast_slab_mixed_gaps_matches_per_seq(monkeypatch, dtype, tol):
    _require_tpu()
    M, num_seqs = 128, 32
    keys = jax.random.split(jax.random.key(77), 8)
    rec_g = (_N_V * _D_K * _D_V) // 128
    conv_g = ((_K_SIZE - 1) * _DIM) // 128
    pool = (
        jax.random.normal(
            keys[0], (_POOL_BLOCKS, rec_g + conv_g, 1, 128), dtype=jnp.float32
        )
        * 0.02
    )
    cw = (
        jax.random.normal(keys[1], (_DIM, 1, _K_SIZE), dtype=jnp.float32) * 0.05
    ).astype(jnp.bfloat16)
    cb = (jax.random.normal(keys[2], (_DIM,), dtype=jnp.float32) * 0.02).astype(
        jnp.bfloat16
    )
    a_log = jax.random.uniform(
        keys[3], (_N_V,), dtype=jnp.float32, minval=-2.0, maxval=0.0
    )
    dt_bias = jax.random.uniform(
        keys[4], (_N_V,), dtype=jnp.float32, minval=-0.5, maxval=0.5
    )

    # Create mixed gaps: materialize seqs interleave so fp==2 slabs trigger.
    q_lens = np.full(num_seqs, 4, dtype=np.int32)
    q_lens[2] = 3
    q_lens[15] = 2
    qsl = np.zeros(num_seqs + 1, dtype=np.int32)
    np.cumsum(q_lens, out=qsl[1:])
    state_indices = np.arange(num_seqs, dtype=np.int32) * 5 + 1
    ckpt_indices = np.stack([state_indices + j for j in range(4)], axis=1)
    dist = np.array([num_seqs, num_seqs, num_seqs], dtype=np.int32)
    seq_lens = np.full(num_seqs, 64, dtype=np.int32)
    r_offs = np.array([(i * 5) % 4 for i in range(num_seqs)], dtype=np.int32)
    r_meta = np.zeros(num_seqs, dtype=np.int32)
    must_mat = np.array(
        [1 if q_lens[i] != 4 else 0 for i in range(num_seqs)], dtype=np.int32
    )

    qkv = (jax.random.normal(keys[5], (M, 8192), dtype=jnp.float32) * 0.03).astype(
        dtype
    )
    b = (jax.random.normal(keys[6], (M, _N_V), dtype=jnp.float32) * 0.1).astype(dtype)
    a = (jax.random.normal(keys[7], (M, _N_V), dtype=jnp.float32) * 0.1).astype(dtype)

    def _run(mode):
        monkeypatch.setenv("TPU_GDN_SPEC_DEFERRED_REPLAY", mode)
        return gdn_wrapper.fused_conv1d_gdn(
            qkv,
            b,
            a,
            pool.copy(),
            cw,
            cb,
            a_log,
            dt_bias,
            jnp.array(qsl),
            jnp.array(state_indices),
            jnp.array(dist),
            jnp.array(seq_lens),
            read_offsets=jnp.array(r_offs),
            ckpt_indices=jnp.array(ckpt_indices),
            replay_meta=jnp.array(r_meta),
            must_materialize=jnp.array(must_mat),
            n_kq=_N_KQ,
            n_v=_N_V,
            d_k=_D_K,
            d_v=_D_V,
            kernel_size=_K_SIZE,
            num_spec_tokens=3,
            recurrent_dtype=jnp.float32,
            conv_dtype=jnp.float32,
            attention_mode=gdn_config.AttentionMode.GDN,
            batched_only=False,
            prefill_only=False,
        )

    st_ref, out_ref = _run("off")
    st_rec, out_rec = _run("rec")
    jax.block_until_ready((st_ref, out_ref, st_rec, out_rec))

    active = int(qsl[-1])
    out_diff = float(
        jnp.max(
            jnp.abs(
                out_ref[:active].astype(jnp.float32)
                - out_rec[:active].astype(jnp.float32)
            )
        )
    )
    assert out_diff < tol, f"out_diff={out_diff} >= {tol}"
    assert not bool(jnp.isnan(out_rec[:active]).any())
