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
"""CPU checks for the fused PCP projection's weight ring
(projection_weight_slots, TPU_GDN_PCP_PROJECTION_WEIGHT_SLOTS)."""

import re

import jax
import jax.numpy as jnp
import pytest
import vllm.logger as vllm_logger
from jax.sharding import PartitionSpec as P

from tests.log_capture import captured_records
from vllm_torchtpu.kernels.experimental.gdn_pcp_fused import pcp_wrapper

_KERNEL = "fused_pcp_qkvz_projection_gdn_per_seq_compact_qkv_c128_p8_pooled"


@pytest.mark.parametrize(
    ("qkv_rows", "z_rows", "hidden", "itemsize", "expected"),
    [
        # Qwen3.8 at PCP8, FP8: blocks of 2560 and 2048 rows, 512-row pieces
        # are exactly 4 MiB.
        (2560, 2048, 8192, 1, 512),
        # The same blocks with BF16 weights: 512 rows would take 8 MiB.
        (2560, 2048, 8192, 2, 256),
        (1536, 1024, 4096, 1, 512),
        (3072, 2048, 4096, 1, 1024),
        (384, 128, 2048, 2, 128),
        # No piece fits the budget: the smallest piece.
        (2560, 2048, 65536, 1, 128),
    ],
)
def test_weight_piece_rows_divide_both_blocks_within_the_budget(
    qkv_rows, z_rows, hidden, itemsize, expected
):
    rows = pcp_wrapper._projection_weight_piece_rows(qkv_rows, z_rows, hidden, itemsize)
    assert rows == expected
    assert qkv_rows % rows == 0 and z_rows % rows == 0


def _lower_qwen38_pcp8(
    *, local_rows, projection_token_rows, weight_slots, tm, block_scales=False
):
    """Trace and lower one Qwen3.8 PCP8 rank's fused op for a TPU 7x mesh,
    with a per-channel weight scale or a [N / 128, K / 128] block grid."""
    pcp, n_kq, n_v, d, hidden, seqs = 8, 16, 128, 128, 8192, 4
    qkvz = 2 * n_kq * d + 2 * n_v * d
    local_conv = (2 * n_kq * d + n_v * d) // pcp
    tokens = pcp * local_rows
    shape = jax.ShapeDtypeStruct
    args = (
        shape((tokens, hidden), jnp.bfloat16),
        shape((qkvz, hidden), jnp.float8_e4m3fn),
        shape((qkvz // 128, hidden // 128) if block_scales else (qkvz,), jnp.float32),
        shape((tokens, n_v), jnp.bfloat16),
        shape((tokens, n_v), jnp.bfloat16),
        shape((pcp * 16, 1536, 4, 128), jnp.float8_e4m3fn),
        shape((pcp * local_conv, 1, 4), jnp.bfloat16),
        shape((n_v,), jnp.float32),
        shape((n_v,), jnp.float32),
        shape((seqs + 1,), jnp.int32),
        shape((seqs,), jnp.int32),
        shape((3,), jnp.int32),
        shape((seqs,), jnp.int32),
    )

    def body(h, w, ws, b, a, pool, cw, al, dt, qsl, si, dist, sl):
        return pcp_wrapper.fused_qkvz_projection_pcp_gdn(
            h,
            w,
            ws,
            b,
            a,
            pool,
            cw,
            None,
            al,
            dt,
            qsl,
            si,
            dist,
            sl,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d,
            d_v=d,
            kernel_size=4,
            pcp_size=pcp,
            comm_chunk_size=128,
            mesh_axis_names=("pcp",),
            pcp_axis_name="pcp",
            recurrent_state_dtype=jnp.bfloat16,
            vectorized_metadata=True,
            token_major_output=tm,
            projection_token_rows=projection_token_rows,
            projection_weight_slots=weight_slots,
        )

    mesh = jax.sharding.AbstractMesh(
        (pcp,),
        ("pcp",),
        (jax.sharding.AxisType.Auto,),
        abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"),
    )
    fn = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(
                P("pcp"),
                P(),
                P(),
                P(None, "pcp"),
                P(None, "pcp"),
                P("pcp"),
                P("pcp"),
                P("pcp"),
                P("pcp"),
                P(),
                P(),
                P(),
                P(),
            ),
            out_specs=(P("pcp"), P("pcp"), P("pcp")),
            check_vma=False,
        )
    )
    with jax.sharding.use_abstract_mesh(mesh):
        return fn.trace(*args).lower(lowering_platforms=("tpu",)).as_text()


@pytest.mark.parametrize(
    ("projection_token_rows", "weight_slots", "tm", "block_scales", "suffix"),
    [
        (0, 0, True, False, "_ztm"),
        (256, 0, True, False, "_ztm_pb256"),
        (256, 3, True, False, "_ztm_pb256_wr3x512"),
        # K-blocked FP8 scales keep the block-wide buffer.
        (256, 3, True, True, "_ztm_pb256"),
        (512, 2, True, False, "_ztm_pb512_wr2x512"),
        (0, 2, False, False, "_wr2x512"),
    ],
)
def test_weight_ring_lowers_and_names_the_kernel(
    projection_token_rows, weight_slots, tm, block_scales, suffix
):
    text = _lower_qwen38_pcp8(
        local_rows=1024,
        projection_token_rows=projection_token_rows,
        weight_slots=weight_slots,
        tm=tm,
        block_scales=block_scales,
    )
    assert re.findall(r'kernel_name = "([^"]+)"', text) == [_KERNEL + suffix]


def test_one_weight_slot_is_refused():
    with pytest.raises(ValueError, match="projection_weight_slots must be 0"):
        _lower_qwen38_pcp8(
            local_rows=1024, projection_token_rows=0, weight_slots=1, tm=True
        )


_RING_OFF_LOG = "GDN PCP projection weight ring"


@pytest.mark.parametrize(
    ("requested", "scale_shape", "expected"),
    [
        # BF16 weights, a per-tensor or per-channel FP8 scale (normalized to
        # [N]): the ring as requested.
        (3, None, 3),
        (3, (20480,), 3),
        (2, (20480,), 2),
        # K-blocked FP8 scales ([K blocks, N]): the block-wide buffer.
        (3, (64, 20480), 0),
        (0, (64, 20480), 0),
        (0, None, 0),
    ],
)
def test_weight_ring_runs_only_with_full_k_scales(requested, scale_shape, expected):
    vllm_logger._print_info_once.cache_clear()
    with captured_records(pcp_wrapper.logger) as records:
        slots = pcp_wrapper._projection_weight_slots(requested, scale_shape)
    assert slots == expected
    logged = [r.getMessage() for r in records if _RING_OFF_LOG in r.getMessage()]
    if requested and not expected:
        assert logged == [
            f"GDN PCP projection weight ring: {requested} slots requested, off "
            f"for K-blocked FP8 weight scales ({scale_shape[0]}x{scale_shape[1]}): "
            "one block-wide weight buffer"
        ]
    else:
        assert logged == []


def test_k_blocked_fp8_scales_lower_the_block_wide_buffer_program():
    """With a [N / 128, K / 128] scale grid, requested slots change nothing:
    the module is the one without the ring, and the fallback is logged."""
    kwargs = dict(local_rows=512, projection_token_rows=256, tm=True)
    default = _lower_qwen38_pcp8(weight_slots=0, block_scales=True, **kwargs)
    # Trace again, not from the jit cache, so the fallback logs.
    pcp_wrapper.fused_qkvz_projection_pcp_gdn.clear_cache()
    vllm_logger._print_info_once.cache_clear()
    with captured_records(pcp_wrapper.logger) as records:
        requested = _lower_qwen38_pcp8(weight_slots=3, block_scales=True, **kwargs)
    assert requested == default
    assert [r.getMessage() for r in records if _RING_OFF_LOG in r.getMessage()] == [
        "GDN PCP projection weight ring: 3 slots requested, off for K-blocked "
        "FP8 weight scales (64x36864): one block-wide weight buffer"
    ]
