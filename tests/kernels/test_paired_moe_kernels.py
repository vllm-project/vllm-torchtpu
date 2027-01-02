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
"""JAX kernel contracts for the EP4 prefill MoE dispatch and combine path."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import NamedSharding, PartitionSpec

from vllm_torchtpu.kernels.collectives.paired_reduce_scatter import (
    paired_reduce_scatter,
    paired_reduce_scatter_f32_masked,
)
from vllm_torchtpu.kernels.megablox import packed_lhs
from vllm_torchtpu.kernels.sparse_core import ragged_gather_v2 as dispatch
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2 import (
    config,
    kernel,
    wrapper,
)


@pytest.fixture
def v7x_info():
    return pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)


@pytest.fixture
def v7x():
    if (
        jax.default_backend() != "tpu"
        or pltpu.get_tpu_info().chip_version != pltpu.ChipVersion.TPU_7X
    ):
        pytest.skip("Requires TPU7x")


def test_block_quantization():
    x = jnp.array([[0, 0, 0], [1, -448, 128], [-2, 0, 0]], jnp.bfloat16)
    dtype = jnp.dtype(jnp.float8_e4m3fn)
    q, scale = packed_lhs.quantize_block(x, dtype, 448.0)
    np.testing.assert_array_equal(scale[:, 0], jnp.array([0, 1, 2 / 448], jnp.bfloat16))
    np.testing.assert_array_equal(
        q.astype(jnp.float32), [[0, 0, 0], [1, -448, 128], [-448, 0, 0]]
    )


@pytest.mark.parametrize("stride", [3072, 3201])
def test_stride_must_cover_payload_and_align(monkeypatch, stride, v7x_info):
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: v7x_info)
    monkeypatch.setattr(dispatch, "get_sparse_core_info", lambda: v7x_info.sparse_core)
    index = jnp.zeros((1,), jnp.int32)
    with pytest.raises(ValueError, match="output_stride"):
        dispatch.ragged_gather_v2(
            jnp.zeros((16, 3200), jnp.bfloat16),
            index,
            index,
            index,
            output_stride=stride,
        )


@pytest.mark.tpu_test
def test_packed_rows_are_independently_addressable(v7x):
    rows, width = 128, packed_lhs.HIDDEN
    x = jax.random.normal(jax.random.key(30), (1024, width), jnp.bfloat16)
    x = x.at[0].set(0).at[1, ::512].set(64).at[-1].set(jnp.nan)
    order = (jnp.arange(rows) * 71) % 1023
    words = packed_lhs.pack(x)[order]

    # Re-quantize the independently permuted source with the native GMM
    # arithmetic. Include all blocks so scale and lane swaps are visible.
    def compare(src, payload, out):
        for k in range(0, width, packed_lhs.BLOCK):
            dtype = jnp.dtype(jnp.float8_e4m3fn)
            q, s = packed_lhs.quantize_block(
                src[:, k : k + packed_lhs.BLOCK], dtype, 448.0
            )
            got, scale = packed_lhs.unpack_block(payload[...], k)
            out[:, k : k + packed_lhs.BLOCK] = jnp.where(
                (q.astype(jnp.bfloat16) == got.astype(jnp.bfloat16)) & (s == scale),
                jnp.int32(0),
                jnp.int32(1),
            )

    diff = pl.pallas_call(
        compare, out_shape=jax.ShapeDtypeStruct((rows, width), jnp.int32)
    )(x[order], words)
    np.testing.assert_array_equal(diff, 0)


def _config(info, **kwargs):
    fields = dict(
        input_size=32768,
        source_rows=32768,
        hidden_size=6144,
        reduce_group_size=8,
        in_dtype=jnp.bfloat16,
        core_axis_name="core",
        subcore_axis_name="subcore",
        tpu_info=info,
    )
    return config.Config(**(fields | kwargs))


def test_final_row_scatter_shape(v7x_info):
    cfg = _config(v7x_info)
    assert cfg.use_final_row_scatter
    assert (cfg.col_chunk_size, cfg.num_col_chunks) == (768, 4)


@pytest.mark.parametrize(
    "fields",
    [
        {"hidden_size": 4096},
        {"reduce_group_size": 4},
        {"in_dtype": jnp.float32},
        {"input_size": 512, "source_rows": 512},
        {"input_size": 32767, "source_rows": 32767},
        {"input_size": 32769, "source_rows": 32769},
        {"input_size": 32776, "source_rows": 32776},
        {"input_size": 32769},
        {"source_rows": 32769},
    ],
)
def test_final_row_scatter_requires_exact_shape(v7x_info, fields):
    cfg = _config(v7x_info, **fields)
    assert not cfg.use_final_row_scatter
    if cfg.input_size != cfg.source_rows:
        assert cfg.col_chunk_size == 1024


@pytest.mark.parametrize("count", [0, 1, 15, 16, 17, 63, 64, 65, 128, 155])
def test_only_final_valid_lane_writes(monkeypatch, count, v7x_info):
    # Use NumPy arrays for scratch storage, and emulate SC gather on the host.
    monkeypatch.setattr(kernel.pl, "ds", lambda pos, n: slice(int(pos), int(pos) + n))
    monkeypatch.setattr(
        kernel.plsc, "load_gather", lambda ref, indices: ref[indices[0]]
    )
    cfg = _config(v7x_info)
    # Three routes per token cross 16-lane and 64-row boundaries. Padding
    # repeats the last destination to exercise the end-of-valid-prefix case.
    rows = np.arange(cfg.window_size, dtype=np.int32)
    ids = np.minimum(rows, max(count - 1, 0)) // 3
    sorted_rows = ids * 8 + rows % 3
    outputs = []
    for block in range(max(1, (count + 63) // 64)):
        dst = jnp.asarray(ids[block * 64 : (block + 1) * 64])
        result = np.full((64,), -2, dtype=np.int32)
        scratch = SimpleNamespace(
            dst_indices_vmem=dst,
            sorted_by_validity_vmem=sorted_rows,
            next_window_first_row_vmem=np.zeros((16,), dtype=np.int32),
            dma_dst_row_vmem=result,
        )
        kernel._stage_scatter_rows(
            SimpleNamespace(scratch=scratch),
            cfg,
            list(dst.reshape(4, 16)),
            jnp.int32(count),
            jnp.int32(block),
            jnp.int32(block),
            jnp.int32((count + 63) // 64),
        )
        outputs.extend(result.tolist())

    expected = [cfg.output_size] * len(outputs)
    for i in range(count):
        if i + 1 == count or ids[i] != ids[i + 1]:
            expected[i] = ids[i]
    assert outputs == expected


@pytest.mark.tpu_test
def test_empty_tokens_and_nonfinite_unused_rows(v7x):
    # Only the valid prefix of the source buffer is initialized by GMM.
    counts = np.tile([0, 1, 2, 3, 4, 5, 1, 0], 512)
    valid = (np.arange(8)[None, :] < counts[:, None]).ravel()
    indices = np.where(
        valid, np.cumsum(valid) - 1, valid.sum() + np.cumsum(~valid) - 1
    ).astype(np.int32)
    rows = jnp.where(
        jnp.arange(valid.size)[:, None] < int(valid.sum()),
        jnp.bfloat16(1),
        jnp.bfloat16(jnp.nan),
    )
    actual = wrapper.ragged_gather_reduce_v2(
        jnp.broadcast_to(rows, (valid.size, 6144)),
        jnp.asarray(indices),
        jnp.ones((valid.size,), dtype=jnp.bfloat16),
        jnp.asarray(valid),
        reduce_group_size=8,
    )
    np.testing.assert_array_equal(
        np.asarray(actual).astype(np.float32),
        np.broadcast_to(counts[:, None], actual.shape),
    )


@pytest.mark.tpu_test
@pytest.mark.multichip
def test_reduce_scatter_matches_bf16_tree(v7x):
    devices = sorted(
        jax.local_devices(), key=lambda d: (tuple(d.coords), d.core_on_chip)
    )
    if len(devices) < 4:
        pytest.skip("Requires four local ranks")
    mesh = jax.sharding.Mesh(
        np.array(devices[:4]), ("ep",), axis_types=(jax.sharding.AxisType.Auto,)
    )
    spec = PartitionSpec("ep")
    rng = np.random.default_rng(4)
    sharding = NamedSharding(mesh, spec)

    def reduce(values):
        values = jax.lax.optimization_barrier(jnp.broadcast_to(values, (4096, 6144)))
        return paired_reduce_scatter(values, axis_name="ep")

    fn = jax.jit(
        jax.shard_map(reduce, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False)
    )
    # Queue all rounds before reading any result. Mark every destination
    # block in every round so a stale remote partial sum cannot pass.
    src = rng.standard_normal((6, 4, 4096, 1), dtype=np.float32).astype(jnp.bfloat16)
    for step, rows in enumerate(src):
        rows[:, ::1024, 0] = 4 * step + np.arange(4)[:, None]
    inputs = [jax.device_put(rows.reshape(-1, 1), sharding) for rows in src]
    values = [fn(x) for x in inputs]
    for rows, y in zip(src, values, strict=True):
        expected = (rows[0] + rows[1]) + (rows[2] + rows[3])
        np.testing.assert_array_equal(y, np.broadcast_to(expected, (4096, 6144)))


@pytest.mark.tpu_test
@pytest.mark.multichip
def test_reduce_scatter_f32_masked_matches_bf16_tree(v7x):
    """Fused mask + FP32->BF16 + paired_reduce_scatter matches masked BF16
    paired_reduce_scatter bit-for-bit, including NaN-poisoned masked rows."""
    devices = sorted(
        jax.local_devices(), key=lambda d: (tuple(d.coords), d.core_on_chip)
    )
    if len(devices) < 4:
        pytest.skip("Requires four local ranks")
    mesh = jax.sharding.Mesh(
        np.array(devices[:4]), ("ep",), axis_types=(jax.sharding.AxisType.Auto,)
    )
    spec = PartitionSpec("ep")
    sharding = NamedSharding(mesh, spec)
    rng = np.random.default_rng(19)

    raw = rng.standard_normal((4, 4097, 6144)).astype(np.float32) * 0.25
    mask_np = rng.uniform(0, 1, (4, 4096)) < 0.7
    # Poison masked-out rows and the extra garbage row with NaN to ensure
    # masking happens before BF16 cast and reduction.
    for r in range(4):
        raw[r, :4096][~mask_np[r]] = np.nan
        raw[r, 4096] = np.nan

    m_sh = jax.device_put(jnp.asarray(mask_np.reshape(4 * 4096)), sharding)

    def ref_fn(xf, mf):
        masked = jnp.where(mf[:4096, None], xf[:4096], jnp.float32(0.0)).astype(
            jnp.bfloat16
        )
        return paired_reduce_scatter(masked, axis_name="ep")

    def fused_fn(xf, mf):
        return paired_reduce_scatter_f32_masked(xf, mf, axis_name="ep")

    j_ref = jax.jit(
        jax.shard_map(
            ref_fn, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
        )
    )
    j_fus = jax.jit(
        jax.shard_map(
            fused_fn, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
        )
    )
    # Queue all rounds back-to-back before reading any result so ping-pong
    # semaphore reuse and early remote ICI reads overlap across calls.
    inputs = []
    for step in range(4):
        raw_step = raw.copy()
        raw_step[:, :4096:1024, 0] = np.where(
            mask_np[:, ::1024], float(4 * step + 1), np.nan
        )
        inputs.append(
            jax.device_put(jnp.asarray(raw_step.reshape(4 * 4097, 6144)), sharding)
        )
    fused_outs = [j_fus(xs, m_sh) for xs in inputs]
    ref_outs = [j_ref(xs, m_sh) for xs in inputs]
    for got, exp in zip(fused_outs, ref_outs, strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(exp))


@pytest.mark.tpu_test
@pytest.mark.multichip
@pytest.mark.parametrize(
    "gate_mode,scoring_fn,use_bias,renormalize,weight_scale,truncate_bf16",
    [
        ("flipped_bf16", "sigmoid", True, True, 2.5, True),
        ("flipped_fp32", "sigmoid", True, True, 2.5, False),
        ("unflipped_fp32", "sigmoid", True, True, 2.5, False),
        ("bf16x3", "sigmoid", True, True, 2.5, False),
        ("flipped_bf16", "softmax", False, False, 1.0, True),
    ],
)
def test_paired_ep_moe_local_routing_matches_global(
    v7x, gate_mode, scoring_fn, use_bias, renormalize, weight_scale, truncate_bf16
):
    """Rank-local _route_local + packed _gather_routing matches global
    all_gather(logits) + route bit-for-bit across 2D and bf16x3 gates."""
    from vllm_torchtpu.kernels.router_topk import select as router_topk_select
    from vllm_torchtpu.models.glm_loop.experimental.ops.paired_moe import (
        _gather_routing,
        _route_local,
    )

    devices = sorted(
        jax.local_devices(), key=lambda d: (tuple(d.coords), d.core_on_chip)
    )
    if len(devices) < 4:
        pytest.skip("Requires four local ranks")
    mesh = jax.sharding.Mesh(
        np.array(devices[:4]), ("ep",), axis_types=(jax.sharding.AxisType.Auto,)
    )
    spec = PartitionSpec("ep")
    sharding = NamedSharding(mesh, spec)
    rng = np.random.default_rng(29)

    x_sh = jax.device_put(
        jnp.asarray(
            rng.standard_normal((4096, 6144)).astype(np.float32) * 0.1, jnp.bfloat16
        ),
        sharding,
    )
    gw_base = rng.standard_normal((256, 6144)).astype(np.float32) * 0.05
    if gate_mode == "flipped_bf16":
        gw_sh = jax.device_put(
            jnp.asarray(np.tile(gw_base.T, (4, 1)), jnp.bfloat16), sharding
        )
        gate_transposed = True
    elif gate_mode == "flipped_fp32":
        gw_sh = jax.device_put(
            jnp.asarray(np.tile(gw_base.T, (4, 1)), jnp.float32), sharding
        )
        gate_transposed = True
    elif gate_mode == "unflipped_fp32":
        gw_sh = jax.device_put(
            jnp.asarray(np.tile(gw_base, (4, 1)), jnp.float32), sharding
        )
        gate_transposed = False
    else:
        hi = jnp.asarray(gw_base, jnp.bfloat16)
        r1 = gw_base - np.asarray(hi, dtype=np.float32)
        mid = jnp.asarray(r1, jnp.bfloat16)
        lo = jnp.asarray(r1 - np.asarray(mid, dtype=np.float32), jnp.bfloat16)
        split = jnp.stack([hi, mid, lo], axis=0)
        gw_sh = jax.device_put(jnp.tile(split, (4, 1, 1)), sharding)
        gate_transposed = False
    sb_np = rng.standard_normal((256,)).astype(np.float32) * 0.01
    sb_sh = jax.device_put(jnp.asarray(np.tile(sb_np, (4,)), jnp.float32), sharding)

    def ref_route(x, gw, sb):
        if gw.ndim == 3:
            stacked = jax.lax.dot_general(
                x.astype(jnp.float32),
                gw.reshape(3 * 256, 6144).astype(jnp.float32),
                dimension_numbers=(((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            logits = stacked[:, :256] + stacked[:, 256:512] + stacked[:, 512:]
        else:
            x_in = x.astype(gw.dtype) if x.dtype != gw.dtype else x
            rhs_contract = 0 if gate_transposed else 1
            logits = jax.lax.dot_general(
                x_in,
                gw,
                dimension_numbers=(((1,), (rhs_contract,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
        if truncate_bf16:
            logits = logits.astype(jnp.bfloat16)
        all_logits = jax.lax.all_gather(logits, "ep", axis=0, tiled=True)
        lf = all_logits.astype(jnp.float32)
        scores = (
            jax.nn.sigmoid(lf) if scoring_fn == "sigmoid" else jax.nn.softmax(lf, -1)
        )
        if use_bias:
            _, ids = router_topk_select(scores + sb[None, :], 8)
            w = jnp.take_along_axis(scores, ids, axis=-1)
        else:
            w, ids = router_topk_select(scores, 8)
        if renormalize:
            w = w / jnp.maximum(jnp.sum(w, axis=-1, keepdims=True), jnp.float32(1e-20))
        if weight_scale != 1.0:
            w = w * jnp.float32(weight_scale)
        return w.astype(x.dtype), ids.astype(jnp.int32)

    def fused_route(x, gw, sb):
        lw, li = _route_local(
            x,
            gw,
            sb if use_bias else None,
            scoring_fn=scoring_fn,
            renormalize=renormalize,
            weight_scale=weight_scale,
            truncate_logits_bf16=truncate_bf16,
            gate_weight_transposed=gate_transposed,
        )
        return _gather_routing(lw, li, axis_name="ep")

    j_ref = jax.jit(
        jax.shard_map(
            ref_route,
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=(spec, spec),
            check_vma=False,
        )
    )
    j_fus = jax.jit(
        jax.shard_map(
            fused_route,
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=(spec, spec),
            check_vma=False,
        )
    )
    rw, ri = j_ref(x_sh, gw_sh, sb_sh)
    fw, fi = j_fus(x_sh, gw_sh, sb_sh)
    np.testing.assert_array_equal(np.asarray(fi), np.asarray(ri))
    np.testing.assert_array_equal(np.asarray(fw), np.asarray(rw))


@pytest.mark.tpu_test
@pytest.mark.multichip
def test_paired_ep_moe_routed_matches_unfolded(v7x):
    """Monolithic paired_ep_moe_routed matches separate gate + logits AG + route
    + paired_ep_moe bit-for-bit on TPU v7x."""
    from vllm_torchtpu.kernels.router_topk import select as router_topk_select
    from vllm_torchtpu.models.glm_loop.experimental.ops.paired_moe import (
        paired_ep_moe,
        paired_ep_moe_routed,
    )

    devices = sorted(
        jax.local_devices(), key=lambda d: (tuple(d.coords), d.core_on_chip)
    )
    if len(devices) < 4:
        pytest.skip("Requires four local ranks")
    mesh = jax.sharding.Mesh(
        np.array(devices[:4]), ("ep",), axis_types=(jax.sharding.AxisType.Auto,)
    )
    spec = PartitionSpec("ep")
    sharding = NamedSharding(mesh, spec)
    rng = np.random.default_rng(23)

    x_sh = jax.device_put(
        jnp.asarray(
            rng.standard_normal((4096, 6144), dtype=np.float32) * 0.1, jnp.bfloat16
        ),
        sharding,
    )
    # Build one 64-expert shard in float32 (~6 GB fp32 -> 1.5 GB fp8) and tile
    # across the 4 ranks in fp8 to avoid allocating ~51 GB of float64 on host.
    w1_local = jnp.asarray(
        rng.standard_normal((64, 6144, 4096), dtype=np.float32) * 0.02,
        jnp.float8_e4m3fn,
    )
    w2_local = jnp.asarray(
        rng.standard_normal((64, 2048, 6144), dtype=np.float32) * 0.02,
        jnp.float8_e4m3fn,
    )
    w1_sh = jax.device_put(jnp.tile(w1_local, (4, 1, 1)), sharding)
    w2_sh = jax.device_put(jnp.tile(w2_local, (4, 1, 1)), sharding)
    s1_sh = jax.device_put(jnp.ones((256, 1, 1, 4096), jnp.float32) * 0.05, sharding)
    s2_sh = jax.device_put(jnp.ones((256, 1, 1, 6144), jnp.float32) * 0.05, sharding)
    es_sh = jax.device_put(jnp.array([0, 64, 128, 192], jnp.int32), sharding)
    sw13_sh = jax.device_put(
        jnp.asarray(
            np.tile(
                rng.standard_normal((6144, 4096)).astype(np.float32) * 0.02, (4, 1)
            ),
            jnp.float8_e4m3fn,
        ),
        sharding,
    )
    ss13_sh = jax.device_put(jnp.ones((4 * 4096,), jnp.float32) * 0.05, sharding)
    sw2_sh = jax.device_put(
        jnp.asarray(
            np.tile(
                rng.standard_normal((2048, 6144)).astype(np.float32) * 0.02, (4, 1)
            ),
            jnp.float8_e4m3fn,
        ),
        sharding,
    )
    ss2_sh = jax.device_put(jnp.ones((4 * 6144,), jnp.float32) * 0.05, sharding)
    gw_np = rng.standard_normal((6144, 256)).astype(np.float32) * 0.05
    gw_sh = jax.device_put(jnp.asarray(np.tile(gw_np, (4, 1)), jnp.bfloat16), sharding)
    sb_np = rng.standard_normal((256,)).astype(np.float32) * 0.01
    sb_sh = jax.device_put(jnp.asarray(np.tile(sb_np, (4,)), jnp.float32), sharding)

    def ref_fn(x, w1, w2, s1, s2, es, sw13, ss13, sw2, ss2, gw, sb):
        logits = jax.lax.dot_general(
            x,
            gw,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
        all_logits = jax.lax.all_gather(logits, "ep", axis=0, tiled=True)
        scores = jax.nn.sigmoid(all_logits.astype(jnp.float32))
        _, ids = router_topk_select(scores + sb[None, :], 8)
        w = jnp.take_along_axis(scores, ids, axis=-1)
        w = w / jnp.maximum(jnp.sum(w, axis=-1, keepdims=True), jnp.float32(1e-20))
        w = w * jnp.float32(2.5)
        # Match the standalone jax_op BF16 boundary between select_experts and MoE.
        x, w_bf16, ids_i32 = jax.lax.optimization_barrier(
            (x, w.astype(x.dtype), ids.astype(jnp.int32))
        )
        return paired_ep_moe(
            x,
            w1,
            w2,
            s1,
            s2,
            w_bf16,
            ids_i32,
            es,
            sw13,
            ss13,
            sw2,
            ss2,
            axis_name="ep",
            onehot_threshold=511,
            use_paired_rs=True,
        )

    def fused_fn(x, w1, w2, s1, s2, es, sw13, ss13, sw2, ss2, gw, sb):
        return paired_ep_moe_routed(
            x,
            w1,
            w2,
            s1,
            s2,
            es,
            sw13,
            ss13,
            sw2,
            ss2,
            gw,
            sb,
            axis_name="ep",
            onehot_threshold=511,
            use_paired_rs=True,
            scoring_fn="sigmoid",
            renormalize=True,
            weight_scale=2.5,
            truncate_logits_bf16=True,
        )

    j_ref = jax.jit(
        jax.shard_map(
            ref_fn, mesh=mesh, in_specs=(spec,) * 12, out_specs=spec, check_vma=False
        )
    )
    j_fus = jax.jit(
        jax.shard_map(
            fused_fn, mesh=mesh, in_specs=(spec,) * 12, out_specs=spec, check_vma=False
        )
    )
    args = (
        x_sh,
        w1_sh,
        w2_sh,
        s1_sh,
        s2_sh,
        es_sh,
        sw13_sh,
        ss13_sh,
        sw2_sh,
        ss2_sh,
        gw_sh,
        sb_sh,
    )
    np.testing.assert_array_equal(np.asarray(j_fus(*args)), np.asarray(j_ref(*args)))
