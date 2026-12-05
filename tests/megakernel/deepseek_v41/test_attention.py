# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The attention phases against the stock kernels on the same inputs.

The oracles are the stock Mosaic / SparseCore kernels (``qa_rope``,
``qb_rope``, ``csa2`` with its SparseCore record gather, the fused output
projection's ``wo_a``), so these run on a TPU host only.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import attn_cases as cases
from .references import attn_output as attn_output_ref


@pytest.fixture(autouse=True)
def _tpu_only():
    if jax.devices()[0].platform != "tpu":
        pytest.skip("the stock oracles are TPU kernels")


def _fp8(rng, shape, scale=64):
    return np.asarray((rng.standard_normal(shape) * scale).astype(jnp.float8_e4m3fn))


@pytest.mark.parametrize(
    "ratio,group,rows,context,interleave,resolve",
    [
        (0, 1, 4, 300, 2, "physical"),
        (0, 6, 12, 1000, 1, "physical"),
        (2, 1, 8, 5000, 4, "logical"),
        (2, 1, 4, 700, 1, "physical"),
        (2, 6, 12, 5000, 1, "physical"),
        (1, 1, 8, 3000, 2, "physical"),
        (1, 1, 1, 600, 1, "physical"),
    ],
)
def test_core_matches_stock_csa2(ratio, group, rows, context, interleave, resolve):
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import attn_core

    spec = attn_core.CoreSpec(
        rows=rows,
        group=group,
        ratio=ratio,
        main_page=128 if ratio == 2 else 256,
        interleave=interleave,
        resolve=resolve,
    )
    case = cases.build_case(spec, context, seed=rows + ratio)
    rank = 3
    call, scalar_names, vmem_names, hbm_names = attn_core.core_call(spec)
    scalars, vmem, hbm = cases.kernel_inputs(case, rank)
    got = call(
        jnp.array([1], jnp.int32),
        *[scalars[n] for n in scalar_names[1:]],
        *[vmem[n] for n in vmem_names],
        *[hbm[n] for n in hbm_names],
    )[0]
    want = cases.stock_attention(case)[:, rank * 8 : (rank + 1) * 8]
    np.testing.assert_array_equal(np.asarray(got.astype(jnp.float32)), want)


@pytest.mark.parametrize(
    "ratio,group,rows,context",
    [(1, 1, 8, 3000), (2, 1, 8, 5000), (1, 6, 12, 3000), (2, 6, 6, 5000)],
)
def test_core_new_records_match_stock(ratio, group, rows, context):
    """This step's compressed records (not in the pool yet; NaN there) from
    the compressor's handoff rows, every row selecting its request's visible
    new records: the gather layer and a reuse layer reading its kept rows
    equal stock attending after the step's records are written."""
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import attn_core

    spec = attn_core.CoreSpec(
        rows=rows,
        group=group,
        ratio=ratio,
        main_page=128 if ratio == 2 else 256,
        main_columns=48,
        interleave=4 if group == 1 else 1,
        keep=True,
        resolve="logical",
        new_records=True,
    )
    case = cases.build_case(spec, context, seed=rows + ratio)
    case, stale_w, stale_s, new_w, new_s = cases.with_new_records(case, seed=rows)
    rank = 2
    want = cases.stock_attention(case)[:, rank * 8 : (rank + 1) * 8]

    def run(spec, extra):
        call, scalar_names, vmem_names, hbm_names = attn_core.core_call(spec)
        scalars, vmem, hbm = cases.kernel_inputs(case, rank)
        hbm.update(extra)
        return call(
            jnp.array([2], jnp.int32),
            *[scalars[n] for n in scalar_names[1:]],
            *[vmem[n] for n in vmem_names],
            *[hbm[n] for n in hbm_names],
        )

    out, kept_w, kept_s = run(
        spec,
        {"words": stale_w, "scales": stale_s, "new_words": new_w, "new_scales": new_s},
    )
    np.testing.assert_array_equal(np.asarray(out.astype(jnp.float32)), want)
    reuse = dataclasses.replace(spec, source="gathered", keep=False, new_records=False)
    out = run(reuse, {"kept_words": kept_w, "kept_scales": kept_s})[0]
    np.testing.assert_array_equal(np.asarray(out.astype(jnp.float32)), want)


@pytest.mark.parametrize("tokens", [1, 8])
def test_input_chain_matches_stock(tokens):
    from vllm_torchtpu.kernels.attention_preprocessing.qa_rope import (
        fused_qa_kv_norm_rope,
    )
    from vllm_torchtpu.kernels.attention_preprocessing.qb_rope import fused_qb_rope
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import attn_input

    rng = np.random.default_rng(tokens)
    wqa, wqb = _fp8(rng, (5120, 1792)), _fp8(rng, (1280, 32768))
    sqa = (rng.uniform(0.5, 1, 1792) * 2**-12).astype(np.float32)
    sqb = (rng.uniform(0.5, 1, 32768) * 2**-10).astype(np.float32)
    gq = (1 + 0.1 * rng.standard_normal(1280)).astype(jnp.bfloat16)
    gkv = (1 + 0.1 * rng.standard_normal(512)).astype(jnp.bfloat16)
    spec = attn_input.InputSpec(rows=16)
    x = np.zeros((16, 5120), jnp.bfloat16)
    x[:tokens] = (rng.standard_normal((tokens, 5120)) * 3).astype(jnp.bfloat16)
    angles = rng.uniform(0, 6.3, (16, 32))
    rope = np.concatenate([np.cos(angles), np.sin(angles)], 1).astype(np.float32)
    qr_s, kv_s = fused_qa_kv_norm_rope(
        jnp.asarray(x[:tokens]),
        jnp.asarray(wqa),
        jnp.asarray(sqa),
        jnp.asarray(gq),
        jnp.asarray(gkv),
        jnp.asarray(rope[:tokens]),
        eps=attn_input.EPS,
    )
    q_s = fused_qb_rope(
        qr_s, jnp.asarray(wqb), jnp.asarray(sqb), jnp.asarray(rope[:tokens])
    )
    rank, layers = 5, 2
    packed = attn_input.pack_layer(spec, wqa, sqa, wqb, sqb, rank)
    weights = {k: jnp.asarray(np.stack([v] * layers)) for k, v in packed.items()}
    call = attn_input.input_call(spec, layers)
    qr, kv, q = call(
        jnp.array([3], jnp.int32),
        jnp.asarray(x),
        jnp.asarray(rope),
        jnp.asarray(gq)[None],
        jnp.asarray(gkv)[None],
        *[weights[n] for n in ("qa_w", "qa_s", "qb_w", "qb_s")],
    )
    for got, want in (
        (qr[:tokens], qr_s),
        (kv[:tokens].astype(jnp.bfloat16), kv_s),
        (q[:tokens], q_s[:, rank * 8 : (rank + 1) * 8]),
    ):
        np.testing.assert_array_equal(
            np.asarray(got.astype(jnp.float32)), np.asarray(want.astype(jnp.float32))
        )


@pytest.mark.multichip
@pytest.mark.parametrize("tokens", [1, 12])
def test_output_projection_matches_layout_model(tokens):
    from jax.sharding import Mesh

    from vllm_torchtpu.kernels.deepseek_v4.o_projection import wo_a_projection
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import attn_output

    devices = sorted(jax.devices(), key=lambda d: d.id)
    if len(devices) != 8:
        pytest.skip("needs the 8 TensorCores of one host")
    mesh = Mesh(np.array(devices), ("x",))
    rng = np.random.default_rng(tokens)
    wa, wb = _fp8(rng, (4096, 8192)), _fp8(rng, (8192, 5120))
    sa = (rng.uniform(0.5, 1, 8192) * 2**-12).astype(np.float32)
    sb = (rng.uniform(0.5, 1, 5120) * 2**-12).astype(np.float32)
    spec = attn_output.OutputSpec(rows=16, live=tokens)
    x = np.zeros((16, 64, 512), jnp.bfloat16)
    x[:tokens] = (rng.standard_normal((tokens, 64, 512)) * 0.5).astype(jnp.bfloat16)
    # The model's y from the stock kernel on all 16 rows (XLA's one-row FP8
    # dot is not an oracle for Mosaic's).
    y = wo_a_projection(jnp.asarray(x), jnp.asarray(wa), jnp.asarray(sa), None)
    want = attn_output_ref.reference(
        y, None, None, jnp.asarray(wb), jnp.asarray(sb), 8, spec.all_reduce.algorithm
    )
    want = np.asarray(want.astype(jnp.float32))[:tokens]
    layers = 2
    packed = [attn_output.pack_layer(spec, wa, sa, wb, sb, g) for g in range(8)]
    weights = {
        k: jnp.asarray(np.stack([np.stack([p[k]] * layers) for p in packed]))
        for k in packed[0]
    }
    attn = jnp.asarray(np.concatenate([x[:, 8 * g : 8 * g + 8] for g in range(8)]))
    call = attn_output.output_call(mesh, spec, layers)
    out = call(
        jnp.array([2], jnp.int32), attn, *[weights[n] for n in ("wa", "sa", "wb", "sb")]
    )
    out = np.asarray(out).reshape(8, tokens, 5120)
    for rank in range(8):
        np.testing.assert_array_equal(out[rank], want)


@pytest.mark.multichip
@pytest.mark.parametrize(
    "mode,live,group,ratio,source,context,new",
    [
        ("tp8", 8, 1, 2, "pool", 5000, False),
        ("tp8", 12, 6, 1, "pool", 3000, False),
        ("tp8", 16, 1, 2, "gathered", 5000, False),
        ("dp8", 16, 1, 2, "pool", 5000, False),
        ("dp8", 24, 6, 1, "pool", 3000, False),
        ("dp8", 16, 1, 0, "pool", 3000, False),
        ("dp8", 64, 1, 2, "gathered", 5000, False),
        ("dp8", 96, 6, 2, "pool", 5000, False),
        ("tp8", 4, 1, 1, "pool", 3000, True),
        ("tp8", 12, 6, 2, "pool", 5000, True),
        ("dp8", 16, 1, 2, "pool", 5000, True),
        ("dp8", 24, 6, 1, "pool", 3000, True),
    ],
)
def test_sublayer_matches_stock_chain(mode, live, group, ratio, source, context, new):
    """The whole sublayer (TP8 or attention DP) against the stock chain:
    ``qa_rope``, ``qb_rope``, ``csa2`` at 64 heads and ``wo_a`` on the padded
    rows, then this layout's wo_b + all-reduce model. The core's scratch and
    every scope start as NaN / all-ones bits (stale VMEM). ``new``: this
    step's records come from the compressor's handoff rows (NaN in the pool),
    every row selecting its request's visible ones."""
    from jax.sharding import Mesh

    from vllm_torchtpu.kernels.attention_preprocessing.qa_rope import (
        fused_qa_kv_norm_rope,
    )
    from vllm_torchtpu.kernels.attention_preprocessing.qb_rope import fused_qb_rope
    from vllm_torchtpu.kernels.deepseek_v4.o_projection import wo_a_projection
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import (
        attn_input,
        attn_output,
        attn_sublayer,
    )

    devices = sorted(jax.devices(), key=lambda d: d.id)
    if len(devices) != 8:
        pytest.skip("needs the 8 TensorCores of one host")
    mesh = Mesh(np.array(devices), ("x",))
    rng = np.random.default_rng(live + ratio)
    w = {
        "wqa": _fp8(rng, (5120, 1792)),
        "sqa": (rng.uniform(0.5, 1, 1792) * 2**-12).astype(np.float32),
        "wqb": _fp8(rng, (1280, 32768)),
        "sqb": (rng.uniform(0.5, 1, 32768) * 2**-10).astype(np.float32),
        "wa": _fp8(rng, (4096, 8192)),
        "sa": (rng.uniform(0.5, 1, 8192) * 2**-12).astype(np.float32),
        "wb": _fp8(rng, (8192, 5120)),
        "sb": (rng.uniform(0.5, 1, 5120) * 2**-12).astype(np.float32),
    }
    gq = (1 + 0.1 * rng.standard_normal(1280)).astype(jnp.bfloat16)
    gkv = (1 + 0.1 * rng.standard_normal(512)).astype(jnp.bfloat16)
    spec = attn_sublayer.SublayerSpec(
        live=live,
        group=group,
        ratio=ratio,
        source=source,
        main_page=128 if ratio == 2 else 256,
        main_columns=48,
        mode=mode,
        new_records=new,
    )
    tp8 = dataclasses.replace(spec, mode="tp8")
    case = cases.build_case(tp8.core, context, seed=live + ratio)
    rows = spec.rows
    x = np.zeros((rows, 5120), jnp.bfloat16)
    x[:live] = (rng.standard_normal((live, 5120)) * 3).astype(jnp.bfloat16)
    rope = np.zeros((rows, 64), np.float32)
    rope[:live] = np.asarray(case.rope_rows)
    rope = jnp.asarray(rope)
    qr, kv = fused_qa_kv_norm_rope(
        jnp.asarray(x[:live]),
        jnp.asarray(w["wqa"]),
        jnp.asarray(w["sqa"]),
        jnp.asarray(gq),
        jnp.asarray(gkv),
        rope[:live],
        eps=attn_input.EPS,
    )
    q = fused_qb_rope(qr, jnp.asarray(w["wqb"]), jnp.asarray(w["sqb"]), rope[:live])
    case = cases.with_rows(case, q, kv)
    fresh = None
    if new:
        case, *fresh = cases.with_new_records(case, seed=live)
    attn = np.zeros((rows, 64, 512), jnp.bfloat16)
    attn[:live] = cases.stock_attention(case).astype(jnp.bfloat16)
    y = wo_a_projection(
        jnp.asarray(attn), jnp.asarray(w["wa"]), jnp.asarray(w["sa"]), None
    )
    want = attn_output_ref.reference(
        y,
        None,
        None,
        jnp.asarray(w["wb"]),
        jnp.asarray(w["sb"]),
        8,
        spec.output.all_reduce.algorithm,
    )
    want = np.asarray(want.astype(jnp.float32))[:live]
    layers = 2
    packed = [
        attn_input.pack_layer(spec.input, w["wqa"], w["sqa"], w["wqb"], w["sqb"], g)
        | attn_output.pack_layer(spec.output, w["wa"], w["sa"], w["wb"], w["sb"], g)
        for g in range(8)
    ]
    weights = {
        k: jnp.asarray(np.stack([np.stack([p[k]] * layers) for p in packed]))
        for k in packed[0]
    }
    scalars, vmem, hbm = cases.kernel_inputs(case, 0)
    if fresh is not None:
        hbm["words"], hbm["scales"], hbm["new_words"], hbm["new_scales"] = fresh
    if source == "gathered":  # the kept rows a gather layer leaves
        phys = np.maximum(cases.physical_records(case), 0)
        valid = np.arange(512)[None, :] < case.counts[:, None]
        words = np.where(valid[:, :, None], np.asarray(case.words)[phys], 0)
        scales = np.where(valid, np.asarray(case.scales)[phys], 0)[:, None, :]
        hbm["kept_words"], hbm["kept_scales"] = jnp.asarray(words), jnp.asarray(scales)
    if spec.dp:
        scalars, vmem, hbm = cases.owner_inputs(spec, scalars, vmem, hbm)
    call, wn, sn, cn = attn_sublayer.sublayer_call(mesh, spec, layers, poison=True)
    out = call(
        jnp.array([3], jnp.int32),
        jnp.asarray(x),
        rope,
        jnp.asarray(gq)[None],
        jnp.asarray(gkv)[None],
        jnp.asarray(case.sink)[:, None],
        vmem["lanes"],
        *[weights[n] for n in wn],
        *[scalars[n] for n in sn],
        *[hbm[n] for n in cn],
    )
    out = np.asarray(out).reshape(8, live, 5120)
    for rank in range(8):
        np.testing.assert_array_equal(out[rank], want)


@pytest.mark.multichip
@pytest.mark.parametrize(
    "rows,group,ratio,source,context,new",
    [
        (48, 6, 2, "pool", 5000, False),
        (96, 6, 1, "pool", 3000, True),
        (16, 1, 0, "pool", 3000, False),
        (64, 1, 2, "gathered", 5000, False),
        (12, 1, 2, "pool", 5000, True),
    ],
)
def test_own_sublayer_matches_stock_tp1(rows, group, ratio, source, context, new):
    """Full DP ("own"): each rank runs the requests ``b % 8 == rank`` with the
    full weights; its outputs, q and SWA rows are bit-identical to the stock
    TP1 chain on the same rows (``qa_rope``, ``qb_rope``, ``csa2`` at 64
    heads, ``wo_a_projection`` then the quantized wo_b over K = 8192).
    Stale-VMEM poison on; ``rows`` 12 leaves ranks 4-7 a padding request."""
    from jax.sharding import Mesh

    from vllm_torchtpu.kernels.attention_preprocessing.qa_rope import (
        fused_qa_kv_norm_rope,
    )
    from vllm_torchtpu.kernels.attention_preprocessing.qb_rope import fused_qb_rope
    from vllm_torchtpu.kernels.deepseek_v4.o_projection import wo_a_projection
    from vllm_torchtpu.layers.adapter.linear_common import _quantized_matmul_jax
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import (
        attn_input,
        attn_output,
        attn_sublayer,
    )

    devices = sorted(jax.devices(), key=lambda d: d.id)
    if len(devices) != 8:
        pytest.skip("needs the 8 TensorCores of one host")
    mesh = Mesh(np.array(devices), ("x",))
    rng = np.random.default_rng(rows + ratio)
    w = {
        "wqa": _fp8(rng, (5120, 1792)),
        "sqa": (rng.uniform(0.5, 1, 1792) * 2**-12).astype(np.float32),
        "wqb": _fp8(rng, (1280, 32768)),
        "sqb": (rng.uniform(0.5, 1, 32768) * 2**-10).astype(np.float32),
        "wa": _fp8(rng, (4096, 8192)),
        "sa": (rng.uniform(0.5, 1, 8192) * 2**-12).astype(np.float32),
        "wb": _fp8(rng, (8192, 5120)),
        "sb": (rng.uniform(0.5, 1, 5120) * 2**-12).astype(np.float32),
    }
    gq = (1 + 0.1 * rng.standard_normal(1280)).astype(jnp.bfloat16)
    gkv = (1 + 0.1 * rng.standard_normal(512)).astype(jnp.bfloat16)
    page = 128 if ratio == 2 else 256
    step = attn_sublayer.SublayerSpec(
        live=rows,
        group=group,
        ratio=ratio,
        source=source,
        main_page=page,
        main_columns=48,
    )
    case = cases.build_case(step.core, context, seed=rows + ratio)
    requests = rows // group
    spec = attn_sublayer.SublayerSpec(
        live=-(-requests // 8) * group,
        group=group,
        ratio=ratio,
        source=source,
        main_page=page,
        main_columns=48,
        mode="own",
        new_records=new,
    )
    x = (rng.standard_normal((rows, 5120)) * 3).astype(jnp.bfloat16)
    rope = np.asarray(case.rope_rows)
    qr, kv = fused_qa_kv_norm_rope(
        jnp.asarray(x),
        jnp.asarray(w["wqa"]),
        jnp.asarray(w["sqa"]),
        jnp.asarray(gq),
        jnp.asarray(gkv),
        jnp.asarray(rope),
        eps=attn_input.EPS,
    )
    q = fused_qb_rope(
        qr, jnp.asarray(w["wqb"]), jnp.asarray(w["sqb"]), jnp.asarray(rope)
    )
    case = cases.with_rows(case, q, kv)
    fresh = None
    if new:
        case, *fresh = cases.with_new_records(case, seed=rows)
    attn = jnp.asarray(cases.stock_attention(case), jnp.bfloat16)
    y = wo_a_projection(attn, jnp.asarray(w["wa"]), jnp.asarray(w["sa"]), None)
    want = _quantized_matmul_jax(y, jnp.asarray(w["wb"]), jnp.asarray(w["sb"]))
    want = np.asarray(want.astype(jnp.float32))
    layers = 2
    packed = attn_input.pack_layer(
        spec.input, w["wqa"], w["sqa"], w["wqb"], w["sqb"], 0
    )
    packed |= attn_output.pack_owner_layer(
        spec.output, w["wa"], w["sa"], w["wb"], w["sb"]
    )
    weights = {
        k: jnp.asarray(
            np.concatenate([v] * layers)
            if k in ("wa", "sa")
            else np.stack([v] * layers)
        )
        for k, v in packed.items()
    }
    core = spec.core
    new_rows = None if fresh is None else fresh[2:]
    scalars, vmem, hbm, owned = cases.own_inputs(case, core, 8, new=new_rows)
    if fresh is not None:
        hbm["words"], hbm["scales"] = fresh[0], fresh[1]
    if source == "gathered":  # the kept rows a gather layer leaves
        phys = np.maximum(cases.physical_records(case), 0)
        valid = np.arange(512)[None, :] < case.counts[:, None]
        words = np.where(valid[:, :, None], np.asarray(case.words)[phys], 0)
        scales = np.where(valid, np.asarray(case.scales)[phys], 0)[:, None, :]
        hbm["kept_words"] = jnp.asarray(np.concatenate([words[r] for r in owned]))
        hbm["kept_scales"] = jnp.asarray(np.concatenate([scales[r] for r in owned]))
    xs = np.zeros((8, spec.rows, 5120), jnp.bfloat16)
    ropes = np.zeros((8, spec.rows, 64), np.float32)
    for rank in range(8):
        xs[rank, : core.rows] = x[owned[rank]]
        ropes[rank, : core.rows] = rope[owned[rank]]
    call, wn, sn, cn = attn_sublayer.sublayer_call(
        mesh, spec, layers, debug=True, poison=True
    )
    out, q_k, kv_k, _ = call(
        jnp.array([3], jnp.int32),
        jnp.asarray(xs.reshape(-1, 5120)),
        jnp.asarray(ropes.reshape(-1, 64)),
        jnp.asarray(gq)[None],
        jnp.asarray(gkv)[None],
        vmem["sink"],
        vmem["lanes"],
        *[weights[n] for n in wn],
        *[scalars[n] for n in sn],
        *[hbm[n] for n in cn],
    )
    out = np.asarray(out).reshape(8, spec.live, 5120)
    q_k = np.asarray(q_k.astype(jnp.float32)).reshape(8, spec.rows, 64, 512)
    kv_k = np.asarray(kv_k).reshape(8, spec.rows, 512)
    q, kv = np.asarray(q.astype(jnp.float32)), np.asarray(kv.astype(jnp.float32))
    for rank in range(8):
        live = len(range(rank, requests, 8)) * group
        r = owned[rank][:live]
        np.testing.assert_array_equal(out[rank, :live], want[r])
        np.testing.assert_array_equal(q_k[rank, :live], q[r])
        np.testing.assert_array_equal(kv_k[rank, :live], kv[r])
