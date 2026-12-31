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
"""Pallas router top-k kernel vs its torch reference.

``interpret=True`` runs the kernel body on the host, so block splitting, the
clamp and the tie rule are gated without a TPU. It does not gate Mosaic
lowering.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax import lax
from jax.sharding import AbstractDevice, AbstractMesh, AxisType, use_abstract_mesh

from vllm_torchtpu.kernels.router_topk import (
    MAX_BLOCK_ROWS,
    NEG,
    router_topk_with_weights,
    select,
    select_with_weights,
)
from vllm_torchtpu.layers.core.rowmax_topk import rowmax_topk

EXPERTS = 512
TOPK = 10


def _both(scores_np):
    kw, ki = select(jnp.asarray(scores_np), TOPK, interpret=True)
    rw, ri = rowmax_topk(torch.from_numpy(scores_np), TOPK)
    return (np.asarray(kw), np.asarray(ki)), (rw.numpy(), ri.numpy())


@pytest.mark.parametrize("rows", [8, 64, 256, 512, 1024, 1536])
def test_kernel_matches_torch_reference(rows):
    rng = np.random.default_rng(rows)
    scores = rng.random((rows, EXPERTS), dtype=np.float32)
    (kw, ki), (rw, ri) = _both(scores)
    np.testing.assert_array_equal(kw, rw)
    np.testing.assert_array_equal(ki, ri)


@pytest.mark.parametrize("rows", [17, 33, 250, 1000, 1040, 4384])
def test_partial_last_block_does_not_leak(rows):
    """Row counts that are not a multiple of the block stay exact."""
    rng = np.random.default_rng(rows)
    scores = rng.random((rows, EXPERTS), dtype=np.float32)
    (kw, ki), (rw, ri) = _both(scores)
    assert kw.shape == ki.shape == (rows, TOPK)
    np.testing.assert_array_equal(kw, rw)
    np.testing.assert_array_equal(ki, ri)
    # A leak from the surplus region shows up as an impossible expert or a
    # sentinel weight first.
    assert ((ki >= 0) & (ki < EXPERTS)).all()
    assert np.isfinite(kw).all()


def test_kernel_matches_torch_topk_on_real_routing_distribution():
    rng = np.random.default_rng(99)
    logits = torch.from_numpy(
        rng.standard_normal((1024, EXPERTS), dtype=np.float32) * 2.0
    ).to(torch.bfloat16)
    scores = logits.float().softmax(dim=-1)
    kw, ki = select(jnp.asarray(scores.numpy()), TOPK, interpret=True)
    ref_v, _ = torch.topk(scores, TOPK, dim=-1)
    np.testing.assert_array_equal(np.asarray(kw), ref_v.numpy())
    gathered = torch.gather(scores, 1, torch.from_numpy(np.asarray(ki)).long())
    np.testing.assert_array_equal(gathered.numpy(), ref_v.numpy())


def test_all_nan_row_selects_k_distinct_experts():
    """The kernel half of the same property (see the torch reference test).

    An all-NaN row is the flush sentinel in every column; masking with that
    same sentinel keeps every column tied with the row max, so every pass
    returns column 0 and the row selects one expert ``TOPK`` times. Measured
    against the sort path at 512 experts / top-k 10, that is 1 distinct expert
    where ``lax.sort`` takes 10.
    """
    scores = np.full((3, EXPERTS), np.nan, dtype=np.float32)
    kw, ki = select(jnp.asarray(scores), TOPK, interpret=True)
    ki = np.asarray(ki)
    assert np.isnan(np.asarray(kw)).all()
    for row in ki:
        assert sorted(row.tolist()) == list(range(TOPK))
    iota = lax.broadcasted_iota(jnp.int32, scores.shape, 1)
    _, sort_i = lax.sort(
        (-jnp.asarray(scores), iota), dimension=1, is_stable=False, num_keys=1
    )
    for got, ref in zip(ki, np.asarray(sort_i)[:, :TOPK]):
        assert len(set(got.tolist())) == len(set(ref.tolist())) == TOPK


def test_partial_nan_row_selects_k_distinct_finite_experts():
    rng = np.random.default_rng(5)
    scores = rng.random((2, EXPERTS), dtype=np.float32)
    scores[:, :5] = np.nan
    kw, ki = select(jnp.asarray(scores), TOPK, interpret=True)
    assert np.isfinite(np.asarray(kw)).all()
    for row in np.asarray(ki):
        assert len(set(row.tolist())) == TOPK
        assert min(row.tolist()) >= 5


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(np.nan, id="nan"),
        pytest.param(-np.inf, id="neg_inf"),
        pytest.param(np.finfo(np.float32).min, id="neg_flt_max"),
    ],
)
def test_row_at_or_below_the_sentinel_selects_k_distinct_experts(bad):
    """Kernel half of the same property, for all three spellings.

    ``NEG`` is above ``-inf`` and above ``-FLT_MAX``, so before the clamp a
    masked column outranked a genuine one and the row collapsed onto expert 0
    ``TOPK`` times -- measured at 1 distinct expert where ``lax.sort`` takes
    10. The torch twin is asserted alongside, because fixing one and not the
    other leaves the two agreeing with each other and wrong together.
    """
    scores = np.full((3, EXPERTS), bad, dtype=np.float32)
    kw, ki = select(jnp.asarray(scores), TOPK, interpret=True)
    assert np.isnan(np.asarray(kw)).all()
    for row in np.asarray(ki):
        assert sorted(row.tolist()) == list(range(TOPK))
    tw, ti = rowmax_topk(torch.from_numpy(scores), TOPK)
    assert np.array_equal(np.asarray(ki), ti.numpy())
    assert np.isnan(tw.numpy()).all()


def test_kernel_ties_and_nan_match_the_reference():
    scores = np.zeros((4, EXPERTS), dtype=np.float32)
    scores[0] = 1.0 / EXPERTS  # padded token: all tied
    scores[1, 200:212] = 4.0  # tie across the boundary
    scores[2] = np.nan  # fully poisoned row
    scores[3, :3] = np.nan  # partially poisoned
    scores[3, 300:310] = np.linspace(1.0, 0.1, 10)
    (kw, ki), (rw, ri) = _both(scores)
    np.testing.assert_array_equal(ki, ri)
    assert np.isnan(kw[2]).all() and np.isnan(rw[2]).all()
    keep = [0, 1, 3]
    np.testing.assert_array_equal(kw[keep], rw[keep])


@pytest.mark.parametrize(
    "rows,grid",
    [
        (4, 1),
        (250, 1),
        (512, 1),
        (1000, 2),
        (4384, 9),
        (8191, 16),
        (16384, 32),
    ],
)
def test_grid_rounds_up_over_the_tuned_block(rows, grid):
    block = min(MAX_BLOCK_ROWS, rows)
    assert -(-rows // block) == grid


V2_MODES = [
    pytest.param("rowmax_chunk128", 512, id="chunk128_b512"),
    pytest.param("rowmax_chunk128", 256, id="chunk128_b256"),
    pytest.param("rowmax_argmax", 512, id="argmax_b512"),
    pytest.param("rowmax_argmax", 256, id="argmax_b256"),
    pytest.param("rowmax_argmax_rt32", 512, id="argmax_rt32_b512"),
    pytest.param("rowmax_argmax_rt32", 256, id="argmax_rt32_b256"),
]


@pytest.mark.parametrize("mode,block", V2_MODES)
@pytest.mark.parametrize("rows", [17, 33, 250, 512, 1000, 1040])
def test_v2_matches_torch_reference_and_partial_blocks(mode, block, rows):
    rng = np.random.default_rng((rows, block))
    scores = rng.random((rows, EXPERTS), dtype=np.float32)
    kw, ki = select(
        jnp.asarray(scores),
        TOPK,
        interpret=True,
        block_rows=block,
        mode=mode,
    )
    rw, ri = rowmax_topk(torch.from_numpy(scores), TOPK)
    np.testing.assert_array_equal(np.asarray(kw), rw.numpy())
    np.testing.assert_array_equal(np.asarray(ki), ri.numpy())


@pytest.mark.parametrize("mode,block", V2_MODES)
def test_v2_real_routing_distribution(mode, block):
    rng = np.random.default_rng(99)
    logits = torch.from_numpy(
        rng.standard_normal((512, EXPERTS), dtype=np.float32) * 2.0
    ).to(torch.bfloat16)
    scores = logits.float().softmax(dim=-1)
    kw, ki = select(
        jnp.asarray(scores.numpy()),
        TOPK,
        interpret=True,
        block_rows=block,
        mode=mode,
    )
    rw, ri = rowmax_topk(scores, TOPK)
    np.testing.assert_array_equal(np.asarray(kw), rw.numpy())
    np.testing.assert_array_equal(np.asarray(ki), ri.numpy())


@pytest.mark.parametrize("mode,block", V2_MODES)
@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(np.nan, id="nan"),
        pytest.param(-np.inf, id="neg_inf"),
        pytest.param(np.finfo(np.float32).min, id="neg_flt_max"),
        pytest.param(-3.0e38, id="exact_neg"),
    ],
)
def test_v2_poisoned_rows_match_reference(mode, block, bad):
    scores = np.full((3, EXPERTS), bad, dtype=np.float32)
    kw, ki = select(
        jnp.asarray(scores),
        TOPK,
        interpret=True,
        block_rows=block,
        mode=mode,
    )
    tw, ti = rowmax_topk(torch.from_numpy(scores), TOPK)
    assert np.isnan(np.asarray(kw)).all()
    assert np.isnan(tw.numpy()).all()
    np.testing.assert_array_equal(np.asarray(ki), ti.numpy())
    for row in np.asarray(ki):
        assert sorted(row.tolist()) == list(range(TOPK))


@pytest.mark.parametrize("mode,block", V2_MODES)
def test_v2_cross_chunk_ties_signed_zero_and_partial_nan(mode, block):
    scores = np.zeros((6, EXPERTS), dtype=np.float32)
    scores[0] = 1.0 / EXPERTS  # all tied
    # Cross-chunk ties (> TOPK tied experts spanning all 4 chunks)
    for col in (125, 127, 128, 255, 256, 383, 384, 511, 12, 13, 140, 260, 390):
        scores[1, col] = 4.0
    # More than TOPK ties within chunk 0 interleaved with chunk 1/2/3 ties
    scores[2, [10, 20, 127, 128, 129, 255, 256, 383, 384, 400, 410, 420]] = 2.5
    scores[2, [100, 200, 300]] = 3.0
    # Signed zero ties
    scores[3, :] = -1.0
    scores[3, [500, 384, 256, 128, 127, 5]] = -0.0
    scores[3, [400, 300, 200, 100, 10, 2]] = 0.0
    # Partial NaN with fewer than TOPK finite entries
    scores[4, :] = np.nan
    scores[4, [5, 130, 390]] = [0.2, 0.5, 0.5]
    # All-negative finite entries above NEG
    scores[5, :] = -10.0
    scores[5, [50, 150, 250, 350, 450]] = -1.0
    kw, ki = select(
        jnp.asarray(scores),
        TOPK,
        interpret=True,
        block_rows=block,
        mode=mode,
    )
    rw, ri = rowmax_topk(torch.from_numpy(scores), TOPK)
    np.testing.assert_array_equal(np.asarray(kw), rw.numpy())
    np.testing.assert_array_equal(np.asarray(ki), ri.numpy())


@pytest.mark.parametrize(
    "mode", ["rowmax_chunk128", "rowmax_argmax", "rowmax_argmax_rt32"]
)
@pytest.mark.parametrize("n,topk", [(128, 10), (300, 10), (512, 1), (2048, 10)])
def test_v2_fallbacks_and_topk1(monkeypatch, mode, n, topk):
    from jax.experimental import pallas as pl

    from vllm_torchtpu.kernels.router_topk import (
        _select_kernel_argmax,
        _select_kernel_chunk128,
    )

    captured_fns = []
    orig_pallas_call = pl.pallas_call

    def spy_pallas_call(*args, **kwargs):
        captured_fns.append((args[0].func, dict(args[0].keywords)))
        return orig_pallas_call(*args, **kwargs)

    monkeypatch.setattr(pl, "pallas_call", spy_pallas_call)
    rng = np.random.default_rng((n, topk))
    scores = rng.random((32, n), dtype=np.float32)
    kw, ki = select(
        jnp.asarray(scores),
        topk,
        interpret=True,
        mode=mode,
    )
    rw, ri = rowmax_topk(torch.from_numpy(scores), topk)
    np.testing.assert_array_equal(np.asarray(kw), rw.numpy())
    np.testing.assert_array_equal(np.asarray(ki), ri.numpy())

    assert len(captured_fns) == 1
    fn, fn_kw = captured_fns[0]
    if mode == "rowmax_chunk128" and (n, topk) == (512, 1):
        assert fn is _select_kernel_chunk128
    elif mode == "rowmax_argmax_rt32":
        assert fn is _select_kernel_argmax and fn_kw["row_tile"] == 32
    else:
        assert fn is _select_kernel_argmax and fn_kw["row_tile"] == 0


def test_v2_env_wiring_and_platform_cache_keys(monkeypatch):
    from jax.experimental import pallas as pl

    from vllm_torchtpu import envs
    from vllm_torchtpu.kernels.router_topk import (
        _select_kernel,
        _select_kernel_argmax,
        _select_kernel_chunk128,
    )
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    assert envs.TPU_MOE_ROUTER_TOPK == "rowmax"
    with pytest.raises(ValueError, match="Unsupported router_topk mode"):
        select(
            jnp.zeros((8, EXPERTS), dtype=jnp.float32),
            TOPK,
            interpret=True,
            mode="bogus",
        )

    captured = []
    orig_pallas_call = pl.pallas_call

    def spy_pallas_call(*args, **kwargs):
        captured.append(
            (args[0].func, dict(args[0].keywords), kwargs["in_specs"][0].block_shape)
        )
        return orig_pallas_call(*args, **kwargs)

    monkeypatch.setattr(pl, "pallas_call", spy_pallas_call)
    scores = np.random.default_rng(7).random((512, EXPERTS), dtype=np.float32)
    rw, ri = rowmax_topk(torch.from_numpy(scores), TOPK)

    for mode, expected_fn, expected_rt in (
        ("rowmax", _select_kernel, None),
        ("rowmax_chunk128", _select_kernel_chunk128, None),
        ("rowmax_argmax", _select_kernel_argmax, 0),
        ("rowmax_argmax_rt32", _select_kernel_argmax, 32),
    ):
        captured.clear()
        kw, ki = select(jnp.asarray(scores), TOPK, interpret=True, mode=mode)
        assert len(captured) == 1
        fn, fn_kw, block_shape = captured[0]
        assert fn is expected_fn
        assert block_shape == (MAX_BLOCK_ROWS, EXPERTS)
        if expected_rt is not None:
            assert fn_kw["row_tile"] == expected_rt
        np.testing.assert_array_equal(np.asarray(kw), rw.numpy())
        np.testing.assert_array_equal(np.asarray(ki), ri.numpy())

    assert "TPU_MOE_ROUTER_TOPK" in TpuPlatform.additional_env_vars
    for removed in (
        "TPU_ROUTER_TOPK_FAST",
        "TPU_ROUTER_TOPK_BLOCK_ROWS",
        "TPU_ROUTER_TOPK_V2",
        "TPU_ROUTER_TOPK_V2_MODE",
    ):
        assert not hasattr(envs, removed)
        assert removed not in TpuPlatform.additional_env_vars


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("n", "topk"),
    [(128, 8), (160, 8), (256, 8), (384, 8), (512, 10)],
)
@pytest.mark.parametrize(
    "mode", ["rowmax_chunk128", "rowmax_argmax", "rowmax_argmax_rt32"]
)
def test_v2_tpu_matches_rowmax_topk(n, topk, mode):
    """Run router_topk v2 on TPU (interpret=False) with ties, poisoned rows,
    and a partial last block against CPU rowmax_topk across expert counts."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU backend")
    rng = np.random.default_rng(123)
    rows = 550  # block=512 -> 1 full block + 38-row partial tail
    scores = rng.random((rows, n), dtype=np.float32)
    scores[0] = 1.0 / n  # all tied
    for col in (125, 127, 128, 255, 256, 383, 384, 511, 12, 13, 140, 260, 390):
        if col < n:
            scores[1, col] = 4.0  # cross-chunk ties
    scores[2] = np.nan
    scores[3] = -np.inf
    scores[4] = np.finfo(np.float32).min
    scores[5, :3] = np.nan
    tie_start = min(300, n - 10)
    scores[5, tie_start : tie_start + 10] = np.linspace(1.0, 0.1, 10)
    # Also place tied + poisoned rows in the partial tail (>= 512).
    scores[520] = 0.5
    scores[521] = np.nan

    fn = jax.jit(
        lambda s: select(
            s,
            topk,
            interpret=False,
            block_rows=512,
            mode=mode,
        )
    )
    kw, ki = fn(jnp.asarray(scores))
    kw_np, ki_np = np.asarray(kw), np.asarray(ki)
    rw, ri = rowmax_topk(torch.from_numpy(scores), topk)
    np.testing.assert_array_equal(ki_np, ri.numpy())
    poisoned = [2, 3, 4, 521]
    assert np.isnan(kw_np[poisoned]).all() and np.isnan(rw.numpy()[poisoned]).all()
    clean = [i for i in range(rows) if i not in poisoned]
    np.testing.assert_array_equal(kw_np[clean], rw.numpy()[clean])


def _biased(rows, experts, seed):
    """Sigmoid-like weights and the bias-shifted scores that rank them."""
    rng = np.random.default_rng(seed)
    weights = rng.random((rows, experts), dtype=np.float32)
    bias = rng.standard_normal((1, experts), dtype=np.float32) * 0.5
    return weights + bias, weights


def _edge_rows(choice, weights):
    """Ties, NaN/-inf rows, and -0.0/subnormal weights a float op would alter."""
    choice[0] = 0.25
    choice[1, 10:25] = 5.0
    weights[2], choice[2] = np.nan, np.nan
    weights[3, :4], choice[3, :4] = np.nan, np.nan
    choice[4] = -np.inf
    choice[5, :3] = 9.0
    weights[5, :3] = [-np.inf, -0.0, np.float32(1e-40)]
    return choice, weights


def _reference(choice, weights, topk):
    """Independent CPU reference: clamp <= NEG, stable argsort, gather weights."""
    clamped = np.where(choice > NEG, choice, NEG)
    ids = np.argsort(-clamped, axis=-1, kind="stable")[:, :topk].astype(np.int32)
    return np.take_along_axis(weights, ids, axis=-1), ids


def _assert_bits_equal(got, want):
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint32), np.asarray(want).view(np.uint32)
    )


@pytest.mark.parametrize(
    ("rows", "experts", "topk"),
    [(8, 64, 6), (108, 256, 8), (512, 512, 10), (1040, 512, 10)],
)
def test_select_with_weights_matches_select_then_gather(rows, experts, topk):
    """Ids rank by the biased scores; weights come bit-for-bit from the other."""
    choice, weights = _edge_rows(*_biased(rows, experts, rows + experts))
    got_w, got_i = select_with_weights(
        jnp.asarray(choice), jnp.asarray(weights), topk, interpret=True
    )
    want_w, want_i = _reference(choice, weights, topk)
    np.testing.assert_array_equal(np.asarray(got_i), want_i)
    _assert_bits_equal(got_w, want_w)


def test_select_with_weights_lowers_to_one_kernel_without_gather_or_sort():
    mesh = AbstractMesh(
        (1,),
        ("x",),
        axis_types=(AxisType.Auto,),
        abstract_device=AbstractDevice("TPU7x", num_cores=1, platform="tpu"),
    )
    spec = jax.ShapeDtypeStruct((108, 256), jnp.float32)
    with use_abstract_mesh(mesh):
        hlo = (
            jax.jit(lambda c, w: router_topk_with_weights(c, w, 8))
            .trace(spec, spec)
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
    assert hlo.count("tpu_custom_call") == 1
    assert "stablehlo.gather" not in hlo and "stablehlo.sort" not in hlo


@pytest.mark.tpu_test
@pytest.mark.parametrize(("rows", "experts", "topk"), [(512, 512, 10), (1040, 256, 8)])
def test_select_with_weights_on_tpu_matches_select_then_gather(rows, experts, topk):
    """Mosaic compile, full and partial blocks, and -0.0 / NaN on the VPU."""
    choice, weights = _edge_rows(*_biased(rows, experts, 7))
    got_w, got_i = jax.jit(select_with_weights, static_argnums=2)(
        jnp.asarray(choice), jnp.asarray(weights), topk
    )
    want_w, want_i = _reference(choice, weights, topk)
    np.testing.assert_array_equal(np.asarray(got_i), want_i)
    _assert_bits_equal(got_w, want_w)
