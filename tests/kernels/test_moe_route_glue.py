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
"""TPU_MOE_ROUTE_GLUE_KERNEL: the routing glue kernel (rows and token-major
flat forms) equals the unfused router tail bit for bit (interpret).

The reference is IEEE f32 in numpy with the renormalization sum paired as
XLA's TPU reduce pairs it, ``(w0 + w2) + (w1 + w3)`` (the served path's bits;
checked against the served XLA tail on TPU by the route_glue microbench)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import moe_route_glue as g

E, K, SCALE = 128, 4, 2.0
DECODE_ROWS = [8, 16, 32, 48, 64, 96, 128, 160, 192, 224, 256]


def _ref(scores, bias, pad, *, renorm=True, scale=SCALE, out_dtype=jnp.bfloat16):
    x = scores + bias[None, :]
    x = np.where(x > g.NEG, x, np.float32(g.NEG)).astype(np.float32)
    # Descending value, ties to the lowest id (stable sort of -x).
    ids = np.argsort(-x, axis=1, kind="stable")[:, :K].astype(np.int32)
    w = np.take_along_axis(scores, ids, axis=1).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        if renorm:
            d = np.maximum(
                (w[:, 0:1] + w[:, 2:3]) + (w[:, 1:2] + w[:, 3:4]), np.float32(1e-20)
            )
            w = (w / d).astype(np.float32)
        if scale != 1.0:
            w = (w * np.float32(scale)).astype(np.float32)
    w = np.asarray(jnp.asarray(w).astype(out_dtype))
    if pad is not None:
        w = np.where(pad[:, None] != 0, np.zeros_like(w), w)
    return w, ids


def _bits(w):
    w = np.asarray(w)
    return w.view(np.uint16) if w.dtype == jnp.bfloat16 else w.view(np.uint32)


def _inputs(rows, seed, *, npad=0, nan_rows=()):
    rng = np.random.default_rng(seed * 7919 + rows)
    logits = rng.standard_normal((rows, E)).astype(np.float32) * 3.0
    if seed % 2:  # coarse logits: many ties and near-ties
        logits = np.round(logits * 4.0) / 4.0
    if seed % 4 == 3:
        logits[: rows // 2] = np.round(logits[: rows // 2])
    scores = np.array(jax.nn.sigmoid(jnp.asarray(logits)))
    bias = (rng.standard_normal(E) * 0.05).astype(np.float32)
    if seed % 4 == 2:
        bias = np.round(bias * 20) / 20
    for r in nan_rows:
        scores[r] = np.nan
    pad = None
    if npad:
        pad = (np.arange(rows) >= rows - npad).astype(np.int32)
    return scores, bias, pad


def _run(
    scores,
    bias,
    pad,
    *,
    flat,
    renorm=True,
    scale=SCALE,
    out_dtype=jnp.bfloat16,
    form=None,
    scores_t=False,
):
    w, i = g.route_glue(
        jnp.asarray(scores.T if scores_t else scores),
        jnp.asarray(bias),
        None if pad is None else jnp.asarray(pad),
        topk=K,
        renorm=renorm,
        scale=scale,
        out_dtype=out_dtype,
        flat=flat,
        form=form,
        scores_t=scores_t,
        interpret=True,
    )
    return np.asarray(w), np.asarray(i)


@pytest.mark.parametrize("rows", DECODE_ROWS)
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_rows_form_bitwise(rows, seed):
    scores, bias, pad = _inputs(rows, seed, npad=seed * 2)
    w, i = _run(scores, bias, pad, flat=False)
    rw, ri = _ref(scores, bias, pad)
    np.testing.assert_array_equal(i, ri)
    np.testing.assert_array_equal(_bits(w), _bits(rw))


@pytest.mark.parametrize("rows", DECODE_ROWS)
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("scores_t", [False, True])
def test_tdec_form_bitwise(rows, seed, scores_t):
    scores, bias, pad = _inputs(rows, seed, npad=seed * 2)
    w, i = _run(scores, bias, pad, flat=False, form="tdec", scores_t=scores_t)
    rw, ri = _ref(scores, bias, pad)
    np.testing.assert_array_equal(i, ri)
    np.testing.assert_array_equal(_bits(w), _bits(rw))


@pytest.mark.parametrize("rows", [512, 1024, 2048])
@pytest.mark.parametrize("seed", [0, 1, 3])
@pytest.mark.parametrize("scores_t", [False, True])
def test_flat_form_bitwise_token_major(rows, seed, scores_t):
    scores, bias, pad = _inputs(rows, seed, npad=37 if seed else 0)
    w, i = _run(scores, bias, pad, flat=True, scores_t=scores_t)
    rw, ri = _ref(scores, bias, pad)
    np.testing.assert_array_equal(i, ri)
    np.testing.assert_array_equal(_bits(w), _bits(rw))
    # The [T, 4] result is the token-major flat array (t * 4 + j).
    np.testing.assert_array_equal(i.reshape(-1)[4 * 5 + 2], ri[5, 2])


@pytest.mark.parametrize("form", ["rows", "tdec", "flat"])
def test_nan_rows_stay_local(form):
    """A NaN row keeps its own NaN weights (padded: zeros) and the other
    rows' bits: the flat interleave moves bits, not values."""
    rows = 512 if form == "flat" else 256
    scores, bias, pad = _inputs(rows, 1, npad=9, nan_rows=(3, 100, rows - 2))
    w, i = _run(scores, bias, pad, flat=False, form=form)
    rw, ri = _ref(scores, bias, pad)
    np.testing.assert_array_equal(i, ri)
    np.testing.assert_array_equal(_bits(w), _bits(rw))
    assert np.isnan(w[3].astype(np.float32)).all()
    assert (w[rows - 2] == 0).all()


@pytest.mark.parametrize("form", ["rows", "tdec", "flat"])
@pytest.mark.parametrize("renorm,scale", [(True, 1.0), (False, 2.5)])
def test_f32_and_options(form, renorm, scale):
    scores, bias, pad = _inputs(1024 if form == "flat" else 192, 2, npad=5)
    w, i = _run(
        scores,
        bias,
        pad,
        flat=False,
        form=form,
        renorm=renorm,
        scale=scale,
        out_dtype=jnp.float32,
    )
    rw, ri = _ref(scores, bias, pad, renorm=renorm, scale=scale, out_dtype=jnp.float32)
    np.testing.assert_array_equal(i, ri)
    np.testing.assert_array_equal(_bits(w), _bits(rw))


def test_forms_agree_and_support():
    scores, bias, pad = _inputs(1536, 3, npad=100)
    a = _run(scores, bias, pad, flat=False)
    b = _run(scores, bias, pad, flat=True)
    np.testing.assert_array_equal(a[1], b[1])
    np.testing.assert_array_equal(_bits(a[0]), _bits(b[0]))
    assert g.flat_supported(1024, 128, 4) and not g.flat_supported(1280, 128, 4)
    assert not g.supported(64, 128, 8) and not g.supported(64, 512, 4)
    assert g.supported(8, 128, 4)
    assert g.tdec_supported(224, 128, 4) and not g.tdec_supported(512, 128, 4)


def test_adapter_gate(monkeypatch):
    """route_glue_applies: off by default; MIN/MAX rows bound the calls."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_tpu")
    from vllm_torchtpu.layers.adapter import router_topk as rta

    assert not rta.route_glue_applies(1024, 128, 4, torch.bfloat16) or rta._GLUE
    monkeypatch.setattr(rta, "_GLUE", True)
    monkeypatch.setattr(rta, "_GLUE_MIN_ROWS", 16)
    monkeypatch.setattr(rta, "_GLUE_MAX_ROWS", 2048)
    assert rta.route_glue_applies(16, 128, 4, torch.bfloat16)
    assert not rta.route_glue_applies(8, 128, 4, torch.bfloat16)
    assert not rta.route_glue_applies(4096, 128, 4, torch.bfloat16)
    assert not rta.route_glue_applies(64, 128, 8, torch.bfloat16)
    assert not rta.route_glue_applies(64, 128, 4, torch.float16)
    monkeypatch.setattr(rta, "_GLUE_MIN_ROWS", 1024)
    monkeypatch.setattr(rta, "_GLUE_MAX_ROWS", 0)
    monkeypatch.setattr(rta, "_GLUE_SMALL_MAX_ROWS", 32)
    assert rta.route_glue_applies(32, 128, 4, torch.bfloat16)
    assert not rta.route_glue_applies(48, 128, 4, torch.bfloat16)
    assert rta.route_glue_applies(8192, 128, 4, torch.bfloat16)
