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
"""msa_fp4_write_rot_min_tokens: `msa.write_fp4` rotates the
K/V rows and index keys of large writes with a Pallas row kernel.

- (host, interpret) `rotate_write_keys` gives the XLA dot's bits for K/V
  ``[T, 1, 128]`` and index keys ``[T, 128]``, and `write_fp4` writes the same
  cache bytes with the flag off and on; a poisoned rotation (one element's
  bits changed) is caught by the same comparison.
- Below the threshold, off, or rows not a whole number of blocks: the XLA dot.
- The 4-bit DCP2 op keeps its compiled region's placeholder lists with the
  flag off and on, and traces under ``torch.compile(fullgraph=True)`` with it
  on (the flag lives in the JAX body, which Dynamo never runs).
"""

import numpy as np
import pytest
import torch

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan

SLOT = "msa_fp4_write_rot_min_tokens"


@pytest.fixture
def interp(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_fp4

    monkeypatch.setattr(msa_fp4, "ROT_INTERPRET", True)
    return msa_fp4


def _bf16(rng, shape):
    import jax.numpy as jnp

    return jnp.asarray(rng.standard_normal(shape) * 3, jnp.bfloat16)


def test_rotate_write_keys_same_bits(interp, monkeypatch):
    import jax

    msa_fp4 = interp
    rng = np.random.default_rng(0)
    for shape in ((1024, 1, 128), (2048, 2, 128), (1536, 128)):
        x = _bf16(rng, shape)
        model_plan.pin_value(SLOT, None, monkeypatch)
        jax.clear_caches()
        ref = np.asarray(jax.jit(msa_fp4.rotate_write_keys)(x))
        model_plan.pin_value(SLOT, "1024", monkeypatch)
        jax.clear_caches()
        got = np.asarray(jax.jit(msa_fp4.rotate_write_keys)(x))
        assert got.dtype == np.float32 and got.shape == ref.shape
        assert np.array_equal(got.view(np.uint32), ref.view(np.uint32)), shape
        # Poison control: one flipped low bit is caught by the same check.
        bad = got.copy().reshape(-1)
        bad[rng.integers(bad.size)] = np.nextafter(bad[0], np.inf)
        bad = bad.reshape(got.shape)
        assert not np.array_equal(bad.view(np.uint32), ref.view(np.uint32))


def test_rotate_write_keys_routes(interp, monkeypatch):
    import jax

    msa_fp4 = interp
    calls = []
    real = msa_fp4.pl.pallas_call

    def spy(*a, **kw):
        calls.append(kw.get("name"))
        return real(*a, **kw)

    monkeypatch.setattr(msa_fp4.pl, "pallas_call", spy)
    x = _bf16(np.random.default_rng(1), (1024, 1, 128))
    for spec, shape, want in (
        ("", (1024, 1, 128), 0),
        ("0", (1024, 1, 128), 0),
        ("2048", (1024, 1, 128), 0),  # below the threshold
        ("8", (1000, 1, 128), 0),  # rows not whole 256-row blocks
        ("1024", (1024, 1, 128), 1),
    ):
        model_plan.pin_value(SLOT, spec, monkeypatch)
        calls.clear()
        jax.clear_caches()
        jax.jit(msa_fp4.rotate_write_keys).lower(x[: shape[0]])
        assert calls.count("minimax_m3_hadamard_write_rows") == want, (spec, shape)
    with pytest.raises(ValueError):
        model_plan.pin_value(SLOT, "x", monkeypatch)


def test_write_fp4_same_cache_bytes(interp, monkeypatch):
    from tests.models.minimax_m3.experimental import test_msa_write_runs_in_kernel as w
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa

    msa_fp4 = interp
    rng = np.random.default_rng(2)
    # 4 requests of 256 new rows: 1024 tokens, whole Pallas blocks.
    caches, (k, v, ik), pages, pos = w._case(
        rng, 1, [256] * 4, [0, 0, 0, 0], pages_total=40
    )
    model_plan.pin_value(w.SLOT, "0", monkeypatch)  # the XLA write path (no in-kernel runs)
    outs = {}
    for spec in ("", "512"):
        model_plan.pin_value(SLOT, spec, monkeypatch)
        outs[spec] = msa.write_fp4(
            *caches, k, v, ik, pages, pos, max_num_seqs=5, interpret=True
        )
    for a, b in zip(outs[""], outs["512"]):
        a, b = np.asarray(msa_fp4.pages_of(a)), np.asarray(msa_fp4.pages_of(b))
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(np.asarray(outs["512"][0]), np.asarray(caches[0]))


# --- compiled-region checks of the DCP2 op (torch_tpu) ---

NUM_TOKENS = (8192, 16384)


@pytest.fixture(scope="module")
def dcp_op():
    pytest.importorskip("torch_tpu")
    from tests.models.minimax_m3.experimental import test_msa_index_reuse_fake_tracing as ft
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.experimental.ops import msa as msa_ops

    shape = dict(ft.SERVED["c48"])
    real = dcp_mod.get_dcp_group
    dcp_mod.get_dcp_group = lambda: ft._Group(shape["dcp"])
    try:
        built = msa_ops.get_msa_dcp_op(
            ft.SCALE * 3.625, ft.TOPK, 0, 1, shape["dcp"], shape["reps"],
            fp4=True, decode_rows=8,
        )  # fmt: skip
    finally:
        dcp_mod.get_dcp_group = real
    yield built, shape, ft
    msa_ops.get_msa_dcp_op.cache_clear()


def _op_call(dcp_op):
    built, shape, ft = dcp_op
    meta = ft._Metadata(
        *[t.to("meta") for t in ft._meta(shape)], ft._empty((3,), ft.I32).to("meta")
    )
    caches = [ft._kv(shape).to("meta"), ft._index(shape).to("meta")]
    extra = dict(
        dcp_rank=ft._empty((1,), ft.I32).to("meta"),
        scale_cache=ft._scale(shape).to("meta"),
        hadamard=ft._empty((ft.HEAD_DIM, ft.HEAD_DIM), ft.BF16).to("meta"),
    )

    def fn(q, k, v, iq, ik):
        return built(q, k, v, iq, ik, *caches, meta, **extra)

    def make_args(t):
        return [
            ft._empty((t, shape["heads"], ft.HEAD_DIM), ft.BF16).to("meta"),
            ft._empty((t, 1, ft.HEAD_DIM), ft.BF16).to("meta"),
            ft._empty((t, 1, ft.HEAD_DIM), ft.BF16).to("meta"),
            ft._empty((t, 1, ft.HEAD_DIM), ft.BF16).to("meta"),
            ft._empty((t, ft.HEAD_DIM), ft.BF16).to("meta"),
        ]

    return fn, make_args


def test_write_rot_keeps_placeholders(dcp_op, monkeypatch):
    from tests.utils.placeholder_signature import assert_flag_keeps_placeholders

    fn, make_args = _op_call(dcp_op)
    assert_flag_keeps_placeholders(
        fn,
        make_args,
        flag=SLOT,
        monkeypatch=monkeypatch,
        set_flag=lambda v: model_plan.pin_value(SLOT, v, monkeypatch),
        num_tokens=NUM_TOKENS,
        values=("", "4096", "1024"),
    )


def test_write_rot_dynamo_fullgraph(dcp_op, monkeypatch):
    built, shape, ft = dcp_op
    model_plan.pin_value(SLOT, "4096", monkeypatch)
    fn, make_args = _op_call(dcp_op)
    num = NUM_TOKENS[0]
    torch._dynamo.reset()
    out = torch.compile(lambda *a: fn(*a) + 1, backend="eager", fullgraph=True)(
        *make_args(num)
    )
    assert out.numel() == num * shape["heads"] * ft.HEAD_DIM
