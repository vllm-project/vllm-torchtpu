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
"""The R1 PD levers at the PD shapes (Pallas interpret mode, CPU):

- decode (TP 8 / DCP 8, max-model-len 1M): one rank's block-table rows of
  1024 pages (1M / 128 / 8), per-rank contexts up to ~19K tokens (150K / 8),
  8-row DSpark K7 verify steps. The R1 indexer decode tiles and the "heads"
  fold give the PD profile's bits.
- prefill: the 4-bit write's Pallas row rotation on 8192- and 16384-token
  chunks gives the XLA rotation's bits.
"""

import numpy as np
import pytest

from tests.models.minimax_m3.experimental import (
    test_minimax_m3_msa_index_fold_opt as fold_t,
)
from tests.models.minimax_m3.experimental import (
    test_minimax_m3_msa_indexer_decode_opt as dec_t,
)
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental import profiles

PD_DECODE = profiles.PROFILES["agentx-disagg-decode"]
DCP8_ROW_PAGES = 1024
# Per-rank contexts (tokens) of a DCP-8 decode batch: short to ~150K / 8.
DCP8_CTX = [128 * 150 + 17, 128 * 20, 128 * 97 + 1, 128 * 3 + 5, 128 * 64]
MAX_SEQS = 8


def test_indexer_decode_r1_same_bits_dcp8_rows(monkeypatch):
    args, cu = dec_t._case(11, DCP8_CTX, MAX_SEQS, DCP8_ROW_PAGES)
    pd = PD_DECODE["indexer_decode_opt"][0]
    r1 = profiles.R1_DECODE["indexer_decode_opt"]
    base = dec_t._valid(dec_t._run(monkeypatch, "", args), cu, DCP8_CTX)
    for spec in (pd, r1):
        got = dec_t._valid(dec_t._run(monkeypatch, spec, args), cu, DCP8_CTX)
        for b, g in zip(base, got):
            assert np.isfinite(b).all()
            np.testing.assert_array_equal(g, b)
    # pages256 takes effect at these rows (1024 = 4 x 256): another program.
    assert dec_t._run(monkeypatch, r1, args, lower=True) != dec_t._run(
        monkeypatch, pd, args, lower=True
    )


@pytest.mark.parametrize("padding", [0, 8])
def test_index_fold_heads_same_bits_dcp8_rows(monkeypatch, padding):
    model_plan.pin_value(
        "indexer_decode_opt", profiles.R1_DECODE["indexer_decode_opt"], monkeypatch
    )
    q_lens = [8] * len(DCP8_CTX)
    args, cu = fold_t._case(
        13, DCP8_CTX, q_lens, sum(q_lens) + padding, MAX_SEQS, DCP8_ROW_PAGES
    )
    base = fold_t._run(monkeypatch, PD_DECODE["index_fold_opt"][0], args)
    got = fold_t._run(monkeypatch, profiles.R1_DECODE["index_fold_opt"], args)
    assert got.shape == base.shape
    for i, c in enumerate(DCP8_CTX):
        pages = -(-c // fold_t.S)
        b = base[:, cu[i] : cu[i + 1], :pages]
        assert np.isfinite(b).all()
        np.testing.assert_array_equal(got[:, cu[i] : cu[i + 1], :pages], b)


@pytest.mark.parametrize("tokens", [8192, 16384])
@pytest.mark.parametrize("shape_tail", [(1, 128), (128,)])
def test_write_rot_same_bits_prefill_chunks(monkeypatch, tokens, shape_tail):
    import jax
    import jax.numpy as jnp

    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_fp4

    monkeypatch.setattr(msa_fp4, "ROT_INTERPRET", True)
    rng = np.random.default_rng(tokens)
    x = jnp.asarray(rng.standard_normal((tokens, *shape_tail)) * 3, jnp.bfloat16)
    model_plan.pin_value("msa_fp4_write_rot_min_tokens", "0", monkeypatch)
    jax.clear_caches()
    ref = np.asarray(jax.jit(msa_fp4.rotate_write_keys)(x))
    model_plan.pin_value(
        "msa_fp4_write_rot_min_tokens",
        profiles.R1_PREFILL["msa_fp4_write_rot_min_tokens"],
        monkeypatch,
    )
    calls = []
    real = msa_fp4.pl.pallas_call

    def spy(*a, **kw):
        calls.append(kw.get("name"))
        return real(*a, **kw)

    monkeypatch.setattr(msa_fp4.pl, "pallas_call", spy)
    jax.clear_caches()
    got = np.asarray(jax.jit(msa_fp4.rotate_write_keys)(x))
    assert calls.count("minimax_m3_hadamard_write_rows") == 1  # the row kernel ran
    assert np.array_equal(got.view(np.uint32), ref.view(np.uint32))


@pytest.mark.parametrize(
    "profile",
    [
        "agentx-disagg-decode",
        "agentx-disagg-decode-r1",
        # decode_q_prerotate: the op built with pre-rotated queries.
        "agentx-disagg-decode-r1-wide-c-dt3-r5",
    ],
)
def test_dcp8_decode_op_builds_and_traces_under_profile(monkeypatch, profile):
    """The served DCP-8 decode op (c64 geometry: TP 8, 4 KV heads per DCP-8
    group, 4-bit caches, index reuse, 8-row K7 steps) under every knob of
    `profile`: its jax_ops construct with torch_tpu and a Full then a Shared
    layer trace with the symbolic token dim (torch_tpu fake mode)."""
    pytest.importorskip("torch_tpu")
    import torch

    from tests.models.minimax_m3.experimental import (
        test_msa_index_reuse_fake_tracing as ft,
    )
    from tests.models.minimax_m3.experimental.test_plan import _config
    from vllm_torchtpu.distributed import dcp as dcp_mod

    values = model_plan.knob_values(
        _config(tp=8, dcp=8, additional={"model_plan": {"profile": profile}})
    )
    for slot, value in values.items():
        model_plan.pin_value(slot, value, monkeypatch)
    shape = ft.SERVED["c64"]
    msa_ops = ft._ops()
    # Unique op names per profile.
    scale = ft.SCALE * {"r1": 1.125, "r5": 1.1875}.get(profile[-2:], 1.0625)
    qr = {"queries_prerotated": True} if values.get("decode_q_prerotate") else {}
    real = dcp_mod.get_dcp_group
    dcp_mod.get_dcp_group = lambda: ft._Group(shape["dcp"])
    try:
        op = ft._keep(
            ("r1", profile),
            lambda: msa_ops.get_msa_dcp_op(
                scale, ft.TOPK, 0, 1, shape["dcp"], shape["reps"],
                fp4=True, decode_rows=8, index_reuse=True, **qr,
            ),
        )  # fmt: skip
    finally:
        dcp_mod.get_dcp_group = real
    mode, seed = ft._mode()
    with mode:
        num = seed.shape[0]
        step = {}
        full = ft._layer_call(op, shape, num, {"index_reuse": step, "full": True})
        shared = ft._layer_call(op, shape, num, {"index_reuse": step, "full": False})
    assert set(step) == {"candidates"}
    for got in (full, shared):
        assert any(isinstance(d, torch.SymInt) for d in got.shape)
