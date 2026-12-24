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
"""The K29 flags keep the compiled region's placeholder lists
(tests/utils/placeholder_signature.py), at head-parallel token counts:

- TPU_MINIMAX_M3_SP_QUANT_PALLAS ("off" vs "2k") is read through ``envs``
  while the quantize op's JAX body traces: one op wrapper, the flag flipped
  (`assert_flag_keeps_placeholders`).
- TPU_MINIMAX_M3_K29_GLUE ("" vs "unrot2d+rs8+kvhm") is read from
  ``os.environ`` (msa_fp4.k29_glue) in the JAX bodies ("unrot2d", "rs8",
  "nocat") and, for "kvhm", when the DCP op is built (the head-major write
  and indexed ops): both DCP4 ops are built and compared
  (`assert_same_placeholders`).
- TPU_MINIMAX_M3_KV4_GATHER_MIN_TOKENS (0 vs 1024) is read through ``envs``
  while the kvhm path traces, and TPU_MINIMAX_M3_HP_FOLD_HEAD_MAJOR /
  TPU_MINIMAX_M3_INDEXER_UNFOLD_PICKS inside the indexed op's JAX body
  (`assert_flag_keeps_placeholders`)."""

import pytest
import torch

from tests.models.minimax_m3 import test_msa_index_reuse_fake_tracing as ft
from tests.utils.placeholder_signature import (
    assert_flag_keeps_placeholders,
    assert_same_placeholders,
)

pytest.importorskip("torch_tpu")

SHAPE = dict(ft.SERVED["c64"], dcp=4, g=2)
NUM_TOKENS = (4096, 8192)  # head-parallel steps (>= HEAD_PARALLEL_MIN_TOKENS)
GLUE = ("", "unrot2d+rs8+kvhm")
# Unique op names in this process (op names carry the scale).
_SCALES = {GLUE[0]: ft.SCALE * 3.125, GLUE[1]: ft.SCALE * 3.375}


def test_sp_quant_pallas_keeps_placeholders(monkeypatch):
    from vllm_torchtpu.models.minimax_m3 import sp_o_proj

    assert_flag_keeps_placeholders(
        lambda x: sp_o_proj._quantize_op(x),
        lambda t: (torch.empty((t, 1024), dtype=torch.bfloat16, device="meta"),),
        flag="TPU_MINIMAX_M3_SP_QUANT_PALLAS",
        monkeypatch=monkeypatch,
        num_tokens=NUM_TOKENS,
        values=("off", "2k"),
    )


@pytest.fixture(scope="module")
def ops():
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.ops import msa as msa_ops

    real = dcp_mod.get_dcp_group
    mp = pytest.MonkeyPatch()
    mp.setenv("TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER", "1")
    dcp_mod.get_dcp_group = lambda: ft._Group(SHAPE["dcp"])
    built = {}
    try:
        for spec in GLUE:
            mp.setenv("TPU_MINIMAX_M3_K29_GLUE", spec)
            built[spec] = msa_ops.get_msa_dcp_op(
                _SCALES[spec], ft.TOPK, 0, 1, SHAPE["dcp"], SHAPE["reps"],
                fp4=True, decode_rows=4,
            )  # fmt: skip
    finally:
        dcp_mod.get_dcp_group = real
    yield built
    mp.undo()
    msa_ops.get_msa_dcp_op.cache_clear()


def test_k29_glue_keeps_placeholders(ops, monkeypatch):
    from vllm_torchtpu.models.minimax_m3.ops import msa as msa_ops

    monkeypatch.setenv("TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER", "1")
    meta = ft._Metadata(
        *[t.to("meta") for t in ft._meta(SHAPE)], ft._empty((3,), ft.I32).to("meta")
    )
    caches = [ft._kv(SHAPE).to("meta"), ft._index(SHAPE).to("meta")]
    extra = dict(
        dcp_rank=ft._empty((1,), ft.I32).to("meta"),
        scale_cache=ft._scale(SHAPE).to("meta"),
        hadamard=ft._empty((ft.HEAD_DIM, ft.HEAD_DIM), ft.BF16).to("meta"),
    )
    hm_calls = []
    real_hm = msa_ops.gather_group_kv_head_major

    def spy(*args, **kwargs):
        hm_calls.append(args[0].shape[0])
        return real_hm(*args, **kwargs)

    monkeypatch.setattr(msa_ops, "gather_group_kv_head_major", spy)

    def variant(spec):
        op = ops[spec]

        def fn(q, k, v, iq, ik):
            # The read-at-trace levers ("unrot2d", "rs8") act inside the JAX
            # bodies only, which Dynamo does not run.
            return op(q, k, v, iq, ik, *caches, meta, **extra)

        return fn

    def make_args(t):
        return [
            ft._empty((t, SHAPE["heads"], ft.HEAD_DIM), ft.BF16).to("meta"),
            ft._empty((t, 1, ft.HEAD_DIM), ft.BF16).to("meta"),
            ft._empty((t, 1, ft.HEAD_DIM), ft.BF16).to("meta"),
            ft._empty((t, 1, ft.HEAD_DIM), ft.BF16).to("meta"),
            ft._empty((t, ft.HEAD_DIM), ft.BF16).to("meta"),
        ]

    assert_same_placeholders(
        {f"K29_GLUE={s!r}": variant(s) for s in GLUE}, make_args, NUM_TOKENS
    )
    assert hm_calls, "the kvhm variant did not take the head-major gather"


def _kvhm_call(ops, monkeypatch):
    monkeypatch.setenv("TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER", "1")
    meta = ft._Metadata(
        *[t.to("meta") for t in ft._meta(SHAPE)], ft._empty((3,), ft.I32).to("meta")
    )
    caches = [ft._kv(SHAPE).to("meta"), ft._index(SHAPE).to("meta")]
    extra = dict(
        dcp_rank=ft._empty((1,), ft.I32).to("meta"),
        scale_cache=ft._scale(SHAPE).to("meta"),
        hadamard=ft._empty((ft.HEAD_DIM, ft.HEAD_DIM), ft.BF16).to("meta"),
    )
    op = ops[GLUE[1]]

    def fn(q, k, v, iq, ik):
        return op(q, k, v, iq, ik, *caches, meta, **extra)

    def make_args(t):
        return [
            ft._empty((t, SHAPE["heads"], ft.HEAD_DIM), ft.BF16).to("meta"),
            *[ft._empty((t, 1, ft.HEAD_DIM), ft.BF16).to("meta") for _ in range(3)],
            ft._empty((t, ft.HEAD_DIM), ft.BF16).to("meta"),
        ]

    return fn, make_args


@pytest.mark.parametrize(
    "flag", ["TPU_MINIMAX_M3_HP_FOLD_HEAD_MAJOR", "TPU_MINIMAX_M3_INDEXER_UNFOLD_PICKS"]
)
def test_indexer_flags_keep_placeholders(ops, monkeypatch, flag):
    fn, make_args = _kvhm_call(ops, monkeypatch)
    assert_flag_keeps_placeholders(
        fn,
        make_args,
        flag=flag,
        monkeypatch=monkeypatch,
        num_tokens=NUM_TOKENS,
    )


def test_kv4_gather_keeps_placeholders(ops, monkeypatch):
    """The 4-bit group gather adds no compiled-region input."""
    from vllm_torchtpu.models.minimax_m3.ops import msa as msa_ops

    fn, make_args = _kvhm_call(ops, monkeypatch)
    packs = []
    real_pack = msa_ops.kv4_gather_step

    def spy(k, replicas):
        packs.append(real_pack(k, replicas))
        return packs[-1]

    monkeypatch.setattr(msa_ops, "kv4_gather_step", spy)

    assert_flag_keeps_placeholders(
        fn,
        make_args,
        flag="TPU_MINIMAX_M3_KV4_GATHER_MIN_TOKENS",
        monkeypatch=monkeypatch,
        num_tokens=NUM_TOKENS,
        values=(0, 1024),
    )
    assert True in packs and False in packs, packs
