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

- sp_quant_pallas ("off" vs "2k") is read through ``envs``
  while the quantize op's JAX body traces: one op wrapper, the flag flipped
  (`assert_flag_keeps_placeholders`).
- k29_glue ("" vs "unrot2d+rs8+kvhm") is read from
  ``os.environ`` (msa_fp4.k29_glue) in the JAX bodies ("unrot2d", "rs8",
  "nocat") and, for "kvhm", when the DCP op is built (the head-major write
  and indexed ops): both DCP4 ops are built and compared
  (`assert_same_placeholders`)."""

import pytest
import torch

from tests.models.minimax_m3.experimental import test_msa_index_reuse_fake_tracing as ft
from tests.utils.placeholder_signature import (
    assert_flag_keeps_placeholders,
    assert_same_placeholders,
)
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan

pytest.importorskip("torch_tpu")

SHAPE = dict(ft.SERVED["c64"], dcp=4, g=2)
NUM_TOKENS = (4096, 8192)  # head-parallel steps (>= HEAD_PARALLEL_MIN_TOKENS)
GLUE = ("", "unrot2d+rs8+kvhm")
# Unique op names in this process (op names carry the scale).
_SCALES = {GLUE[0]: ft.SCALE * 3.125, GLUE[1]: ft.SCALE * 3.375}


def test_sp_quant_pallas_keeps_placeholders(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.experimental import sp_o_proj

    assert_flag_keeps_placeholders(
        lambda x: sp_o_proj._quantize_op(x),
        lambda t: (torch.empty((t, 1024), dtype=torch.bfloat16, device="meta"),),
        flag="sp_quant_pallas",
        monkeypatch=monkeypatch,
        set_flag=lambda v: model_plan.pin_value("sp_quant_pallas", v, monkeypatch),
        num_tokens=NUM_TOKENS,
        values=("off", "2k"),
    )


@pytest.fixture(scope="module")
def ops():
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.experimental.ops import msa as msa_ops

    real = dcp_mod.get_dcp_group
    mp = pytest.MonkeyPatch()
    model_plan.pin_value("hp_exchange_overlap_indexer", "1", mp)
    dcp_mod.get_dcp_group = lambda: ft._Group(SHAPE["dcp"])
    built = {}
    try:
        for spec in GLUE:
            model_plan.pin_value("k29_glue", spec, mp)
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
    from vllm_torchtpu.models.minimax_m3.experimental.ops import msa as msa_ops

    model_plan.pin_value("hp_exchange_overlap_indexer", "1", monkeypatch)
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


def test_kv4_gather_keeps_placeholders(ops, monkeypatch):
    """kv4_gather_min_tokens (read while the kvhm path traces): the 4-bit
    group gather adds no compiled-region input."""
    from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
    from vllm_torchtpu.models.minimax_m3.experimental.ops import msa as msa_ops

    model_plan.pin_value("hp_exchange_overlap_indexer", "1", monkeypatch)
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
    packs = []
    real_pack = msa_ops.kv4_gather_step

    def spy(k, replicas):
        packs.append(real_pack(k, replicas))
        return packs[-1]

    monkeypatch.setattr(msa_ops, "kv4_gather_step", spy)

    def fn(q, k, v, iq, ik):
        return op(q, k, v, iq, ik, *caches, meta, **extra)

    def make_args(t):
        return [
            ft._empty((t, SHAPE["heads"], ft.HEAD_DIM), ft.BF16).to("meta"),
            *[ft._empty((t, 1, ft.HEAD_DIM), ft.BF16).to("meta") for _ in range(3)],
            ft._empty((t, ft.HEAD_DIM), ft.BF16).to("meta"),
        ]

    assert_flag_keeps_placeholders(
        fn,
        make_args,
        flag="kv4_gather_min_tokens",
        monkeypatch=monkeypatch,
        num_tokens=NUM_TOKENS,
        values=(0, 1024),
        set_flag=lambda v: model_plan.pin_value(
            "kv4_gather_min_tokens", v, monkeypatch
        ),
    )
    assert True in packs and False in packs, packs
