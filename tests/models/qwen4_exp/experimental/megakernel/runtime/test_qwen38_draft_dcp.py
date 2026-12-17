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
"""The MK draft sizes its DCP split from the draft layer pool, not the target; it and
the MTP greedy tail take their vocab shard from the LM head's partition, whatever
layout stores it."""

from types import SimpleNamespace

import pytest
import torch
import vllm.model_executor.layers.vocab_parallel_embedding as vpe

from tests.models.qwen4_exp.experimental.qwen38_test_utils import pin_plan, set_features
from vllm_torchtpu.models.qwen4_exp.experimental import mtp as mtp_module
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
    qwen38_draft,
    qwen38_driver,
    qwen38_wholestep,
)


@pytest.mark.parametrize(
    ("main_dcp", "mtp_dcp", "expected"),
    [(0, False, 1), (2, False, 1), (2, True, 2), (0, True, 1)],
)
def test_draft_kv_dcp_follows_the_draft_layer(monkeypatch, main_dcp, mtp_dcp, expected):
    # qsa.py: the draft layer splits its main KV only with VLLM_TPU_QSA_MTP_KV_DCP.
    # main_kv_dcp() reads the model plan on this branch.
    pin_plan(monkeypatch, VLLM_TPU_QSA_MAIN_KV_DCP=main_dcp)
    set_features(monkeypatch, VLLM_TPU_QSA_MTP_KV_DCP=mtp_dcp)
    assert qwen38_draft.draft_kv_dcp() == expected


@pytest.mark.parametrize("fp8", [False, True])
def test_draft_head_follows_draft_lm_head_fp8(monkeypatch, fp8):
    # The MK draft's lm_head is FP8 exactly when the stock draft head and the MTP
    # greedy tail are (VLLM_TPU_DRAFT_LM_HEAD_FP8); its smalls stay 128-lane rows.
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import planner
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.exec_spec import (
        ExecSpec,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models import qwen38
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_wholestep_call import (
        wholestep_tiles,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep.tail import (
        LM_SCALE,
    )

    set_features(monkeypatch, VLLM_TPU_DRAFT_LM_HEAD_FP8=fp8)
    R, V = 8, 31040
    spec = qwen38_draft.draft_spec(
        qwen38.FULL, R, budget=2048, max_groups=1024, vocab_shard=V
    )
    ex = ExecSpec(R=R, B=4, T=1, ctx=128, tiles=wholestep_tiles(4, 1024))
    plan = planner.plan(spec, ex)
    assert (LM_SCALE in plan.smalls_layout) == fp8
    # MkDraft packs 'smalls' flat as [S / 128, 128] (VLLM_TPU_MK_OWN_OPERANDS).
    assert plan.smalls_width % 128 == 0, plan.smalls_width


# vLLM's [vocab shard, hidden], and [hidden, vocab shard] as tpu_lm_head_hidden_major
# or an FP8 linear method stores it; the tail packer reads either
# (`qwen38_weights.kn`).
HEAD_LAYOUTS = [(40, 16), (16, 40)]


def _lm_head(stored):
    """A 40-row shard of an 80-token vocab over 2 ranks, its weight shaped `stored`."""
    head = vpe.ParallelLMHead.__new__(vpe.ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.weight = torch.nn.Parameter(torch.zeros(stored), requires_grad=False)
    head.num_embeddings_per_partition = 40
    head.org_vocab_size = 80
    return head


@pytest.mark.parametrize("stored", HEAD_LAYOUTS)
def test_mk_draft_takes_the_vocab_shard_of_the_head_partition(monkeypatch, stored):
    class Packing(Exception):
        pass

    def stop(attn):
        raise Packing

    # Past the vocab check, MkDraft builds the draft layer's cache view first.
    monkeypatch.setattr(qwen38_wholestep, "qsa_layer_cache", stop)
    attn = SimpleNamespace(
        prefix="mtp", main_cache_name="main", compressed_cache_name="compressed"
    )
    layer = SimpleNamespace(self_attn=attn)
    draft = SimpleNamespace(
        model=SimpleNamespace(layers=[layer]), lm_head=_lm_head(stored)
    )
    with pytest.raises(Packing):
        qwen38_draft.MkDraft(
            draft,
            None,
            SimpleNamespace(size=2),
            None,
            None,
            budget=1,
            max_groups=1,
            norm_eps=1e-6,
            rotary_dim=64,
        )


@pytest.mark.parametrize("stored", HEAD_LAYOUTS)
def test_mtp_greedy_tail_takes_the_vocab_shard_of_the_head_partition(
    monkeypatch, stored
):
    set_features(
        monkeypatch,
        VLLM_TPU_MTP_DRAFT_ROWS=True,
        VLLM_TPU_FUSED_DRAFT_LOOP=True,
        VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY=False,
        VLLM_TPU_MK_ALLOW_FALLBACK=False,
    )

    def attach(draft, g, mesh, kind, buckets, greedy_kind):
        return greedy_kind

    # Each kind stands in as its `tail` spec, the attached tail as its greedy kind.
    monkeypatch.setattr(qwen38_driver, "MtpTailKind", lambda *args, tail=None: tail)
    monkeypatch.setattr(qwen38_driver, "MtpTail", attach)
    draft = mtp_module.Qwen4ExpMTP.__new__(mtp_module.Qwen4ExpMTP)
    torch.nn.Module.__init__(draft)
    # 2 heads x 8 dims over 2 ranks: an 8-wide o_proj shard.
    attn = SimpleNamespace(o_proj=SimpleNamespace(weight=torch.zeros(16, 8)))
    draft.model = SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)])
    draft.lm_head = _lm_head(stored)
    draft.logits_processor = SimpleNamespace(soft_cap=None, scale=1.0)
    driver = qwen38_driver.Qwen38SegmentDriver.__new__(
        qwen38_driver.Qwen38SegmentDriver
    )
    driver.__dict__.update(
        g=SimpleNamespace(NH=2, HD=8),
        mesh=SimpleNamespace(size=2),
        buckets=(4,),
        segments=SimpleNamespace(layout=None, write_ckpts=None),
        mtp_greedy=True,
    )
    driver._attach_mtp_tail(SimpleNamespace(drafter=SimpleNamespace(draft_model=draft)))
    assert draft.model.mk_tail["vocab_shard"] == 40
