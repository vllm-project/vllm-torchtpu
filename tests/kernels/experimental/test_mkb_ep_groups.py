# SPDX-License-Identifier: Apache-2.0
"""ep_chain.ep_groups (the MKB chain microbenchmark) groups the EP segment like the served
TPU_MINIMAX_M3_MK_BACKBONE_NL_EP plan (mkb_backbone._groups with nl_ep)."""

import pytest

from vllm_torchtpu.kernels.experimental.mkb import ep_chain
from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb


def _served_ep_spans(aux, nl_ep):
    S_ = mb.LayerSite
    sites = [S_(i, None, "ka" if i < 26 else "ep", 2 * (i % 4), i - 3, None, ()) for i in range(3, 60)]
    return [(x[0][0].idx, x[0][-1].idx) for x in mb._groups(sites, set(aux), 4, nl_ep=nl_ep) if x[0][0].idx >= 26]


@pytest.mark.parametrize("aux,nl", [((46,), 32), ((), 34), ((46,), 8), ((30, 46), 20)])
def test_ep_groups_match_served_plan(aux, nl):
    got = [(26 + g[0], 26 + g[-1]) for g in ep_chain.ep_groups(26, 34, nl, aux)]
    assert got == _served_ep_spans(aux, nl)


def test_ep_groups_c16_lean():
    assert ep_chain.ep_groups(26, 34, 32, {46}) == [list(range(0, 20)), list(range(20, 33)), [33]]


def test_cfg_defaults_keep_aligned_groups():
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases

    c = cases.Cfg()
    assert c.ep_nl == 0 and c.ep_aux == ""
