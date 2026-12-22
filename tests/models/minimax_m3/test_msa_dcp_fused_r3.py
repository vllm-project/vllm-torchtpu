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
"""TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT items ``qx`` (candidates sent first,
late query wait), ``rk`` (ranked candidate merge) and ``kr`` (strided key
rows) on the served c16 combination (4-bit KV on a shared scale page,
max-free + MXU mask, rows+mt+pk+rp+et, with and without ``cs``):

- `msa_dcp._merge_kernel_rank_t` picks exactly `_merge_kernel_t`'s and
  `merge_candidates`' selection, ties and missing candidates included;
- the fused call with the new items matches the unfused call bit for bit on
  a 2-device CPU platform, at the c16 fused buckets (T 8..48);
- with ``cs`` (local top-k folded into the call) the new items match the
  served chain bit for bit;
- a dropped pick (`msa_dcp._MUTATE_RANK`) and mirrored key rows
  (`msa_dcp_fused._MUTATE_KR`) are caught by the same oracle;
- deviceless tpu7x compiles at every c16 decode bucket (T <= 48)."""

import functools
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from tests.models.minimax_m3.test_dcp_merge_lane_select import _candidates
from tests.models.minimax_m3.test_msa_dcp_fused import _run
from tests.models.minimax_m3.test_msa_dcp_fused_es import _bench_smoke, _compile
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_dcp_fused

TOPK = 16
# The served c16 fused options (without cs, which the scores path adds).
STACK = "rows+mt+pk+rp+et"
NEW = "qx+rk+kr"
C16_STEPS = [
    ("5000", "0", "1"),  # T 8: one tile, partner candidates matter
    ("6000,2600", "0", "0"),  # T 16
    ("5000,3000,700", "8", "0"),  # T 32: a short request + a padding tile
    ("6000,2600,4100,900,3300", "8", "0"),  # T 48 (the c16 fused max)
]


def _merge(kernel, c):
    rows = c.shape[1]

    def body(c_ref, o_ref):
        kernel(c_ref, o_ref, topk=TOPK)

    return np.asarray(
        pl.pallas_call(
            body,
            out_shape=jax.ShapeDtypeStruct((rows, TOPK), jnp.int32),
            interpret=True,
        )(c)
    )


@pytest.mark.parametrize("rows", [8, 32, 48, 96])
@pytest.mark.parametrize(
    "ties,missing", [(False, 0.0), (True, 0.0), (True, 0.3), (False, 1.0)]
)
def test_rank_merge_matches_sequential(rows, ties, missing):
    rng = np.random.default_rng(rows + int(ties) * 3 + int(missing * 10))
    c = _candidates(rng, 2, rows, TOPK, ties, missing)
    want = _merge(msa_dcp._merge_kernel_t, c)
    np.testing.assert_array_equal(_merge(msa_dcp._merge_kernel_rank_t, c), want)
    np.testing.assert_array_equal(np.asarray(msa_dcp.merge_candidates(c, TOPK)), want)


@pytest.mark.parametrize("rows", [8, 32, 96])
@pytest.mark.parametrize("ties,missing", [(True, 0.0), (True, 0.3), (False, 1.0)])
def test_merge_f32_blocks_matches(rows, ties, missing):
    """`_merge_kernel_t` f32_blocks (the c32 split layer's) picks its int32 picks."""
    c = _candidates(np.random.default_rng(rows + 7 * int(ties) + int(missing * 10)), 2, rows, TOPK, ties, missing)
    f32 = functools.partial(msa_dcp._merge_kernel_t, f32_blocks=True)
    np.testing.assert_array_equal(_merge(f32, c), _merge(msa_dcp._merge_kernel_t, c))


def test_rank_merge_mutation_detected(monkeypatch):
    c = _candidates(np.random.default_rng(5), 2, 16, TOPK, True, 0.0)
    want = _merge(msa_dcp._merge_kernel_t, c)
    monkeypatch.setattr(msa_dcp, "_MUTATE_RANK", True)
    assert not np.array_equal(_merge(msa_dcp._merge_kernel_rank_t, c), want)


def test_opt_items_parse():
    assert msa_dcp_fused.fused_opt(STACK + "+cs+" + NEW) == {
        "rows", "mt", "pk", "rp", "et", "cs", "qx", "rk", "kr",
    }  # fmt: skip


@pytest.mark.parametrize("ctx,pad,control", C16_STEPS)
@pytest.mark.parametrize("new", ["qx", "rk", "kr", NEW])
def test_new_items_on_stack_match_unfused_bitwise(new, ctx, pad, control):
    """Each new item, and all three, on the served stack (1024-page tables:
    rp's windows past one 24-row window): bit for bit the unfused call's."""
    _run("fp4", ctx, pad, control, f"shared,maxfree,bigtable,opt={STACK}+{new}")


@pytest.mark.parametrize("ctx,pad,control", [C16_STEPS[0], C16_STEPS[3]])
def test_new_items_without_rows_match_unfused_bitwise(ctx, pad, control):
    """The new items on the plain call (whole table in SMEM, sequential
    merge, no packed operands): bit for bit the unfused call's."""
    _run("fp4", ctx, pad, control, "shared,maxfree,opt=" + NEW)


@pytest.mark.parametrize("tokens", [8, 24])
def test_new_items_with_cs_match_chain_bitwise(tokens):
    """With ``cs`` (local top-k folded into the call, as served at c16): the
    stack plus the new items, folded, against the served chain (separate
    candidates call, then the fused call with the stack); a different
    forced-local count must show."""
    s, n = STACK, f"{STACK}+{NEW}"
    row = _bench_smoke(
        tokens,
        f"chain={s}/,fold={n}//MSAFLOOR_FOLD:1,fault={n}//MSAFLOOR_FOLD:1;MSAFLOOR_FOLD_LOCAL:3",
    )
    assert row["fold"]["finite"] and row["fold"]["bitwise_vs_chain"], row
    assert not row["fault"]["bitwise_vs_chain"], row


def test_rk_mutation_detected():
    """A dropped pick in the ranked merge changes the fused output."""
    _run("fp4", "5000,3000,700", "8", "0", f"maxfree,bigtable,opt={STACK}+rk,mutrk")


def test_kr_mutation_detected():
    """Each tile given the mirrored tile's key rows changes the work list's
    unions, so the fused output."""
    _run("fp4", "5000,3000,700", "8", "0", f"maxfree,bigtable,opt={STACK}+kr,mutkr")


@pytest.mark.parametrize("tokens", [8, 16, 24, 32, 40, 48])
@pytest.mark.parametrize("opt", [f"{STACK}+{NEW}", f"{STACK}+qx", f"{STACK}+rk+kr"])
def test_compiles_for_tpu7x_c16_buckets(tokens, opt, monkeypatch):
    """c16 fused buckets 8..48 (16 sequences x 4096 pages): the fused call
    with the new items lowers on tpu7x."""
    os.environ.setdefault("ALLOW_MULTIPLE_LIBTPU_LOAD", "1")
    monkeypatch.setenv(msa_dcp_fused.FUSED_OPT_ENV, opt)
    assert "minimax_m3_msa_dcp_fused_decode" in _compile(tokens, 16)
