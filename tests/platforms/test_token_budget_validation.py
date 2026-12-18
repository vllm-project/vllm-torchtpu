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
"""Tests for rejecting a scheduler token budget above user compile_sizes."""

import importlib.util
import pathlib
import re
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture(scope="module")
def check_budget():
    """Stub optional dependencies and yield the scheduler budget check."""
    stubs = {
        mod: MagicMock()
        for mod in (
            "torch",
            "torch_tpu",
            "torch_tpu._internal",
            "torch_tpu._internal.compile",
            "torch_tpu._internal.utils",
            "portpicker",
            "vllm",
            "vllm.envs",
            "vllm.logger",
            "vllm.platforms",
            "vllm.platforms.interface",
        )
        if mod not in sys.modules
    }
    with patch.dict(sys.modules, stubs):
        from vllm_torchtpu.platforms.tpu_platform import (
            _validate_token_budget_fits_compile_sizes,
        )

        yield _validate_token_budget_fits_compile_sizes


def _load_pcp_local_token_counts():
    """Load the runner's PCP layout helper by file path. pcp_layout.py needs
    only numpy; its package __init__ imports jax and the Pallas kernels."""
    import vllm_torchtpu

    path = (
        pathlib.Path(vllm_torchtpu.__file__).parent
        / "kernels"
        / "experimental"
        / "pcp_streaming_rpa"
        / "pcp_layout.py"
    )
    spec = importlib.util.spec_from_file_location("_pcp_layout_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.pcp_local_token_counts


def _budget_config(
    sizes,
    batched,
    pcp=1,
    interleave=1,
    scheduled=None,
    *,
    use_mla: bool = False,
    max_num_seqs: int = 0,
):
    return SimpleNamespace(
        model_config=SimpleNamespace(use_mla=use_mla),
        compilation_config=SimpleNamespace(compile_sizes=sizes),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=batched,
            max_num_scheduled_tokens=scheduled,
            max_num_seqs=max_num_seqs,
        ),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp,
            cp_kv_cache_interleave_size=interleave,
        ),
    )


@pytest.mark.parametrize(
    "sizes,batched,pcp,interleave,scheduled",
    [
        pytest.param([16, 256], 256, 1, 1, None, id="budget-equals-largest"),
        pytest.param([16, 256, 16384], 16384, 1, 1, None, id="largest-covers-budget"),
        # The scheduler stops at the smaller of the two budgets.
        pytest.param([16, 256], 16384, 1, 1, 256, id="scheduled-below-batched"),
        pytest.param([16, 8192], 8192, 1, 1, 16384, id="batched-below-scheduled"),
        # Speculative decoding: vLLM fills scheduled from batched.
        pytest.param([16, 256], 256, 1, 1, 256, id="scheduled-filled-from-batched"),
        # A compile size counts rows on one rank under prefill context
        # parallelism; the launchers' sizes are multiples of the interleave.
        pytest.param([4096], 16384, 4, 1, None, id="pcp4"),
        pytest.param([4096], 16384, 4, 256, None, id="pcp4-interleave256"),
        pytest.param([4096], 32768, 8, 256, None, id="pcp8-interleave256"),
        pytest.param(
            [1024, 2048, 4096, 5120], 32768, 8, 256, None, id="pcp8-largest-5120"
        ),
        pytest.param([4096], 16384, 8, 128, None, id="pcp8-interleave128"),
        # The interleave is ignored without prefill context parallelism.
        pytest.param([256], 256, 1, 256, None, id="pcp1-ignores-interleave"),
    ],
)
def test_budget_within_compile_sizes_is_accepted(
    check_budget, sizes, batched, pcp, interleave, scheduled
):
    cfg = _budget_config(
        sizes, batched, pcp=pcp, interleave=interleave, scheduled=scheduled
    )
    check_budget(cfg)
    # The check never rewrites the user's config.
    assert cfg.scheduler_config.max_num_scheduled_tokens == scheduled
    assert cfg.scheduler_config.max_num_batched_tokens == batched


def test_mla_pcp_budget_at_exact_max_local_tokens_is_accepted(check_budget):
    # ceil(16384 / 4) + 3 * 8 = 4120.
    check_budget(_budget_config([4120], 16384, pcp=4, use_mla=True, max_num_seqs=8))


def test_mla_pcp_compile_size_too_small_for_max_num_seqs_raises(check_budget):
    # 10 < 3 * 8, so limit is 0 and the hint asks to lower --max-num-seqs.
    with pytest.raises(ValueError) as excinfo:
        check_budget(_budget_config([10], 16, pcp=4, use_mla=True, max_num_seqs=8))
    msg = str(excinfo.value)
    assert msg.startswith("--max-num-batched-tokens (16) exceeds")
    assert ": 0 tokens)" in msg
    assert "Lower --max-num-seqs, or add a compile size of at least 28." in msg


@pytest.mark.parametrize(
    "sizes,batched,pcp,interleave,scheduled,use_mla,max_num_seqs,flag,limit,need",
    [
        pytest.param(
            [16, 256],
            16384,
            1,
            1,
            None,
            False,
            0,
            "--max-num-batched-tokens (16384)",
            256,
            16384,
            id="decode-shared-budget",
        ),
        # Speculative decoding fills scheduled == batched; the message names
        # the flag the user actually sets.
        pytest.param(
            [16, 256],
            16384,
            1,
            1,
            16384,
            False,
            0,
            "--max-num-batched-tokens (16384)",
            256,
            16384,
            id="spec-decode-filled-scheduled",
        ),
        pytest.param(
            [16, 256],
            16384,
            1,
            1,
            1024,
            False,
            0,
            "--max-num-scheduled-tokens (1024)",
            256,
            1024,
            id="explicit-scheduled",
        ),
        # 32768 tokens over 4 ranks needs 8192 rows per rank.
        pytest.param(
            [4096],
            32768,
            4,
            1,
            None,
            False,
            0,
            "--max-num-batched-tokens (32768)",
            16384,
            8192,
            id="pcp4",
        ),
        # Interleave 1: the hint rounds up to the 512-token streamed PCP compile
        # multiple (4097 rank-0 rows -> 4608).
        pytest.param(
            [4096],
            16385,
            4,
            1,
            None,
            False,
            0,
            "--max-num-batched-tokens (16385)",
            16384,
            4608,
            id="pcp4-budget-not-divisible",
        ),
        # Chunks of 256 tokens from rank 0: a 10000-token step puts
        # 9 x 256 + 256 = 2560 rows on rank 0 (which is a 512 multiple). A
        # largest 512-aligned size of 2048 fits 8 x 1024 = 8192 tokens.
        pytest.param(
            [2048],
            10000,
            4,
            256,
            None,
            False,
            0,
            "--max-num-batched-tokens (10000)",
            8192,
            2560,
            id="pcp4-interleave256-uneven",
        ),
        # MLA (HeadTail) PCP uses pcp_max_local_tokens (ceil(budget/pcp) +
        # 3 * max_num_seqs): 16384/4 + 24 = 4120 > 4096; (4096 - 24) * 4 = 16288.
        pytest.param(
            [4096],
            16384,
            4,
            1,
            None,
            True,
            8,
            "--max-num-batched-tokens (16384)",
            16288,
            4120,
            id="pcp4-mla-head-tail-decode-headroom",
        ),
        # MLA (HeadTail) PCP ignores interleave and 512 rounding:
        # 10000/4 + 3 * 10 = 2530 > 2500; (2500 - 30) * 4 = 9880.
        pytest.param(
            [2500],
            10000,
            4,
            256,
            None,
            True,
            10,
            "--max-num-batched-tokens (10000)",
            9880,
            2530,
            id="pcp4-mla-ignores-interleave",
        ),
    ],
)
def test_budget_above_compile_sizes_raises(
    check_budget,
    sizes,
    batched,
    pcp,
    interleave,
    scheduled,
    use_mla,
    max_num_seqs,
    flag,
    limit,
    need,
):
    cfg = _budget_config(
        sizes,
        batched,
        pcp=pcp,
        interleave=interleave,
        scheduled=scheduled,
        use_mla=use_mla,
        max_num_seqs=max_num_seqs,
    )
    with pytest.raises(ValueError) as excinfo:
        check_budget(cfg)
    msg = str(excinfo.value)
    assert msg.startswith(f"{flag} exceeds")
    assert f": {limit} tokens)" in msg
    budget_flag = flag.split(" ")[0]
    assert re.search(
        re.escape(
            f"Set {budget_flag} to at most {limit}, or add a compile size of "
            f"at least {need}."
        ),
        msg,
    )
    # Nothing is rewritten before raising.
    assert cfg.scheduler_config.max_num_scheduled_tokens == scheduled
    assert cfg.scheduler_config.max_num_batched_tokens == batched


@pytest.mark.parametrize(
    "pcp,interleave,budget,use_mla,max_num_seqs",
    [
        (1, 1, 16385, False, 0),
        (4, 1, 16385, False, 0),
        (4, 256, 10000, False, 0),
        (4, 256, 16384, False, 0),
        (8, 128, 16383, False, 0),
        (8, 256, 32768 + 300, False, 0),
        (4, 1, 16385, True, 0),
        (4, 1, 16384, True, 8),
        (4, 256, 10000, True, 10),
    ],
)
def test_hinted_compile_size_is_the_smallest_that_fits(
    check_budget, pcp, interleave, budget, use_mla, max_num_seqs
):
    """The hint is the smallest valid largest-compile-size that passes."""
    step = 512 if pcp > 1 and not use_mla else 1
    cfg = _budget_config(
        [step],
        budget,
        pcp=pcp,
        interleave=interleave,
        use_mla=use_mla,
        max_num_seqs=max_num_seqs,
    )
    with pytest.raises(ValueError) as excinfo:
        check_budget(cfg)
    need = int(re.search(r"at least (\d+)\.", str(excinfo.value)).group(1))
    check_budget(
        _budget_config(
            [need],
            budget,
            pcp=pcp,
            interleave=interleave,
            use_mla=use_mla,
            max_num_seqs=max_num_seqs,
        )
    )
    with pytest.raises(ValueError):
        check_budget(
            _budget_config(
                [need - step],
                budget,
                pcp=pcp,
                interleave=interleave,
                use_mla=use_mla,
                max_num_seqs=max_num_seqs,
            )
        )


@pytest.mark.parametrize(
    "pcp,interleave,budget",
    [(4, 256, 10000), (4, 256, 16384), (8, 128, 16383), (8, 256, 33068)],
)
def test_hint_matches_runner_rank_local_rows(check_budget, pcp, interleave, budget):
    """The hint equals the most rows the runner's PCP layout puts on one rank
    for a full-budget step, rounded up to the 512 compile multiple."""
    pcp_local_token_counts = _load_pcp_local_token_counts()
    with pytest.raises(ValueError) as excinfo:
        check_budget(_budget_config([512], budget, pcp=pcp, interleave=interleave))
    need = int(re.search(r"at least (\d+)\.", str(excinfo.value)).group(1))
    # The runner assigns a step's requests as one flat token stream, so the
    # split into requests does not change the per-rank counts.
    for q_lens in ([budget], [budget // 3, budget // 3, budget - 2 * (budget // 3)]):
        starts = [sum(q_lens[:i]) for i in range(len(q_lens))]
        counts = pcp_local_token_counts(
            q_lens, pcp, interleave, token_owner_start_offsets_per_req=starts
        )
        max_rows = int(counts.max())
        assert ((max_rows + 511) // 512) * 512 == need


@pytest.mark.parametrize("sizes", [[], None])
def test_no_compile_sizes_is_skipped(check_budget, sizes):
    check_budget(_budget_config(sizes, 16384))


def test_interleaved_pcp_requires_512_multiple_compile_size(check_budget):
    cfg = _budget_config([1000, 3000], 8192, pcp=4, interleave=128)
    with pytest.raises(ValueError, match="divisible by 512") as excinfo:
        check_budget(cfg)
    assert "or lower" not in str(excinfo.value)

    cfg_small_budget = _budget_config([16, 256], 256, pcp=4, interleave=128)
    with pytest.raises(ValueError, match="divisible by 512") as excinfo_small:
        check_budget(cfg_small_budget)
    assert "or lower" not in str(excinfo_small.value)

    cfg_small = _budget_config([512, 3000], 8192, pcp=4, interleave=128)
    with pytest.raises(ValueError, match="at least 2048"):
        check_budget(cfg_small)

    cfg_ok = _budget_config([512, 2048, 3000], 8192, pcp=4, interleave=128)
    check_budget(cfg_ok)

    cfg_scheduled_cap = _budget_config(
        [512, 1024], 8192, pcp=4, interleave=128, scheduled=4096
    )
    check_budget(cfg_scheduled_cap)
