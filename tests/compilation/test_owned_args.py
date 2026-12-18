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

import importlib

import numpy as np
import pytest
import torch

from vllm_torchtpu.compilation.owned_args import (
    is_owned,
    is_stamped,
    static_shape_args_owned,
)
from vllm_torchtpu.runner.tpu_runner import _substitute_placeholder_token

# A compiled program that writes its first argument in place, behind the
# wrapper.
_owned_substitute = static_shape_args_owned(_substitute_placeholder_token)


def test_owned_alias_reaches_an_in_place_program():
    """A stamped argument reaches the wrapped function stamp-free, the
    in-place write lands in the caller's tensor, and the caller gets that
    tensor back."""
    x = torch.tensor([-1, 10, -1, 20], dtype=torch.int32)
    torch._dynamo.mark_dynamic(x, 0)
    assert hasattr(x, "_dynamo_dynamic_indices")

    cur_idx = torch.tensor([0, 2, 1, 3], dtype=torch.int64)
    pre_idx = torch.tensor([0, 1, -1, -1], dtype=torch.int64)
    next_tok = torch.tensor([101, 202], dtype=torch.int64)
    with torch.compiler.set_stance("force_eager"):
        out = _owned_substitute(x, torch.stack([cur_idx, pre_idx]), next_tok)
    # The caller gets its own tensor back, updated in place.
    assert out is x
    assert out.tolist() == [101, 10, 202, 20]


# The runner's compiled programs whose tensor arguments a model forward may
# have stamped dynamic. Each strips the stamps through static_shape_args_owned,
# not through a copy of it. Changes that add such programs extend this list.
OWNED_ARG_PROGRAMS = [
    ("runner.tpu_runner", "_substitute_and_extract_draft_token_ids"),
    ("runner.tpu_runner", "_fused_greedy_verify_from_logits"),
    ("runner.tpu_runner", "_fused_greedy_verify_from_top_tokens"),
    ("runner.tpu_runner_async_output", "_compiled_pad_non_spec_next_tokens"),
    ("runner.tpu_runner_async_output", "_compiled_assemble_spec_and_rejected"),
    (
        "runner.tpu_runner_async_output",
        "_compiled_assemble_two_chunks_spec_and_rejected",
    ),
    ("runner.tpu_runner_async_output", "_compiled_assemble_prefill_bootstrap"),
    (
        "runner.tpu_runner_async_output",
        "_carry_subtract_and_substitute_draft_token_ids_tpu",
    ),
    ("runner.tpu_runner", "_compiled_assemble_spec_rejected_and_read_offsets"),
    (
        "runner.tpu_runner",
        "_compiled_assemble_two_chunks_spec_rejected_and_read_offsets",
    ),
]


@pytest.mark.parametrize(("module", "name"), OWNED_ARG_PROGRAMS)
def test_the_runner_programs_take_owned_static_args(module, name):
    program = getattr(importlib.import_module(f"vllm_torchtpu.{module}"), name)
    # Every function static_shape_args_owned returns runs its one wrapper.
    assert program.__code__ is static_shape_args_owned(lambda: None).__code__


@pytest.mark.parametrize("stamp", ["mark_dynamic", "propagated"])
def test_the_fused_substitution_writes_and_returns_the_callers_tensor(
    monkeypatch, stamp
):
    """The fused substitution and draft extraction as the runner calls it: a
    stamped input_ids (marked dynamic by a model forward, or the output of a
    dynamic graph) reaches the program stamp-free and on the caller's
    storage, the substitution lands in the caller's tensor, and the caller
    gets that tensor back."""
    from vllm_torchtpu.runner import tpu_runner

    seen = []
    body = tpu_runner._substitute_placeholder_token_impl

    def recording_body(input_ids, *args):
        seen.append(input_ids)
        return body(input_ids, *args)

    monkeypatch.setattr(
        tpu_runner, "_substitute_placeholder_token_impl", recording_body
    )
    x = torch.tensor([-1, 10, -1, 20], dtype=torch.int32)
    if stamp == "mark_dynamic":
        torch._dynamo.mark_dynamic(x, 0)
    else:
        x._dynamo_propagated_dynamic_indices = {0}
    assert is_stamped(x)
    indices = torch.tensor([[0, 2, 1, 3], [0, 1, -1, -1]])
    next_tok = torch.tensor([101, 202], dtype=torch.int64)
    with torch.compiler.set_stance("force_eager"):
        out, drafts = tpu_runner._substitute_and_extract_draft_token_ids(
            x, indices, next_tok, torch.tensor([0, 1, 2, 3]), torch.tensor([0, 1])
        )
    (alias,) = seen
    assert alias is not x and not is_stamped(alias) and is_owned(alias)
    assert alias.data_ptr() == x.data_ptr()
    assert out is x
    assert x.tolist() == [101, 10, 202, 20]
    # The drafts read the substituted input at logits_indices[t + 1].
    assert drafts.tolist() == [10, 202]


# The compiled-path tests open the TPU, so each runs in a spawned child: a
# device held by the pytest process would lock out every later test in the
# same session that starts an engine process.
def _tpu_device() -> torch.device:
    pytest.importorskip("torch_tpu")
    return torch.device("tpu")


def _verify_compiled_writes_stamped_buffer() -> None:
    """Child-process body of
    `test_owned_alias_compiled_writes_stamped_buffer`."""
    device = _tpu_device()
    x_np = np.array([-1, 10, -1, 20, -1, 30], dtype=np.int32)
    cur_np = np.array([0, 2, 1, 3, 4, 5], dtype=np.int64)
    pre_np = np.array([1, 0, -1, -1, -1, -1], dtype=np.int64)
    next_np = np.array([101, 202], dtype=np.int32)
    ref = x_np.copy()
    real = pre_np >= 0
    ref[cur_np[real]] = next_np[pre_np[real]]

    def call(stamp):
        x = torch.from_numpy(x_np.copy()).to(device)
        if stamp:
            torch._dynamo.mark_dynamic(x, 0)
        out = _owned_substitute(
            x,
            torch.from_numpy(np.stack([cur_np, pre_np])).to(device),
            torch.from_numpy(next_np).to(device),
        )
        assert out is x
        np.testing.assert_array_equal(x.cpu().numpy(), ref)

    call(stamp=False)
    graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    call(stamp=True)
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == graphs


@pytest.mark.tpu_test
@pytest.mark.spawns_tpu_workers
def test_owned_alias_compiled_writes_stamped_buffer():
    """Compiled path: the first call (as in precompile) passes an unstamped
    buffer; a later mark_dynamic buffer of the same shape is updated in place,
    returned, and does not compile again."""
    from tests.distributed.tpu_test_utils import run_in_isolated_process

    run_in_isolated_process(_verify_compiled_writes_stamped_buffer, timeout=300)


def _verify_compiled_copies_stamped_view() -> None:
    """Child-process body of `test_owned_alias_compiled_copies_stamped_view`."""
    device = _tpu_device()
    big_np = np.array([7, -1, 10, -1, 20, -1, 30, 7], dtype=np.int32)
    cur_np = np.array([0, 2, 1, 3, 4, 5], dtype=np.int64)
    pre_np = np.array([1, 0, -1, -1, -1, -1], dtype=np.int64)
    next_np = np.array([101, 202], dtype=np.int32)
    ref = big_np[1:7].copy()
    real = pre_np >= 0
    ref[cur_np[real]] = next_np[pre_np[real]]

    big = torch.from_numpy(big_np.copy()).to(device)
    view = big[1:7]
    torch._dynamo.mark_dynamic(view, 0)
    out = _owned_substitute(
        view,
        torch.from_numpy(np.stack([cur_np, pre_np])).to(device),
        torch.from_numpy(next_np).to(device),
    )
    assert out is not view
    assert out.shape == view.shape and out.is_contiguous()
    np.testing.assert_array_equal(out.cpu().numpy(), ref)
    np.testing.assert_array_equal(big.cpu().numpy(), big_np)


@pytest.mark.tpu_test
@pytest.mark.spawns_tpu_workers
def test_owned_alias_compiled_copies_stamped_view():
    """Compiled path: a stamped view is passed as a buffer of its own
    (`fresh_buffer`), so the program writes the copy and never the view's
    larger base buffer."""
    from tests.distributed.tpu_test_utils import run_in_isolated_process

    run_in_isolated_process(_verify_compiled_copies_stamped_view, timeout=300)


def test_static_shape_args_owned_passes_stamp_free_owned_args():
    seen = []

    def probe(a, b):
        seen.append(a)
        a.add_(1)
        return a, b

    wrapped = static_shape_args_owned(probe)
    x = torch.zeros(4, dtype=torch.int32)
    torch._dynamo.mark_dynamic(x, 0)
    big = torch.zeros(8, dtype=torch.int32)
    view = big[2:6]
    torch._dynamo.mark_dynamic(view, 0)

    out_a, out_b = wrapped(x, view)
    alias = seen[0]
    assert alias is not x and not is_stamped(alias) and is_owned(alias)
    assert alias.data_ptr() == x.data_ptr()
    assert out_a is x and x.tolist() == [1, 1, 1, 1]
    # A stamped view becomes an owned, stamp-free copy.
    assert out_b is not view and is_owned(out_b) and not is_stamped(out_b)
    assert torch.equal(out_b, view)


def test_static_shape_args_owned_strips_propagated_dynamic_indices():
    """AOTAutograd stamps `_dynamo_propagated_dynamic_indices` (and no
    `_has_dynamo_dim_marking`) on the outputs of a dynamic graph; dynamo
    traces it as a weak dynamic dim, so it is stripped too."""
    seen = []

    def probe(a):
        seen.append(a)
        return a

    x = torch.zeros(4, dtype=torch.int32)
    x._dynamo_propagated_dynamic_indices = {0}
    assert is_stamped(x)
    out = static_shape_args_owned(probe)(x)
    assert out is x
    assert seen[0] is not x and not is_stamped(seen[0]) and is_owned(seen[0])
