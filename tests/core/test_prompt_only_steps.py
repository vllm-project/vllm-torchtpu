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
"""A full-prefix-hit request on a prompt-only (P/D producer) leg: vLLM pads it
with placeholder drafts; the runner runs its prompt token alone
(runner/prompt_only_steps.py) and the scheduler books the drafts rejected."""

from vllm import SamplingParams
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from tests.core.test_prefill_spacing_srpt import (  # noqa: F401
    T0,
    _build,
    clock,
    model_config,
)
from vllm_torchtpu.runner.prompt_only_steps import drop_placeholder_drafts

NUM_SPEC = 7


def _req(rid, prompt, hasher):
    params = SamplingParams(max_tokens=1, ignore_eos=True)
    params.update_from_generation_config({}, 2)
    r = Request(rid, prompt, params, None, block_hasher=hasher)
    r.arrival_time = T0
    return r


def _output(req_ids, token):
    return ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index={r: i for i, r in enumerate(req_ids)},
        sampled_token_ids=[[token] for _ in req_ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def test_padded_full_prefix_hit_runs_one_token_and_finishes(
    model_config, monkeypatch, clock
):
    s, h = _build(model_config, monkeypatch, srpt=False, max_num_batched_tokens=128)
    s.num_spec_tokens = NUM_SPEC
    prefix = list(range(1000, 1064))  # 4 full blocks of 16

    s.add_request(_req("a", prefix + [1], h))
    out_a = s.schedule()
    s.update_from_output(out_a, _output(["a"], 5))
    assert s.requests.get("a") is None or s.requests["a"].is_finished()

    s.add_request(_req("b", prefix + [2], h))
    out_b = s.schedule()
    # vLLM's pad: 1 prompt token + 7 placeholder drafts, as in the served crash.
    assert out_b.num_scheduled_tokens == {"b": 1 + NUM_SPEC}
    assert out_b.scheduled_spec_decode_tokens == {"b": [-1] * NUM_SPEC}
    assert out_b.scheduled_new_reqs[0].num_computed_tokens == 64

    run, dropped = drop_placeholder_drafts(out_b)
    assert dropped == {"b": NUM_SPEC}
    assert run.num_scheduled_tokens == {"b": 1}
    assert run.total_num_scheduled_tokens == 1
    assert run.scheduled_spec_decode_tokens == {}
    # The scheduler's own output is untouched: it reads the drafts back.
    assert out_b.num_scheduled_tokens == {"b": 1 + NUM_SPEC}

    b = s.requests["b"]
    s.update_from_output(out_b, _output(["b"], 9))
    assert b.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert list(b.output_token_ids) == [9]
    assert b.num_computed_tokens == 65
    assert b.num_output_placeholders == 0


def test_unpadded_step_is_returned_as_is(model_config, monkeypatch, clock):
    s, h = _build(model_config, monkeypatch, srpt=False, max_num_batched_tokens=128)
    s.num_spec_tokens = NUM_SPEC
    s.add_request(_req("a", list(range(2000, 2040)), h))
    out = s.schedule()
    assert drop_placeholder_drafts(out) == (out, {})


def test_grammar_rows_follow_the_padded_step():
    """vLLM's bitmask has K + 1 rows for the padded request (row 0 constrains its
    first token); the runner samples it as one plain row, and a structured
    request after it must still read its own row."""
    from types import SimpleNamespace

    import numpy as np
    from vllm.v1.core.sched.output import GrammarOutput

    from vllm_torchtpu.runner.prompt_only_steps import compact_grammar_rows

    vllm_step = SimpleNamespace(
        num_scheduled_tokens={"a": 1 + NUM_SPEC, "b": 3},
        total_num_scheduled_tokens=4 + NUM_SPEC,
        scheduled_spec_decode_tokens={"a": [-1] * NUM_SPEC},
    )
    # Row r holds the value r: a -> rows 0..7, b -> row 8.
    grammar = GrammarOutput(
        structured_output_request_ids=["a", "b"],
        grammar_bitmask=np.arange(2 + NUM_SPEC, dtype=np.int32)[:, None],
    )
    run, dropped = drop_placeholder_drafts(vllm_step)
    compact = compact_grammar_rows(grammar, run, dropped)
    assert compact.grammar_bitmask[:, 0].tolist() == [0, 1 + NUM_SPEC]
    assert compact_grammar_rows(grammar, vllm_step, {}) is grammar
    assert compact_grammar_rows(None, run, dropped) is None
