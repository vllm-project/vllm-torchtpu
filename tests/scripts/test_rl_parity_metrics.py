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
"""Unit tests for scripts/vllm/benchmarking/rl_parity/benchmark_rl_parity.py.

The metric and report code is pure Python over logprob lists, so it is
pinned down here without a TPU or a reference model.
"""

import importlib.util
import json
import math
import pathlib
import statistics
import sys
import types

import pytest

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "scripts"
    / "vllm"
    / "benchmarking"
    / "rl_parity"
    / "benchmark_rl_parity.py"
)
_spec = importlib.util.spec_from_file_location("rl_parity", _SCRIPT)
rl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rl)


def test_identical_sources_have_zero_diff_and_unit_ratio():
    rows = [{"sampler": [-0.1, -2.0, -0.5], "ref": [-0.1, -2.0, -0.5]}]
    m = rl.pair_metrics(rows, "ref", "sampler")
    assert m["tokens"] == 3
    assert m["token"]["max_abs_diff"] == 0
    assert m["sequence"]["p50_ratio"] == 1.0
    assert m["sequence"]["p50_len_norm_ratio"] == 1.0


def test_constant_shift_accumulates_in_raw_ratio_only():
    # d = +0.01 on 100 tokens: raw log ratio 1.0, mean log ratio 0.01.
    rows = [{"sampler": [-1.0] * 100, "ref": [-0.99] * 100}]
    m = rl.pair_metrics(rows, "ref", "sampler")
    assert m["token"]["mean_diff"] == pytest.approx(0.01)
    assert m["token"]["mean_k3_kl"] == pytest.approx(math.exp(0.01) - 1 - 0.01)
    assert m["sequence"]["p50_ratio"] == pytest.approx(math.e)
    assert m["sequence"]["frac_ratio_outside_0.8_1.25"] == 1.0
    assert m["sequence"]["p50_len_norm_ratio"] == pytest.approx(math.exp(0.01))
    assert m["sequence"]["frac_len_norm_ratio_outside_0.9997_1.0004"] == 1.0


def test_identical_sources_have_zero_prob_diff_and_unit_correlation():
    rows = [{"sampler": [-0.1, -2.0, -0.5], "ref": [-0.1, -2.0, -0.5]}]
    p = rl.pair_metrics(rows, "ref", "sampler")["prob"]
    assert p["mean_abs_diff"] == 0
    assert p["max_abs_diff"] == 0
    assert p["std_abs_diff"] == 0
    assert p["pearson_corr"] == pytest.approx(1.0)


def test_prob_diff_is_measured_in_probability_space():
    # p_ref = (0.5, 0.25), p_sampler = (0.4, 0.25): abs dp = (0.1, 0).
    rows = [
        {
            "sampler": [math.log(0.4), math.log(0.25)],
            "ref": [math.log(0.5), math.log(0.25)],
        }
    ]
    p = rl.pair_metrics(rows, "ref", "sampler")["prob"]
    assert p["mean_abs_diff"] == pytest.approx(0.05)
    assert p["max_abs_diff"] == pytest.approx(0.1)
    assert p["std_abs_diff"] == pytest.approx(0.05)
    assert p["pearson_corr"] == pytest.approx(1.0)


def test_pearson_detects_anticorrelation_and_degenerate_inputs():
    assert rl._pearson([0.1, 0.5, 0.9], [0.9, 0.5, 0.1]) == pytest.approx(-1.0)
    assert math.isnan(rl._pearson([0.5], [0.5]))
    assert math.isnan(rl._pearson([0.5, 0.5], [0.1, 0.9]))


def test_nonfinite_tokens_are_counted_and_skipped():
    rows = [{"sampler": [-1.0, float("-inf")], "ref": [-1.0, -3.0]}]
    m = rl.pair_metrics(rows, "ref", "sampler")
    assert m["nonfinite_tokens"] == 1
    assert m["tokens"] == 1


def test_position_and_entropy_buckets():
    rows = [
        {
            "sampler": [0.0] * 300,
            "ref": [0.0] * 64 + [0.1] * 236,
            "ent": [0.5] * 64 + [2.0] * 236,
        }
    ]
    m = rl.pair_metrics(rows, "ref", "sampler", entropy_key="ent")
    assert m["mean_abs_diff_by_position"]["0-64"] == 0.0
    assert m["mean_abs_diff_by_position"]["64-256"] == pytest.approx(0.1)
    assert m["mean_abs_diff_by_entropy"]["low_entropy"] == 0.0
    assert m["mean_abs_diff_by_entropy"]["high_entropy"] == pytest.approx(0.1)


def test_quantile_interpolates():
    assert rl._quantile([1, 2, 3, 4], 0.5) == pytest.approx(2.5)
    assert math.isnan(rl._quantile([], 0.5))


def test_entropy_prefers_fp32_reference():
    both = {"reference_bfloat16_entropy", "reference_float32_entropy"}
    assert rl.entropy_key_for(both) == "reference_float32_entropy"
    assert (
        rl.entropy_key_for({"reference_bfloat16_entropy"})
        == "reference_bfloat16_entropy"
    )
    assert rl.entropy_key_for({"sampler"}) is None


def test_report_pairs_skip_missing_sources():
    assert rl.report_pairs({"sampler", "prefill"}) == [("prefill", "sampler")]
    full = rl.report_pairs(
        {"sampler", "prefill", "reference_float32", "reference_bfloat16"}
    )
    assert full[0] == ("reference_bfloat16", "sampler")
    assert ("reference_float32", "reference_bfloat16") in full


def test_floor_ratio():
    results = [
        {"pair": "reference_float32 vs sampler", "token": {"mean_abs_diff": 0.02}},
        {
            "pair": "reference_float32 vs reference_bfloat16",
            "token": {"mean_abs_diff": 0.01},
        },
    ]
    assert rl.floor_ratio(results) == pytest.approx(2.0)
    assert rl.floor_ratio(results[:1]) is None


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_report_end_to_end(tmp_path, temperature):
    meta = {
        "model": "m",
        "tp": 1,
        "quantization": None,
        "temperature": temperature,
        "num_prompts": 1,
        "num_sequences": 1,
        "max_tokens": 3,
        "seed": 0,
    }
    row = {
        "sampler": [-0.5, -1.0, -0.2],
        "prefill": [-0.5, -1.1, -0.2],
        "reference_float32": [-0.4, -1.0, -0.2],
        "reference_bfloat16": [-0.45, -1.0, -0.25],
        "reference_float32_entropy": [0.5, 1.5, 0.1],
        "reference_bfloat16_entropy": [0.5, 1.5, 0.1],
    }
    (tmp_path / rl.META).write_text(json.dumps(meta))
    (tmp_path / rl.ROLLOUTS).write_text(json.dumps(row) + "\n")
    rl.cmd_report(rl.build_parser().parse_args(["report", "--out", str(tmp_path)]))
    report = json.loads((tmp_path / "report.json").read_text())
    assert len(report["pairs"]) == 6
    assert report["floor_ratio"] is not None
    md = (tmp_path / "report.md").read_text()
    assert "Engine error over the BF16 floor" in md
    assert "reference_bfloat16 vs sampler" in md
    assert "Pearson r(p_a, p_b)" in md
    assert all("prob" in pair for pair in report["pairs"])
    # k3 is a KL estimate only for sampled tokens, so greedy runs say so.
    assert ("so here it is not a KL" in md) == (temperature == 0.0)


class _Tok:
    def __init__(self, out):
        self.out = out

    def apply_chat_template(self, *args, **kwargs):
        return self.out


def test_chat_token_ids_reads_input_ids():
    # transformers 5 returns a BatchEncoding (a mapping) for one conversation.
    out = {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}
    assert rl.chat_token_ids(_Tok(out), "q") == [1, 2, 3]


def test_chat_token_ids_rejects_empty():
    with pytest.raises(ValueError):
        rl.chat_token_ids(_Tok({"input_ids": []}), "q")


@pytest.mark.parametrize("temperature", ["0.7", "1.5"])
def test_sample_rejects_unsupported_temperature(monkeypatch, temperature):
    argv = ["prog", "sample", "--model", "m", "--out", "o"]
    monkeypatch.setattr("sys.argv", argv + ["--temperature", temperature])
    monkeypatch.setattr(rl, "cmd_sample", lambda args: pytest.fail("ran sample"))
    with pytest.raises(SystemExit) as exc:
        rl.main()
    assert exc.value.code == 2


def test_engine_kwargs_pass_only_options_that_are_set():
    parse = rl.build_parser().parse_args
    base = ["sample", "--model", "m", "--out", "o"]
    assert rl.engine_kwargs(parse(base)) == {}
    args = parse(
        base
        + [
            "--hf-overrides",
            '{"head_dtype": "float32"}',
            "--additional-config",
            '{"tpu_vocab_parallel_sampling": "all"}',
            "--max-num-batched-tokens",
            "512",
        ]
    )
    assert rl.engine_kwargs(args) == {
        "hf_overrides": {"head_dtype": "float32"},
        "additional_config": {"tpu_vocab_parallel_sampling": "all"},
        "max_num_batched_tokens": 512,
    }


def test_report_header_shows_engine_overrides():
    meta = {
        "model": "m",
        "tp": 1,
        "quantization": None,
        "temperature": 1.0,
        "num_sequences": 1,
        "num_prompts": 1,
        "max_tokens": 8,
        "seed": 0,
        "hf_overrides": {"head_dtype": "float32"},
    }
    md = rl.render_markdown(meta, [])
    assert '`hf_overrides`: `{"head_dtype": "float32"}`' in md
    assert "additional_config" not in md


def test_multiple_sequences_with_mixed_sign_diffs():
    # Sequence 0: d = (+0.2, -0.05, 0), sum +0.15. Sequence 1: d = (0, -2).
    rows = [
        {"ref": [-1.0, -0.35, -2.0], "sampler": [-1.2, -0.3, -2.0]},
        {"ref": [-0.1, -3.0], "sampler": [-0.1, -1.0]},
    ]
    m = rl.pair_metrics(rows, "ref", "sampler")
    t, seq = m["token"], m["sequence"]
    assert m["sequences"] == 2
    assert t["mean_abs_diff"] == pytest.approx(2.25 / 5)
    assert t["mean_diff"] == pytest.approx(-1.85 / 5)
    assert t["max_abs_diff"] == pytest.approx(2.0)
    assert t["frac_abs_diff_gt_0.01"] == pytest.approx(3 / 5)
    assert t["frac_abs_diff_gt_0.1"] == pytest.approx(2 / 5)
    assert t["frac_abs_diff_gt_1"] == pytest.approx(1 / 5)
    pairs = [(x, y) for r in rows for x, y in zip(r["ref"], r["sampler"])]
    abs_dp = [abs(math.exp(x) - math.exp(y)) for x, y in pairs]
    assert m["prob"]["mean_abs_diff"] == pytest.approx(statistics.mean(abs_dp))
    # Each sequence sums its own tokens: log ratios are +0.15 and -2.
    assert seq["p1_ratio"] == pytest.approx(math.exp(-2 + 0.01 * 2.15))
    assert seq["p50_ratio"] == pytest.approx(math.exp((0.15 - 2) / 2))
    assert seq["frac_ratio_outside_0.8_1.25"] == pytest.approx(0.5)
    assert seq["frac_ratio_outside_0.5_2"] == pytest.approx(0.5)
    assert seq["p50_len_norm_ratio"] == pytest.approx(math.exp((0.05 - 1) / 2))


def test_pearson_is_taken_on_probabilities():
    p_ref, p_smp = [0.9, 0.5, 0.1], [0.8, 0.6, 0.05]
    rows = [
        {"ref": [math.log(p) for p in p_ref], "sampler": [math.log(p) for p in p_smp]}
    ]
    got = rl.pair_metrics(rows, "ref", "sampler")["prob"]["pearson_corr"]
    want = statistics.correlation(p_ref, p_smp)
    in_log_space = statistics.correlation(rows[0]["ref"], rows[0]["sampler"])
    assert got == pytest.approx(want)
    assert abs(want - in_log_space) > 1e-3


def test_late_position_buckets():
    rows = [{"sampler": [0.0] * 1100, "ref": [0.0] * 256 + [0.2] * 768 + [0.3] * 76}]
    by_pos = rl.pair_metrics(rows, "ref", "sampler")["mean_abs_diff_by_position"]
    assert by_pos["256-1024"] == pytest.approx(0.2)
    assert by_pos["1024-inf"] == pytest.approx(0.3)


def test_huge_sequence_log_ratio_does_not_overflow():
    # d = +1 on 1000 tokens: log ratio 1000, past math.exp's limit (~709.8).
    rows = [
        {"ref": [-0.5] * 1000, "sampler": [-1.5] * 1000},
        {"ref": [-1.0] * 10, "sampler": [-1.0] * 10},
    ]
    seq = rl.pair_metrics(rows, "ref", "sampler")["sequence"]
    assert seq["p99_ratio"] == math.inf
    # Quantiles interpolate in log space: p1 sits at 0.01 * 1000.
    assert seq["p1_ratio"] == pytest.approx(math.exp(10))
    assert seq["frac_ratio_outside_0.5_2"] == pytest.approx(0.5)
    assert seq["p50_len_norm_ratio"] == pytest.approx(math.exp(0.5))


@pytest.mark.parametrize("temperature", ["0", "1"])
def test_main_runs_sample_at_supported_temperatures(monkeypatch, temperature):
    argv = ["prog", "sample", "--model", "m", "--out", "o"]
    monkeypatch.setattr("sys.argv", argv + ["--temperature", temperature])
    ran = []
    monkeypatch.setattr(rl, "cmd_sample", lambda args: ran.append(args.temperature))
    rl.main()
    assert ran == [float(temperature)]


# --- token alignment in `score` and `sample`, with fake engines ---------------


def test_score_aligns_reference_logprobs_with_tokens(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    vocab = 7
    table = torch.randn(16, vocab, generator=torch.Generator().manual_seed(0))

    class FakeLM:
        def eval(self):
            return self

        def to(self, device):
            return self

        def __call__(self, ids, use_cache):
            assert use_cache is False
            return types.SimpleNamespace(logits=table[: ids.shape[1]][None])

    class FakeAuto:
        @staticmethod
        def from_pretrained(model, dtype):
            assert dtype == torch.float32
            return FakeLM()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(AutoModelForCausalLM=FakeAuto),
    )
    prompt, completion = [1, 2, 3], [4, 0, 6, 5]
    row = {"prompt_token_ids": prompt, "completion_token_ids": completion}
    (tmp_path / rl.ROLLOUTS).write_text(json.dumps(row) + "\n")
    args = rl.build_parser().parse_args(
        ["score", "--model", "m", "--out", str(tmp_path)]
        + ["--reference-dtype", "float32"]
    )
    rl.cmd_score(args)

    got = json.loads((tmp_path / rl.ROLLOUTS).read_text())
    # Token at position p is scored by the logits at p - 1.
    want, want_ent = [], []
    for j, tok in enumerate(completion):
        logp = torch.log_softmax(table[len(prompt) + j - 1], dim=-1)
        want.append(float(logp[tok]))
        want_ent.append(float(-(logp.exp() * logp).sum()))
    assert got["reference_float32"] == pytest.approx(want, abs=1e-6)
    assert got["reference_float32_entropy"] == pytest.approx(want_ent, abs=1e-6)


class _Lp:
    def __init__(self, logprob):
        self.logprob = logprob


def _fake_vllm(prompt_ids, completion):
    """A vllm module whose sampler logprob for token t at completion index j
    is -(j + 1) / 10 and whose prefill logprob at sequence position i is
    -i / 100, so any shift between tokens and logprobs changes the values."""
    seq = prompt_ids + completion
    calls = []

    class FakeLLM:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def get_tokenizer(self):
            return _Tok({"input_ids": prompt_ids})

        def generate(self, prompts, sp):
            if sp.kwargs.get("prompt_logprobs") == 0:
                assert prompts == [{"prompt_token_ids": seq}]
                prompt_logprobs = [None] + [
                    {seq[i]: _Lp(-i / 100)} for i in range(1, len(seq))
                ]
                return [types.SimpleNamespace(prompt_logprobs=prompt_logprobs)]
            out = types.SimpleNamespace(
                token_ids=completion,
                logprobs=[{t: _Lp(-(j + 1) / 10)} for j, t in enumerate(completion)],
                finish_reason="length",
            )
            return [types.SimpleNamespace(outputs=[out])]

    class FakeParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    return types.SimpleNamespace(LLM=FakeLLM, SamplingParams=FakeParams), calls


def _sample_args(tmp_path, *extra):
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(json.dumps({"prompt": "q"}) + "\n")
    return rl.build_parser().parse_args(
        ["sample", "--model", "m", "--out", str(tmp_path / "out")]
        + ["--prompts-file", str(prompts), "--num-prompts", "1"]
        + ["--max-tokens", "4", "--max-model-len", "16", *extra]
    )


def test_sample_aligns_sampler_and_prefill_logprobs(monkeypatch, tmp_path):
    prompt, completion = [11, 12, 13], [21, 22, 23, 24]
    fake, calls = _fake_vllm(prompt, completion)
    monkeypatch.setitem(sys.modules, "vllm", fake)
    rl.cmd_sample(_sample_args(tmp_path, "--max-num-batched-tokens", "512"))

    out = tmp_path / "out"
    row = json.loads((out / rl.ROLLOUTS).read_text())
    assert row["completion_token_ids"] == completion
    assert row["sampler"] == pytest.approx([-0.1, -0.2, -0.3, -0.4])
    # Completion token j sits at sequence position len(prompt) + j.
    assert row["prefill"] == pytest.approx([-0.03, -0.04, -0.05, -0.06])
    meta = json.loads((out / rl.META).read_text())
    assert meta["max_model_len"] == 16
    assert meta["max_num_batched_tokens"] == 512
    assert meta["prompts_file"].endswith("prompts.jsonl")
    assert calls[0]["max_num_batched_tokens"] == 512


def test_sample_rejects_prompts_without_room_for_the_rescore(monkeypatch, tmp_path):
    # 12 prompt tokens + 4 new tokens fill --max-model-len 16, leaving no
    # room for the prefill re-score's extra token.
    fake, _ = _fake_vllm(list(range(12)), [1, 2, 3, 4])
    monkeypatch.setitem(sys.modules, "vllm", fake)
    with pytest.raises(SystemExit, match="max-model-len 16"):
        rl.cmd_sample(_sample_args(tmp_path))
