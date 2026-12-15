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
"""CPU tests of the parity harness: schemas, metrics, gates, report packing.

Scores are synthetic, so every metric has a value known in closed form.
"""

import gzip
import json
import math
import pathlib
import struct

import numpy as np
import pytest

from tools.rl.parity.analysis import compare
from tools.rl.parity.core import config
from tools.rl.parity.core.schema import (
    HiddenFile,
    ScoreFile,
    Trajectory,
    from_bf16_bits,
    hidden_file_name,
    hidden_point_names,
    load_dataset,
    save_dataset,
    score_file_name,
    select_hidden_positions,
    to_bf16_bits,
)
from tools.rl.parity.sampler import score as sampler_backend
from tools.rl.parity.ui import build as report

TOP_K = 4
NUM_LAYERS = 3
EXPERTS_PER_TOKEN = 2


def _dataset(tmp_path: pathlib.Path, lengths=(40, 64, 100), prompt_len=16):
    rng = np.random.default_rng(0)
    trajectories = [
        Trajectory(
            id=f"t{i}",
            token_ids=rng.integers(0, 1000, n).tolist(),
            loss_mask=[0] * prompt_len + [1] * (n - prompt_len),
            source="synthetic",
        )
        for i, n in enumerate(lengths)
    ]
    return save_dataset(tmp_path / "ds.jsonl", trajectories, "none")


def _scores(dataset, mode, logprob, routed=None, backend="fake"):
    total = int(dataset.offsets[-1])
    logprob = logprob.astype(np.float32).copy()
    logprob[dataset.offsets[:-1]] = np.nan
    topk_ids = np.tile(np.arange(TOP_K, dtype=np.int32), (total, 1))
    topk_lp = np.tile(np.linspace(-0.1, -3, TOP_K, dtype=np.float32), (total, 1))
    return ScoreFile(
        backend=backend,
        mode=mode,
        dataset_sha256=dataset.sha256,
        offsets=dataset.offsets,
        token_logprob=logprob,
        topk_ids=topk_ids,
        topk_logprobs=topk_lp,
        entropy=np.ones(total, dtype=np.float32),
        routed_experts=routed,
    )


def _base_logprob(dataset):
    rng = np.random.default_rng(1)
    return -rng.exponential(1.0, int(dataset.offsets[-1]))


def test_roundtrip(tmp_path):
    dataset = _dataset(tmp_path)
    loaded = load_dataset(tmp_path / "ds.jsonl")
    assert loaded.sha256 == dataset.sha256
    assert np.array_equal(loaded.offsets, dataset.offsets)
    score = _scores(dataset, "prefill", _base_logprob(dataset))
    path = tmp_path / score_file_name("sampler", "prefill")
    score.save(path)
    back = ScoreFile.load(path)
    assert back.mode == "prefill" and back.dataset_sha256 == dataset.sha256
    np.testing.assert_array_equal(back.token_logprob, score.token_logprob)


def test_trajectory_rejects_scored_first_token():
    with pytest.raises(ValueError, match="position 0"):
        Trajectory(id="x", token_ids=[1, 2], loss_mask=[1, 1])


def test_identical_scores_are_perfect(tmp_path):
    dataset = _dataset(tmp_path)
    lp = _base_logprob(dataset)
    m = compare.compare(
        dataset,
        {"prefill": _scores(dataset, "prefill", lp)},
        _scores(dataset, "teacher_forced", lp),
        compare.Band(),
    )["modes"]["prefill"]
    assert m["output"]["abs_max"] == 0
    assert m["output"]["per_token_oob"] == 0
    assert m["output"]["top1_flip_rate"] == 0
    assert m["output"]["topk_overlap"] == 1
    assert m["sequence"]["is_oob_ratio"] == 0
    assert m["output"]["num_tokens"] == sum(n - 16 for n in (40, 64, 100))
    assert m["prompt"]["num_tokens"] == 3 * 15


def test_constant_bias_rejects_every_sequence(tmp_path):
    dataset = _dataset(tmp_path)
    lp = _base_logprob(dataset)
    bias = 0.01
    m = compare.compare(
        dataset,
        {"prefill": _scores(dataset, "prefill", lp + bias)},
        _scores(dataset, "teacher_forced", lp),
        compare.Band(),
    )["modes"]["prefill"]
    assert m["output"]["mean_signed"] == pytest.approx(bias, rel=1e-4)
    assert m["sequence"]["median_log_ratio"] == pytest.approx(-bias, rel=1e-4)
    assert m["sequence"]["num_below"] == 3 and m["sequence"]["num_above"] == 0
    assert m["sequence"]["is_oob_ratio"] == 1


def test_nonfinite_counted_and_zeroed_in_sequence(tmp_path):
    dataset = _dataset(tmp_path, lengths=(40,))
    lp = _base_logprob(dataset)
    sampler_lp = lp.copy()
    sampler_lp[30] = np.nan
    m = compare.compare(
        dataset,
        {"prefill": _scores(dataset, "prefill", sampler_lp)},
        _scores(dataset, "teacher_forced", lp),
        compare.Band(),
    )["modes"]["prefill"]
    assert m["output"]["num_nonfinite"] == 1
    assert m["sequence"]["per_sequence"][0]["log_ratio"] == 0


def test_router_agreement_per_layer(tmp_path):
    dataset = _dataset(tmp_path)
    total = int(dataset.offsets[-1])
    routed = np.zeros((total, NUM_LAYERS, EXPERTS_PER_TOKEN), dtype=np.uint16)
    routed[:, :, 1] = 1
    other = routed.copy()
    other[::2, 1, :] = [[1, 0]]  # same set, different order: still agrees
    other[1::2, 2, 1] = 7  # half the tokens disagree on layer 2
    lp = _base_logprob(dataset)
    r = compare.compare(
        dataset,
        {"prefill": _scores(dataset, "prefill", lp, routed)},
        _scores(dataset, "teacher_forced", lp, other),
        compare.Band(),
    )["modes"]["prefill"]["router"]
    assert r["per_layer_exact"][:2] == [1.0, 1.0]
    assert r["per_layer_exact"][2] == pytest.approx(0.5, abs=0.01)
    assert r["per_layer_overlap"][2] == pytest.approx(0.75, abs=0.01)


def test_rejects_scores_from_another_dataset(tmp_path):
    dataset = _dataset(tmp_path)
    lp = _base_logprob(dataset)
    stale = _scores(dataset, "prefill", lp)
    stale.dataset_sha256 = "0" * 64
    with pytest.raises(ValueError, match="rescore"):
        compare.compare(
            dataset,
            {"prefill": stale},
            _scores(dataset, "teacher_forced", lp),
            compare.Band(),
        )


def test_gates_absolute_and_relative():
    metrics = {"modes": {"prefill": {"output": {"abs_p999": 0.3}}}}
    control = {"modes": {"prefill": {"output": {"abs_p999": 0.2}}}}
    results = compare.evaluate_gates(
        metrics,
        ["prefill.output.abs_p999<=0.5", "prefill.output.abs_p999<=1.2x"],
        control,
    )
    assert [r["passed"] for r in results] == [True, False]
    assert results[1]["threshold"] == pytest.approx(0.24)
    with pytest.raises(ValueError, match="pass --control"):
        compare.evaluate_gates(metrics, ["prefill.output.abs_p999<=2x"], None)
    with pytest.raises(ValueError, match="expected"):
        compare.evaluate_gates(metrics, ["abs_p999 < 2"], control)


def test_overrides_parse_yaml_values():
    recipes = {"sampler": {"env": {"A": "0"}}, "trainer": {}}
    out = config.apply_overrides(
        recipes,
        [
            "sampler.env.A=1",
            "sampler.engine_args.tensor_parallel_size=8",
            "trainer.overrides=[--training.dtype=bfloat16]",
        ],
    )
    assert out["sampler"]["env"]["A"] == 1
    assert out["sampler"]["engine_args"]["tensor_parallel_size"] == 8
    assert out["trainer"]["overrides"] == ["--training.dtype=bfloat16"]
    assert recipes["sampler"]["env"]["A"] == "0"
    with pytest.raises(ValueError, match="must start with"):
        config.apply_overrides(recipes, ["engine_args.x=1"])


def test_load_recipe_checks_backend(tmp_path):
    path = tmp_path / "r.yaml"
    path.write_text("backend: torchtitan\n")
    assert config.load_recipe(path, "trainer")["name"] == "r"
    with pytest.raises(ValueError, match="not a sampler backend"):
        config.load_recipe(path, "sampler")


def _run_dir(tmp_path, dataset, name, bias):
    run_dir = tmp_path / name
    lp = _base_logprob(dataset)
    total = int(dataset.offsets[-1])
    routed = np.zeros((total, NUM_LAYERS, EXPERTS_PER_TOKEN), dtype=np.uint16)
    for mode in ("prefill", "decode"):
        _scores(dataset, mode, lp + bias, routed).save(
            run_dir / score_file_name("sampler", mode)
        )
    _scores(dataset, "teacher_forced", lp, routed).save(
        run_dir / score_file_name("trainer", "teacher_forced")
    )
    assert (
        compare.main(
            ["--dataset", str(dataset_path(tmp_path)), "--run-dir", str(run_dir)]
        )
        == 0
    )
    return run_dir


def dataset_path(tmp_path):
    return tmp_path / "ds.jsonl"


def _unpack(payload: bytes):
    raw = gzip.decompress(payload)
    (hlen,) = struct.unpack("<I", raw[:4])
    header = json.loads(raw[4 : 4 + hlen])
    return header, raw[4 + hlen :]


def test_report_packs_every_run_and_mode(tmp_path):
    dataset = _dataset(tmp_path)
    runs = [
        _run_dir(tmp_path, dataset, "a", 0.0),
        _run_dir(tmp_path, dataset, "b", 0.05),
    ]
    header, body = _unpack(report.build_payload(dataset, runs, tokenizer=None))
    assert [r["name"] for r in header["runs"]] == ["a", "b"]
    arrays = header["arrays"]
    for r in range(2):
        for mode in ("prefill", "decode"):
            entry = arrays[f"r{r}.{mode}.lp_s"]
            assert entry["length"] == dataset.offsets[-1]
            assert entry["offset"] % 8 == 0
    lp = np.frombuffer(
        body,
        dtype="<f4",
        count=arrays["r1.prefill.lp_s"]["length"],
        offset=arrays["r1.prefill.lp_s"]["offset"],
    )
    assert math.isnan(lp[0])
    worst = header["runs"][1]["modes"]["prefill"]["worst"]
    assert worst[0]["lp_s"] - worst[0]["lp_t"] == pytest.approx(0.05, rel=1e-3)
    worst_output = header["runs"][1]["modes"]["prefill"]["worst_output"]
    assert worst_output and all(dataset.loss_mask[w["flat"]] for w in worst_output)


def test_report_main_writes_html(tmp_path):
    dataset = _dataset(tmp_path)
    run = _run_dir(tmp_path, dataset, "a", 0.01)
    out = tmp_path / "report.html"
    assert (
        report.main(
            [
                "--dataset",
                str(dataset_path(tmp_path)),
                "--run",
                str(run),
                "--out",
                str(out),
                "--no-tokenizer",
            ]
        )
        == 0
    )
    html = out.read_text()
    assert "__PAYLOAD__" not in html and "DecompressionStream" in html


def test_entropy_buckets_split_output_tokens(tmp_path):
    dataset = _dataset(tmp_path, lengths=(40,))
    lp = _base_logprob(dataset)
    sampler = _scores(dataset, "prefill", lp + 0.2)
    trainer = _scores(dataset, "teacher_forced", lp)
    trainer.entropy[:] = 0.05
    trainer.entropy[30:] = 2.0  # uncertain tail: 10 of the 24 OUTPUT tokens
    sampler.token_logprob[30:] = lp[30:] + 1.0
    b = compare.compare(dataset, {"prefill": sampler}, trainer, compare.Band())
    rows = b["modes"]["prefill"]["buckets"]["entropy"]
    assert [r["count"] for r in rows] == [14, 0, 0, 10]
    assert rows[0]["abs_mean"] == pytest.approx(0.2, rel=1e-4)
    assert rows[3]["abs_mean"] == pytest.approx(1.0, rel=1e-4)


def test_topk_renormalize_truncates_and_flags_tokens_outside(tmp_path):
    dataset = _dataset(tmp_path, lengths=(20,), prompt_len=4)
    lp = _base_logprob(dataset)
    score = _scores(dataset, "prefill", lp)
    token_ids = dataset.token_ids.copy()
    token_ids[5] = 0  # top-1 token of every position in _scores
    token_ids[6] = 3  # rank 4: outside the top-2
    score.token_logprob[5] = score.topk_logprobs[5, 0]
    k2 = compare.topk_renormalize(score, token_ids, 2)
    top2 = score.topk_logprobs[5, :2].astype(np.float64)
    lse = np.log(np.exp(top2).sum())
    assert k2.token_logprob[5] == pytest.approx(top2[0] - lse, abs=1e-6)
    assert np.isneginf(k2.token_logprob[6])
    assert np.isnan(k2.token_logprob[0])
    assert k2.mode == "prefill_top2"
    with pytest.raises(ValueError, match="rescore"):
        compare.topk_renormalize(score, token_ids, TOP_K + 1)


def test_compare_adds_topk_modes(tmp_path):
    dataset = _dataset(tmp_path)
    lp = _base_logprob(dataset)
    m = compare.compare(
        dataset,
        {"prefill": _scores(dataset, "prefill", lp)},
        _scores(dataset, "teacher_forced", lp),
        compare.Band(),
        top_k=2,
    )
    assert set(m["modes"]) == {"prefill", "prefill_top2"} and m["top_k"] == 2
    out = m["modes"]["prefill_top2"]["output"]
    assert out["num_outside_topk_sampler"] == out["num_outside_topk_trainer"]


def test_maxtext_rows_and_steps():
    from tools.rl.parity.trainers.maxtext import score as tm

    assert tm.row_length([10, 4097], {}) == 2 * tm.PAD_MULTIPLE
    assert tm.row_length([10, 4097], {"row_length": 65536}) == 65536
    with pytest.raises(ValueError, match="shorter than the longest"):
        tm.row_length([10, 4097], {"row_length": 4096})
    row = tm.pack_row([5, 6, 7], 6)
    assert row.tokens.tolist() == [5, 6, 7, 0, 0, 0]
    assert row.positions.tolist() == [0, 1, 2, 0, 0, 0]
    assert row.segment_ids.tolist() == [1, 1, 1, 0, 0, 0]
    assert tm.steps([3, 9, 5], 2) == [[1, 2], [0, None]]


def test_maxtext_pyconfig_argv_rejects_derived_keys():
    from tools.rl.parity.trainers.maxtext import score as tm

    recipe = {"weights": {"path": "/ckpt"}, "overrides": ["scan_layers=false"]}
    argv = tm.pyconfig_argv(recipe, "base.yml", 8192, 4, 8, "/out")
    assert argv[1:3] == ["base.yml", "scan_layers=false"]
    assert "per_device_batch_size=0.5" in argv
    assert "max_target_length=8192" in argv
    assert "load_parameters_path=/ckpt" in argv
    recipe["overrides"].append("max_target_length=4096")
    with pytest.raises(ValueError, match="derived"):
        tm.pyconfig_argv(recipe, "base.yml", 8192, 4, 8, "/out")


def test_maxtext_merge_shifts_rows_by_one(tmp_path):
    from tools.rl.parity.trainers.maxtext import score as tm

    dataset = _dataset(tmp_path, lengths=(5, 7), prompt_len=2)
    results = {}
    for i, t in enumerate(dataset.trajectories):
        n = len(t.token_ids)
        results[i] = {
            "lp": -np.arange(1, n, dtype=np.float32),
            "ids": np.full((n - 1, TOP_K), i, np.int32),
            "tlp": np.zeros((n - 1, TOP_K), np.float32),
            "ent": np.ones(n - 1, np.float32),
            "routed": np.full((n, NUM_LAYERS, EXPERTS_PER_TOKEN), i, np.int32),
        }
    scores = tm.merge_results(dataset, results, TOP_K, NUM_LAYERS)
    assert np.isnan(scores.token_logprob[[0, 5]]).all()
    np.testing.assert_array_equal(scores.token_logprob[1:5], [-1, -2, -3, -4])
    np.testing.assert_array_equal(scores.token_logprob[6:], -np.arange(1, 7))
    assert (scores.topk_ids[6:] == 1).all()
    assert scores.routed_experts.shape == (12, NUM_LAYERS, EXPERTS_PER_TOKEN)
    assert (scores.routed_experts[5:] == 1).all()
    scores.save(tmp_path / "s.npz")
    assert ScoreFile.load(tmp_path / "s.npz").backend == "maxtext"


def test_bf16_bits_roundtrip_is_exact_for_bf16_values():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 100, 1000).astype(np.float32)
    bf16 = from_bf16_bits(to_bf16_bits(x))
    assert np.array_equal(from_bf16_bits(to_bf16_bits(bf16)), bf16)
    assert np.abs(bf16 - x).max() <= np.abs(x).max() * 2.0**-8


def test_select_hidden_positions(tmp_path):
    dataset = _dataset(tmp_path)
    picked = select_hidden_positions(
        dataset, {"trajectories": ["t1", 2], "positions": "output", "max_tokens": 10}
    )
    assert sorted(picked) == [1, 2]
    assert picked[1].size == 10 and picked[1][0] == 16 and picked[1][-1] == 63
    assert np.all(np.diff(picked[2]) > 0)
    everything = select_hidden_positions(dataset, {"positions": "all"})
    assert np.array_equal(everything[0], np.arange(40))
    with pytest.raises(ValueError, match="no trajectory"):
        select_hidden_positions(dataset, {"trajectories": ["nope"]})


def _hidden(dataset, positions, vectors, points):
    return HiddenFile(
        backend="fake",
        dataset_sha256=dataset.sha256,
        points=points,
        positions=positions,
        vectors=to_bf16_bits(vectors),
        dtype="bfloat16",
    )


def test_hidden_metrics_locate_the_first_diverging_point(tmp_path):
    dataset = _dataset(tmp_path)
    points = hidden_point_names(3, sublayers=True)
    picked = select_hidden_positions(dataset, {"trajectories": [0, 2]})
    positions = np.concatenate([v + dataset.offsets[i] for i, v in picked.items()])
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, (positions.size, len(points), 64)).astype(np.float32)
    noisy = ref.copy()
    # The sampler departs from the trainer at layer1.attn and stays off.
    start = points.index("layer1.attn")
    noisy[:, start:] += 0.2 * rng.normal(0, 1, noisy[:, start:].shape)
    trainer = _hidden(dataset, positions, ref, points)
    trainer.save(tmp_path / hidden_file_name("trainer"))
    trainer = HiddenFile.load(tmp_path / hidden_file_name("trainer"))
    # Sampler captured whole layers only: compared on the common points.
    keep = [i for i, p in enumerate(points) if not p.endswith(".attn")]
    keep_noisy = noisy[:, keep]
    sampler = _hidden(dataset, positions, keep_noisy, [points[i] for i in keep])
    m = compare.hidden_metrics(dataset, sampler, trainer)
    rows = {r["point"]: r for r in m["points"]}
    assert list(rows) == [points[i] for i in keep]
    assert rows["embed"]["rel_l2_median"] < 0.01
    assert rows["layer0"]["rel_l2_median"] < 0.01
    assert rows["layer1"]["rel_l2_median"] > 0.1
    assert m["first_exceeding"]["0.1"] == "layer1"
    assert m["largest_growth"][0]["point"] == "layer1"
    assert m["num_positions"] == positions.size
    assert len(m["by_trajectory"][0]) == 2


def test_compare_main_adds_hidden_metrics(tmp_path):
    dataset = _dataset(tmp_path)
    run_dir = _run_dir(tmp_path, dataset, "a", 0.0)
    points = hidden_point_names(2, sublayers=False)
    positions = np.arange(16, 30, dtype=np.int64)
    ref = np.ones((positions.size, len(points), 8), dtype=np.float32)
    for side in ("sampler", "trainer"):
        _hidden(dataset, positions, ref, points).save(run_dir / hidden_file_name(side))
    compare.main(["--dataset", str(dataset_path(tmp_path)), "--run-dir", str(run_dir)])
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["hidden_states"]["points"][0]["rel_l2_median"] == 0.0


class _Lp:
    def __init__(self, logprob, rank):
        self.logprob = logprob
        self.rank = rank


class _Completion:
    def __init__(self, token_ids, logprobs, routed_experts=None):
        self.token_ids = token_ids
        self.logprobs = logprobs
        self.routed_experts = routed_experts


def _traj(n, mask, turn_spans=()):
    return Trajectory(
        id="t", token_ids=list(range(n)), loss_mask=mask, turn_spans=list(turn_spans)
    )


def test_assistant_turns_from_spans_or_mask():
    assert sampler_backend.assistant_turns(
        _traj(10, [0, 0, 1, 1, 0, 0, 1, 1, 1, 0])
    ) == [(2, 4), (6, 9)]
    assert sampler_backend.assistant_turns(_traj(6, [0, 0, 0, 1, 1, 1])) == [(3, 6)]
    spans = [[2, 5], [7, 9]]
    assert sampler_backend.assistant_turns(_traj(10, [0] * 10, spans)) == [
        (2, 5),
        (7, 9),
    ]
    with pytest.raises(ValueError, match="overlaps"):
        sampler_backend.assistant_turns(_traj(10, [0] * 10, [[2, 5], [4, 6]]))
    with pytest.raises(ValueError, match="empty"):
        sampler_backend.assistant_turns(_traj(10, [0] * 10, [[0, 3]]))


def test_forced_waves_decode_and_replay(tmp_path):
    trajectories = [
        Trajectory(
            id="a",
            token_ids=list(range(12)),
            loss_mask=[0] * 12,
            turn_spans=[[2, 4], [6, 8], [10, 12]],
        ),
        Trajectory(
            id="b", token_ids=list(range(8)), loss_mask=[0] * 8, turn_spans=[[3, 5]]
        ),
    ]
    dataset = save_dataset(tmp_path / "ds.jsonl", trajectories, "none")
    decode = sampler_backend.forced_waves(dataset, "decode")
    assert len(decode) == 1 and len(decode[0]) == 4
    salts = [r.cache_salt for r in decode[0]]
    assert len(set(salts)) == 4
    replay = sampler_backend.forced_waves(dataset, "replay")
    assert [[(r.traj, r.start, r.end) for r in w] for w in replay] == [
        [(0, 2, 4), (1, 3, 5)],
        [(0, 6, 8)],
        [(0, 10, 12)],
    ]
    assert {r.cache_salt for w in replay for r in w if r.traj == 0} == {"a"}
    with pytest.raises(ValueError, match="forced mode"):
        sampler_backend.forced_waves(dataset, "prefill")


def test_decode_scores_ranks_and_checks_trace():
    # The forced token 9 is outside the top-2 at the first step.
    rows = [
        {9: _Lp(-5.0, 7), 1: _Lp(-0.1, 1), 2: _Lp(-2.5, 2)},
        {3: _Lp(-0.2, 1), 4: _Lp(-1.9, 2)},
    ]
    lp, ids, top = sampler_backend.decode_scores(_Completion([9, 3], rows), [9, 3], 2)
    np.testing.assert_allclose(lp, [-5.0, -0.2])
    np.testing.assert_array_equal(ids, [[1, 2], [3, 4]])
    np.testing.assert_allclose(top, [[-0.1, -2.5], [-0.2, -1.9]])
    with pytest.raises(RuntimeError, match="trace_decode_token_ids"):
        sampler_backend.decode_scores(_Completion([1, 3], rows), [9, 3], 2)


def test_decode_routed_rows():
    routed = np.arange(3 * NUM_LAYERS * EXPERTS_PER_TOKEN).reshape(
        3, NUM_LAYERS, EXPERTS_PER_TOKEN
    )
    out = sampler_backend.decode_routed(_Completion([], [], routed), 10, 14)
    assert out.dtype == np.uint16 and out.shape[0] == 3
    with pytest.raises(RuntimeError, match="expected 4"):
        sampler_backend.decode_routed(_Completion([], [], routed), 10, 15)


def test_forced_mode_ignores_unscored_positions(tmp_path):
    dataset = _dataset(tmp_path)
    lp = _base_logprob(dataset)
    decode = _scores(dataset, "decode", lp)
    decode.token_logprob[~dataset.loss_mask.astype(bool)] = np.nan
    decode.topk_ids[~dataset.loss_mask.astype(bool)] = -1
    m = compare.compare(
        dataset,
        {"decode": decode},
        _scores(dataset, "teacher_forced", lp),
        compare.Band(),
    )["modes"]["decode"]
    assert m["output"]["top1_flip_rate"] == 0 and m["output"]["abs_max"] == 0
    assert m["prompt"]["num_scored"] == 0
    assert math.isnan(m["prompt"]["top1_flip_rate"])
    assert m["sequence"]["is_oob_ratio"] == 0


def test_cache_summary():
    log = [
        {"trajectory": "a", "start": 100, "end": 120, "num_cached_tokens": 0},
        {"trajectory": "a", "start": 300, "end": 320, "num_cached_tokens": 256},
    ]
    total = sampler_backend.cache_summary(log)["total"]
    assert total["prompt_tokens"] == 400 and total["cached_tokens"] == 256


def test_metric_definitions_documented():
    from tools.rl.parity.analysis.metrics import METRIC_DEFINITIONS

    ids = [m.id for m in METRIC_DEFINITIONS]
    assert "sequence.is_oob_ratio" in ids
    assert "output.abs_p999" in ids
    assert "hidden_states.final_norm.rel_l2_median" in ids
    assert len(ids) == len(set(ids))


def test_registry_resolves_canonical_suite_and_verifies_sha(tmp_path):
    from tools.rl.parity.datasets.registry import (
        file_sha256,
        resolve_dataset,
        resolve_suite,
    )

    path, defaults = resolve_suite("aime_hmmt_3turn_v1")
    assert path.exists()
    assert defaults["followup_template"] == "chatml-thinking"
    assert defaults["followup_on_length"] is True

    ds_path = tmp_path / "ds.jsonl"
    ds_path.write_text('{"schema_version": 1}\n')
    sha = file_sha256(ds_path)
    reg = tmp_path / "reg.yaml"
    reg.write_text(f"datasets:\n  demo_v1:\n    uri: {ds_path}\n    sha256: '{sha}'\n")
    resolved = resolve_dataset("demo_v1", registry_path=reg, cache_dir=tmp_path / "c")
    assert resolved.read_text() == ds_path.read_text()

    bad_reg = tmp_path / "bad.yaml"
    bad_reg.write_text(
        f"datasets:\n  demo_v1:\n    uri: {ds_path}\n    sha256: '{'0' * 64}'\n"
    )
    with pytest.raises(ValueError, match="sha256 mismatch"):
        resolve_dataset("demo_v1", registry_path=bad_reg, cache_dir=tmp_path / "c2")


def test_run_store_roundtrip_and_cli_list(tmp_path, capsys):
    from tools.rl.parity import cli
    from tools.rl.parity.core.store import RunStore

    ds = _dataset(tmp_path)
    ds_path = tmp_path / "ds.jsonl"
    store = RunStore(tmp_path / "store")
    sha = store.register_dataset(ds_path)
    assert sha == ds.sha256
    assert store.get_dataset(sha).exists()

    ref_src = tmp_path / "ref_src"
    ref_src.mkdir()
    _scores(
        ds, "teacher_forced", np.zeros(int(ds.offsets[-1])), backend="torchtitan"
    ).save(ref_src / "trainer_teacher_forced.npz")
    ref_dir = store.put_reference(sha, "torchtitan_bf16", ref_src)
    assert (ref_dir / "trainer_teacher_forced.npz").exists()

    run_src = tmp_path / "run_src"
    run_src.mkdir()
    _scores(ds, "prefill", np.zeros(int(ds.offsets[-1])), backend="vllm_torchtpu").save(
        run_src / "sampler_prefill.npz"
    )
    run_dir = store.put_run(sha, "bf16_v1", run_src)
    store.link_reference(run_dir, store.get_reference(sha, "torchtitan_bf16"))
    assert (run_dir / "trainer_teacher_forced.npz").exists()

    assert len(store.list_references(sha)) == 1
    assert [r["run_id"] for r in store.list_runs(sha)] == ["bf16_v1"]

    rc = cli.main(["list", "--store", str(tmp_path / "store")])
    assert rc == 0
    out = capsys.readouterr().out
    assert "aime_hmmt_3turn_v1" in out
    assert "bf16_v1" in out
