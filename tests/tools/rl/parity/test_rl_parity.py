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
import pathlib
import struct

import numpy as np
import pytest

from tools.rl.parity.core import config
from tools.rl.parity.core.schema import (
    HiddenFile,
    ScoreFile,
    Trajectory,
    load_dataset,
    save_dataset,
    score_file_name,
    to_bf16_bits,
)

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


def dataset_path(tmp_path):
    return tmp_path / "ds.jsonl"


def _unpack(payload: bytes):
    raw = gzip.decompress(payload)
    (hlen,) = struct.unpack("<I", raw[:4])
    header = json.loads(raw[4 : 4 + hlen])
    return header, raw[4 + hlen :]


def _hidden(dataset, positions, vectors, points):
    return HiddenFile(
        backend="fake",
        dataset_sha256=dataset.sha256,
        points=points,
        positions=positions,
        vectors=to_bf16_bits(vectors),
        dtype="bfloat16",
    )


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
