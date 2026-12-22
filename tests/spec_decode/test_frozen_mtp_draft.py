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
"""Frozen MTP draft for RL rollouts (TPU_MTP_DRAFT_WEIGHTS_DIR).

The target is built with load_format=dummy and filled by weight sync; the
draft is read from a separate HF checkpoint directory with a real loader, and
only its mtp.* weights are loaded (the shared embed_tokens / lm_head stay
borrowed from the target).
"""

import contextlib
import enum
from types import SimpleNamespace

import pytest
import torch

from .proposer_test_utils import make_proposer

_DIR_ENV = "TPU_MTP_DRAFT_WEIGHTS_DIR"


class _LoadFormat(enum.Enum):
    DUMMY = "dummy"
    AUTO = "auto"


def _patch_contexts(monkeypatch, e3, loaders):
    def _get_model_loader(cfg):
        loaders.append(cfg)
        return _Loader(cfg)

    monkeypatch.setattr(e3, "get_model_loader", _get_model_loader)
    monkeypatch.setattr(e3, "set_model_tag", lambda _tag: contextlib.nullcontext())
    monkeypatch.setattr(
        e3, "set_current_vllm_config", lambda _cfg: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        e3, "set_vllm_model_wrapper_context", lambda **_kw: contextlib.nullcontext()
    )
    monkeypatch.setattr(e3, "_force_draft_tp1", lambda: contextlib.nullcontext())


class _Loader:
    def __init__(self, cfg):
        self.cfg = cfg
        self.load_model_calls = []

    def load_model(self, *, vllm_config, model_config):
        self.load_model_calls.append((vllm_config, model_config))
        return torch.nn.Linear(1, 1)


def _proposer(method="mtp", load_format="dummy"):
    proposer = make_proposer(draft_tp=1, method=method)
    proposer.runner = SimpleNamespace(mesh=object())
    proposer.vllm_config.load_config = SimpleNamespace(
        load_format=load_format,
        model_loader_extra_config={},
        device=None,
    )
    proposer.vllm_config.device_config = SimpleNamespace(device="cpu")
    proposer.vllm_config.compilation_config = SimpleNamespace(
        inductor_compile_config={}
    )
    proposer.speculative_config.draft_model_config = SimpleNamespace(
        runner_type=None, model="/hf/target", dtype=torch.bfloat16
    )
    return proposer


@pytest.mark.parametrize(
    "weights_dir, method, load_format, frozen",
    [
        ("/ckpt/mtp", "mtp", "dummy", True),
        ("/ckpt/mtp", "mtp", "DUMMY", True),
        ("/ckpt/mtp", "mtp", _LoadFormat.DUMMY, True),
        ("/ckpt/mtp", "mtp", "auto", False),
        ("/ckpt/mtp", "mtp", _LoadFormat.AUTO, False),
        ("/ckpt/mtp", "mtp", "safetensors", False),
        ("", "mtp", "dummy", False),
        (None, "mtp", "dummy", False),
        ("/ckpt/mtp", "eagle3", "dummy", False),
    ],
)
def test_frozen_mtp_load_config_selection(
    monkeypatch, weights_dir, method, load_format, frozen
):
    """Only a dummy target + a weights dir + MTP picks the real loader."""
    if weights_dir is None:
        monkeypatch.delenv(_DIR_ENV, raising=False)
    else:
        monkeypatch.setenv(_DIR_ENV, weights_dir)
    proposer = _proposer(method=method, load_format=load_format)
    target_load_config = proposer.vllm_config.load_config

    cfg = proposer._frozen_mtp_draft_load_config()

    if not frozen:
        assert cfg is None
        return
    assert cfg is not target_load_config
    assert cfg.load_format == "safetensors"
    assert cfg.model_loader_extra_config == {
        "enable_multithread_load": True,
        "num_threads": 8,
    }
    # The target's own load config is left untouched (it stays dummy).
    assert target_load_config.load_format == load_format
    assert target_load_config.model_loader_extra_config == {}


def test_frozen_mtp_load_config_tolerates_opaque_load_config(monkeypatch):
    """A load config without load_format (as in other unit tests) is not dummy."""
    monkeypatch.setenv(_DIR_ENV, "/ckpt/mtp")
    proposer = _proposer()
    proposer.vllm_config.load_config = object()
    assert proposer._frozen_mtp_draft_load_config() is None


@pytest.mark.parametrize(
    "weights_dir, load_format, frozen",
    [
        ("/ckpt/mtp", "dummy", True),
        ("/ckpt/mtp", "auto", False),
        ("", "dummy", False),
    ],
)
def test_load_draft_model_uses_frozen_loader_and_dir(
    monkeypatch, weights_dir, load_format, frozen
):
    """The frozen path loads the draft from the weights dir with the real
    loader and records that load config on the draft vllm config; otherwise
    the draft load is unchanged (target loader, target model path)."""
    import vllm_torchtpu.spec_decode.eagle3 as e3

    monkeypatch.setenv(_DIR_ENV, weights_dir)
    proposer = _proposer(load_format=load_format)
    target_load_config = proposer.vllm_config.load_config
    loaders = []
    _patch_contexts(monkeypatch, e3, loaders)

    proposer._load_draft_model()

    used_cfg = loaders[-1]
    if frozen:
        assert len(loaders) == 2  # target loader built first, then replaced
        assert used_cfg.load_format == "safetensors"
        assert proposer.draft_vllm_config.load_config is used_cfg
    else:
        assert loaders == [target_load_config]
        assert proposer.draft_vllm_config.load_config is target_load_config
    assert proposer.vllm_config.load_config is target_load_config
    assert target_load_config.load_format == load_format
    # The speculative config's own draft model config is never mutated.
    assert proposer.speculative_config.draft_model_config.model == "/hf/target"


def test_load_draft_model_points_draft_config_at_weights_dir(monkeypatch):
    import vllm_torchtpu.spec_decode.eagle3 as e3

    monkeypatch.setenv(_DIR_ENV, "/ckpt/mtp")
    proposer = _proposer()
    loaders = []
    seen = {}
    _patch_contexts(monkeypatch, e3, loaders)

    class _RecordingLoader(_Loader):
        def load_model(self, *, vllm_config, model_config):
            seen["model"] = model_config.model
            seen["load_format"] = vllm_config.load_config.load_format
            return torch.nn.Linear(1, 1)

    monkeypatch.setattr(e3, "get_model_loader", lambda cfg: _RecordingLoader(cfg))

    proposer._load_draft_model()

    assert seen == {"model": "/ckpt/mtp", "load_format": "safetensors"}


@pytest.mark.parametrize(
    "weights_dir, load_format, expect_mtp_only",
    [
        ("/ckpt/mtp", "dummy", True),
        ("/ckpt/mtp", "auto", False),
        ("", "dummy", False),
    ],
)
def test_sharing_head_filters_to_mtp_weights_when_frozen(
    monkeypatch, weights_dir, load_format, expect_mtp_only
):
    """With a frozen draft only mtp.* names reach the draft's load_weights
    (shard files from the separate checkpoint can also hold target keys);
    the borrowed embed_tokens / lm_head are skipped either way. Without the
    frozen path the filter is the existing shared-key one."""
    import vllm.model_executor.model_loader.utils as loader_utils
    from vllm.model_executor.model_loader import base_loader

    import vllm_torchtpu.spec_decode.eagle3 as e3

    monkeypatch.setenv(_DIR_ENV, weights_dir)
    proposer = _proposer(load_format=load_format)
    proposer._draft_tp_matches_target = True
    proposer._draft_replicated = False

    target_embed = torch.nn.Embedding(4, 2)
    target_head = torch.nn.Linear(2, 4)
    target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=target_embed), lm_head=target_head
    )
    seen = {}

    class Draft(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Embedding(4, 2)
            self.lm_head = torch.nn.Linear(2, 4)
            self.config = SimpleNamespace(tie_word_embeddings=False)

        def load_weights(self, weights):
            seen["names"] = [name for name, _ in weights]
            return set(seen["names"])

    names = [
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.layers.3.mlp.gate.weight",  # target key in a mixed shard
        "mtp.fc.weight",
        "mtp.layers.0.mlp.gate.weight",
        "mtp.embed_tokens.weight",  # name with a shared fragment: still skipped
    ]

    class _Loader:
        def load_weights(self, model, model_config):
            seen["model_path"] = model_config.model
            model.load_weights([(n, i) for i, n in enumerate(names)])

    monkeypatch.setattr(loader_utils, "initialize_model", lambda **kw: Draft())
    monkeypatch.setattr(base_loader, "_has_online_quant", lambda model: False)
    monkeypatch.setattr(
        base_loader, "process_weights_after_loading", lambda *a, **kw: None
    )
    monkeypatch.setattr(e3, "get_model_loader", lambda _cfg: _Loader())
    monkeypatch.setattr(e3, "set_model_tag", lambda _tag: contextlib.nullcontext())
    monkeypatch.setattr(
        e3, "set_current_vllm_config", lambda _cfg: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        e3, "set_vllm_model_wrapper_context", lambda **kw: contextlib.nullcontext()
    )
    monkeypatch.setattr(e3, "_force_draft_tp1", lambda: contextlib.nullcontext())

    proposer._load_draft_model(target)

    assert proposer.draft_model.model.embed_tokens is target_embed
    assert proposer.draft_model.lm_head is target_head
    if expect_mtp_only:
        assert seen["names"] == ["mtp.fc.weight", "mtp.layers.0.mlp.gate.weight"]
        assert seen["model_path"] == "/ckpt/mtp"
    else:
        assert seen["names"] == [
            "model.layers.3.mlp.gate.weight",
            "mtp.fc.weight",
            "mtp.layers.0.mlp.gate.weight",
        ]
        assert seen["model_path"] == "/hf/target"
    assert "load_weights" not in proposer.draft_model.__dict__
