# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DeepSeek-V4.1 family checks the configuration before any program
loads: what it cannot serve fails while vLLM configures, and importing the
family module imports none of the program's modules."""

import json
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from vllm_torchtpu.megakernel import backend, loader
from vllm_torchtpu.megakernel.config import MegakernelEngineConfig
from vllm_torchtpu.megakernel.deepseek_v41 import program

from .megakernel_fakes import vllm_config as fake_vllm_config

pytestmark = pytest.mark.cpu_test


def _config(**changes):
    """scripts/dsv41f_mk_bench/serve.sh's megakernel engine with DSpark."""
    values = dict(
        architecture="DeepseekV41ForCausalLM",
        tensor_parallel_size=8,
        max_num_seqs=16,
        max_model_len=1_048_576,
        max_num_batched_tokens=2048,
        enable_expert_parallel=True,
        speculative_method="dspark",
        num_speculative_tokens=5,
        loader_options={"load_format": "runai_streamer", "prefill": True},
    )
    values.update(changes)
    return MegakernelEngineConfig(**values)


def _vllm_config(model, *, moe="gmm", cpu_offload=True, model_weights=""):
    return SimpleNamespace(
        additional_config={"deepseek_v41": {"execution": "ced", "moe": moe}},
        engram_config=SimpleNamespace(cpu_offload=cpu_offload),
        model_config=SimpleNamespace(
            model=str(model), model_weights=model_weights, revision=None
        ),
        load_config=SimpleNamespace(
            download_dir="/weights", ignore_patterns=["original/**/*"]
        ),
    )


def test_importing_the_family_does_not_import_the_program():
    module = "vllm_torchtpu.megakernel.deepseek_v41.program"
    code = (
        f"import sys, {module}; "
        "print(json.dumps(sorted(m for m in sys.modules if m.startswith("
        "('vllm_torchtpu.megakernel.bridge', "
        "'vllm_torchtpu.megakernel.deepseek_v41.')))))"
    )
    out = subprocess.run(
        [sys.executable, "-c", "import json; " + code],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert json.loads(out.strip().splitlines()[-1]) == [module]


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"speculative_method": None, "num_speculative_tokens": 0},
        {"max_num_seqs": 32},
        # Without DSpark the request cap is the decode program's own.
        {"speculative_method": None, "num_speculative_tokens": 0, "max_num_seqs": 48},
        {"loader_options": {}},
        {"loader_options": {"load_format": "auto", "prefill": False}},
    ],
)
def test_a_supported_configuration_passes(tmp_path, changes):
    config = _config(**changes)
    capabilities = program.FAMILY.capabilities(config)
    assert capabilities.prefills == config.loader_options.get("prefill", False)
    program.FAMILY.check_vllm_config(config, _vllm_config(tmp_path))


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"num_speculative_tokens": 3}, '"num_speculative_tokens": 5'),
        ({"max_num_seqs": 33}, "--max-num-seqs <= 32"),
        ({"loader_options": {"prefill": "false"}}, '"prefill" takes true or false'),
        ({"loader_options": {"prefill": 1}}, '"prefill" takes true or false'),
        ({"loader_options": {"load_format": "megakernel"}}, "not 'megakernel'"),
        ({"loader_options": {"load_format": 3}}, "not 3"),
    ],
)
def test_capabilities_refuse_what_the_program_cannot_run(changes, error):
    with pytest.raises((NotImplementedError, ValueError), match=error):
        program.FAMILY.capabilities(_config(**changes))


@pytest.mark.parametrize(
    ("vllm_changes", "error"),
    [
        ({"moe": "fused_ep_w4a8"}, '"moe": "gmm"'),
        ({"cpu_offload": False}, '"cpu_offload": true'),
    ],
)
def test_the_stock_models_settings_are_checked(tmp_path, vllm_changes, error):
    with pytest.raises(NotImplementedError, match=error):
        program.FAMILY.check_vllm_config(
            _config(), _vllm_config(tmp_path, **vllm_changes)
        )


def test_a_local_checkpoint_is_read_in_place(tmp_path):
    assert program.checkpoint_dir(_vllm_config(tmp_path)) == str(tmp_path)


@pytest.mark.parametrize(
    "vllm_config",
    [
        # vLLM pulls an object-store model's config files into a local
        # directory and keeps the URI as model_weights.
        _vllm_config("/cache/model_streamer/0123abcd", model_weights="gs://b/m"),
        _vllm_config("s3://bucket/model"),
    ],
)
def test_an_object_store_checkpoint_fails_early(vllm_config):
    with pytest.raises(NotImplementedError, match="local directory or a Hugging"):
        program.FAMILY.check_vllm_config(_config(), vllm_config)
    # Neither the prefill program nor DSpark: the files are not read.
    plain = _config(speculative_method=None, num_speculative_tokens=0)
    program.FAMILY.check_vllm_config(replace(plain, loader_options={}), vllm_config)


def test_a_hub_checkpoint_resolves_to_the_loaders_snapshot(monkeypatch):
    from vllm.model_executor.model_loader import weight_utils

    calls = []

    def weights(model, cache_dir, allow_patterns, revision=None, **kwargs):
        calls.append(("weights", model, cache_dir, allow_patterns, revision, kwargs))
        return "/weights/snapshots/abc"

    def one_file(model, name, cache_dir, subfolder=None, revision=None):
        calls.append(("file", model, name, cache_dir, revision))

    monkeypatch.setattr(weight_utils, "download_weights_from_hf", weights)
    monkeypatch.setattr(
        weight_utils, "download_safetensors_index_file_from_hf", one_file
    )
    vllm_config = _vllm_config("org/DeepSeek-V4.1-Flash")
    vllm_config.model_config.revision = "main"
    assert program.checkpoint_dir(vllm_config) == "/weights/snapshots/abc"
    assert calls == [
        (
            "weights",
            "org/DeepSeek-V4.1-Flash",
            "/weights",
            ["*.safetensors"],
            "main",
            {"ignore_patterns": ["original/**/*"]},
        ),
        (
            "file",
            "org/DeepSeek-V4.1-Flash",
            "model.safetensors.index.json",
            "/weights",
            "main",
        ),
        ("file", "org/DeepSeek-V4.1-Flash", "config.json", "/weights", "main"),
    ]


def test_the_backend_selects_the_family(monkeypatch):
    monkeypatch.setenv("LIBTPU_INIT_ARGS", " ".join(program.FAMILY.libtpu_flags))

    def config(**overrides):
        config = fake_vllm_config(
            architectures=("DeepseekV41ForCausalLM",),
            extra={"load_format": "runai_streamer"},
            **overrides,
        )
        # The stock settings the program reads in place.
        config.additional_config = {"deepseek_v41": {"moe": "gmm"}}
        config.engram_config = SimpleNamespace(cpu_offload=True)
        return config

    assert backend.family(config()) is program.FAMILY
    assert backend.selected(config())
    assert backend.loader_options(config()) == {"load_format": "runai_streamer"}
    capabilities = backend.capabilities(config())
    assert capabilities.speculation == "dspark" and not capabilities.prefills
    # Temperature and seeds are sampled in the head; top-k / top-p are not.
    assert capabilities.sampling == {"temperature", "seed"}
    with pytest.raises(NotImplementedError, match="--tensor-parallel-size 8"):
        backend.capabilities(config(tensor_parallel_size=4))


def test_power_of_two_batches_and_the_max_compile():
    assert program.batch_sizes(1) == (1,)
    assert program.batch_sizes(16) == (1, 2, 4, 8, 16)
    assert program.batch_sizes(48) == (1, 2, 4, 8, 16, 32, 48)


def test_dspark_registers_the_drafts_layers(monkeypatch):
    built = []
    monkeypatch.setattr(
        loader.MegakernelModelLoader,
        "load_model",
        lambda self, vllm_config, model_config: built.append(
            (vllm_config, model_config)
        )
        or "draft",
    )
    config = fake_vllm_config(architectures=("DeepseekV41ForCausalLM",))
    assert program.FAMILY.register_kv_layers(config) is None
    draft_model_config = SimpleNamespace(runner_type="generate")
    config.speculative_config = SimpleNamespace(
        method="dspark", draft_model_config=draft_model_config
    )
    assert program.FAMILY.register_kv_layers(config) == "draft"
    ((draft_config, model_config),) = built
    # Copies: the target's configs keep their own model and runner type.
    assert model_config.runner_type == "draft"
    assert draft_model_config.runner_type == "generate"
    assert draft_config.model_config is model_config and draft_config is not config
