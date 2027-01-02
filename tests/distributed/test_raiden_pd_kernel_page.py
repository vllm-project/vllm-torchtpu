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
"""A prefill engine and its decode engine page their seq-along-lane KV caches
alike when both carry ``tpu_kv_transfer.kernel_page_tokens``, so their Raiden
layout fingerprints agree; Qwen3.5-397B-A17B engines with KV transfer get the
setting from the Qwen3.5 config hook.

The fingerprint of the seq-along-lane FA pool pins the batched-RPA kernel
page. A TP1 prefill runs 2304-token blocks and a TP8 decode 640-token blocks;
vLLM's own choice, the largest supported page that divides the block, gives
256 and 128. The fingerprints then differ and the source controller refuses
every transfer ("Layout fingerprint mismatch between source and
destination"), which is what the pair below reproduces without the setting.
"""

import contextlib
import copy
import json
import os
import re
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import CacheConfig
from vllm.v1.kv_cache_layout import KVCacheLayout as VllmKVCacheLayout
from vllm.v1.worker.utils import select_common_block_size

from tests.layers.adapter.kv_cache_layout_test_utils import kv_layout_vllm_config
from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.distributed.kv_transfer.raiden import seq_on_lane as sol
from vllm_torchtpu.layers.adapter import attention
from vllm_torchtpu.layers.adapter.attention import PallasBatchedRPAAttentionBackend
from vllm_torchtpu.models.qwen3_5 import hooks as qwen3_5_hooks

from .raiden_test_utils import SOL_LAYOUT, seq_on_lane_manifest, sol_tp8_gdn

BATCHED = PallasBatchedRPAAttentionBackend
QWEN35 = "Qwen3_5MoeForConditionalGeneration"
OTHER = "Qwen3NextForCausalLM"
# The text-config shape of Qwen3.5-397B-A17B, whose engines the config hook
# pages at 128, and of Qwen3.5-35B-A3B, which main's PCP disagg integration
# runs serve.
SHAPE_397B = {"num_experts": 512, "hidden_size": 4096, "num_hidden_layers": 60}
SHAPE_35B = {"num_experts": 256, "hidden_size": 2048, "num_hidden_layers": 40}

# Block sizes on main's GDN state sizing (bf16 SSM, fp32 conv).
PREFILL_BLOCK = 2304  # TP1 (pipeline-parallel) prefill
DECODE_BLOCK = 640  # TP8 decode

# Qwen3.5-397B: 2 KV heads of head_dim 256 in fp8; GDN 16 key and 64 value
# heads of dim 128. A TP1 prefill holds every head, a TP8 decode an eighth of
# the GDN heads (TP8_GDN) and one KV head.
TP1_GDN = rpm.GdnHeadGeometry(
    local_key_heads=16, local_value_heads=64, key_head_dim=128, value_head_dim=128
)
TP8_GDN = sol_tp8_gdn()


@contextlib.contextmanager
def _engine(
    monkeypatch,
    *,
    kv_role,
    arch=QWEN35,
    layout="HND",
    pcp=1,
    shape=SHAPE_397B,
    section=None,
):
    """A current vLLM config for one engine (``kv_layout_vllm_config``): the
    KV cache layout resolved as the runner resolves it, the model's
    architecture and text-config shape, a KV transfer config with
    ``kv_role`` (None: no KV transfer), an explicit ``tpu_kv_transfer``
    section (None: absent), and, for a Qwen3.5 architecture, the Qwen3.5
    config hook's serving defaults applied, as vLLM applies them while it
    builds the config."""
    from vllm.config import KVTransferConfig

    from vllm_torchtpu import patch_registry
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    # Building a VllmConfig runs the platform's check_and_update_config. That
    # applies the platform patches for the rest of the process (one replaces
    # torch_tpu's Pallas shape conversion, which later tests rely on) and edits
    # the TorchTPU bootstrap environment. The page selection needs neither, so
    # stub both, as the platform tests do, and let monkeypatch restore the one
    # variable the check pops (the helper undoes monkeypatch on exit).
    monkeypatch.setattr(patch_registry, "apply", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        TpuPlatform, "_prepare_singlehost_tpu_env", lambda *args, **kwargs: None
    )
    monkeypatch.delenv("TORCH_TPU_DP_SIZE", raising=False)

    def configure(config):
        config.parallel_config.prefill_context_parallel_size = pcp
        config.model_config = SimpleNamespace(
            architectures=[arch],
            architecture=arch,
            is_hybrid=True,
            hf_text_config=SimpleNamespace(**shape),
        )
        if kv_role is not None:
            config.kv_transfer_config = KVTransferConfig(
                kv_connector="TPURaidenConnector", kv_role=kv_role
            )
        if section is not None:
            config.additional_config["tpu_kv_transfer"] = section
        if arch == QWEN35:
            qwen3_5_hooks.apply_serving_defaults(config)

    with kv_layout_vllm_config(monkeypatch, layout, configure) as config:
        yield config


def _kernel_page(monkeypatch, block, **engine):
    """The kernel page vLLM's selection gives this engine's blocks."""
    with _engine(monkeypatch, **engine):
        return select_common_block_size(block, [BATCHED])


def _leg_fingerprint(*, block, kernel_page, num_kv_heads, gdn):
    """The seq-along-lane layout fingerprint of one engine whose FA cache is
    paged at ``kernel_page`` (two blocks, one FA and one GDN layer, with main's
    GDN state dtypes)."""
    fa_shape = (2 * block // kernel_page, 2 * num_kv_heads, 64, 4, kernel_page)
    manifest = seq_on_lane_manifest(
        fa_shape,
        gdn,
        num_kv_heads=num_kv_heads,
        builder=sol.build_qwen35_pool_manifest_sol,
        block_size=block,
        conv_dtype="torch.float32",
        ssm_dtype="torch.bfloat16",
    )
    assert sol.sol_fa_page_tokens(manifest) == block
    return sol.measured_sol_layout_fingerprint(
        manifest,
        rope_in_graph=False,
        layout_getter=lambda tensor: SOL_LAYOUT,
        package_version=lambda name: f"{name}-test",
    )


@pytest.mark.parametrize(
    "engine",
    [
        # Qwen3.5-397B: the config hook sets the page.
        {},
        # Any model: both legs carry the setting.
        {"arch": OTHER, "section": {"kernel_page_tokens": 128}},
    ],
)
def test_prefill_and_decode_register_the_same_layout(monkeypatch, engine):
    prefill_page = _kernel_page(
        monkeypatch, PREFILL_BLOCK, kv_role="kv_producer", **engine
    )
    decode_page = _kernel_page(
        monkeypatch, DECODE_BLOCK, kv_role="kv_consumer", **engine
    )
    prefill_fp, prefill_payload = _leg_fingerprint(
        block=PREFILL_BLOCK, kernel_page=prefill_page, num_kv_heads=2, gdn=TP1_GDN
    )
    decode_fp, decode_payload = _leg_fingerprint(
        block=DECODE_BLOCK, kernel_page=decode_page, num_kv_heads=1, gdn=TP8_GDN
    )
    assert prefill_payload == decode_payload
    assert prefill_fp == decode_fp
    assert prefill_payload["fa_kernel_page_tokens"] == 128


def test_differing_pages_are_refused_by_the_fingerprint():
    # What the pair registered without the rule: the payloads differ only in
    # the kernel page.
    fp_256, payload_256 = _leg_fingerprint(
        block=PREFILL_BLOCK, kernel_page=256, num_kv_heads=2, gdn=TP1_GDN
    )
    fp_128, payload_128 = _leg_fingerprint(
        block=DECODE_BLOCK, kernel_page=128, num_kv_heads=1, gdn=TP8_GDN
    )
    assert fp_256 != fp_128
    assert {k for k in payload_256 if payload_256[k] != payload_128[k]} == {
        "fa_kernel_page_tokens"
    }


@pytest.mark.parametrize("kv_role", ["kv_producer", "kv_consumer"])
def test_qwen3_5_engines_with_kv_transfer_page_at_128(monkeypatch, kv_role):
    with _engine(monkeypatch, kv_role=kv_role):
        assert BATCHED.get_supported_kernel_block_sizes() == [128]
    for block in (PREFILL_BLOCK, DECODE_BLOCK, 1280, 2560):
        assert _kernel_page(monkeypatch, block, kv_role=kv_role) == 128


def test_an_offloading_child_resolves_the_engines_page(monkeypatch):
    """vLLM's MultiConnector gives each child connector a shallow copy of the
    engine config with the child's own role (kv_both for the offloading child
    of a prefill engine); the copy shares the section the hook wrote."""
    from vllm.config import KVTransferConfig, set_current_vllm_config

    with _engine(monkeypatch, kv_role="kv_producer") as config:
        child = copy.copy(config)
        child.kv_transfer_config = KVTransferConfig(
            kv_connector="TPURaidenOffloadingConnector", kv_role="kv_both"
        )
        with set_current_vllm_config(child):
            assert BATCHED.get_supported_kernel_block_sizes() == [128]


def test_an_offload_only_engine_keeps_vllms_page(monkeypatch):
    """An engine whose only connector offloads (kv_both) has no peer to page
    alike with, so the hook leaves its page to vLLM, as on main."""
    with _engine(monkeypatch, kv_role="kv_both") as config:
        assert _section(config) is None
        assert BATCHED.get_supported_kernel_block_sizes() == [128, 256]


def test_other_models_keep_vllms_page(monkeypatch):
    with _engine(monkeypatch, kv_role="kv_producer", arch=OTHER):
        assert BATCHED.get_supported_kernel_block_sizes() == [128, 256]
    assert (
        _kernel_page(monkeypatch, PREFILL_BLOCK, kv_role="kv_producer", arch=OTHER)
        == 256
    )
    assert (
        _kernel_page(monkeypatch, DECODE_BLOCK, kv_role="kv_consumer", arch=OTHER)
        == 128
    )


def test_qwen3_5_without_kv_transfer_keeps_vllms_page(monkeypatch):
    with _engine(monkeypatch, kv_role=None):
        assert BATCHED.get_supported_kernel_block_sizes() == [128, 256]
    assert _kernel_page(monkeypatch, PREFILL_BLOCK, kv_role=None) == 256


def test_head_along_sublane_keeps_vllms_page(monkeypatch):
    with _engine(monkeypatch, kv_role="kv_producer", layout="NHD"):
        assert BATCHED.get_supported_kernel_block_sizes() == [128, 256]


def test_pcp_streaming_keeps_its_pages(monkeypatch):
    with _engine(monkeypatch, kv_role="kv_producer", pcp=8):
        assert BATCHED.get_supported_kernel_block_sizes() == [
            128,
            256,
            512,
            1024,
            2048,
            4096,
        ]


def test_engine_configs_leave_no_global_state(monkeypatch):
    # Later tests in the process must see torch_tpu's own Pallas shape
    # conversion and an unchanged environment. Run first or alone, this fails
    # if building an engine config applies the platform patches.
    from torch_tpu._internal.pallas import pallas

    shapes = (pallas.get_global_shape, pallas.get_local_shape)
    environ = dict(os.environ)
    with _engine(monkeypatch, kv_role="kv_producer"):
        pass
    assert (pallas.get_global_shape, pallas.get_local_shape) == shapes
    assert dict(os.environ) == environ


def test_other_qwen3_5_checkpoints_keep_vllms_page(monkeypatch):
    # The hook's 128-token page is for Qwen3.5-397B-A17B. Any other Qwen3.5
    # checkpoint keeps vLLM's choice, as on main.
    with _engine(monkeypatch, kv_role="kv_consumer", shape=SHAPE_35B):
        assert BATCHED.get_supported_kernel_block_sizes() == [128, 256]
    assert (
        _kernel_page(monkeypatch, PREFILL_BLOCK, kv_role="kv_producer", shape=SHAPE_35B)
        == 256
    )


def test_pcp_prefill_and_its_decode_page_alike_on_mains_runs(monkeypatch):
    """Main's PCP4 disagg runs (Qwen3.5-35B-A3B): a PCP4 prefill engine with
    768-token blocks keeps vLLM's PCP page list, and its TP2 decode engine with
    2304-token blocks must land on the same page (256), or the Raiden layout
    fingerprints differ and every transfer is refused."""
    with _engine(monkeypatch, kv_role="kv_producer", pcp=4, shape=SHAPE_35B):
        assert BATCHED.get_supported_kernel_block_sizes()[-1] == 4096
    prefill_page = _kernel_page(
        monkeypatch, 768, kv_role="kv_producer", pcp=4, shape=SHAPE_35B
    )
    decode_page = _kernel_page(
        monkeypatch, 2304, kv_role="kv_consumer", shape=SHAPE_35B
    )
    assert prefill_page == decode_page == 256


# The live pair script's HND mode (--kv-layout HND --block-size 4352): a PCP8
# prefill engine and a TP1 or TP2 decode engine of Qwen3.5-397B-A17B-FP8, both
# with 4352-token blocks.
LIVE_PAIR_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "disagg"
    / "run_qwen35_raiden_pcp8_dp8_live_pair.sh"
)
LIVE_PAIR_BLOCK = 4352


def _live_pair_hnd_section(interleave):
    """The tpu_kv_transfer section the live pair script adds to both roles'
    arguments under --kv-layout HND, for --interleave `interleave`."""
    match = re.search(
        r'if \[\[ "\$\{KV_LAYOUT\}" == HND \]\]; then\n'
        r"\s+common_args\+=\(--additional-config\s+(.+?)\)\n",
        LIVE_PAIR_SCRIPT.read_text(),
    )
    assert match, "the script gives the two roles no common page under HND"
    (value,) = shlex.split(match.group(1))
    config = json.loads(value.replace("${INTERLEAVE}", str(interleave)))
    return config["tpu_kv_transfer"]


@pytest.mark.parametrize("interleave", [128, 256])
def test_the_live_pair_scripts_hnd_legs_page_alike(monkeypatch, interleave):
    """The hook pages a Qwen3.5-397B-A17B decode engine at 128 tokens but
    leaves a PCP prefill engine to vLLM, which takes the largest page that
    divides its block (256 for 4352 tokens), so the live pair script's HND
    legs page apart unless both carry the same page. The script gives both
    roles --interleave as their page."""
    prefill = dict(kv_role="kv_producer", pcp=8)
    decode = dict(kv_role="kv_consumer")
    assert _kernel_page(monkeypatch, LIVE_PAIR_BLOCK, **prefill) == 256
    assert _kernel_page(monkeypatch, LIVE_PAIR_BLOCK, **decode) == 128
    section = _live_pair_hnd_section(interleave)
    assert section == {"kernel_page_tokens": interleave}
    for leg in (prefill, decode):
        page = _kernel_page(monkeypatch, LIVE_PAIR_BLOCK, section=section, **leg)
        assert page == interleave


@pytest.mark.parametrize("interleave", [64, 128, 256, 384, 512])
def test_the_live_pair_script_refuses_a_page_its_decode_leg_cannot_run(interleave):
    """Under --kv-layout HND the script gives both roles --interleave as their
    page, and its decode leg runs without prefill context parallelism, so the
    script takes only that kernel's pages and refuses any other interleave
    before it starts a role. The block (4608 tokens) is a multiple of every
    interleave here, so only the page check can refuse; an invalid run ID then
    stops an accepted interleave at the next check, before any launch."""
    from vllm.v1.kv_cache_layout import KVCacheLayout

    decode_pages = attention._batched_rpa_kernel_pages(KVCacheLayout.LBHNC, 1)
    assert decode_pages == [128, 256]
    result = subprocess.run(
        [
            "bash",
            str(LIVE_PAIR_SCRIPT),
            "--kv-layout",
            "HND",
            "--block-size",
            "4608",
            "--interleave",
            str(interleave),
            "--run-id",
            "not a run id",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 2, result.stderr
    if interleave in decode_pages:
        assert "run ID may contain only" in result.stderr
    else:
        assert (
            "--interleave must be 128 or 256 under HND, the pages the decode "
            f"kernel runs, got {interleave}" in result.stderr
        )


def _section(engine):
    return engine.additional_config.get("tpu_kv_transfer")


def test_hook_sets_the_page_only_for_a_397b_engine_with_kv_transfer(monkeypatch):
    with _engine(monkeypatch, kv_role="kv_consumer") as config:
        assert _section(config) == {"kernel_page_tokens": 128}
    # A PCP prefill engine keeps its page list, as on main.
    with _engine(monkeypatch, kv_role="kv_producer", pcp=4) as config:
        assert _section(config) is None
    with _engine(monkeypatch, kv_role=None) as config:
        assert _section(config) is None
    with _engine(monkeypatch, kv_role="kv_consumer", shape=SHAPE_35B) as config:
        assert _section(config) is None
    # The user's own section wins.
    explicit = {"kernel_page_tokens": 256}
    with _engine(monkeypatch, kv_role="kv_consumer", section=explicit) as config:
        assert _section(config) is explicit
        assert BATCHED.get_supported_kernel_block_sizes() == [256]


@pytest.mark.parametrize(
    "layout,page",
    [
        ("HND", 128),  # the measured legs' layout: the default is written
        ("NHD", None),
        (None, None),  # unset: the batched backend resolves to LBNHC
    ],
)
def test_hook_writes_the_page_only_where_it_applies(monkeypatch, layout, page):
    """The 128 default is written only for a seq-along-lane cache, so an
    engine on another layout, whose user never set the page, gets no warning
    from the platform's page check."""
    logger = Mock()
    with _engine(monkeypatch, kv_role="kv_consumer", layout=layout) as config:
        resolved = config.cache_config.get_resolved_kv_cache_layout()
        monkeypatch.setattr(attention, "logger", logger)
        attention.check_kv_transfer_page(config, resolved)
        section = _section(config)
    assert section == (None if page is None else {"kernel_page_tokens": page})
    logger.warning_once.assert_not_called()


def _hook_engine(monkeypatch, layout):
    """A Qwen3.5-397B producer for the hook alone, with VLLM_KV_CACHE_LAYOUT
    set to `layout` (unset for None) and no layout on the cache config."""
    if layout is None:
        monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    else:
        monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", layout)
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role="kv_producer"),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        model_config=SimpleNamespace(
            architectures=[QWEN35], hf_text_config=SimpleNamespace(**SHAPE_397B)
        ),
        cache_config=SimpleNamespace(kv_cache_layout=None),
        additional_config={},
    )


def _apply_hook(config):
    from vllm import envs as vllm_envs

    was_cached = vllm_envs._is_envs_cache_enabled()
    vllm_envs.disable_envs_cache()
    try:
        qwen3_5_hooks._apply_kv_transfer_page(config)
    finally:
        if was_cached:
            vllm_envs.enable_envs_cache()


@pytest.mark.parametrize(
    "layout,written",
    [("HND", True), ("LBHNC", True), ("NHD", False), ("LBNHC", False), (None, False)],
)
def test_hook_reads_the_layout_vllm_will_resolve(monkeypatch, layout, written):
    """vLLM runs the hook before it resolves the layout, so the hook reads
    VLLM_KV_CACHE_LAYOUT when the cache config holds none yet, under its
    legacy name or its layout name alike."""
    config = _hook_engine(monkeypatch, layout)
    _apply_hook(config)
    assert ("tpu_kv_transfer" in config.additional_config) is written


def test_the_hook_reads_layout_names_as_vllm_does():
    """For every name vLLM accepts, the hook's reading is vLLM's; an unknown
    name is refused by both. vLLM's parser is private, so only this test
    imports it: a change to vLLM's names fails here, not at plugin load."""
    from vllm.config.cache import _LAYOUT_COMPAT_ALIASES, _layout_from_name
    from vllm.v1.kv_cache_layout import KVCacheLayout

    assert qwen3_5_hooks._KV_LAYOUT_ALIASES == _LAYOUT_COMPAT_ALIASES
    names = [m.name for m in KVCacheLayout] + list(_LAYOUT_COMPAT_ALIASES)
    assert {n: qwen3_5_hooks._kv_layout(n) for n in names} == {
        n: _layout_from_name(n) for n in names
    }
    # Names are case- and space-sensitive in vLLM, so every variant of a
    # valid name is refused by both, as are other strings.
    variants = {
        v
        for n in names
        for v in (n.lower(), n.capitalize(), f" {n}", f"{n} ", f"{n}\n")
        if v not in names
    }
    for name in sorted(variants | {"HDN", "ND", "", "LB"}):
        with pytest.raises(ValueError, match="Unknown KV cache layout"):
            qwen3_5_hooks._kv_layout(name)
        with pytest.raises(ValueError):
            _layout_from_name(name)


@pytest.mark.parametrize("layout", ["HDN", ""])
def test_a_misspelt_layout_fails_with_vllms_message(monkeypatch, layout):
    """vLLM refuses a VLLM_KV_CACHE_LAYOUT outside its choices when the hook
    reads it, naming the variable and the valid values."""
    config = _hook_engine(monkeypatch, layout)
    with pytest.raises(ValueError, match="VLLM_KV_CACHE_LAYOUT.*Valid options"):
        _apply_hook(config)


def test_pcp_engine_honours_the_setting(monkeypatch):
    with _engine(
        monkeypatch,
        kv_role="kv_producer",
        pcp=4,
        shape=SHAPE_35B,
        section={"kernel_page_tokens": 128},
    ):
        assert BATCHED.get_supported_kernel_block_sizes() == [128]


def test_head_along_sublane_ignores_the_setting(monkeypatch):
    with _engine(
        monkeypatch,
        kv_role="kv_producer",
        arch=OTHER,
        layout="NHD",
        section={"kernel_page_tokens": 128},
    ):
        assert BATCHED.get_supported_kernel_block_sizes() == [128, 256]


@pytest.mark.parametrize(
    "kv_role,layout,reason",
    [
        (None, "HND", "the engine has no kv_transfer_config"),
        ("kv_producer", "NHD", "the LBNHC KV cache layout is not seq-along-lane"),
        ("kv_producer", "HND", None),
    ],
)
def test_a_page_the_engine_does_not_apply_is_logged(
    monkeypatch, kv_role, layout, reason
):
    logger = Mock()
    section = {"kernel_page_tokens": 128}
    with _engine(monkeypatch, kv_role=kv_role, layout=layout, section=section) as c:
        monkeypatch.setattr(attention, "logger", logger)
        attention.check_kv_transfer_page(
            c, c.cache_config.get_resolved_kv_cache_layout()
        )
    if reason is None:
        logger.warning_once.assert_not_called()
    else:
        (call,) = logger.warning_once.call_args_list
        assert call.args[2] == 128 and call.args[3].startswith(reason)


@pytest.mark.parametrize("backend,logged", [("other", True), ("batched", False)])
def test_a_page_another_attention_backend_ignores_is_logged(
    monkeypatch, backend, logged
):
    """Only the batched-RPA backend (--attention-backend CUSTOM) pages by the
    setting; on any other backend it is logged as ignored."""
    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend

    cls = PallasAttentionBackend if backend == "other" else BATCHED
    logger = Mock()
    section = {"kernel_page_tokens": 128}
    with _engine(monkeypatch, kv_role="kv_producer", section=section) as c:
        monkeypatch.setattr(attention, "logger", logger)
        attention.check_kv_transfer_page(
            c, c.cache_config.get_resolved_kv_cache_layout(), cls
        )
    if logged:
        (call,) = logger.warning_once.call_args_list
        assert call.args[3].startswith("the PallasAttentionBackend attention backend")
    else:
        logger.warning_once.assert_not_called()


@pytest.mark.parametrize(
    "custom,layout,page,outcome",
    [
        (True, "HND", 512, "refused"),
        (True, "HND", 128, "applied"),
        # The default backend runs only the head-along-sublane layout.
        (False, "NHD", 128, "the PallasAttentionBackend attention backend"),
    ],
)
def test_a_kv_offloading_engine_checks_its_page_at_startup(
    monkeypatch, custom, layout, page, outcome
):
    """vLLM builds the KV transfer config of --kv-offloading-size only after
    the platform's check_and_update_config, and the engine then applies the
    page. Building the engine's config therefore refuses a page its kernel
    lacks, does not log an applied page as ignored, and logs a page that
    another attention backend ignores for that reason."""
    from vllm import envs as vllm_envs
    from vllm.config import (
        CacheConfig,
        DeviceConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.config.attention import AttentionConfig
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

    from vllm_torchtpu import patch_registry
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    # The stubs _engine explains.
    monkeypatch.setattr(patch_registry, "apply", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        TpuPlatform, "_prepare_singlehost_tpu_env", lambda *args, **kwargs: None
    )
    monkeypatch.delenv("TORCH_TPU_DP_SIZE", raising=False)
    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", layout)
    logger = Mock()
    monkeypatch.setattr(attention, "logger", logger)

    def build():
        return VllmConfig(
            device_config=DeviceConfig(device="cpu"),
            attention_config=(
                AttentionConfig(backend=AttentionBackendEnum.CUSTOM)
                if custom
                else AttentionConfig()
            ),
            cache_config=CacheConfig(kv_offloading_size=4.0),
            additional_config={"tpu_kv_transfer": {"kernel_page_tokens": page}},
        )

    was_cached = vllm_envs._is_envs_cache_enabled()
    vllm_envs.disable_envs_cache()
    try:
        if outcome == "refused":
            with pytest.raises(ValueError, match=r"supported pages: \[128, 256\]"):
                build()
            return
        config = build()
        page_logs = [
            call
            for call in logger.warning_once.call_args_list
            if "kernel_page_tokens" in str(call.args[0])
        ]
        # vLLM added the offloading connector after the check above.
        assert config.kv_transfer_config is not None
        assert config.kv_transfer_config.kv_role == "kv_both"
        if outcome == "applied":
            assert page_logs == []
            resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
            with set_current_vllm_config(config):
                assert BATCHED.get_supported_kernel_block_sizes() == [page]
        else:
            (call,) = page_logs
            assert call.args[3].startswith(outcome)
    finally:
        # As kv_layout_vllm_config does: restore the environment before the
        # cache comes back.
        monkeypatch.undo()
        if was_cached:
            vllm_envs.enable_envs_cache()


def test_a_page_the_kernel_lacks_is_refused(monkeypatch):
    engine = _engine(
        monkeypatch,
        kv_role="kv_producer",
        arch=OTHER,
        section={"kernel_page_tokens": 512},
    )
    refused = pytest.raises(ValueError, match=r"supported pages: \[128, 256\]")
    with engine as config, refused:
        attention.check_kv_transfer_page(
            config, config.cache_config.get_resolved_kv_cache_layout(), BATCHED
        )


def _multi(name, *, role, raiden_role):
    """A ``name`` multi-connector config with ``role`` around a Raiden child
    with ``raiden_role`` and an offloading child (``kv_both``)."""
    return {
        "kv_connector": name,
        "kv_role": role,
        "kv_connector_extra_config": {
            "connectors": [
                {"kv_connector": "TPURaidenConnector", "kv_role": raiden_role},
                {"kv_connector": "TPURaidenOffloadingConnector", "kv_role": "kv_both"},
            ]
        },
    }


RAIDEN = "TPURaidenConnector"
OFFLOAD = "TPURaidenOffloadingConnector"
NOT_A_MULTIPLE = "not a multiple of cp_kv_cache_interleave_size=256"
DIFFERS = "differs from cp_kv_cache_interleave_size=128"


@pytest.mark.parametrize(
    "transfer,interleave,page,refusal",
    [
        # The guide's Step 2 prefill engine (PCP 2) with a 256-token interleave.
        ({"kv_connector": RAIDEN, "kv_role": "kv_producer"}, 256, 128, NOT_A_MULTIPLE),
        ({"kv_connector": RAIDEN, "kv_role": "kv_producer"}, 128, 256, DIFFERS),
        ({"kv_connector": RAIDEN, "kv_role": "kv_producer"}, 256, 256, None),
        # A kv_both Raiden worker is a producer (vLLM's is_kv_producer), under
        # either name of the connector.
        ({"kv_connector": RAIDEN, "kv_role": "kv_both"}, 128, 512, DIFFERS),
        ({"kv_connector": "TPUConnector", "kv_role": "kv_both"}, 128, 512, DIFFERS),
        # An offloading connector runs no seq-on-lane transfer, so only the
        # kernel's rule applies.
        ({"kv_connector": OFFLOAD, "kv_role": "kv_both"}, 256, 128, NOT_A_MULTIPLE),
        ({"kv_connector": OFFLOAD, "kv_role": "kv_both"}, 128, 512, None),
        (
            {"kv_connector": OFFLOAD, "kv_role": "kv_both"},
            0,
            128,
            "cp_kv_cache_interleave_size must be positive, got 0",
        ),
        # In a multi-connector the Raiden child's own role decides, as its
        # worker reads it from the child's config.
        (
            _multi("TPUMultiConnector", role="kv_producer", raiden_role="kv_producer"),
            128,
            512,
            DIFFERS,
        ),
        (
            _multi("MultiConnector", role="kv_both", raiden_role="kv_both"),
            128,
            512,
            DIFFERS,
        ),
        (
            _multi("TPUMultiConnector", role="kv_consumer", raiden_role="kv_consumer"),
            128,
            512,
            None,
        ),
        # vLLM's is_kv_producer is true here (the offloading child is kv_both),
        # but the Raiden child is a consumer.
        (
            _multi("MultiConnector", role="kv_both", raiden_role="kv_consumer"),
            128,
            512,
            None,
        ),
    ],
)
def test_a_pcp_page_the_pcp_kernel_or_transfer_rejects_is_refused(
    monkeypatch, transfer, interleave, page, refusal
):
    """On a PCP engine the PCP streaming kernel needs a page that
    cp_kv_cache_interleave_size divides, and the seq-on-lane transfer of a
    Raiden producer (kv_producer or kv_both) needs the page equal to it; the
    startup check refuses any other page."""
    from vllm.config import KVTransferConfig

    section = {"kernel_page_tokens": page}
    engine = _engine(monkeypatch, kv_role="kv_producer", pcp=2, section=section)
    with engine as config:
        config.kv_transfer_config = KVTransferConfig(**transfer)
        config.parallel_config.cp_kv_cache_interleave_size = interleave
        layout = config.cache_config.get_resolved_kv_cache_layout()
        if refusal is None:
            attention.check_kv_transfer_page(config, layout, BATCHED)
        else:
            with pytest.raises(ValueError, match=refusal):
                attention.check_kv_transfer_page(config, layout, BATCHED)


@pytest.mark.parametrize(
    "section,match",
    [
        (128, "must be a JSON object"),
        ({"page": 128}, r"tpu_kv_transfer has unknown keys \['page'\]"),
        ({"kernel_page_tokens": True}, r"must be int \| NoneType, got bool"),
        ({"kernel_page_tokens": 0}, "must be positive, got 0"),
        ({"kernel_page_tokens": "128"}, r"must be int \| NoneType, got str"),
    ],
)
def test_malformed_setting_is_refused(section, match):
    from vllm_torchtpu.layers.adapter.attention import kv_transfer_page_option

    with pytest.raises(ValueError, match=match):
        kv_transfer_page_option(
            SimpleNamespace(additional_config={"tpu_kv_transfer": section})
        )
    assert kv_transfer_page_option(SimpleNamespace(additional_config={})) is None


_POOLED_HYBRID = "Qwen3_5MoeForConditionalGeneration"
_SPLIT_HYBRID = "NemotronHForCausalLM"
_DENSE = "OPTForCausalLM"


def _set_model(
    monkeypatch, config, *, hybrid, architecture, pool, block, max_model_len
):
    """Give ``config`` a model, an explicit unified KV pool choice
    (``TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL``; None: unset, the architecture
    decides), 256 sequences and ``block`` as its --block-size (None: unset)."""
    if pool is None:
        monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
    else:
        monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", pool)
    config.model_config = SimpleNamespace(
        is_hybrid=hybrid,
        architecture=architecture,
        architectures=[architecture],
        max_model_len=max_model_len,
        dtype=torch.bfloat16,
        get_num_kv_heads=lambda parallel_config: 2,
        get_head_size=lambda: 128,
    )
    config.scheduler_config.max_num_seqs = 256
    if block is not None:
        config.cache_config.block_size = block
        config.cache_config.user_specified_block_size = True
    else:
        assert not config.cache_config.user_specified_block_size
        assert config.cache_config.block_size == CacheConfig.DEFAULT_BLOCK_SIZE


@pytest.mark.parametrize(
    "hybrid,architecture,pool,block,max_model_len,refused",
    [
        # A model that is not hybrid keeps its --block-size on the unified KV
        # pool.
        (False, _DENSE, "1", 128, 4096, True),
        (False, _DENSE, "1", 256, 4096, False),
        (False, _DENSE, "1", 512, 4096, False),
        # Without --block-size vLLM prefers a block the backend supports.
        (False, _DENSE, "1", None, 4096, False),
        # A block below the minimum page (512 tokens at 256 sequences) is not
        # raised on the unified KV pool: the platform refuses it whatever the
        # page, and the check judges the --block-size itself.
        (False, _DENSE, "1", 128, 262144, True),
        # A hybrid block on the unified KV pool is rounded up to the page
        # (the Qwen3.5 decode-leg block size tests in tests/models/qwen3_5),
        # with --block-size or without it.
        (True, _POOLED_HYBRID, None, 128, 4096, False),
        (True, _SPLIT_HYBRID, "1", 128, 4096, False),
        (True, _POOLED_HYBRID, None, None, 65536, False),
    ],
)
def test_a_page_that_does_not_divide_the_block_size_is_refused(
    monkeypatch, hybrid, architecture, pool, block, max_model_len, refused
):
    """An engine on the unified KV pool keeps its --block-size unless its
    model is hybrid, whose block the platform rounds up to the page. A page
    that does not divide a kept block would leave vLLM's kernel block
    selection with no size ("No common block size" in each worker after
    load_model()). The startup check refuses that page; every block it
    admits is one the selection pages at the pinned page. For a model that
    is not hybrid the block is the one the platform's own update
    (``update_block_size_for_backend``) leaves after the check."""
    section = {"kernel_page_tokens": 256}
    with _engine(monkeypatch, kv_role="kv_consumer", section=section) as config:
        _set_model(
            monkeypatch,
            config,
            hybrid=hybrid,
            architecture=architecture,
            pool=pool,
            block=block,
            max_model_len=max_model_len,
        )
        layout = config.cache_config.get_resolved_kv_cache_layout()
        logger = Mock()
        monkeypatch.setattr(attention, "logger", logger)
        if refused:
            match = rf"=256 does not divide this engine's KV cache block of {block} "
            with pytest.raises(ValueError, match=match):
                attention.check_kv_transfer_page(config, layout, BATCHED)
        else:
            attention.check_kv_transfer_page(config, layout, BATCHED)
            logger.warning_once.assert_not_called()
            assert BATCHED.get_supported_kernel_block_sizes() == [256]
        if hybrid:
            return
        # The platform's block update after load_model(), on this engine.
        from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

        monkeypatch.setattr(
            TpuPlatform, "_find_non_ssm_backend", classmethod(lambda cls, c: BATCHED)
        )
        if block is not None and attention.get_tpu_min_page_size(config) > block:
            assert refused
            with pytest.raises(ValueError, match="would violate min_page_size"):
                TpuPlatform.update_block_size_for_backend(config)
            return
        TpuPlatform.update_block_size_for_backend(config)
        final = config.cache_config.block_size
        if block is not None:
            assert final == block
        if refused:
            with pytest.raises(ValueError, match="No common block size"):
                select_common_block_size(final, [BATCHED])
        else:
            assert select_common_block_size(final, [BATCHED]) == 256


PER_LAYER = "the engine runs per-layer KV caches"


@pytest.mark.parametrize(
    "hybrid,architecture,pool,block,max_model_len",
    [
        # A model that is not hybrid runs per-layer KV caches unless the pool
        # is turned on; a block the page divides and one it does not.
        (False, _DENSE, None, 256, 4096),
        (False, _DENSE, None, 128, 4096),
        (False, _DENSE, "0", 512, 4096),
        # A hybrid model outside the pooled architectures, or a pooled one
        # with the pool turned off, with --block-size or without it.
        (True, _SPLIT_HYBRID, None, 128, 4096),
        (True, _POOLED_HYBRID, "0", 256, 4096),
        (True, _SPLIT_HYBRID, None, None, 65536),
        (True, _POOLED_HYBRID, "0", None, 65536),
    ],
)
def test_a_page_on_per_layer_kv_caches_is_logged_and_not_applied(
    monkeypatch, hybrid, architecture, pool, block, max_model_len
):
    """Only the unified KV pool splits a block into kernel pages
    (prepare_kernel_block_sizes); the runner allocates per-layer KV caches,
    and the attention kernel runs them, in pages of one block. So an engine
    on per-layer KV caches logs the setting as ignored at startup, whatever
    its block, and keeps vLLM's page list, which a connector resolving the
    page reads too."""
    section = {"kernel_page_tokens": 128}
    with _engine(monkeypatch, kv_role="kv_consumer", section=section) as config:
        _set_model(
            monkeypatch,
            config,
            hybrid=hybrid,
            architecture=architecture,
            pool=pool,
            block=block,
            max_model_len=max_model_len,
        )
        logger = Mock()
        monkeypatch.setattr(attention, "logger", logger)
        layout = config.cache_config.get_resolved_kv_cache_layout()
        attention.check_kv_transfer_page(config, layout, BATCHED)
        (call,) = logger.warning_once.call_args_list
        assert call.args[2] == 128 and call.args[3].startswith(PER_LAYER)
        assert attention.kv_transfer_kernel_page(config) is None
        assert BATCHED.get_supported_kernel_block_sizes() == [128, 256]


@pytest.mark.parametrize("pool,kernel_page", [(None, 256), ("1", 128)])
def test_the_offloading_store_pages_a_dense_cache_as_the_runner_does(
    monkeypatch, pool, kernel_page
):
    """A dense engine with --block-size 256, the seq-along-lane layout, the
    Raiden offloading connector and a pinned page of 128. On per-layer KV
    caches the runner allocates the attention cache in 256-token pages (one
    page per block), so the offloading store must view each block as one
    256-token page: as two 128-token pages its view would cut the page's
    leading axes, not its tokens, which lie on the last axis. On the unified
    KV pool (turned on here) the runner splits each block into the pinned
    128-token pages, and the store views it so."""
    from unittest.mock import patch

    from vllm.config import KVTransferConfig
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    from vllm_torchtpu.offload import raiden_store

    section = {"kernel_page_tokens": 128}
    with _engine(monkeypatch, kv_role="kv_both", section=section) as config:
        config.kv_transfer_config = KVTransferConfig(
            kv_connector=OFFLOAD, kv_role="kv_both"
        )
        _set_model(
            monkeypatch,
            config,
            hybrid=False,
            architecture=_DENSE,
            pool=pool,
            block=256,
            max_model_len=4096,
        )
        spec = FullAttentionSpec(
            block_size=256, num_kv_heads=2, head_size=128, dtype=torch.bfloat16
        )
        with patch(
            "vllm_torchtpu.platforms.tpu_platform.TpuPlatform."
            "_find_dense_attention_backend",
            return_value=BATCHED,
        ):
            block, page_shape = raiden_store._attention_backend_page(
                config,
                spec,
                selector_head_size=128,
                use_mla=False,
                has_sliding_window=False,
            )
        assert block == kernel_page
        runner_page = BATCHED.get_kv_cache_shape(
            1, kernel_page, 2, 128, torch.bfloat16
        )[1:]
        assert page_shape == tuple(runner_page)
        assert page_shape[-1] == kernel_page


@pytest.mark.parametrize("pcp", [1, 2])
@pytest.mark.parametrize("layout", list(attention.KV_LAYOUT_BY_VLLM_LAYOUT))
def test_the_page_list_and_the_setting_share_the_seq_along_lane_condition(layout, pcp):
    """The batched-RPA page list and the kernel page setting key on one
    condition, a seq-along-lane layout (LBHNC or the block-major BLHNC): on
    a PCP engine such a layout lists PCP streaming's pages up to 4096, and
    the setting is not ignored on it (the startup check refuses it on
    BLHNC). Any other layout lists 128 and 256, as does an engine without
    PCP."""
    seq_along_lane = (
        attention.KV_LAYOUT_BY_VLLM_LAYOUT[layout]
        is attention.batched_rpa_configs.KVLayout.SEQ_ALONG_LANE
    )
    assert attention.is_seq_along_lane_vllm_layout(layout) is seq_along_lane

    pages = attention._batched_rpa_kernel_pages(layout, pcp)
    if seq_along_lane and pcp > 1:
        assert pages == [128, 256, 512, 1024, 2048, 4096]
    else:
        assert pages == [128, 256]
    transfer = SimpleNamespace(
        kv_transfer_config=Mock(),
        cache_config=SimpleNamespace(kv_offloading_size=None),
        model_config=None,
    )
    reason = attention._kv_transfer_page_unused_reason(transfer, layout)
    assert (reason is None) is seq_along_lane


@pytest.mark.parametrize("block", [128, 256])
def test_a_page_on_a_block_major_layout_is_refused(monkeypatch, block):
    """The startup check's block rule is the per-layer layouts' rule, a
    kernel page that splits the block. No batched-RPA engine resolves a
    block-major layout, so the check refuses a pinned page on the
    block-major BLHNC layout whatever the block, a page equal to it
    included; on the per-layer LBHNC layout the same engine is admitted.
    Another backend ignores the page on BLHNC, as on any layout."""
    section = {"kernel_page_tokens": 128}
    with _engine(monkeypatch, kv_role="kv_consumer", section=section) as config:
        config.cache_config.block_size = block
        config.cache_config.user_specified_block_size = True
        blhnc, lbhnc = VllmKVCacheLayout.BLHNC, VllmKVCacheLayout.LBHNC
        with pytest.raises(ValueError, match="block-major BLHNC KV cache layout"):
            attention.check_kv_transfer_page(config, blhnc, BATCHED)
        attention.check_kv_transfer_page(config, lbhnc, BATCHED)
        attention.check_kv_transfer_page(
            config, blhnc, attention.PallasAttentionBackend
        )


_UNMAPPED_LAYOUTS = [
    layout
    for layout in VllmKVCacheLayout
    if layout not in attention.KV_LAYOUT_BY_VLLM_LAYOUT
]


@pytest.mark.parametrize("layout", _UNMAPPED_LAYOUTS, ids=lambda layout: layout.name)
def test_a_layout_without_a_kernel_page_layout_fails_closed(layout):
    """A vLLM layout the batched-RPA kernel has no page layout for (LHBNC
    and BHLNC on vLLM 0.34) raises KeyError, as the kernel's own lookups do,
    instead of reading as not seq-along-lane: neither the page list nor the
    kernel page setting runs on a guess."""
    with pytest.raises(KeyError):
        attention.is_seq_along_lane_vllm_layout(layout)
    with pytest.raises(KeyError):
        attention._batched_rpa_kernel_pages(layout, 2)
    transfer = SimpleNamespace(
        kv_transfer_config=Mock(),
        cache_config=SimpleNamespace(kv_offloading_size=None),
        model_config=None,
    )
    with pytest.raises(KeyError):
        attention._kv_transfer_page_unused_reason(transfer, layout)


@pytest.mark.parametrize("block_major", [False, True])
def test_every_layout_the_platform_can_resolve_has_a_kernel_page_layout(
    monkeypatch, block_major
):
    """Every layout a TPU attention backend of the adapter declares, and
    BLHNC, has a kernel page layout. ``TpuPlatform.check_and_update_config``
    resolves the KV cache layout among the layouts of the backend the engine
    selects (the batched-RPA backend for ``--attention-backend CUSTOM``,
    else the Pallas backend; this tree registers no other) or forces BLHNC
    for DeepSeek-V4, and keeps a layout a model's config hook set first
    (BLHNC, Qwen4-exp's), so the fail-closed lookup raises on no engine the
    platform starts. The flag is set in the environment, which
    ``vllm_torchtpu.envs`` reads at each lookup, so the module keeps no value
    after the test."""
    monkeypatch.setenv("VLLM_TPU_BLOCK_MAJOR_KV", "1" if block_major else "0")
    pallas = VllmKVCacheLayout.BLNHC if block_major else VllmKVCacheLayout.LBNHC
    assert attention.PallasAttentionBackend.supported_kv_cache_layouts() == (pallas,)
    backends = [
        attention.PallasAttentionBackend,
        attention.PallasBatchedRPAAttentionBackend,
        attention.PallasMLAttentionBackend,
        attention.VllmTPUDeepseekV32IndexerBackend,
    ]
    layouts = {VllmKVCacheLayout.BLHNC}
    for backend in backends:
        layouts.update(backend.supported_kv_cache_layouts())
    assert layouts <= set(attention.KV_LAYOUT_BY_VLLM_LAYOUT)


@pytest.mark.parametrize("page", [512, 4096, 8192])
def test_pcp_engine_honours_a_page_only_its_list_has(monkeypatch, page):
    """A PCP engine's page list goes up to 4096 tokens: the startup check
    admits a page past 256 there, which the engine then runs, and refuses a
    page past 4096. The prefill engine's interleave equals the page, as its
    seq-on-lane transfer needs."""
    section = {"kernel_page_tokens": page}
    with _engine(monkeypatch, kv_role="kv_producer", pcp=4, section=section) as config:
        config.parallel_config.cp_kv_cache_interleave_size = page
        layout = config.cache_config.get_resolved_kv_cache_layout()
        if page > 4096:
            pages = r"\[128, 256, 512, 1024, 2048, 4096\]"
            with pytest.raises(ValueError, match=f"supported pages: {pages}"):
                attention.check_kv_transfer_page(config, layout, BATCHED)
        else:
            attention.check_kv_transfer_page(config, layout, BATCHED)
            assert BATCHED.get_supported_kernel_block_sizes() == [page]
