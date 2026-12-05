# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1-Flash (``DeepseekV41ForCausalLM``) on the megakernel backend.

The program runs at vLLM TP 8 with expert parallelism: one v7x host, four
chips of two TensorCores, every device one rank of the kernel mesh. It serves
the aggregate role (no KV transfer config): the v2 model's packed FP8 Index-K
cache refuses external KV transfer, so a P/D decode role cannot build it.
The runner holds the stock v2 model with its weights; the program reads the
stock weight arrays in place (``stock_weights``; HBM holds one copy) and
works on the same KV pools (``kv_binding``). The stock model must run the gmm
MoE path and keep its Engram tables in host memory (``--engram-config
'{"cpu_offload": true}'``): the program reads those arrays in their layout.

The decode megakernel (``decoder.StackDecoder``) runs every decoding request
and each prompt's last token. The loader options
(``--model-loader-extra-config``):

* ``"load_format"``: the stock model's load format (default ``auto``).
* ``"prefill": true``: the prefill megakernel (``prefill_engine``) runs the
  prompt chunks too, and the stock forward never runs; without it the stock
  forward runs the prompt chunks.

With DSpark the runner loads the stock draft model (its three SWA layers are
KV cache layers too) and the program drafts from its weights; it drafts
blocks of 5 tokens for up to :data:`DSPARK_MAX_REQUESTS` requests a step.

The prefill program and DSpark's verify also read tensors from the
checkpoint's safetensors files: ``--model`` must be a local directory or a
Hugging Face model id (its snapshot in the weights cache).

This module only checks the configuration; it imports the program's modules
when it builds one.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

from vllm_torchtpu.megakernel.config import MegakernelEngineConfig
from vllm_torchtpu.megakernel.program import (
    Capabilities,
    ProgramFamily,
)

AXIS = "tp"
TP_SIZE = 8
DSPARK_BLOCK = 5  # DSpark num_speculative_tokens (``kernels.draft.BLOCK``)
# DSpark verify requests per step: a 64-request step (384 rows of full-DP
# verify) plans past the VMEM budget.
DSPARK_MAX_REQUESTS = 32


def prefills(config: MegakernelEngineConfig) -> bool:
    """The ``"prefill"`` loader option (raises unless a bool)."""
    value = config.loader_options.get("prefill", False)
    if not isinstance(value, bool):
        raise ValueError('"prefill" takes true or false')
    return value


def check(config: MegakernelEngineConfig) -> None:
    """Raise unless vLLM's configuration is the layout the program runs."""
    if config.tensor_parallel_size != TP_SIZE:
        raise NotImplementedError(
            f"the DeepSeek-V4.1 megakernel runs on one v7x host: set "
            f"--tensor-parallel-size {TP_SIZE}, not {config.tensor_parallel_size}"
        )
    if not config.enable_expert_parallel:
        raise NotImplementedError(
            "the DeepSeek-V4.1 megakernel shards experts over the ranks: set "
            "--enable-expert-parallel"
        )
    if config.decode_context_parallel_size != 1:
        raise NotImplementedError(
            "the DeepSeek-V4.1 megakernel keeps the KV cache on every rank: "
            "unset --decode-context-parallel-size"
        )
    prefills(config)
    check_load_format(config.loader_options.get("load_format", "auto"))
    if config.speculative_method == "dspark":
        if config.num_speculative_tokens != DSPARK_BLOCK:
            raise NotImplementedError(
                f"the DeepSeek-V4.1 megakernel drafts DSpark blocks of "
                f"{DSPARK_BLOCK}: set --speculative-config "
                f'"num_speculative_tokens": {DSPARK_BLOCK}'
            )
        if config.max_num_seqs > DSPARK_MAX_REQUESTS:
            raise NotImplementedError(
                f"the DeepSeek-V4.1 megakernel verifies up to "
                f"{DSPARK_MAX_REQUESTS} requests per step: set --max-num-seqs "
                f"<= {DSPARK_MAX_REQUESTS} with DSpark"
            )


def check_load_format(load_format: Any) -> None:
    """Raise unless ``load_format`` is a vLLM load format the stock model can
    load its weights with."""
    from typing import get_args

    from vllm.model_executor.model_loader import LoadFormats

    formats = get_args(LoadFormats)
    if not isinstance(load_format, str) or load_format.lower() not in formats:
        raise ValueError(
            f'"load_format" is the stock model\'s load format, one of '
            f"{list(formats)}, not {load_format!r}"
        )


def check_vllm_config(config: MegakernelEngineConfig, vllm_config: Any) -> None:
    """Raise unless the stock model's settings, which the program reads in
    place, are the ones it runs with."""
    check_stock_moe(vllm_config)
    check_engram(vllm_config)
    if reads_checkpoint(config):
        check_checkpoint(vllm_config.model_config)


def check_stock_moe(vllm_config: Any) -> None:
    """Raise unless the stock model runs the gmm MoE path, whose expert
    arrays the program reads (``stock_weights``)."""
    from vllm_torchtpu.models.vllm.deepseek_v41.config import (
        DeepseekV41Config,
        MoEBackend,
    )

    moe = DeepseekV41Config.from_vllm_config(vllm_config).moe
    if moe != MoEBackend.GMM:
        raise NotImplementedError(
            f"the DeepSeek-V4.1 megakernel reads the gmm MoE path's expert "
            f"arrays, not {moe}'s: set additional_config "
            '{"deepseek_v41": {"moe": "gmm"}}'
        )


def check_engram(vllm_config: Any) -> None:
    """Raise unless the stock Engram tables are in host memory, where the
    program builds its own from (``host_engram``)."""
    from vllm_torchtpu.models.vllm.deepseek_v41.config import engram_cpu_offload

    if not engram_cpu_offload(vllm_config):
        raise NotImplementedError(
            "the DeepSeek-V4.1 megakernel builds its Engram tables from the "
            "stock model's host copies: set --engram-config "
            "'{\"cpu_offload\": true}'"
        )


def reads_checkpoint(config: MegakernelEngineConfig) -> bool:
    """Whether the program reads tensors from the checkpoint's files (the
    prefill program's weights; DSpark's full-DP verify ``wo_b``)."""
    return prefills(config) or config.speculative_method == "dspark"


def check_checkpoint(model_config: Any) -> None:
    """Raise unless the checkpoint's files are local: ``--model`` a local
    directory or a Hugging Face model id (not object storage, whose shards
    vLLM streams without a local copy)."""
    from vllm.transformers_utils.runai_utils import is_runai_obj_uri

    model = str(model_config.model)
    remote = getattr(model_config, "model_weights", "") or model
    if is_runai_obj_uri(remote):
        raise NotImplementedError(
            "the DeepSeek-V4.1 megakernel's prefill program and DSpark verify "
            "read the checkpoint's safetensors files: set --model to a local "
            f"directory or a Hugging Face model id, not {remote}"
        )


def checkpoint_dir(vllm_config: Any) -> str:
    """The local directory of the checkpoint's safetensors index, shards and
    ``config.json``: ``--model`` itself, or a Hugging Face model's snapshot
    as vLLM's loaders download it (``--download-dir``, ``--revision``)."""
    model_config, load_config = vllm_config.model_config, vllm_config.load_config
    check_checkpoint(model_config)
    model = str(model_config.model)
    if os.path.isdir(model):
        return model
    from transformers.utils import SAFE_WEIGHTS_INDEX_NAME
    from vllm.model_executor.model_loader.weight_utils import (
        download_safetensors_index_file_from_hf,
        download_weights_from_hf,
    )

    revision = model_config.revision
    folder = download_weights_from_hf(
        model,
        load_config.download_dir,
        ["*.safetensors"],
        revision,
        ignore_patterns=load_config.ignore_patterns,
    )
    # The index (the weights download fetches it only online) and the
    # quantization config; the helper fetches any one file.
    for name in (SAFE_WEIGHTS_INDEX_NAME, "config.json"):
        download_safetensors_index_file_from_hf(
            model, name, load_config.download_dir, revision=revision
        )
    return folder


def batch_sizes(max_num_seqs: int) -> tuple[int, ...]:
    """The compiled batch sizes: powers of two below ``max_num_seqs``, and it."""
    sizes = [1 << i for i in range(max_num_seqs.bit_length()) if 1 << i < max_num_seqs]
    return (*sizes, max_num_seqs)


class DeepseekV41Family(ProgramFamily):
    """The DeepSeek-V4.1 programs: the aggregate role beside the stock model,
    drafting with DSpark (see the module docstring for the loader options)."""

    loader_keys = frozenset({"load_format", "prefill"})
    # The kernels issue DMAs between the two TensorCores of a chip.
    libtpu_flags = ("--xla_mosaic_unsafe_allow_multicore_remote_dma=true",)

    def capabilities(self, config: MegakernelEngineConfig) -> Capabilities:
        check(config)
        return Capabilities(
            # The decode program samples temperature rows in its head with
            # upstream vLLM's seeded draws (top-k / top-p / min-p: none).
            sampling=frozenset({"temperature", "seed"}),
            speculation="dspark",
            prefills=prefills(config),
        )

    def check_vllm_config(
        self, config: MegakernelEngineConfig, vllm_config: Any
    ) -> None:
        check_vllm_config(config, vllm_config)

    def build(self, config: MegakernelEngineConfig, vllm_config: Any, rank: int) -> Any:
        check(config)
        check_vllm_config(config, vllm_config)
        from vllm_torchtpu.megakernel import bridge
        from vllm_torchtpu.megakernel.deepseek_v41.decoder import StackDecoder

        prefill = prefills(config)
        checkpoint = checkpoint_dir(vllm_config) if reads_checkpoint(config) else None
        mesh, position = bridge.kernel_mesh(AXIS, config.tensor_parallel_size)
        return StackDecoder(
            config,
            vllm_config.model_config.hf_text_config,
            rank,
            mesh=mesh,
            rank=position,
            axis=AXIS,
            batches=batch_sizes(config.max_num_seqs),
            dspark=config.speculative_method == "dspark",
            synthetic_rates=config.synthetic_acceptance_rates,
            prefill_checkpoint=checkpoint if prefill else None,
            checkpoint=checkpoint,
        )

    def share_weights(self, program: Any, model: Any) -> None:
        from vllm_torchtpu.megakernel.deepseek_v41 import stock_weights

        program.share_weights(
            stock_weights.collect(
                model, program.text_config, program.config.tensor_parallel_size
            )
        )

    def share_draft_weights(self, program: Any, draft: Any) -> None:
        program.share_draft_weights(draft)

    def release_stock(self, program: Any, models: Sequence[Any]) -> None:
        from vllm_torchtpu.megakernel.deepseek_v41 import stock_weights

        stock_weights.release(
            [stock_weights.language_model(m) for m in models], program.stock_operands()
        )
        program.released_stock()

    def kv_caches(self, layers: Mapping[str, Any]) -> Mapping[str, Any]:
        from vllm_torchtpu.megakernel.deepseek_v41 import kv_binding

        return kv_binding.bind(layers)

    def register_kv_layers(self, vllm_config: Any) -> Any:
        """The DSpark draft on the meta device, built as vLLM's drafter builds
        it, so its SWA layers declare their caches beside the target's."""
        spec = vllm_config.speculative_config
        if spec is None or spec.method != "dspark":
            return None
        import copy

        from vllm.config import set_current_vllm_config

        from vllm_torchtpu.megakernel.loader import MegakernelModelLoader

        draft_vllm_config = copy.copy(vllm_config)
        draft_model_config = copy.copy(spec.draft_model_config)
        draft_model_config.runner_type = "draft"
        draft_vllm_config.model_config = draft_model_config
        with set_current_vllm_config(draft_vllm_config):
            return MegakernelModelLoader(vllm_config.load_config).load_model(
                draft_vllm_config, draft_model_config
            )


FAMILY = DeepseekV41Family()
