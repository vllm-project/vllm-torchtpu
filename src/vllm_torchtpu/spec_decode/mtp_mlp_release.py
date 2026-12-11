# SPDX-License-Identifier: Apache-2.0
"""Free the MTP layer's MLP on a worker whose drafter runs pass 1 alone.

Under TPU_PP_MTP_PREFILL_KV with TPU_PP_MTP_PASS1_ONLY, the drafter on a
pipeline's last stage runs only the KV-only pass of draft step 0
(`Eagle3Proposer._pass1_only`, spec_decode/mtp_kv_only.py). That pass stops at
the MTP layer's attention input, so the layer's MLP (its routed and shared
experts) is never called there, yet it holds HBM the KV cache could use. The
runner calls `release_pass1_only_mtp_mlp` last in load_model, after every hook
that reads the draft's MoE and before the KV cache is sized.

This module is kept apart from mtp_kv_only.py, whose contents are part of
every compiled program's cache key (compilation/tpu_compiler.py), so a fix
here does not re-key the compile archive.
"""

import collections
import gc
import itertools
import types
import weakref
from collections.abc import Iterable
from typing import Any

import torch
from torch import nn

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_device, synchronize_tensors

logger = init_logger(__name__)

# DeepSeekMTP's MoE counts (vLLM's `DeepseekV2MixtureOfExperts`), where the
# installed vLLM sets them.
_MOE_COUNTS = (
    "num_expert_groups",
    "num_logical_experts",
    "num_physical_experts",
    "num_local_physical_experts",
    "num_routed_experts",
    "num_shared_experts",
    "num_redundant_experts",
)


class _ReleasedMlp(nn.Module):
    """Stands in for the MTP layer's MLP on a worker that runs pass 1 alone
    (`release_mtp_mlp`); nothing there calls it."""

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(
            "The MTP layer's MLP was released on this pass-1-only worker, which "
            "runs only the draft's KV-only pass (TPU_PP_MTP_PASS1_ONLY=0 keeps "
            "the full layer)."
        )


def release_pass1_only_mtp_mlp(
    drafter: Any,
    vllm_config: Any,
    parallel_config: Any,
    device: torch.device | None,
    target_model: nn.Module | None = None,
) -> int | None:
    """The runner's load-time step. Frees the MTP layer's MLP when `drafter`
    runs pass 1 alone and returns how many of its tensors survived; returns
    None when it keeps the MLP.

    Keyed on the drafter's own flag, so a stage without a drafter, a drafter
    that fell back to the full layer, or TPU_PP_MTP_PASS1_ONLY=0 keeps it.
    `target_model` is this stage's target, whose layers may hold some of the
    MLP's tensors too (see `release_mtp_mlp`).
    """
    if getattr(drafter, "_pass1_only", False) is not True:
        return None
    if getattr(parallel_config, "enable_eplb", False):
        # EPLB walks the draft's MoE layers (`moe_layers`).
        logger.warning("EPLB is on: the pass-1-only MTP draft keeps its MLP in HBM.")
        return None
    mtp = drafter.draft_model
    assert mtp is not None
    return release_mtp_mlp(
        mtp,
        (
            vllm_config.compilation_config,
            drafter.draft_vllm_config.compilation_config,
        ),
        device,
        shared_with=() if target_model is None else (target_model,),
    )


def release_mtp_mlp(
    mtp: nn.Module,
    compilation_configs: Iterable[Any],
    device: torch.device | None = None,
    shared_with: Iterable[nn.Module] = (),
) -> int:
    """Free the MTP layer's MLP (its routed and shared experts) on a worker
    whose drafter runs pass 1 alone; returns how many of the MLP's tensors
    are still alive afterwards (0 when the release freed them all).

    A tensor that a module outside the MLP holds as well (the rest of the
    draft, or a module under `shared_with`) is not the MLP's own: the MoE
    kernels' arming registers process-wide buffers, such as the TP decode
    kernels' rank and expert-offset tensors, on every layer it arms, the
    target's included. Such tensors are kept, counted as shared, and left out
    of the MLP's bytes and of the survivor check.

    Swapping the MLP out is not enough to free it:
    - vLLM's DeepSeekMTP may list its MoE layers (`moe_layers`,
      `moe_mlp_layers`).
    - The fused-MoE op finds its layer by name in the compilation config's
      `static_forward_context`, which the draft's config shares with the
      target's (a shallow copy). That name is the layer's vLLM prefix, which
      skips the `mtp_block` level of the module path, so entries are matched
      by an owned module's `layer_name` or by the object itself.
    - vLLM's MoE runner holds its shared experts in a wrapper whose closure
      points back at the runner (a cycle).
    Those references are dropped too. Every parameter and buffer is then
    checked through a weak reference, and a survivor is logged with the types
    of what still refers to it. That check sees Python tensor objects only: an
    alias held elsewhere, or a holder inside torch_tpu, keeps the memory
    without a survivor. So on a TPU `device` the change in the device's free
    memory is logged too, with earlier work settled before the first reading
    and deferred work (which can hold the weights) materialized before the
    collection.
    """
    on_tpu = device is not None and device.type == "tpu"
    if on_tpu:
        # So that the delta below is the release's own.
        synchronize_tensors()
        synchronize_device()
    free_before = _free_bytes(device) if on_tpu else 0
    mlp_name, nbytes, refs, num_shared = _detach_mlp(
        mtp, compilation_configs, shared_with
    )
    if on_tpu:
        synchronize_tensors()
    gc.collect()
    survivors = _report_survivors(refs)
    measured = ""
    if on_tpu:
        synchronize_device()
        free_after = _free_bytes(device)
        measured = (
            f", device free {free_before / 2**30:.2f} -> {free_after / 2**30:.2f} "
            f"GiB, measured_free_delta={(free_after - free_before) / 2**30:+.2f} GiB"
        )
    logger.info(
        "Released the MTP layer's MLP (%s, %.2f GiB, survivors=%d, "
        "shared_kept=%d%s): this worker runs only the draft's KV-only pass.",
        mlp_name,
        nbytes / 2**30,
        survivors,
        num_shared,
        measured,
    )
    return survivors


def _mtp_block(mtp: nn.Module) -> Any:
    """The decoder layer of the draft's first (for pass 1, only) MTP layer."""
    predictor: Any = mtp.model
    layer = predictor.layers[str(predictor.mtp_start_layer_idx)]
    return layer.mtp_block


def _held_outside(roots: Iterable[nn.Module], owned: set[int]) -> set[int]:
    """The ids of the parameters and buffers that a module under `roots`, and
    not in `owned`, holds itself."""
    held: set[int] = set()
    for root in roots:
        for module in root.modules():
            if id(module) in owned:
                continue
            held.update(id(t) for t in module.parameters(recurse=False))
            held.update(id(t) for t in module.buffers(recurse=False))
    return held


def _detach_mlp(
    mtp: nn.Module,
    compilation_configs: Iterable[Any],
    shared_with: Iterable[nn.Module] = (),
) -> tuple[str, int, dict[str, weakref.ref[torch.Tensor]], int]:
    """`release_mtp_mlp`'s purge: swaps the MLP for `_ReleasedMlp` and drops
    every reference to it that the release knows of. Returns the MLP's name,
    the bytes of its own tensors' storages (an alias counted once), weak
    references to its own tensors, and how many of its tensors a module
    outside it holds too (shared, so neither freed nor checked). A function
    of its own so that none of its locals (a loop variable is enough) keeps
    the MLP alive through the collection."""
    block = _mtp_block(mtp)
    mlp = block.mlp
    mlp_name = next(name for name, module in mtp.named_modules() if module is mlp)
    modules = list(mlp.modules())
    owned = {id(module) for module in modules}
    owned_names = {
        module.layer_name
        for module in modules
        if isinstance(getattr(module, "layer_name", None), str)
    }
    named = dict(itertools.chain(mlp.named_parameters(), mlp.named_buffers()))
    outside = _held_outside((mtp, *shared_with), owned)
    shared = [name for name, t in named.items() if id(t) in outside]
    for name in shared:
        del named[name]
    storages = {
        t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
        for t in named.values()
    }
    nbytes = sum(storages.values())
    refs = {name: weakref.ref(t) for name, t in named.items()}

    for module in modules:
        # vLLM's MoE runner: its shared-experts wrapper's closure points back
        # at it.
        if getattr(module, "_shared_experts", None) is not None:
            module._shared_experts = None
    for attr in ("moe_layers", "moe_mlp_layers"):
        held = getattr(mtp, attr, None)
        if isinstance(held, list):
            held[:] = [m for m in held if id(m) not in owned]
    moe_layers = getattr(mtp, "moe_layers", None)
    if isinstance(moe_layers, list):
        # Read by EPLB only, which keeps the MLP (the release is skipped
        # under it); kept consistent with the list anyway. Without MoE layers
        # left, every count is 0. setattr: nn.Module types attribute writes
        # as modules or tensors, and this count is an int.
        setattr(mtp, "num_moe_layers", len(moe_layers))  # noqa: B010
        if not moe_layers:
            for count in _MOE_COUNTS:
                if hasattr(mtp, count):
                    setattr(mtp, count, 0)
    configs = list(compilation_configs)
    dropped: set[str] = set()
    seen: set[int] = set()
    for config in configs:
        context = config.static_forward_context
        if id(context) in seen:
            continue
        seen.add(id(context))
        names = [
            name
            for name, value in context.items()
            if id(value) in owned or name in owned_names
        ]
        for name in names:
            del context[name]
        dropped.update(names)
    for config in configs:
        all_moe = getattr(config, "static_all_moe_layers", None)
        if isinstance(all_moe, list):
            all_moe[:] = [name for name in all_moe if name not in dropped]
    block.mlp = _ReleasedMlp()
    return mlp_name, nbytes, refs, len(shared)


def _report_survivors(refs: dict[str, weakref.ref[torch.Tensor]]) -> int:
    """How many of the released tensors are still alive; warns with their
    names, their bytes (an alias counted once) and the types of what refers
    to them."""
    alive = {name: ref() for name, ref in refs.items() if ref() is not None}
    if alive:
        referrers = collections.Counter(
            type(referrer).__name__
            for t in alive.values()
            for referrer in gc.get_referrers(t)
            if referrer is not alive and not isinstance(referrer, types.FrameType)
        )
        storages = {
            t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
            for t in alive.values()
            if t is not None
        }
        logger.warning(
            "%d of the released MTP MLP's tensors are still referenced, so their "
            "memory is not freed: %s (%d bytes; referrer types: %s).",
            len(alive),
            ", ".join(sorted(alive)),
            sum(storages.values()),
            dict(referrers),
        )
    return len(alive)


def _free_bytes(device: torch.device | None) -> int:
    """The device's free memory in bytes."""
    free, _limit = torch.accelerator.get_memory_info(device)
    return int(free)
