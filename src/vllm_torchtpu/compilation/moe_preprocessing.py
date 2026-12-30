# SPDX-License-Identifier: Apache-2.0
"""Resolve the MoE preprocessing backend and its scheduling pass before tracing.

The split-SparseCore backend is opt-in; native plan-kernel layers on TPU7x get
the same pass's activation-first ordering (MOE_FUSED_EP_V2_EARLY_ACTIVATION_AG).
"""

import shlex
from functools import cache

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.fused_moe.v2.preprocessing import (
    PreprocessTopology,
    topology_for_coordinates,
)


def _libtpu_flags() -> dict[str, str]:
    """Startup LIBTPU_INIT_ARGS as flag -> value; a repeated flag's last value."""
    return dict(
        token.split("=", 1)
        for token in shlex.split(envs.LIBTPU_INIT_ARGS)
        if token.startswith("--") and "=" in token
    )


@cache
def ragged_gather_topology(mesh) -> PreprocessTopology | None:
    """The mesh topology fused EP MoE v2's ragged activation gather runs on,
    or None where it does not apply.

    It applies under the native backend with the scheduling pass that
    submits the gather ahead of the routing plan (prepare_moe_preprocessing),
    and with every all-gather offloaded to the SparseCore, the setting its
    row-count all-gather was validated under. Unlike the topology backend's
    gather it runs on a single SparseCore core, and it was validated without
    --xla_mosaic_unsafe_allow_multicore_remote_dma, so that flag is not
    required here.
    """
    if not (
        envs.MOE_FUSED_EP_V2_RAGGED_DISPATCH
        and envs.MOE_FUSED_EP_PREPROCESS_BACKEND == "native"
        and envs.MOE_FUSED_EP_V2_EARLY_ACTIVATION_AG
        and envs.MOE_FUSED_EP_V2_PLAN_KERNEL
    ):
        return None
    offload_min = "--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes"
    if _libtpu_flags().get(offload_min) != "0":
        return None
    return mesh_topology(mesh)


@cache
def mesh_topology(mesh) -> PreprocessTopology | None:
    """The mesh's chip and die axes as rank masks, on an eight-core TPU7x mesh
    whose ranks map affinely onto 2 x 2 x 1 chips of two dies; else None."""
    devices = list(mesh.devices.flat)
    if len(devices) != 8 or any(d.device_kind != "TPU7x" for d in devices):
        return None
    # TorchTPU bridge devices do not expose coordinates; resolve their IDs
    # against the runtime's global physical-device attributes at the adapter.
    if not hasattr(devices[0], "coords"):
        from torch_tpu._internal.distributed import tpu_distributed

        physical = {d.id: d for d in tpu_distributed.global_device_attributes()}
        devices = [physical[d.id] for d in devices]
    coordinates = tuple((*tuple(d.coords), int(d.core_on_chip)) for d in devices)
    return topology_for_coordinates(coordinates)


@cache
def prepare_moe_preprocessing(mesh) -> PreprocessTopology | None:
    """Retain native preprocessing on unsupported hardware or rank order."""
    devices = list(mesh.devices.flat)
    if envs.MOE_FUSED_EP_PREPROCESS_BACKEND == "native":
        if (
            envs.MOE_FUSED_EP_V2_EARLY_ACTIVATION_AG
            and envs.MOE_FUSED_EP_V2_PLAN_KERNEL
            and all(d.device_kind == "TPU7x" for d in devices)
        ):
            from vllm_torchtpu.compilation.moe_schedule import install_moe_schedule

            install_moe_schedule()
        return None
    topology = mesh_topology(mesh)
    if topology is None:
        return None
    flags = _libtpu_flags()
    required = {
        "--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes": "0",
        "--xla_mosaic_unsafe_allow_multicore_remote_dma": "true",
    }
    if any(flags.get(key) != value for key, value in required.items()):
        raise ValueError(
            "MOE_FUSED_EP_PREPROCESS_BACKEND=topology requires startup "
            "LIBTPU_INIT_ARGS: " + " ".join(f"{k}={v}" for k, v in required.items())
        )
    from vllm_torchtpu.compilation.moe_schedule import install_moe_schedule

    install_moe_schedule()
    return topology
