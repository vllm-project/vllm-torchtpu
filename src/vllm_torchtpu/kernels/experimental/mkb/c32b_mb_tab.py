# SPDX-License-Identifier: Apache-2.0
"""The in-kernel all-reduce layout tables of a deviceless tpu7x 2x2x1 slice (c32b_mb._canonical_tab without
importing c32b_mb, which applies the served c32 env)."""
import dataclasses


@dataclasses.dataclass(frozen=True)
class _Dev:
    id: int
    coords: tuple
    core_on_chip: int


def canonical_tab(form, n):
    """The AR layout table of mb._devices' order (mesh index = 2 * chip + core, chips in sorted (x, y) order)."""
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier_ar
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh_ar
    devs = [_Dev(i, ((i // 2) // 2, (i // 2) % 2, 0), i % 2) for i in range(n)]
    return (rh_ar if form.startswith("rh_") else hier_ar).layout_table(devs)
