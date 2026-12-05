# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic inputs for the DeepSeek-V4.1 megakernels: full-size dummy
weights in the kernel layouts, step and window inputs, on one host's mesh.
The benchmarks under ``scripts/dsv41f_mk_bench/micro`` time the kernels on
them; serving never imports this package."""
