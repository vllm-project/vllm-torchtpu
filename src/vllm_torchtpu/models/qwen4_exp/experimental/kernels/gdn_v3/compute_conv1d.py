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
# Provenance: copied from src/vllm_torchtpu/kernels/gdn/v3/compute_conv1d.py at
# 5e8bbc8ff07b16beb8b08920ebe5a5a29a294d65.
#   Owned by models/qwen4_exp from this copy on.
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

import jax
import jax.numpy as jnp

from vllm_torchtpu.models.qwen4_exp.experimental.kernels.gdn_v3 import config


def causal_conv1d(
    real_sizes: jax.Array,  # [seq]
    lhs: jax.Array,  # [seq, chunk, q, dim_size]
    conv_weight: jax.Array,  # [prev_kernel_size, 1, dim_size]
    conv_bias: jax.Array | None,  # [dim_size]
    cfg: config.GDNConfig,
) -> tuple[jax.Array, jax.Array]:
    """Perform causal Conv1D. Returns Conv1D output and convolution states.

    States are [seq, window_size, prev_kernel_size, q, dim_size]: checkpoint
    w holds the last prev_kernel_size inputs ending at token
    `chunk_size - window_size + w`, clamped to the last real token, i.e. the
    state a sequence resuming right after that token must start from.
    """

    assert lhs.ndim == 4

    out_list = []

    for c_idx in range(cfg.chunk_size):
        out = jnp.zeros((cfg.seq_tile_size, 1, cfg.dim_size), jnp.float32)

        end_idx = c_idx + cfg.prev_kernel_size
        start_idx = 1 + end_idx - cfg.kernel_size
        for k in range(cfg.kernel_size):
            lhs_curr = lhs[:, start_idx + k]
            out += lhs_curr * conv_weight[k : k + 1]

        if conv_bias is not None:
            out += conv_bias.reshape(1, 1, -1)

        out_list.append(out)

    # Last prev_kernel_size elements needs to be returned as conv_state. However,
    # real_sizes may be smaller than chunk_size. Therefore, slicing last
    # prev_kernel_size elements does not gurantee numeric correctness. Instead,
    # kernel iterate each rows and perform masking to fetch correct values.
    # NOTE: lhs[:, : prev_kernel_size] can be skipped since they were loaded from
    # previous conv states.
    real_sizes = real_sizes.reshape(-1, 1, 1, 1)
    state_list = []
    # NOTE: Even though for loop is invoked multiple times, since they are
    # static loops, compiler will perform loop fusion.
    for w_idx in range(cfg.window_size):
        last_row = 1 + cfg.chunk_size - cfg.window_size + w_idx
        # Checkpoint of sequences whose last real token is at or past this
        # window position; shorter ones are picked by the masking loop below.
        new_conv_state = lhs[:, last_row : last_row + cfg.prev_kernel_size]
        for c_idx in range(1, last_row):
            new_conv_state = jnp.where(
                c_idx == real_sizes,
                lhs[:, c_idx : c_idx + cfg.prev_kernel_size],
                new_conv_state,
            )
        state_list.append(new_conv_state)

    return jnp.stack(out_list, axis=1), jnp.stack(state_list, axis=1)


def stream_causal_conv1d_silu_to_vmem(
    real_sizes: jax.Array,  # [seq]
    prev_conv: jax.Array,  # [seq, prev_kernel_size, 1, dim_size]
    qkv_work_ref: jax.Ref,  # [seq, chunk_size, 1, dim_size]
    conv_weight: jax.Array,  # [kernel_size, 1, dim_size]
    conv_bias: jax.Array | None,  # [dim_size]
    cfg: config.GDNConfig,
) -> jax.Array:
    """Bit-identical causal Conv1D + SiLU streamed in 16-row VMEM strips.

    Eliminates the `[seq, chunk_size + prev_k, 1, dim_size]` (`10.12 MiB` at
    `c256, dim=10240`) and `[seq, chunk_size, 1, dim_size]` (`10.00 MiB`)
    whole-tile VREG tensors by processing 16 rows at a time (`< 1.8 MiB` live
    VREGs) while producing `0-ULP` identical activations in `qkv_work_ref` and
    returning `new_conv_state` (`[seq, 1, prev_kernel_size, 1, dim_size]`).
    """
    assert cfg.window_size == 1
    prev_k = cfg.prev_kernel_size
    chunk = cfg.chunk_size
    strip = 16 if (chunk >= 16 and chunk % 16 == 0) else chunk

    rs_4d = real_sizes.reshape(-1, 1, 1, 1)
    carry = prev_conv
    matched_state = jnp.zeros_like(prev_conv)
    bias_3d = conv_bias.reshape(1, 1, -1) if conv_bias is not None else None

    for r0 in range(0, chunk, strip):
        r1 = r0 + strip
        if strip == chunk:
            raw_strip = qkv_work_ref[...].astype(jnp.float32)
        else:
            raw_strip = qkv_work_ref[:, r0:r1, :, :].astype(jnp.float32)
        window = jnp.concat([carry, raw_strip], axis=1)

        out_list = []
        for local_i in range(strip):
            out = jnp.zeros((cfg.seq_tile_size, 1, cfg.dim_size), jnp.float32)
            for k in range(cfg.kernel_size):
                out += window[:, local_i + k] * conv_weight[k : k + 1]
            if bias_3d is not None:
                out += bias_3d
            out_list.append(out)

        local_start = 1 if r0 == 0 else 0
        for local_i in range(local_start, strip):
            c_idx = r0 + local_i
            matched_state = jnp.where(
                c_idx == rs_4d,
                window[:, local_i : local_i + prev_k],
                matched_state,
            )

        carry = window[:, strip : strip + prev_k]
        strip_out = jax.nn.silu(jnp.stack(out_list, axis=1))
        if strip == chunk:
            qkv_work_ref[...] = strip_out
        else:
            qkv_work_ref[:, r0:r1, :, :] = strip_out

    use_matched = (rs_4d >= 1) & (rs_4d < chunk)
    final_state = jnp.where(use_matched, matched_state, carry)
    return final_state[:, jnp.newaxis]

