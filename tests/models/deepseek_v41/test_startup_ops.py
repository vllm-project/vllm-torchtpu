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
"""Model startup registers the real DeepSeek-V4.1 mHC JAX ops."""


def test_model_startup_registers_real_mhc_ops():
    import jax
    import numpy as np
    from jax.sharding import Mesh

    from vllm_torchtpu.models.deepseek_v41.adapter import mhc, shifted_mhc_op
    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        set_vllm_model_wrapper_context,
    )

    # Any one device: registration only builds the ops.
    # The ops stay registered for the session: torch's op registry is
    # process-wide, so clearing the module caches would make the next
    # initializer register the same op names twice.
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("registration",))
    with set_vllm_model_wrapper_context(mesh=mesh):
        # Real jax_op registrations, as at model startup, with no model
        # weights or TPU execution: TorchTPU's verifier checks each signature.
        mhc.initialize_delayed_mhc()
        shifted_mhc_op.initialize_shifted_mhc()
        mhc.initialize_mhc_post()
        mhc.initialize_flat_collapse()
        operations = (
            mhc._pre_op,
            mhc._pre_flat_op,
            mhc._post_pre_flat_op,
            mhc._post_op,
            mhc._flat_collapse_op,
            shifted_mhc_op.get_shifted_post_pre_rms_op(),
        )
        assert all(operation is not None for operation in operations)
        # Re-entering initialization must retain the already registered ops.
        mhc.initialize_delayed_mhc()
        shifted_mhc_op.initialize_shifted_mhc()
        mhc.initialize_flat_collapse()
        assert mhc._pre_op is operations[0]
        assert mhc._flat_collapse_op is operations[4]
        assert shifted_mhc_op.get_shifted_post_pre_rms_op() is operations[5]
