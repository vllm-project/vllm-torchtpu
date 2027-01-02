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
"""Custom Pallas jax_op for dense-attributed vocab-parallel embedding gathers."""

from typing import Any

_DENSE_VOCAB_EMBED_OP: Any = None


def get_cached_dense_vocab_embed_op() -> Any:
    """Return the cached ``pallas::dense_vocab_embed`` op if already initialized."""
    return _DENSE_VOCAB_EMBED_OP


def get_dense_vocab_embed_op() -> Any:
    """Return cached ``pallas::dense_vocab_embed`` op with dense compute attr.

    Stamps ``_xla_compute_type="dense"`` on ``stablehlo.gather`` to request
    TensorCore placement (for example when ``TPU_MTP_SHARDED_COLLECTIVES=1``
    uses ``reduce_results=False`` feeding a downstream reduce-scatter).
    """
    global _DENSE_VOCAB_EMBED_OP
    if _DENSE_VOCAB_EMBED_OP is not None:
        return _DENSE_VOCAB_EMBED_OP
    import jax
    import jax.numpy as jnp
    from jax.experimental import xla_metadata
    from torch.tpu import pallas

    def _dense_vocab_embed(weight: jax.Array, indices: jax.Array) -> jax.Array:
        with xla_metadata.set_xla_metadata(_xla_compute_type="dense"):
            return jnp.take(weight, indices, axis=0, mode="clip")

    op = pallas.jax_op("pallas::dense_vocab_embed", _dense_vocab_embed)

    def _fake(weight, indices):
        return weight.new_empty((*indices.shape, weight.shape[1]))

    op.register_fake(_fake)
    _DENSE_VOCAB_EMBED_OP = op
    return op
