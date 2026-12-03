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
"""Shared interpret-mode helpers for experimental GDN v3 tests."""

import contextlib
import sys
from unittest import mock

from jax._src.state import indexing
from jax._src.state import types as state_types
from jax.experimental.pallas import tpu as pltpu


@contextlib.contextmanager
def granule_interpret_shim():
    """Resolve `granule_view`'s BitcastTransform/ReshapeTransform in CPU interpret mode.

    JAX 0.11.x interpret mode assumes NDIndexer-only DMA transforms; patch
    `to_range` and `store_buffer_content` for equal-width bitcast DMAs.
    """
    mosaic_interpret = sys.modules[pltpu.reset_tpu_interpret_mode_state.__module__]
    interpret_utils = mosaic_interpret.interpret_utils
    shared_memory = sys.modules[f"{mosaic_interpret.__package__}.shared_memory"]
    orig_store = shared_memory.SharedMemory.store_buffer_content

    def _resolve_to_range(transforms):
        ret, viewed = (), False
        for t in transforms:
            if isinstance(t, indexing.NDIndexer):
                idx = tuple(
                    interpret_utils._transform_slice_or_index(i) for i in t.indices
                )
                if viewed:
                    full = tuple(slice(0, d, 1) for d in t.shape[-3:])
                    assert idx[-3:] == full, f"partial-state ref: {idx}"
                    idx = idx[:-3]
                ret = interpret_utils._compose_slice_or_index(ret, idx)
            elif isinstance(
                t, (state_types.BitcastTransform, state_types.ReshapeTransform)
            ):
                if not viewed:
                    ret, viewed = ret[:-3], True
            else:
                raise NotImplementedError(f"unsupported ref transform: {t}")
        return ret

    def _store_buffer_content(buf_self, key, rnge, value, *args, **kwargs):
        buff_dtype = buf_self.mem[key].dtype
        assert value.itemsize == buff_dtype.itemsize, (value.dtype, buff_dtype)
        return orig_store(buf_self, key, rnge, value.view(buff_dtype), *args, **kwargs)

    with (
        mock.patch.object(interpret_utils, "to_range", _resolve_to_range),
        mock.patch.object(
            shared_memory.SharedMemory,
            "store_buffer_content",
            _store_buffer_content,
        ),
    ):
        yield
