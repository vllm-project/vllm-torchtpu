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
"""SparseCore push streams (TileSpmem -> HBM) waited by their source read.

A push stream's sync flag counts the stream's reads of TileSpmem, so a wait on
it says the source buffer may be refilled, not that the words reached HBM. jax
0.11.2 lowers a push's ``wait()`` to that wait (``swait.eq`` on the flag). jax
0.12 lowers it to ``sfence.stream.hbm``, which holds the subcore until every
HBM stream write it has issued lands, and spells the source-read wait as
``src_sem`` plus ``wait_read()`` (``swait.ge`` on the flag). Every SparseCore
kernel ends with ``sfence.sel $0x180000`` (stream Spmem and HBM writes retired)
before its completion signal, so the kernel boundary retires each push under
either form.

Only a push whose destination no reader inside the same kernel reads (every
reader is a later kernel) may use these. A push read back in its own kernel
keeps ``wait()``.

Under the read form the semaphore given here is the stream's sync flag. TPU7x
stream instructions carry a 5-bit flag id and mask a larger one silently, so
the stream signals another flag and its wait never returns: the kernel's
semaphores have to keep every such flag under 32.
"""

import functools
import inspect

from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


@functools.cache
def read_form() -> bool:
    """Tells whether the installed jax waits a local push by its source read."""
    return "src_sem" in inspect.signature(pltpu.make_async_copy).parameters


class Push:
    """Copies ``src`` (TileSpmem) to ``dst`` (HBM), waited by its source read."""

    def __init__(self, src, dst, sem):
        self._read = read_form()
        if self._read:
            self._copy = pltpu.make_async_copy(src, dst, src_sem=sem)
        else:
            self._copy = pltpu.make_async_copy(src, dst, sem)

    def start(self):
        self._copy.start()

    def wait(self):
        if self._read:
            self._copy.wait_read()
        else:
            self._copy.wait()


def sync_push(src, dst) -> None:
    """Pushes ``src`` to ``dst`` and waits for its source read (``sync_copy``)."""
    if not read_form():
        pltpu.sync_copy(src, dst)
        return

    def run(sem):
        cp = Push(src, dst, sem)
        cp.start()
        cp.wait()

    pl.run_scoped(run, pltpu.SemaphoreType.DMA(()))


def pipeline_output_kwargs() -> dict[str, bool]:
    """Gives ``emit_pipeline`` keywords that wait its outputs by their source read.

    jax 0.12's ``output_wait_read_only`` adds one write fence per output at the
    pipeline's end; jax 0.11.2 has no such keyword and needs none.
    """
    if "output_wait_read_only" in inspect.signature(pltpu.emit_pipeline).parameters:
        return {"output_wait_read_only": True}
    return {}
