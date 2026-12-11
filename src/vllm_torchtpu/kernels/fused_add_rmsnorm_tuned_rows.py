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
"""Row counts from which ``fused_add_rmsnorm.fused_add_rms_norm`` is faster than XLA.

The kernel moves 4 blocks of data per call, and XLA's two fusions move 6.
However, for a bf16 ``[rows, hidden]`` tensor smaller than about 16 MiB, XLA's
own time per byte is 2 to 4 times lower than for a larger tensor, so XLA is
faster there. The crossover is therefore a measured value, not a derived one.

The values come from a microbenchmark on TPU v7x with a residual add and the
kernel's default block of 256 rows. Each value is the smallest row count in
the sweep (256, 512, 1024, 1280, 1536, 2048, 2304, 4096 and 16384 rows) from
which the kernel took less time than XLA. Example at hidden 6144: 1280 rows
took 27.85 us in the kernel and 19.28 us in XLA, and 1536 rows took 31.05 us
and 37.93 us, so the value is 1536. The kernel was faster at every larger row
count of the sweep.

The table has no entry for a call without a residual, because the kernel took
0.94 to 1.06 of XLA's time there at best. It has no entry below hidden 4096,
because at hidden 2048 the kernel did not gain at any row count.
"""

from typing import NamedTuple


class TunedRowsKey(NamedTuple):
    """Lookup key of ``MIN_ROWS_WITH_RESIDUAL``.

    Attributes:
        tpu_version: TPU generation number, for example 7 for TPU v7x.
        hidden: Size of the normalized (last) dimension.
        dtype: Name of the activation dtype, for example ``"bfloat16"``.
    """

    tpu_version: int
    hidden: int
    dtype: str


MIN_ROWS_WITH_RESIDUAL: dict[TunedRowsKey, int] = {
    TunedRowsKey(7, 4096, "bfloat16"): 2304,
    TunedRowsKey(7, 6144, "bfloat16"): 1536,
    TunedRowsKey(7, 7168, "bfloat16"): 1280,
}
