# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Feature-major FP8 page layout descriptor for the dense MQA indexer.

For token t and feature d, byte d%4 of word [d//4,t] contains K[t,d].
Field 32 holds per-key scales (FP32 bits or UE8M0 in byte 0). Each
[33, page_size] page is rounded to whole owner rows.
"""

from dataclasses import dataclass

PAGE_RECORDS = 128
PAGE_ROWS = 33


@dataclass(frozen=True, init=False)
class PackedFP8Layout:
    """Location of this layer's pages inside one or two shared word-row owners."""

    pages: int
    page_stride: int
    page_offset: int
    page_size: int

    def __init__(
        self,
        pages: int,
        page_stride: int | None = None,
        page_offset: int = 0,
        page_size: int = PAGE_RECORDS,
    ) -> None:
        rows = (PAGE_ROWS * page_size + PAGE_RECORDS - 1) // PAGE_RECORDS
        for name, value in (
            ("pages", pages),
            ("page_stride", rows if page_stride is None else page_stride),
            ("page_offset", page_offset),
            ("page_size", page_size),
        ):
            object.__setattr__(self, name, value)

    @property
    def page_rows(self) -> int:
        return (PAGE_ROWS * self.page_size + PAGE_RECORDS - 1) // PAGE_RECORDS

    def validate(self, bank_rows: tuple[int, ...]) -> None:
        if self.page_size < 1 or self.page_size & (self.page_size - 1):
            raise ValueError("Packed FP8 page capacity must be a power of two")
        if len(bank_rows) not in (1, 2) or any(
            rows < self.page_rows for rows in bank_rows
        ):
            raise ValueError("Packed FP8 cache requires one or two nonempty banks")
        if self.pages < 1 or self.page_stride < self.page_rows or self.page_offset < 0:
            raise ValueError("Packed FP8 pages require nonoverlapping page slots")
        end = self.page_offset + (self.pages - 1) * self.page_stride + self.page_rows
        if end > sum(bank_rows) or max(bank_rows) >= 1 << 29:
            raise ValueError("Packed FP8 page addresses exceed their owners")
        if len(bank_rows) == 2:
            page = min(
                self.pages - 1,
                max(0, (bank_rows[0] - self.page_offset) // self.page_stride),
            )
            start = self.page_offset + page * self.page_stride
            if start < bank_rows[0] < start + self.page_rows:
                raise ValueError("A packed FP8 page must not cross the bank boundary")
