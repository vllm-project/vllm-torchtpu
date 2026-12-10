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
"""Token buckets that only ever serve pure-decode steps.

With ``TPU_DECODE_ONLY_BUCKETS=1`` the runner pads every chunk that holds a
request with more than one query token past ``max_tokens()``. A backbone
compiled for a bucket at or below it then only sees requests with one query
token each, so its attention and GDN layers leave their mixed-batch stages
(which would run with no rows) out of that program.

The bound is per process: the runner sets it once, before anything traces,
and the layers read it with the concrete token count of the bucket they are
traced for.
"""

_max_tokens: int | None = None


def configure(max_tokens: int | None) -> None:
    """Set the largest decode-only bucket (None turns the buckets off)."""
    global _max_tokens
    if max_tokens is not None and max_tokens < 1:
        raise ValueError(f"decode-only bucket bound must be >= 1, got {max_tokens}")
    _max_tokens = max_tokens


def max_tokens() -> int | None:
    return _max_tokens


def is_decode_only(num_tokens: int) -> bool:
    """Whether a forward over ``num_tokens`` (padded) tokens is pure decode."""
    return _max_tokens is not None and num_tokens <= _max_tokens


def raise_past_decode_only(
    paddings: list[int] | tuple[int, ...],
    padded_num_tokens: int,
    max_query_len: int,
) -> int:
    """The bucket a chunk runs at, once decode-only buckets are reserved.

    A chunk with a request of more than one query token that would pad into
    a decode-only bucket moves to the smallest bucket above the bound.
    """
    if max_query_len <= 1 or not is_decode_only(padded_num_tokens):
        return padded_num_tokens
    assert _max_tokens is not None
    for bucket in paddings:
        if bucket > _max_tokens:
            return int(bucket)
    raise ValueError(
        f"no token bucket above the decode-only bound {_max_tokens} "
        f"(buckets {list(paddings)}) for a chunk with prefill tokens"
    )
