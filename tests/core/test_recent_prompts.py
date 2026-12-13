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
"""A prompt that repeats a recently hashed one gets the block hashes of a prompt
hashed from scratch, the shared blocks' hashes taken from the held prompt."""

import random
from array import array

import pytest
from vllm.lora.request import LoRARequest
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils
from vllm.v1.request import Request

from vllm_torchtpu.core import block_hash_bytes, recent_prompts
from vllm_torchtpu.core.recent_prompts import (
    KEY_TOKENS,
    RecentHashedPrompt,
    RecentHashedPrompts,
    shared_length,
)

pytestmark = pytest.mark.cpu_test

BLOCK = 16
VOCAB = 129_280
# Past the KEY_TOKENS ids prompts must share to be compared.
EDITED_BLOCK = 80


def random_ids(n, seed):
    rng = random.Random(seed)
    return [rng.randrange(VOCAB) for _ in range(n)]


def as_array(ids):
    return array("i", ids)


def held(ids):
    return RecentHashedPrompt(array("i", ids), ())


@pytest.mark.parametrize(
    "n, first_difference",
    [
        (0, 0),
        (1, 0),
        (5000, 0),
        (5000, 1023),
        (5000, 1024),
        (5000, 3071),
        (5000, 3072),
        (5000, 4999),
        (5000, 5000),
    ],
)
def test_shared_length_finds_the_first_difference(n, first_difference):
    a = random_ids(n, seed=1)
    b = list(a)
    if first_difference < n:
        b[first_difference] = (b[first_difference] + 1) % VOCAB
    assert shared_length(as_array(a), as_array(b)) == first_difference
    assert (
        shared_length(as_array(a), as_array(a[:first_difference])) == first_difference
    )


def test_the_longest_shared_prefix_wins():
    recent = RecentHashedPrompts()
    trunk = random_ids(2 * KEY_TOKENS + 500, seed=5)
    short, long = held(trunk[:1200] + [1, 2]), held(trunk[:1700] + [3])
    for prompt in (short, long, held(random_ids(3000, seed=8))):
        recent.add(prompt, replaces=None)
    assert recent.longest(array("i", trunk)) == (long, 1700)
    assert recent.longest(array("i", [7])) == (None, 0)


def test_only_prompts_sharing_the_key_are_compared():
    recent = RecentHashedPrompts()
    trunk = random_ids(3 * KEY_TOKENS, seed=11)
    near = held(trunk[: KEY_TOKENS - 1] + [1] + trunk[KEY_TOKENS:])
    recent.add(near, replaces=None)
    assert recent.longest(array("i", trunk)) == (None, 0)
    short = held(trunk[:100])
    recent.add(short, replaces=None)
    assert recent.longest(array("i", trunk[:100])) == (short, 100)


def test_a_repeated_prompt_is_replaced_and_the_budget_holds():
    recent = RecentHashedPrompts(max_tokens=5000)
    first = held(random_ids(2000, seed=9))
    recent.add(first, replaces=None)
    recent.add(held(random_ids(2100, seed=10)), replaces=first)
    assert first not in recent._prompts.values() and recent._tokens == 2100
    for seed in range(6):
        recent.add(held(random_ids(2000, seed=100 + seed)), replaces=None)
    assert recent._tokens <= 5000 and len(recent._prompts) == 2
    assert recent._tokens == sum(len(p.ids) for p in recent._prompts.values())


# Through the byte block hasher, as the engine core builds Requests.


@pytest.fixture(autouse=True)
def none_hash(monkeypatch):
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", None, raising=False)
    kv_cache_utils.init_none_hash(sha256)


def hasher():
    return block_hash_bytes.get_request_block_hasher(BLOCK, sha256)


def request(ids, block_hasher, **kwargs):
    return Request(
        "r",
        list(ids),
        SamplingParams(max_tokens=8),
        None,
        block_hasher=block_hasher,
        **kwargs,
    )


def turns(seed):
    assert EDITED_BLOCK * BLOCK > KEY_TOKENS
    turn1 = random_ids(EDITED_BLOCK * BLOCK + 20 * BLOCK + 3, seed=seed)
    # Turn 2 rewrites turn 1 from inside EDITED_BLOCK on, then appends.
    turn2 = turn1[: EDITED_BLOCK * BLOCK + 7] + random_ids(
        12 * BLOCK + 5, seed=seed + 1
    )
    turn3 = turn2 + random_ids(3 * BLOCK, seed=seed + 2)
    return turn1, turn2, turn3


def test_next_turns_get_the_hashes_of_a_scratch_request():
    held_hasher = hasher()
    for turn in turns(seed=20):
        got = request(turn, held_hasher).block_hashes
        assert got == request(turn, hasher()).block_hashes
    # And they keep chaining as outputs fill blocks.
    req = request(turns(seed=20)[2], held_hasher)
    req.append_output_token_ids(random_ids(2 * BLOCK, seed=99))
    ref = request(turns(seed=20)[2], hasher())
    ref.append_output_token_ids(random_ids(2 * BLOCK, seed=99))
    assert req.block_hashes == ref.block_hashes


def test_shared_blocks_take_the_held_hashes():
    held_hasher = hasher()
    turn1, turn2, _ = turns(seed=30)
    first = request(turn1, held_hasher).block_hashes
    second = request(turn2, held_hasher).block_hashes
    # The blocks before EDITED_BLOCK lie inside the shared ids; it does not.
    assert all(a is b for a, b in zip(second[:EDITED_BLOCK], first))
    assert second[EDITED_BLOCK] != first[EDITED_BLOCK]


def test_must_fail_control_one_block_too_many_is_caught(monkeypatch):
    """Taking the held hash of the block the edit falls in names it wrongly."""
    held_hasher = hasher()
    turn1, turn2, _ = turns(seed=40)
    request(turn1, held_hasher)
    longest = RecentHashedPrompts.longest

    def one_block_more(self, ids):
        base, shared = longest(self, ids)
        return base, shared + BLOCK

    monkeypatch.setattr(RecentHashedPrompts, "longest", one_block_more)
    assert (
        request(turn2, held_hasher).block_hashes
        != request(turn2, hasher()).block_hashes
    )


@pytest.mark.parametrize(
    "extra",
    [{"cache_salt": "s"}, {"lora_request": LoRARequest("a", 1, "/a")}],
    ids=["cache-salt", "lora"],
)
def test_requests_with_extra_keys_neither_take_nor_give_hashes(extra):
    held_hasher = hasher()
    turn1, _, turn3 = turns(seed=50)
    request(turn1, held_hasher)
    keyed = request(turn3, held_hasher, **extra).block_hashes
    assert keyed == request(turn3, hasher(), **extra).block_hashes
    plain = request(turn3, held_hasher).block_hashes
    assert plain == request(turn3, hasher()).block_hashes
    assert plain != keyed


def test_held_prompts_are_not_lists():
    """Held ids are buffers and hashes tuples, which the collector does not walk."""
    held_hasher = hasher()
    request(turns(seed=60)[0], held_hasher)
    recent = next(
        c.cell_contents
        for c in held_hasher.__closure__
        if isinstance(c.cell_contents, recent_prompts.RecentHashedPrompts)
    )
    (prompt,) = recent._prompts.values()
    assert type(prompt.ids) is array and type(prompt.hashes) is tuple
