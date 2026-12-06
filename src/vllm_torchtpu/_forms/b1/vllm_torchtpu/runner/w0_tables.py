# SPDX-License-Identifier: Apache-2.0
"""q38 W0: the table-fill piece of the step model (design 4.1 item 2), the
non-QSA tables.

Runs on the device inside the step model, after the stock front, on the
step's own device tensors: positions and context lengths already carry the
previous step's rejections (the runner corrects them on the device), and the
GDN layers' metadata is the forward context's. Every entry past the live
count is 0, decided by the live count alone and never by table contents, so
a pad entry holding a stale id or -1 is never handed to the program.

The live count is the step's real rows over the window: an eligible step is
uniform, every live request has exactly ``window`` rows, and the padding
mask (``valid_tokens``) marks exactly those rows.

Tables (names as Compare's laid list where it has them, cmp-w0iface 2.5):

    live        int32[1]
    ctx         int32[R]      context lengths
    positions   int32[T]      row positions
    gdn_page    int32[Lg, R]  page of (GDN layer of 1-47, request)
    gdn_read    int32[Lg, R]  read offset at that page
    gdn_unf     int32[R]      read offset of each request (every layer of a
                              request holds the same one at m 1; the first
                              layer's)

Compare's fill spec adds the tiling tables (``gdn_nreq``, ``gdn_req0``,
``gdn_ntiles``) and the QSA binding the QSA tables; ``ordered`` refuses a
table nobody filled.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def live_count(valid_tokens: torch.Tensor, window: int) -> torch.Tensor:
    """int32[1]: live requests of a uniform step."""
    return (valid_tokens.to(torch.int32).sum(dtype=torch.int32) // window).reshape(1)


def fill_tables(
    *,
    gdn_state_indices: Sequence[torch.Tensor],
    read_offsets: torch.Tensor,
    context_lens: torch.Tensor,
    positions: torch.Tensor,
    valid_tokens: torch.Tensor,
    window: int,
    requests: int,
) -> dict[str, torch.Tensor]:
    """The engine-filled tables above.

    ``gdn_state_indices``: per GDN layer of the program (layers 1-47, in
    order) its ``mamba_state_indices`` [>= requests]; ``read_offsets``: the
    runner's slot-indexed ``mamba_slot_read_offsets``. A layer's read offset
    of request ``s`` is ``read_offsets[page]`` at its page, as the stock GDN
    kernel reads it."""
    live = live_count(valid_tokens, window)
    req = torch.arange(requests, dtype=torch.int32, device=live.device)
    keep = req < live
    pages = torch.stack([s[:requests].to(torch.int32) for s in gdn_state_indices])
    pages = torch.where(keep[None, :], pages, 0)
    read = read_offsets.to(torch.int32)[pages.reshape(-1).long()].reshape(pages.shape)
    read = torch.where(keep[None, :], read, 0)
    ctx = torch.where(keep, context_lens[:requests].to(torch.int32), 0)
    return {
        "live": live,
        "ctx": ctx,
        "positions": positions.to(torch.int32),
        "gdn_page": pages,
        "gdn_read": read,
        "gdn_unf": read[0],
    }


# Planted binding faults of the shadow steps (Ruling 125 L578): the plant
# operand is int32[4] = [kind, request, layer, other request].
PLANT_NONE = 0
PLANT_OPERAND = 1  # in.streams: the request's first row negated
PLANT_TABLE = 2  # the request's read offset one off (gdn_unf and gdn_read)
PLANT_ADDRESS = 3  # gdn_page[layer, request] = gdn_page[layer, other]


def entry_rows(
    x: torch.Tensor, live: torch.Tensor, window: int, plant: torch.Tensor
) -> torch.Tensor:
    """``in.streams``: rows past the live count zeroed (Compare's entry copies
    rows as they are); under the operand plant the planted request's first
    row negated."""
    rows = torch.arange(x.shape[0], dtype=torch.int32, device=x.device)[:, None]
    x = torch.where(rows < live * window, x, torch.zeros_like(x))
    hit = (plant[0] == PLANT_OPERAND) & (rows == plant[1] * window)
    return torch.where(hit, -x, x)


def plant_tables(
    tables: dict[str, torch.Tensor], plant: torch.Tensor, window: int
) -> dict[str, torch.Tensor]:
    """The tables with the table or address plant applied (unchanged for any
    other kind): small elementwise selects, the same graph for every kind."""
    page, read = tables["gdn_page"], tables["gdn_read"]
    lg, reqs = page.shape
    layer = torch.arange(lg, dtype=torch.int32, device=page.device)[:, None]
    req = torch.arange(reqs, dtype=torch.int32, device=page.device)[None, :]
    at_req = req == plant[1]
    off = torch.where((plant[0] == PLANT_TABLE) & at_req, (read + 1) % window, read)
    other = page[:, plant[3].long().clamp(0, reqs - 1)][:, None]
    hit = (plant[0] == PLANT_ADDRESS) & at_req & (layer == plant[2])
    out = dict(tables)
    out["gdn_read"] = off
    out["gdn_unf"] = off[0]
    out["gdn_page"] = torch.where(hit, other, page)
    return out


def ordered(
    tables: dict[str, torch.Tensor], names: Sequence[str]
) -> list[torch.Tensor]:
    """The tables in the program's call order; a name the fill does not
    produce (a tiling or QSA table before Compare's fill spec and the QSA
    binding) raises."""
    missing = [n for n in names if n not in tables]
    if missing:
        raise KeyError(f"W0 tables not filled: {missing}")
    return [tables[n] for n in names]
