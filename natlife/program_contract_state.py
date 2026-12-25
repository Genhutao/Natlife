"""Causal variable memory for the AST decoder.

State(t) contains only earlier choices. Each bound variable has a last-definition
key and a last-use key. A newly allocated local uses *the preceding choice's*
frame and allocation counter; entering a nested function can change both.
Training uses a prefix scan, incremental decoding carries the final keys. Neither
path needs a completed tree, declared problem family or execution trace.
"""

from __future__ import annotations

import re

import torch
from torch import nn

from .program_binder import CONTROL

KEY = 12
HIDDEN = 88
ARGUMENTS = 6
KINDS = (
    "number",
    "text",
    "sequence",
    "nested",
    "tuple",
    "dict",
    "set",
    "callable",
    "null",
)


def table(spec):
    symbols = spec["symbols"]
    keys = list(dict.fromkeys(a[1] for a in symbols if a and a[0] in ("load", "write")))
    depth = []
    formals = []
    local = torch.full((CONTROL[0] + 1, CONTROL[1] + 1), -1, dtype=torch.long)
    for j, name in enumerate(keys):
        match = re.fullmatch(r"([av])(\d+)_(\d+)", name)
        if not match:
            raise ValueError("unexpected lexical address")
        kind, frame, pos = match.groups()
        frame, pos = int(frame), int(pos)
        depth.append(frame + 1)
        formals.append(
            pos if kind == "a" and not frame and pos < ARGUMENTS else ARGUMENTS
        )
        if kind == "v" and frame < CONTROL[0] and pos < CONTROL[1]:
            local[frame + 1, pos] = j
    read, write = [], []
    visits = torch.full((len(symbols),), -1, dtype=torch.long)
    updates = visits.clone()
    for i, a in enumerate(symbols):
        if a and a[0] in ("load", "write"):
            j = keys.index(a[1])
            if a[0] == "load":
                visits[i] = j
                read.append((i, j))
            else:
                updates[i] = j
                write.append((i, j))
    return {
        "depth": torch.tensor(depth),
        "formals": torch.tensor(formals),
        "local": local,
        "visits": visits,
        "updates": updates,
        "read": torch.tensor(read, dtype=torch.long).reshape(-1, 2),
        "write": torch.tensor(write, dtype=torch.long).reshape(-1, 2),
    }


class Ledger(nn.Module):
    def __init__(self, spec):
        super().__init__()
        for k, v in table(spec).items():
            self.register_buffer(k, v, persistent=False)
        self.allocate = next(
            (i for i, a in enumerate(spec["symbols"]) if a == ("new",)), -2
        )
        self.key = nn.Linear(HIDDEN, KEY)
        self.query = nn.Linear(HIDDEN, 4 * KEY, bias=False)
        self.formal = nn.Linear(len(KINDS), KEY, bias=False)
        self.kind = nn.Linear(KEY, len(KINDS))

    def addresses(self, states, last):
        prev = states[:, :, 0].long()
        location = states[:, :, 4:6].long()
        before = torch.cat((last[:, None], location[:, :-1]), dim=1)
        allocate = self.local[before[:, :, 0], before[:, :, 1]]
        write = torch.where(prev.eq(self.allocate), allocate, self.updates[prev])
        visit = self.visits[prev]
        # On scope exit, forget the child before its slot numbers can be reused.
        clear = self.depth[None, None, :] > location[:, :, :1]
        return write, visit, clear, location[:, -1]

    @staticmethod
    def scan(keys, carry, positions, clear):
        """Gather the most recent active key without a Python loop over tokens."""
        b, t, d = keys.shape
        n = carry.size(1)
        ranks = torch.arange(n, device=keys.device)
        stamp = torch.arange(1, t + 1, device=keys.device)[None, :, None]
        events = positions[:, :, None].eq(ranks)
        # Odd timestamp is reset, even timestamp is update. Zero denotes carry-in.
        codes = (
            torch.where(clear, 2 * stamp - 1, events.long() * (2 * stamp))
            .cummax(dim=1)
            .values
        )
        pool = torch.cat((carry, keys), dim=1)
        indices = torch.where(codes.eq(0), ranks, n - 1 + codes // 2)
        gathered = pool.gather(1, indices.reshape(b, -1, 1).expand(-1, -1, d)).view(
            b, t, n, d
        )
        return gathered.masked_fill((codes % 2).bool().unsqueeze(-1), 0)

    def forward(self, h, states, types, cache=None):
        batch = h.shape[0]
        if cache is None:
            args = self.formal(types[:, :ARGUMENTS])
            definitions = torch.cat((args, args.new_zeros((batch, 1, KEY))), dim=1)[
                :, self.formals
            ]
            uses = torch.zeros_like(definitions)
            previous = states.new_zeros((batch, 2), dtype=torch.long)
        else:
            definitions, uses, previous = cache
        write, visit, clear, last = self.addresses(states, previous)
        # Top-level parameters already exist in the question representation.
        clear_defs = clear & self.formals[None, None, :].eq(ARGUMENTS)
        slots = torch.arange(len(self.depth), device=h.device)
        reset_reads = clear | (
            states[:, :, 0].eq(self.allocate).unsqueeze(-1)
            & write[:, :, None].eq(slots)
        )
        keys = self.key(h)
        defs = self.scan(keys, definitions, write, clear_defs)
        reads = self.scan(keys, uses, visit, reset_reads)
        qd, qr, wd, wr = self.query(h).chunk(4, dim=-1)

        def score(left, right, columns):
            scores = (
                (defs * left.unsqueeze(2)).sum(-1)
                + (reads * right.unsqueeze(2)).sum(-1)
            ) * KEY**-0.5
            return scores.index_select(-1, columns[:, 1])

        scores = torch.cat(
            (score(qd, qr, self.read), score(wd, wr, self.write)), dim=-1
        )
        named = torch.cat((self.read[:, 0], self.write[:, 0]))
        next_state = defs[:, -1].contiguous(), reads[:, -1].contiguous(), last
        return scores, named, self.kind(keys), next_state
