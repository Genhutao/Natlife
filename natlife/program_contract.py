"""A learned contract-to-actions policy on top of a frozen shape checkpoint.

The current question provides arity and a distribution over the kind of each
argument. The root action and arity head share their logits. Later choices can
attend to keys written when a register was defined or used. The branch never
changes the legal action set or repairs the decoded tree.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .order_concepts import ConceptReader
from .program_binder import CONTROL, SUMMARY, Writer
from .program_contract_state import ARGUMENTS, HIDDEN, KINDS, Ledger
from .program_shape import ShapeBinder
from .program_shape_labels import GROUPS

ARITIES = ARGUMENTS + 2
N_TYPES = len(KINDS)
CONTRACT = (ARGUMENTS + 1) * N_TYPES


def masked_cost(logits, y):
    flat = logits.reshape(-1, logits.shape[-1])
    return F.cross_entropy(
        flat, y.reshape(-1), ignore_index=-1, reduction="sum"
    ) / y.ge(0).sum().clamp_min(1)


class Controller(nn.Module):
    def __init__(self, spec):
        super().__init__()
        actions = len(spec["symbols"])
        self.reader = ConceptReader(
            len(spec["vocab"]) + 2, [range(ARITIES), range(CONTRACT)]
        )
        self.text = nn.Sequential(
            nn.Linear(SUMMARY + CONTRACT + ARITIES, 48), nn.LayerNorm(48), nn.SiLU()
        )
        self.prev = nn.Embedding(actions, 28, padding_idx=0)
        self.field = nn.Embedding(len(spec["tags"]) + 1, 16, padding_idx=0)
        self.parent = nn.Embedding(actions, 8, padding_idx=0)
        self.counts = nn.ModuleList(nn.Embedding(n + 1, 3) for n in CONTROL)
        self.gru = nn.GRU(
            48 + 28 + 16 + 16 + 3 * len(CONTROL), HIDDEN, batch_first=True
        )
        self.norm = nn.LayerNorm(HIDDEN)
        self.ledger = Ledger(spec)
        self.readout = nn.Linear(HIDDEN, actions)
        self.expected = nn.Linear(HIDDEN, N_TYPES)
        self.scale = nn.Parameter(torch.tensor(-0.4))
        self.arity_scale = nn.Parameter(torch.tensor(0.4))
        roots = [
            (j, a[1]) for j, a in enumerate(spec["symbols"]) if a and a[0] == "root"
        ]
        if not roots or max(a for _, a in roots) >= ARITIES:
            raise ValueError("unsupported arity")
        self.register_buffer(
            "roots", torch.tensor(roots, dtype=torch.long), persistent=False
        )

    def transfer(self, parent):
        for name in ("letters", "local", "phrase"):
            getattr(self.reader, name).load_state_dict(
                getattr(parent, name).state_dict()
            )
        for i in (0, 1):
            self.reader.heads[i].load_state_dict(parent.heads[i].state_dict())
        # Initialize the compatible parts of the new signature decoder from
        # the existing shape head. No predefined topic or algorithm catalogue.
        new = self.reader.heads[-1]
        old = parent.heads[-1]
        with torch.no_grad():
            new.weight[:ARITIES].copy_(old.weight[:ARITIES])
            new.bias[:ARITIES].copy_(old.bias[:ARITIES])
            for i in range(ARGUMENTS + 1):
                start = sum(map(len, GROUPS[: i + 1])) + 1 if i < ARGUMENTS else ARITIES
                end = ARITIES + i * N_TYPES
                new.weight[end : end + 4].copy_(old.weight[start : start + 4])
                new.bias[end : end + 4].copy_(old.bias[start : start + 4])

    def describe(self, chars, summary):
        arity, types = self.reader(chars)
        probabilities = types.reshape(len(chars), ARGUMENTS + 1, N_TYPES).softmax(-1)
        text = self.text(
            torch.cat(
                (summary[:, :SUMMARY], arity.softmax(-1), probabilities.flatten(1)),
                dim=1,
            )
        )
        return torch.cat((arity, types, text), dim=1)

    def forward(self, contract, states, cache=None, *, memory=True):
        arity, typed, text = contract.split((ARITIES, CONTRACT, 48), dim=1)
        types = typed.reshape(len(states), ARGUMENTS + 1, N_TYPES)
        prev, field, stmt, expr, *numbers = states.unbind(-1)
        pieces = [
            self.prev(prev),
            self.field(field),
            self.parent(stmt),
            self.parent(expr),
            text.unsqueeze(1).expand(-1, states.shape[1], -1),
        ]
        pieces.extend(layer(n) for layer, n in zip(self.counts, numbers, strict=True))
        history, slots = cache if cache is not None else (None, None)
        h, last = self.gru(torch.cat(pieces, dim=-1), history)
        h = self.norm(h)
        proposal = self.readout(h)
        scores, addresses, prior, slots = self.ledger(
            h, states, types.softmax(-1), slots
        )
        if memory:
            proposal = proposal.index_add(-1, addresses, scores)
        # The read and written signature are a single shared representation.
        # Other actions cannot be root productions under the original grammar.
        root = arity.index_select(-1, self.roots[:, 1])
        shape_logits = root.unsqueeze(1).expand(-1, states.shape[1], -1)
        proposal = proposal.index_copy(-1, self.roots[:, 0], shape_logits)
        correction = proposal * self.scale.sigmoid()
        correction = correction.index_add(
            -1, self.roots[:, 0], shape_logits * F.softplus(self.arity_scale)
        )
        return (
            correction,
            (last, slots),
            (proposal, arity, types, self.expected(h), prior),
        )


class ContractBinder(ShapeBinder):
    def __init__(self, spec, widths):
        super().__init__(spec, widths)
        self.requires_grad_(False)
        self.controller = Controller(spec)
        self.use_contract = True
        self.use_memory = True
        self.train()

    def train(self, mode=True):
        # No dropout or updates in the parent. Off is the exact parent checkpoint.
        super().train(False)
        self.controller.train(mode)
        return self

    def initialize(self, weights):
        missing, extra = self.load_state_dict(weights, strict=False)
        if (
            set(missing) != {"controller." + k for k in self.controller.state_dict()}
            or extra
        ):
            raise ValueError("incompatible shape parent")
        self.controller.transfer(self.shape.reader)

    def encode(self, inputs):
        with torch.no_grad():
            base = super().encode(inputs)
        if not self.use_contract:
            return base
        info = self.controller.describe(inputs[:, :, 0], base[0])
        return (torch.cat((base[0], info), dim=1), *base[1:])

    def decode(self, enc, states, hidden=None, **options):
        if not self.use_contract:
            logits, last = super().forward(enc, states, hidden, **options)
            return logits, last, None
        summary, contract = enc[0].split(
            (enc[0].size(1) - ARITIES - CONTRACT - 48, ARITIES + CONTRACT + 48), dim=1
        )
        parent, cache = hidden if hidden is not None else (None, None)
        with torch.no_grad():
            logits, last = super().forward(
                (summary, *enc[1:]), states, parent, **options
            )
        delta, updated, features = self.controller(
            contract, states, cache, memory=self.use_memory
        )
        return logits + delta, (last, updated), features

    def forward(self, enc, states, hidden=None, **options):
        out, last, _ = self.decode(enc, states, hidden, **options)
        return out, last

    def supervised(self, questions, states, targets, weights, contract, kinds):
        logits, _, (proposal, arity, types, expected, prior) = self.decode(
            self.encode(questions), states
        )
        arity_cost = F.cross_entropy(arity, contract[:, 0])
        signature = masked_cost(types, contract[:, 1:])
        called = masked_cost(expected, kinds)
        earlier = kinds[:, :-1].masked_fill(states[:, 1:, 0].ne(targets[:, :-1]), -1)
        remembered = masked_cost(prior[:, 1:], earlier)

        def cost(scores):
            ce = F.cross_entropy(
                scores.transpose(1, 2), targets, reduction="none", ignore_index=0
            )
            return (ce * weights).sum() / weights.sum()

        primary = cost(logits)
        independent = cost(proposal)
        loss = (
            primary
            + 0.33 * independent
            + 0.32 * signature
            + 0.22 * arity_cost
            + 0.09 * (called + remembered)
        )
        with torch.no_grad():
            correct = logits.argmax(-1).eq(targets)
            measure = torch.stack(
                (
                    targets.ne(0).sum(),
                    (correct & targets.ne(0)).sum(),
                    weights.gt(1).sum(),
                    (correct & weights.gt(1)).sum(),
                    contract[:, 1:].ge(0).sum(),
                    types.argmax(-1).eq(contract[:, 1:]).sum(),
                    correct[:, 0].sum(),
                    arity.argmax(-1).eq(contract[:, 0]).sum(),
                )
            )
        return loss, measure


class ContractWriter(Writer):
    def __init__(self, package, widths, variant="contract"):
        if variant not in ("contract", "memory_off", "contract_off"):
            raise ValueError("unknown branch")
        self.variant = variant
        self.vocab = package["vocab"]
        self.tags = package["tags"]
        self.symbols = package["symbols"]
        self.actions = {a: i for i, a in enumerate(self.symbols) if i >= 2}
        self.slots = {
            slot: frozenset(opts) for slot, opts in package["options"].items()
        }
        self.net = ContractBinder(package, widths)
        self.net.load_state_dict(package["weights"])
        self.net.use_contract = variant != "contract_off"
        self.net.use_memory = variant != "memory_off"
        self.net.eval()

    def generate(self, questions, **options):
        rows = super().generate(questions, **options)
        for row in rows:
            row["diag"]["mode"] = "program_" + self.variant
        return rows
