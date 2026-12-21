"""Infer an entry point and argument behaviour from local mentions.

A variable is identified by equality within the current question. Its
spelling is masked in the per-mention representation, which permits
transferring learned roles to names absent from the corpus. Other names
are anonymised too. No named task, operation or algorithm is dispatched.
"""

import json
import math
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from random import Random
from zlib import crc32

import torch
from torch import nn
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .induction_codec import ARGS, DIM, function, pack

BINS = 12288
VARIABLE = re.compile(r"(?<![a-zA-Z_])[a-zA-Z_][a-zA-Z_0-9]*")
NORMALIZE = str.maketrans(
    {"，": ",", "、": ",", "。": ".", "；": ";", "（": "(", "）": ")", "：": ":", "【": "[", "】": "]"}
)


def slot(feature):
    return 1 + crc32(feature.encode("utf8")) % (BINS - 1)


def view(text):
    text = text.translate(NORMALIZE)
    matches = list(VARIABLE.finditer(text))
    names = list(dict.fromkeys(m.group() for m in matches))
    # No variable-specific dictionary or identifier strings are retained by the network.
    parts = []
    anchors = defaultdict(list)
    end = at = 0
    for j, m in enumerate(matches):
        before = text[end : m.start()]
        parts.extend((before, "§"))
        at += len(before)
        anchors[m.group()].append((at, j))
        at += 1
        end = m.end()
    parts.append(text[end:])
    flat = "".join(parts)
    global_grams = [
        slot("all" + flat[i : i + n]) for n in (1, 2, 3) for i in range(len(flat) - n + 1)
    ] or [1]
    bags = [global_grams]
    meta = [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
    for name in names:
        terms = []
        places = anchors[name]
        for pos, j in places:
            left = flat[max(0, pos - 10) : pos]
            right = flat[pos + 1 : pos + 11]
            for n in (1, 2, 3, 4, 6):
                terms.extend(
                    (
                        slot("l" + left[-n:]),
                        slot("r" + right[:n]),
                        slot("lr" + left[-n:] + "§" + right[:n]),
                    )
                )
            for segment in (left, right):
                terms.extend(slot("c" + segment[k : k + 2]) for k in range(len(segment) - 1))
        (first, index), (last, final) = places[0], places[-1]
        size = max(len(flat), 1)
        count = max(1, len(matches))
        stats = [
            0.0,
            first / size,
            last / size,
            index / count,
            final / count,
            math.log1p(len(places)),
            float(name.isupper()),
            float(name[0].isupper()),
            min(len(name), 8) / 8,
            float("_" in name),
        ]
        bags.append(terms)
        meta.append(stats)
    return names, bags, meta


@dataclass
class Example:
    fields: tuple
    argc: int
    roles: list
    labels: list


def example(text, args, roles):
    fields = view(text)
    labels = [-1] + [(args.index(name) + 1 if name in args else 0) for name in fields[0]]
    return Example(fields, len(args) - 1, roles, labels)


def collate(elements):
    index, offsets, mask = pack([v[1] for v in elements])
    n = mask.size(1)
    metadata = torch.tensor([row[2] + [[0.0] * 10] * (n - len(row[2])) for row in elements])
    return index, offsets, mask, metadata


def batch(group):
    x = collate([row.fields for row in group])
    n = x[2].size(1)
    return (
        x,
        torch.tensor([r.argc for r in group]),
        torch.tensor([r.roles for r in group], dtype=torch.float),
        torch.tensor([r.labels + [-1] * (n - len(r.labels)) for r in group]),
    )


class InputRoles(nn.Module):
    def __init__(self):
        super().__init__()
        self.bags = nn.EmbeddingBag(BINS, 56, mode="sum")
        self.norm = nn.LayerNorm(56)
        self.encoder = nn.Sequential(nn.Linear(66, 112), nn.SiLU(), nn.Linear(112, 96), nn.LayerNorm(96))
        self.interaction = nn.MultiheadAttention(96, 4, batch_first=True)
        self.context = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 144), nn.SiLU(), nn.Linear(144, 96))
        self.pointer = nn.Linear(96, ARGS + 1)
        self.aggregate = nn.Sequential(nn.Linear(96 * 2 + ARGS, 128), nn.SiLU(), nn.LayerNorm(128))
        self.count = nn.Linear(128, ARGS)
        self.role = nn.Linear(128, DIM)
        nn.init.normal_(self.bags.weight, std=0.18)

    def forward(self, index, offsets, mask, meta):
        z = self.bags(index, offsets).view(*mask.shape, -1)
        x = self.encoder(torch.cat((F.dropout(self.norm(z), 0.14, self.training), meta), dim=-1))
        update = self.interaction(x, x, x, key_padding_mask=~mask, need_weights=False)[0]
        h = x + self.context(x + update)
        logits = self.pointer(h)
        m = mask[:, 1:, None]
        prob = logits[:, 1:].softmax(-1)[:, :, 1:] * m
        pooled = (prob.sum(-1, keepdim=True) * h[:, 1:]).sum(1)
        features = torch.cat((h[:, 0], pooled, prob.sum(1)), 1)
        state = self.aggregate(features)
        return self.count(state), self.role(state), logits

    def loss(self, x, count, roles, target):
        a, t, p = self(*x)
        tags = F.binary_cross_entropy_with_logits(t, roles)
        live = target.ne(-1)
        slots = F.cross_entropy(p[live], target[live]) if live.any() else p.sum() * 0.0
        return F.cross_entropy(a, count) + 0.65 * slots + 0.66 * tags

    @torch.inference_mode()
    def infer(self, questions):
        rows = [view(q) for q in questions]
        counts, roles, names = self(*collate(rows))
        return (
            counts,
            roles,
            [
                dict(zip(r[0], m[1 : 1 + len(r[0])], strict=True))
                for r, m in zip(rows, names, strict=True)
            ],
        )


def material(rows, augment):
    data = []
    for item in rows:
        args = [a.arg for a in function(item.source).args.args]
        for question in item.statements:
            data.append(example(question, args, item.roles))
            if augment:
                # Removing a type signature is a generic training corruption.
                other = re.sub(r"solve\s*[(（][a-zA-Z0-9_, ，、]*[)）]", "", question)
                if other != question:
                    data.append(example(other, args, item.roles))
    return data


@torch.inference_mode()
def score(net, rows):
    counts = defaultdict(int)
    net.eval()
    for i in range(0, len(rows), 40):
        x, argc, roles, slots = batch(rows[i : i + 40])
        a, t, p = net(*x)
        live = slots >= 0
        counts["examples"] += len(a)
        counts["arity"] += int(a.argmax(-1).eq(argc).sum())
        counts["variables"] += int(live.sum())
        counts["variable_correct"] += int((p.argmax(-1).eq(slots) & live).sum())
        counts["roles_positive"] += int(roles.sum())
        counts["roles_predicted"] += int(t.gt(0).sum())
        counts["roles_true_positive"] += int((t.gt(0) & roles.bool()).sum())
    return dict(counts)


def train(steps=2700, seed=52073):
    from .induction_train import corpus
    from .program_provenance import fingerprint

    clock = time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    rng = Random(seed)
    past, held = corpus()
    stats = dict(
        seed=seed,
        steps=steps,
        source=digest(ROOT / "induction_interface.py"),
        training=fingerprint(json.dumps([(p.source, p.statements) for p in past], ensure_ascii=False)),
    )
    train_rows = material(past, True)
    valid = material(held, False)
    net = InputRoles()
    stats.update(
        training_rows=len(train_rows), parameters=sum(p.numel() for p in net.parameters()), log=[]
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.015, foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00015)
    print("learning interfaces", len(train_rows), len(valid), flush=True)
    for i in range(1, steps + 1):
        loss = net.loss(*batch(rng.sample(train_rows, 30)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if i == 1:
            stats.update(
                connected=sum(p.numel() for p in net.parameters() if p.grad is not None),
                first_nonzero=sum(
                    int(p.grad.count_nonzero()) for p in net.parameters() if p.grad is not None
                ),
            )
            if stats["connected"] != stats["parameters"]:
                raise RuntimeError("untrained head")
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i == 1 or i % 450 == 0:
            entry = dict(step=i, elapsed=round(time.monotonic() - clock, 2), loss=round(loss.item(), 5))
            stats["log"].append(entry)
            print(entry, flush=True)
    stats["audit"] = score(net, valid)
    dest = ROOT / "adapters/induction_interface.pt"
    tmp = dest.with_suffix(".pending")
    torch.save(net.state_dict(), tmp)
    tmp.replace(dest)
    stats["sha256"] = digest(dest)
    stats["elapsed"] = round(time.monotonic() - clock, 2)
    (ROOT / "results/induction_interface.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(stats["audit"], flush=True)


if __name__ == "__main__":
    train()
