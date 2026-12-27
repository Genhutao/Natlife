"""Fit a small CPU reader. Checkpoint and report names are exclusive, never overwritten."""

import argparse
import json
import re
import time
from collections import Counter
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .role_description import FORMAT, RoleDescription
from .role_description_eval import held
from .role_description_fit import normalized
from .role_entry import MAX_TURN
from .role_focus import (
    ADAPTER,
    BASE,
    INTENTS,
    SCHEMA,
    SLOTS,
    TYPES,
    AddressReader,
    RoleFocus,
)
from .role_focus_data import example
from .role_focus_eval import evaluate, holdout, regression
from .verbatim import encode


def initialize():
    data = restore(BASE)
    if data["schema"] != FORMAT:
        raise ValueError("incompatible parent")
    model = RoleFocus(data["vocabulary"], data["dictionary"], data["speech"])
    missing, extra = model.load_state_dict(data["model"], strict=False)
    if extra or any(not key.startswith("focus.") for key in missing):
        raise ValueError("incomplete role description checkpoint")
    model.focus = AddressReader(model)
    model.eval()
    return model, {key: data[key] for key in ("vocabulary", "dictionary", "speech")}


def learn(model, *, seed, steps, batch):
    rng = Random(seed)
    banned = {normalized(text) for text in [*held(), *holdout()]}
    reader = model.focus.train()
    names = ("intent.", "tags.", "persona.", "bounds.", "empty.", "recurrent.", "projection.")
    groups = [
        {"params": [p for k, p in reader.named_parameters() if k.startswith(names)], "lr": 0.005},
        {"params": [p for k, p in reader.named_parameters() if not k.startswith(names)], "lr": 0.0011},
    ]
    vocabulary = torch.tensor([x for x in model.vocabulary if 264 <= x < 21256])
    optimizer = torch.optim.AdamW(groups, weight_decay=0.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.00011)
    seen, record = set(), Counter()
    start = time.monotonic()
    for step in range(steps):
        rows = []
        while len(rows) < batch:
            row = example(rng)
            if len(row.text) > MAX_TURN or normalized(row.text) in banned:
                continue
            seen.add(normalized(row.text))
            record[row.intent] += 1
            rows.append(row)
        ids = encode([row.text for row in rows])
        valid = ids.ne(0)
        ids[(torch.rand(ids.shape) < 0.034) & valid] = 1
        kinds = torch.tensor([INTENTS.index(row.intent) for row in rows])
        tags = torch.tensor([list(row.labels) + [0] * (ids.size(1) - len(row.text)) for row in rows])
        persona = torch.tensor([TYPES.index(row.category) for row in rows])
        # Replace content characters independently of their usual embeddings.
        # This prevents frequent nouns from becoming a list of valid heads.
        perturb = (tags >= 2) | (tags.eq(1) & persona.eq(0).unsqueeze(1))
        changed = perturb & (torch.rand(ids.shape) < 0.12)
        ids[changed] = vocabulary[torch.randint(len(vocabulary), (int(changed.sum()),))]
        event, scores, letters, spans = reader(ids)
        selected = kinds.eq(INTENTS.index("stage"))
        who = reader.classify_actor(letters, tags.eq(1))
        weight = (0.35 + 0.65 * tags.ne(0)) * (valid & selected.unsqueeze(1))
        tag_loss = F.cross_entropy(scores.transpose(1, 2), tags, reduction="none")
        loss = F.cross_entropy(event, kinds)
        loss += 1.3 * (tag_loss * weight).sum() / weight.sum().clamp_min(1)
        slot_ids = torch.arange(1, 1 + len(SLOTS))
        covers = tags.unsqueeze(-1).eq(slot_ids)
        locations = torch.arange(1, ids.size(1) + 1)[None, :, None]
        last = (locations * covers).amax(1)
        first = torch.where(covers, locations, ids.size(1) + 1).amin(1) * last.ne(0)
        pointers = torch.stack((first, last), -1).flatten(1)
        address_loss = F.cross_entropy(spans, pointers, reduction="none")
        address_weight = (0.19 + 0.81 * pointers.ne(0)) * selected.unsqueeze(1)
        loss += 0.9 * (address_loss * address_weight).sum() / address_weight.sum().clamp_min(1)
        class_loss = F.cross_entropy(who, persona, reduction="none")
        loss += 0.65 * (class_loss * selected).sum() / selected.sum().clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.5, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step == 0 or (step + 1) % 250 == 0 or step == steps - 1:
            print(step + 1, round(loss.item(), 4), round(time.monotonic() - start, 2), flush=True)
    model.eval()
    return {
        "seed": seed,
        "steps": steps,
        "batch": batch,
        "unique": len(seen),
        "examples": dict(record),
        "threads": 1,
        "normalized_overlap": len(seen & banned),
        "elapsed": round(time.monotonic() - start, 2),
    }


def run(seed, steps, batch, save):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    if save:
        if not re.fullmatch(ADAPTER + r"(?:_[a-z0-9]+)*", save):
            raise ValueError(save)
        path = ROOT / "adapters" / (save + ".pt")
        report = ROOT / "results" / ("train_" + save + ".json")
        if path.exists() or report.exists():
            raise FileExistsError(save)
    model, dictionary = initialize()
    stats = learn(model, seed=seed, steps=steps, batch=batch)
    stats.update(
        parent=BASE,
        parent_sha256=digest(ROOT / "adapters" / (BASE + ".pt")),
        params=sum(p.numel() for p in model.focus.parameters()),
        code={p.name: digest(p) for p in sorted(ROOT.glob("role_focus*.py"))},
        before=evaluate(RoleDescription.load(BASE)),
        after=evaluate(model),
        legacy=regression(model),
    )
    print(stats["before"]["counts"], stats["after"]["counts"], stats["legacy"]["counts"], flush=True)
    for test in stats["after"]["rows"]:
        if not test["ok"] or (
            test["group"] in ("contrast", "paraphrase")
            and test["expected"][2]
            and test["expected"][2] != test["fields"].get("object")
        ):
            print(
                test["text"], test["observed"], test["fields"], model.inspect(test["text"]), flush=True
            )
    print("legacy errors", stats["legacy"]["errors"], flush=True)
    if save:
        with path.open("xb") as out:
            torch.save(dict(schema=SCHEMA, **dictionary, model=model.state_dict()), out)
        stats["sha256"] = digest(path)
        restored = RoleFocus.load(save)
        if evaluate(restored) != stats["after"] or regression(restored) != stats["legacy"]:
            raise RuntimeError("role focus checkpoint reload mismatch")
        with report.open("x", encoding="utf-8") as out:
            json.dump(stats, out, indent=2, ensure_ascii=False)
            out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=36)
    parser.add_argument("--seed", type=int, default=39141)
    parser.add_argument("--save", default="")
    run(**vars(parser.parse_args()))
