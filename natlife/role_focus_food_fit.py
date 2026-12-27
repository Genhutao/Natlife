"""Continue the frozen role reader with broader food concepts only."""
import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .role_description_eval import held
from .role_description_fit import normalized
from .role_entry import MAX_TURN
from .role_focus import RoleFocus
from .role_focus_eval import evaluate as role_scores
from .role_focus_eval import holdout, regression
from .role_focus_frame import DIRECTIONS, REQUESTS
from .role_focus_frame_eval import held_frames
from .role_focus_transfer import CONTROL, challenges
from .verbatim import encode
from .role_focus_food_more import held as held_food, request, scene

PARENT = "n1_role_focus_l"


def verify_parent():
    report = json.loads((ROOT / "results" / ("train_" + PARENT + ".json")).read_text("utf8"))
    path = ROOT / "adapters" / (PARENT + ".pt")
    if digest(path) != report["sha256"]:
        raise ValueError("changed role focus parent")
    return path


def score_frame(model, words):
    rows = []
    for text, word in words:
        row = model.focus_frame(text)
        rows.append(dict(text=text, word=word, frame=row.__dict__ if row else None))
    return rows


def train(tag, steps, batch, seed, rate, save):
    if not tag.isalnum() or not re.fullmatch(r"[A-Za-z0-9_]+", save) or steps < 100 or batch < 16 or batch % 4:
        raise ValueError("invalid configuration")
    path = ROOT / "adapters" / (save + ".pt")
    report = ROOT / "results" / ("train_" + save + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(save)
    parent = verify_parent()
    model = RoleFocus.load(PARENT)
    if model.frame is None:
        raise ValueError("parent has no frame heads")
    r = Random(seed)
    # Exclude every published role or frame check, plus new unseen food forms.
    texts = [*held(), *holdout(), *held_frames(), *(x[1] for x in challenges()), *(x[0] for x in CONTROL)]
    texts += [
        f"你扮演一只守着{food}的小猫。" for food in held_food()
    ] + [
        f"这一幕是抱着{food}的猫。" for food in held_food()
    ]
    banned = {normalized(t) for t in texts}
    frame_texts = ["你扮演一只守着锅贴的小猫。", "你扮演一只抱着锅贴的猫。", "这一幕你保护着一份煎饺。"]
    net = model.frame.train()
    optimum = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=.008)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimum, steps, eta_min=rate * .08)
    counts, seen, start = Counter(), set(), monotonic()
    for step in range(steps):
        rows = []
        while len(rows) < batch:
            row = scene(r) if len(rows) < batch // 2 else request(r)
            key = normalized(row.text)
            if key in banned or len(row.text) > MAX_TURN:
                continue
            counts[row.intent or row.direction] += 1
            seen.add(key)
            rows.append(row)
        ids = encode([row.text for row in rows])
        width = ids.size(1)
        ids[(torch.rand(ids.shape) < .028) & ids.ne(0)] = 1
        roles = torch.tensor([list(row.slots) + [0] * (width - len(row.slots)) for row in rows])
        phase = torch.tensor([int(row.offered) for row in rows])
        n = batch // 2
        verbs = torch.tensor([row.action for row in rows[:n]])
        dirs = torch.tensor([DIRECTIONS.index(row.direction) for row in rows[:n]])
        edible = torch.tensor([int(row.food) for row in rows[:n]])
        acts = torch.tensor([REQUESTS.index(row.intent) for row in rows[n:]])
        relation, food, predicates, scores = net(ids, roles, phase)
        loss = F.cross_entropy(relation[:n], dirs) + .75 * F.cross_entropy(predicates[:n], verbs)
        loss += 1.35 * F.cross_entropy(food[:n], edible) + 1.25 * F.cross_entropy(scores[n:], acts)
        optimum.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
        optimum.step()
        decay.step()
        if step == 0 or (step + 1) % 250 == 0 or step == steps - 1:
            print(step + 1, round(loss.item(), 4), round(monotonic() - start, 2), flush=True)
    model.eval()
    from .role_focus_frame_eval import evaluate
    frames = evaluate(model)
    role = role_scores(model)
    legacy = regression(model)
    if any(not row["ok"] for row in frames["rows"]) or not role.get("ok", 0):
        pass
    before = RoleFocus.load(PARENT)
    prior_frame = evaluate(before)
    meta = restore(PARENT)
    meta["model"] = model.state_dict()
    with path.open("xb") as out:
        torch.save(meta, out)
    restored = RoleFocus.load(save)
    if evaluate(restored) != frames or role_scores(restored) != role:
        raise RuntimeError("reload mismatch")
    result = dict(
        parent=PARENT, parent_sha256=digest(parent), seed=seed, steps=steps, batch=batch,
        rate=rate, unique=len(seen), normalized_overlap=sorted(seen & banned),
        counts=dict(counts), frame=frames, role=role, legacy=legacy, prior_frame=prior_frame,
        sha256=digest(path), code={p.name: digest(p) for p in sorted(ROOT.glob("role_focus_food*.py"))},
        food_probe=score_frame(restored, [(t, "锅贴") for t in frame_texts]),
        held_food=held_food(), history_rows=len(rows),
        scope="Synthetic role scenes with expanded food names. Existing held role and gesture rows remain banned.",
    )
    with report.open("x", encoding="utf8") as out:
        json.dump(result, out, indent=2, ensure_ascii=False); out.write("\n")
    print(frames["counts"], role.get("counts"), legacy.get("counts"), flush=True)
    for row in frames["rows"]:
        if not row["ok"]:
            print("FAIL", row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--save", default="n1_role_focus_m")
    p.add_argument("--steps", type=int, default=1400)
    p.add_argument("--batch", type=int, default=56)
    p.add_argument("--seed", type=int, default=812071)
    p.add_argument("--rate", type=float, default=.0011)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train(**vars(p.parse_args()))
