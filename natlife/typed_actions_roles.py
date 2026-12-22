"""Learn a mention-based formal signature and type-conditional event support."""

import argparse
import ast
import re
from random import Random

import torch

from . import program_actions_model as base
from .compositional_trajectory_run import ROOT, STORE, check
from .continual import digest
from .induction_codec import ARGS, DIM, signature
from .induction_interface import InputRoles, batch, example
from .program_actions_run import hashed, snapshot
from .typed_actions import ANY, INT, TEXT
from .typed_actions_course import development
from .typed_actions_model import ORDER, shapes

DEV_ROLES = STORE / "typed_actions_dev_roles.pt"
SEED = 13603
STEPS = 1650


def material(rows):
    data = []
    cache = {}
    for q, raw, _ in rows:
        if raw not in cache:
            args = [a.arg for a in ast.parse(raw).body[0].args.args]
            cache[raw] = (args, signature(raw)[1])
        args, flags = cache[raw]
        data.append(example(q, args, flags))
        alternate = re.sub(r"solve\s*[(（][a-zA-Z0-9_, ，、]*[)）]", "", q)
        if alternate != q:
            data.append(example(alternate, args, flags))
    return data


def learn_roles(rows, steps=STEPS):
    rng = Random(SEED)
    torch.manual_seed(SEED)
    data = material(rows)
    net = InputRoles()
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0023, weight_decay=0.012, foreach=False
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00015)
    log = []
    for i in range(1, steps + 1):
        loss = net.loss(*batch(rng.sample(data, 28)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i in (1, steps) or i % 550 == 0:
            current = {"step": i, "loss": round(float(loss.detach()), 6)}
            log.append(current)
            print(current, flush=True)
    return net.state_dict(), {
        "examples": len(data),
        "steps": steps,
        "seed": SEED,
        "log": log,
        "parameters": sum(p.numel() for p in net.parameters()),
    }


def group(shape):
    if shape == INT:
        return 1
    if shape == TEXT:
        return 2
    if shape[0] == "list":
        if shape[1][0] in ("list", "tuple"):
            return 4
        if shape[1] == TEXT:
            return 5
        return 3
    return 0


def condition(rows):
    programs, _ = base.normalize_rows(rows, validate=False)
    tokens, table, y = base.train_events(programs, ORDER)
    labels, classes, n = shapes(rows, programs)
    tags = labels.view(len(programs), ARGS + 1, -1)
    groups = torch.zeros((len(programs), ARGS + 1, 6))
    for i, label in enumerate(classes):
        groups[:, :, group(label)] += tags[:, :, i]
    arity = y[:, -ARGS - DIM : -DIM]
    profile = torch.cat((arity, groups.flatten(1)), dim=1)
    active = y.gt(0).float()
    prob = (profile.T @ active) / active.sum(0).clamp_min(1.0)
    average = (profile.T @ y) / profile.sum(0, keepdim=True).T.clamp_min(1.0)
    return {
        "fraction": prob,
        "mean": average,
        "labels": n,
        "tokens": tokens,
        "table_len": len(table),
    }


def fit(rows):
    net, stats = learn_roles(rows)
    terms = condition(rows)
    return {
        "network": net,
        "stats": stats,
        "conditions": terms,
        "fit": hashed(rows),
        "source": digest(ROOT / "typed_actions_roles.py"),
    }


@torch.inference_mode()
def infer(saved, questions):
    model = InputRoles()
    model.load_state_dict(saved["network"])
    model.eval()
    count, roles, _ = model.infer(questions)
    return count.softmax(-1), roles.sigmoid()


def adjust(model, signals, counts, roles):
    factors = model["roles"]["conditions"]
    check(
        model["tokens"] == factors["tokens"]
        and len(model["table"]) == factors["table_len"],
        "role head drift",
    )
    priors = torch.tensor(signals["joint"][-ARGS - DIM : -DIM]).clamp_min(0.0)
    count = (0.75 * counts + 0.25 * priors).argmax().item() + 1
    if signals["explicit"]:
        count = len(signals["args"])
    args = list(signals["args"][:count])
    while len(args) < count:
        args.append(ANY)
    for i in range(count):
        bits = roles[i * 12 : (i + 1) * 12]
        indexed = max(float(bits[x]) for x in (1, 3, 8, 10))
        numeric = max(float(bits[x]) for x in (2, 9))
        if indexed > 0.72 and args[i] in (ANY, INT):
            args[i] = ("list", ANY)
        if numeric > 0.82 and indexed < 0.15 and args[i] == ANY:
            args[i] = INT
    rows = [count - 1]
    for i, shape in enumerate((*args, signals["result"])):
        what = group(shape)
        if what:
            rows.append(ARGS + 6 * (i if i < count else ARGS) + what)
    freq = factors["fraction"][rows]
    match = (0.03 + 0.97 * freq[0]) * (0.12 + 0.88 * freq.mean(0)).square()
    y = torch.tensor(signals["joint"])
    initial = (y.clamp_min(0.0) + 0.23 * factors["mean"][rows].mean(0)) * match
    n = model["action_width"]
    from .typed_actions_model import sharpen

    x = torch.zeros(1, len(model["scale"]))
    x[0, :n] = initial
    x[0, n - ARGS - DIM : n - DIM] = 0
    x[0, n - ARGS - DIM + count - 1] = 1.0
    x[0, n - DIM : n] = roles
    conditioned = sharpen(x, model, iterations=4)[0, :n]
    return dict(
        signals,
        args=tuple(args),
        conditioned=conditioned.tolist(),
        role_confidence=round(float(counts[count - 1]), 5),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("dev",))
    parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _, rows, _ = snapshot()
    pilot, _ = development(rows)
    role = fit(pilot)
    torch.save(role, DEV_ROLES)
    print("saved roles", digest(DEV_ROLES), flush=True)


if __name__ == "__main__":
    main()
