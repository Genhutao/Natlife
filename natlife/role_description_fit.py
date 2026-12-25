"""One-thread local adaptation. Default is in-memory evaluation, no writes."""

import argparse
import json
import re
import time
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .role_description import ADAPTER, EVENTS, FORMAT, SPEECH, TONES, RoleDescription
from .role_description_data import counterfactual, sample, scripts
from .role_description_eval import evaluate, held
from .role_entry import LABELS, MAX_TURN, RoleEntry
from .role_goal_plan import vector
from .verbatim import encode

PARENT = "n1_role_entry_intent"


def initialize(vocab, speech):
    data = restore(PARENT)
    old = data["model"]
    model = RoleDescription(vocab, data["dictionary"], speech)
    same = {k: v for k, v in old.items() if not k.startswith(("embedding.", "classify.4."))}
    model.load_state_dict(same, strict=False)
    with torch.no_grad():
        token = restore("n1_polarity")["model"]["tok_emb.weight"]
        model.embedding.weight[2:].copy_(token[vocab] * 10)
        model.embedding.weight[: len(data["vocabulary"]) + 2].copy_(old["embedding.weight"])
        model.classify[-1].weight[: len(LABELS)].copy_(old["classify.4.weight"])
        model.classify[-1].bias[: len(LABELS)].copy_(old["classify.4.bias"])
    return model, data["dictionary"]


def normalized(s):
    return re.sub(r"[\s，。？！；、…,.!?~～]", "", s).casefold()


def run(steps, size, seed, save):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    start = time.monotonic()
    excluded = {normalized(t) for t in held()}
    rows = []

    while len(rows) < size * steps:
        group = counterfactual(r) if r.random() < 0.072 else [sample(r)]
        if 0 < len(group[0].text) <= MAX_TURN and normalized(group[0].text) not in excluded:
            rows.extend(group)
    rows = rows[: size * steps]
    old = RoleEntry.load(PARENT)
    letters = "".join(sorted(set("".join(row.text for row in rows))))
    vocab = [*old.vocabulary, *sorted(set(encode([letters])[0].tolist()).difference(old.vocabulary))]
    features, strings = zip(*scripts())
    chars = ("", *sorted(set("".join(strings))))
    width = max(map(len, strings)) + 1
    speech = (width, chars)
    inputs = vector(features, SPEECH)
    targets = torch.tensor([[chars.index(x) for x in s] + [0] * (width - len(s)) for s in strings])
    model, dictionary = initialize(vocab, speech)
    additions = ("classify.4.", "context.", "manner.", "empty.", "span.")
    groups = [
        dict(params=[p for n, p in model.named_parameters() if n.startswith(additions)], lr=0.004),
        dict(
            params=[
                p
                for n, p in model.named_parameters()
                if not n.startswith((*additions, "voice.", "lines."))
            ],
            lr=0.00085,
        ),
    ]
    opt = torch.optim.AdamW(groups, weight_decay=0.005)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00010)
    speaker = torch.optim.AdamW(model.lines.parameters(), lr=0.004)
    for step in range(steps):
        batch = rows[step * size : (step + 1) * size]
        ids = encode([v.text for v in batch])
        ids[(torch.rand(ids.shape) < 0.027) & ids.ne(0)] = 1
        features_in = torch.tensor([v.flags for v in batch], dtype=torch.float32)
        expected = torch.tensor([EVENTS.index(v.kind) for v in batch])
        copy = torch.tensor([v.positions for v in batch])
        logits, spans, manner = model.read(ids, features_in)
        weight = torch.where(copy > 0, 1.0, 0.06)
        pointers = F.cross_entropy(spans, copy, reduction="none")
        loss = F.cross_entropy(logits, expected) + 0.72 * (pointers * weight).sum() / weight.sum()
        tone = torch.tensor([TONES.index(v.tone) for v in batch])
        loss = loss + 0.22 * F.cross_entropy(manner, tone, weight=manner.new_tensor([0.1, 1, 1, 1]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        cosine.step()
        if step < 900:
            idx = torch.randint(len(inputs), (48,))
            audio = F.cross_entropy(model.lines(inputs[idx]).transpose(1, 2), targets[idx])
            speaker.zero_grad(set_to_none=True)
            audio.backward()
            speaker.step()
        if step == 0 or (step + 1) % 300 == 0 or step == steps - 1:
            print(step + 1, round(loss.item(), 4), round(time.monotonic() - start, 1), flush=True)
    model.eval()
    with torch.no_grad():
        exact = int((model.lines(inputs).argmax(-1) == targets).all(1).sum())
    results = evaluate(model, old)
    stats = dict(
        seed=seed,
        steps=steps,
        size=size,
        speech=[exact, len(strings)],
        unique=len(set(v.text for v in rows)),
        normalized_overlap=0,
        sources={n: digest(ROOT / "adapters" / (n + ".pt")) for n in (PARENT, "n1_polarity")},
        threads=1,
        **results,
    )
    stats["code"] = {
        s: digest(ROOT / s)
        for s in (
            "role_description.py",
            "role_description_fit.py",
            "role_description_data.py",
            "role_description_eval.py",
        )
    }
    print(json.dumps(stats, ensure_ascii=False), flush=True)
    if save:
        if not re.fullmatch(ADAPTER + r"(?:_[a-z0-9]+)*", save):
            raise ValueError(save)
        if exact != len(strings):
            raise ValueError("stage speech not converged")
        path = ROOT / "adapters" / (save + ".pt")
        report = ROOT / "results" / ("train_" + save + ".json")
        if path.exists() or report.exists():
            raise FileExistsError(save)
        with path.open("xb") as f:
            torch.save(
                dict(
                    schema=FORMAT,
                    vocabulary=vocab,
                    dictionary=dictionary,
                    speech=speech,
                    model=model.state_dict(),
                ),
                f,
            )
        stats["sha256"] = digest(path)
        loaded = RoleDescription.load(save)
        if evaluate(loaded, old) != results:
            raise RuntimeError("role stage readback mismatch")
        with report.open("x", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2200)
    p.add_argument("--batch", type=int, default=40)
    p.add_argument("--seed", type=int, default=920614)
    p.add_argument("--save", default="")
    a = p.parse_args()
    run(a.steps, a.batch, a.seed, a.save)
