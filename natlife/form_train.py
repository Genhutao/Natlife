"""Training targets only. The chat process uses the learned heads, never this decision generator."""

import json
import time

import torch
from torch.nn import functional as F

from .attention_plan import AFFINITIES, FocusPolicy
from .concept_train import ROOT
from .continual import digest
from .dialogue_focus_train import lesson as original
from .response_form import FORMS, HISTORY, LABELS, PERFORM, SUBJECTS, ResponseForm


def lesson(q, form, last, interest, gap, role, concept):
    if gap > 3:
        last = "pass"
    if form in ("exit", "casting", "quoted"):
        return "pass", "drop", "other"
    if concept:
        return "evidence", "replace", "other"
    if q in PERFORM:
        return q, "replace", "other"
    if q == "affection":
        target = "enact_love" if last == "enact_love" else q
        if form == "short":
            return "short_affection", "replace", "other"
        return target, "replace", "other"
    if q in ("compliment", "warmth"):
        return q, "replace", "other"
    if role and q in ("understand", "company", "interests"):
        topic = "role_fun" if q == "interests" else "role_" + q
        return topic, "replace", "other"
    if q == "listening" and role:
        return "pass", "drop", "other"
    if q in ("clarify", "rephrase", "repeat", "brief", "reason", "example", "pass"):
        if form not in ("plain", "casting", "quoted", "exit"):
            q = {
                "explain": "clarify",
                "rewrite": "rephrase",
                "challenge": "clarify",
                "short": "brief",
                "why": "reason",
                "continue": "repeat",
                "demonstrate": "example",
            }[form]
        if last != "pass" and q in ("clarify", "rephrase", "repeat", "brief", "reason", "example"):
            if q in ("clarify", "reason"):
                if last in PERFORM:
                    return (
                        ("explain_love" if last == "enact_love" else "explain_performance"),
                        "retain",
                        "other",
                    )
                if last in ("affection", "warmth"):
                    return (
                        ("explain_affection" if q == "clarify" else "because_affection"),
                        "retain",
                        "other",
                    )
                if last == "food":
                    return "explain_food", "retain", "other"
                if last in ("understand", "role_understand"):
                    return "explain_understand", "retain", "other"
            if q == "brief" and last in ("role_understand", "role_company", "enact_love"):
                return (
                    {
                        "role_company": "short_company",
                        "role_understand": "short_yes",
                        "enact_love": "short_affection",
                    }[last],
                    "retain",
                    "other",
                )
            if last == "role_fun" and q in ("example", "reason"):
                return ("example_fun" if q == "example" else "why_fun"), "retain", "other"
            if last in PERFORM or last.startswith("role_") or last in ("compliment", "warmth"):
                return last, "retain", "other"
            if q == "reason" and last not in AFFINITIES:
                return last, "retain", "other"
            if q == "clarify" and last in AFFINITIES:
                return "example_" + last.split("_")[0], "retain", "other"
            role = False
    return original(q, last, interest, gap, role, False)


def batch(n):
    q = torch.randint(len(SUBJECTS), (n,))
    form = torch.zeros(n, dtype=torch.long)
    v = n // 2
    form[:v] = torch.randint(1, len(FORMS), (v,))
    form[v : v + n // 4] = torch.randint(1, 8, (n // 4,))
    mid = n // 3
    q[v : v + mid] = torch.tensor(
        [
            SUBJECTS.index(x)
            for x in ("pass", "pass", "example", "rephrase", "brief", "repeat", "clarify", "reason")
        ]
    )[torch.randint(8, (mid,))]
    prev = torch.randint(len(HISTORY), (n,))
    prev[: n // 6] = 0
    a = torch.rand(n, 4).softmax(1)
    a = 0.35 * a + 0.65 * F.one_hot(a.argmax(-1), 4)
    gap = torch.randint(1, 9, (n,))
    gap[:v] = 1
    role = torch.rand(n) < 0.42
    active = torch.rand(n) < 0.1
    lessons = [
        lesson(SUBJECTS[k], FORMS[f], HISTORY[p], AFFINITIES[u], g, r, e)
        for k, f, p, u, g, r, e in zip(
            q.tolist(),
            form.tolist(),
            prev.tolist(),
            a.argmax(1).tolist(),
            gap.tolist(),
            role.tolist(),
            active.tolist(),
            strict=True,
        )
    ]
    x = (
        F.one_hot(q, len(SUBJECTS)).float(),
        F.one_hot(form, len(FORMS)).float(),
        F.one_hot(prev, len(HISTORY)).float(),
        a,
        gap / 8,
        role.float(),
        active.float(),
    )
    labels = tuple(torch.tensor([opts.index(r[j]) for r in lessons]) for j, opts in enumerate(LABELS))
    return x, labels


def train(steps=17500):
    seed = 735119
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    net = ResponseForm()
    net.agenda.load_state_dict(FocusPolicy.load().agenda.state_dict())
    net.agenda.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0035)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00012)
    report = dict(
        steps=steps,
        seed=seed,
        batch=288,
        source=digest(ROOT / "form_train.py"),
        agenda=digest(ROOT / "adapters/n1_focus_dialogue.pt"),
        log=[],
    )
    start = time.monotonic()
    for i in range(1, steps + 1):
        x, y = batch(288)
        out = net(*x)
        loss = sum(F.cross_entropy(a, b) for a, b in zip(out, y, strict=True))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i == 1 or i % 500 == 0 or i == steps:
            row = dict(
                step=i,
                seconds=round(time.monotonic() - start, 2),
                loss=round(loss.item(), 6),
                correct=[int((p.argmax(1) == t).sum()) for p, t in zip(out, y, strict=True)],
            )
            print(row, flush=True)
            report["log"].append(row)
    path = ROOT / "adapters/n1_purpose_form.pt"
    torch.save(dict(model=net.state_dict(), labels=(SUBJECTS, FORMS, HISTORY, LABELS)), path)
    report.update(sha256=digest(path))
    (ROOT / "results/train_n1_purpose_form.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    train()
