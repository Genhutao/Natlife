"""Fit reception on the original affect representation. Freeze the dated slots."""

from collections import Counter
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .affective_reception import (
    BASE,
    CUES,
    EVENTS,
    FORMAT,
    NAME,
    NEXT,
    REPLY,
    REQUESTS,
    Reception,
    Speller,
    vector,
)
from .concept_train import ROOT
from .continual import digest
from .native_trace_fit import write_report
from .reception_course import draw, expressions, held, response
from .timeline import batch_text, symbols
from .word_adjustment_fit import cases, normalize, signature
from .word_adjustment_roles import outside


def lesson(r, n):
    fresh = list(held())
    checks = [
        (q, p, "pass", "pass")
        for q, _, k, *_ in list(cases()) + list(outside())
        if k != "other"
        for p in ("speed", "detail")
    ]
    skip = {normalize(s) for s, *_ in fresh + checks}
    banned = set()
    seen = {}
    for i in range(n):
        for q, e in draw(r, i):
            h = normalize(q)
            if not h or h in skip or h in banned or len(q) > 94:
                continue
            if h in seen and seen[h][1] != e:
                banned.add(h)
                del seen[h]
                continue
            seen[h] = q, e
    heldout = set(r.sample(sorted(seen), 3800))
    train = []
    test = []
    for h, (q, e) in seen.items():
        if len(tuple(symbols(q))) > 94:
            continue
        c = r.choice(CUES)
        if h in heldout:
            test.append((q, c, e, response(e, c)))
        else:
            train.append((q, c, e, response(e, c)))
    return train, dict(generated=test, transfer=fresh, controls=checks), len(banned)


def goals(rows):
    return torch.tensor(
        [
            [
                EVENTS.index(event),
                NEXT.index(act),
                1 if event == "listen" else 2 if event == "advice" else 0,
            ]
            for _, _, event, act in rows
        ]
    )


@torch.inference_mode()
def evaluate(net, rows, save=18):
    net.eval()
    sample = []
    by = {}
    count = Counter()
    for i in range(0, len(rows), 128):
        part = rows[i : i + 128]
        x = batch_text([s for s, *_ in part])[0]
        cues = vector([(c,) for _, c, *_ in part], (CUES,))
        event, action, support, _, _, request = net(x, cues)
        y = goals(part)
        pred = [v.softmax(-1).max(-1) for v in (event, action, support)]
        confident = torch.minimum(pred[0].values, pred[1].values) >= 0.93
        answered = confident & pred[0].indices.ne(0)
        act = pred[1].indices * answered.long()
        for j, (q, c, e, a) in enumerate(part):
            req = REQUESTS[int(request[j].argmax())]
            key = NEXT[int(act[j])]
            typed = EVENTS[int(pred[0].indices[j])]
            accepted = req == e if e in ("listen", "advice") else key == a
            k = by.setdefault(e, Counter())
            stable = int(pred[2].indices[j]) == int(y[j, 2])
            passed = accepted and typed == e and stable
            for counter in (k, count):
                counter.update(
                    total=1,
                    event=int(typed == e),
                    act=int(accepted),
                    support=int(stable),
                    joint=int(passed),
                )
            if not passed and len(sample) < save:
                sample.append(
                    [
                        q,
                        c,
                        e,
                        a,
                        typed,
                        key,
                        req,
                        round(float(min(pred[0].values[j], pred[1].values[j])), 4),
                    ]
                )
    return dict(**count, by=by, examples=sample)


def fit_voice(rows):
    keys, answers = zip(*rows, strict=True)
    dic = ("", *sorted(set("".join(answers))))
    size = max(map(len, answers)) + 1
    x = vector(keys, REPLY)
    y = torch.tensor([[dic.index(w) for w in s] + [0] * (size - len(s)) for s in answers])
    voice = Speller(REPLY, size, dic)
    opt = torch.optim.AdamW(voice.parameters(), lr=0.005, weight_decay=0.002)
    for step in range(1, 1001):
        z = voice(x)
        loss = F.cross_entropy(z.transpose(1, 2), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 40 == 0 and float(loss.detach()) < 0.001 and z.argmax(-1).eq(y).all():
            break
    if any(voice.spell(k) != s for k, s in rows):
        raise ValueError("incomplete voice")
    return (
        voice,
        (size, dic),
        dict(
            exact=len(rows),
            steps=step,
            inputs=signature(rows),
            parameters=sum(p.numel() for p in voice.parameters()),
        ),
    )


def train(seed=414873, draws=1550, steps=2360):
    start = monotonic()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    path = ROOT / "adapters" / (NAME + ".pt")
    dest = ROOT / "results" / ("train_" + NAME + ".json")
    if path.exists() or dest.exists():
        raise FileExistsError(path)
    base = ROOT / "adapters" / (BASE + ".pt")
    parent = digest(base)
    rows, evals, removed = lesson(r, draws)
    fingerprint = signature(rows)
    m = Reception.warm()
    params = [p for p in m.parameters() if p.requires_grad]
    total = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=0.0016, weight_decay=0.005)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000055)
    x, n = batch_text([s for s, *_ in rows])
    y = goals(rows)
    policy = torch.tensor([[NEXT.index(response(e, c)) for c in CUES] for e in EVENTS])
    targets = torch.tensor([REQUESTS.index(k) if k in ("listen", "advice") else -100 for k in EVENTS])
    groups = [
        ((y[:, 0] == i).nonzero().flatten(), 50 if i == 0 else 12 if e in ("advice", "listen") else 7)
        for i, e in enumerate(EVENTS)
    ]
    counts = {e: len(g[0]) for e, g in zip(EVENTS, groups, strict=True)}
    print("train", counts, removed, total, flush=True)
    history = []
    m.finetune()
    for step in range(1, steps + 1):
        batch = torch.cat([j[torch.randint(len(j), (k,))] for j, k in groups])
        width = int(n[batch].max())
        cue = torch.randint(len(CUES), (len(batch),))
        v = F.one_hot(cue, len(CUES)).float()
        u = x[batch, :width]
        event, act, support, *_, req = m(u, v)
        event_target = y[batch, 0]
        truth = policy[event_target, cue]
        # Distinguish what the phrase means even when the cue is missing.
        loss = (
            F.cross_entropy(event, event_target)
            + 0.85 * F.cross_entropy(act, truth)
            + 0.55 * F.cross_entropy(support, y[batch, 2])
            + 0.16 * F.cross_entropy(req, targets[event_target])
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if step in (1, steps) or step % 400 == 0:
            ev = evaluate(m, evals["transfer"], 0)
            history.append(
                [step, round(float(loss.detach()), 6), ev["joint"], round(monotonic() - start, 2)]
            )
            print(history[-1], flush=True)
            m.finetune()
    voice, dictionary, v = fit_voice(list(expressions()))
    results = {k: evaluate(m, rs, 90 if k == "transfer" else 12) for k, rs in evals.items()}
    if digest(base) != parent:
        raise ValueError("base changed")
    original = torch.load(base, map_location="cpu", weights_only=True)["model"]
    now = m.state_dict()
    if any(not torch.equal(z, now[k]) for k, z in original.items()):
        raise ValueError("frozen state changed")
    with path.open("xb") as f:
        torch.save(
            dict(
                schema=FORMAT, base=BASE, memory=now, speaker=voice.state_dict(), dictionary=dictionary
            ),
            f,
        )
    paths = [
        "affective_reception.py",
        Path(__file__).name,
        "reception_course.py",
        "affective_memory.py",
        "affective_data.py",
        "affective_extend.py",
        "joint_turn_data.py",
        "timeline.py",
        "word_adjustment_course.py",
        "word_adjustment_context.py",
        "word_adjustment_fit.py",
        "word_adjustment_roles.py",
        "role_goal_plan.py",
    ]
    report = dict(
        seed=seed,
        draws=draws,
        steps=steps,
        history=history,
        trainable=total,
        frozen=sum(a.numel() for a in original.values()),
        parent=parent,
        base=BASE,
        weights=digest(path),
        sources={k: digest(ROOT / k) for k in paths},
        used=len(rows),
        distribution=counts,
        removed=removed,
        inputs=fingerprint,
        validation={k: signature(v) for k, v in evals.items()},
        voice=v,
        results=results,
        scope="One phrase paired with seven cues. Wording withheld by normalization, control prompts and generated neighbors may have influenced setup. Count a listening or advice request by its memory input, not by a predicted utterance. No measurement of subjective feelings.",
    )
    write_report(dest, report)
    for k, event in results.items():
        print(k, event["joint"], event["act"], event["total"], flush=True)


if __name__ == "__main__":
    train()
