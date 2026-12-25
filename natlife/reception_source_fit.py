"""Continue the original reception weights and train keyed attribution."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .affective_reception import CUES, EVENTS, NEXT, REQUESTS, Speller, vector
from .affective_reception import NAME as PARENT
from .reception_fit import (
    ROOT,
    batch_text,
    digest,
    lesson,
    normalize,
    response,
    signature,
    symbols,
    write_report,
)
from .reception_people import lines, phrases, probe, questions, unpack
from .reception_source import HEADS, LABELS, NAME, SPEAK, SourceReader, identity


def dataset(r, n, source):
    older, tests, _ = lesson(Random(source["seed"]), source["draws"])
    if signature(older) != source["inputs"]:
        raise ValueError("unverified rehearsal")
    checks = list(probe())
    avoid = {normalize(q) for bank in tests.values() for q, *_ in bank}
    avoid.update(normalize(q) for q, *_ in checks)
    rows = {}
    shadowed = set()
    for _ in range(n):
        for gen in (phrases, questions):
            for text, k, who in gen(r):
                key = normalize(text)
                if not key or key in avoid or key in shadowed or len(tuple(symbols(text))) > 94:
                    continue
                if key in rows and rows[key][1:] != (k, who):
                    shadowed.add(key)
                    del rows[key]
                else:
                    rows[key] = text, k, who
    old = {normalize(q) for q, *_ in older}
    overlap = old.intersection(normalize(q) for q, *_ in checks)
    heldout = set(r.sample(sorted(set(rows) - old), 2700))
    validation = [v for k, v in rows.items() if k in heldout]
    train = []
    for q, _, e, _ in older:
        key = normalize(q)
        if key in avoid or key in rows:
            continue
        # The previous 'pass' meant 'no response from that branch'.
        # Use only ordinary non-support text for negative rehearsal.
        if e == "pass" and any(
            t in q
            for t in (
                "建议",
                "主意",
                "意见",
                "开导",
                "办法",
                "倾诉",
                "聆听",
                "听我",
                "对策",
                "道理",
                "支招",
                "劝我",
                "听着",
                "听你",
                "想听",
                "你听",
                "意见",
                "说说话",
                "想法",
                "说教",
                "听别人",
                "问题吗",
            )
        ):
            continue
        k = {"listen": "m-", "advice": "m+"}.get(e, "o")
        train.append((q, k, "", e))
    for key, (q, k, who) in rows.items():
        if key in heldout:
            continue
        e = unpack(k)[1] if k.startswith(("m", "b")) else "pass"
        train.append((q, k, who, e))
    return train, {"generated": validation, "transfer": checks}, tests, len(overlap), len(shadowed)


def gold(row):
    q, k, who, e = row
    labels = [v.index(j) for v, j in zip(HEADS, unpack(k), strict=True)]
    a = b = 0
    if who:
        start = q.index(who)
        a = 1 + len(tuple(symbols(q[:start])))
        b = a + len(tuple(symbols(who))) - 1
    return [*labels, a, b, EVENTS.index(e), 1 if e == "listen" else 2 if e == "advice" else 0]


def voice(rows):
    x, y = zip(*rows, strict=True)
    vocab = ("", *sorted(set("".join(y))))
    width = max(map(len, y)) + 1
    values = vector(x, SPEAK)
    goal = torch.tensor([[vocab.index(c) for c in s] + [0] * (width - len(s)) for s in y])
    n = Speller(SPEAK, width, vocab)
    opt = torch.optim.AdamW(n.parameters(), lr=0.005, weight_decay=0.002)
    for step in range(1, 1101):
        z = n(values)
        loss = F.cross_entropy(z.transpose(1, 2), goal)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 30 == 0 and float(loss.detach()) < 0.001 and z.argmax(-1).eq(goal).all():
            break
    if any(n.spell(u) != s for u, s in rows):
        raise ValueError("missing account")
    return (
        n,
        (width, vocab),
        dict(
            exact=len(rows),
            steps=step,
            inputs=signature(rows),
            parameters=sum(p.numel() for p in n.parameters()),
        ),
    )


@torch.inference_mode()
def evaluate(m, rows, limit=48):
    from .reception_source import proposal

    m.eval()
    count = Counter()
    grouped = defaultdict(Counter)
    errors = []
    for start in range(0, len(rows), 96):
        part = rows[start : start + 96]
        x = batch_text([s for s, *_ in part])[0]
        z = m(x, vector([("empty",)] * len(part), (CUES,)))
        for i, (q, k, who) in enumerate(part):
            d = proposal(q, [v[i : i + 1] for v in z[:6]])
            kind, me, peer, scope = unpack(k)
            pred = (d.event, d.user, d.peer, d.act) if d else unpack("o")
            span = d.owner if d else b""
            correct = pred == unpack(k)
            good = span == identity(who)
            req = REQUESTS[int(z[-1][i].argmax())]
            route = me == req if k.startswith(("m", "b")) else True
            ok = correct and good and route
            for a in (count, grouped[k]):
                a.update(total=1, semantic=int(correct), identity=int(good), joint=int(ok))
            if not ok and len(errors) < limit:
                errors.append([q, k, pred, good, req])
    return dict(**count, groups=dict(grouped), errors=errors)


@torch.inference_mode()
def preserve(m, rows):
    m.eval()
    c = Counter()
    for i in range(0, len(rows), 96):
        part = rows[i : i + 96]
        ids = batch_text([q for q, *_ in part])[0]
        cues = vector([(k,) for _, k, *_ in part], (CUES,))
        z = m(ids, cues)
        probs = [t.softmax(-1).max(-1) for t in z[6:9]]
        for j, (q, k, e, a) in enumerate(part):
            evt = EVENTS[int(probs[0].indices[j])]
            intent = (
                NEXT[int(probs[1].indices[j])]
                if evt != "pass" and min(float(t.values[j]) for t in probs[:2]) >= 0.93
                else "pass"
            )
            req = REQUESTS[int(z[-1][j].argmax())]
            correct = req == e if e in ("listen", "advice") else intent == a
            exact = (
                correct and evt == e and int(probs[2].indices[j]) == {"listen": 1, "advice": 2}.get(e, 0)
            )
            c.update(total=1, act=int(correct), joint=int(exact))
    return dict(c)


def train(seed=801622, draws=1640, steps=2680):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    start = monotonic()
    root = ROOT / "adapters"
    path = root / (NAME + ".pt")
    dst = ROOT / "results" / ("train_" + NAME + ".json")
    if path.exists() or dst.exists():
        raise FileExistsError(path)
    cfg = json.loads((ROOT / "results" / ("train_" + PARENT + ".json")).read_text("utf8"))
    parent = root / (PARENT + ".pt")
    if digest(parent) != cfg["weights"] or any(digest(ROOT / k) != h for k, h in cfg["sources"].items()):
        raise ValueError("parent drift")
    rows, test, retained, overlap, dropped = dataset(Random(seed), draws, cfg)
    ck = torch.load(parent, weights_only=True, map_location="cpu")
    net = SourceReader.continue_from(ck).finetune()
    a = [v for k, v in net.named_parameters() if v.requires_grad and k in ck["memory"]]
    b = [v for k, v in net.named_parameters() if v.requires_grad and k not in ck["memory"]]
    x, l = batch_text([s for s, *_ in rows])
    y = torch.tensor([gold(row) for row in rows])
    groups = defaultdict(list)
    for j, (q, k, _, e) in enumerate(rows):
        groups[k if k != "o" else e].append(j)
    print(x.shape, overlap, dropped, {k: len(v) for k, v in groups.items()}, flush=True)
    batches = [
        (torch.tensor(v), 40 if k == "pass" else 7 if k in ("m+", "m-", "p+", "p-") else 4)
        for k, v in groups.items()
    ]
    opt = torch.optim.AdamW([dict(params=a, lr=0.00026), dict(params=b, lr=0.00175)], weight_decay=0.005)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000018)
    policy = torch.tensor([[NEXT.index(response(e, k)) for k in CUES] for e in EVENTS])
    req = torch.tensor([-100, REQUESTS.index("listen"), REQUESTS.index("advice")])
    log = []
    for step in range(1, steps + 1):
        batch = torch.cat([j[torch.randint(len(j), (k,))] for j, k in batches])
        cue = torch.randint(len(CUES), (len(batch),))
        v = F.one_hot(cue, len(CUES)).float()
        golds = y[batch]
        out = net(x[batch, : int(l[batch].max())], v)
        t = golds[:, 6]
        support = golds[:, 7]
        target = (*golds[:, :6].T, t, policy[t, cue], support, req[support])
        pred = (*out[:9], out[-1])
        loss = sum(
            w * F.cross_entropy(z, k)
            for z, k, w in zip(
                pred, target, (1.0, 0.85, 0.85, 0.55, 0.35, 0.35, 0.8, 0.64, 0.52, 0.12), strict=True
            )
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(a + b, 1, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if step in (1, steps) or step % 500 == 0:
            dev = evaluate(net, test["transfer"], 0)
            log.append(
                (
                    step,
                    round(float(loss.detach()), 5),
                    dev["joint"],
                    dev["total"],
                    round(monotonic() - start, 2),
                )
            )
            print(log[-1], flush=True)
            net.finetune()
    answers, dictionary, word = voice(list(lines()))
    scores = {k: evaluate(net, rs, 80 if k == "transfer" else 8) for k, rs in test.items()}
    prev = {k: preserve(net, v) for k, v in retained.items()}
    data = dict(
        ck,
        memory=net.eval().state_dict(),
        labels=LABELS,
        account=answers.state_dict(),
        account_dictionary=dictionary,
    )
    for k, w in net.named_parameters():
        if not w.requires_grad and not torch.equal(w, ck["memory"][k]):
            raise ValueError("base changed")
    with path.open("xb") as f:
        torch.save(data, f)
    src = [Path(__file__).name, "reception_source.py", "reception_people.py"]
    write_report(
        dst,
        dict(
            parent=cfg["weights"],
            weights=digest(path),
            sources={**cfg["sources"], **{k: digest(ROOT / k) for k in src}},
            seed=seed,
            steps=steps,
            draws=draws,
            trained=len(rows),
            inputs=signature(rows),
            validation={k: signature(rs) for k, rs in test.items()},
            older_overlap=overlap,
            ambiguous=dropped,
            history=log,
            additional=sum(w.numel() for w in b),
            shared=sum(w.numel() for w in a),
            voice=word,
            results=scores,
            prior_heads=prev,
            scope="Wording held out in this round. Includes product failures. Joint counts require event and both owners, current preference and exact named address. Prior head scores ignore source attribution. No independent language estimate.",
        ),
    )
    print("done", [(k, c["joint"], c["total"]) for k, c in scores.items()], prev, flush=True)


if __name__ == "__main__":
    train()
