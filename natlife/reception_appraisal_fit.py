"""Fit a parallel observation head using the listener's frozen token projection."""

from collections import Counter, defaultdict
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .reception_appraisal import (
    CUE,
    EVENT,
    FORMAT,
    NAME,
    REPLY,
    VOICE,
    Speller,
    Tone,
    batch_text,
    decision,
    project,
    vector,
)
from .reception_appraisal_course import CONTEXT, corpus, intent, lines, reserve
from .reception_people import probe
from .reception_source import NAME as PARENT
from .reception_source import SourceReader
from .word_sharing_fit import (
    ROOT,
    checks,
    controls,
    digest,
    normalize,
    signature,
    write_report,
)


def train_voice():
    rows = list(lines())
    x, y = zip(*rows, strict=True)
    vocab = ("", *sorted(set("".join(y))))
    width = max(map(len, y)) + 1
    features = vector(x, VOICE)
    targets = torch.tensor([[vocab.index(k) for k in s] + [0] * (width - len(s)) for s in y])
    m = Speller(VOICE, width, vocab)
    opt = torch.optim.AdamW(m.parameters(), lr=0.005, weight_decay=0.002)
    for j in range(1, 1251):
        z = m(features)
        loss = F.cross_entropy(z.transpose(1, 2), targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if j % 25 == 0 and z.argmax(-1).eq(targets).all() and float(loss.detach()) < 0.001:
            break
    assert all(m.spell(f) == s for f, s in rows)
    return (
        m,
        (width, vocab),
        dict(
            count=len(rows),
            steps=j,
            inputs=signature(rows),
            parameters=sum(p.numel() for p in m.parameters()),
        ),
    )


def data(seed, draws):
    r = Random(seed)
    tests = list(reserve())
    names = {normalize(s) for s, _ in tests}
    older = {
        normalize(t): t for t, *_ in [*controls(), *checks(), *probe()] if normalize(t) not in names
    }
    avoid = names | set(older)
    table = {}
    ambiguous = set()
    for i in range(draws):
        for t, k in corpus(r, i):
            u = normalize(t)
            if not u or u in ambiguous or u in avoid:
                continue
            if u in table and table[u][1] != k:
                ambiguous.add(u)
                table.pop(u)
            else:
                table[u] = (t, k)
    hold = set(r.sample(sorted(table), 2400))
    train = [v for n, v in table.items() if n not in hold]
    prior = [(s, "none") for s in older.values()]
    val = [v for n, v in table.items() if n in hold]
    return train, dict(generated=val, transfer=tests, controls=prior), len(ambiguous)


@torch.inference_mode()
def assess(reader, base, rows):
    reader.eval()
    full = [
        (t, k, c) for t, k in rows for c in [("none", "absent"), ("cute", "present"), ("jab", "faded")]
    ]
    ids, _ = batch_text([r[0] for r in full])
    context = vector([r[2] for r in full], CUE)
    grouped = defaultdict(Counter)
    errors = []
    for j in range(0, len(full), 160):
        sl = slice(j, j + 160)
        logits = reader(*project(base, ids[sl]), context[sl])
        for h, (t, k, c) in enumerate(full[sl]):
            ans = decision(logits, h)
            target = intent(k, c)[3]
            act = ans.act if ans else "pass"
            grouped[k].update(count=1, passed=int(act == target))
            if act != target:
                errors.append([t, c, k, act, EVENT[0][int(logits[0][h].argmax())]])
    return dict(count=len(full), passed=len(full) - len(errors), groups=grouped, errors=errors[:55])


def train(seed=196592, steps=2030, draws=1450):
    import json

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    path = ROOT / "adapters" / (NAME + ".pt")
    dst = ROOT / "results" / ("train_" + NAME + ".json")
    if path.exists() or dst.exists():
        raise FileExistsError(NAME)
    parent = ROOT / "adapters" / (PARENT + ".pt")
    cfg = json.loads((ROOT / "results" / ("train_" + PARENT + ".json")).read_text("utf8"))
    if digest(parent) != cfg["weights"] or any(digest(ROOT / n) != h for n, h in cfg["sources"].items()):
        raise ValueError("listener changed")
    base = SourceReader()
    base.load_state_dict(torch.load(parent, weights_only=True, map_location="cpu")["memory"])
    base.requires_grad_(False).eval()
    reader = Tone()
    rows, tests, bad = data(seed, draws)
    print(len(rows), bad, Counter(x[1] for x in rows), flush=True)
    labels = sorted({k for _, k in rows})
    groups = defaultdict(list)
    for j, (t, k) in enumerate(rows):
        groups[k].append(j)
    pools = [
        (torch.tensor(g), 52 if k == "none" else 12 if k in ("outside", "self") else 9)
        for k, g in groups.items()
    ]
    ids, lengths = batch_text([t for t, k in rows])
    targets = torch.tensor(
        [
            [[a.index(b) for a, b in zip((*EVENT, REPLY), intent(k, c), strict=True)] for c in CONTEXT]
            for k in labels
        ]
    )
    y = torch.tensor([labels.index(k) for t, k in rows])
    cv = vector(CONTEXT, CUE)
    opt = torch.optim.AdamW(reader.parameters(), lr=0.0019, weight_decay=0.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000058)
    progress = []
    for step in range(1, steps + 1):
        b = torch.cat([g[torch.randint(len(g), (n,))] for g, n in pools])
        v = torch.randint(len(CONTEXT), (len(b),))
        z = reader(*project(base, ids[b, : int(lengths[b].max())]), cv[v])
        loss = sum(
            w * F.cross_entropy(a, b)
            for w, a, b in zip((1, 0.45, 0.44, 0.64), z, targets[y[b], v].T, strict=True)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step % 400 == 0 or step in (1, steps):
            progress.append([step, round(float(loss.detach()), 5)])
            print(progress[-1], flush=True)
    voice, dic, say = train_voice()
    results = {k: assess(reader, base, v) for k, v in tests.items()}
    print([(k, v["passed"], v["count"]) for k, v in results.items()], flush=True)
    with path.open("xb") as f:
        torch.save(
            dict(
                format=FORMAT,
                reader=reader.state_dict(),
                voice=voice.state_dict(),
                dictionary=dic,
                parent=cfg["weights"],
            ),
            f,
        )
    sources = {
        **cfg["sources"],
        **{
            k: digest(ROOT / k)
            for k in (
                "reception_source_fit.py",
                "word_sharing_fit.py",
                "word_sharing_cases.py",
                "reception_appraisal.py",
                "reception_appraisal_course.py",
                Path(__file__).name,
            )
        },
    }
    write_report(
        dst,
        dict(
            steps=steps,
            seed=seed,
            draws=draws,
            ambiguous=bad,
            training=len(rows),
            inputs=signature(rows),
            parent=cfg["weights"],
            sources=sources,
            sha256=digest(path),
            parameters=sum(p.numel() for p in reader.parameters()),
            voice=say,
            progress=progress,
            results=results,
            scope="Frozen listener embeddings. Generated examples share families. Earlier errors recur in transfer. Three focus conditions per utterance. Controls may include overlapping speech acts.",
        ),
    )


if __name__ == "__main__":
    train()
