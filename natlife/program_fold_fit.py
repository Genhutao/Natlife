"""Fit a local constraint reader and a cross-domain, role-preserving edit."""

import ast
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from time import monotonic

import torch
import torch.nn.functional as F

from .continual import digest
from .program_fold import SLOTS, Composer, Edit, candidates, normalized
from .program_fold_course import SEED, WIDTHS, language, streams
from .program_general_fit import save_new, setup
from .program_semantic import Reader, encode, ngrams
from .program_semantic_fit import RESULTS, ROOT, STORE, check, peak, stamped
from .program_shift_course import records
from .program_shift_fit import MODEL as PRIOR
from .program_shift_fit import REPORT as PARENT
from .program_shift_fit import sources as previous

MODEL = STORE / "program_fold.pt"
FIT = RESULTS / "program_fold_training.json"


def sources():
    return {
        **previous(),
        **{
            n: digest(ROOT / n)
            for n in ("program_fold.py", "program_fold_course.py", Path(__file__).name)
        },
    }


def base():
    import json

    info = json.loads(PARENT.read_text(encoding="utf8"))
    check(
        info["weights"] == digest(PRIOR)
        and info["source"] == previous()
        and info["program_sha256"] == stamped(list(records())),
        "parent drift",
    )
    return torch.load(PRIOR, map_location="cpu", weights_only=True)


def extraction(data):
    examples = defaultdict(dict)
    for i, j, source in data:
        check(j not in examples[i], "duplicate stream")
        examples[i][j] = ast.parse(source)
    for pairs in examples.values():
        check(set(pairs) == set(range(WIDTHS[-1])), "stream labels")
        bodies = [
            {n.lineno: n for n in ast.walk(pairs[k]) if isinstance(n, ast.Assign)}
            for k in range(WIDTHS[-1])
        ]
        check(all(x.keys() == bodies[0].keys() for x in bodies), "inconsistent alignment")
        changed = [i for i in bodies[0] if len({ast.dump(x[i]) for x in bodies}) > 1]
        check(len(changed) == 1, "single operation required")
        index = changed[0]
        reference = bodies[0][index].value
        names = dict(zip((reference.left.id, reference.right.id), SLOTS, strict=True))
        options = list(candidates(pairs[0]))
        score = [n.lineno == index for n, _ in options]
        check(sum(score) == 1 and len(score) > 1, "ambiguous site")
        x = [row for _, row in options]
        for i, tree in enumerate(bodies):
            yield x, score.index(True), i, normalized(tree[index].value, names) + ["<end>"]


def edits(data):
    rows = list(extraction(data))
    vocab = sorted(set(token for *_, seq in rows for token in seq))
    width = max(len(seq) for *_, seq in rows)
    inputs = [torch.tensor(row[0]) for row in rows]
    sites = torch.tensor([v for _, v, *_ in rows])
    x = torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True)
    present = torch.arange(x.shape[1])[None] < torch.tensor([len(v) for v in inputs])[:, None]
    styles = torch.tensor([k for _, _, k, _ in rows])
    targets = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor([vocab.index(t) for t in seq]) for *_, seq in rows],
        batch_first=True,
        padding_value=-100,
    )
    dims = (x.shape[-1], WIDTHS[-1], width, len(vocab))
    m = Edit(*dims)
    opt = torch.optim.AdamW(m.parameters(), lr=0.21)
    for _ in range(90):
        a, b = m(x.flatten(0, 1), styles)
        loc = a.view(present.shape).masked_fill(~present, -1e6)
        loss = F.cross_entropy(loc, sites) + F.cross_entropy(b.transpose(1, 2), targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    correct = loc.argmax(-1).eq(sites)
    written = (b.argmax(-1).eq(targets) | targets.eq(-100)).all(1)
    check(correct.all() and written.all(), "edit lessons")
    return dict(edits=m.state_dict(), lexicon=vocab, dims=dims), dict(
        parameters=sum(x.numel() for x in m.parameters()),
        samples=len(rows),
        selected=int(correct.sum()),
        emitted=int(written.sum()),
        loss=float(loss.detach()),
    )


def attention(rows, epochs=9):
    counts = Counter(w for q, _ in rows for w in ngrams(q))
    terms = {w: i + 1 for i, w in enumerate(sorted(k for k in counts if counts[k] >= 3))}
    x = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(encode(q, terms)) for q, _ in rows], batch_first=True
    )
    y = torch.tensor([v for _, v in rows])
    sizes = tuple(x + 1 for x in WIDTHS)
    net = Reader(len(terms) + 1, sizes)
    opt = torch.optim.AdamW(net.parameters(), lr=0.025, weight_decay=0.04)
    r = Random(SEED)
    ids = list(range(len(x)))
    history = []
    for epoch in range(epochs):
        r.shuffle(ids)
        good = 0
        for i in range(0, len(ids), 256):
            batch = ids[i : i + 256]
            words = x[batch]
            words.masked_fill_(torch.rand(words.shape) < 0.25, 0)
            outputs = net(words)
            labels = y[batch].T
            loss = 0
            for z, t, w in zip(outputs, labels, WIDTHS, strict=True):
                relevance = torch.where(t == w, 0.24, 1.0)
                loss = loss + (F.cross_entropy(z, t, reduction="none") * relevance).mean()
                good += int(z.argmax(-1).eq(t).sum())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        history.append(round(good / y.numel(), 6))
        print("epoch", epoch + 1, history[-1], flush=True)
    return dict(terms=terms, widths=sizes, reader=net.state_dict()), dict(
        examples=len(x),
        terms=len(terms),
        parameters=net.pool.weight.numel(),
        masked_with_null=history,
    )


def train():
    setup()
    torch.manual_seed(SEED)
    check(not MODEL.exists() and not FIT.exists(), "existing training artifacts")
    start = monotonic()
    pre = sources()
    parent = base()
    streams_only = list(streams())
    texts = list(language())
    tags = stamped(streams_only), stamped(texts)
    package, a = edits(streams_only)
    print("edits", a, flush=True)
    net, b = attention(texts)
    package.update(net)
    model = Composer(package, parent)
    # Reconstruct only training artifacts. No target graph is provided.
    for fields, code in records():
        check(model.base.decode(fields) == code, "writer changed")
    simple = {i: source for i, k, source in streams_only if k == 0}
    for i, k, source in streams_only:
        target = model.compose(simple[i], k)[0]
        check(ast.dump(ast.parse(target)) == ast.dump(ast.parse(source)), "stream replay drift")
    check(pre == sources(), "source drift")
    with MODEL.open("xb") as stream:
        torch.save(package, stream)
    info = dict(
        seed=SEED,
        threads=torch.get_num_threads(),
        sources=pre,
        parent=digest(PRIOR),
        parent_fit=digest(PARENT),
        weights=digest(MODEL),
        streams=tags[0],
        text=tags[1],
        edit=a,
        reader=b,
        graph_teaching=len(list(records())),
        nonadditive_graph_teaching=0,
        seconds=round(monotonic() - start, 2),
        rss_mib=peak(),
    )
    print(save_new(FIT, info), info["seconds"], info["rss_mib"], flush=True)


if __name__ == "__main__":
    train()
