"""An alternate reader with clause-specific vocabulary and balanced supervision."""
from collections import Counter
from random import Random

import torch
from torch.nn import functional as F

from .continual import digest
from .program_semantic import Reader, encode, ngrams
from .program_semantic_course import WIDTHS
from .program_semantic_fit import (
    RESULTS, ROOT, SEED, STORE, check, conf, peak, reader_rows, save, sources, stamped,
)
from time import monotonic


def evidence(local, words):
    """Per-field lexical contrast from isolated phrases.

    Damp short cues that occur frequently *outside* the relevant phrase.
    Terms never observed within a field receive exactly zero score there.
    """
    groups = [[Counter() for _ in range(w)] for w in WIDTHS]
    other = [Counter() for _ in WIDTHS]
    for text, fields in local:
        tokens = ngrams(text)
        for i, val in enumerate(fields):
            if val == -100:
                other[i].update(tokens)
            else:
                groups[i][val].update(tokens)
    prior = []
    for axis, classes in enumerate(groups):
        matrix = torch.tensor([[group[w] for group in classes] for w in words], dtype=torch.float32)
        outside = torch.tensor([other[axis][w] for w in words])[:, None]
        inside = matrix.sum(1, keepdim=True)
        specific = inside / (inside + outside + 1)
        coverage = matrix / matrix.amax(0).clamp(min=1)
        positive = coverage / coverage.amax(1, keepdim=True).clamp(min=.0001)
        contrast = (positive - positive.mean(1, keepdim=True)).clamp(min=0)
        prior.append(specific * contrast)
    return F.pad(torch.cat(prior, dim=1), (0, 0, 1, 0))


def fit(local):
    words = {w: i+1 for i, w in enumerate(sorted({t for s, _ in local for t in ngrams(s)}))}
    strength = evidence(local, words)
    scale = torch.tensor([0.] + [min(len(t), 2) / 2 for t in words])[:, None]
    strength *= scale
    reader = Reader(len(words) + 1, WIDTHS)
    with torch.no_grad():
        reader.pool.weight.copy_(strength * 1.5)
    opt = torch.optim.AdamW(reader.parameters(), lr=.04, weight_decay=.03)
    rng = Random(SEED + 2)
    texts = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(encode(t, words)) for t, _ in local], batch_first=True)
    labels = torch.tensor([l for _, l in local])
    order = list(range(len(texts)))
    history = []
    for _ in range(12):
        rng.shuffle(order)
        right = total = 0
        for start in range(0, len(order), 256):
            idx = order[start:start+256]
            x = texts[idx]
            x.masked_fill_(torch.rand(x.shape) < .35, 0)
            out = reader(x)
            targets = labels[idx].T
            loss = sum(F.cross_entropy(a, b, reduction="sum") for a, b in zip(out, targets)) / len(idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
            # Nonnegative evidence, bounded by the per-axis contrast.
            with torch.no_grad():
                reader.pool.weight.clamp_(min=0.)
                reader.pool.weight.copy_(torch.minimum(reader.pool.weight, 6 * strength))
            right += sum(int((a.argmax(-1) == b).sum()) for a, b in zip(out, targets))
            total += int(targets.ne(-100).sum())
        history.append(round(right/total, 6))
    return dict(words=words, reader=reader.state_dict()), dict(
        lexical_terms=len(words), parameters=reader.pool.weight.numel(),
        positive=int((reader.pool.weight > 0).sum()), allowed=int((strength > 0).sum()),
        local_rows=len(local), masked_accuracy=history)


def main():
    conf()
    start = monotonic()
    path = STORE / "program_semantic_local.pt"
    report = RESULTS / "program_semantic_training_local.json"
    check(not path.exists() and not report.exists(), "reader already fitted")
    here = ROOT / "program_semantic_local.py"
    source = dict(sources(), **{here.name: digest(here)})
    _, local = reader_rows()
    package, stats = fit(local)
    check(source == dict(sources(), **{here.name: digest(here)}), "source drift")
    with path.open("xb") as stream:
        torch.save(package, stream)
    save(report, dict(seed=SEED, threads=2, torch=str(torch.__version__), data=stamped(local),
                      source=source, weights=digest(path), reader=stats,
                      seconds=round(monotonic()-start, 2), peak_mb=peak()))
    print(stats, flush=True)


if __name__ == "__main__":
    main()

