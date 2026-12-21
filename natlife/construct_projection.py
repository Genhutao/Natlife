"""Learn an additive question-to-code projection from the verified stream.

Only short component vocabularies, frequencies and a fixed linear map survive fitting.
There is no example index, prompt lookup, algorithm ID or source retrieval at inference.
"""

import json
import time
from collections import Counter
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .construct_structure import code_shape
from .continual import digest
from .program_model import lex


def phrases(text):
    symbols = "".join(text.lower().split())
    return Counter(symbols[i:i+n] for n in (1, 2, 3, 4) for i in range(len(symbols) - n + 1))


def fragments(text):
    tokens = [token.strip() or "@" for token in lex(text)]
    grams = Counter("\x1f".join(tokens[i:i+n]) for n in (1, 2, 3) for i in range(len(tokens) - n + 1))
    for key, value in code_shape(text).graph.items():
        grams["ast:" + str(key)] += value
    return grams


def vocabulary(rows, capacity):
    counts = Counter()
    for row in rows:
        counts.update(row.keys())
    return {name: i for i, (name, count) in enumerate(counts.most_common(capacity)) if count >= 3}


def matrix(rows, vocab):
    result = torch.zeros(len(rows), len(vocab))
    for i, row in enumerate(rows):
        pairs = [(vocab[key], value) for key, value in row.items() if key in vocab]
        if pairs:
            indices, counts = zip(*pairs, strict=True)
            result[i, list(indices)] = torch.tensor(counts, dtype=torch.float)
    return result


def normalize(values, weight):
    return F.normalize(values.log1p_().mul_(weight))


def scale(values):
    return torch.log((len(values) + 1.) / (values.gt(0).sum(0).float() + 1.)).add_(0.1).sqrt_()


@dataclass
class Projection:
    input_vocab: dict
    output_vocab: dict
    input_scale: torch.Tensor
    output_scale: torch.Tensor
    weight: torch.Tensor
    factor: float = 1.

    def encode(self, prompts):
        x = normalize(matrix([phrases(text) for text in prompts], self.input_vocab), self.input_scale)
        return F.normalize(x @ self.weight)

    def compare(self, query, sources):
        y = normalize(matrix([fragments(src) for src in sources], self.output_vocab), self.output_scale)
        return query @ y.T


def fit(samples):
    # Deduplicate only the source-side vocabulary statistics, not a prompt's training weight.
    corpus, indices, prompts = {}, [], []
    for text, source in samples:
        indices.append(corpus.setdefault(source, len(corpus)))
        prompts.append(phrases(text))
    code = [fragments(src) for src in corpus]
    q_vocab = vocabulary(prompts, 4096)
    code_vocab = vocabulary(code, 3072)
    x = matrix(prompts, q_vocab)
    y = matrix(code, code_vocab)
    del code, prompts
    sx, sy = scale(x), scale(y)
    x = normalize(x, sx)
    y = normalize(y, sy)
    gram = x.T @ x
    gram.diagonal().add_(0.08)
    rhs = x.T @ y[indices]
    del x, y
    lower = torch.linalg.cholesky(gram)
    del gram
    learned = torch.cholesky_solve(rhs, lower)
    if not learned.isfinite().all():
        raise RuntimeError("nonfinite learned projection")
    return Projection(q_vocab, code_vocab, sx, sy, learned)


def calibrate(proj, samples):
    # Group all paraphrases of a validation source together. Only training stream rows are used.
    grouped = {}
    for q, source in samples:
        grouped.setdefault(source, []).append(q)
    texts = [text for values in grouped.values() for text in values]
    target = torch.tensor([i for i, v in enumerate(grouped.values()) for _ in v])
    scores = proj.compare(proj.encode(texts), list(grouped))
    # Temperature fits the validation distribution, without a challenge or a paired split.
    scales = torch.arange(1., 251.)
    losses = torch.stack([F.cross_entropy(scores * factor, target) for factor in scales])
    proj.factor = float(scales[losses.argmin()])
    return dict(programs=len(grouped), prompts=len(texts), top1=int(scores.argmax(1).eq(target).sum()),
                temperature_inverse=proj.factor, validation_nll=float(losses.min()),
                top5=int(scores.topk(5, dim=1).indices.eq(target[:, None]).any(dim=1).sum()))



def train():
    from .program_provenance import known, structural

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    parent = json.loads((ROOT / "results/construct_train.json").read_text(encoding="utf8"))
    if digest(ROOT / "adapters/construct_n1.pt") != parent["sha256"]:
        raise ValueError("wrong parent")
    train_rows, validation, labels = [], [], {}
    for question, source, _ in known("n1_duplex"):
        if source not in labels:
            labels[source] = int(structural(source), 16) % 10 == 0
        (validation if labels[source] else train_rows).append((question, source))
    if sum(labels.values()) != parent["held_programs"] or len(labels) != parent["count"]:
        raise ValueError("wrong partition")
    model = fit(train_rows)
    stats = dict(parent=parent["sha256"], stream=parent["stream"], train_rows=len(train_rows),
                 programs=len(labels)-sum(labels.values()), input=len(model.input_vocab),
                 output=len(model.output_vocab), weights=model.weight.numel(),
                 calibration=calibrate(model, validation), file=digest(ROOT / "construct_projection.py"))
    dest = ROOT / "adapters/construct_projection.pt"
    tmp = dest.with_suffix(".pending")
    torch.save(vars(model), tmp)
    tmp.replace(dest)
    stats.update(sha256=digest(dest), elapsed=round(time.monotonic() - start, 1))
    (ROOT / "results/construct_projection.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    print(stats, flush=True)


def load_projection(parent):
    path = ROOT / "adapters/construct_projection.pt"
    stats = json.loads((ROOT / "results/construct_projection.json").read_text(encoding="utf8"))
    if (stats["file"] != digest(ROOT / "construct_projection.py") or stats["parent"] != parent
            or digest(path) != stats["sha256"]):
        raise ValueError("wrong projection version")
    return Projection(**torch.load(path, map_location="cpu", weights_only=True)), stats


if __name__ == "__main__":
    train()
